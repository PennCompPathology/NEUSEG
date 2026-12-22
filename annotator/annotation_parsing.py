#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""Manual ROI annotations: find them, match them to slides, and parse them.

Manual annotations are GeoJSON exported from a slide viewer, drawn on the
full-resolution slide. They are shown in the annotator as a read-only
reference, so this module does not try to understand what each shape means
(a GM band, a WM box, a flag); it turns every geometry into point lists in
thumbnail pixels and says whether it can be drawn.

This module is free of Qt, so matching and parsing can be checked without a
GUI.

Layout of this file:

    1. Finding files   - expand chosen / dropped paths into annotation files
    2. Matching        - pair files with slide names
    3. Parsing         - read one file into drawable parts
"""

import os
import re
import json
import pickle
from dataclasses import dataclass, field

import numpy as np

ANNOTATION_EXTENSIONS = (".json", ".geojson")

# what the annotator itself appends to its own exports; stripped so an export
# from one project can be loaded into another as a reference
OWN_EXPORT_SUFFIX = "_annotations"

# the usual thumbnail downsample, used only when a slide has no log
FALLBACK_SCALE = 16.0

# classes used as "nothing to annotate here" flags. Their geometry is a
# 1-pixel square at the origin, so drawing it would show nothing useful
PLACEHOLDER_CLASSES = {"NA", "N/A"}

# a shape no bigger than this, in full-resolution pixels, is a placeholder
PLACEHOLDER_SPAN = 2


# 1. Finding files
# ---------------------------------------------------------------------------

def is_annotation_file(path):
    name = os.path.basename(path)
    # "._" files are macOS resource forks on external drives, not GeoJSON
    return name.lower().endswith(ANNOTATION_EXTENSIONS) and not name.startswith("._")


def collect_annotation_files(paths):
    """Every annotation file in the chosen paths, walking into folders."""
    found = []
    for path in paths:
        if os.path.isdir(path):
            for root, _, files in os.walk(path):
                found += [os.path.join(root, f) for f in sorted(files)
                          if is_annotation_file(f)]
        elif is_annotation_file(path):
            found.append(path)
    # the same file dropped twice, or inside a dropped folder too
    return list(dict.fromkeys(os.path.abspath(p) for p in found))


# 2. Matching
# ---------------------------------------------------------------------------

_COPY_MARK = re.compile(r"( - Copy| \(\d+\))+$", re.IGNORECASE)
# "..._02-19-25-PS": the initials joined by a dash instead of an underscore
_DASHED_INITIALS = re.compile(r"-([A-Z]{2,3})$")


def slide_name_of(path):
    """The slide name an annotation file is for, from its filename.

    Tidies the variants seen in practice: "x (2).json", "x - Copy.json",
    "x-PS.json" for "x_PS.json", and the annotator's own "x_annotations.geojson".
    """
    stem = os.path.basename(path)
    for ext in ANNOTATION_EXTENSIONS:
        if stem.lower().endswith(ext):
            stem = stem[:-len(ext)]
            break
    stem = _COPY_MARK.sub("", stem.strip())
    if stem.endswith(OWN_EXPORT_SUFFIX):
        stem = stem[:-len(OWN_EXPORT_SUFFIX)]
    return _DASHED_INITIALS.sub(r"_\1", stem)


@dataclass
class MatchResult:
    matches: dict = field(default_factory=dict)    # slide name -> [file, ...]
    unmatched: list = field(default_factory=list)  # files with no slide


def match_files(files, slide_names):
    """Pair each file with the slide it names; a slide may get several files.

    Exact names first, then ignoring case, since filenames typed by hand do
    not always keep it.
    """
    exact = set(slide_names)
    folded = {n.lower(): n for n in slide_names}
    result = MatchResult()
    for path in files:
        name = slide_name_of(path)
        slide = name if name in exact else folded.get(name.lower())
        if slide is None:
            result.unmatched.append(path)
        else:
            result.matches.setdefault(slide, []).append(path)

    # the file whose name needed no tidying first, so it is the default pick
    for slide, paths in result.matches.items():
        paths.sort(key=lambda p: (os.path.splitext(os.path.basename(p))[0] != slide, p))
    return result


# 3. Parsing
# ---------------------------------------------------------------------------

class AnnotationReadError(Exception):
    """The file could not be read as annotations at all."""


@dataclass
class ParsedPart:
    """One geometry from the file, ready to draw.

    rings holds the point lists in thumbnail pixels: one for a line or a plain
    polygon, more for holes and multi-geometries.
    """
    name: str
    class_name: str
    geometry_type: str
    rings: list
    closed: bool
    n_vertices: int
    drawn: bool
    reason: str = ""


@dataclass
class ParsedFile:
    path: str
    parts: list
    scale: float            # full-resolution pixels per thumbnail pixel
    approximate: bool       # no usable log, so the scale was assumed

    @property
    def drawn(self):
        return [p for p in self.parts if p.drawn]


def thumbnail_scale(log_path):
    """Full-resolution pixels per thumbnail pixel, from the slide's log.

    The thumbnail is level thumbnail_level of the slide, optionally shrunk
    again by ds_thumbnail. Returns None when there is no readable log, or when
    the thumbnail was cropped or rotated, which a plain scale cannot undo.
    """
    if not log_path or not os.path.exists(log_path):
        return None
    try:
        with open(log_path, "rb") as fp:
            data = pickle.load(fp)
        if data.get("crop_loc") is not None or data.get("angle"):
            return None
        if any(float(v) for v in np.ravel(data.get("loc", (0, 0)))):
            return None
        return (float(data["ds"][data["thumbnail_level"]])
                * float(data.get("ds_thumbnail", 1.0)))
    except Exception:
        return None


def read_features(path):
    """The file's features as a list, whichever GeoJSON shape it was saved in."""
    if os.path.getsize(path) == 0:
        raise AnnotationReadError("the file is empty (0 bytes)")
    try:
        with open(path, "r", encoding="utf-8-sig") as fp:
            data = json.load(fp)
    except (ValueError, UnicodeDecodeError) as e:
        raise AnnotationReadError(f"not valid JSON ({e})")

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            return data.get("features") or []
        if data.get("type") == "Feature":
            return [data]
        if "features" in data:
            return data["features"] or []
    raise AnnotationReadError("not a GeoJSON feature list")


def _rings(geometry):
    """(type, [ring, ...]) for any GeoJSON geometry, flattened."""
    kind = geometry.get("type", "?")
    coords = geometry.get("coordinates")
    if kind == "Point":
        return kind, [[coords]]
    if kind in ("LineString", "MultiPoint"):
        return kind, [coords]
    if kind in ("Polygon", "MultiLineString"):
        return kind, list(coords)
    if kind == "MultiPolygon":
        return kind, [ring for polygon in coords for ring in polygon]
    if kind == "GeometryCollection":
        rings = []
        for g in geometry.get("geometries", []):
            rings += _rings(g)[1]
        return kind, rings
    return kind, []


def _class_name(properties):
    classification = properties.get("classification")
    if isinstance(classification, dict):
        return classification.get("name") or ""
    return classification or ""


def parse_feature(feature, scale):
    properties = feature.get("properties") or {}
    name = properties.get("name") or ""
    class_name = _class_name(properties)
    geometry = feature.get("geometry") or {}
    kind, rings = _rings(geometry)

    arrays = []
    for ring in rings:
        try:
            a = np.asarray(ring, dtype=float).reshape(-1, 2)[:, :2]
        except (ValueError, TypeError):
            continue
        if len(a):
            arrays.append(a)
    n_vertices = sum(len(a) for a in arrays)

    # closed: the ring ends where it starts. Many "Polygon"s in exported
    # annotations are really two-point lines, so the type is not trusted
    closed = bool(arrays) and all(
        len(a) > 2 and np.allclose(a[0], a[-1]) for a in arrays)

    part = ParsedPart(name=name, class_name=class_name, geometry_type=kind,
                      rings=[a / scale for a in arrays], closed=closed,
                      n_vertices=n_vertices, drawn=True)

    if not arrays:
        part.drawn, part.reason = False, "no coordinates"
    elif class_name in PLACEHOLDER_CLASSES:
        part.drawn, part.reason = False, f"{class_name} flag (placeholder shape)"
    else:
        stacked = np.concatenate(arrays)
        span = (stacked.max(axis=0) - stacked.min(axis=0)).max()
        if span <= PLACEHOLDER_SPAN:
            part.drawn, part.reason = False, "placeholder (smaller than 2 px)"
    return part


def parse_file(path, log_path=None):
    """Read one annotation file into parts in this slide's thumbnail pixels.

    Raises AnnotationReadError if the file is not annotations at all; a file
    that reads but holds nothing gives an empty part list.
    """
    scale = thumbnail_scale(log_path)
    approximate = scale is None
    scale = scale or FALLBACK_SCALE

    parts = []
    for feature in read_features(path):
        if isinstance(feature, dict):
            parts.append(parse_feature(feature, scale))
    return ParsedFile(path=path, parts=parts, scale=scale, approximate=approximate)


# what a slide's manual file amounts to, for its mark in the slide list
STATE_DRAWN = "drawn"            # at least one shape is drawn
STATE_FLAGGED = "flagged"        # only NA / N/A flags: reviewed, nothing to annotate
STATE_EMPTY = "empty"            # no objects at all
STATE_UNREADABLE = "unreadable"  # not annotations at all


def file_state(path):
    """Which of the four states a manual annotation file is in.

    Whether a part is drawn does not depend on the slide's scale, so no log
    is needed here.
    """
    try:
        parts = parse_file(path).parts
    except (AnnotationReadError, OSError):
        return STATE_UNREADABLE
    if any(p.drawn for p in parts):
        return STATE_DRAWN
    return STATE_FLAGGED if parts else STATE_EMPTY


def describe(path):
    """A short status for the import table: how many objects, or the problem."""
    try:
        n = len(read_features(path))
    except AnnotationReadError as e:
        return False, str(e)
    except OSError as e:
        return False, f"could not be read ({e.strerror})"
    return n > 0, f"{n} object(s)" if n else "no objects (empty list)"
