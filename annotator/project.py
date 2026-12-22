#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""Project model for the SANA ROI Annotator.

A project is a folder holding a manifest and the annotations made against it,
in the spirit of a QuPath project:

    MyProject/
        project.json                              manifest: user + slide entries
        annotations/<slide>_annotations.geojson    ROIs drawn in this project
        Manual_Annotations/<slide>.json           manual ROIs, copied in as a
                                                  read-only reference

The slides themselves are never copied. The manifest records where each `.npz`
lives, so an archive can sit on an external drive and still be annotated from a
project on the local disk.

This module is deliberately free of Qt: everything here is plain file handling,
so the pairing and validation rules can be exercised without a GUI.

Layout of this file:

    1. SlideEntry - one slide, its optional log sidecar, and its status
    2. Project    - the manifest: create, open, save, add slides
"""

import os
import csv
import shutil
import json
import datetime

import numpy as np

PROJECT_FILE = "project.json"
ANNOTATION_DIR = "annotations"
MANUAL_DIR = "Manual_Annotations"
MANUAL_EXTENSIONS = (".json", ".geojson")
PROJECT_VERSION = 1

ANNOTATION_SUFFIX = "_annotations.geojson"
LOG_SUFFIX = "_log.pkl"

# quality control lives in one sheet per project. A slide is graded on three
# independent axes, each with three tiers: the first option is the default, the
# second a concern, the third a failure. Everything downstream reads the axes
# from this tuple: (record key, sheet column / panel title, options by tier).
QC_SUFFIX = "_QC.csv"
QC_AXES = (
    ("quality",    "Slide Quality",         ("Good tissue", "Usable tissue", "Bad tissue")),
    ("neuseg",     "NEUSEG Results",        ("Good", "Minor errors", "Fail")),
    ("confidence", "Annotation Confidence", ("High", "Medium", "Low")),
)
QC_OPTIONS = {key: options for key, _, options in QC_AXES}

QC_COLUMNS = ("Slidename",) + tuple(title for _, title, _ in QC_AXES) + ("Comments",)
QC_EMPTY = {**{key: options[0] for key, options in QC_OPTIONS.items()},
            "comments": ""}

# older sheets carried one verdict in a "QC Status" column, and before that bad
# tissue in a column of its own; both are read into the matching axis
LEGACY_STATUS_COLUMN = "QC Status"
LEGACY_BAD_TISSUE_COLUMN = "Bad Tissue"


def qc_tier(record, key):
    """0 for the default option on this axis, 1 for a concern, 2 for a failure."""
    options = QC_OPTIONS[key]
    value = record.get(key, options[0])
    return options.index(value) if value in options else 0


def qc_is_default(record):
    """True when nothing is worth a row in the sheet: all defaults, no comment."""
    return (not record.get("comments")
            and all(qc_tier(record, key) == 0 for key in QC_OPTIONS))

# an archive is only a slide if it carries every array the annotator renders;
# a partial pipeline run is rejected at import rather than failing on load
REQUIRED_ARRAYS = ("thumbnail", "feature_heatmap", "gm_mask", "wm_mask",
                   "tissue_mask", "gmwm_contours")

# entry states, in the order the panel colours them
STATUS_OK = "ok"            # .npz and _log.pkl both present
STATUS_NO_LOG = "no_log"    # .npz only - the annotator runs fine without the log
STATUS_MISSING = "missing"  # the .npz has gone away since it was imported


# ---------------------------------------------------------------------------
# 1. SlideEntry
# ---------------------------------------------------------------------------

class SlideEntry:
    """One slide in a project: its archive, and the log sidecar if there is one."""

    def __init__(self, npz_path, log_path=None):
        self.npz_path = os.path.abspath(npz_path)
        self.log_path = os.path.abspath(log_path) if log_path else None

    @property
    def name(self):
        """The WSI name, i.e. the archive filename without its extension."""
        return os.path.splitext(os.path.basename(self.npz_path))[0]

    @property
    def status(self):
        """Whether this entry is fully, partly, or no longer usable."""
        if not os.path.exists(self.npz_path):
            return STATUS_MISSING
        if self.log_path and os.path.exists(self.log_path):
            return STATUS_OK
        return STATUS_NO_LOG

    def to_dict(self):
        return {"name": self.name, "npz": self.npz_path, "log": self.log_path}

    @classmethod
    def from_dict(cls, data):
        return cls(data["npz"], data.get("log"))


def find_log_file(npz_path):
    """The `<slide>_log.pkl` sitting beside an archive, or None."""
    log_path = os.path.splitext(npz_path)[0] + LOG_SUFFIX
    return log_path if os.path.exists(log_path) else None


def missing_arrays(path):
    """The required arrays an .npz lacks ([] if complete), or None if unreadable.

    Only the archive's index is read, not the arrays themselves.
    """
    try:
        with np.load(path, allow_pickle=True) as z:
            return [k for k in REQUIRED_ARRAYS if k not in z.files]
    except Exception:
        return None


def common_relocation(old_path, new_path):
    """The (old_prefix, new_prefix) implied by one file having moved.

    Everything the two paths share at the end is the part that did not move,
    so what precedes it is the substitution to apply to the other entries.
    """
    old_parts, new_parts = old_path.split(os.sep), new_path.split(os.sep)

    shared = 0
    while (shared < len(old_parts) and shared < len(new_parts)
           and old_parts[-1 - shared] == new_parts[-1 - shared]):
        shared += 1

    return (os.sep.join(old_parts[:len(old_parts) - shared]),
            os.sep.join(new_parts[:len(new_parts) - shared]))


def collect_slide_paths(paths):
    """Split dropped or chosen paths into archives and log sidecars.

    Directories are searched recursively, so a whole cohort tree can be dropped
    in one go. Anything that is neither a valid archive nor a log is returned as
    rejected, with a short reason, so the caller can tell the user why.
    """
    npz_paths, log_paths, rejected = [], {}, []

    # flatten directories into the files underneath them
    files = []
    for path in paths:
        if os.path.isdir(path):
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames.sort()
                files += [os.path.join(dirpath, f) for f in sorted(filenames)]
        else:
            files.append(path)

    for path in files:
        # hidden files (.DS_Store, macOS "._" resource forks on external
        # drives) are never slides, so they are not worth reporting
        if os.path.basename(path).startswith("."):
            continue
        if path.endswith(LOG_SUFFIX):
            # keyed by slide name so it can be matched to its archive below
            log_paths[os.path.basename(path)[:-len(LOG_SUFFIX)]] = path
        elif path.endswith(".npz"):
            missing = missing_arrays(path)
            if missing == []:
                npz_paths.append(path)
            elif missing is None:
                rejected.append((path, "could not be read (damaged or not a NumPy archive)"))
            else:
                # usually a pipeline run that stopped before segmentation
                rejected.append((path, "incomplete NEUSEG output - no "
                                       + ", ".join(missing)))
        elif os.path.isfile(path):
            rejected.append((path, "not an .npz or _log.pkl"))

    return sorted(npz_paths), log_paths, rejected


# ---------------------------------------------------------------------------
# 2. Project
# ---------------------------------------------------------------------------

class Project:
    """The manifest: which user is annotating, and which slides are in scope."""

    def __init__(self, path, user="", entries=None, created=None):
        self.path = os.path.abspath(path)
        self.user = user
        self.entries = entries if entries is not None else []
        self.created = created or datetime.datetime.now().isoformat(timespec="seconds")
        self.qc = {}            # slide name -> record
        self.rotation = {}      # slide name -> degrees clockwise, for viewing
        self.manual_sources = {}  # slide name -> where its manual file was copied from

    # -- locations ----------------------------------------------------------

    @property
    def manifest_path(self):
        return os.path.join(self.path, PROJECT_FILE)

    @property
    def annotation_dir(self):
        return os.path.join(self.path, ANNOTATION_DIR)

    def annotation_path(self, entry):
        """Where this slide's ROIs live - inside the project, not next to the
        archive, so the slide drive stays untouched and the project is portable.

        The folder is recreated if missing: an empty `annotations/` does not
        survive git or most file sync, so a freshly cloned project would
        otherwise fail on the first save.
        """
        os.makedirs(self.annotation_dir, exist_ok=True)
        return os.path.join(self.annotation_dir, entry.name + ANNOTATION_SUFFIX)

    def annotation_count(self, entry):
        """How many ROIs are already saved for this slide, 0 if none.

        A GM ROI is stored as four separate boundary curves sharing one name,
        so the distinct names are counted rather than the features. An empty
        file - left behind by Reset Annotations - correctly counts as zero.
        """
        path = self.annotation_path(entry)
        if not os.path.exists(path):
            return 0
        try:
            with open(path, "r") as fp:
                features = json.load(fp)
            return len({f.get("properties", {}).get("name", "") for f in features})
        except Exception:
            return 0

    @property
    def name(self):
        return os.path.basename(self.path)

    # -- manual annotations -------------------------------------------------

    @property
    def manual_dir(self):
        return os.path.join(self.path, MANUAL_DIR)

    def manual_path(self, entry):
        """This slide's copied manual annotation file, or None."""
        for ext in MANUAL_EXTENSIONS:
            path = os.path.join(self.manual_dir, entry.name + ext)
            if os.path.exists(path):
                return path
        return None

    def has_manual(self, entry):
        return self.manual_path(entry) is not None

    def add_manual(self, entry, source):
        """Copy a manual annotation file in as this slide's reference.

        A copy, not a link: the project keeps working with the source drive
        unplugged, and a later edit to the source cannot change what is shown.
        The copy is named after the slide, so the lookup never has to match
        names again; the original path is kept in the manifest.
        """
        os.makedirs(self.manual_dir, exist_ok=True)
        self.remove_manual(entry, save=False)
        ext = os.path.splitext(source)[1].lower()
        ext = ext if ext in MANUAL_EXTENSIONS else ".json"
        shutil.copy2(source, os.path.join(self.manual_dir, entry.name + ext))
        self.manual_sources[entry.name] = os.path.abspath(source)
        self.save()

    def remove_manual(self, entry, save=True):
        for ext in MANUAL_EXTENSIONS:
            path = os.path.join(self.manual_dir, entry.name + ext)
            if os.path.exists(path):
                os.remove(path)
        self.manual_sources.pop(entry.name, None)
        if save:
            self.save()

    # -- quality control ----------------------------------------------------

    @property
    def qc_path(self):
        return os.path.join(self.path, self.name + QC_SUFFIX)

    def read_qc(self):
        """Load the QC sheet into {slide name: record}.

        Missing or unrecognised cells read as that axis's default, so a sheet
        written before a column existed still loads. Older one-verdict sheets
        are mapped onto the axes: "Bad tissue" (or the even older "Bad Tissue"
        = Yes column) to Slide Quality, "Minor errors" / "Fail" to NEUSEG.
        """
        qc = {}
        if not os.path.exists(self.qc_path):
            return qc
        try:
            with open(self.qc_path, newline="") as fp:
                for row in csv.DictReader(fp):
                    name = (row.get(QC_COLUMNS[0]) or "").strip()
                    if not name:
                        continue
                    record = dict(QC_EMPTY)
                    for key, title, options in QC_AXES:
                        value = (row.get(title) or "").strip()
                        if value in options:
                            record[key] = value
                    record["comments"] = (row.get("Comments") or "").strip()

                    legacy = (row.get(LEGACY_STATUS_COLUMN) or "").strip()
                    for key, options in QC_OPTIONS.items():
                        if legacy in options:
                            record[key] = legacy
                    if ((row.get(LEGACY_BAD_TISSUE_COLUMN) or "")
                            .strip().lower() in ("yes", "true", "1")):
                        record["quality"] = QC_OPTIONS["quality"][2]

                    if not qc_is_default(record):
                        qc[name] = record
        except Exception:
            pass
        return qc

    def write_qc(self):
        """Rewrite the whole sheet, rows in slide-list order.

        Rewriting rather than appending is what keeps the order matching the
        panel and drops rows for slides that have been removed. A row carries
        every column, defaults included, so it reads on its own.
        """
        rows = [(e.name, *(r[key] for key, _, _ in QC_AXES), r["comments"])
                for e in self.entries for r in [self.qc.get(e.name)] if r]
        if not rows and not os.path.exists(self.qc_path):
            return
        with open(self.qc_path, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(QC_COLUMNS)
            writer.writerows(rows)

    def set_qc(self, name, record):
        """Record or clear one slide's QC, then rewrite the sheet.

        A slide gets a row only while something differs from the defaults or a
        comment is written; setting everything back clears it.
        """
        record = {**QC_EMPTY, **record}
        if qc_is_default(record):
            self.qc.pop(name, None)
        else:
            self.qc[name] = record
        self.write_qc()

    def qc_record(self, name):
        return self.qc.get(name, QC_EMPTY)

    def qc_tier(self, name, key):
        return qc_tier(self.qc_record(name), key)

    def has_comment(self, name):
        return bool(self.qc_record(name).get("comments", "").strip())

    # -- view rotation ------------------------------------------------------

    def set_rotation(self, name, degrees):
        """Remember how a slide is turned for viewing, in degrees clockwise.
        Display only: ROIs and every other file stay in the slide's own
        coordinates."""
        degrees = round(float(degrees), 2) % 360
        if degrees:
            self.rotation[name] = degrees
        else:
            self.rotation.pop(name, None)
        self.save()

    def get_rotation(self, name):
        return self.rotation.get(name, 0.0)

    # -- lifecycle ----------------------------------------------------------

    @classmethod
    def create(cls, path, user):
        """Start a new project folder. The user name is asked for only here."""
        project = cls(path, user=user)
        os.makedirs(project.annotation_dir, exist_ok=True)
        project.save()
        return project

    @classmethod
    def open(cls, path):
        """Load an existing project folder, by the folder or its manifest."""
        if os.path.isfile(path):
            path = os.path.dirname(path)

        manifest = os.path.join(path, PROJECT_FILE)
        if not os.path.exists(manifest):
            raise FileNotFoundError(f"No {PROJECT_FILE} in {path}")

        with open(manifest, "r") as fp:
            data = json.load(fp)

        project = cls(
            path,
            user=data.get("user", ""),
            entries=[SlideEntry.from_dict(e) for e in data.get("entries", [])],
            created=data.get("created"),
        )
        project.qc = project.read_qc()
        if "rotation_degrees" in data:
            project.rotation = {k: float(v) % 360
                                for k, v in data["rotation_degrees"].items()}
        else:
            # an earlier build stored quarter turns under "rotation"
            project.rotation = {k: 90.0 * (int(v) % 4)
                                for k, v in data.get("rotation", {}).items()}
        project.manual_sources = dict(data.get("manual_sources", {}))
        return project

    def save(self):
        """Rewrite the manifest. Called after every change so nothing is lost."""
        os.makedirs(self.annotation_dir, exist_ok=True)
        data = {
            "version": PROJECT_VERSION,
            "user": self.user,
            "created": self.created,
            "entries": [e.to_dict() for e in self.entries],
            "rotation_degrees": dict(sorted(self.rotation.items())),
            "manual_sources": dict(sorted(self.manual_sources.items())),
        }
        with open(self.manifest_path, "w") as fp:
            json.dump(data, fp, indent=2)

    @staticmethod
    def is_project(path):
        return os.path.exists(os.path.join(path, PROJECT_FILE))

    # -- contents -----------------------------------------------------------

    def add_paths(self, paths):
        """Import slides from chosen files, dropped files, or whole folders.

        Only archives create entries: a log sidecar on its own has nothing to
        attach to, so it is reported as skipped rather than listed. Archives
        already in the project are skipped too, and an entry that was imported
        without its log picks one up if it has since appeared.
        """
        npz_paths, log_paths, rejected = collect_slide_paths(paths)
        known = {e.npz_path: e for e in self.entries}
        added = []

        for npz_path in npz_paths:
            npz_path = os.path.abspath(npz_path)
            name = os.path.splitext(os.path.basename(npz_path))[0]
            log_path = log_paths.get(name) or find_log_file(npz_path)

            if npz_path in known:
                # already imported: fill in a log that has turned up since
                if log_path and not known[npz_path].log_path:
                    known[npz_path].log_path = os.path.abspath(log_path)
                else:
                    rejected.append((npz_path, "already in project"))
                continue

            entry = SlideEntry(npz_path, log_path)
            self.entries.append(entry)
            known[npz_path] = entry
            added.append(entry)

        # a log whose archive is nowhere to be found cannot be listed. One whose
        # archive was itself just rejected is not reported again: the archive's
        # line already explains it, and "no matching .npz" would mislead
        matched = {e.name for e in self.entries}
        rejected_npz = {os.path.splitext(os.path.basename(p))[0]
                        for p, _ in rejected if p.endswith(".npz")}
        rejected += [(p, "no matching .npz") for n, p in log_paths.items()
                     if n not in matched and n not in rejected_npz]

        self.entries.sort(key=lambda e: e.name)
        self.save()
        return added, rejected

    # -- repairing moved slides --------------------------------------------

    def missing_entries(self):
        return [e for e in self.entries if not os.path.exists(e.npz_path)]

    def relocate_entry(self, entry, new_npz):
        """Point one entry at a found archive, and take its log with it."""
        entry.npz_path = os.path.abspath(new_npz)
        entry.log_path = find_log_file(entry.npz_path)
        self.save()

    def relocate_prefix(self, old_prefix, new_prefix):
        """Repoint every other missing entry that moved the same way.

        One located slide usually fixes a whole cohort, since a moved or
        renamed drive changes the same leading path for all of them.
        """
        fixed = []
        for entry in self.missing_entries():
            if not entry.npz_path.startswith(old_prefix):
                continue
            candidate = new_prefix + entry.npz_path[len(old_prefix):]
            if os.path.exists(candidate):
                entry.npz_path = candidate
                entry.log_path = find_log_file(candidate)
                fixed.append(entry)

        if fixed:
            self.save()
        return fixed

    def remove_entries(self, entries):
        """Drop slides from the project, with the files the project owns.

        Only the project's own files go: the annotation GeoJSON, the copied
        manual annotation and the QC row. The .npz and its log sit outside the
        project and are left alone.
        """
        for entry in list(entries):
            path = self.annotation_path(entry)
            if os.path.exists(path):
                os.remove(path)
            self.remove_manual(entry, save=False)
            self.qc.pop(entry.name, None)
            self.rotation.pop(entry.name, None)
            if entry in self.entries:
                self.entries.remove(entry)

        self.save()
        self.write_qc()

    def set_user(self, user):
        self.user = user
        self.save()
