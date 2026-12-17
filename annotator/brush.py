"""Brush editing of the NEUSEG GM/WM masks, and the per-slide store that holds edits.

There is no Qt in this module on purpose: the painting and the store are plain numpy
and file IO, so they can be tested without a display.  pdnl_annotator.py supplies the
mouse events and calls in here.

Only the GM mask is ever edited or stored.  GM and WM partition the tissue -- the
assert in cache_boundaries says so -- which means WM carries no information of its own:
it is `tissue & ~gm`.  Keeping one array halves the stored size and makes the partition
impossible to break by accident.

An edit is about 19 KB against a 21 MB archive, so painting writes here immediately and
the expensive npz rebuild is left to brush_export.
"""

import csv
import datetime
import math
import os
from collections import deque

import numpy as np

BRUSH_DIR = "brush_edits"           # inside the project, beside annotations/
BRUSH_SUFFIX = ".npz"
CSV_COLUMNS = ("slide", "modified", "pixels_changed", "user", "modified_utc")


# =============================================================================
# Painting.  Both functions edit `mask` in place and return nothing.
# =============================================================================

def stamp_disc(mask, y, x, radius, value):
    """Set a disc of `radius` centred on (y, x) to `value`.

    The disc is built only over its own bounding box, clipped to the array, so a brush
    near the edge costs no more than one in the middle and never raises.
    """
    height, width = mask.shape
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return                                   # entirely off the image

    # offsets of the window relative to the centre, so the circle test is local
    yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
    mask[y0:y1, x0:x1][yy * yy + xx * xx <= radius * radius] = value


def stroke(mask, p0, p1, radius, value):
    """Paint from p0 to p1, both (y, x), as a line of overlapping discs.

    A drag reports cursor positions that can be tens of pixels apart, so stamping only
    at the reported points would paint a dotted line.  Stepping by half a radius keeps
    consecutive discs overlapping at any drag speed.
    """
    (y0, x0), (y1, x1) = p0, p1
    steps = max(1, int(math.hypot(y1 - y0, x1 - x0) / max(radius * 0.5, 1.0)))

    for i in range(steps + 1):
        t = i / steps
        stamp_disc(mask, int(round(y0 + (y1 - y0) * t)),
                   int(round(x0 + (x1 - x0) * t)), radius, value)


# =============================================================================
# One slide's editable mask
# =============================================================================

class BrushEdit:
    """The working GM mask for one slide, with undo.

    gm       : the mask being edited, (h, w) bool
    tissue   : painting is clipped to this; the eraser removes from it
    original, original_tissue : NEUSEG's masks, to measure what changed and revert to
    """

    def __init__(self, gm_mask, tissue_mask, max_undo=40):
        self.gm = np.asarray(gm_mask, bool).copy()
        self.tissue = np.asarray(tissue_mask, bool).copy()
        self.original = self.gm.copy()
        self.original_tissue = self.tissue.copy()
        self._undo = deque(maxlen=max_undo)
        self._stroke = None        # segments of the stroke in progress, None between strokes

    @property
    def wm(self):
        """WM is whatever tissue the GM mask does not claim."""
        return self.tissue & ~self.gm

    @property
    def n_changed(self):
        """How many pixels differ from NEUSEG's result."""
        return int(((self.gm != self.original)
                    | (self.tissue != self.original_tissue)).sum())

    @property
    def is_modified(self):
        return self.n_changed > 0

    def paint(self, p0, p1, radius, gm):
        """Paint one stroke segment.  gm=True paints GM, False paints WM, and None
        erases tissue (it stops being GM or WM).

        Returns the (y0, y1, x0, x1) box that changed, or None if nothing did, so the
        caller can repaint just that part of the display.
        """
        box = self._stroke_box(p0, p1, radius)
        y0, y1, x0, x1 = box

        # Only the stroke's bounding box is snapshotted for undo.  A full mask is 3 MB,
        # so a 40-step history of whole copies would cost 120 MB; a stroke's box is
        # typically a few KB.
        before = np.stack([self.gm[y0:y1, x0:x1], self.tissue[y0:y1, x0:x1]])

        if gm is None:
            stroke(self.tissue, p0, p1, radius, False)
        else:
            stroke(self.gm, p0, p1, radius, gm)

        # Clip to tissue inside the box only.  Painting GM outside the section is
        # discarded here rather than guarded against while drawing, so the brush can be
        # used sloppily along the edge.  The same clip drops GM under erased tissue.
        self.gm[y0:y1, x0:x1] &= self.tissue[y0:y1, x0:x1]

        if np.array_equal(before, [self.gm[y0:y1, x0:x1], self.tissue[y0:y1, x0:x1]]):
            return None                          # painted over what was already there

        if self._stroke is not None:
            self._stroke.append((box, before))
        else:
            self._undo.append((box, before))     # a lone segment is its own undo step
        return box

    def begin_stroke(self):
        """Mouse down: collect the segments that follow into one undo step."""
        self.end_stroke()
        self._stroke = []

    def end_stroke(self):
        """Mouse up: fold the stroke's segments into a single undo entry.

        The segments overlap, so rather than keep one snapshot each, they are played
        backwards over the stroke's whole box to recover what was there before the
        mouse went down -- one snapshot per stroke, however long it was.
        """
        segments, self._stroke = self._stroke, None
        if not segments:
            return

        y0 = min(b[0] for b, _ in segments)
        y1 = max(b[1] for b, _ in segments)
        x0 = min(b[2] for b, _ in segments)
        x1 = max(b[3] for b, _ in segments)

        before = np.stack([self.gm[y0:y1, x0:x1], self.tissue[y0:y1, x0:x1]])
        for (sy0, sy1, sx0, sx1), seg_before in reversed(segments):
            before[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = seg_before

        self._undo.append(((y0, y1, x0, x1), before))

    @property
    def can_undo(self):
        return bool(self._undo)

    def undo(self):
        """Put back the last stroke.  Returns its box, or None if there is nothing."""
        self.end_stroke()
        if not self._undo:
            return None

        box, before = self._undo.pop()
        y0, y1, x0, x1 = box
        self.gm[y0:y1, x0:x1], self.tissue[y0:y1, x0:x1] = before
        return box

    def revert(self):
        """Throw away every edit and go back to NEUSEG's mask."""
        self.gm = self.original.copy()
        self.tissue = self.original_tissue.copy()
        self._undo.clear()
        self._stroke = None

    def _stroke_box(self, p0, p1, radius):
        """Bounding box of a stroke, grown by the radius and clipped to the mask."""
        height, width = self.gm.shape
        pad = radius + 1
        y0 = max(0, min(p0[0], p1[0]) - pad)
        y1 = min(height, max(p0[0], p1[0]) + pad)
        x0 = max(0, min(p0[1], p1[1]) - pad)
        x1 = min(width, max(p0[1], p1[1]) + pad)
        return y0, y1, x0, x1


# =============================================================================
# Where a project keeps its edits
# =============================================================================

class EditStore:
    """One small npz per edited slide, inside the project.

    Inside the project rather than beside the archive, so the slide drive is never
    written to -- the same rule project.py uses for ROIs, and what makes a project
    portable.
    """

    def __init__(self, project_dir, user=""):
        self.dir = os.path.join(project_dir, BRUSH_DIR)
        self.user = user

    def path(self, slide_name):
        """Where this slide's edit lives.  Creates the folder, which an empty checkout
        would not carry."""
        os.makedirs(self.dir, exist_ok=True)
        return os.path.join(self.dir, slide_name + BRUSH_SUFFIX)

    def has(self, slide_name):
        return os.path.exists(os.path.join(self.dir, slide_name + BRUSH_SUFFIX))

    def save(self, slide_name, edit, source_npz):
        """Write this slide's edit.  Called on mouse-release, so it stays small and fast.

        The archive's path, size and mtime go in alongside the mask, as a record of what
        was painted over.  Nothing reads them back; they are provenance.
        """
        stat = os.stat(source_npz)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

        # Written to a temp file and renamed, so an interrupted save cannot leave a
        # half-written edit where a whole one used to be.
        temp = self.path(slide_name) + ".tmp.npz"
        np.savez_compressed(
            temp,
            gm_mask=edit.gm,
            tissue_mask=edit.tissue,
            user=np.array(self.user),
            modified_utc=np.array(now),
            n_px_changed=np.int64(edit.n_changed),
            source_npz=np.array(os.path.abspath(source_npz)),
            source_size=np.int64(stat.st_size),
            source_mtime=np.float64(stat.st_mtime))
        os.replace(temp, self.path(slide_name))

    def load(self, slide_name):
        """Read one edit back as a plain dict, or None if this slide has none."""
        path = os.path.join(self.dir, slide_name + BRUSH_SUFFIX)
        if not os.path.exists(path):
            return None

        with np.load(path, allow_pickle=False) as blob:
            record = {key: blob[key] for key in blob.files}

        # np.load hands back 0-d arrays for the scalars, so restore them
        record["gm_mask"] = record["gm_mask"].astype(bool)
        # edits saved before the eraser existed have no tissue mask
        if "tissue_mask" in record:
            record["tissue_mask"] = record["tissue_mask"].astype(bool)
        record["user"] = str(record["user"])
        record["modified_utc"] = str(record["modified_utc"])
        record["source_npz"] = str(record["source_npz"])
        record["n_px_changed"] = int(record["n_px_changed"])
        record["source_size"] = int(record["source_size"])
        record["source_mtime"] = float(record["source_mtime"])
        return record

    def delete(self, slide_name):
        """Discard this slide's edit, which returns it to NEUSEG's result."""
        path = os.path.join(self.dir, slide_name + BRUSH_SUFFIX)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False

    def edited_slides(self):
        """Names of every slide with an edit, sorted."""
        if not os.path.isdir(self.dir):
            return []
        return sorted(f[:-len(BRUSH_SUFFIX)] for f in os.listdir(self.dir)
                      if f.endswith(BRUSH_SUFFIX))


def write_csv(path, rows):
    """Write the brush sheet: one row per slide, edited or not.

    The whole sheet is rewritten rather than appended to, so the order matches the
    project's slide list and rows for removed slides disappear -- the same approach
    project.write_qc takes.
    """
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
