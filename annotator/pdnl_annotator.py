#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""SANA ROI Annotator.

A Qt viewer for drawing cortical ROIs on preprocessed whole-slide images.

The NEUSEG pipeline writes one compressed archive (`<slide>.npz`) per slide
holding the thumbnail, the soma feature heatmap and the tissue/GM/WM masks.
This tool walks a directory of those archives, renders each slide, and lets the
user lay down GM and deep-WM ROIs, which are written back out as GeoJSON beside
the archive.

Layout of this file:

    1. Annotation      - the ROI data model and its geometry
    2. Canvas          - the drawing surface and click-to-ROI logic
    3. SlideAnnotator  - the main window: slide I/O, overlays, zoom, actions
    4. Qt widgets      - dock panels and their controls
    5. NEUSEG viewer   - re-running the GM/WM segmentation and its GMM plot
    6. GeoJSON I/O     - reading and writing annotation files
    7. main            - command line entry point

Slides are always reached through a project (see project.py), which records
where each .npz lives and holds the annotations made against it.

Usage:
    python pdnl_annotator.py [project_dir] [start_idx]
"""

import os
import sys
import math
import pickle
import json
import fnmatch
import datetime
import re
import functools
import time

import geojson
import numpy as np
import cv2

# matplotlib picks its own Qt binding, and tries PyQt6 before PySide6. On a
# machine with both installed the histogram canvas would come back as a PyQt6
# widget, which no PySide6 layout will accept. Pin it before the backend loads.
os.environ["QT_API"] = "pyside6"

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap

from PySide6.QtCore import (Qt, QPoint, QPointF, QSize, QLine, QTimer, Signal,
                            QThread, QEvent, QRect, QRectF)
from PySide6.QtGui import (QImage, QPixmap, QPalette, QPainter, QAction, QPen,
                           QFont, QFontMetrics, QColor, QBrush, QCursor, QIcon,
                           QPolygonF, QFontDatabase, QTransform)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
    QDockWidget, QFileDialog, QFrame, QGroupBox, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QDialog, QListWidget,
    QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QRadioButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QStyle,
    QStyledItemDelegate, QStyleOptionViewItem, QTabWidget, QToolBar, QToolButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

import pdnl_sana as sana
import pdnl_sana.geo
import pdnl_sana.image
import pdnl_sana.interpolate
import pdnl_sana.logging

from annotations import Vertex, Annotation, Polygon, ManualSeg

# this runs as a script, so make sure its own folder is importable no matter
# which directory it was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project as prj
import annotation_parsing as ap
from brush_ui import BrushController, BrushWidget, ERASER_COLOUR, draw_eraser

# Cursor snapping walks the tissue/GM/WM contours so clicks land exactly on a
# segmentation vertex. It is switched OFF: the one-click `Canvas.get_roi` path
# derives the ROI corners from the masks directly, so manual snapping is not
# needed. Set to True to re-enable it along with the two dock checkboxes it
# drives (`snap_to_seg`, `annotate_adjacent_wm`), which are disabled to match.
SNAP_TO_SEGMENTATION = False

# values in the combined segmentation mask handed to Canvas:
# 0 background, 1 grey matter, 2 white matter
BACKGROUND, WHITE_MATTER = 0, 2

# the real scale comes from each slide's _log.pkl (mpp x the thumbnail level's
# downsample), since thumbnails differ - some 8x, some 16x. These are only the
# fallback for a slide imported without its log: a 16x thumbnail at 0.5045 mpp
THUMBNAIL_DOWNSAMPLE = 16
MICRONS_PER_PIXEL = 0.5045

ZOOM_STEP = 1.25
# one wheel click reports 120; a trackpad sends a stream of much smaller deltas,
# so they are accumulated to this much before a zoom step is taken
WHEEL_NOTCH = 120
# the view turns this many degrees per wheel notch with Alt / Option held;
# a trackpad's small deltas turn it proportionally, so it moves smoothly
ROTATE_DEGREES_PER_NOTCH = 3.0
# the rotation is written to the project once the slider has rested this long,
# rather than on every step of a drag
ROTATION_SAVE_DELAY_MS = 600
# the rotation dial over the slide's bottom-right corner, and its gap above
# the scale bar
DIAL_SIZE = 100
DIAL_GAP = 6

# the slide name shares the toolbar with two legends, so it cannot be huge
SLIDE_NAME_POINT_SIZE = 15

# the two channels stored in feature_heatmap, in channel order
FEATURE_CHANNELS = (("Nuclei Density", 0), ("Nuclei Size", 1))

# the heatmap ramp as a 256-entry RGB lookup table, so it can be any
# matplotlib colormap with no BGR conversion
DEFAULT_HEATMAP_OPACITY = 50
HEATMAP_LUT = (matplotlib.colormaps["Reds"](np.linspace(0, 1, 256))[:, :3]
               * 255).astype(np.uint8)
HEATMAP_LUTS = {
    # 0: (matplotlib.colormaps["Reds"](np.linspace(0, 1, 256))[:, :3]
    #            * 255).astype(np.uint8),
    # 1: (matplotlib.colormaps["Greens"](np.linspace(0, 1, 256))[:, :3]
    #            * 255).astype(np.uint8),
    0: np.vstack([np.zeros(256), np.arange(256), np.arange(256)]).astype(np.uint8).T,
    #1: np.vstack([np.arange(256), np.zeros(256), np.arange(256)]).astype(np.uint8).T,
    1: np.vstack([np.arange(256), np.arange(256), np.zeros(256)]).astype(np.uint8).T,
}

HEATMAP_LUTS_BYTES = {
    0: HEATMAP_LUTS[0].tobytes(),
    1: HEATMAP_LUTS[1].tobytes(),    
}

# the same ramp as a 256x1 image, for the on-canvas colour bar. The buffer has
# to outlive the QImage, so it is kept here rather than built on each paint.
HEATMAP_LUT_BYTES = HEATMAP_LUT.tobytes()

# how often the progress bar is nudged between the worker's stage reports,
# and the run length assumed before one has been timed on this machine
PROGRESS_TICK_MS = 200
DEFAULT_RUN_SECONDS = 21.0

# the key drawn over the top-right of the slide while the heatmap is on
LEGEND_SIZE = (190, 48)
LEGEND_PAD = 10

# the scale bar, bottom right of the visible canvas (the heatmap legend holds
# the top right). Its length is the largest 1 / 2 / 5 x 10^n microns that fits
# in about this many screen pixels, so it re-picks a round number as you zoom
SCALE_BAR_TARGET_PX = 120
SCALE_BAR_THICKNESS = 4

# the histogram samples every Nth tissue pixel so it stays cheap to redraw
HISTOGRAM_STRIDE = 4
HISTOGRAM_BINS = 90

# bars inside the kept window match the range slider; the rest are greyed
HISTOGRAM_IN_COLOUR = "#0d47a1"
HISTOGRAM_OUT_COLOUR = "#c4c4c4"
HISTOGRAM_EDGE = "#4a4a4a"

# The window opens at this share of the screen, in this shape, and then stays
# put: loading a slide only rescales the image inside it. Sizing by ratio
# rather than in pixels keeps the same proportions on any monitor - a fixed
# size ends up filling a laptop screen entirely. The user is still free to drag
# the window or its edges afterwards, and nothing moves it back.
WINDOW_SCREEN_FRACTION = 0.90
WINDOW_ASPECT = 16 / 10
# the least a side panel shrinks to before it scrolls, below its title bar
DOCK_MIN_HEIGHT = 40
# panel title bars: tinted so each panel's start stands out
DOCK_TITLE_BACKGROUND = "#455a64"
DOCK_TITLE_TEXT = "#ffffff"

# how each project entry is marked in the slide list: glyph, colour, tooltip.
# an entry only exists once an .npz has been imported, so a bare log sidecar
# never reaches this table
# a complete import is the expected case, so it is left unmarked; the others
# get a glyph, drawn in the ordinary text colour like everything else
ENTRY_STATUS_DISPLAY = {
    prj.STATUS_OK:      (" ", "NPZ and _log.pkl both imported"),
    prj.STATUS_NO_LOG:  ("⚠", "NPZ only - no _log.pkl found"),
    prj.STATUS_MISSING: ("✗", "NPZ missing from its recorded path"),
}

# Boundary colours, as RGB, matching the GMM plot so the two views agree.
CONTOUR_COLOURS = {"gm_wm": (27, 127, 59), "gm_csf": (106, 27, 154),
                   "wm_csf": (0, 0, 0)}
CONTOUR_WARNING_COLOUR = (211, 47, 47)
CONTOUR_WIDTH = 5

# the region fills reuse the boundary colours, so an outline and the area it
# encloses read as the same class
MASK_COLOURS = {"gm": CONTOUR_COLOURS["gm_csf"], "wm": CONTOUR_COLOURS["gm_wm"]}

# the brush ring reuses those too, so its colour says which side a click will paint
BRUSH_COLOURS = {True: MASK_COLOURS["gm"], False: MASK_COLOURS["wm"],
                 None: ERASER_COLOUR}       # None = Remove tissue
DEFAULT_MASK_OPACITY = 35

# the kept span of the range slider
RANGE_SLIDER_COLOUR = "#0d47a1"

CONTOUR_LEGEND = "".join(
    '<span style="color:#%02x%02x%02x">&#9632;</span> %s &nbsp;'
    % (*CONTOUR_COLOURS[key], label)
    for key, label in (("gm_csf", "GM/CSF"), ("gm_wm", "GM/WM"),
                       ("wm_csf", "WM/CSF"))) + "&nbsp;&nbsp;"

# each QC axis gets its own column in the slide list, holding a colour square:
# nothing for the default tier, orange for a concern, red for a failure
QC_TIER_COLOURS = (None, "#fb8c00", "#d32f2f")
QC_ICON_SIZE = 11

# slide-list columns: import glyph, ROI count, manual-annotation tick, name,
# then one per QC axis. The glyphs get columns of their own so the names line up
COL_STATUS, COL_ROIS, COL_MANUAL, COL_NAME = 0, 1, 2, 3
COL_QC = {key: COL_NAME + 1 + i for i, (key, _, _) in enumerate(prj.QC_AXES)}
# after the QC squares: the slide has a QC comment, whatever its QC verdicts
COL_COMMENT = COL_NAME + 1 + len(prj.QC_AXES)
LIST_HEADERS = ("", "", "", "Slide name", "Quality", "NEUSEG", "Conf.", "")
COMMENT_GLYPH = "\U0001F4AC"
COMMENT_COLOUR = "#6d4c41"

# manual ROI annotations are a read-only reference: a dashed yellow line on a
# thin dark outline, which stays visible on white glass, on DAB and over the
# mask, and reads as different from the red ROIs you draw yourself
MANUAL_COLOUR = "#ffd600"
MANUAL_OUTLINE = "#212121"
MANUAL_WIDTH = 2
# the slide list's mark for a manual file: (text, colour, tooltip line). A
# green tick only when something is drawn; a file that only flags the slide
# as reviewed-with-nothing-to-annotate reads NA instead
# a manual line is hovered when the cursor is this close to it, in screen
# pixels, so it is as easy to hit at any zoom
MANUAL_HOVER_PX = 6

MANUAL_GLYPH_COLOUR = "#2e7d32"
MANUAL_FLAG_COLOUR = "#757575"
MANUAL_MARKS = {
    ap.STATE_DRAWN: ("\u2713", MANUAL_GLYPH_COLOUR, "Has a manual annotation"),
    ap.STATE_FLAGGED: ("NA", MANUAL_FLAG_COLOUR,
                       "Manual annotation holds only NA flags: "
                       "reviewed, nothing to annotate"),
    ap.STATE_EMPTY: ("\u2205", MANUAL_FLAG_COLOUR,
                     "Manual annotation file has no objects"),
    ap.STATE_UNREADABLE: ("!", "#d32f2f",
                          "Manual annotation file could not be read"),
}
MANUAL_BUTTON_STYLE = (
    "QPushButton { background-color: %s; color: %s; font-weight: bold;"
    " padding: 3px 12px; border: 1px solid %s; border-radius: 4px; }"
    "QPushButton:hover { background-color: #ffea00; }"
    "QPushButton:disabled { background-color: #eeeeee; color: #9e9e9e;"
    " border-color: #bdbdbd; }" % (MANUAL_COLOUR, MANUAL_OUTLINE, MANUAL_OUTLINE))

# bad tissue also strikes the name through, so unusable slides read as crossed
# off at a glance. Qt draws a font strikeout in the text colour, which is why
# the name goes red with it.
QC_BAD_TISSUE_COLOUR = "#d32f2f"

# the slide list can be grouped by any one QC axis; groups follow the tiers
ORDER_PROJECT = "Project order"
ORDER_GROUPS = {f"Group by {title}": key for key, title, _ in prj.QC_AXES}

# the one-line tally above the slide list, in sections: import problems, each
# QC axis in panel order (concern before failure), then comments. Entries are
# (glyph, colour, word); a section shows only if one of its counts is nonzero
SUMMARY_IMPORT = ((prj.STATUS_NO_LOG,  "\u26a0", "no _log.pkl"),
                  (prj.STATUS_MISSING, "\u2717", "archive not found"))
SUMMARY_QC = (("quality",    "Quality", (("\u25a0", "usable"), ("\u2298", "bad"))),
              ("neuseg",     "NEUSEG",  (("\u25a0", "minor"),  ("\u25a0", "fail"))),
              ("confidence", "Conf",    (("\u25a0", "medium"), ("\u25a0", "low"))))

# ROI names the app generated itself. Only these are renumbered on delete -
# anything hand-typed is left as the user wrote it.
AUTO_ROI_NAME = re.compile(r"^(GM|WM)_\d+$")

# follows the status glyph on slides that already have ROIs saved
ANNOTATED_GLYPH = "✎"

# half-length of the crosshair arms marking a hovered GMM scatter point, in
# screen pixels so the marker stays the same size at any zoom
HIGHLIGHT_ARM = 9
HIGHLIGHT_WIDTH = 2

# the GMM is fit on every tissue pixel - far too many to plot, so the scatter
# shows a random sample of them, which preserves the shape of the cloud
SCATTER_SAMPLE = 25000

# the posterior runs 0 = white matter to 1 = grey matter, through a pale middle
# so the pixels the model is unsure about stand out as washed rather than mixed
GMM_COLORMAP = LinearSegmentedColormap.from_list(
    "wm_gm", ["#1b7f3b", "#eeeeee", "#6a1b9a"])

# shown at the right-hand end of the navigation toolbar; keep in step with
# keyPressEvent
SHORTCUT_LEGEND = ("A / W / K annotate \u00b7 ESC  cancel \u00b7 H  heatmap \u00b7 "
                   "D / S  density / size \u00b7 M  mask \u00b7 C  contours \u00b7 "
                   "B  brush \u00b7 R  manual ROIs \u00b7 Q  QC \u00b7 "
                   "< >  slide  ")


def thumbnail_microns_per_pixel(log_path):
    """Microns per thumbnail pixel, from a slide's _log.pkl, or None.

    The thumbnail is saved at the slide's thumbnail level, so this is the
    scanner's mpp times that level's downsample. Slides differ - some
    thumbnails are 8x, some 16x - so it is read per slide, never assumed.
    """
    if not log_path or not os.path.exists(log_path):
        return None
    try:
        with open(log_path, "rb") as fp:
            data = pickle.load(fp)
        return float(data["mpp"]) * float(data["ds"][data["thumbnail_level"]])
    except Exception:
        return None


def nearest_part(parts, p, tolerance):
    """The part whose outline passes closest to p, if within tolerance.

    Measured to the line itself rather than tested for inside, since manual
    boxes overlap and many parts are open lines with no inside at all.
    """
    best, best_d = None, tolerance
    p = np.asarray(p, dtype=float)
    for part in parts:
        for ring in part.rings:
            if len(ring) == 1:
                d = np.hypot(*(ring[0] - p))
            else:
                a, b = ring[:-1], ring[1:]
                ab = b - a
                length2 = np.einsum("ij,ij->i", ab, ab)
                t = np.clip(np.einsum("ij,ij->i", p - a, ab)
                            / np.where(length2 == 0, 1, length2), 0, 1)
                d = np.hypot(*(a + t[:, None] * ab - p).T).min()
            if d <= best_d:
                best, best_d = part, d
    return best


def manual_state(path):
    """The state of a slide's manual file, or None if it has none.

    Reading the file is cheap but the list asks on every refresh, so the
    answer is kept until the file itself changes.
    """
    if path is None:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return _manual_state(path, stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=4096)
def _manual_state(path, mtime, size):
    return ap.file_state(path)


@functools.lru_cache(maxsize=8)
def chip_icon(colour):
    """One small square, or an empty one of the same size.

    The blank keeps the space reserved, so a row without a chip does not
    shift its text out of line with the rows that have one. Cached, since
    there are only a handful of colours.
    """
    pixmap = QPixmap(QC_ICON_SIZE, QC_ICON_SIZE)
    pixmap.fill(Qt.transparent)
    if colour:
        qp = QPainter(pixmap)
        qp.setPen(QPen(QColor("#6b6b6b"), 1))
        qp.setBrush(QColor(colour))
        qp.drawRect(1, 1, QC_ICON_SIZE - 3, QC_ICON_SIZE - 3)
        qp.end()
    return QIcon(pixmap)


def entry_tooltip(entry, n_annotations, qc=prj.QC_EMPTY, manual=None):
    """Everything known about one slide, shown on hovering any of its cells."""
    _, status = ENTRY_STATUS_DISPLAY[entry.status]
    lines = [f"{title}: {qc[key]}" for key, title, _ in prj.QC_AXES
             if prj.qc_tier(qc, key)]
    if manual:
        lines.append(MANUAL_MARKS[manual][2])
    if qc.get("comments"):
        lines.append(f"Comments: {qc['comments']}")
    lines += [status,
              f"{n_annotations} ROI(s) saved" if n_annotations else "no ROIs yet",
              entry.npz_path]
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# 2. Canvas
# ---------------------------------------------------------------------------

class Canvas(QLabel):
    """The slide image plus the annotation overlay drawn on top of it."""

    # after every paint, so the rotation dial can follow the scale bar
    painted = Signal()

    def __init__(self, mask):
        super().__init__()
        self.point = None           # cursor position in image coordinates
        self.idx = None             # index of the snapped contour vertex
        self.poly = None            # contour the cursor is snapped to
        self.annotations = []
        self.current_annotation = None
        self.radius = 5
        self.vertex_radius = 10
        self.scale_factor = 1.0
        self.min_hover_distance = 30 + self.vertex_radius

        self.mask = mask            # combined tissue/WM mask, values 0/1/2
        self.gm_polys = []
        self.highlight = None       # set from the GMM window's hover
        self.is_annotating = False  # picks the cursor shape
        self.heatmap_legend = None  # (title, low, high) while the heatmap is on
        # microns per thumbnail pixel, from the slide's log; approximate when
        # the log is missing and the usual 16x thumbnail is assumed
        self.microns_per_pixel = None
        self.microns_approximate = False
        self.selected = set()       # indices highlighted from the ROI list
        self.brush_radius = None    # brush size in image pixels, None when it is off
        self.brush_gm = True        # which side the brush paints, for its colour
        self.manual_parts = []      # manual annotation parts to draw, thumbnail px
        self.show_manual = True
        self.manual_hover = None    # the part under the cursor, and where it is
        self.hover_pos = None
        # degrees clockwise the slide is shown at. A view setting only:
        # everything is still drawn in image coordinates, through the
        # transform below, so ROIs, masks and files never move
        self.rotation = 0.0
        self.image_size = (0, 0)    # the zoomed image before it is turned
        self.slide_pixmap = None
        self.scale_bar_box = None   # where the scale bar was last drawn

    @staticmethod
    def rotated_size(w, h, degrees):
        """The bounding box of a w x h rectangle turned by degrees."""
        c, s = abs(math.cos(math.radians(degrees))), abs(math.sin(math.radians(degrees)))
        return int(math.ceil(w * c + h * s - 1e-6)), int(math.ceil(w * s + h * c - 1e-6))

    def set_slide_image(self, image):
        """The zoomed, unturned slide to draw. It is turned as it is painted,
        and only the part on screen is drawn, so turning costs no re-render."""
        self.slide_pixmap = QPixmap.fromImage(image)
        self.image_size = (image.width(), image.height())

    def layout_size(self, viewport):
        """How big the canvas should be inside a viewport of this size.

        Never smaller than the viewport, so the legends always sit in its
        corners and the slide is centred by the transform. Once turned, the
        slide gets a square as wide as its diagonal, which holds it at every
        angle: the canvas then keeps one size however far it is turned, so
        nothing shifts or rescrolls while the dial is dragged.
        """
        w, h = self.image_size
        if self.rotation:
            w = h = int(math.ceil(math.hypot(w, h)))
        return QSize(max(w, viewport.width()), max(h, viewport.height()))

    def image_transform(self):
        """Zoomed image pixels -> canvas pixels: the slide centred on the
        canvas and turned about its own centre."""
        w, h = self.image_size
        cx, cy = self.width() / 2, self.height() / 2
        if not self.rotation:
            # whole pixels upright, so the slide is drawn sharp
            return QTransform.fromTranslate(int(cx - w / 2), int(cy - h / 2))
        t = QTransform()
        t.translate(cx, cy)
        t.rotate(self.rotation)
        t.translate(-w / 2, -h / 2)
        return t
        w, h = self.image_size
        bw, bh = self.rotated_size(w, h, self.rotation)
        t.translate(bw / 2, bh / 2)
        t.rotate(self.rotation)
        t.translate(-w / 2, -h / 2)
        return t

    def reset_annotations(self):
        self.annotations = []
        self.current_annotation = None
        self.update()

    # -- ROI construction ---------------------------------------------------

    @staticmethod
    def _cast_ray(mask, ctr, theta, direction, csf, wm):
        """Step outward from `ctr` along `theta` until a boundary is crossed.

        Returns the (csf, wm) pair updated with whichever boundary was hit
        first; already-found boundaries are left alone so the opposite ray can
        fill in the other one.
        """
        h, w = mask.img.shape[:2]
        r = 0
        while True:
            r += direction
            x = int(r * np.cos(theta) + ctr[0])
            y = int(r * np.sin(theta) + ctr[1])
            if not (0 <= x < w and 0 <= y < h):
                return csf, wm
            if csf is None and mask.img[y, x] == BACKGROUND:
                return (x, y), wm
            if wm is None and mask.img[y, x] == WHITE_MATTER:
                return csf, (x, y)

    def get_shortest(self, gm, ctr, n_angles=360):
        """Find the shortest CSF-to-WM chord through `ctr`.

        Sweeps rays through a half turn, casting both ways along each so a
        chord is found even when `ctr` sits off-centre in the ribbon, and keeps
        the shortest - the local cortical thickness.
        """
        dists, pts = [], []
        for theta in np.linspace(0, np.pi, n_angles):
            csf, wm = self._cast_ray(gm, ctr, theta, +1, None, None)
            csf, wm = self._cast_ray(gm, ctr, theta, -1, csf, wm)
            if csf is None or wm is None:
                continue
            dists.append(np.sqrt((csf[0] - wm[0]) ** 2 + (csf[1] - wm[1]) ** 2))
            pts.append([csf, wm])

        return pts[np.argmin(dists)]

    @staticmethod
    def _nearest_contour(polys, p0, p1):
        """Pick the contour closest to both points, and the vertices nearest each.

        Scoring on the summed distance keeps the pair on a single contour, so an
        ROI never straddles two disconnected pieces of cortex.
        """
        dists, idxs = [], []
        for poly in polys:
            d0 = np.sqrt((poly[:, 0] - p0[0]) ** 2 + (poly[:, 1] - p0[1]) ** 2)
            d1 = np.sqrt((poly[:, 0] - p1[0]) ** 2 + (poly[:, 1] - p1[1]) ** 2)
            idxs.append([np.argmin(d0), np.argmin(d1)])
            dists.append(np.min(d0) + np.min(d1))

        best = np.argmin(dists)
        return polys[best], idxs[best][0], idxs[best][1]

    def get_roi(self, gm, ctr, l):
        """Build a GM ROI from a single click at `ctr`, `l` pixels to each side.

        Walks out laterally from the click, measures the cortical ribbon at both
        shoulders, then snaps those four points onto the GM contours to get the
        vertex range each boundary should follow.
        """
        # the spine of the ROI: the cortical thickness at the click itself
        csf, wm = self.get_shortest(gm, ctr)

        # step perpendicular to the spine to find the ROI's lateral extent
        th = np.arctan2((wm[1] - csf[1]), (wm[0] - csf[0]))
        thp = th + np.pi / 2
        p0 = (-l * np.cos(thp) + ctr[0], -l * np.sin(thp) + ctr[1])
        p1 = (l * np.cos(thp) + ctr[0], l * np.sin(thp) + ctr[1])

        # the ribbon at each shoulder gives the ROI's four corners
        csf0, wm0 = self.get_shortest(gm, p0)
        csf1, wm1 = self.get_shortest(gm, p1)

        # snap the corners onto the traced contours so the boundaries can follow
        # the real tissue edge rather than a straight line
        csf_poly, csf_idx_0, csf_idx_1 = self._nearest_contour(self.gm_polys, csf0, csf1)
        wm_poly, wm_idx_0, wm_idx_1 = self._nearest_contour(self.gm_polys, wm0, wm1)

        return csf_poly, csf_idx_0, csf_idx_1, wm_poly, wm_idx_0, wm_idx_1

    def select_point(self):
        """Commit the cursor position as the next control point of the ROI."""
        a = self.current_annotation
        if a is None or self.point is None:
            return

        if a.is_gm:
            # one click is enough: the whole GM ROI is derived from the masks
            # the width is in microns; this slide's own scale turns it into
            # thumbnail pixels, the same scale the scale bar is drawn with
            half_width = self.gm_width // (2 * self.microns_per_pixel)
            csf_poly, csf0, csf1, wm_poly, wm0, wm1 = self.get_roi(
                self.mask, (self.point.x(), self.point.y()), l=half_width)

            a.csf_poly, a.csf0_idx, a.csf1_idx = csf_poly, csf0, csf1
            a.csf0 = QPoint(*csf_poly[csf0])
            a.csf1 = QPoint(*csf_poly[csf1])

            a.wm_poly, a.wm0_idx, a.wm1_idx = wm_poly, wm0, wm1
            a.wm0 = QPoint(*wm_poly[wm0])
            a.wm1 = QPoint(*wm_poly[wm1])

            a.done = True

        elif a.is_wm:
            # deep WM is drawn by hand, one corner per click
            for attr in ("wm0", "wm1", "wm2", "wm3"):
                if getattr(a, attr) is None:
                    setattr(a, attr, self.point)
                    a.done = (attr == "wm3")
                    break

        elif a.is_polygon:
            a.add_vertex(self.point)

        elif a.is_seg:
            if a.csf0 is None:
                a.csf0 = Vertex(self.point)
            elif a.csf1 is None:
                a.csf1 = Vertex(self.point)
            elif a.csf2 is None:
                a.csf2 = Vertex(self.point)
            elif a.wm0 is None:
                a.wm0 = Vertex(self.point)
            elif a.wm1 is None:
                a.wm1 = Vertex(self.point)
            elif a.wm2 is None:
                a.wm2 = Vertex(self.point)
                a.done = True

        self.update()

    def check_hovered_vertices(self, p):
        poly_dists = []
        poly_idxs = []
        polys = []
        for a in self.annotations:
            if a.is_polygon or a.is_seg:
                for v in a.vertices:
                    v.is_hovered = False
                a.is_hovered = False
                distances = [v.distance_to(p) for v in a.vertices]
                poly_dists.append(np.min(distances))
                poly_idxs.append(np.argmin(distances))
                polys.append(a)
        if len(polys) == 0:
            return
        if np.min(poly_dists) < self.min_hover_distance:
            idx = np.argmin(poly_dists)
            polys[idx].vertices[poly_idxs[idx]].is_hovered = True
            polys[idx].is_hovered = True
        self.update()

    # -- drawing primitives -------------------------------------------------

    def draw_circle(self, qp, p0):
        if p0 is None:
            return
        qp.drawEllipse(p0 * self.scale_factor, self.radius, self.radius)

    def draw_brush(self, qp, p0):
        """Ring showing exactly which pixels a click would paint.

        Scaled by the zoom, so it covers the same pixels on screen that the stroke will
        set, and left unfilled so the tissue under it stays readable.  Its colour is the
        side being painted, which is what makes G and W visible without reading the dock.
        """
        if p0 is None or self.brush_radius is None:
            return

        qp.save()
        colour = QColor(*BRUSH_COLOURS[self.brush_gm])
        qp.setPen(QPen(colour, 2))
        qp.setBrush(Qt.NoBrush)
        radius = max(2, int(round(self.brush_radius * self.scale_factor)))
        centre = p0 * self.scale_factor
        qp.drawEllipse(centre, radius, radius)

        if self.brush_gm is None:              # Remove tissue: eraser at top right
            draw_eraser(qp, centre.x() + 0.71 * radius + 6,
                        centre.y() - 0.71 * radius - 6, colour)
        qp.restore()

    def draw_manual_annotations(self, qp):
        """The slide's manual annotations: every shape in the file, as is.

        Drawn twice, a wide dark stroke then the dashed yellow one on top, so
        the line has an outline on any background. Closed shapes are outlines
        and open ones polylines; neither is filled, so the tissue shows through.
        """
        if not self.show_manual or not self.manual_parts:
            return
        qp.save()
        qp.setBrush(Qt.NoBrush)
        shapes = []
        for part in self.manual_parts:
            for ring in part.rings:
                polygon = QPolygonF([QPointF(x * self.scale_factor, y * self.scale_factor)
                                     for x, y in ring])
                shapes.append((polygon, part.closed, len(ring) == 1))

        outline = QPen(QColor(MANUAL_OUTLINE), MANUAL_WIDTH + 2)
        dashed = QPen(QColor(MANUAL_COLOUR), MANUAL_WIDTH, Qt.DashLine)
        for pen in (outline, dashed):
            pen.setCapStyle(Qt.FlatCap)
            qp.setPen(pen)
            for polygon, closed, single in shapes:
                if single:
                    qp.drawEllipse(polygon[0], 3, 3)
                elif closed:
                    qp.drawPolygon(polygon)
                else:
                    qp.drawPolyline(polygon)

        # the hovered part: solid and wider, so it stands out from its
        # neighbours where boxes overlap
        hovered = [(poly, closed, single) for (poly, closed, single), part
                   in zip(shapes, (p for p in self.manual_parts for _ in p.rings))
                   if part is self.manual_hover]
        for pen in (QPen(QColor(MANUAL_OUTLINE), MANUAL_WIDTH + 4),
                    QPen(QColor(MANUAL_COLOUR), MANUAL_WIDTH + 1)):
            qp.setPen(pen)
            for polygon, closed, single in hovered:
                if single:
                    qp.drawEllipse(polygon[0], 4, 4)
                elif closed:
                    qp.drawPolygon(polygon)
                else:
                    qp.drawPolyline(polygon)
        qp.restore()

    def draw_manual_label(self, qp):
        """The hovered manual part's name and class, beside the cursor."""
        part = self.manual_hover
        if part is None or self.hover_pos is None or not self.show_manual:
            return
        text = part.name or "(no name)"
        if part.class_name:
            text += f"  \u00b7  {part.class_name}"

        qp.save()
        font = QFont(qp.font())
        font.setBold(True)
        qp.setFont(font)
        metrics = QFontMetrics(font)
        w, h = metrics.horizontalAdvance(text) + 14, metrics.height() + 8
        # below right of the cursor, flipped back inside the visible area
        view = self.visibleRegion().boundingRect()
        x, y = self.hover_pos.x() + 16, self.hover_pos.y() + 16
        if x + w > view.right():
            x = self.hover_pos.x() - 16 - w
        if y + h > view.bottom():
            y = self.hover_pos.y() - 16 - h
        box = QRect(int(x), int(y), int(w), int(h))
        qp.setPen(QPen(QColor(MANUAL_OUTLINE), 1))
        qp.setBrush(QColor(MANUAL_COLOUR))
        qp.drawRoundedRect(box, 4, 4)
        qp.setPen(QColor(MANUAL_OUTLINE))
        qp.drawText(box, Qt.AlignCenter, text)
        qp.restore()

    def draw_line(self, qp, p0, p1):
        if p0 is None or p1 is None:
            return
        qp.drawLine(QLine(p0 * self.scale_factor, p1 * self.scale_factor))

    def draw_curve(self, qp, c):
        for i in range(len(c) - 1):
            self.draw_line(qp, QPoint(*c[i]), QPoint(*c[i + 1]))

    # TODO: arc should be stored somewhere and we just plot it
    def draw_arc(self, qp, poly, i0, i1):
        """Draw the contour arc between two vertices, smoothed where possible."""
        if poly is None or i0 is None or i1 is None or i0 == i1:
            return
        arc = poly.slice_shortest(i0, i1)
        smoothed = sana.interpolate.fit_rotated_polynomial(arc, 3, 10)
        self.draw_curve(qp, arc if smoothed is None else smoothed)

    def draw_crosshair(self, qp, p):
        """A black cross on a white halo, at a fixed screen size.

        Used both for the cursor while inspecting and for the point the GMM
        window is pointing at, so the two read as the same thing.
        """
        if p is None:
            return
        # draw_line scales by the zoom, so undo it to keep a constant size
        arm = int(HIGHLIGHT_ARM / max(self.scale_factor, 1e-6))
        arms = ((QPoint(p.x() - arm, p.y()), QPoint(p.x() + arm, p.y())),
                (QPoint(p.x(), p.y() - arm), QPoint(p.x(), p.y() + arm)))

        # the halo keeps it legible on dark tissue and on the feature heatmap
        for colour, width in ((Qt.white, HIGHLIGHT_WIDTH + 2), (Qt.black, HIGHLIGHT_WIDTH)):
            qp.setPen(QPen(colour, width))
            for a, b in arms:
                self.draw_line(qp, a, b)
        qp.setPen(QPen(Qt.green, self.radius))

    def draw_text(self, qp, x, y, text):
        w = len(text) * self.radius
        h = self.radius
        # placed through the rotation, but drawn upright so it stays readable
        at = qp.transform().map(QPointF((x - w // 2) * self.scale_factor,
                                        (y - h // 2) * self.scale_factor))
        qp.save()
        qp.resetTransform()
        qp.drawText(at, text)
        qp.restore()

    # -- annotation rendering -----------------------------------------------

    # TODO: this should be drawn on the image itself once saved
    # TODO: then reset the image if reseting annotations
    def draw_annotation(self, qp, a, selected=False):
        """Saved ROIs render as a closed red outline; in-progress ones as green
        control points and the edges between them. A selected ROI is drawn in
        cyan so the list and the slide agree on which one is which."""
        if a.saved:
            qp.setPen(QPen(Qt.cyan if selected else Qt.red, self.radius))
            self._draw_saved_annotation(qp, a)
            qp.setPen(QPen(Qt.green, self.radius))
        else:
            self._draw_pending_annotation(qp, a)

    def _draw_saved_annotation(self, qp, a):
        if a.is_gm:
            roi = sana.geo.polygon_like(a.csf_gm_seg, *np.concatenate(
                [a.csf_gm_seg, a.right_wall, a.gm_wm_seg, a.left_wall], axis=0).T)
            self.draw_curve(qp, roi)
            self.draw_text(qp, *roi.get_centroid(), a.name)
        if a.is_wm:
            self.draw_curve(qp, a.wm_roi)
            self.draw_text(qp, *a.wm_roi.get_centroid(), a.name)
        if a.is_polygon:
            self.draw_curve(qp, a.roi)
            for v in a.vertices:
                v.draw(qp, self.scale_factor, self.vertex_radius)
            self.draw_text(qp, *a.roi.get_centroid(), a.name)
        if a.is_seg:
            roi = sana.geo.polygon_like(a.csf_gm_seg, *np.concatenate(
                [a.csf_gm_seg, a.right_wall, a.gm_wm_seg, a.left_wall], axis=0).T)
            self.draw_curve(qp, roi)
            for v in a.vertices:
                v.draw(qp, self.scale_factor, self.vertex_radius)
            self.draw_text(qp, *roi.get_centroid(), a.name)

    def _draw_pending_annotation(self, qp, a):
        if a.is_gm:
            for p in (a.csf0, a.csf1, a.wm0, a.wm1, a.wm2, a.wm3):
                self.draw_circle(qp, p)

            # the two side walls
            self.draw_line(qp, a.csf0, a.wm0)
            self.draw_line(qp, a.csf1, a.wm1)

            # CSF and GM/WM boundaries follow a contour when one was snapped to
            if a.csf_poly is not None:
                self.draw_arc(qp, a.csf_poly, a.csf0_idx, a.csf1_idx)
            else:
                self.draw_line(qp, a.csf0, a.csf1)

            if a.is_gm and a.wm_poly is not None:
                self.draw_arc(qp, a.wm_poly, a.wm0_idx, a.wm1_idx)
            else:
                self.draw_line(qp, a.wm0, a.wm1)
                
            # the WM box corners
            self.draw_line(qp, a.wm1, a.wm2)
            self.draw_line(qp, a.wm2, a.wm3)
            self.draw_line(qp, a.wm3, a.wm0)

        elif a.is_wm:
            a.draw(qp, self.scale_factor)

        elif a.is_polygon:
            if len(a.vertices) > 0:
                self.draw_line(qp, a.vertices[0].pos, self.point)
                self.draw_line(qp, a.vertices[-1].pos, self.point)
            a.draw(qp, self.scale_factor)

        elif a.is_seg:
            a.draw(qp, self.scale_factor)
            if a.csf0 is None:
                pass
            elif a.csf1 is None:
                pass
            elif a.csf2 is None:
                a.draw_bezier(a.csf0.pos, a.csf1.pos, self.point, qp, self.scale_factor)
            elif a.wm0 is None:
                self.draw_line(qp, a.csf1.pos, self.point)
            elif a.wm1 is None:
                self.draw_line(qp, a.csf0.pos, self.point)
            elif a.wm2 is None:
                a.draw_bezier(a.wm0.pos, a.wm1.pos, self.point, qp, self.scale_factor)

    def _draw_rubber_band(self, qp, a):
        """Draw the edge that follows the cursor for the next unplaced point."""
        if a.is_gm:
            # first wall
            if a.csf0 is not None and a.wm0 is None:
                self.draw_line(qp, a.csf0, self.point)

            # CSF boundary
            if a.csf0 is not None and a.wm0 is not None and a.csf1 is None:
                if a.csf_poly is not None:
                    self.draw_arc(qp, a.csf_poly, a.csf0_idx, self.idx)
                else:
                    self.draw_line(qp, a.csf0, self.point)

            # second wall
            if a.csf1 is not None and a.wm1 is None:
                self.draw_line(qp, a.csf1, self.point)

            # GM/WM boundary
            if a.wm0 is not None and a.csf1 is not None and a.wm1 is None:
                if a.wm_poly is not None:
                    self.draw_arc(qp, a.wm_poly, a.wm0_idx, self.idx)
                else:
                    self.draw_line(qp, a.wm0, self.point)

            # the adjacent WM box hanging off the GM/WM boundary
            if a.is_wm and a.wm1 is not None and a.wm2 is None:
                self.draw_line(qp, a.wm1, self.point)
            if a.is_wm and a.wm2 is not None and a.wm3 is None:
                self.draw_line(qp, a.wm2, self.point)
                self.draw_line(qp, a.wm0, self.point)

        elif a.is_wm:
            # deep WM box, corner by corner
            if a.wm0 is not None and a.wm1 is None:
                self.draw_line(qp, a.wm0, self.point)
            if a.wm1 is not None and a.wm2 is None:
                self.draw_line(qp, a.wm1, self.point)
            if a.wm2 is not None and a.wm3 is None:
                self.draw_line(qp, a.wm2, self.point)
                self.draw_line(qp, a.wm0, self.point)

    def draw_scale_bar(self, qp):
        """A round-number scale bar, bottom right of what is on screen.

        Anchored to the visible part of the canvas like the heatmap legend, and
        recomputed from the zoom on every paint, so it always reads true.
        """
        self.scale_bar_box = None
        if not self.microns_per_pixel or self.scale_factor <= 0:
            return
        area = self.visibleRegion().boundingRect()
        if area.isEmpty():
            area = self.rect()

        # microns covered by one screen pixel at this zoom
        um_per_px = self.microns_per_pixel / self.scale_factor
        target = SCALE_BAR_TARGET_PX * um_per_px
        exponent = math.floor(math.log10(target))
        length_um = max(m * 10 ** exponent for m in (1, 2, 5)
                        if m * 10 ** exponent <= target)
        length_px = int(round(length_um / um_per_px))

        label = (f"{length_um / 1000:g} mm" if length_um >= 1000
                 else f"{length_um:g} \u00b5m")
        if self.microns_approximate:
            label = "\u2248 " + label

        font = qp.font()
        font.setPointSize(9)
        font.setBold(True)
        metrics = QFontMetrics(font)
        text_w = metrics.horizontalAdvance(label)

        w = max(length_px, text_w) + 20
        h = metrics.height() + SCALE_BAR_THICKNESS + 14
        x = area.right() - w - LEGEND_PAD
        y = area.bottom() - h - LEGEND_PAD
        self.scale_bar_box = QRect(x, y, w, h)

        qp.save()
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor(255, 255, 255, 220))
        qp.drawRoundedRect(x, y, w, h, 5, 5)

        qp.setFont(font)
        qp.setPen(QColor("#222222"))
        qp.drawText(QRect(x, y + 4, w, metrics.height()),
                    Qt.AlignmentFlag.AlignHCenter, label)

        # the bar is centred under its label
        bar_x = x + (w - length_px) // 2
        bar_y = y + h - SCALE_BAR_THICKNESS - 6
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor("#222222"))
        qp.drawRect(bar_x, bar_y, length_px, SCALE_BAR_THICKNESS)
        qp.restore()

    def draw_heatmap_legend(self, qp):
        """Name the channel on screen, with its colour ramp, top right.

        Anchored to the visible part of the canvas rather than the image, so
        it stays in view when zoomed in and scrolled.
        """
        if self.heatmap_legend is None:
            return
        title, low, high = self.heatmap_legend

        area = self.visibleRegion().boundingRect()
        if area.isEmpty():
            area = self.rect()
        w, h = LEGEND_SIZE
        x = area.right() - w - LEGEND_PAD
        y = area.top() + LEGEND_PAD

        qp.save()
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor(255, 255, 255, 220))
        qp.drawRoundedRect(x, y, w, h, 5, 5)

        font = qp.font()
        font.setPointSize(9)
        font.setBold(True)
        qp.setFont(font)
        qp.setPen(QColor("#222222"))
        qp.drawText(QRect(x, y + 3, w, 15), Qt.AlignmentFlag.AlignHCenter, title)

        ramp = QRect(x + 10, y + 21, w - 20, 9)
        # qp.drawImage(ramp, QImage(HEATMAP_LUT_BYTES, 256, 1, 3 * 256,
        #                           QImage.Format.Format_RGB888))
        qp.drawImage(ramp, QImage(HEATMAP_LUT_BYTES, 256, 1, 3 * 256,
                                  QImage.Format.Format_RGB888))
        qp.setPen(QColor("#777777"))
        qp.setBrush(Qt.NoBrush)
        qp.drawRect(ramp)

        font.setBold(False)
        font.setPointSize(7)
        qp.setFont(font)
        qp.setPen(QColor("#333333"))
        labels = QRect(x + 10, y + 32, w - 20, 12)
        qp.drawText(labels, Qt.AlignmentFlag.AlignLeft, low)
        qp.drawText(labels, Qt.AlignmentFlag.AlignRight, high)
        qp.restore()

    def paintEvent(self, event):
        qp = QPainter(self)
        # everything up to the on-screen legends is in image coordinates
        qp.setTransform(self.image_transform())
        if self.slide_pixmap is not None:
            if self.rotation:
                qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            qp.drawPixmap(0, 0, self.slide_pixmap)
            qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)

        # under your own ROIs, which are the ones you are working on
        self.draw_manual_annotations(qp)

        self.default_pen_color = Qt.green
        qp.setPen(QPen(self.default_pen_color, self.radius))
        qp.setBrush(Qt.black)

        for i, annotation in enumerate(self.annotations):
            self.draw_annotation(qp, annotation, selected=i in self.selected)        

        # the cursor shape is the mode indicator: the green ring means a click
        # will place a control point, the crosshair means you are only looking
        if self.point is not None:
            if self.brush_radius is not None:
                self.draw_brush(qp, self.point)
            elif self.is_annotating:
                self.draw_circle(qp, self.point)
            else:
                self.draw_crosshair(qp, self.point)

        # where the GMM window is pointing, when the mouse is over there instead
        self.draw_crosshair(qp, self.highlight)

        a = self.current_annotation
        if a is not None:
            self.draw_annotation(qp, a)
            self._draw_rubber_band(qp, a)

        # last, so they sit above the slide and the annotations. These are
        # anchored to the screen, so they do not turn with the slide
        qp.resetTransform()
        self.draw_heatmap_legend(qp)
        self.draw_scale_bar(qp)
        self.draw_manual_label(qp)
        qp.end()
        self.painted.emit()


# ---------------------------------------------------------------------------
# 3. SlideAnnotator
# ---------------------------------------------------------------------------

class SlideAnnotator(QMainWindow):

    # the pipeline writes one compressed archive per slide instead of a
    # directory of loose .npy/.png files; these are the arrays read from it
    ARRAY_KEYS = {
        "Thumbnail": "thumbnail",
        "Features": "feature_heatmap",
        "GM Mask": "gm_mask",
        "WM Mask": "wm_mask",
        "Tissue Mask": "tissue_mask",
    }

    def __init__(self, project=None, start_idx=0, do_ask_name=True):
        super().__init__()

        style = QApplication.style()
        self.TITLEBAR_HEIGHT = style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight)

        self.scale_factor = 1.0
        self.wheel_delta = 0        # unspent Ctrl+wheel movement, see zoom_by_wheel
        self.source_frame = None

        # set once a project is adopted; no slide is loaded until then
        self.project = None
        self.slide_entry = None
        self.slide_name = None
        self.slide_idx = None
        self.dragging_vertex = False

        # drives the progress bar between the worker's stage reports
        self.progress_timer = QTimer(self)
        self.progress_timer.timeout.connect(self.tick_neuseg_progress)
        self.expected_run_seconds = DEFAULT_RUN_SECONDS
        self.run_start = self.stage_start = 0.0
        self.stage_from, self.stage_to = 0, 100

        # populated per slide by cache_feature_stats
        self.features = None
        self.stored_gm_mask = None
        self.boundaries = {}
        self.gm_bool = self.wm_bool = None
        self.gmm_result = None
        self.gmm_window = None
        self.qc_window = None
        self.manual_window = None
        self.cursor_tracking = False    # whether the cursor marker follows the mouse
        self.pan_from = None            # (start position, scroll values) while dragging
        self.manual_result = None   # the current slide's parsed manual file
        self.manual_error = None    # or why it could not be read
        # set on a new project, so its first import offers manual annotations
        self.offer_manual = False

        # slider position per (slide, channel), for this session only: the
        # window suits one slide's tissue, so it should not follow you to the
        # next one. Nothing is written to the project.
        self.feature_windows = {}
        self.window_key = None
        self.last_gmm_pixel = None
        self.feature_values = {}
        self.feature_limits = {}
        self.segmentation_mask = None

        self.canvas = Canvas(self.segmentation_mask)
        self.canvas.setBackgroundRole(QPalette.ColorRole.Base)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.setVisible(False)
        # always shown, so the viewport never changes size under the slide -
        # a bar coming and going would nudge the view mid-rotation
        for policy in (self.scroll_area.setHorizontalScrollBarPolicy,
                       self.scroll_area.setVerticalScrollBarPolicy):
            policy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setCentralWidget(self.scroll_area)
        # the canvas is sized to the viewport as well as the slide
        self.scroll_area.viewport().installEventFilter(self)

        # turns the view, from the corner of the slide; it floats over the
        # scroll area so it stays put while the slide scrolls under it
        self.rotation_dial = RotationDial(self.scroll_area)
        self.rotation_dial.angle_changed.connect(self.set_view_rotation)
        self.rotation_dial.hide()
        self.canvas.painted.connect(self.place_rotation_dial)

        # scrolling only repaints the strip that comes into view, which would
        # smear the on-screen legend and scale bar; repaint them whole instead
        for bar in (self.scroll_area.horizontalScrollBar(),
                    self.scroll_area.verticalScrollBar()):
            bar.valueChanged.connect(self.canvas.update)

        # tracking on from the start, for hovering manual ROIs; and the open
        # hand, since a left-drag pans until a mode takes the mouse
        for widget in (self, self.canvas, self.scroll_area, self.scroll_area.viewport()):
            widget.setMouseTracking(True)
        self.scroll_area.viewport().setCursor(Qt.OpenHandCursor)

        self.setWindowTitle("SANA ROI Annotator")

        self.init_docks()
        self.init_navigation()
        self.create_actions()
        self.create_menus()

        # after the docks: they set the minimum size the window can honour
        self.init_window_geometry()

        self.is_annotating = False
        self.do_ask_name = do_ask_name

        # hotkeys are routed through a filter, not just keyPressEvent
        QApplication.instance().installEventFilter(self)

        # show before loading so the scroll area has a real size to fit the
        # first slide into
        self.show()
        self.setFocus()

        # everything is done inside a project, so ask for one up front; the
        # window still opens if the user declines, ready for File > New Project
        if project is None:
            project = self.choose_project()
        if project is None:
            self.clear_slide_state()
        else:
            self.set_project(project, start_idx)

    @staticmethod
    def window_geometry(available, minimum):
        """Centred rect at a fixed share and shape, never below `minimum`.

        Split out from the call below so the arithmetic can be checked against
        any screen size without a real window.
        """
        w = available.width() * WINDOW_SCREEN_FRACTION
        h = w / WINDOW_ASPECT

        # take the fraction of whichever dimension binds first, so the shape
        # holds and the window never exceeds the screen
        if h > available.height() * WINDOW_SCREEN_FRACTION:
            h = available.height() * WINDOW_SCREEN_FRACTION
            w = h * WINDOW_ASPECT

        # the docks impose a floor; clamp here rather than letting Qt silently
        # enlarge the window and throw the centring off
        w = max(int(w), minimum.width())
        h = max(int(h), minimum.height())

        return (max(available.x(), available.x() + (available.width() - w) // 2),
                max(available.y(), available.y() + (available.height() - h) // 2),
                w, h)

    def init_window_geometry(self):
        """Open centred on the screen being used, at a fixed share and shape.

        The screen under the cursor, not the primary one, so launching on a
        laptop beside a larger display is sized for the laptop.
        `availableGeometry` is in global coordinates and its origin is not
        (0, 0), so the centring is relative to that origin.
        """
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        self.setGeometry(*self.window_geometry(screen.availableGeometry(),
                                               self.minimumSizeHint()))

    def message_dialog(self, title, text):
        dlg = QMessageBox(self)
        dlg.setWindowTitle(title)
        dlg.setText(text)
        dlg.exec()

    def error_dialog(self, text):
        """Show a modal error box. Used for every user-facing failure."""
        self.message_dialog("Error", text)

    # -- input modes --------------------------------------------------------

    def toggle_mouse_tracking(self, state):
        # moves without a button held only arrive with tracking on, and hovering
        # a manual ROI needs them all the time; `state` now only decides whether
        # the cursor marker follows the mouse
        self.cursor_tracking = state
        for widget in (self, self.canvas, self.scroll_area, self.scroll_area.viewport()):
            widget.setMouseTracking(True)
        # an open hand wherever a left-drag would pan the slide
        self.scroll_area.viewport().setCursor(
            Qt.ArrowCursor if state else Qt.OpenHandCursor)
        self.canvas.setFocus()
        self.canvas.point = None
        self.canvas.update()

    def toggle_is_annotating(self, state=None):
        """Set annotating mode, or flip it when no explicit state is given."""
        self.is_annotating = (not self.is_annotating) if state is None else state
        self.canvas.is_annotating = self.is_annotating
        self.update_mouse_tracking()

    def update_mouse_tracking(self):
        """Qt only delivers mouse moves while tracking is on or a button is
        held, so it has to be on both for annotating and for the GMM plot's
        live marker to follow the cursor over the slide."""
        self.toggle_mouse_tracking(
            self.is_annotating
            or getattr(getattr(self, "brush", None), "active", False)
            or (self.gmm_window is not None and self.gmm_window.isVisible())
            or True
        )

    def eventFilter(self, obj, event):
        """Let the hotkeys fire from anywhere in the main window.

        Lists, spin boxes and combo boxes consume plain letters for their own
        type-ahead, so a key pressed after clicking the project panel never
        reached keyPressEvent. Real text entry still wins - otherwise a comment
        could not contain an "a" - and other windows are left alone.
        """
        if (event.type() == QEvent.Type.Resize
                and obj is self.scroll_area.viewport()):
            self.layout_canvas()

        # Ctrl (Cmd on macOS, which Qt maps onto ControlModifier) plus the wheel
        # zooms.  The filter is installed on the application, so the window has to be
        # checked: otherwise a wheel over another window would zoom this one.
        if (event.type() == QEvent.Type.Wheel
                and event.modifiers() & Qt.ControlModifier
                and isinstance(obj, QWidget) and obj.window() is self):
            return self.zoom_by_wheel(event)
        # Alt (Option on macOS) plus the wheel turns the slide, over the slide only
        if (event.type() == QEvent.Type.Wheel
                and event.modifiers() & Qt.AltModifier
                and isinstance(obj, QWidget) and obj.window() is self
                and self.pointer_on_slide(event)):
            return self.rotate_by_wheel(event)

        # the hotkeys are bare letters; with Ctrl / Cmd / Alt held the key
        # belongs to a menu shortcut (Cmd+Q must quit, not open QC)
        if (event.type() == QEvent.Type.KeyPress
                and not event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier
                                             | Qt.AltModifier)):
            focus = QApplication.focusWidget()
            if (focus is not None and focus.window() is self
                    and not isinstance(focus, QLineEdit)
                    and self.handle_shortcut(event.key())):
                return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        # an angle set in the last moment before quitting is still kept
        self.save_rotation()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        held = event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier | Qt.AltModifier)
        if held or not self.handle_shortcut(event.key()):
            super().keyPressEvent(event)

    def handle_shortcut(self, key):
        """Run the action bound to a key, reporting whether there was one."""
        # < and > step through slides; the unshifted , and . are bound too, so
        # it works whether or not shift is held
        shortcuts = {
            Qt.Key_A: self.start_annotating_gm,
            Qt.Key_W: self.start_annotating_polygon,
            Qt.Key_K: self.start_annotating_seg,
            Qt.Key_H: self.toggle_heatmap,
            Qt.Key_M: self.toggle_mask,
            Qt.Key_C: self.toggle_contours,
            Qt.Key_B: lambda: self.brush.set_active(not self.brush.active),
            Qt.Key_Q: self.show_qc_window,
            Qt.Key_R: self.toggle_manual,
            Qt.Key_D: lambda: self.select_feature(0),
            Qt.Key_S: lambda: self.select_feature(1),
            Qt.Key_Greater: self.load_next_slide,
            Qt.Key_Period: self.load_next_slide,
            Qt.Key_Space: self.load_next_slide,
            Qt.Key_Less: self.load_previous_slide,
            Qt.Key_Comma: self.load_previous_slide,
        }
        # while the brush is on, G and W pick the side it paints.  W starts a WM ROI
        # otherwise, so the binding is modal rather than global.
        if self.brush.active and key in (Qt.Key_G, Qt.Key_W):
            self.brush.set_side(key == Qt.Key_G)
            return True

        if key == Qt.Key_Escape:
            if self.brush.active:
                self.brush.set_active(False)
                return True
            # with nothing being drawn, Esc leaves a zoomed-in ROI view
            if self.canvas.current_annotation is None and self.saved_view is not None:
                self.restore_view()
                return True
            self.toggle_is_annotating(False)
            self.canvas.current_annotation = None
            return True
        if key in shortcuts:
            shortcuts[key]()
            return True
        return False

    # -- saving annotations -------------------------------------------------

    def save_current_annotation(self):
        """Finish the in-progress ROI, prompting for a name if configured to."""
        self.current_saving_annotation = self.canvas.current_annotation
        self.toggle_is_annotating(False)

        if not self.do_ask_name and not self.current_saving_annotation.is_polygon:
            prefix = roi_kind(self.current_saving_annotation)
            self.confirm_save_current_annotation(
                f"{prefix}_{len(self.canvas.annotations)}")
            return

        self.ask_name = QWidget()
        self.ask_name.vlayout = QVBoxLayout()
        self.ask_name.setLayout(self.ask_name.vlayout)

        self.ask_name.name = QLineEdit("")
        self.ask_name.vlayout.addWidget(self.ask_name.name)

        self.ask_name.save = QPushButton("Save")
        self.ask_name.save.pressed.connect(self.confirm_save_current_annotation)
        self.ask_name.vlayout.addWidget(self.ask_name.save)

        self.ask_name.cancel = QPushButton("Cancel")
        self.ask_name.cancel.pressed.connect(self.cancel_save_current_annotation)
        self.ask_name.vlayout.addWidget(self.ask_name.cancel)

        self.ask_name.show()

    def confirm_save_current_annotation(self, roi_name=None):
        if roi_name is None:
            # came from the name prompt rather than an auto-generated name
            self.current_saving_annotation.name = self.ask_name.name.text()
            self.ask_name.hide()
            self.ask_name = None
        else:
            self.current_saving_annotation.name = roi_name

        self.current_saving_annotation.save()
        self.canvas.annotations.append(self.current_saving_annotation)
        self.save_annotations()

        self.zoom_to_annotation(self.current_saving_annotation)

        self.current_saving_annotation = None
        self.canvas.current_annotation = None
        self.refresh_roi_list()

    def cancel_save_current_annotation(self):
        self.current_saving_annotation = None
        self.ask_name.hide()
        self.ask_name = None
        self.canvas.current_annotation = None

    # -- annotation file I/O ------------------------------------------------

    def annotation_path(self):
        """This slide's ROIs, kept inside the project rather than beside the
        archive, so the slide drive is never written to."""
        return self.project.annotation_path(self.slide_entry)

    def annotation_attributes(self):
        """Provenance stamped onto every ROI: who drew it, and when."""
        attr = {
            "author": self.project.user,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        return attr
                

    def save_annotations(self):
        """Write every saved ROI out as GeoJSON.

        A GM ROI is stored as its four boundary curves rather than one closed
        polygon, so downstream sampling can tell CSF from GM/WM from the walls.
        """
        attributes = self.annotation_attributes()
        annotations = []
        for a in self.canvas.annotations:
            if a.is_gm:
                # "type" says how the four curves were made: snapped onto the
                # NEUSEG contours here, vs placed by hand in a ManualSeg below
                gm_attributes = {**attributes, "type": "neuseg"}
                annotations += [
                    a.csf_gm_seg.to_annotation(class_name="CSF", annotation_name=a.name, attributes=gm_attributes),
                    a.right_wall.to_annotation(class_name="R", annotation_name=a.name, attributes=gm_attributes),
                    a.gm_wm_seg.to_annotation(class_name="GM", annotation_name=a.name, attributes=gm_attributes),
                    a.left_wall.to_annotation(class_name="L", annotation_name=a.name, attributes=gm_attributes),
                ]
            if a.is_wm:
                annotations.append(
                    a.wm_roi.to_annotation(class_name="ROI", annotation_name=a.name, attributes=attributes))
            if a.is_polygon:
                annotations.append(
                    a.roi.to_annotation(class_name="ROI", annotation_name=a.name, attributes=attributes))
            if a.is_seg:
                seg_attributes = {**attributes, "type": "manual_seg"}
                csf_attributes = dict(seg_attributes)
                csf_attributes['CP0'] = [a.csf0.pos.x(), a.csf0.pos.y()]
                csf_attributes['CP1'] = [a.csf1.pos.x(), a.csf1.pos.y()]
                csf_attributes['CP2'] = [a.csf2.pos.x(), a.csf2.pos.y()]
                gm_attributes = dict(seg_attributes)
                gm_attributes['CP0'] = [a.wm0.pos.x(), a.wm0.pos.y()]
                gm_attributes['CP1'] = [a.wm1.pos.x(), a.wm1.pos.y()]
                gm_attributes['CP2'] = [a.wm2.pos.x(), a.wm2.pos.y()]
                annotations += [
                    a.csf_gm_seg.to_annotation(class_name="CSF", annotation_name=a.name, attributes=csf_attributes),
                    a.right_wall.to_annotation(class_name="R", annotation_name=a.name, attributes=seg_attributes),
                    a.gm_wm_seg.to_annotation(class_name="GM", annotation_name=a.name, attributes=gm_attributes),
                    a.left_wall.to_annotation(class_name="L", annotation_name=a.name, attributes=seg_attributes),
                ]

        write_annotations(self.annotation_path(), annotations)

        # keep this slide's row in step with what is now on disk. the QC status
        # has to come along: set_row redraws the whole row, so leaving it out
        # would clear the QC fill
        self.refresh_slide_row()

    def load_annotations(self, annotations):
        """Rebuild saved ROIs from GeoJSON, grouping the parts by ROI name."""
        # first-appearance order, not a set: the ROI list is positional now,
        # so an arbitrary order would shuffle which ROI holds which number
        for name in dict.fromkeys(x.annotation_name for x in annotations):
            parts = {x.class_name: x for x in annotations
                     if x.annotation_name == name}
            # a GM ROI needs all four boundary curves to be reconstructable
            if all(k in parts for k in ("CSF", "R", "GM", "L")):
                # the "type" tag decides; files saved before it existed only
                # tell a ManualSeg apart by its control points
                csf_attributes = parts['CSF'].attributes or {}
                seg_type = csf_attributes.get('type')
                if seg_type == 'manual_seg' or (seg_type is None and 'CP0' in csf_attributes):
                    annotation = ManualSeg()
                    annotation.csf0 = Vertex(QPoint(*parts['CSF'].attributes['CP0']))
                    annotation.csf1 = Vertex(QPoint(*parts['CSF'].attributes['CP1']))
                    annotation.csf2 = Vertex(QPoint(*parts['CSF'].attributes['CP2']))
                    annotation.wm0 = Vertex(QPoint(*parts['GM'].attributes['CP0']))
                    annotation.wm1 = Vertex(QPoint(*parts['GM'].attributes['CP1']))
                    annotation.wm2 = Vertex(QPoint(*parts['GM'].attributes['CP2']))
                    annotation.set_vertices()
                    annotation.save()
                else:
                    annotation = Annotation(is_gm=True, is_wm=False)
                annotation.csf_gm_seg = parts["CSF"].to_curve()
                annotation.right_wall = parts["R"].to_curve()
                annotation.gm_wm_seg = parts["GM"].to_curve()
                annotation.left_wall = parts["L"].to_curve()

            if "ROI" in parts:
                annotation = Polygon()
                annotation.name = name
                annotation.saved = True
                annotation.roi = parts["ROI"].to_polygon()
                for xy in annotation.roi.astype(float):                
                    annotation.add_vertex(QPoint(*xy))
                
            annotation.name = name
            annotation.saved = True


            self.canvas.annotations.append(annotation)

        self.refresh_roi_list()
        self.update_mouse_tracking()
        self.canvas.update()

    # -- mouse handling -----------------------------------------------------

    def canvas_point(self, event):
        """The mouse position in canvas pixels, via Qt rather than arithmetic.

        The canvas sits inside a scroll area that is offset by the docks, the
        toolbar and the current scroll position, so `mapFromGlobal` is the only
        thing that stays correct when any of those change.
        """
        return self.canvas.mapFromGlobal(event.globalPosition().toPoint())

    def on_image(self, p):
        """Whether an image point (unscaled) lies on the slide itself, not
        in the corners a turned slide leaves empty."""
        if self.source_frame is None:
            return False
        w, h = self.source_frame.size()[:2]
        return 0 <= p[0] < w and 0 <= p[1] < h

    def event_to_image_coords(self, event):
        """Map a mouse position into unscaled, unrotated image coordinates."""
        p = self.canvas_point(event)
        inverse, _ = self.canvas.image_transform().inverted()
        p = inverse.map(QPointF(p))
        return np.array([p.x(), p.y()]) / self.scale_factor

    def set_cursor_point(self, p, idx=None, poly=None):
        self.canvas.point = None if p is None else QPoint(p[0], p[1])
        self.canvas.idx = idx
        self.canvas.poly = poly
        self.canvas.update()

    def cursor_allowed(self, p):
        """Whether the cursor may be shown here.

        A GM ROI is derived by casting rays through cortex from the click, so a
        click outside GM produces a well-formed but meaningless ROI rather than
        failing. Hiding the cursor there stops that at the source. Only GM is
        restricted; deep WM is drawn corner by corner and needs the freedom.
        """
        a = self.canvas.current_annotation
        if not (self.toggle_is_annotating and a is not None and a.is_gm):
            return True
        if self.gm_bool is None:
            return True

        x, y = int(p[0]), int(p[1])
        h, w = self.gm_bool.shape
        return 0 <= y < h and 0 <= x < w and bool(self.gm_bool[y, x])

    def pointer_on_slide(self, event):
        """Whether the mouse is over the slide's viewport, not a panel."""
        viewport = self.scroll_area.viewport()
        return (self.scroll_area.isVisible() and viewport.rect().contains(
            viewport.mapFromGlobal(event.globalPosition().toPoint())))

    def update_manual_hover(self, event, p):
        """Track which manual ROI is under the cursor, for its name label."""
        canvas = self.canvas
        part = None
        if (canvas.show_manual and canvas.manual_parts and self.pan_from is None
                and self.pointer_on_slide(event)):
            part = nearest_part(canvas.manual_parts, p,
                                MANUAL_HOVER_PX / self.scale_factor)
        # the label follows the cursor, so redraw while over a part too
        if part is not None or canvas.manual_hover is not None:
            canvas.manual_hover = part
            canvas.hover_pos = self.canvas_point(event)
            canvas.update()

    def start_pan(self, event):
        bars = (self.scroll_area.horizontalScrollBar(),
                self.scroll_area.verticalScrollBar())
        self.pan_from = (event.globalPosition(), [b.value() for b in bars])
        self.scroll_area.viewport().setCursor(Qt.ClosedHandCursor)
        self.canvas.manual_hover = None
        self.canvas.update()

    def pan(self, event):
        """Drag the slide: it moves with the mouse, as on a map."""
        start, (x0, y0) = self.pan_from
        delta = event.globalPosition() - start
        self.scroll_area.horizontalScrollBar().setValue(int(x0 - delta.x()))
        self.scroll_area.verticalScrollBar().setValue(int(y0 - delta.y()))

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.pan_from is not None:
            return self.pan(event)

        p = self.event_to_image_coords(event)
        self.update_manual_hover(event, p)

        # tracking is always on for the hover label; the rest follows the
        # mouse only while annotating, brushing or showing the GMM plot
        if not self.cursor_tracking and not event.buttons():
            return

        if not self.dragging_vertex:
            self.canvas.check_hovered_vertices(p)

        if self.brush.move(p):
            return

        if self.dragging_vertex:
            for a in self.canvas.annotations:
                if a.is_hovered:
                    for v in a.vertices:
                        if v.is_hovered:
                            v.set_pos(QPointF(*p))
                            a.save()
                    self.canvas.update()
                    return

        # the cursor itself now shows the location, so the GMM window's marker
        # would just be a second crosshair left behind
        self.canvas.highlight = None
        self.mark_gmm_point(p)

        # while placing GM/WM seeds - and whenever snapping is off - the cursor
        # simply follows the mouse
        if not SNAP_TO_SEGMENTATION:
            self.set_cursor_point(p if self.cursor_allowed(p) else None)
            return

        a = self.canvas.current_annotation
        if a is None:
            return

        # pick which contours the cursor may snap to, based on which control
        # point is being placed next
        if a.is_gm:
            if a.csf0 is None:
                available_polys = self.tissue_polys + self.tissue_holes
            elif a.wm0 is None:
                available_polys = self.wm_polys
            elif a.csf1 is None:
                available_polys = [a.csf_poly]
            elif a.wm1 is None:
                available_polys = [a.wm_poly]
            elif self.annotation_dock.widget.annotate_adjacent_wm.isChecked():
                # the WM box corners must land inside a WM region
                if a.wm2 is None or a.wm3 is None:
                    self.snap_inside_wm(p)
                return
            else:
                return
        elif self.annotation_dock.widget.snap_to_seg.isChecked():
            if a.wm3 is None:
                self.snap_inside_wm(p)
            return
        elif a.is_polygon:
            pass
        elif a.is_seg:
            pass
        else:
            return

        if a.is_gm:
            force_snap = (a.wm0 is None and a.csf0 is not None) or \
                        (a.csf1 is not None and a.wm1 is None)
        else:
            force_snap = False
        if self.annotation_dock.widget.snap_to_seg.isChecked() or force_snap:
            self.snap_to_nearest_vertex(p, available_polys)
        else:
            self.set_cursor_point(p)

    def snap_inside_wm(self, p):
        """Show the cursor only while it is inside a WM region."""
        for poly in self.wm_polys:
            if sana.geo.ray_tracing(p[0], p[1], poly):
                self.set_cursor_point(p)
                return
        self.set_cursor_point(None)

    def snap_to_nearest_vertex(self, p, available_polys):
        """Pull the cursor onto the closest vertex of the candidate contours."""
        idxs, dists = [], []
        for poly in available_polys:
            d = np.sum((p - poly) ** 2, axis=1)
            idxs.append(np.argmin(d))
            dists.append(np.min(d))

        poly_idx = np.argmin(dists)
        poly = available_polys[poly_idx]
        idx = idxs[poly_idx]
        self.set_cursor_point(poly[idx], idx=idx, poly=poly)

    def mousePressEvent(self, event):
        # the middle button always drags the slide, whatever mode is on
        if event.button() == Qt.MiddleButton and self.pointer_on_slide(event):
            return self.start_pan(event)
        if event.button() != Qt.LeftButton:
            if not self.canvas.current_annotation is None and self.canvas.current_annotation.is_polygon:
                if len(self.canvas.current_annotation.vertices) < 2:
                    return

                self.canvas.select_point()
                self.save_current_annotation()

        # if mouse is overlapping with a vertex, allow user to move it around
        for a in self.canvas.annotations:
            if a.is_hovered:
                for v in a.vertices:
                    if v.is_hovered:
                        self.dragging_vertex = True
                return

        # with nothing to place, a left-drag moves the slide - from the grey
        # margin too, so it can be pulled back into view
        if (not self.is_annotating and not self.brush.active
                and self.pointer_on_slide(event)):
            return self.start_pan(event)

        # ignore clicks that land off the image - on a dock, the grey margin,
        # or the empty corners around a turned slide
        if not self.on_image(self.event_to_image_coords(event)):
            return

        # the brush owns the mouse while it is on, so a stroke cannot also drop an
        # ROI control point
        if self.brush.press(self.event_to_image_coords(event)):
            return

        # a click adds a control point, finishing the ROI once it is complete
        if self.is_annotating:
            self.canvas.select_point()
            if self.canvas.current_annotation is None or self.canvas.current_annotation.done:
                self.save_current_annotation()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.pan_from is not None:
            self.pan_from = None
            self.scroll_area.viewport().setCursor(
                Qt.ArrowCursor if self.cursor_tracking else Qt.OpenHandCursor)
            return
        if event.button() == Qt.LeftButton:
            self.dragging_vertex = False            
            self.brush.release()
            self.save_annotations()            

    # -- slide discovery and loading ----------------------------------------

    def set_project(self, project, start_idx=0):
        """Adopt a project and show its slides, loading the first one."""
        self.project = project
        self.refresh_project_panel()
        # after the layout settles, so the dock's width is its real one
        QTimer.singleShot(0, self.fit_project_panel)

        if not project.entries:
            # an empty project is perfectly valid - the user imports next
            self.clear_slide_state()
            return

        # give the user a chance to repoint anything that moved before
        # deciding what is loadable
        if project.missing_entries():
            ResolvePathsDialog(project, self).exec()
            self.refresh_project_panel()

        # start on a slide that is actually there, so one missing archive at
        # the top of the list does not greet the user with an error
        available = [i for i, e in enumerate(project.entries)
                     if os.path.exists(e.npz_path)]
        if not available:
            self.clear_slide_state()
            return self.error_dialog(
                "None of this project's slides are reachable.\n"
                "Is the drive holding them connected?")
        self.load_slide(start_idx if start_idx in available else available[0])

    def refresh_project_panel(self):
        """Repopulate the slide list and the user readout from the project."""
        self.project_dock.widget.set_project(self.project)
        self.update_delete_button()
        self.setWindowTitle(f"SANA ROI Annotator - {self.project.name}")

        # a rebuild drops the highlight; put it back on the slide on screen
        if self.slide_name is not None and self.slide_idx is not None:
            self.select_slide_row(self.slide_idx)
            self.update_navigation_toolbar()

    def change_slide_order(self):
        """Switch the slide list between project order and a QC axis's groups."""
        if self.project is not None:
            self.refresh_project_panel()

    def on_slide_row_changed(self, row):
        """Load the slide behind a clicked row; group headers load nothing."""
        idx = self.project_dock.widget.entry_at(row)
        if idx is not None:
            self.load_slide(idx)

    @property
    def slide_names(self):
        """Entry names, kept as a property so navigation logic is unchanged."""
        return [e.name for e in self.project.entries] if self.project else []

    def select_slide_row(self, idx):
        """Keep the list highlight on the slide being shown, without the
        selection change looping back into another load."""
        panel = self.project_dock.widget
        row = panel.rows.get(idx)
        if row is None:
            return
        panel.slide_list.blockSignals(True)
        panel.slide_list.setCurrentRow(row)
        panel.slide_list.blockSignals(False)

        # setCurrentRow also selects, but with signals blocked nothing told the
        # delete button, which would then contradict what the list shows
        self.update_delete_button()

    def read_slide_arrays(self, path):
        """Pull every array out of the archive in one pass, so the zip is only
        decompressed once."""
        with np.load(path, allow_pickle=True) as z:
            return {name: z[key] for name, key in self.ARRAY_KEYS.items()}

    def clear_slide_state(self):
        """Drop the current slide so a failed load cannot leave stale data up."""
        self.slide_name = None
        self.slide_tb = None
        self.features = None
        self.gm_mask = None
        self.wm_mask = None
        self.tissue_mask = None
        self.stored_gm_mask = None
        self.boundaries = {}
        self.gm_bool = self.wm_bool = None
        self.gm_polys = None
        self.wm_polys = None
        self.tissue_polys = None
        # the brush holds its own copy of the masks, so it has to be told as well
        if getattr(self, "brush", None) is not None:
            self.brush.load_slide()
        self.clear_manual_annotations()
        self.update_ui_actions(False)

    def load_slide(self, idx):
        self.save_rotation()
        self.saved_view = None          # a view to go back to is per slide
        if idx < 0 or idx >= len(self.slide_names):
            return self.error_dialog("Slide index out of bounds")

        entry = self.project.entries[idx]
        if not os.path.exists(entry.npz_path):
            # the drive may be unplugged, or the archive moved since import
            self.slide_idx = idx
            self.select_slide_row(idx)
            self.clear_slide_state()
            return self.error_dialog(
                f"{entry.name} is no longer where the project recorded it.\n\n"
                f"{entry.npz_path}\n\n"
                "Reconnect the drive, or remove the slide from the project.")

        try:
            self.slide_idx = idx
            self.slide_entry = entry
            self.slide_name = self.slide_entry.name

            # a [WARNING] marker beside the archive flags a suspect segmentation,
            # which plot_curves draws in red instead of green
            # the slide's resolution, for the scale bar and the GM width.
            # Without a log the usual 16x thumbnail is assumed, and the scale
            # bar marks itself approximate
            mpp = thumbnail_microns_per_pixel(self.slide_entry.log_path)
            self.canvas.microns_approximate = mpp is None
            self.canvas.microns_per_pixel = (
                mpp or THUMBNAIL_DOWNSAMPLE * MICRONS_PER_PIXEL)

            self.warn_user = os.path.exists(os.path.join(
                os.path.dirname(self.slide_entry.npz_path),
                f'[WARNING]_{self.slide_name}.png'))

            arrays = self.read_slide_arrays(self.slide_entry.npz_path)

            self.slide_tb = sana.image.Frame(arrays["Thumbnail"])

            # the heatmap is stored at thumbnail resolution, so one array
            # serves both the feature overlays and the re-segmenter
            self.features = sana.image.Frame(arrays["Features"])

            # masks may be saved at a coarser resolution than the thumbnail
            self.gm_mask = sana.image.Frame(arrays["GM Mask"].astype(np.uint8))
            self.wm_mask = sana.image.Frame(arrays["WM Mask"].astype(np.uint8))
            self.tissue_mask = sana.image.Frame(arrays["Tissue Mask"].astype(np.uint8))
            self.update_ui_actions(True)
            for mask in (self.tissue_mask, self.gm_mask, self.wm_mask):
                mask.resize(self.slide_tb.size())

            # the archive's own segmentation, kept as the fixed reference that
            # every Run NEUSEG result is measured against. self.gm_mask is
            # replaced by a run; this snapshot is not, so running twice reports
            # the same difference rather than converging on zero
            self.stored_gm_mask = np.asarray(
                self.gm_mask.img).squeeze().astype(bool).copy()

            # TODO: simplify polys
            self.gm_polys, self.gm_holes = self.gm_mask.to_polygons()
            self.wm_polys, self.wm_holes = self.wm_mask.to_polygons()
            self.tissue_polys, self.tissue_holes = self.tissue_mask.to_polygons()

            # tissue + WM gives a single mask with 0=background, 1=GM, 2=WM,
            # which is what the ray casting in Canvas walks
            # TODO: update this again when re-training
            self.segmentation_mask = self.tissue_mask.copy()
            self.segmentation_mask.img += self.wm_mask.img
            self.canvas.mask = self.segmentation_mask

            # the brush adopts this slide, restoring its saved edit if it has one
            self.brush.load_slide()

            self.update_roi_contours()

            # both are derived from the masks, so they are built once here
            # rather than on every redraw
            self.cache_boundaries()
            self.cache_feature_stats()

            # any previous NEUSEG run belongs to the slide we just left. the
            # plot must go with it: its points carry that slide's pixel
            # coordinates, which would land somewhere arbitrary on this one
            # both panels belong to the slide being left
            for window in (self.gmm_window, self.qc_window):
                if window is not None:
                    window.close()
            self.gmm_result = None
            self.last_gmm_pixel = None
            self.canvas.highlight = None
            self.segmentation_window.widget.show_gmm_button.setEnabled(False)
            self.segmentation_window.widget.status.setText("")

        except Exception as e:
            # TODO: save to a logging file/flag for re-annotation
            self.error_dialog(f"Could not load slide data...\n{e}")
            self.clear_slide_state()
            return

        self.canvas.annotations = []
        self.refresh_roi_list()
        if self.is_annotating:
            self.toggle_is_annotating()
        self.update_navigation_toolbar()
        self.select_slide_row(idx)

        # each slide keeps its own window per channel, so this restores what
        # was set here before, or opens at full range the first time
        self.apply_feature_window(self.overlay_dock.widget.feature_combo.currentIndex())

        # the slide comes back turned the way it was left
        self.canvas.rotation = self.project.get_rotation(self.slide_name)
        if self.canvas.rotation > 180:
            self.canvas.rotation -= 360
        self.sync_rotation_controls()

        # kicks off the render chain: source -> overlaid -> plotted -> resized
        self.set_source_frame(self.slide_tb)
        self.update_histogram()

        if os.path.exists(self.annotation_path()):
            self.load_annotations(read_annotations(self.annotation_path()))
        self.load_manual_annotations()

        # fit now, then again once Qt has laid out the dock and toolbar that
        # update_ui_actions just revealed, since those change the viewport
        self.fit_to_window()
        QTimer.singleShot(0, self.fit_to_window)

    def neighbour_slide(self, step):
        """The entry index step rows away in the list as shown, or None.

        Grouped by QC, Previous / Next walk the groups top to bottom rather
        than the project order, so a group can be reviewed in one pass.
        """
        order = self.project_dock.widget.order
        if self.slide_idx not in order:
            return None
        pos = order.index(self.slide_idx) + step
        return order[pos] if 0 <= pos < len(order) else None

    def load_previous_slide(self):
        idx = self.neighbour_slide(-1)
        if idx is not None:
            self.load_slide(idx)

    def load_next_slide(self):
        idx = self.neighbour_slide(+1)
        if idx is not None:
            self.load_slide(idx)

    # -- render chain -------------------------------------------------------
    #
    # Each stage stores its result and calls the next, so any upstream change
    # (new slide, overlay toggle, zoom) repaints everything below it:
    #
    #   source -> overlaid (features) -> plotted (contours) -> resized (zoom)

    def set_source_frame(self, frame):
        self.source_frame = frame
        self.overlay_features()

    def set_overlaid_frame(self, frame):
        self.overlaid_frame = frame
        self.plot_curves()

    def set_plotted_frame(self, frame):
        self.plotted_frame = frame
        self.resize_frame()

    def set_resized_frame(self, frame):
        self.resized_frame = frame
        self.set_current_frame(frame)

    def set_current_frame(self, frame):
        self.current_frame = frame
        self.current_image = self.frame_to_qimage(frame)
        self.render_canvas()

    def render_canvas(self):
        """Hand the zoomed frame to the canvas, which turns it as it paints."""
        self.canvas.set_slide_image(self.current_image)
        self.layout_canvas()
        self.canvas.update()

    def layout_canvas(self):
        """Size the canvas to the slide and the viewport, whichever is bigger."""
        size = self.canvas.layout_size(self.scroll_area.viewport().size())
        if size != self.canvas.size():
            self.canvas.resize(size)

    def frame_to_qimage(self, frame):
        """The frame as a QImage. It borrows the array's memory rather than
        copying it, so the frame is kept alive on self while it is shown."""
        image_array = frame.img
        h, w = image_array.shape[:2]
        if frame.is_rgb():
            fmt = QImage.Format.Format_RGB888
        elif frame.is_binary():
            fmt = QImage.Format.Format_Mono
        else:
            fmt = QImage.Format.Format_Grayscale8

        return QImage(image_array, w, h, image_array.strides[0], fmt)

    # TODO: N/A or flag slide button (reason dropdown or text field)
    # TODO: add flip segmetnations button if the GM/WM cluseters were labeled incorrectly
    # TODO: file -> export local annotations to .zip file (save .zip in file dialog)
    # TODO: create cmap dropdown
    # TODO: flag image for re-segmentation if segmentation is bad, either draw and classify using supervised, or re-init GMM
    def feature_channel_image(self, channel):
        """One feature channel, resized to the thumbnail if it was saved coarser.

        Sized against slide_tb rather than source_frame: the stats are cached
        during load_slide, before the render chain has set a source frame.
        """
        feature = self.features.img[:, :, channel]
        h, w = self.slide_tb.img.shape[:2]
        if feature.shape[:2] != (h, w):
            feature = cv2.resize(feature, (w, h), interpolation=cv2.INTER_LINEAR)
        return feature

    def cache_feature_stats(self):
        """Per-channel tissue values and value range, refreshed on every slide.

        Background is excluded: roughly a third of the heatmap is exact zero
        outside the tissue, which would otherwise dominate both the histogram
        and the slider range.
        """
        tissue = np.squeeze(self.tissue_mask.img) > 0
        self.feature_values, self.feature_limits = {}, {}
        for _, channel in FEATURE_CHANNELS:
            values = self.feature_channel_image(channel)[tissue][::HISTOGRAM_STRIDE]
            self.feature_values[channel] = values
            self.feature_limits[channel] = (
                (float(np.nanmin(values)), float(np.nanmax(values)))
                if values.size else (0.0, 1.0))

    def feature_window(self, channel):
        """Map the 1..1000 sliders onto the real value range of this channel."""
        vmin, vmax = self.feature_limits[channel]
        widget = self.overlay_dock.widget
        lo = vmin + (widget.window.low() - 1) / 999 * (vmax - vmin)
        hi = vmin + (widget.window.high() - 1) / 999 * (vmax - vmin)
        return lo, max(hi, lo + 1e-9)

    @staticmethod
    def blend(base, colour, where, opacity):
        """Alpha blend `colour` over `base` wherever `where` is true.

        float32 rather than the default float64: this runs over every pixel on
        every slider step, and the result is rounded to uint8 anyway.
        """
        alpha = np.where(where, np.float32(opacity), np.float32(0))[:, :, None]
        return np.rint(base * (1.0 - alpha) + colour * alpha).astype(np.uint8)

    def heatmap_layer(self, base, opacity, channel, lo, hi):
        """The feature channel, clipped to the slider window and colourised.

        Blended inside the tissue only, so the background stays clean.
        """
        feature = self.feature_channel_image(channel)
        norm = np.clip((feature - lo) / (hi - lo), 0.0, 1.0)
        #colour = HEATMAP_LUTS[channel][np.rint(255 * norm).astype(np.uint8)]
        colour = HEATMAP_LUT[np.rint(255 * norm).astype(np.uint8)]

        return self.blend(base, colour, np.squeeze(self.tissue_mask.img) > 0, opacity)

    def mask_layer(self, base, opacity):
        """Flat GM and WM fills, in the same colours as their contours."""
        colour = np.zeros_like(base)
        colour[self.gm_bool] = MASK_COLOURS["gm"]
        colour[self.wm_bool] = MASK_COLOURS["wm"]
        return self.blend(base, colour, self.gm_bool | self.wm_bool, opacity)

    def overlay_features(self):
        """Compose the tinted frame: heatmap first, then the masks over it.

        Either layer can be off. The GM/WM contours come from the next stage of
        the render chain, so they always land on top of both.
        """
        if self.features is None:
            return

        widget = self.overlay_dock.widget
        image = self.source_frame.img

        if widget.show_heatmap.isChecked():
            channel = widget.feature_combo.currentIndex()
            # for channel in range(2):
            #     lo, hi = self.feature_window(channel)
            #     image = self.heatmap_layer(image, widget.heatmap_alpha.slider.value() / 100,
            #                             channel, lo, hi)
            #     # the on-canvas key names what is being shown
            #     self.canvas.heatmap_legend = (FEATURE_CHANNELS[channel][0],
            #                                 f"{lo:.4g}", f"{hi:.4g}")
            lo, hi = self.feature_window(channel)
            image = self.heatmap_layer(image, widget.heatmap_alpha.slider.value() / 100,
                                    channel, lo, hi)
            # the on-canvas key names what is being shown
            self.canvas.heatmap_legend = (FEATURE_CHANNELS[channel][0],
                                        f"{lo:.4g}", f"{hi:.4g}")
        else:
            self.canvas.heatmap_legend = None

        if widget.show_mask.isChecked():
            image = self.mask_layer(image, widget.mask_alpha.slider.value() / 100)

        return self.set_overlaid_frame(
            self.source_frame if image is self.source_frame.img
            else sana.image.frame_like(self.source_frame, image))

    def update_histogram(self):
        """Redraw the histogram and the value readout for the current channel."""
        if self.features is None:
            return

        widget = self.overlay_dock.widget
        channel = widget.feature_combo.currentIndex()
        lo, hi = self.feature_window(channel)
        widget.histogram.plot(self.feature_values[channel], lo, hi,
                              FEATURE_CHANNELS[channel][0])
        widget.range_label.setText(f"{lo:.4g} to {hi:.4g}")

    def update_feature_view(self):
        """Redraw the histogram and the overlay after any control changes."""
        if self.features is None:
            return
        self.store_feature_window()
        self.update_histogram()
        self.overlay_features()

    def store_feature_window(self):
        """Remember where the window sits for whatever is on the slider now."""
        if self.window_key is not None:
            slider = self.overlay_dock.widget.window
            self.feature_windows[self.window_key] = (slider.low(), slider.high())

    def apply_feature_window(self, channel):
        """Put this slide and channel's remembered window back, without a redraw."""
        key = (self.slide_name, channel)
        low, high = self.feature_windows.get(key, (1, 1000))

        slider = self.overlay_dock.widget.window
        slider.blockSignals(True)
        slider.set_values(low, high)
        slider.blockSignals(False)
        self.window_key = key

    def select_feature_channel(self):
        """Switching channel swaps in that channel's own remembered window."""
        self.store_feature_window()
        self.apply_feature_window(self.overlay_dock.widget.feature_combo.currentIndex())
        self.update_feature_view()

    def toggle_feature_heatmap(self):
        """Menu action and checkbox are two ways to flip the same switch."""
        widget = self.overlay_dock.widget
        widget.show_heatmap.setChecked(self.show_heatmap_action.isChecked())

    def toggle_heatmap(self):
        box = self.overlay_dock.widget.show_heatmap
        box.setChecked(not box.isChecked())

    def toggle_mask(self):
        box = self.overlay_dock.widget.show_mask
        box.setChecked(not box.isChecked())

    def toggle_contours(self):
        box = self.overlay_dock.widget.show_contours
        box.setChecked(not box.isChecked())

    def toggle_manual(self):
        box = self.overlay_dock.widget.show_manual
        if box.isEnabled():
            box.setChecked(not box.isChecked())

    def set_manual_visible(self, visible):
        self.canvas.show_manual = bool(visible)
        self.canvas.update()

    def select_feature(self, channel):
        """Pick a heatmap channel by key, switching the heatmap on if it is off.

        Direct selection rather than a cycle, so the keys stay meaningful if a
        third channel is ever added, and pressing one twice is a no-op.
        """
        widget = self.overlay_dock.widget
        if channel >= widget.feature_combo.count():
            return
        widget.feature_combo.setCurrentIndex(channel)
        widget.show_heatmap.setChecked(True)

    @staticmethod
    def dilate(mask, iterations=1):
        return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                          iterations=iterations).astype(bool)

    @staticmethod
    def erode(mask):
        """Shrink a mask by one pixel, so `mask & ~erode(mask)` is its rim."""
        return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def cache_boundaries(self):
        """Build the three boundary classes as pixel masks.

        GM and WM partition the tissue, so the tissue rim splits cleanly into
        the two CSF boundaries by asking which mask each rim pixel belongs to.
        Whatever is left of the GM rim is not against background, so it can
        only be against WM.

        Cached because the masks change only when a slide loads or NEUSEG runs,
        while plot_curves is called on every heatmap slider step.
        """
        tissue = np.squeeze(self.tissue_mask.img).astype(bool)
        gm = np.squeeze(self.gm_mask.img).astype(bool)
        wm = np.squeeze(self.wm_mask.img).astype(bool)

        # the whole derivation rests on this, so check it rather than assume it
        assert np.array_equal(gm | wm, tissue), (
            "gm_mask and wm_mask must partition tissue_mask: "
            f"{int((gm & wm).sum())} px in both, "
            f"{int((tissue & ~gm & ~wm).sum())} tissue px in neither, "
            f"{int(((gm | wm) & ~tissue).sum())} px outside the tissue")

        # kept for the cursor test and the mask overlay, both of which run
        # far more often than the masks change
        self.gm_bool, self.wm_bool = gm, wm

        edge = tissue & ~self.erode(tissue)              # tissue against background
        lines = {"gm_csf": edge & gm,                    # ...the GM part of it
                 "wm_csf": edge & wm,                    # ...the WM part of it
                 "gm_wm": (gm & ~self.erode(gm)) & ~edge}  # GM rim facing WM

        # grown to the drawn width once here, not on every redraw
        self.boundaries = {k: self.dilate(v, CONTOUR_WIDTH // 2)
                           for k, v in lines.items()}

    def plot_curves(self):
        """Paint the boundary classes onto the frame, GM/WM last so it wins."""
        # passing the frame straight through also skips an 18 MB copy
        if not self.overlay_dock.widget.show_contours.isChecked():
            return self.set_plotted_frame(self.overlaid_frame)

        img = self.overlaid_frame.img.copy()
        for name in ("gm_csf", "wm_csf", "gm_wm"):
            colour = CONTOUR_WARNING_COLOUR if self.warn_user else CONTOUR_COLOURS[name]
            img[self.boundaries[name]] = colour

        self.set_plotted_frame(sana.image.frame_like(self.source_frame, img))

    def resize_frame(self):
        """Re-render the frame at the current zoom level."""
        w = int(round(self.scale_factor * self.plotted_frame.size()[0]))
        h = int(round(self.scale_factor * self.plotted_frame.size()[1]))

        resized_frame = self.plotted_frame.copy()
        resized_frame.resize(sana.geo.Point(w, h), interpolation=cv2.INTER_LINEAR)

        # the canvas scales annotation coordinates by the same factor
        self.canvas.scale_factor = self.scale_factor
        self.set_resized_frame(resized_frame)

    # -- zoom and window sizing ---------------------------------------------

    def set_scale_factor(self, scale_factor):
        self.scale_factor = scale_factor
        self.resize_frame()

    def zoom_to_pos(self, x, y, rotation=None):
        """Zoom in on a slide point and centre it in the view, first turning
        the view to rotation degrees if one is given.

        The view from before is kept, so Esc can go back to it. Jumping again
        from one ROI to the next keeps the first one, so Esc always returns to
        where you started. A turn made here is a temporary view and is not
        saved as the slide's rotation.
        """
        if self.saved_view is None:
            self.saved_view = self.current_view()
        self.set_scale_factor(1.8)
        if rotation is not None:
            self.set_view_rotation(rotation, persist=False)
        self.centre_on(x, y)

    def zoom_to_annotation(self, annotation):
        """Zoom in on an ROI, turned upright if it is a GM strip."""
        ctr = roi_centre(annotation)
        if ctr is not None:
            self.zoom_to_pos(*ctr, rotation=upright_rotation(annotation))

    def zoom_to_roi(self, item):
        """Double-click in the ROI list: jump to that ROI."""
        row = self.annotation_dock.widget.roi_list.row(item)
        if 0 <= row < len(self.canvas.annotations):
            self.zoom_to_annotation(self.canvas.annotations[row])

    def current_view(self):
        """Zoom, angle and the slide point in the middle of the view."""
        viewport = self.scroll_area.viewport()
        middle = QPointF(self.canvas.mapFrom(viewport, viewport.rect().center()))
        inverse, _ = self.canvas.image_transform().inverted()
        p = inverse.map(middle)
        return (self.scale_factor, self.canvas.rotation,
                p.x() / self.scale_factor, p.y() / self.scale_factor)

    def restore_view(self):
        """Go back to the view from before the last jump to an ROI."""
        view, self.saved_view = self.saved_view, None
        if view is None or self.source_frame is None:
            return
        scale, rotation, x, y = view
        self.set_scale_factor(scale)
        self.set_view_rotation(rotation)
        self.centre_on(x, y)
        self.zoom_in_action.setEnabled(True)
        self.zoom_out_action.setEnabled(True)

    def centre_on(self, x, y):
        """Scroll so a slide point (unzoomed pixels) is in the middle.

        Goes through the canvas transform, so the point lands in the middle
        whatever angle the slide is shown at.
        """
        viewport = self.scroll_area.viewport()
        target = self.canvas.image_transform().map(
            QPointF(x * self.scale_factor, y * self.scale_factor))
        self.scroll_area.horizontalScrollBar().setValue(
            round(target.x() - viewport.width() / 2))
        self.scroll_area.verticalScrollBar().setValue(
            round(target.y() - viewport.height() / 2))

    def zoom_in(self):
        self.set_scale_factor(self.scale_factor * ZOOM_STEP)
        self.update_scroll_bars(ZOOM_STEP)

        too_big = self.current_image.width() > 10000 or self.current_image.height() > 10000
        self.zoom_in_action.setEnabled(not too_big)
        self.zoom_out_action.setEnabled(True)

    def zoom_out(self):
        self.set_scale_factor(self.scale_factor / ZOOM_STEP)
        self.update_scroll_bars(1 / ZOOM_STEP)

        too_small = self.current_image.width() < 100 or self.current_image.height() < 100
        self.zoom_out_action.setEnabled(not too_small)
        self.zoom_in_action.setEnabled(True)

    def zoom_by_wheel(self, event):
        """Zoom a step per wheel notch, and swallow the event so nothing scrolls.

        The deltas are accumulated rather than acted on one at a time: a mouse reports
        120 units per click, but a trackpad sends a stream of small ones, and zooming on
        every one of those would race away.  Going through the actions rather than
        calling zoom_in and zoom_out means the wheel honours the same size limits the
        menu items do.
        """
        delta = event.angleDelta().y()
        if delta == 0:
            return False

        # a reversal starts the count again, so changing direction responds at once
        if delta * self.wheel_delta < 0:
            self.wheel_delta = 0
        self.wheel_delta += delta

        while abs(self.wheel_delta) >= WHEEL_NOTCH:
            step = WHEEL_NOTCH if self.wheel_delta > 0 else -WHEEL_NOTCH
            self.wheel_delta -= step
            action = self.zoom_in_action if step > 0 else self.zoom_out_action
            if action.isEnabled():
                action.trigger()

        return True                 # consumed whether or not it reached a notch

    def reset_zoom(self):
        self.set_scale_factor(1.0)
        self.update_scroll_bars(1)
        self.zoom_in_action.setEnabled(True)
        self.zoom_out_action.setEnabled(True)

    def update_scroll_bars(self, factor):
        for bar in (self.scroll_area.horizontalScrollBar(),
                    self.scroll_area.verticalScrollBar()):
            bar.setValue(int(factor * bar.value()
                             + ((factor - 1) * bar.pageStep() / 2)))

    def fit_to_window(self):
        """Scale the slide so the whole thumbnail fits the current window.

        Only the zoom level changes - the window is never moved or resized, so
        loading a new slide leaves it exactly where the user put it.
        `maximumViewportSize` reports the space available with no scroll bars
        showing, which is what the image will need once it fits.
        """
        if self.source_frame is None:
            return

        viewport = self.scroll_area.maximumViewportSize()
        slide_w, slide_h = self.canvas.rotated_size(
            *self.source_frame.size()[:2], self.canvas.rotation)
        if viewport.width() < 1 or viewport.height() < 1 or slide_w < 1 or slide_h < 1:
            return

        self.set_scale_factor(min(viewport.width() / slide_w,
                                  viewport.height() / slide_h))
        # the slide sits at the canvas centre, so centring the scroll shows it
        for bar in (self.scroll_area.horizontalScrollBar(),
                    self.scroll_area.verticalScrollBar()):
            bar.setValue((bar.minimum() + bar.maximum()) // 2)
        self.zoom_in_action.setEnabled(True)
        self.zoom_out_action.setEnabled(True)

    def rotate_view(self, degrees):
        """Turn the slide on screen by degrees clockwise (negative for
        anticlockwise), or back upright with None."""
        self.set_view_rotation(0.0 if degrees is None
                               else self.canvas.rotation + degrees)

    def set_view_rotation(self, degrees, persist=True):
        """Show the slide turned to an angle, keeping the middle of the view
        on the same spot of tissue.

        Only the view turns: the overlays are drawn through the same rotation
        and clicks are mapped back through it, so ROIs, the brush and every
        saved file stay in the slide's own coordinates. The angle is
        remembered per slide in the project, shortly after it stops changing.
        """
        if self.source_frame is None:
            return
        # kept in (-180, 180], which is what the slider shows
        degrees = round(float(degrees), 2) % 360
        if degrees > 180:
            degrees -= 360
        if degrees == self.canvas.rotation:
            return self.sync_rotation_controls()

        # the image point under the middle of the viewport. Kept, unrounded,
        # for as long as the turning goes on uninterrupted: measuring it again
        # from the whole-pixel scroll each step would let it creep. Any scroll
        # or zoom in between moves the scroll bars, and it is measured afresh
        viewport = self.scroll_area.viewport()
        bars = (self.scroll_area.horizontalScrollBar(),
                self.scroll_area.verticalScrollBar())
        scroll = (tuple(b.value() for b in bars), self.scale_factor)
        if self.rotation_anchor is not None and self.rotation_anchor[0] == scroll:
            anchor = self.rotation_anchor[1]
        else:
            middle = QPointF(viewport.rect().center()) + QPointF(0.5, 0.5)
            middle = QPointF(self.canvas.mapFrom(viewport, QPoint(0, 0))) + middle
            inverse, _ = self.canvas.image_transform().inverted()
            anchor = inverse.map(middle)

        self.canvas.rotation = degrees
        self.layout_canvas()
        self.canvas.update()

        # scroll so that point is back in the middle
        target = self.canvas.image_transform().map(anchor)
        bars[0].setValue(round(target.x() - viewport.width() / 2 - 0.5))
        bars[1].setValue(round(target.y() - viewport.height() / 2 - 0.5))
        self.rotation_anchor = ((tuple(b.value() for b in bars), self.scale_factor),
                                anchor)

        self.sync_rotation_controls()
        if not persist:
            return
        # tied to this slide now, so a switch before the timer fires cannot
        # write the angle onto the next one
        self.pending_rotation = (self.project, self.slide_name, degrees)
        self.rotation_save_timer.start()

    def save_rotation(self):
        """Write the last angle set to the project, if one is waiting."""
        self.rotation_save_timer.stop()
        pending, self.pending_rotation = self.pending_rotation, None
        if pending is not None:
            project, name, degrees = pending
            if project is not None and name:
                project.set_rotation(name, degrees)

    def sync_rotation_controls(self):
        """Show the current angle on the dial."""
        self.rotation_dial.set_angle(self.canvas.rotation)

    def place_rotation_dial(self):
        """Keep the dial in the bottom-right corner of the view, just above
        the scale bar, wherever zoom, scrolling or resizing have put that."""
        dial, canvas = self.rotation_dial, self.canvas
        box = canvas.scale_bar_box
        if box is not None:
            right, bottom = box.right(), box.top() - DIAL_GAP
        else:
            area = canvas.visibleRegion().boundingRect()
            if area.isEmpty():
                return
            right, bottom = area.right() - LEGEND_PAD, area.bottom() - LEGEND_PAD
        at = canvas.mapTo(self.scroll_area,
                          QPoint(right - dial.width() + 1, bottom - dial.height() + 1))
        if at != dial.pos():
            dial.move(at)
        if not dial.isVisible():
            dial.show()
        dial.raise_()

    def rotate_by_wheel(self, event):
        """Alt / Option + wheel turns the slide, smoothly on a trackpad."""
        # some platforms report an Alt-modified wheel as horizontal
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            self.rotate_view(delta / WHEEL_NOTCH * ROTATE_DEGREES_PER_NOTCH)
        return True

    # -- docks, toolbar, menus ----------------------------------------------

    def init_docks(self):
        """Build the three right-hand panels and wire their controls up."""
        # the project panel lives on the left and is always visible, since it
        # is how slides are imported and chosen
        self.project_dock = self.add_dock("Project", ProjectWidget,
                                          area=Qt.DockWidgetArea.LeftDockWidgetArea)
        self.project_dock.show()

        # top to bottom in the order the work is done: annotate, adjust what
        # you can see, recompute, then record a verdict
        self.annotation_dock = self.add_dock("Annotate", AnnotationWidget)
        self.overlay_dock = self.add_dock("Display", OverlayWidget)
        self.brush_dock = self.add_dock("Brush", BrushWidget)
        # re-running NEUSEG is rare, so it keeps out of the stack and opens in
        # a window of its own when asked for
        self.segmentation_window = SegmentationWindow(self)
        self.brush = BrushController(self)

        self.right_docks = (self.annotation_dock, self.overlay_dock,
                            self.brush_dock)

        # either side can be tucked away for more canvas. A collapsed side
        # leaves a slim strip at that edge whose button brings it back
        self.collapsed = {Qt.DockWidgetArea.LeftDockWidgetArea: False,
                          Qt.DockWidgetArea.RightDockWidgetArea: False}
        self.edge_strips = {
            Qt.DockWidgetArea.LeftDockWidgetArea: self.edge_strip(
                Qt.LeftToolBarArea, "\u00bb", "Show the Project panel (Ctrl+[)",
                Qt.DockWidgetArea.LeftDockWidgetArea),
            Qt.DockWidgetArea.RightDockWidgetArea: self.edge_strip(
                Qt.RightToolBarArea, "\u00ab", "Show the tool panels (Ctrl+])",
                Qt.DockWidgetArea.RightDockWidgetArea),
        }
        self.slide_loaded = False

        # stack them rather than letting Qt tab them together
        for above, below in ((self.annotation_dock, self.overlay_dock),
                             (self.overlay_dock, self.brush_dock)):
            self.splitDockWidget(above, below, Qt.Vertical)

        panel = self.project_dock.widget
        panel.add_button.pressed.connect(self.add_slides)
        panel.add_manual_button.pressed.connect(self.add_manual_annotations)
        panel.delete_button.pressed.connect(self.delete_selected_slides)
        panel.slide_list.itemSelectionChanged.connect(self.update_delete_button)
        panel.change_user_button.pressed.connect(self.change_user)
        panel.slide_list.currentRowChanged.connect(self.on_slide_row_changed)
        panel.order_combo.currentIndexChanged.connect(self.change_slide_order)
        panel.slide_list.paths_dropped.connect(self.import_paths)

        overlays = self.overlay_dock.widget
        overlays.show_heatmap.stateChanged.connect(self.update_feature_view)
        overlays.feature_combo.currentIndexChanged.connect(self.select_feature_channel)
        overlays.window.valueChanged.connect(self.update_feature_view)
        overlays.heatmap_alpha.slider.valueChanged.connect(self.overlay_features)
        overlays.show_contours.stateChanged.connect(self.plot_curves)
        overlays.show_mask.stateChanged.connect(self.overlay_features)
        overlays.show_manual.toggled.connect(self.set_manual_visible)
        overlays.mask_alpha.slider.valueChanged.connect(self.overlay_features)

        annotation = self.annotation_dock.widget
        annotation.annotate_gm_button.pressed.connect(self.start_annotating_gm)
        annotation.annotate_wm_button.pressed.connect(self.start_annotating_polygon)
        annotation.annotate_seg_button.pressed.connect(self.start_annotating_seg)
        annotation.snap_to_seg.stateChanged.connect(self.plot_curves)
        annotation.roi_list.itemSelectionChanged.connect(self.select_rois)
        annotation.roi_list.itemDoubleClicked.connect(self.zoom_to_roi)
        annotation.delete_roi_button.pressed.connect(self.delete_selected_rois)

        segmentation = self.segmentation_window.widget
        segmentation.run_button.pressed.connect(self.run_neuseg)
        segmentation.show_gmm_button.pressed.connect(self.show_gmm_window)

    def add_dock(self, name, widget_class, area=Qt.DockWidgetArea.RightDockWidgetArea):
        if area == Qt.DockWidgetArea.LeftDockWidgetArea:
            arrow, tip = "\u00ab", "Hide the Project panel (Ctrl+[)"
        else:
            arrow, tip = "\u00bb", "Hide the tool panels (Ctrl+])"
        dock = DockWidget(name, widget_class, arrow, tip)
        dock.collapse_requested.connect(
            lambda: self.set_side_collapsed(area, True))
        dock.hide()
        dock.setAllowedAreas(area)
        self.addDockWidget(area, dock)
        return dock

    def init_navigation(self):
        self.navigation_toolbar = QToolBar("Slide Navigation")
        self.navigation_toolbar.hide()
        self.navigation_toolbar.setFloatable(False)
        self.navigation_toolbar.setMovable(False)
        self.addToolBar(self.navigation_toolbar)

        self.previous_button = QPushButton("Previous Slide")
        self.previous_button.pressed.connect(self.load_previous_slide)
        self.navigation_toolbar.addWidget(self.previous_button)

        self.current_label = QLabel("")
        self.current_label.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter)
        self.navigation_toolbar.addWidget(self.current_label)

        self.next_button = QPushButton("Next Slide")
        self.next_button.pressed.connect(self.load_next_slide)
        self.navigation_toolbar.addWidget(self.next_button)

        self.pending_rotation = None
        self.rotation_anchor = None     # see set_view_rotation
        self.saved_view = None          # see zoom_to_pos and restore_view
        self.rotation_save_timer = QTimer(self)
        self.rotation_save_timer.setSingleShot(True)
        self.rotation_save_timer.setInterval(ROTATION_SAVE_DELAY_MS)
        self.rotation_save_timer.timeout.connect(self.save_rotation)

        # styled like the lines it describes; enabled only when this slide
        # has a manual annotation
        self.manual_button = QPushButton("Manual ROIs")
        self.manual_button.setToolTip(
            "What was read from this slide's manual annotation file")
        self.manual_button.setStyleSheet(MANUAL_BUTTON_STYLE)
        self.manual_button.setEnabled(False)
        self.manual_button.pressed.connect(self.show_manual_window)
        self.navigation_toolbar.addWidget(self.manual_button)

        # an expanding spacer pushes everything below to the far right
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.navigation_toolbar.addWidget(spacer)

        self.segmentation_button = QPushButton("Segmentation...")
        self.segmentation_button.setToolTip(
            "Re-run NEUSEG and inspect its GMM, in a separate window (Ctrl+Shift+G)")
        self.segmentation_button.pressed.connect(self.show_segmentation_window)
        self.navigation_toolbar.addWidget(self.segmentation_button)

        # accented, because it is the one toolbar control that writes anything
        self.qc_button = QPushButton("QC Check")
        self.qc_button.pressed.connect(self.show_qc_window)
        self.qc_button.setStyleSheet(
            "QPushButton { background-color: %s; color: white; font-weight: bold;"
            " padding: 4px 14px; border: none; border-radius: 4px; }"
            "QPushButton:hover { background-color: #1565c0; }"
            "QPushButton:disabled { background-color: #b0b0b0; }" % RANGE_SLIDER_COLOUR)
        self.navigation_toolbar.addWidget(self.qc_button)


        self.contour_legend = QLabel("   " + CONTOUR_LEGEND)
        self.navigation_toolbar.addWidget(self.contour_legend)

        self.shortcut_label = QLabel(SHORTCUT_LEGEND)
        self.shortcut_label.setStyleSheet("color: gray;")
        self.navigation_toolbar.addWidget(self.shortcut_label)

    def update_navigation_toolbar(self):
        """Show the slide name and grey out navigation at either end."""
        self.current_label.setText(self.slide_name)
        self.current_label.setFont(QFont("Arial", SLIDE_NAME_POINT_SIZE))

        has_previous = self.neighbour_slide(-1) is not None
        self.previous_button.setEnabled(has_previous)
        self.previous_slide_action.setEnabled(has_previous)

        has_next = self.neighbour_slide(+1) is not None
        self.next_button.setEnabled(has_next)
        self.next_slide_action.setEnabled(has_next)

    def create_actions(self):
        self.new_project_action = QAction("New Project...", self, shortcut="Ctrl+N", triggered=self.action_new_project)
        self.open_project_action = QAction("Open Project...", self, shortcut="Ctrl+O", triggered=self.action_open_project)
        self.add_slides_action = QAction("Add Slides...", self, shortcut="Ctrl+I", triggered=self.add_slides)
        self.add_manual_action = QAction("Add Manual Annotations...", self, shortcut="Ctrl+Shift+I", triggered=self.add_manual_annotations)
        self.previous_slide_action = QAction("Open Previous Slide", self, shortcut="Ctrl+<", triggered=self.load_previous_slide, enabled=False)
        self.next_slide_action = QAction("Open Next Slide", self, shortcut="Ctrl+>", triggered=self.load_next_slide, enabled=False)
        self.exit_action = QAction("Exit", self, shortcut="Ctrl+Q", triggered=self.close)
        self.show_left_action = QAction(
            "Show Project Panel", self, shortcut="Ctrl+[", checkable=True,
            triggered=lambda: self.toggle_side(Qt.DockWidgetArea.LeftDockWidgetArea))
        self.show_right_action = QAction(
            "Show Tool Panels", self, shortcut="Ctrl+]", checkable=True,
            triggered=lambda: self.toggle_side(Qt.DockWidgetArea.RightDockWidgetArea))
        for action in (self.show_left_action, self.show_right_action):
            action.setChecked(True)
        self.reset_action = QAction("Reset Annotations", self, shortcut="Ctrl+R", triggered=self.reset_annotations, enabled=False)
        # Ctrl is Cmd on macOS.  A text field with focus still gets its own Cmd+Z, as
        # Qt lets the focused widget claim the shortcut first.
        self.undo_stroke_action = QAction("Undo Brush Stroke", self, shortcut="Ctrl+Z",
                                          triggered=lambda: self.brush.undo())
        self.zoom_in_action = QAction("Zoom In (25%)", self, shortcut="Ctrl+=", enabled=False, triggered=self.zoom_in)
        self.zoom_out_action = QAction("Zoom Out (25%)", self, shortcut="Ctrl+-", enabled=False, triggered=self.zoom_out)
        self.reset_zoom_action = QAction("Reset Zoom", self, shortcut="Ctrl+0", enabled=False, triggered=self.reset_zoom)
        self.fit_action = QAction("Fit to Window", self, shortcut="Ctrl+F", enabled=False, triggered=self.fit_to_window)
        self.rotate_fine_cw_action = QAction("Rotate 1\u00b0 Clockwise", self, shortcut="Ctrl+Alt+Shift+Right", enabled=False, triggered=lambda: self.rotate_view(1))
        self.rotate_fine_ccw_action = QAction("Rotate 1\u00b0 Anticlockwise", self, shortcut="Ctrl+Alt+Shift+Left", enabled=False, triggered=lambda: self.rotate_view(-1))
        self.rotate_reset_action = QAction("Reset Rotation", self, shortcut="Ctrl+Alt+0", enabled=False, triggered=lambda: self.rotate_view(None))
        self.segmentation_action = QAction("Segmentation...", self, shortcut="Ctrl+Shift+G", enabled=False, triggered=self.show_segmentation_window)
        self.show_heatmap_action = QAction("Show Feature Heatmap", self, shortcut="Ctrl+1", enabled=False, checkable=True, triggered=self.toggle_feature_heatmap)

        # Qt maps Ctrl to Command on macOS. Both the bare and the shifted key
        # are bound so Cmd+= and Cmd++ (i.e. Cmd+Shift+=) both zoom in.
        self.zoom_in_action.setShortcuts(["Ctrl+=", "Ctrl++"])
        self.zoom_out_action.setShortcuts(["Ctrl+-", "Ctrl+_"])

    def create_menus(self):
        self.file_menu = QMenu("File", self)
        self.file_menu.addAction(self.new_project_action)
        self.file_menu.addAction(self.open_project_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.add_slides_action)
        self.file_menu.addAction(self.add_manual_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.previous_slide_action)
        self.file_menu.addAction(self.next_slide_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.exit_action)

        self.edit_menu = QMenu("Edit", self)
        self.edit_menu.addAction(self.undo_stroke_action)
        self.edit_menu.addAction(self.reset_action)

        self.view_menu = QMenu("View", self)
        self.view_menu.addAction(self.show_heatmap_action)
        self.view_menu.addAction(self.overlay_dock.toggleViewAction())
        self.view_menu.addAction(self.segmentation_action)
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.show_left_action)
        self.view_menu.addAction(self.show_right_action)

        self.window_menu = QMenu("Window", self)
        self.window_menu.addAction(self.zoom_in_action)
        self.window_menu.addAction(self.zoom_out_action)
        self.window_menu.addAction(self.reset_zoom_action)
        self.window_menu.addSeparator()
        self.window_menu.addAction(self.fit_action)
        self.window_menu.addSeparator()
        self.window_menu.addAction(self.rotate_fine_cw_action)
        self.window_menu.addAction(self.rotate_fine_ccw_action)
        self.window_menu.addAction(self.rotate_reset_action)

        for menu in (self.file_menu, self.edit_menu, self.view_menu, self.window_menu):
            self.menuBar().addMenu(menu)

    def update_ui_actions(self, flag):
        """Enable the slide-dependent actions once a slide is loaded."""
        self.scroll_area.setVisible(flag)
        for action in (self.zoom_in_action, self.zoom_out_action,
                       self.reset_zoom_action, self.fit_action,
                       self.rotate_fine_cw_action, self.rotate_fine_ccw_action,
                       self.rotate_reset_action, self.segmentation_action,
                       self.show_heatmap_action, self.reset_action):
            action.setEnabled(flag)

        # the slide-dependent panels come and go with the slide, unless they
        # have been tucked away; the project panel stays put
        # with no slide the canvas is hidden and the project panel spans the
        # window, so its width only means something once the canvas is back
        appearing = flag and not self.slide_loaded
        self.slide_loaded = flag
        self.apply_side_visibility(Qt.DockWidgetArea.RightDockWidgetArea)
        if appearing:
            QTimer.singleShot(0, self.fit_project_panel)
            QTimer.singleShot(0, self.fit_right_panels)
        if not flag:
            self.segmentation_window.hide()
        self.navigation_toolbar.setVisible(flag)

    # -- collapsible side panels --------------------------------------------

    def edge_strip(self, toolbar_area, arrow, tip, side):
        """The slim bar left at a window edge while that side is collapsed."""
        strip = QToolBar(tip)
        strip.setMovable(False)
        strip.setFloatable(False)
        # kept out of the toolbar right-click menu, where hiding it would
        # strand the panel with no way back but the menu bar
        strip.toggleViewAction().setVisible(False)
        action = QAction(arrow, self, toolTip=tip)
        action.triggered.connect(lambda: self.set_side_collapsed(side, False))
        strip.addAction(action)
        strip.hide()
        self.addToolBar(toolbar_area, strip)
        return strip

    def set_side_collapsed(self, side, collapsed):
        """Tuck one side's panels away, or bring them back."""
        self.collapsed[side] = collapsed
        self.apply_side_visibility(side)
        if side == Qt.DockWidgetArea.RightDockWidgetArea and not collapsed:
            QTimer.singleShot(0, self.fit_right_panels)

    def fit_right_panels(self):
        """Share the right-hand column out by what each panel holds.

        Each panel asks for its contents' height, so none is left half empty
        while another scrolls. When the column is too short for all of them,
        Qt shrinks them in proportion, and the tallest ones scroll.
        """
        docks = [d for d in self.right_docks if d.isVisible()]
        if not docks:
            return
        wanted = [d.widget.sizeHint().height() + d.titleBarWidget().sizeHint().height()
                  for d in docks]
        self.resizeDocks(docks, wanted, Qt.Vertical)

    def toggle_side(self, side):
        self.set_side_collapsed(side, not self.collapsed[side])

    def apply_side_visibility(self, side):
        """Show a side's panels or its edge strip, never both.

        The right-hand panels only exist while a slide is loaded, so with no
        slide neither they nor their strip are shown.
        """
        left = side == Qt.DockWidgetArea.LeftDockWidgetArea
        docks = (self.project_dock,) if left else self.right_docks
        present = left or self.slide_loaded
        for dock in docks:
            dock.setVisible(present and not self.collapsed[side])
        self.edge_strips[side].setVisible(present and self.collapsed[side])
        action = self.show_left_action if left else self.show_right_action
        action.setChecked(not self.collapsed[side])

    def fit_project_panel(self):
        """Widen the Project panel until every slide name shows in full.

        Only ever widens, so a panel the user has made wider stays put, and it
        stops at 30% of the window so the slide keeps most of the room;
        longer names are cut short with an ellipsis instead.
        """
        if self.collapsed[Qt.DockWidgetArea.LeftDockWidgetArea]:
            return
        panel = self.project_dock.widget
        tree = panel.slide_list
        header = tree.header()
        columns = sum(max(tree.sizeHintForColumn(c), header.sectionSizeHint(c))
                      for c in range(tree.columnCount()))
        margins = panel.layout.contentsMargins()
        wanted = (columns + 2 * tree.frameWidth()
                  + tree.verticalScrollBar().sizeHint().width()
                  + margins.left() + margins.right() + 8)
        wanted = min(wanted, int(0.3 * self.width()))
        if wanted > self.project_dock.width():
            self.resizeDocks([self.project_dock], [wanted], Qt.Horizontal)

    # -- actions ------------------------------------------------------------

    # -- projects -----------------------------------------------------------

    def choose_project(self):
        """Startup prompt: begin a project, or pick up an existing one."""
        box = QMessageBox(self)
        box.setWindowTitle("SANA ROI Annotator")
        box.setText("Create a new project, or open an existing one?")
        new_button = box.addButton("New Project...", QMessageBox.AcceptRole)
        open_button = box.addButton("Open Project...", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()

        if box.clickedButton() is new_button:
            return self.new_project()
        if box.clickedButton() is open_button:
            return self.open_project()
        return None

    def new_project(self):
        """Pick a folder, then ask for the user name - the only time it is asked."""
        path = QFileDialog.getExistingDirectory(
            self, caption="Choose a folder for the new project")
        if not path:
            return None
        if prj.Project.is_project(path):
            self.error_dialog("That folder already holds a project.\n"
                              "Use Open Project instead.")
            return None

        user, ok = QInputDialog.getText(self, "New Project",
                                        "User name (Marked in Annotation):")
        if not ok or not user.strip():
            return None

        # the name is written into the manifest, so reopening never re-asks
        self.offer_manual = True
        return prj.Project.create(path, user.strip())

    def open_project(self):
        path = QFileDialog.getExistingDirectory(self, caption="Open Project")
        if not path:
            return None
        try:
            return prj.Project.open(path)
        except Exception as e:
            self.error_dialog(f"Could not open project...\n{e}")
            return None

    def action_new_project(self):
        project = self.new_project()
        if project is not None:
            self.set_project(project)

    def action_open_project(self):
        project = self.open_project()
        if project is not None:
            self.set_project(project)

    def change_user(self):
        """Let whoever is sitting down claim their own ROIs."""
        user, ok = QInputDialog.getText(self, "Change User", "User name:",
                                        text=self.project.user)
        if ok and user.strip():
            self.project.set_user(user.strip())
            self.refresh_project_panel()

    # -- ROIs on this slide -------------------------------------------------

    def refresh_roi_list(self):
        """Rebuild the ROI list from the canvas, keeping the numbering visible."""
        roi_list = self.annotation_dock.widget.roi_list
        roi_list.blockSignals(True)
        roi_list.clear()
        for a in self.canvas.annotations:
            kind = roi_kind(a)
            roi_list.addItem(f"{a.name}    ({kind})")
        roi_list.blockSignals(False)

        self.canvas.selected = set()
        self.update_delete_roi_button()

    def update_delete_roi_button(self):
        widget = self.annotation_dock.widget
        widget.delete_roi_button.setEnabled(bool(widget.roi_list.selectedIndexes()))

    def select_rois(self):
        """Highlight the ROIs picked in the list, on the slide."""
        widget = self.annotation_dock.widget
        self.canvas.selected = {i.row() for i in widget.roi_list.selectedIndexes()}
        self.update_delete_roi_button()
        self.canvas.update()

    def renumber_rois(self):
        """Re-apply sequential names so a delete leaves no gap in the numbering.

        The index is the position in the list, matching how names are handed
        out in the first place. Hand-typed names are skipped.
        """
        for i, a in enumerate(self.canvas.annotations):
            if AUTO_ROI_NAME.match(a.name):
                a.name = f"{roi_kind(a)}_{i}"

    def delete_selected_rois(self):
        """Remove the picked ROIs, renumber the rest, and rewrite the file."""
        widget = self.annotation_dock.widget
        rows = {i.row() for i in widget.roi_list.selectedIndexes()}
        if not rows:
            return

        self.canvas.annotations = [a for i, a in enumerate(self.canvas.annotations)
                                   if i not in rows]
        self.renumber_rois()
        self.save_annotations()      # also refreshes the slide's row
        self.refresh_roi_list()
        self.canvas.update()

    # -- quality control ----------------------------------------------------

    def show_qc_window(self):
        """Open the QC panel for the current slide, prefilled from the sheet."""
        if self.project is None or self.slide_name is None:
            return self.error_dialog("Load a slide first.")

        if self.qc_window is None:
            self.qc_window = QCWindow(self)
            self.qc_window.saved.connect(self.save_qc)

        self.qc_window.set_state(self.slide_name,
                                 self.project.qc_record(self.slide_name))
        self.qc_window.comments.setFocus()
        self.qc_window.show()
        self.qc_window.raise_()

    def save_qc(self):
        """Record the panel's choices and rewrite the sheet, then redraw the row.

        Saved against the slide the panel was opened for, which by now may not
        be the one on screen: changing slide closes the panel after the switch.
        """
        if self.qc_window is None or self.project is None:
            return
        name = self.qc_window.slide_name
        idx = next((i for i, e in enumerate(self.project.entries)
                    if e.name == name), None)
        if idx is None:
            return

        record = self.qc_window.record()
        if record == {**prj.QC_EMPTY, **self.project.qc_record(name)}:
            return      # unchanged, so the sheet is left alone
        self.project.set_qc(name, record)

        panel = self.project_dock.widget
        if panel.grouped:
            # the slide may have changed group, so the whole list is rebuilt
            self.refresh_project_panel()
        else:
            panel.refresh_row(self.project, idx)
            panel.update_summary(self.project)

    def refresh_slide_row(self):
        """Redraw just the current slide's row, with every signal it carries.

        Only one row can have changed, so this avoids rebuilding the list - but
        it must pass all three signals, since set_row redraws the row entirely.
        """
        if self.project is None or self.slide_entry is None:
            return
        self.project_dock.widget.refresh_row(self.project, self.slide_idx)
        self.project_dock.widget.update_summary(self.project)

    # -- removing slides ----------------------------------------------------

    def update_delete_button(self):
        panel = self.project_dock.widget
        panel.delete_button.setEnabled(bool(panel.slide_list.selectedItems()))

    def delete_selected_slides(self):
        """Drop the selected slides, after confirming what will be removed."""
        panel = self.project_dock.widget
        rows = panel.selected_entries()
        entries = [self.project.entries[r] for r in rows]
        if not entries:
            return

        listed = "\n".join("  " + e.name for e in entries[:8])
        more = f"\n  ...and {len(entries) - 8} more" if len(entries) > 8 else ""
        box = QMessageBox(self)
        box.setWindowTitle("Delete slides")
        box.setText(f"Remove {len(entries)} slide(s) from the project?\n\n{listed}{more}")
        box.setInformativeText("Their annotations and QC rows are deleted.\n"
                               "The .npz archives themselves are left untouched.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Yes:
            return

        self.project.remove_entries(entries)
        self.refresh_project_panel()

        # the slide on screen may have just been removed
        if not self.project.entries:
            self.clear_slide_state()
        else:
            self.load_slide(min(rows[0], len(self.project.entries) - 1))

    def add_slides(self):
        """Import every slide under a chosen folder.

        A folder, not files: slides usually sit in a cohort tree, and the
        folder is searched all the way down for .npz / _log.pkl pairs.
        Single files can still be dropped onto the list.
        """
        path = QFileDialog.getExistingDirectory(
            self, caption="Choose a folder of NEUSEG results")
        if path:
            self.import_paths([path])

    def import_paths(self, paths):
        """Add chosen or dropped paths, then say what could not be imported."""
        if self.project is None:
            return self.error_dialog("Create or open a project first.")

        # annotation files dropped on the list go to their own importer
        manual = [p for p in paths if os.path.isfile(p) and ap.is_annotation_file(p)]
        paths = [p for p in paths if p not in manual]
        if manual and not paths:
            return self.add_manual_annotations(manual)

        added, rejected = self.project.add_paths(paths)
        self.refresh_project_panel()
        if added:
            QTimer.singleShot(0, self.fit_project_panel)

        if added or rejected:
            ImportReportDialog(added, rejected, self).exec()

        # jump straight into the first slide if nothing was loaded yet
        if added and self.slide_name is None:
            self.load_slide(self.project.entries.index(added[0]))

        # a new project's first slides: offer the manual annotations now,
        # while the files are fresh in mind. Asked once per project
        if manual or (added and self.offer_manual):
            self.offer_manual = False
            if manual or self.ask_add_manual(len(added)):
                self.add_manual_annotations(manual)

    def ask_add_manual(self, n_added):
        return ManualOfferDialog(n_added, self).exec() == QDialog.Accepted

    # -- manual annotations -------------------------------------------------

    def add_manual_annotations(self, paths=None):
        """Match annotation files to the project's slides and copy them in."""
        if self.project is None:
            return self.error_dialog("Create or open a project first.")
        if not self.project.entries:
            return self.error_dialog("Add slides first: manual annotations "
                                     "are matched to the project's slides.")
        dialog = ManualImportDialog(self.project, paths or [], self)
        if dialog.exec() != QDialog.Accepted:
            return
        for name, source in dialog.chosen().items():
            entry = next(e for e in self.project.entries if e.name == name)
            try:
                self.project.add_manual(entry, source)
            except OSError as e:
                self.error_dialog(f"Could not copy {os.path.basename(source)}...\n{e}")
        self.refresh_project_panel()
        QTimer.singleShot(0, self.fit_project_panel)
        # the slide on screen may have just gained or changed its annotation
        if self.slide_name is not None:
            self.load_manual_annotations()

    def load_manual_annotations(self):
        """Read this slide's manual annotation, if it has one, and show it.

        Shown again on every slide change, whatever R left it at last time.
        """
        # the window stays open across slides, showing the new one's file
        self.clear_manual_annotations(close_window=False)
        path = self.project.manual_path(self.slide_entry) if self.project else None
        if path is None:
            # a window left open from the last slide would describe the
            # wrong file
            if self.manual_window is not None:
                self.manual_window.close()
            self.canvas.update()
            return
        try:
            self.manual_result = ap.parse_file(path, self.slide_entry.log_path)
            self.canvas.manual_parts = self.manual_result.drawn
        except (ap.AnnotationReadError, OSError) as e:
            self.manual_error = str(e)

        box = self.overlay_dock.widget.show_manual
        box.setEnabled(True)
        box.setChecked(True)
        self.canvas.show_manual = True
        self.manual_button.setEnabled(True)
        if self.manual_window is not None and self.manual_window.isVisible():
            self.show_manual_window()
        self.canvas.update()

    def clear_manual_annotations(self, close_window=True):
        self.manual_result = self.manual_error = None
        self.canvas.manual_parts = []
        self.canvas.manual_hover = None
        if getattr(self, "manual_button", None) is not None:
            self.manual_button.setEnabled(False)
            self.overlay_dock.widget.show_manual.setEnabled(False)
        if close_window and self.manual_window is not None:
            self.manual_window.close()

    def show_manual_window(self):
        if self.slide_entry is None or self.project is None:
            return
        path = self.project.manual_path(self.slide_entry)
        if path is None:
            return
        if self.manual_window is None:
            self.manual_window = ManualAnnotationWindow(self)
        self.manual_window.set_state(
            self.slide_name, path, self.project.manual_sources.get(self.slide_name),
            self.manual_result, self.manual_error)
        self.manual_window.show()
        self.manual_window.raise_()

    def reset_annotations(self):
        self.canvas.reset_annotations()
        self.save_annotations()
        self.refresh_roi_list()

    def update_roi_contours(self):
        """Hand the canvas the GM contours a one-click ROI follows.

        Rebuilt whenever the masks change -- slide load, NEUSEG run, brush edit -- so
        an ROI always traces the boundary on screen, not the archive's original.
        Interpolated so the ROI boundaries get smooth vertices.
        """
        self.canvas.gm_polys = (
            [pdnl_sana.interpolate.interp_poly(x) for x in self.gm_polys]
            + [pdnl_sana.interpolate.interp_poly(x) for x in self.gm_holes]
        )

    def start_annotating_gm(self):
        # annotating and painting both own the mouse, so starting an ROI ends brush
        # mode; leaving it also rebuilds the contours from the painted mask
        self.brush.set_active(False)
        self.canvas.current_annotation = Annotation(
            is_gm=True,
            is_wm=self.annotation_dock.widget.annotate_adjacent_wm.isChecked())
        self.canvas.gm_width = self.annotation_dock.widget.gm_width_spinbox.value()
        self.toggle_is_annotating(True)

    def start_annotating_polygon(self):
        self.brush.set_active(False)        
        self.canvas.current_annotation = Annotation(is_gm=False, is_wm=True)
        self.canvas.current_annotation = Polygon()
        self.toggle_is_annotating(True)

    def start_annotating_seg(self):
        self.brush.set_active(False)        
        self.canvas.current_annotation = ManualSeg()
        self.toggle_is_annotating(True)

    # -- running NEUSEG -----------------------------------------------------

    def run_neuseg(self):
        """Recompute the GM/WM segmentation for this slide, off the GUI thread.

        The pipeline reads its scaling parameters from the slide's _log.pkl, so
        a slide imported without one cannot be re-run.
        """
        panel = self.segmentation_window.widget
        if self.slide_entry is None or self.features is None:
            return self.error_dialog("Load a slide first.")
        if not (self.slide_entry.log_path
                and os.path.exists(self.slide_entry.log_path)):
            return self.error_dialog(
                "This slide has no _log.pkl, which NEUSEG needs for its scaling "
                "parameters.\nImport the log beside the .npz and try again.")

        panel.run_button.setEnabled(False)
        panel.progress.setValue(0)
        panel.progress.show()

        # the bar is driven between stage reports, and timed so the next run
        # can predict itself from this one
        self.run_start = self.stage_start = time.time()
        self.stage_text = "Starting..."
        self.stage_from, self.stage_to = 0, NeusegWorker.STAGES[0][0]
        panel.status.setText(self.stage_text)
        self.progress_timer.start(PROGRESS_TICK_MS)

        self.neuseg_worker = NeusegWorker(self.features, self.tissue_mask,
                                          self.slide_tb, self.slide_entry.log_path)
        self.neuseg_worker.progress.connect(self.on_neuseg_progress)
        self.neuseg_worker.finished_ok.connect(self.on_neuseg_finished)
        self.neuseg_worker.failed.connect(self.on_neuseg_failed)
        self.neuseg_worker.start()

    def on_neuseg_progress(self, percent, stage):
        """A real stage boundary: snap to it and re-anchor the interpolation."""
        panel = self.segmentation_window.widget
        panel.progress.setValue(percent)
        panel.status.setText(stage)

        self.stage_text = stage
        self.stage_start = time.time()
        self.stage_from = percent
        # the next stage's start is where this one may creep up to
        starts = [start for start, _ in NeusegWorker.STAGES] + [100]
        following = [v for v in starts if v > percent]
        self.stage_to = following[0] if following else 100

    def tick_neuseg_progress(self):
        """Move the bar between stage reports, and show the time left.

        The GMM fit gives no sub-step feedback, so the position inside a stage
        is inferred from elapsed time. It eases toward the next stage's start
        without reaching it, so a slow run never looks finished early.
        """
        panel = self.segmentation_window.widget
        elapsed = time.time() - self.run_start
        expected = max(self.expected_run_seconds, 1.0)

        # the bar tracks the clock, so it agrees with the time left; the stage
        # bounds keep an overrunning estimate from reaching the next stage
        target = 100 * min(elapsed / expected, 1.0)
        panel.progress.setValue(
            int(min(max(target, self.stage_from), self.stage_to - 1)))

        # the countdown goes in the status label, not on the bar: the native
        # macOS progress bar draws no text, so setFormat is invisible there
        remaining = expected - elapsed
        left = (f"about {int(remaining) // 60}:{int(remaining) % 60:02d} left"
                if remaining >= 1 else "almost done")
        panel.status.setText(f"{self.stage_text}   -   {left}")

    def stop_neuseg_progress(self):
        self.progress_timer.stop()
        self.segmentation_window.widget.progress.hide()

    def on_neuseg_failed(self, message):
        self.stop_neuseg_progress()
        panel = self.segmentation_window.widget
        panel.run_button.setEnabled(True)
        panel.status.setText("Failed")
        self.error_dialog(f"NEUSEG failed...\n{message}")

    def on_neuseg_finished(self, result):
        """Adopt the new masks for this session and report what changed.

        Nothing is written: re-running unchanged code reproduces what the
        archive already holds, so the point of the run is the GMM plot and the
        difference report, not a new file.
        """
        # this run is the best estimate for the next one
        self.expected_run_seconds = time.time() - self.run_start
        self.stop_neuseg_progress()

        panel = self.segmentation_window.widget
        panel.run_button.setEnabled(True)

        # measured against the archive, never against the previous run
        before = self.stored_gm_mask
        after = np.asarray(result["gm_mask"]).squeeze().astype(bool)
        changed = int((before != after).sum()) if before.shape == after.shape else -1
        if changed < 0:
            summary = "Stored segmentation has a different shape"
        elif changed == 0:
            summary = "Matches the stored segmentation exactly"
        else:
            plural = "pixel differs" if changed == 1 else "pixels differ"
            summary = f"{changed:,} {plural} from the stored segmentation"
        panel.status.setText(summary)

        # show the new result on the slide
        self.gm_mask = sana.image.frame_like(self.tissue_mask, after.astype(np.uint8))
        self.wm_mask = sana.image.frame_like(
            self.tissue_mask, np.asarray(result["wm_mask"]).squeeze().astype(np.uint8))
        # the masks changed, so the boundaries drawn from them must be rebuilt
        self.cache_boundaries()

        # these feed ROI snapping, not the drawing
        self.gm_polys, self.gm_holes = self.gm_mask.to_polygons()
        self.wm_polys, self.wm_holes = self.wm_mask.to_polygons()
        self.update_roi_contours()
        self.plot_curves()

        self.gmm_result = result
        panel.show_gmm_button.setEnabled(True)
        self.show_gmm_window()

    # -- the GMM viewer -----------------------------------------------------

    def show_segmentation_window(self):
        if self.slide_loaded:
            self.segmentation_window.open()

    def show_gmm_window(self):
        """Plot a sample of the tissue pixels the GMM was scored on."""
        if self.gmm_result is None:
            return

        tissue = self.gmm_result["tissue"]
        rows, cols = np.nonzero(tissue)
        density = self.feature_channel_image(0)[tissue]
        size = self.feature_channel_image(1)[tissue]
        gm_prob = self.gmm_result["gm_prob"][tissue]

        # a fixed seed keeps the same pixels on screen between openings
        rng = np.random.default_rng(0)
        n = min(SCATTER_SAMPLE, rows.size)
        pick = rng.choice(rows.size, size=n, replace=False)

        if self.gmm_window is None:
            self.gmm_window = GMMWindow(self)
            self.gmm_window.hovered.connect(self.highlight_feature_pixel)
            # deferred: the window still reports itself visible inside closeEvent
            self.gmm_window.closed.connect(
                lambda: QTimer.singleShot(0, self.update_mouse_tracking))
        self.gmm_window.set_data(
            density[pick], size[pick], gm_prob[pick],
            np.stack([rows[pick], cols[pick]], axis=1),
            f"{self.slide_name}  -  {n:,} of {rows.size:,} tissue pixels")
        self.gmm_window.show()
        self.gmm_window.raise_()

        # hovering the slide only reaches mouseMoveEvent while tracking is on
        self.update_mouse_tracking()

    def mark_gmm_point(self, p):
        """The reverse of the hover above: moving over the slide rings the point
        in the GMM plot that this pixel contributed.

        Skipped unless the plot is actually open, and only redrawn when the
        pixel under the mouse changes, so dragging across the slide does not
        queue a redraw per mouse event.
        """
        if self.gmm_result is None or self.gmm_window is None:
            return
        if not self.gmm_window.isVisible():
            return

        # the slide is in thumbnail pixels; the GMM was fit on the heatmap grid
        h, w = self.slide_tb.img.shape[:2]
        fh, fw = self.features.img.shape[:2]
        col = int(p[0] * fw / w)
        row = int(p[1] * fh / h)
        if not (0 <= row < fh and 0 <= col < fw):
            return
        if (row, col) == self.last_gmm_pixel:
            return
        self.last_gmm_pixel = (row, col)

        self.gmm_window.mark_feature(float(self.features.img[row, col, 0]),
                                     float(self.features.img[row, col, 1]))

    def highlight_feature_pixel(self, rowcol):
        """Mark on the slide where a hovered scatter point was measured."""
        # a hover that outlives its slide would point at the wrong place
        if self.gmm_result is None:
            return
        if rowcol is None:
            self.canvas.highlight = None
        else:
            row, col = rowcol
            # the heatmap may be coarser than the thumbnail, so rescale
            h, w = self.slide_tb.img.shape[:2]
            fh, fw = self.features.img.shape[:2]
            self.canvas.highlight = QPoint(int(col * w / fw), int(row * h / fh))
        self.canvas.update()


# ---------------------------------------------------------------------------
# 4. Qt widgets
# ---------------------------------------------------------------------------

class CentredIconDelegate(QStyledItemDelegate):
    """Draws a cell's icon centred, for the icon-only QC columns.

    Qt places item icons at the left edge, which would leave the squares
    hanging off to one side under their headers.
    """

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        # a copy: PySide hands back the option's own icon, which clearing
        # below would empty as well
        icon = QIcon(opt.icon)
        # the background and selection highlight, without the icon
        opt.icon = QIcon()
        opt.features &= ~QStyleOptionViewItem.ViewItemFeature.HasDecoration
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        if not icon.isNull():
            icon.paint(painter, option.rect, Qt.AlignCenter)


class SlideListWidget(QTreeWidget):
    """The project's slide list, which also accepts files dropped onto it.

    A flat tree - no nesting, just columns - addressed by row like a list, so
    the window can treat it as one.
    """

    paths_dropped = Signal(list)
    currentRowChanged = Signal(int)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setRootIsDecorated(False)
        self.setIndentation(0)
        self.setUniformRowHeights(True)
        self.setAllColumnsShowFocus(True)

        self.setColumnCount(len(LIST_HEADERS))
        self.setHeaderLabels(LIST_HEADERS)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionsMovable(False)
        for col in range(len(LIST_HEADERS)):
            header.setSectionResizeMode(
                col, QHeaderView.ResizeMode.Stretch if col == COL_NAME
                else QHeaderView.ResizeMode.ResizeToContents)
        self.headerItem().setToolTip(
            COL_MANUAL, "Manual ROI annotation: \u2713 has ROIs, NA only flagged")
        self.icon_delegate = CentredIconDelegate(self)
        for key, title, _ in prj.QC_AXES:
            self.setItemDelegateForColumn(COL_QC[key], self.icon_delegate)
            self.headerItem().setToolTip(COL_QC[key], title)
            self.headerItem().setTextAlignment(COL_QC[key], Qt.AlignCenter)
        self.headerItem().setText(COL_COMMENT, COMMENT_GLYPH)
        self.headerItem().setToolTip(COL_COMMENT, "Has a QC comment")
        self.headerItem().setTextAlignment(COL_COMMENT, Qt.AlignCenter)

        self.currentItemChanged.connect(
            lambda item, _: self.currentRowChanged.emit(self.row_of(item)))

    # -- row addressing, as on a list ---------------------------------------

    def row_of(self, item):
        return -1 if item is None else self.indexOfTopLevelItem(item)

    def item(self, row):
        return self.topLevelItem(row)

    def count(self):
        return self.topLevelItemCount()

    def setCurrentRow(self, row):
        self.setCurrentItem(self.topLevelItem(row))

    # -- file drops ---------------------------------------------------------

    def dragEnterEvent(self, event):
        # only take file drops; anything else is left to Qt
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    # dragging over the list is accepted on the same terms as entering it
    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()


class ProjectWidget(QWidget):
    """Left-hand panel: who is annotating, and which slides the project holds."""

    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # the user is fixed per project so it is never retyped, but it is shown
        # here so it is obvious who the ROIs will be attributed to
        self.user_layout = QHBoxLayout()
        self.layout.addLayout(self.user_layout)
        self.user_label = QLabel("User: -")
        self.user_layout.addWidget(self.user_label)
        self.change_user_button = QPushButton("Change")
        self.user_layout.addWidget(self.change_user_button)

        add_layout = QHBoxLayout()
        self.layout.addLayout(add_layout)
        self.add_button = QPushButton("Add Slides...")
        add_layout.addWidget(self.add_button)
        self.add_manual_button = QPushButton("Add Annotations...")
        self.add_manual_button.setToolTip(
            "Match manual ROI annotation files (.json / .geojson) to these "
            "slides by name, and copy them into the project")
        add_layout.addWidget(self.add_manual_button)

        # a tally of everything that needs attention, in one line
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setToolTip(
            "\u26a0  no _log.pkl \u00b7 \u2717  archive not found\n"
            "orange \u25a0  concern \u00b7 red \u25a0 / \u2298  failure\n"
            "\U0001F4AC  has a QC comment\n"
            "green \u2713  manual ROIs \u00b7 NA  manual file only flags the "
            "slide (nothing to annotate)")
        self.layout.addWidget(self.summary)

        # project order, or the slides gathered under one QC axis
        order_layout = QHBoxLayout()
        self.layout.addLayout(order_layout)
        order_layout.addWidget(QLabel("Order:"))
        self.order_combo = QComboBox()
        self.order_combo.addItems([ORDER_PROJECT, *ORDER_GROUPS])
        order_layout.addWidget(self.order_combo, 1)

        # entry indices in the order shown, and entry index -> list row. Rows
        # and entries only line up in project order: grouping reorders them
        # and adds header rows
        self.order = []
        self.rows = {}

        # extended selection gives ctrl+A, shift-click and drag for free
        self.slide_list = SlideListWidget()
        self.slide_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.layout.addWidget(self.slide_list)

        self.hint = QLabel("...or drag .npz / _log.pkl files or folders here, "
                           "or .json annotation files")
        self.hint.setWordWrap(True)
        self.layout.addWidget(self.hint)

        # enabled only while something is selected
        self.delete_button = QPushButton("Delete Selected")
        self.delete_button.setEnabled(False)
        self.layout.addWidget(self.delete_button)

    def set_project(self, project):
        """Rebuild the list from the project, one row per slide.

        Signals are blocked while rebuilding so repopulating the list does not
        look like the user picking a different slide.
        """
        self.user_label.setText(f"User: {project.user or '-'}")

        self.slide_list.blockSignals(True)
        self.slide_list.clear()
        self.order, self.rows = [], {}

        axis = self.grouped
        if axis:
            groups = [(option, [i for i, e in enumerate(project.entries)
                                if project.qc_tier(e.name, axis) == tier])
                      for tier, option in enumerate(prj.QC_OPTIONS[axis])]
        else:
            groups = [(None, list(range(len(project.entries))))]

        for label, members in groups:
            if label is not None:
                if not members:
                    continue
                self.add_header(f"{label}  ({len(members)})")
            for idx in members:
                entry = project.entries[idx]
                item = QTreeWidgetItem()
                item.setData(COL_NAME, Qt.UserRole, idx)
                self.slide_list.addTopLevelItem(item)
                self.rows[idx] = self.slide_list.count() - 1
                self.order.append(idx)
                self.refresh_row(project, idx)
        self.slide_list.blockSignals(False)
        self.update_summary(project)

    @property
    def grouped(self):
        """The QC axis the list is grouped by, or None in project order."""
        return ORDER_GROUPS.get(self.order_combo.currentText())

    def add_header(self, text):
        """A bold, unselectable row naming the group below it."""
        item = QTreeWidgetItem([text])
        item.setFlags(Qt.NoItemFlags)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        item.setForeground(0, self.palette().color(QPalette.WindowText))
        self.slide_list.addTopLevelItem(item)
        # spanning is a property of the item's place in the tree, so it can
        # only be set once the item is in it
        item.setFirstColumnSpanned(True)

    def entry_at(self, row):
        """The entry index behind a list row, or None for a header."""
        item = self.slide_list.item(row)
        return None if item is None else item.data(COL_NAME, Qt.UserRole)

    def selected_entries(self):
        """Entry indices of the selected rows, in project order."""
        return sorted(i for i in (item.data(COL_NAME, Qt.UserRole)
                                  for item in self.slide_list.selectedItems())
                      if i is not None)

    def update_summary(self, project):
        """Count the slides and everything flagged on them, nonzero parts only."""
        entries = project.entries

        def count(glyph, colour, n, word=""):
            glyph = f'<span style="color:{colour}">{glyph}</span>' if colour else glyph
            return f"{glyph}{n}" + (f" {word}" if word else "")

        sections = []
        parts = [count(glyph, None, n)
                 for status, glyph, _ in SUMMARY_IMPORT
                 for n in [sum(e.status == status for e in entries)] if n]
        if parts:
            sections.append(" ".join(parts))

        for key, label, tiers in SUMMARY_QC:
            parts = [count(glyph, QC_TIER_COLOURS[tier], n, word)
                     for tier, (glyph, word) in enumerate(tiers, start=1)
                     for n in [sum(project.qc_tier(e.name, key) == tier
                                   for e in entries)] if n]
            if parts:
                sections.append(f"{label}: " + " ".join(parts))


        commented = sum(project.has_comment(e.name) for e in entries)
        if commented:
            sections.append(count(COMMENT_GLYPH, None, commented, "commented"))

        states = [manual_state(project.manual_path(e)) for e in entries]
        parts = [count(text, colour, n, word) if text == "\u2713"
                 else f'<span style="color:{colour}">{text}</span> {n}'
                 for state, word in ((ap.STATE_DRAWN, "manual"),
                                     (ap.STATE_FLAGGED, ""),
                                     (ap.STATE_EMPTY, ""),
                                     (ap.STATE_UNREADABLE, ""))
                 for text, colour, _ in [MANUAL_MARKS[state]]
                 for n in [states.count(state)] if n]
        if parts:
            sections.append(" \u00b7 ".join(parts))

        text = f"<b>{len(entries)}</b> slides"
        if sections:
            text += " &nbsp;" + " &nbsp;|&nbsp; ".join(sections)
        self.summary.setText(text)

    def refresh_row(self, project, idx):
        """Redraw one slide's row from everything the project knows about it."""
        entry = project.entries[idx]
        self.set_row(idx, entry, project.annotation_count(entry),
                     project.qc_record(entry.name),
                     manual_state(project.manual_path(entry)))

    def set_row(self, idx, entry, n_annotations, qc=prj.QC_EMPTY,
                manual=None):
        """Fill in one row. Kept separate so a single slide can be refreshed
        after it is annotated, rather than re-reading every project file.
        idx is the entry's index in the project, not its row in the list."""
        row = self.rows.get(idx)
        item = None if row is None else self.slide_list.item(row)
        if item is None:
            return

        glyph, _ = ENTRY_STATUS_DISPLAY[entry.status]
        item.setText(COL_STATUS, glyph.strip())
        item.setText(COL_ROIS, f"{ANNOTATED_GLYPH}{n_annotations}"
                     if n_annotations else "")
        text, colour, _ = MANUAL_MARKS.get(manual, ("", MANUAL_GLYPH_COLOUR, ""))
        item.setText(COL_MANUAL, text)
        item.setForeground(COL_MANUAL, QColor(colour))
        item.setTextAlignment(COL_MANUAL, Qt.AlignCenter)
        item.setText(COL_NAME, entry.name)

        for key, col in COL_QC.items():
            tier = prj.qc_tier(qc, key)
            # an empty icon clears the square when an axis returns to default
            item.setIcon(col, chip_icon(QC_TIER_COLOURS[tier]) if tier else QIcon())

        # shown on its own, so a comment left without changing any verdict
        # still stands out
        commented = bool((qc.get("comments") or "").strip())
        item.setText(COL_COMMENT, COMMENT_GLYPH if commented else "")
        item.setForeground(COL_COMMENT, QColor(COMMENT_COLOUR))
        item.setTextAlignment(COL_COMMENT, Qt.AlignCenter)

        tip = entry_tooltip(entry, n_annotations, qc, manual)
        for col in range(len(LIST_HEADERS)):
            item.setToolTip(col, tip)

        # bad tissue: struck through, and red because Qt draws the strike in
        # the text colour. An empty brush restores the theme default.
        struck = prj.qc_tier(qc, "quality") == 2
        font = item.font(COL_NAME)
        font.setStrikeOut(struck)
        item.setFont(COL_NAME, font)
        item.setForeground(COL_NAME,
                           QColor(QC_BAD_TISSUE_COLOUR) if struck else QBrush())


class ImportReportDialog(QDialog):
    """What an import brought in, then what it skipped and why.

    Tables rather than a message box, since a dropped cohort folder can bring
    in or skip dozens of files and the reasons are long enough to wrap badly.
    """

    def __init__(self, added, rejected, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import")
        self.resize(900, 520 if added and rejected else 380)
        layout = QVBoxLayout()
        self.setLayout(layout)

        # imported slides, with the log each was paired with. A slide with no
        # log loads but has no scale, so that is said in the row
        layout.addWidget(QLabel(f"Imported <b>{len(added)}</b> slide(s)"
                                + (":" if added else ".")))
        if added:
            table = self.make_table(["Slide", "Archive", "Log"])
            for entry in sorted(added, key=lambda e: e.name):
                log = (os.path.basename(entry.log_path) if entry.log_path
                       else "none found (no scale bar)")
                item = QTreeWidgetItem(
                    [entry.name, os.path.basename(entry.npz_path), log])
                tip = entry.npz_path + (f"\n{entry.log_path}" if entry.log_path else "")
                for col in range(3):
                    item.setToolTip(col, tip)
                table.addTopLevelItem(item)
            self.finish_table(table, sort_col=0)
            layout.addWidget(table, 1)

        if rejected:
            layout.addWidget(QLabel(f"Skipped <b>{len(rejected)}</b> file(s):"))
            # project.py words an incomplete archive as "<problem> - no <arrays>";
            # the two halves get their own columns so the table stays narrow
            table = self.make_table(["File", "Problem", "Missing arrays"])
            for path, why in sorted(rejected, key=lambda r: (r[1], r[0])):
                problem, _, missing = why.partition(" - no ")
                item = QTreeWidgetItem([os.path.basename(path), problem, missing])
                for col in range(3):
                    item.setToolTip(col, f"{path}\n{why}")
                table.addTopLevelItem(item)
            self.finish_table(table, sort_col=1)
            layout.addWidget(table, 1)

        if any(why.startswith("incomplete") for _, why in rejected):
            note = QLabel("Incomplete NEUSEG output usually means the pipeline "
                          "stopped before segmentation on that slide; re-run "
                          "NEUSEG on it, then import again. Hover a row for "
                          "its full path.")
            note.setWordWrap(True)
            note.setStyleSheet("color: palette(placeholder-text);")
            layout.addWidget(note)

        lines = ([f"imported\t{e.npz_path}\t{e.log_path or ''}" for e in added]
                 + [f"skipped\t{p}\t{why}" for p, why in rejected])
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        copy_button = QPushButton("Copy List")
        copy_button.setToolTip("Copy the imported and skipped paths, tab-separated")
        copy_button.pressed.connect(
            lambda: QApplication.clipboard().setText("\n".join(lines)))
        buttons.addWidget(copy_button)
        buttons.addStretch()
        ok_button = QPushButton("OK")
        ok_button.setDefault(True)
        ok_button.pressed.connect(self.accept)
        buttons.addWidget(ok_button)

    @staticmethod
    def make_table(headers):
        table = QTreeWidget()
        table.setRootIsDecorated(False)
        table.setIndentation(0)
        table.setAlternatingRowColors(True)
        table.setHeaderLabels(headers)
        return table

    @staticmethod
    def finish_table(table, sort_col):
        table.setSortingEnabled(True)
        table.sortByColumn(sort_col, Qt.AscendingOrder)
        for col in range(table.columnCount()):
            table.resizeColumnToContents(col)


class ManualImportDialog(QDialog):
    """Match manual annotation files to the project's slides, then load them.

    Files can be chosen or dropped, as a subset or a superset of the project:
    files naming no slide in the project are listed apart and left out. A
    slide with more than one candidate file gets a choice; any row's file can
    be swapped with Edit.
    """

    COL_USE, COL_SLIDE, COL_FILE, COL_STATUS, COL_EDIT = range(5)
    HEADERS = ("Load", "Slide", "Annotation file", "Status", "")

    def __init__(self, project, paths=(), parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Add Manual ROI Annotations")
        self.resize(1100, 560)
        self.setAcceptDrops(True)

        self.files = []         # every annotation file offered so far
        self.candidates = {}    # slide name -> files naming it
        self.unmatched_files = []
        self.choice = {}        # slide name -> chosen file
        self.statuses = {}      # file -> (readable, text)

        layout = QVBoxLayout()
        self.setLayout(layout)

        top = QHBoxLayout()
        layout.addLayout(top)
        self.heading = QLabel("")
        self.heading.setStyleSheet("font-size: 15px;")
        top.addWidget(self.heading)
        # what the matched files hold, in the slide list's own marks
        self.breakdown = QLabel("")
        self.breakdown.setStyleSheet("font-size: 13px; margin-left: 14px;")
        top.addWidget(self.breakdown, 1)
        files_button = QPushButton("Choose Files...")
        files_button.pressed.connect(self.choose_files)
        top.addWidget(files_button)
        folder_button = QPushButton("Choose Folder...")
        folder_button.pressed.connect(self.choose_folder)
        top.addWidget(folder_button)

        self.subheading = QLabel("")
        self.subheading.setStyleSheet("color: palette(placeholder-text);")
        layout.addWidget(self.subheading)

        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setIndentation(0)
        self.table.setAlternatingRowColors(True)
        self.table.setUniformRowHeights(True)
        self.table.setHeaderLabels(self.HEADERS)
        self.table.header().setStretchLastSection(False)
        self.table.itemChanged.connect(lambda *_: self.update_heading())
        layout.addWidget(self.table, 3)

        self.unmatched_box = QGroupBox("")
        unmatched_layout = QVBoxLayout()
        self.unmatched_box.setLayout(unmatched_layout)
        self.unmatched = QTreeWidget()
        self.unmatched.setRootIsDecorated(False)
        self.unmatched.setIndentation(0)
        self.unmatched.setHeaderLabels(["File", "Reads as slide"])
        unmatched_layout.addWidget(self.unmatched)
        layout.addWidget(self.unmatched_box, 1)

        self.drop_hint = QLabel(
            "Drop .json / .geojson files or folders here. Files are matched by "
            "name; the matched ones are copied into the project's "
            f"{prj.MANUAL_DIR} folder, replacing any earlier copy.")
        self.drop_hint.setWordWrap(True)
        self.drop_hint.setStyleSheet("color: palette(placeholder-text);")
        layout.addWidget(self.drop_hint)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.pressed.connect(self.reject)
        buttons.addWidget(cancel)
        self.load_button = QPushButton("Load Annotations")
        self.load_button.setDefault(True)
        self.load_button.setStyleSheet(MANUAL_BUTTON_STYLE)
        self.load_button.pressed.connect(self.accept)
        buttons.addWidget(self.load_button)

        self.add_files(paths)

    # -- gathering files ----------------------------------------------------

    def choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, caption="Choose manual annotation files",
            filter="Annotations (*.json *.geojson)")
        self.add_files(paths)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, caption="Choose a folder of manual annotations")
        if path:
            self.add_files([path])

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.add_files(paths)
            event.acceptProposedAction()

    def add_files(self, paths):
        """Take in more files: earlier ones stay, so drops can be combined."""
        found = ap.collect_annotation_files(paths)
        if not found:
            self.rebuild()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.files = list(dict.fromkeys(self.files + found))
            result = ap.match_files(self.files, [e.name for e in self.project.entries])
            self.candidates = result.matches
            self.unmatched_files = result.unmatched
            # only matched files are opened, so a folder of thousands is quick
            for paths_ in self.candidates.values():
                for path in paths_:
                    if path not in self.statuses:
                        self.statuses[path] = ap.describe(path)
            # keep earlier picks, Edit's included; otherwise the first
            # readable candidate
            for slide, paths_ in self.candidates.items():
                self.choice.setdefault(slide, next(
                    (q for q in paths_ if self.statuses[q][0]), paths_[0]))
        finally:
            QApplication.restoreOverrideCursor()
        self.rebuild()

    # -- the tables ---------------------------------------------------------

    def rebuild(self):
        self.table.blockSignals(True)
        self.table.clear()
        order = [e.name for e in self.project.entries]
        for slide in sorted(self.candidates, key=order.index):
            item = QTreeWidgetItem()
            item.setData(self.COL_SLIDE, Qt.UserRole, slide)
            self.table.addTopLevelItem(item)
            self.fill_row(item)
        self.table.blockSignals(False)
        for col in range(len(self.HEADERS)):
            self.table.resizeColumnToContents(col)
        self.table.setColumnWidth(self.COL_FILE,
                                  max(self.table.columnWidth(self.COL_FILE), 320))

        self.unmatched.clear()
        for path in self.unmatched_files:
            item = QTreeWidgetItem([os.path.basename(path), ap.slide_name_of(path)])
            item.setToolTip(0, path)
            self.unmatched.addTopLevelItem(item)
        for col in range(2):
            self.unmatched.resizeColumnToContents(col)
        self.unmatched_box.setTitle(
            f"No matching slide in this project ({len(self.unmatched_files)}) "
            "- not loaded")
        self.unmatched_box.setVisible(bool(self.unmatched_files))
        self.update_heading()

    def fill_row(self, item):
        slide = item.data(self.COL_SLIDE, Qt.UserRole)
        paths = self.candidates[slide]
        path = self.choice[slide]
        readable, status = self.statuses.get(path) or ap.describe(path)
        self.statuses[path] = (readable, status)

        entry = next(e for e in self.project.entries if e.name == slide)
        flagged = manual_state(path) == ap.STATE_FLAGGED
        notes = [status + (" \u00b7 NA flag only" if flagged else "")]
        if len(paths) > 1:
            notes.append(f"{len(paths)} candidate files - choose one")
        if self.project.has_manual(entry):
            notes.append("replaces the current one")

        item.setText(self.COL_SLIDE, slide)
        item.setText(self.COL_STATUS, " \u00b7 ".join(notes))
        item.setForeground(self.COL_STATUS,
                           QColor(QC_BAD_TISSUE_COLOUR) if not readable
                           else QColor(MANUAL_FLAG_COLOUR) if flagged else QBrush())
        item.setToolTip(self.COL_FILE, path)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        # unreadable files start unticked; ticking one anyway is allowed
        item.setCheckState(self.COL_USE, Qt.Checked if readable else Qt.Unchecked)

        if len(paths) > 1:
            combo = QComboBox()
            for q in paths:
                combo.addItem(os.path.basename(q), q)
            if path not in paths:
                combo.addItem(os.path.basename(path), path)
            combo.setCurrentIndex(combo.findData(path))
            combo.currentIndexChanged.connect(
                lambda _, c=combo, it=item: self.pick(it, c.currentData()))
            self.table.setItemWidget(item, self.COL_FILE, combo)
        else:
            self.table.removeItemWidget(item, self.COL_FILE)
            item.setText(self.COL_FILE, os.path.basename(path))

        edit = QPushButton("Edit...")
        edit.setToolTip("Use a different file for this slide")
        edit.pressed.connect(lambda it=item: self.edit_row(it))
        self.table.setItemWidget(item, self.COL_EDIT, edit)

    def pick(self, item, path):
        slide = item.data(self.COL_SLIDE, Qt.UserRole)
        self.choice[slide] = path
        if path not in self.candidates[slide]:
            self.candidates[slide].append(path)
        self.table.blockSignals(True)
        self.fill_row(item)
        self.table.blockSignals(False)
        self.update_heading()

    def edit_row(self, item):
        slide = item.data(self.COL_SLIDE, Qt.UserRole)
        start = os.path.dirname(self.choice[slide])
        path, _ = QFileDialog.getOpenFileName(
            self, caption=f"Annotation file for {slide}", dir=start,
            filter="Annotations (*.json *.geojson)")
        if path:
            self.pick(item, os.path.abspath(path))

    def update_heading(self):
        n_slides = len(self.project.entries)
        n_chosen = len(self.chosen())
        self.heading.setText(f"<b>{n_chosen} / {n_slides}</b> matches found")

        # every matched slide, by what its chosen file holds
        states = [manual_state(path) for path in self.choice.values()
                  if path is not None]
        words = {ap.STATE_DRAWN: "with ROIs", ap.STATE_FLAGGED: "flag only",
                 ap.STATE_EMPTY: "empty", ap.STATE_UNREADABLE: "unreadable"}
        self.breakdown.setText(" &nbsp;\u00b7&nbsp; ".join(
            f'<span style="color:{MANUAL_MARKS[state][1]}"><b>{MANUAL_MARKS[state][0]}</b></span>'
            f" {n} {word}"
            for state, word in words.items()
            for n in [states.count(state)] if n))
        n_multi = sum(len(v) > 1 for v in self.candidates.values())
        bits = [f"{len(self.files)} file(s) offered",
                f"{len(self.candidates)} slide(s) matched",
                f"{len(self.unmatched_files)} file(s) match no slide"]
        if n_multi:
            bits.append(f"{n_multi} slide(s) with several candidates")
        self.subheading.setText(" \u00b7 ".join(bits) if self.files else
                                "Choose or drop annotation files to begin.")
        self.load_button.setEnabled(n_chosen > 0)

    def chosen(self):
        """Slide name -> the file to copy in, for every ticked row."""
        out = {}
        for i in range(self.table.topLevelItemCount()):
            item = self.table.topLevelItem(i)
            if item.checkState(self.COL_USE) == Qt.Checked:
                slide = item.data(self.COL_SLIDE, Qt.UserRole)
                out[slide] = self.choice[slide]
        return out


def manual_icon(size=56):
    """A dashed yellow box on a dark outline: what a manual ROI looks like."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    qp = QPainter(pixmap)
    qp.setRenderHint(QPainter.Antialiasing)
    qp.setBrush(QColor(255, 214, 0, 40))
    box = QRect(8, 12, size - 16, size - 24)
    for pen in (QPen(QColor(MANUAL_OUTLINE), 5),
                QPen(QColor(MANUAL_COLOUR), 3, Qt.DashLine)):
        qp.setPen(pen)
        qp.drawRoundedRect(box, 3, 3)
        qp.setBrush(Qt.NoBrush)
    qp.end()
    return pixmap


class ManualOfferDialog(QDialog):
    """Asked once, after a new project's first slides: add manual ROIs now?"""

    def __init__(self, n_added, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manual ROI Annotations")
        self.setMinimumWidth(580)

        layout = QVBoxLayout()
        layout.setContentsMargins(22, 20, 22, 16)
        layout.setSpacing(12)
        self.setLayout(layout)

        top = QHBoxLayout()
        top.setSpacing(16)
        layout.addLayout(top)
        icon = QLabel()
        icon.setPixmap(manual_icon())
        icon.setAlignment(Qt.AlignTop)
        top.addWidget(icon)

        text = QVBoxLayout()
        text.setSpacing(6)
        top.addLayout(text, 1)
        title = QLabel("Add manual ROI annotations?")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        text.addWidget(title)
        added = QLabel(f"{n_added} slide(s) were just added to this project.")
        added.setStyleSheet("color: palette(placeholder-text);")
        text.addWidget(added)

        points = QLabel(
            "<table cellspacing='0' cellpadding='3'>"
            "<tr><td>\u2022</td><td>Choose or drop <b>.json / .geojson</b> files "
            "- a whole folder is fine</td></tr>"
            "<tr><td>\u2022</td><td>Each file is <b>matched to its slide by name</b>; "
            "files for other slides are ignored</td></tr>"
            "<tr><td>\u2022</td><td>Shown as a <b>dashed yellow outline</b>, "
            "read-only - press <b>R</b> to hide or show</td></tr>"
            "</table>")
        points.setWordWrap(True)
        text.addWidget(points)

        later = QLabel("You can do this any time with <b>Add Annotations...</b> "
                       "in the Project panel.")
        later.setWordWrap(True)
        later.setStyleSheet("color: palette(placeholder-text);")
        layout.addWidget(later)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addStretch()
        not_now = QPushButton("Not Now")
        not_now.pressed.connect(self.reject)
        buttons.addWidget(not_now)
        choose = QPushButton("Choose Annotations...")
        choose.setStyleSheet(MANUAL_BUTTON_STYLE)
        choose.setDefault(True)
        choose.pressed.connect(self.accept)
        buttons.addWidget(choose)


class ManualAnnotationWindow(QWidget):
    """What was read from one slide's manual annotation file.

    Two tabs: the parsed objects, saying which are drawn and why any are not,
    and the file itself, pretty-printed.
    """

    HEADERS = ("ROI name", "Class", "Geometry", "Shape", "Vertices", "Displayed")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.Window)
        self.setWindowTitle("Manual ROI Annotation")
        self.resize(820, 560)

        layout = QVBoxLayout()
        self.setLayout(layout)
        self.title = QLabel("")
        self.title.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details.setStyleSheet("color: palette(placeholder-text);")
        layout.addWidget(self.details)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setIndentation(0)
        self.table.setAlternatingRowColors(True)
        self.table.setUniformRowHeights(True)
        self.table.setHeaderLabels(self.HEADERS)
        self.table.setSortingEnabled(True)
        self.tabs.addTab(self.table, "Parsed Objects")

        self.raw = QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.raw.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.tabs.addTab(self.raw, "Raw JSON")

    def set_state(self, slide_name, path, source, result, error):
        self.title.setText(slide_name)
        lines = [f"Copy in project: {path}"]
        if source:
            lines.append(f"Copied from: {source}")
        if result is not None:
            drawn = len(result.drawn)
            lines.append(
                f"{len(result.parts)} object(s), {drawn} displayed, "
                f"{len(result.parts) - drawn} not displayed \u00b7 coordinates "
                f"divided by {result.scale:g} (full resolution \u2192 thumbnail"
                + (", assumed: no usable log)" if result.approximate else ", from the log)"))
        if error:
            lines.append(f"Could not be read: {error}")
        self.details.setText("\n".join(lines))

        self.table.setSortingEnabled(False)
        self.table.clear()
        green, red = QColor(MANUAL_GLYPH_COLOUR), QColor(QC_BAD_TISSUE_COLOUR)
        for part in (result.parts if result else []):
            shape = "closed" if part.closed else ("point" if part.n_vertices == 1
                                                  else "open line")
            shown = "\u2713" if part.drawn else f"\u2717  {part.reason}"
            item = QTreeWidgetItem([part.name or "(no name)",
                                    part.class_name or "(none)",
                                    part.geometry_type, shape, "", shown])
            # numbers sort as numbers
            item.setData(4, Qt.DisplayRole, part.n_vertices)
            item.setForeground(5, green if part.drawn else red)
            self.table.addTopLevelItem(item)
        self.table.setSortingEnabled(True)
        for col in range(len(self.HEADERS)):
            self.table.resizeColumnToContents(col)

        self.raw.setPlainText(self.pretty(path))

    @staticmethod
    def pretty(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as fp:
                text = fp.read()
        except OSError as e:
            return f"(could not read the file: {e.strerror})"
        if not text.strip():
            return "(the file is empty)"
        try:
            return json.dumps(json.loads(text), indent=2)
        except ValueError:
            return text


class ResolvePathsDialog(QDialog):
    """Repoint slides whose archives are no longer where they were imported from.

    Locating one usually fixes the rest: a drive remounted under another name,
    or a cohort folder moved, changes the same leading path for every slide.
    """

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Missing slides")
        self.resize(620, 340)

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.layout.addWidget(self.summary)

        self.missing_list = QListWidget()
        self.layout.addWidget(self.missing_list)

        buttons = QHBoxLayout()
        self.layout.addLayout(buttons)

        self.locate_button = QPushButton("Locate Selected...")
        self.locate_button.pressed.connect(self.locate)
        buttons.addWidget(self.locate_button)
        buttons.addStretch()

        self.open_button = QPushButton("Open Project")
        self.open_button.pressed.connect(self.accept)
        buttons.addWidget(self.open_button)

        self.refresh()

    def refresh(self, note=""):
        missing = self.project.missing_entries()
        self.missing_list.clear()
        for entry in missing:
            self.missing_list.addItem(f"{entry.name}\n      {entry.npz_path}")

        if missing:
            self.missing_list.setCurrentRow(0)
            self.summary.setText(
                f"{note}{len(missing)} slide(s) are not where the project recorded "
                "them. Locate one and any others that moved the same way are "
                "repointed with it. Whatever is left unresolved stays in the "
                "project, marked in the slide list.")
        else:
            self.summary.setText(f"{note}All slides found.")

        self.locate_button.setEnabled(bool(missing))
        self.open_button.setText("Open Project" if not missing else "Open Anyway")
        return missing

    def locate(self):
        """Point one slide at its archive, then follow the same move for the rest."""
        missing = self.project.missing_entries()
        row = max(self.missing_list.currentRow(), 0)
        if row >= len(missing):
            return
        entry = missing[row]

        found, _ = QFileDialog.getOpenFileName(
            self, f"Locate {entry.name}", os.path.dirname(entry.npz_path),
            "Slide archive (*.npz)")
        if not found:
            return

        old_prefix, new_prefix = prj.common_relocation(entry.npz_path, found)
        self.project.relocate_entry(entry, found)
        also = self.project.relocate_prefix(old_prefix, new_prefix)

        note = f"Repointed {entry.name}"
        note += f" and {len(also)} other(s) that moved with it. " if also else ". "
        self.refresh(note)


class QCWindow(QWidget):
    """Floating quality-control panel for one slide.

    Opened from the toolbar (or Q) rather than docked: it is used once per
    slide, so it does not earn permanent space in the right-hand column. One
    column per QC axis, each a choice of three with the first as default.
    """

    saved = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.Window)
        self.setWindowTitle("Quality Control")
        self.resize(600, 240)

        # the slide this panel was opened for. Saved against this, not the
        # window's current slide: moving to the next slide closes - and so
        # saves - the panel after the window has already switched over
        self.slide_name = None

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.slide_label = QLabel("")
        self.slide_label.setWordWrap(True)
        self.slide_label.setStyleSheet("font-weight: bold;")
        self.layout.addWidget(self.slide_label)

        # exactly one option per axis; a button group per column keeps the
        # three columns independent of each other
        columns = QHBoxLayout()
        self.layout.addLayout(columns)
        self.buttons = {}
        for key, title, options in prj.QC_AXES:
            box = QGroupBox(title)
            box_layout = QVBoxLayout()
            box.setLayout(box_layout)
            group = QButtonGroup(self)
            self.buttons[key] = {}
            for option in options:
                button = QRadioButton(option)
                group.addButton(button)
                box_layout.addWidget(button)
                self.buttons[key][option] = button
            box_layout.addStretch()
            columns.addWidget(box)

        self.layout.addWidget(QLabel("Comments (optional)"))
        self.comments = QLineEdit()
        self.layout.addWidget(self.comments)

        # closing is the single commit point, so the button just closes
        self.save_button = QPushButton("Save && Close")
        self.save_button.pressed.connect(self.close)
        self.layout.addWidget(self.save_button)

        self.set_state(None, prj.QC_EMPTY)

    def record(self):
        """The panel's choices, as a record for Project.set_qc."""
        record = {key: next((option for option, button in buttons.items()
                             if button.isChecked()), prj.QC_EMPTY[key])
                  for key, buttons in self.buttons.items()}
        record["comments"] = self.comments.text().strip()
        return record

    def set_state(self, slide_name, record):
        self.slide_name = slide_name
        self.slide_label.setText(slide_name or "")
        for key, buttons in self.buttons.items():
            value = record.get(key)
            buttons.get(value, buttons[prj.QC_EMPTY[key]]).setChecked(True)
        self.comments.setText(record.get("comments", ""))

    def closeEvent(self, event):
        # the X and Save & Close are the same path, so neither loses the edit
        self.saved.emit()
        super().closeEvent(event)


class RotationDial(QWidget):
    """A round dial that turns the view, with the angle in its middle.

    Dragging anywhere on it turns the slide by as much as the pointer swings
    around the dial's centre, so grabbing it never makes the view jump. Shift
    snaps to 15 degree steps, the wheel nudges it, and a double-click sets it
    back upright. The knob on the rim points where the slide's top now is.
    """

    angle_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(DIAL_SIZE, DIAL_SIZE)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Drag around to rotate the view\n"
                        "Shift: 15\u00b0 steps \u00b7 wheel: fine turn \u00b7 "
                        "Reset: back to 0\u00b0")
        self.angle = 0.0
        self.reset_hover = False    # the pointer is over the Reset button
        self.reset_down = False     # the Reset button is being pressed
        self.setMouseTracking(True)
        self.drag = None            # [last pointer angle, view angle] while dragging
        self.centre = QPointF()     # the dial's centre on screen, at the press

    def set_angle(self, degrees):
        self.angle = degrees
        self.update()

    def pointer_angle(self, pos):
        """Clockwise from straight up about the centre fixed at the press, in
        degrees, or None too close to it to say.

        Screen coordinates throughout, so the reading cannot be thrown by the
        dial itself moving.
        """
        dx = pos.x() - self.centre.x()
        dy = pos.y() - self.centre.y()
        if math.hypot(dx, dy) < 6:
            return None
        return math.degrees(math.atan2(dx, -dy))

    def reset_rect(self):
        """The Reset button, under the angle in the dial's middle."""
        w, h = 44, 18
        return QRectF((self.width() - w) / 2, self.height() / 2 + 5, w, h)

    def mousePressEvent(self, event):
        if (event.button() == Qt.LeftButton
                and self.reset_rect().contains(event.position())):
            # a button, not a grab: it never starts a turn
            self.reset_down = True
            self.update()
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            self.centre = QPointF(self.mapToGlobal(self.rect().center())) + QPointF(0.5, 0.5)
            start = self.pointer_angle(event.globalPosition())
            # (last pointer angle, unrounded view angle)
            self.drag = None if start is None else [start, self.angle]
            self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        event.accept()
        hover = self.reset_rect().contains(event.position())
        if hover != self.reset_hover:
            self.reset_hover = hover
            if self.drag is None:
                self.setCursor(Qt.PointingHandCursor if hover else Qt.OpenHandCursor)
            self.update()
        if self.drag is None:
            return
        now = self.pointer_angle(event.globalPosition())
        if now is None:
            return
        # accumulate step by step, each step unwrapped to -180..180, so
        # crossing the bottom of the dial is a small step, not a full turn
        step = (now - self.drag[0] + 180) % 360 - 180
        self.drag[0] = now
        self.drag[1] += step
        angle = self.drag[1]
        if event.modifiers() & Qt.ShiftModifier:
            angle = 15 * round(angle / 15)
        self.angle_changed.emit(round(angle, 1))

    def mouseReleaseEvent(self, event):
        if self.reset_down:
            self.reset_down = False
            # like any button: released over it, or nothing happens
            if self.reset_rect().contains(event.position()):
                self.angle_changed.emit(0.0)
            self.update()
        self.drag = None
        self.setCursor(Qt.PointingHandCursor if self.reset_hover else Qt.OpenHandCursor)
        event.accept()

    def leaveEvent(self, event):
        if self.reset_hover:
            self.reset_hover = False
            self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        # a quick second click on Reset is just another press of it
        if self.reset_rect().contains(event.position()):
            return self.mousePressEvent(event)
        event.accept()

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            self.angle_changed.emit(round(
                self.angle + delta / WHEEL_NOTCH * ROTATE_DEGREES_PER_NOTCH, 1))
        event.accept()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(self.width() / 2, self.height() / 2)
        r = self.width() / 2 - 6

        # a translucent face, like the scale bar's, and a ring for the rim
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor(255, 255, 255, 220))
        qp.drawEllipse(c, r + 5, r + 5)
        qp.setPen(QPen(QColor("#9e9e9e"), 2))
        qp.setBrush(Qt.NoBrush)
        qp.drawEllipse(c, r, r)

        # a small mark at the top: where the knob sits when upright
        qp.setPen(QPen(QColor("#9e9e9e"), 2))
        qp.drawLine(QPointF(c.x(), c.y() - r - 4), QPointF(c.x(), c.y() - r + 3))

        # the knob, where the slide's top now points
        a = math.radians(self.angle)
        knob = QPointF(c.x() + r * math.sin(a), c.y() - r * math.cos(a))
        qp.setPen(QPen(QColor("#ffffff"), 1.5))
        qp.setBrush(QColor(RANGE_SLIDER_COLOUR))
        qp.drawEllipse(knob, 7, 7)

        # the angle, a little above the middle to leave room for Reset
        font = QFont(qp.font())
        font.setPointSize(12)
        font.setBold(True)
        qp.setFont(font)
        qp.setPen(QColor("#222222"))
        text = f"{self.angle:.1f}\u00b0".replace(".0\u00b0", "\u00b0")
        qp.drawText(QRectF(0, c.y() - 24, self.width(), 24),
                    Qt.AlignHCenter | Qt.AlignBottom, text)

        # Reset: greyed when already upright, darker under the pointer
        button = self.reset_rect()
        upright = self.angle == 0
        fill = ("#bdbdbd" if self.reset_down else "#e0e0e0" if self.reset_hover
                else "#f2f2f2")
        qp.setPen(QPen(QColor("#9e9e9e"), 1))
        qp.setBrush(QColor(fill))
        qp.drawRoundedRect(button, 5, 5)
        font.setPointSize(8)
        font.setBold(False)
        qp.setFont(font)
        qp.setPen(QColor("#9e9e9e" if upright else "#222222"))
        qp.drawText(button, Qt.AlignCenter, "Reset")
        qp.end()


class RangeSlider(QWidget):
    """One groove with two handles: the span between them is the kept window.

    Qt has no range slider, and two stacked sliders cost twice the height for
    a single conceptual control, so this draws its own.
    """

    valueChanged = Signal()

    HANDLE_R = 6
    GROOVE = 4

    def __init__(self, minimum=1, maximum=1000):
        super().__init__()
        self.minimum, self.maximum = minimum, maximum
        self._low, self._high = minimum, maximum
        self._drag = None
        self.setMinimumHeight(2 * self.HANDLE_R + 8)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def low(self):
        return self._low

    def high(self):
        return self._high

    def set_values(self, low, high):
        self._low, self._high = low, high
        self.update()

    # -- value <-> pixel ----------------------------------------------------

    def _x(self, value):
        """Pixel centre for a value, inset so the handles stay on screen."""
        span = max(self.width() - 2 * self.HANDLE_R, 1)
        frac = (value - self.minimum) / max(self.maximum - self.minimum, 1)
        return self.HANDLE_R + frac * span

    def _value(self, x):
        span = max(self.width() - 2 * self.HANDLE_R, 1)
        frac = (x - self.HANDLE_R) / span
        value = self.minimum + frac * (self.maximum - self.minimum)
        return int(round(min(max(value, self.minimum), self.maximum)))

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = self.height() / 2

        for colour, a, b in (("#cfcfcf", self.minimum, self.maximum),
                             (RANGE_SLIDER_COLOUR, self._low, self._high)):
            qp.setPen(QPen(QColor(colour), self.GROOVE, Qt.SolidLine, Qt.RoundCap))
            qp.drawLine(QPointF(self._x(a), y), QPointF(self._x(b), y))

        qp.setPen(QPen(QColor("#8c8c8c"), 1))
        qp.setBrush(QColor("white"))
        for value in (self._low, self._high):
            qp.drawEllipse(QPointF(self._x(value), y), self.HANDLE_R, self.HANDLE_R)

    # -- dragging -----------------------------------------------------------

    def mousePressEvent(self, event):
        x = event.position().x()
        # grab whichever handle is nearer the click
        self._drag = ("low" if abs(x - self._x(self._low))
                      <= abs(x - self._x(self._high)) else "high")
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        value = self._value(event.position().x())
        # the handles may meet but never cross
        if self._drag == "low":
            self._low = min(value, self._high)
        else:
            self._high = max(value, self._low)
        self.update()
        self.valueChanged.emit()

    def mouseReleaseEvent(self, event):
        self._drag = None


class LabeledSlider(QWidget):
    """A slider with a caption. The window sliders run 1..1000 against a
    feature's value range; the opacity sliders run 0..100 as a percentage."""

    def __init__(self, label, orientation, value, minimum=1, maximum=1000):
        super().__init__()
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)
        self.layout.setSpacing(1)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.label = QLabel(label)
        self.layout.addWidget(self.label)

        self.slider = QSlider(orientation=orientation)
        self.slider.setMinimum(minimum)
        self.slider.setMaximum(maximum)
        self.slider.setSliderPosition(value)
        self.layout.addWidget(self.slider)


class HistogramCanvas(FigureCanvasQTAgg):
    """Histogram of the selected feature, with the kept window in blue."""

    def __init__(self):
        super().__init__(Figure(figsize=(3, 2)))
        self.ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.22)
        # without a floor the dock layout squashes the plot to a few pixels
        self.setMinimumHeight(160)
        self.values = self.label = None
        self.bars, self.centres = [], []

    def plot(self, values, lo, hi, label):
        """Draw the distribution, then colour the bars by the kept window.

        The bars are only rebuilt when the data changes: dragging the window
        recolours the existing ones, which avoids re-binning ~800k values on
        every mouse move.
        """
        if values is not self.values or label != self.label:
            self.ax.clear()
            self.bars, self.centres = [], []
            if values.size:
                _, edges, self.bars = self.ax.hist(
                    values, bins=HISTOGRAM_BINS,
                    edgecolor=HISTOGRAM_EDGE, linewidth=0.4)
                self.centres = (edges[:-1] + edges[1:]) / 2

            self.ax.set_title(label, fontsize=8)
            self.ax.tick_params(labelsize=7)
            self.ax.set_yticks([])
            self.values, self.label = values, label

        for bar, centre in zip(self.bars, self.centres):
            bar.set_facecolor(HISTOGRAM_IN_COLOUR if lo <= centre <= hi
                              else HISTOGRAM_OUT_COLOUR)
        self.draw_idle()


class OverlayWidget(QWidget):
    """Everything that tints the slide: the feature heatmap and the GM/WM
    masks, each with its own opacity."""

    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # the panel carries a lot of controls, so it is packed tighter than
        # Qt's defaults
        self.layout.setSpacing(4)
        self.layout.setContentsMargins(6, 4, 6, 4)

        # -- boundaries ----------------------------------------------------
        self.show_contours = QCheckBox("Show GM / WM Contours   (C)")
        self.show_contours.setChecked(True)
        self.layout.addWidget(self.show_contours)

        # enabled only on a slide that has a manual annotation
        self.show_manual = QCheckBox("Show Manual ROIs   (R)")
        self.show_manual.setChecked(True)
        self.show_manual.setEnabled(False)
        self.layout.addWidget(self.show_manual)

        # -- GM/WM masks ---------------------------------------------------
        self.show_mask = QCheckBox("Show GM / WM Mask   (M)")
        self.layout.addWidget(self.show_mask)

        self.mask_key = QLabel(
            '<span style="color:#%02x%02x%02x">&#9632;</span> GM &nbsp;'
            '<span style="color:#%02x%02x%02x">&#9632;</span> WM'
            % (*MASK_COLOURS["gm"], *MASK_COLOURS["wm"]))
        self.layout.addWidget(self.mask_key)

        self.mask_alpha = LabeledSlider("Mask opacity", Qt.Horizontal,
                                        DEFAULT_MASK_OPACITY, minimum=0, maximum=100)
        self.layout.addWidget(self.mask_alpha)

        # -- feature heatmap ------------------------------------------------
        self.show_heatmap = QCheckBox("Show Feature Heatmap   (H)")
        self.layout.addWidget(self.show_heatmap)

        self.feature_combo = QComboBox()
        for name, _ in FEATURE_CHANNELS:
            self.feature_combo.addItem(name)
        self.layout.addWidget(self.feature_combo)

        self.histogram = HistogramCanvas()
        self.layout.addWidget(self.histogram)

        # one control for the kept window; it runs 1..1000 and is mapped onto
        # the channel's real value range, so it serves both features
        self.window = RangeSlider(1, 1000)
        self.layout.addWidget(self.window)

        self.range_label = QLabel("")
        self.layout.addWidget(self.range_label)

        self.heatmap_alpha = LabeledSlider("Heatmap opacity", Qt.Horizontal,
                                           DEFAULT_HEATMAP_OPACITY, minimum=0, maximum=100)
        self.layout.addWidget(self.heatmap_alpha)


class AnnotationWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.gm_layout = QHBoxLayout()
        self.layout.addLayout(self.gm_layout)

        self.annotate_gm_button = QPushButton("Annotate GM")
        self.gm_layout.addWidget(self.annotate_gm_button)

        self.annotate_adjacent_wm = QCheckBox("Annotate Adjacent WM?")
        self.gm_layout.addWidget(self.annotate_adjacent_wm)

        self.wm_layout = QHBoxLayout()
        self.layout.addLayout(self.wm_layout)

        self.gm_width_label = QLabel("GM Width")
        self.wm_layout.addWidget(self.gm_width_label)

        self.gm_width_spinbox = QSpinBox()
        self.gm_width_spinbox.setMinimum(200)
        self.gm_width_spinbox.setMaximum(2000)
        self.gm_width_spinbox.setValue(1000)
        self.gm_width_spinbox.setSingleStep(100)
        self.wm_layout.addWidget(self.gm_width_spinbox)

        self.annotate_wm_button = QPushButton("Annotate Deep WM")
        self.wm_layout.addWidget(self.annotate_wm_button)

        self.annotate_seg_button = QPushButton("Annotate Manual Seg")
        self.layout.addWidget(self.annotate_seg_button)

        self.snap_to_seg = QCheckBox("Snap to Segmentations?")
        self.snap_to_seg.setChecked(True)
        self.layout.addWidget(self.snap_to_seg)

        # both checkboxes only matter to the cursor-snapping path, so they stay
        # greyed out while SNAP_TO_SEGMENTATION is off
        self.annotate_adjacent_wm.setEnabled(SNAP_TO_SEGMENTATION)
        self.snap_to_seg.setEnabled(SNAP_TO_SEGMENTATION)

        # the ROIs on this slide, so they can be picked out and removed the
        # same way slides are in the project panel
        self.roi_list = QListWidget()
        self.roi_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.roi_list.setMaximumHeight(110)
        self.layout.addWidget(self.roi_list)

        self.delete_roi_button = QPushButton("Delete Selected ROI")
        self.delete_roi_button.setEnabled(False)
        self.layout.addWidget(self.delete_roi_button)


class SegmentationWidget(QWidget):
    """Re-run the NEUSEG GM/WM segmentation and inspect the GMM behind it."""

    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.run_button = QPushButton("Run NEUSEG")
        self.layout.addWidget(self.run_button)

        # hidden until a run starts, so the panel stays quiet when idle
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.hide()
        self.layout.addWidget(self.progress)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: gray;")
        self.layout.addWidget(self.status)

        self.show_gmm_button = QPushButton("Show GMM Plot")
        self.show_gmm_button.setEnabled(False)
        self.layout.addWidget(self.show_gmm_button)


class SegmentationWindow(QWidget):
    """The Segmentation controls, in a small window of their own.

    A tool window, so it floats above the annotator rather than behind it,
    and closing it only hides it: a run carries on, and its progress is
    there again when the window is reopened.
    """

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle("Segmentation")
        self.widget = SegmentationWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.widget)
        self.setMinimumWidth(260)

    def open(self):
        """Show it beside the main window's right edge, or bring it back up."""
        if not self.isVisible():
            main = self.parent().frameGeometry()
            self.adjustSize()
            self.move(max(main.left(), main.right() - self.width() - 40),
                      main.top() + 120)
        self.show()
        self.raise_()
        self.activateWindow()


class DockWidget(QDockWidget):
    """A dock panel wrapping one of the control widgets above.

    Its title bar carries an arrow pointing at the window edge, which asks for
    the panel's whole side to be tucked away; the window does the hiding.
    """

    collapse_requested = Signal()

    def __init__(self, name, widget_class, arrow="\u00bb", tip=""):
        super().__init__(name)
        self.widget = widget_class()
        # in a scroll area, so a panel can be squeezed shorter than its
        # contents. Without it the four stacked panels add their full heights
        # into the window's minimum, which is about the screen's height, and
        # the window cannot be dragged any shorter. Only vertically: the
        # panel keeps its width, so nothing is ever hidden sideways
        scroll = QScrollArea()
        scroll.setWidget(self.widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # the scroll bar alone would ask for ~90 px; a strip is enough
        scroll.setMinimumHeight(DOCK_MIN_HEIGHT)
        scroll.setMinimumWidth(self.widget.minimumSizeHint().width()
                               + scroll.verticalScrollBar().sizeHint().width())
        self.setWidget(scroll)

        # a custom title bar drops the float / close buttons, which only ever
        # led to panels that could not be found again
        # tinted and centred, so where one panel ends and the next begins
        # reads at a glance
        title = QWidget()
        title.setObjectName("dockTitle")
        title.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        title.setStyleSheet(
            "#dockTitle { background-color: %s; }"
            "#dockTitle QLabel { color: %s; font-weight: bold; }"
            "#dockTitle QToolButton { color: %s; border: none; }"
            "#dockTitle QToolButton:hover { background-color: rgba(255,255,255,40); }"
            % (DOCK_TITLE_BACKGROUND, DOCK_TITLE_TEXT, DOCK_TITLE_TEXT))
        layout = QHBoxLayout(title)
        layout.setContentsMargins(4, 3, 4, 3)
        button = QToolButton()
        button.setText(arrow)
        button.setAutoRaise(True)
        button.setToolTip(tip)
        button.clicked.connect(self.collapse_requested)
        # an empty twin on the far side keeps the name truly centred
        balance = QWidget()
        balance.setFixedWidth(button.sizeHint().width())
        label = QLabel(name)
        label.setAlignment(Qt.AlignCenter)
        layout.addWidget(balance)
        layout.addWidget(label, 1)
        layout.addWidget(button)
        self.setTitleBarWidget(title)


# ---------------------------------------------------------------------------
# 5. NEUSEG re-run and the GMM viewer
# ---------------------------------------------------------------------------

class NeusegWorker(QThread):
    """Re-runs the NEUSEG GM/WM segmentation off the GUI thread.

    This mirrors the body of `neuseg.tissue.segment_wm` rather than calling it,
    for two reasons: the GM posterior the scatter plots is internal to that
    function, and running the stages here is what makes a real progress bar
    possible. Keep it in step if segment_wm changes.
    """

    progress = Signal(int, str)     # percent, stage description
    finished_ok = Signal(object)    # dict of results
    failed = Signal(str)

    # start percentages, weighted by how long each stage actually takes: the
    # GMM fit is ~87% of a run, the rest finishes in well under a second
    STAGES = ((2, "Preparing feature heatmap..."),
              (5, "Fitting GMM..."),
              (90, "Post-processing: CRF and island pruning..."),
              (97, "Tracing GM/WM contours..."))

    def __init__(self, features, tissue_mask, thumbnail, log_path):
        super().__init__()
        self.features = features
        self.tissue_mask = tissue_mask
        self.thumbnail = thumbnail
        self.log_path = log_path

    def run(self):
        try:
            # imported here so the annotator still starts if neuseg is absent
            sys.path.insert(0, os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))))
            from neuseg.tissue import run_gmm, post_process, render_contours

            self.progress.emit(*self.STAGES[0])
            logger = sana.logging.Logger('quiet', fpath=self.log_path)

            self.progress.emit(*self.STAGES[1])
            gm_prob, tissue_features = run_gmm(
                self.thumbnail, self.tissue_mask, self.features, logger=logger)

            # the island floor is given in mm2, so it needs the heatmap's own
            # microns per pixel: the slide's, scaled by both downsamples
            self.progress.emit(*self.STAGES[2])
            mpp = (float(logger.data['mpp'])
                   * logger.data['ds'][logger.data['thumbnail_level']]
                   * logger.data['ds_thumbnail'])
            gm_mask, wm_mask = post_process(gm_prob, tissue_features,
                                            mpp=mpp, logger=logger)

            self.progress.emit(*self.STAGES[3])
            tissue_bool = self.tissue_mask.img.squeeze().astype(bool)
            contours = render_contours(self.thumbnail, gm_mask, wm_mask, tissue_bool)

            self.progress.emit(100, "Done")
            self.finished_ok.emit({"gm_prob": gm_prob, "gm_mask": gm_mask,
                                   "wm_mask": wm_mask, "contours": contours,
                                   "tissue": tissue_bool})
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class GMMWindow(QWidget):
    """Floating window showing the GMM feature space the segmentation came from.

    One point per sampled tissue pixel: soma density against soma size, coloured
    by the GM posterior. Hovering a point tells the annotator which pixel it is,
    so the slide can show where that measurement came from.
    """

    hovered = Signal(object)        # (row, col) on the heatmap grid, or None
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("NEUSEG - GMM feature space")
        self.setWindowFlag(Qt.Window)
        self.resize(560, 520)

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.canvas = FigureCanvasQTAgg(Figure(figsize=(5, 4)))
        self.ax = self.canvas.figure.add_subplot(111)
        self.canvas.figure.subplots_adjust(left=0.16, right=0.98, top=0.93, bottom=0.13)
        self.layout.addWidget(self.canvas)

        self.readout = QLabel("Hover a point to locate it on the slide")
        self.readout.setStyleSheet("color: gray;")
        self.layout.addWidget(self.readout)

        self.coords = None          # (row, col) per plotted point
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)

    def set_data(self, density, size, gm_prob, coords, title):
        """Draw the sampled cloud. Arrays are parallel and already subsampled."""
        self.coords = coords
        self.ax.clear()
        dots = self.ax.scatter(density, size, c=gm_prob, cmap=GMM_COLORMAP,
                               s=4, alpha=0.5, linewidths=0, vmin=0, vmax=1)
        if not getattr(self, "colorbar", None):
            self.colorbar = self.canvas.figure.colorbar(dots, ax=self.ax)
            self.colorbar.set_label("WM  <-  posterior  ->  GM", fontsize=8)
        self.ax.set_xlabel("soma density", fontsize=9)
        self.ax.set_ylabel("soma size", fontsize=9)
        self.ax.set_title(title, fontsize=9)
        self.ax.tick_params(labelsize=8)

        # two markers, drawn once and moved thereafter: one follows the mouse
        # inside this plot, the other follows the mouse over the slide
        self.cursor, = self.ax.plot([], [], "o", mfc="none", mec="black", mew=2, ms=10)
        self.slide_cursor, = self.ax.plot([], [], "o", mfc="none", mec="#0288d1",
                                          mew=2, ms=13)
        self.canvas.draw_idle()

    def mark_feature(self, density, size):
        """Ring the point for a pixel hovered on the slide.

        Plotted from the pixel's own feature values rather than searched for in
        the sample, so it is exact even though only a sample is drawn.
        """
        if self.coords is None:
            return
        self.slide_cursor.set_data([density], [size])
        self.canvas.draw_idle()

    def closeEvent(self, event):
        # lets the annotator drop the mouse tracking it turned on for us
        self.closed.emit()
        super().closeEvent(event)

    def on_motion(self, event):
        """Report the nearest point, in axis units so both features count equally."""
        if self.coords is None or event.inaxes is not self.ax:
            return
        offsets = self.ax.collections[0].get_offsets()

        # normalise by the axis span, otherwise the larger-valued feature
        # decides which point is "nearest"
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        d = (((offsets[:, 0] - event.xdata) / (x1 - x0)) ** 2
             + ((offsets[:, 1] - event.ydata) / (y1 - y0)) ** 2)
        i = int(np.argmin(d))

        row, col = self.coords[i]
        self.cursor.set_data([offsets[i, 0]], [offsets[i, 1]])
        self.readout.setText(f"density {offsets[i, 0]:.4g}   size {offsets[i, 1]:.4g}"
                             f"   at pixel (x={col}, y={row})")
        self.canvas.draw_idle()
        self.hovered.emit((row, col))


# ---------------------------------------------------------------------------
# ROI orientation
# ---------------------------------------------------------------------------

def roi_kind(annotation):
    """"GM" or "WM", for ROI names and the ROI list. A ManualSeg is a GM
    strip (CSF on one side, GM/WM boundary on the other), so it counts as GM."""
    return "GM" if annotation.is_gm or annotation.is_seg else "WM"

def roi_centre(annotation):
    """Middle of an ROI's bounding box, in slide pixels, from whichever of its
    curves it has. A GM ROI read back from file has its four curves but no
    closed polygon, so the polygon alone is not enough."""
    parts = [getattr(annotation, name, None)
             for name in ("roi", "wm_roi", "csf_gm_seg", "gm_wm_seg")]
    parts = [np.asarray(p, dtype=float).reshape(-1, 2) for p in parts
             if p is not None and len(p)]
    if not parts:
        return None
    xy = np.concatenate(parts)
    return (xy.min(axis=0) + xy.max(axis=0)) / 2


def upright_rotation(annotation):
    """The view angle, in degrees clockwise, that shows a GM-type ROI with the
    CSF boundary along the top and the GM/WM boundary along the bottom, both
    as level as they can be. None for ROIs without those two curves.

    The level direction is the mean of the two boundary chords, so a curved
    or uneven strip still comes out level overall. Which way is down is the
    side the GM/WM boundary is on, seen from the CSF boundary.
    """
    if not (annotation.is_gm or annotation.is_seg):
        return None
    csf = np.asarray(annotation.csf_gm_seg, dtype=float)
    gm = np.asarray(annotation.gm_wm_seg, dtype=float)
    if len(csf) < 2 or len(gm) < 2:
        return None

    def unit(v):
        n = np.hypot(*v)
        return v / n if n > 0 else v

    along_csf = unit(csf[-1] - csf[0])
    along_gm = unit(gm[-1] - gm[0])
    # the curves may run in opposite directions, which would cancel out
    if along_csf @ along_gm < 0:
        along_gm = -along_gm
    along = along_csf + along_gm
    if not along.any():
        return None

    # perpendicular to the strip, pointing from CSF towards GM/WM
    down = np.array([-along[1], along[0]])
    if down @ (gm.mean(axis=0) - csf.mean(axis=0)) < 0:
        down = -down

    # image y points down and the view turns clockwise, so `down` lands on
    # screen-down (90 degrees) after turning by 90 minus its own angle
    return 90.0 - math.degrees(math.atan2(down[1], down[0]))


# ---------------------------------------------------------------------------
# 6. GeoJSON I/O
# ---------------------------------------------------------------------------

# removes unreadable header data from JSON annotation files
# NOTE: these headers come export JSON files from Qupath
def fix_annotations(ifile):

    # load the data as bytes
    with open(ifile, 'rb') as fp:
        data = fp.read()

    # find the index of the first annotation in the json
    ind = data.find(b'[\n')
    if ind == -1:
        ind = data.find(b'[]')
        if ind == -1:
            return

    # rewrite the data starting at the first annotation
    with open(ifile, 'wb') as fp:
        fp.write(data[ind:])
#
# end of fix_annotation


# pulls the xy coordinates out of one GeoJSON geometry
# NOTE: MultiPolygon rings are concatenated into a single coordinate list
# TODO: this should be simplified.
#        need to actually handle what a MultiPolygon is
def geometry_to_xy(geo):

    if geo['type'] == 'MultiPolygon':
        x, y = [], []
        for coords in geo['coordinates']:
            x += [float(c[0]) for c in coords[0]]
            y += [float(c[1]) for c in coords[0]]
        return np.array(x), np.array(y)

    if geo['type'] == 'Polygon':
        coords = geo['coordinates'][0]
    elif geo['type'] in ('MultiPoint', 'LineString'):
        coords = geo['coordinates']
    else:
        return np.array([]), np.array([])

    return (np.array([float(c[0]) for c in coords]),
            np.array([float(c[1]) for c in coords]))
#
# end of geometry_to_xy


# loads a JSON annotation file into memory
#  -ifile: input JSON file to be read
#  -class_name: if given, only returns annotations with this class
#  -annotation_name: if given, only returns annotations with this name
def read_annotations(ifile, class_name=None, annotation_name=None):

    if ifile.endswith('.geojson'):
        data = geojson.load(open(ifile, 'r'))
        if hasattr(data, 'features'):
            data = data['features']

    elif ifile.endswith('.json'):

        # blank data if the file doesn't exist
        if not os.path.exists(ifile):
            return []

        # remove unwanted header bytes if they exist
        fix_annotations(ifile)

        # load the json data
        with open(ifile, 'r', encoding='utf-8') as fp:
            data = json.loads(fp.read())

    else:
        raise Exception

    # load the annotations
    # NOTE: this could be handled by a GeoJSON package?
    annotations = []
    for annotation in data:
        properties = annotation['properties']

        # class name, annotation name and attributes are all optional
        classification = properties.get('classification')
        cname = classification['name'] if classification else ""
        aname = properties.get('name', "")
        attributes = properties.get('attributes', {})

        x, y = geometry_to_xy(annotation['geometry'])
        annotations.append(
            sana.geo.Annotation(x, y, ifile, cname, aname,
                                attributes=attributes, is_micron=False, level=0))
    #
    # end of annotation loop

    # only return annotations matching the given class/annotation name
    if class_name is not None:
        annotations = [a for a in annotations
                       if fnmatch.fnmatch(a.class_name, class_name)]
    if annotation_name is not None:
        annotations = [a for a in annotations
                       if fnmatch.fnmatch(a.annotation_name, annotation_name)]

    return annotations
#
# end of read_annotations


# writes a list of Polygon annotations to a JSON annotation file
#  -ofile: location to write the annotations to
#  -annos: list of Polygon Annotations
def write_annotations(ofile, annos):

    # convert the Ann objects to json strings
    json_annos = [anno.to_geojson() for anno in annos]

    # write the file
    with open(ofile, 'w') as fp:
        json.dump(json_annos, fp, indent=2)
#
# end of write_annotations


# ---------------------------------------------------------------------------
# 7. main
# ---------------------------------------------------------------------------

def main(argv):
    project_path = argv[1] if len(argv) > 1 else None
    start_idx = int(argv[2]) if len(argv) > 2 else 0

    app = QApplication(argv)

    # a project given on the command line skips the startup prompt; anything
    # else (e.g. a bare slide folder) falls through to it rather than crashing
    project = None
    if project_path:
        try:
            project = prj.Project.open(project_path)
        except Exception as e:
            print(f"Not a project folder, opening the project chooser: {e}")

    # the window must stay referenced: a top-level widget is owned by Python,
    # so dropping the last reference destroys it and app.exec() returns at once
    window = SlideAnnotator(project=project, start_idx=start_idx, do_ask_name=False)
    window.show()

    sys.exit(app.exec())


if __name__ == '__main__':
    main(sys.argv)
