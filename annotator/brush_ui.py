"""The Qt half of the brush: a dock panel and the controller that drives it.

brush.py holds the painting and the store and knows nothing about Qt.  This module is
the glue: it turns mouse events into strokes, pushes the result back into the main
window's masks, and asks it to redraw.

The contours are rebuilt from the masks after every stroke, so what is drawn always
follows what has been painted.  Rebuilding costs about 8 ms on a 1900x1618 slide, which
is cheap enough to do while the mouse is still down -- the refresh is throttled rather
than deferred to mouse-release, so a long stroke updates as it is drawn.
"""

import os

import numpy as np
import pdnl_sana as sana
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFileDialog,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QProgressBar, QPushButton, QRadioButton, QSlider,
                               QVBoxLayout, QWidget)

from brush import BrushEdit, EditStore
from brush_export import common_base

MIN_RADIUS, MAX_RADIUS, DEFAULT_RADIUS = 3, 120, 25
REFRESH_INTERVAL_MS = 50          # ~20 redraws a second while painting
STRUCTURE_OPTIONS = 3             # how many levels of source structure the export offers


class BrushWidget(QWidget):
    """Dock panel: turn the brush on, choose a side, set a size, undo, discard."""

    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.toggle_button = QPushButton("Brush mode")
        self.toggle_button.setCheckable(True)
        self.layout.addWidget(self.toggle_button)

        # Which side the brush paints.  GM and WM partition the tissue, so these are
        # not two independent tools: painting one necessarily erases the other.
        side = QHBoxLayout()
        self.gm_button = QRadioButton("GM  (G)")
        self.wm_button = QRadioButton("WM  (W)")
        self.gm_button.setChecked(True)
        self.side_group = QButtonGroup(self)
        self.side_group.addButton(self.gm_button)
        self.side_group.addButton(self.wm_button)
        side.addWidget(self.gm_button)
        side.addWidget(self.wm_button)
        self.layout.addLayout(side)

        size = QHBoxLayout()
        size.addWidget(QLabel("Size"))
        self.radius_slider = QSlider(Qt.Horizontal)
        self.radius_slider.setRange(MIN_RADIUS, MAX_RADIUS)
        self.radius_slider.setValue(DEFAULT_RADIUS)
        size.addWidget(self.radius_slider)
        self.radius_label = QLabel(str(DEFAULT_RADIUS))
        size.addWidget(self.radius_label)
        self.layout.addLayout(size)

        self.undo_button = QPushButton("Undo stroke")
        self.undo_button.setEnabled(False)
        self.layout.addWidget(self.undo_button)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: gray;")
        self.layout.addWidget(self.status)

        self.discard_button = QPushButton("Discard edits")
        self.discard_button.setEnabled(False)
        self.layout.addWidget(self.discard_button)

        self.export_button = QPushButton("Export project...")
        self.layout.addWidget(self.export_button)


class BrushController:
    """Drives the brush for whichever slide is loaded.

    Holds the working mask, routes mouse events into it, writes the edit out when a
    stroke ends, and keeps the window's masks and contours in step.
    """

    def __init__(self, window):
        self.window = window
        self.panel = window.brush_dock.widget

        self.edit = None              # BrushEdit for the current slide, None if no slide
        self.active = False
        self.painting = False         # is the mouse down
        self.last_point = None        # previous position of this stroke, (y, x)
        self.last_refresh = 0.0
        self.restore_contours = None  # the Display panel's setting before brush mode

        self.panel.toggle_button.toggled.connect(self.set_active)
        self.panel.radius_slider.valueChanged.connect(self.on_radius_changed)
        self.panel.gm_button.toggled.connect(self.push_cursor_state)
        self.panel.undo_button.clicked.connect(self.undo)
        self.panel.discard_button.clicked.connect(self.discard)
        self.panel.export_button.clicked.connect(self.export)

    # -- per-slide state ----------------------------------------------------

    @property
    def store(self):
        """The project's edit store, or None when no project is open."""
        project = getattr(self.window, "project", None)
        if project is None:
            return None
        return EditStore(project.path, user=getattr(project, "user", ""))

    def load_slide(self):
        """Start a working mask for the slide the window has just loaded.

        A saved edit for this slide replaces the archive's mask, so reopening a slide
        shows the painting rather than NEUSEG's original.  The original is still what
        BrushEdit measures against, which is what keeps the pixel count meaningful.
        """
        window = self.window
        if window.gm_mask is None or window.slide_entry is None:
            # No slide, so nothing to paint on.  Leaving brush mode on would let the
            # next stroke land on a stale mask and be saved under the new slide's name.
            self.edit = None
            self.set_active(False)
            return self.refresh_panel()

        gm = np.squeeze(window.gm_mask.img).astype(bool)
        tissue = np.squeeze(window.tissue_mask.img).astype(bool)
        self.edit = BrushEdit(gm, tissue)

        store = self.store
        record = store.load(window.slide_entry.name) if store else None
        if record is not None and record["gm_mask"].shape == gm.shape:
            self.edit.gm = record["gm_mask"].copy()
            self.push_to_window(redraw=True)

        self.refresh_panel()

    def set_active(self, on):
        """Enter or leave brush mode.

        Contours are forced on while painting -- the contour is the only feedback that
        shows where the boundary actually moved -- and the Display panel's own setting
        is put back on the way out.
        """
        self.active = bool(on) and self.edit is not None

        # Signals are blocked while the button is synced: setChecked emits toggled,
        # which calls straight back in here, and the re-entrant call would capture the
        # contour setting this one is about to overwrite.
        if self.panel.toggle_button.isChecked() != self.active:
            self.panel.toggle_button.blockSignals(True)
            self.panel.toggle_button.setChecked(self.active)
            self.panel.toggle_button.blockSignals(False)

        show_contours = self.window.overlay_dock.widget.show_contours
        if self.active:
            # only on the way in, so toggling twice cannot overwrite the real setting
            if self.restore_contours is None:
                self.restore_contours = show_contours.isChecked()
            show_contours.setChecked(True)
        elif self.restore_contours is not None:
            show_contours.setChecked(self.restore_contours)
            self.restore_contours = None
            # ROI snapping reads these, and they are only worth rebuilding once the
            # painting has stopped rather than after every stroke
            self.rebuild_polygons()

        # Qt delivers mouse moves without a button held only while tracking is on
        self.window.update_mouse_tracking()
        self.push_cursor_state()
        self.refresh_panel()

    # -- painting -----------------------------------------------------------

    def on_radius_changed(self, value):
        self.panel.radius_label.setText(str(value))
        self.push_cursor_state()

    def push_cursor_state(self):
        """Tell the canvas what ring to draw, or that there is none."""
        canvas = self.window.canvas
        canvas.brush_radius = (self.panel.radius_slider.value() if self.active else None)
        canvas.brush_gm = self.painting_gm
        canvas.update()

    def set_side(self, gm):
        """Choose which side the brush paints.  Bound to G and W in brush mode."""
        (self.panel.gm_button if gm else self.panel.wm_button).setChecked(True)

    @property
    def painting_gm(self):
        return self.panel.gm_button.isChecked()

    def press(self, point):
        """Mouse down: start a stroke.  `point` is (x, y) in image pixels."""
        if not self.active:
            return False

        self.painting = True
        self.last_point = (int(point[1]), int(point[0]))
        self.apply(self.last_point)
        return True

    def move(self, point):
        """Mouse move: keep the ring under the cursor, and paint if the button is down.

        Brush mode consumes every move, not just the ones while painting: the ring has
        to follow the cursor to be of any use, and nothing else should be reacting to
        the mouse while the brush owns it.
        """
        if not self.active:
            return False

        # QPoint wants ints, and event_to_image_coords divides by the zoom
        self.window.set_cursor_point(np.asarray(point, int))

        if self.painting:
            here = (int(point[1]), int(point[0]))
            self.apply(here, self.last_point)
            self.last_point = here

        return True

    def release(self):
        """Mouse up: finish the stroke, redraw once more, and save the edit."""
        if not (self.active and self.painting):
            return False

        self.painting = False
        self.last_point = None
        self.push_to_window(redraw=True)      # unthrottled, so the last move is shown
        self.save()
        self.refresh_panel()
        return True

    def apply(self, point, previous=None):
        """Paint one segment and show it, no more than every REFRESH_INTERVAL_MS."""
        import time

        radius = self.panel.radius_slider.value()
        self.edit.paint(previous or point, point, radius, self.painting_gm)

        now = time.monotonic() * 1000
        if now - self.last_refresh >= REFRESH_INTERVAL_MS:
            self.last_refresh = now
            self.push_to_window(redraw=True)

    def undo(self):
        if self.edit is None or self.edit.undo() is None:
            return
        self.push_to_window(redraw=True)
        self.save()
        self.refresh_panel()

    def discard(self):
        """Throw this slide's edit away and go back to NEUSEG's segmentation."""
        if self.edit is None:
            return

        store = self.store
        if store:
            store.delete(self.window.slide_entry.name)

        self.edit.revert()
        self.push_to_window(redraw=True)
        self.rebuild_polygons()
        self.refresh_panel()

    # -- pushing back into the window ---------------------------------------

    def push_to_window(self, redraw=False):
        """Copy the working mask into the window and rebuild what is drawn from it.

        WM is derived here rather than stored, because cache_boundaries asserts that GM
        and WM partition the tissue -- assigning GM alone would trip it on the first
        stroke.
        """
        window = self.window
        window.gm_mask = sana.image.frame_like(
            window.tissue_mask, self.edit.gm.astype(np.uint8))
        window.wm_mask = sana.image.frame_like(
            window.tissue_mask, self.edit.wm.astype(np.uint8))

        if redraw:
            window.cache_boundaries()
            window.plot_curves()

    def rebuild_polygons(self):
        """Retrace the polygons ROI snapping uses.

        Only worth doing when the painting stops: to_polygons walks the whole boundary,
        which is far more than a redraw needs.
        """
        window = self.window
        if window.gm_mask is None:
            return

        window.gm_polys, window.gm_holes = window.gm_mask.to_polygons()
        window.wm_polys, window.wm_holes = window.wm_mask.to_polygons()

        # 0 = background, 1 = GM, 2 = WM, which is what the cursor ray casting walks
        window.segmentation_mask = window.tissue_mask.copy()
        window.segmentation_mask.img += window.wm_mask.img
        window.canvas.mask = window.segmentation_mask

    def save(self):
        """Write the edit, or remove it once the slide is back to NEUSEG's mask."""
        store = self.store
        if store is None or self.edit is None or self.window.slide_entry is None:
            return

        name = self.window.slide_entry.name
        if self.edit.is_modified:
            store.save(name, self.edit, self.window.slide_entry.npz_path)
        else:
            store.delete(name)            # an undone edit should not linger as a file

    def export(self):
        """Open the export dialog, once there is a project with slides in it."""
        project = getattr(self.window, "project", None)
        if project is None or not project.entries:
            return self.window.error_dialog("Open a project with slides in it first.")

        ExportDialog(self.window).exec()

    # -- panel state --------------------------------------------------------

    def refresh_panel(self):
        """Keep the panel, and the Run NEUSEG button, honest about this slide."""
        panel = self.panel
        has_slide = self.edit is not None
        modified = has_slide and self.edit.is_modified

        panel.toggle_button.setEnabled(has_slide)
        for widget in (panel.gm_button, panel.wm_button, panel.radius_slider):
            widget.setEnabled(self.active)
        panel.undo_button.setEnabled(self.active and bool(self.edit._undo))
        panel.discard_button.setEnabled(modified)

        if not has_slide:
            panel.status.setText("")
        elif modified:
            store = self.store
            record = store.load(self.window.slide_entry.name) if store else None
            who = f" - {record['user']}" if record and record["user"] else ""
            when = f" - {record['modified_utc'][:16]}" if record else ""
            panel.status.setText(f"{self.edit.n_changed:,} px edited{who}{when}")
        else:
            panel.status.setText("NEUSEG segmentation, unedited")

        # A slide with edits cannot be re-run: a run would replace the painted mask in
        # memory, and there is no sensible way to merge the two.  Discarding the edits
        # is the way back.
        run_button = self.window.segmentation_dock.widget.run_button
        run_button.setEnabled(not modified)
        run_button.setToolTip("Discard the brush edits to re-run NEUSEG"
                              if modified else "")


class ExportWorker(QThread):
    """Runs the project export off the GUI thread, reporting each slide."""

    progress = Signal(int, int, str)     # done, total, slide name
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, entries, store, out_root, base):
        super().__init__()
        self.entries, self.store = entries, store
        self.out_root, self.base = out_root, base

    def run(self):
        try:
            from brush_export import export_project
            self.finished_ok.emit(export_project(
                self.entries, self.store, self.out_root, self.base,
                progress=lambda d, t, n: self.progress.emit(d, t, n)))
        except Exception as error:
            self.failed.emit(str(error))


class ExportDialog(QDialog):
    """Pick where the export goes, and how much of the source structure to keep."""

    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Export NEUSEG archive")
        self.window = window
        self.worker = None

        entries = window.project.entries
        store = window.brush.store
        edited = sum(1 for e in entries if store and store.has(e.name))

        layout = QVBoxLayout()
        self.setLayout(layout)
        layout.addWidget(QLabel(
            f"{len(entries)} slides - {edited} with brush edits, "
            f"{len(entries) - edited} unchanged"))

        # where to write
        row = QHBoxLayout()
        self.out_field = QLineEdit()
        row.addWidget(self.out_field)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.choose_folder)
        row.addWidget(browse)
        layout.addLayout(row)

        # Flat first, because slides need not share a tree at all.  The structure
        # options are the folders every slide really does sit under, so each one is a
        # cut point that exists rather than a guess.
        layout.addWidget(QLabel("Structure"))
        self.structure = QComboBox()
        self.bases = [None]
        self.structure.addItem("Flat - filenames only")
        # Only the first few levels above the shared folder: walking all the way to
        # the filesystem root offers a dozen cut points nobody would pick.
        base = common_base(entries)
        while base and len(self.bases) <= STRUCTURE_OPTIONS:
            parent = os.path.dirname(base)
            if parent in ("", os.sep):
                break
            self.structure.addItem(os.path.relpath(entries[0].npz_path, parent))
            self.bases.append(parent)
            base = parent
        layout.addWidget(self.structure)

        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setStyleSheet("color: gray;")
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)
        self.export_button = QPushButton("Export")
        self.export_button.setDefault(True)
        self.export_button.clicked.connect(self.start)
        buttons.addWidget(self.export_button)
        layout.addLayout(buttons)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Export to")
        if folder:
            self.out_field.setText(folder)

    def start(self):
        out_root = self.out_field.text().strip()
        if not out_root:
            self.status.setText("Choose a folder to export to.")
            return

        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self.progress.setRange(0, len(self.window.project.entries))
        self.progress.show()

        self.worker = ExportWorker(self.window.project.entries, self.window.brush.store,
                                   out_root, self.bases[self.structure.currentIndex()])
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_ok.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_progress(self, done, total, name):
        self.progress.setValue(done)
        self.status.setText(f"{done} / {total}   {name}")

    def on_done(self, result):
        lines = [f"{result['total']} slides written to {result['out_root']}",
                 f"   {result['edited']} rebuilt with brush edits",
                 f"   {result['copied']} copied unchanged"]
        if result["skipped"]:
            lines.append(f"   {result['skipped']} skipped - archive missing")
        if result["renamed"]:
            lines.append(f"   {len(result['renamed'])} renamed to avoid a name clash")
        lines.append(f"   {os.path.basename(result['csv'])} written")
        QMessageBox.information(self, "Export complete", "\n".join(lines))
        self.accept()

    def on_failed(self, message):
        self.progress.hide()
        self.export_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.status.setText(f"Export failed: {message}")
