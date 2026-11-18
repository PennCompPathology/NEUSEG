"""Export a project's slides as a fresh NEUSEG archive, with brush edits applied.

Every slide in the project gets an npz and a `_log.pkl` in the output tree, whether or
not it was painted: untouched slides are byte-for-byte copies, edited ones are rebuilt
with the painted masks and freshly traced contours.  One complete directory is what lets
downstream code change a single root path instead of deciding per slide where to look.

Each file is recreated at its own source path under the output root, so the export is
an exact copy of the directory structure the slides were imported from.  That keeps it
independent of which slides happen to be in the project, and makes a filename collision
between two different folders impossible.

Re-running an export is safe and repeats itself: it reads only the archives and the
edits, and holds no state of its own.

No Qt here either -- the annotator calls `export_project` and shows what it returns.
"""

import json
import os
import shutil

import numpy as np

from brush import is_stale, write_csv


def mirror_path(path, out_root):
    """Where `path` lands under the output root.

    The source's own absolute path is recreated under out_root, with the drive and the
    leading separator stripped so it joins as a relative path.  An archive at
    /data/.../NEUSEG/MFC/CBD/<case>/<block>/<slide>.npz therefore exports to
    <out_root>/data/.../NEUSEG/MFC/CBD/<case>/<block>/<slide>.npz -- the same structure,
    so pointing a reader at the export means changing one root and nothing else.
    """
    _, rest = os.path.splitdrive(os.path.abspath(path))

    return os.path.join(out_root, rest.lstrip("/\\"))


def export_project(entries, store, out_root, progress=None):
    """Write every slide in `entries` to `out_root`, edits applied.

    entries  : project.SlideEntry objects -- each has .name, .npz_path, .log_path
    store    : a brush.EditStore
    out_root : directory to write into; created if missing
    progress : optional callable(done, total, slide_name), for the GUI's progress bar

    Returns a summary dict: how many slides were edited, copied, skipped and stale,
    the CSV path, and a list of the stale slide names.
    """
    entries = list(entries)
    out_root = os.path.abspath(out_root)
    os.makedirs(out_root, exist_ok=True)

    rows, stale, counts = [], [], {"edited": 0, "copied": 0, "skipped": 0}

    for done, entry in enumerate(entries):
        if progress is not None:
            progress(done, len(entries), entry.name)

        # [2] Recreate this slide's own path under the output root
        destination = mirror_path(entry.npz_path, out_root)
        os.makedirs(os.path.dirname(destination), exist_ok=True)

        record = store.load(entry.name)

        if not os.path.exists(entry.npz_path):
            counts["skipped"] += 1
            rows.append((entry.name, "MISSING", "", "", ""))
            continue

        if record is None:
            # [3] Never painted: copy the archive through untouched.  copy2 keeps the
            # mtime, so a later export can still tell the two apart.
            shutil.copy2(entry.npz_path, destination)
            counts["copied"] += 1
            rows.append((entry.name, "No", 0, "", ""))
        else:
            # [4] Painted: rebuild the archive around the new mask
            if is_stale(record):
                stale.append(entry.name)
            _rebuild(entry.npz_path, record["gm_mask"], destination)
            counts["edited"] += 1
            rows.append((entry.name, "Yes", record["n_px_changed"],
                         record["user"], record["modified_utc"]))

        # [5] The log travels with its archive, unchanged -- nothing in it describes the
        # segmentation, only the scaling the pipeline read.
        if entry.log_path and os.path.exists(entry.log_path):
            log_destination = mirror_path(entry.log_path, out_root)
            os.makedirs(os.path.dirname(log_destination), exist_ok=True)
            shutil.copy2(entry.log_path, log_destination)

    if progress is not None:
        progress(len(entries), len(entries), "")

    # [6] The sheet goes in the export, so the directory explains itself
    csv_path = os.path.join(out_root, "brush_edits.csv")
    write_csv(csv_path, rows)

    return {**counts, "total": len(entries), "csv": csv_path,
            "stale": stale, "out_root": out_root}


def _rebuild(source_npz, gm_mask, destination):
    """Copy one archive with its GM/WM masks and contours replaced.

    Everything else -- thumbnail, tissue mask, cells, feature heatmap -- is carried over
    untouched: the brush changes where the GM/WM boundary sits, not what was measured.
    """
    # imported here so this module still imports when neuseg is not on the path
    from neuseg.tissue import render_contours

    with np.load(source_npz, allow_pickle=False) as blob:
        arrays = {key: blob[key] for key in blob.files}

    # [1] Re-derive the pair from the painted GM.  Clipping to tissue and taking WM as
    # the complement is what keeps `gm | wm == tissue`, which cache_boundaries asserts.
    tissue = arrays["tissue_mask"][..., 0].astype(bool)
    gm = np.asarray(gm_mask, bool) & tissue
    wm = tissue & ~gm

    if gm.shape != tissue.shape:
        raise ValueError(f"{os.path.basename(source_npz)}: edit is {gm.shape}, "
                         f"archive tissue mask is {tissue.shape}")

    arrays["gm_mask"] = gm
    arrays["wm_mask"] = wm

    # [2] The stored contours are traced from the masks, so they have to be retraced --
    # leaving them would ship an archive whose contours disagree with its own masks.
    contours = render_contours(arrays["thumbnail"], gm, wm, tissue)
    arrays["gmwm_contours"] = np.array(json.dumps(contours))

    # [3] Temp file then rename, the same way sana.utils.save_arrays writes, so an
    # interrupted export cannot leave a half-written archive
    temp = destination + ".tmp.npz"
    np.savez_compressed(temp, **arrays)
    os.replace(temp, destination)
