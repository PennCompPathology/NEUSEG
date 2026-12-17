"""Export a project's slides as a fresh NEUSEG archive, with brush edits applied.

Every slide in the project gets an npz and a `_log.pkl` in the output tree, whether or
not it was painted: untouched slides are byte-for-byte copies, edited ones are rebuilt
with the painted masks and freshly traced contours.  One complete directory is what lets
downstream code change a single root path instead of deciding per slide where to look.

By default the export is a flat folder of npz and `_log.pkl` pairs.  A project's slides
need not share any structure -- they can be imported from anywhere on the machine -- so
there is not always a directory tree to recreate.  When the slides do share a common
parent, passing `base` restores the structure below it instead.

Re-running an export is safe and repeats itself: it reads only the archives and the
edits, and holds no state of its own.

No Qt here either -- the annotator calls `export_project` and shows what it returns.
"""

import json
import os
import shutil
import sys

import numpy as np

from brush import write_csv


def common_base(entries):
    """The deepest directory every slide sits under, or None if they share nothing.

    Only a suggestion, for the GUI to offer and the user to confirm -- never a default.
    What it returns depends on which slides the project holds: a project of CBD slides
    alone has a common base one level deeper than the same project with one Picks slide
    added, so using it unasked would silently change the export's shape.

    None means a flat export is the only sensible option: the slides were imported from
    unrelated places and there is no tree to restore.
    """
    paths = [os.path.abspath(e.npz_path) for e in entries]
    if not paths:
        return None

    base = (os.path.dirname(paths[0]) if len(paths) == 1
            else os.path.commonpath(paths))

    # a root, or one level below it, is not a structure worth rebuilding
    return None if os.path.dirname(base) in ("", os.sep) else base


def mirror_path(path, out_root, base=None):
    """Where `path` lands under the output root.

    base=None puts the file straight in out_root under its own name.  Flat is the
    default because slides can be imported from unrelated folders, in which case there
    is no shared structure to rebuild; a folder of npz/pkl pairs always works.

    Passing `base` cuts that prefix and recreates the rest, so an archive at
    /data/x/NEUSEG/MFC/CBD/<case>/<block>/s.npz with base=/data/x/NEUSEG exports to
    <out_root>/MFC/CBD/<case>/<block>/s.npz.  A path that does not sit under `base`
    falls back to flat rather than being forced somewhere it does not belong.
    """
    path = os.path.abspath(path)

    if base is not None:
        base = os.path.abspath(base)
        if os.path.commonpath([path, base]) == base:
            return os.path.join(out_root, os.path.relpath(path, base))

    return os.path.join(out_root, os.path.basename(path))


def plan_destinations(entries, out_root, base=None):
    """Decide where every slide goes, keeping each npz and its log together.

    A flat export leans on filenames being unique and they need not be: the same slide
    name can be imported from two different folders.  Rather than let one silently
    overwrite the other, a clashing name gains its parent folder as a suffix.  The log
    is named from the npz's final name, so a renamed pair stays a pair.

    Returns {npz_path: (npz_destination, log_destination)} and a list of
    (slide name, new filename) for whatever had to be renamed.
    """
    taken, plan, renamed = set(), {}, []

    for entry in entries:
        destination = mirror_path(entry.npz_path, out_root, base)

        if destination in taken:
            parent = os.path.basename(os.path.dirname(os.path.abspath(entry.npz_path)))
            stem, extension = os.path.splitext(destination)
            candidate, n = f"{stem}__{parent}{extension}", 2
            while candidate in taken:            # two folders of the same name, somehow
                candidate, n = f"{stem}__{parent}_{n}{extension}", n + 1
            destination = candidate
            renamed.append((entry.name, os.path.basename(destination)))

        taken.add(destination)
        plan[entry.npz_path] = (destination, os.path.splitext(destination)[0] + "_log.pkl")

    return plan, renamed


def export_project(entries, store, out_root, base=None, progress=None):
    """Write every slide in `entries` to `out_root`, edits applied.

    entries  : project.SlideEntry objects -- each has .name, .npz_path, .log_path
    store    : a brush.EditStore
    out_root : directory to write into; created if missing
    base     : prefix to cut off each source path, restoring the structure below it.
               None (the default) writes a flat folder.  `common_base(entries)` finds a
               shared parent if there is one, to offer rather than to assume
    progress : optional callable(done, total, slide_name), for the GUI's progress bar

    Returns a summary dict: how many slides were edited, copied and skipped, the CSV
    path, the base used, and anything that had to be renamed.
    """
    entries = list(entries)
    out_root = os.path.abspath(out_root)
    os.makedirs(out_root, exist_ok=True)

    plan, renamed = plan_destinations(entries, out_root, base)
    rows, counts = [], {"edited": 0, "copied": 0, "skipped": 0}

    for done, entry in enumerate(entries):
        if progress is not None:
            progress(done, len(entries), entry.name)

        # [2] Where this slide and its log go, decided up front so clashes are resolved
        destination, log_destination = plan[entry.npz_path]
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
            _rebuild(entry.npz_path, record["gm_mask"], destination,
                     record.get("tissue_mask"))
            counts["edited"] += 1
            rows.append((entry.name, "Yes", record["n_px_changed"],
                         record["user"], record["modified_utc"]))

        # [5] The log travels with its archive, unchanged -- nothing in it describes the
        # segmentation, only the scaling the pipeline read.
        if entry.log_path and os.path.exists(entry.log_path):
            shutil.copy2(entry.log_path, log_destination)

    if progress is not None:
        progress(len(entries), len(entries), "")

    # [6] The sheet goes in the export, so the directory explains itself
    csv_path = os.path.join(out_root, "brush_edits.csv")
    write_csv(csv_path, rows)

    return {**counts, "total": len(entries), "csv": csv_path,
            "renamed": renamed, "out_root": out_root, "base": base}


def _rebuild(source_npz, gm_mask, destination, tissue_mask=None):
    """Copy one archive with its GM/WM (and erased tissue) masks and contours replaced.

    Everything else -- thumbnail, cells, feature heatmap -- is carried over untouched:
    the brush changes where the boundaries sit, not what was measured.
    """
    # imported here so this module still imports when neuseg is not on the path.
    # neuseg is not installed; it sits beside annotator/, so the repo root has to be
    # put on the path first, as the annotator's NEUSEG worker does.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from neuseg.tissue import render_contours

    with np.load(source_npz, allow_pickle=False) as blob:
        arrays = {key: blob[key] for key in blob.files}

    # [1] Re-derive the pair from the painted GM.  Clipping to tissue and taking WM as
    # the complement is what keeps `gm | wm == tissue`, which cache_boundaries asserts.
    tissue = arrays["tissue_mask"][..., 0].astype(bool)
    if tissue_mask is not None:
        # the eraser only removes tissue, so the edit can never add any back
        tissue &= np.asarray(tissue_mask, bool)
        original = arrays["tissue_mask"]
        arrays["tissue_mask"] = tissue.reshape(original.shape).astype(original.dtype)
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
