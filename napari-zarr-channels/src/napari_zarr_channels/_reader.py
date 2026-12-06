"""
napari reader for channel sets saved as  XXX_c1.zarr, XXX_c2.zarr, ...

Drop (or File > Open) any one of them and every sibling XXX_cN.zarr in the
same folder is opened too, each as its own layer named XXX_cN.

Each channel is processed like read_im_():
  * undo the square-root encoding:  float32(value) ** 2
  * reorder channels with REORDER_COLORS
  * flip / transpose each (reordered) channel with FH_FV_TS
  * read the stage position from XXX.xml (stored in layer.metadata)
Everything stays lazy (dask), so only the planes you look at are read.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

# ---- processing settings (same meaning as in read_im_) ----------------------
# Order in which channels are stacked. np.argsort([0, 1, 2, 3]) = no change.
REORDER_COLORS = np.argsort([0, 1, 2, 3])
# [flip_horizontal, flip_vertical, transpose] for each channel AFTER reordering.
FH_FV_TS = [
    [False, False, True],
    [False, True, True],
    [True, False, True],
    [False, False, True],
]
# Undo the sqrt encoding (value**2 as float32). Set False to show raw uint8.
UNDO_SQRT = True

# ---- display settings --------------------------------------------------------
# Colormap per layer position (after reordering); unlisted layers get "gray".
# e.g. ["magenta", "green", "cyan", "yellow"] to color the channels.
COLORMAPS = []
# napari's default "translucent"; use "additive" to overlay all channels.
BLENDING = "translucent"
# -----------------------------------------------------------------------------

_CHANNEL_RE = re.compile(r"^(?P<prefix>.+)_c(?P<ch>\d+)\.zarr$", re.IGNORECASE)
_STAGE_RE = re.compile(r'<stage_position type="custom">([^<]*)</')


def _parse(path) -> tuple[Path, str, int] | None:
    """Return (folder, prefix, channel) for a path like .../XXX_c2.zarr."""
    p = Path(os.fspath(path).rstrip("/\\"))
    m = _CHANNEL_RE.match(p.name)
    if not m or not p.is_dir():
        return None
    return p.parent, m.group("prefix"), int(m.group("ch"))


def _siblings(folder: Path, prefix: str) -> list[tuple[int, Path]]:
    """All XXX_cN.zarr folders with this exact prefix, sorted by N."""
    found = []
    for entry in folder.iterdir():
        m = _CHANNEL_RE.match(entry.name)
        if m and m.group("prefix") == prefix and entry.is_dir():
            found.append((int(m.group("ch")), entry))
    return sorted(found)


def _stage_position(folder: Path, prefix: str):
    """(x, y) from <stage_position> in XXX.xml, or None if not available."""
    xml_file = folder / (prefix.split(".")[0] + ".xml")
    try:
        found = _STAGE_RE.findall(xml_file.read_text(errors="ignore"))
        x, y = (float(v) for v in found[-1].split(","))
        return x, y
    except Exception:
        return None


def _process(data, flips):
    """Flip/transpose the last two axes like read_im_ does."""
    fh, fv, t = flips
    data = data[..., :: (-1 if fv else 1), :: (-1 if fh else 1)]
    if t:
        data = data.swapaxes(-2, -1)
    return data


def get_reader(path):
    """npe2 reader hook: claim only folders named XXX_cN.zarr."""
    paths = path if isinstance(path, list) else [path]
    if paths and all(_parse(p) is not None for p in paths):
        return read_channel_set
    return None  # let napari's other readers handle it


def _layers_already_open() -> set[str]:
    try:
        import napari

        viewer = napari.current_viewer()
        return {layer.name for layer in viewer.layers} if viewer else set()
    except Exception:
        return set()


def _read_set(folder: Path, prefix: str, skip: set[str]):
    import dask.array as da
    import zarr

    channels = _siblings(folder, prefix)
    if len(channels) == len(REORDER_COLORS):
        channels = [channels[i] for i in REORDER_COLORS]
    stage_xy = _stage_position(folder, prefix)

    layers = []
    for pos, (ch, zpath) in enumerate(channels):
        name = f"{prefix}_c{ch}"
        if name in skip:
            continue
        arr = zarr.open_array(str(zpath), mode="r")
        data = da.from_zarr(arr)
        if UNDO_SQRT:
            data = data.astype(np.float32) ** 2
        flips = FH_FV_TS[pos] if pos < len(FH_FV_TS) else (False, False, False)
        data = _process(data, flips)

        meta = {
            "name": name,
            "colormap": COLORMAPS[pos] if pos < len(COLORMAPS) else "gray",
            "blending": BLENDING,
            "metadata": {
                "source": str(zpath),
                "stage_xy": stage_xy,
                "flip_h_flip_v_transpose": list(flips),
                "sqrt_undone": UNDO_SQRT,
                **dict(arr.attrs),
            },
        }
        axes = arr.attrs.get("axes")
        if isinstance(axes, list) and len(axes) == data.ndim:
            meta["axis_labels"] = tuple(axes)
        layers.append((data, meta, "image"))
    return layers


def read_channel_set(path):
    paths = path if isinstance(path, list) else [path]

    # Every set touched by the dropped path(s), in drop order.
    sets: list[tuple[Path, str]] = []
    for p in paths:
        folder, prefix, _ = _parse(p)
        if (folder, prefix) not in sets:
            sets.append((folder, prefix))

    # Dropping several channels of one set makes napari call this once per
    # path; skip layers that an earlier call already added.
    skip = _layers_already_open()

    layers = []
    for folder, prefix in sets:
        new = _read_set(folder, prefix, skip)
        skip |= {meta["name"] for _, meta, _ in new}
        layers.extend(new)

    if not layers:
        # Everything is already open: tell napari "handled, nothing to add".
        return [(None,)]
    return layers
