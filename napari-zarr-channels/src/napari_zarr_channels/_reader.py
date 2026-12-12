"""
napari reader for channel sets saved as  XXX_c1.zarr, XXX_c2.zarr, ...

Drop (or File > Open) any one of them and every sibling XXX_cN.zarr in the
same folder is opened too, each as its own layer named XXX_cN.

Also reads the older format (XXX.zarr + XXX.xml with interleaved channels,
see _old_format.py): its channels open as layers XXX_c1, XXX_c2, ...
Other .zarr folders are passed on to napari's built-in reader.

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

from ._old_format import parse_old, read_old_channels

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
# When a same-named set from another folder is already open, its layers get
# this suffix, e.g. "XXX_c1 [1]", "XXX_c1 [2]", ...
DUPLICATE_SUFFIX = " [{index}]"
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


def _item(p):
    """('new', folder, prefix, None) / ('old', folder, prefix, xml) / None."""
    parsed = _parse(p)
    if parsed is not None:
        return ("new", parsed[0], parsed[1], None)
    old = parse_old(p)
    if old is not None:
        return ("old", *old)
    return None


def get_reader(path):
    """npe2 reader hook: XXX_cN.zarr sets and old-format XXX.zarr / XXX.xml."""
    paths = path if isinstance(path, list) else [path]
    if paths and all(_item(p) is not None for p in paths):
        return read_channel_set
    # Any other .zarr folder: hand it to napari's built-in reader, so making
    # this plugin the preferred .zarr reader changes nothing for those.
    if paths and all(os.fspath(p).rstrip("/\\").lower().endswith(".zarr") for p in paths):
        try:
            from napari_builtins.io import napari_get_reader

            return napari_get_reader(path)
        except Exception:
            return None
    return None


def _norm(path) -> str:
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def _layers_already_open() -> tuple[set[str], set[str]]:
    """(layer names, normalized source paths) of layers in the viewer."""
    try:
        import napari

        viewer = napari.current_viewer()
        if viewer is None:
            return set(), set()
        names = {layer.name for layer in viewer.layers}
        sources = set()
        for layer in viewer.layers:
            md = layer.metadata or {}
            src = md.get("source_key") or md.get("source")
            if src:
                sources.add(_norm(src))
        return names, sources
    except Exception:
        return set(), set()


def _unique_suffix(base_names: list[str], taken: set[str]) -> str:
    """'' if no base name is taken, else the first free DUPLICATE_SUFFIX."""
    if not any(n in taken for n in base_names):
        return ""
    index = 1
    while True:
        suffix = DUPLICATE_SUFFIX.format(index=index)
        if not any(n + suffix in taken for n in base_names):
            return suffix
        index += 1


def _read_set(folder: Path, prefix: str, taken_names: set[str], open_sources: set[str]):
    import dask.array as da
    import zarr

    channels = _siblings(folder, prefix)
    if len(channels) == len(REORDER_COLORS):
        channels = [channels[i] for i in REORDER_COLORS]
    stage_xy = _stage_position(folder, prefix)

    # Skip channels whose data (same folder on disk) is already open.
    todo = [(pos, ch, zp) for pos, (ch, zp) in enumerate(channels) if _norm(zp) not in open_sources]
    # One shared index for the whole set, so its channels stay grouped.
    suffix = _unique_suffix([f"{prefix}_c{ch}" for _, ch, _ in todo], taken_names)

    layers = []
    for pos, ch, zpath in todo:
        name = f"{prefix}_c{ch}{suffix}"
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


def _read_old(folder: Path, prefix: str, xml: Path, taken_names: set[str], open_sources: set[str]):
    chans, source = read_old_channels(folder, prefix, xml)
    stage_xy = _stage_position(folder, prefix)
    keys = [f"{source}#c{k + 1}" for k in range(len(chans))]
    todo = [k for k in range(len(chans)) if _norm(keys[k]) not in open_sources]
    suffix = _unique_suffix([f"{prefix}_c{k + 1}" for k in todo], taken_names)

    layers = []
    for k in todo:
        layers.append((chans[k], {
            "name": f"{prefix}_c{k + 1}{suffix}",
            "colormap": COLORMAPS[k] if k < len(COLORMAPS) else "gray",
            "blending": BLENDING,
            "metadata": {
                "source": str(source),
                "source_key": keys[k],
                "format": "old",
                "xml": str(xml),
                "stage_xy": stage_xy,
            },
        }, "image"))
    return layers


def read_channel_set(path):
    paths = path if isinstance(path, list) else [path]

    # Every set touched by the dropped path(s), in drop order.
    sets: list[tuple] = []
    for p in paths:
        item = _item(p)
        if item[:3] not in [s[:3] for s in sets]:
            sets.append(item)

    # Dropping several channels of one set makes napari call this once per
    # path; skip channels whose folder an earlier call already opened.
    taken_names, open_sources = _layers_already_open()

    layers = []
    for kind, folder, prefix, xml in sets:
        if kind == "new":
            new = _read_set(folder, prefix, taken_names, open_sources)
        else:
            new = _read_old(folder, prefix, xml, taken_names, open_sources)
        for _, meta, _ in new:
            taken_names.add(meta["name"])
            md = meta["metadata"]
            open_sources.add(_norm(md.get("source_key") or md["source"]))
        layers.extend(new)

    if not layers:
        # Everything is already open: tell napari "handled, nothing to add".
        return [(None,)]
    return layers
