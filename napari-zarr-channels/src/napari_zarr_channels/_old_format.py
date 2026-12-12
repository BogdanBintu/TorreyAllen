"""
Older microscope format: one XXX.zarr (or XXX/data) per field of view, with all
channels interleaved frame by frame, described by XXX.xml.

Ported from read_im(path): channel count from <z_offsets> (last ':' field),
uint8 data squared as float32, frames split into channels, and for the
'.fast.zarr' layout the channels combined as [c1+c2, c3, c4, c0].
No flips or transposes. Everything stays lazy (dask).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

_Z_OFFSETS_RE = re.compile(r'<z_offsets type="string">([^<]*)</')


def _xml_for(path: Path) -> Path:
    return path.parent / (path.name.split(".")[0] + ".xml")


def parse_old(path):
    """(folder, prefix, xml_path) if path is an old-format XXX.zarr or XXX.xml, else None."""
    p = Path(os.fspath(path).rstrip("/\\"))
    if p.suffix.lower() == ".zarr" and p.is_dir():
        xml = _xml_for(p)
    elif p.suffix.lower() == ".xml" and p.is_file():
        xml = p
    else:
        return None
    try:
        if "<z_offsets" not in xml.read_text(errors="ignore"):
            return None
    except OSError:
        return None
    return p.parent, p.name.split(".")[0], xml


def read_old_channels(folder: Path, prefix: str, xml: Path):
    """List of (dask array (z, y, x), source path) per channel, like read_im()."""
    import dask.array as da

    txt = xml.read_text(errors="ignore")
    zstack = _Z_OFFSETS_RE.findall(txt)[-1]
    nchannels = int(zstack.split(":")[-1])

    is_fast = ".fast.zarr" in txt
    if is_fast:
        source = folder / (prefix + ".zarr")
        image = da.from_zarr(str(source))
    else:
        fov = prefix.split("_")[-1]
        source = folder / fov / "data"
        image = da.from_zarr(str(source))[1:]
    if image.dtype == "uint8":
        image = image.astype(np.float32)
        image = image * image

    nzs = (image.shape[0] // nchannels) * nchannels
    # Same as image[:nzs].reshape(nz, nchannels, y, x).swapaxes(0, 1), but
    # strided slicing keeps one frame per chunk (fast, lazy).
    chans = [image[c:nzs:nchannels] for c in range(nchannels)]
    if is_fast and nchannels >= 5:
        chans = [chans[1] + chans[2], chans[3], chans[4], chans[0]]
    return chans, source
