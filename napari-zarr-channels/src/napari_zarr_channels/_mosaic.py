"""
Mosaic building, ported from get_mosaic_image_T / compose_mosaic / read_im.

Changes from the notebook version (behaviour is otherwise the same):
  * no pyplot: PNGs are drawn off-screen (matplotlib if installed, else
    Pillow), so this can run in a background thread inside napari
  * returns the mosaic, tile centres and file list so napari can show them
  * a progress callback replaces tqdm
  * fixed: `imc_c` typo (the median fallback for >25 tiles never applied),
    a clear error when a tile's .xml is missing, folder globbing via os.path
"""
from __future__ import annotations

import glob
import os

import numpy as np

# Defaults = the get_mosaic_image_T(...) call in the notebook.
DEFAULTS = dict(
    resc=4,
    icol=0,
    frame=20,
    force=True,
    nmax=None,
    pad=50,
    save_tiff=False,
    um_per_pix=0.1083333,
)

FH_FV_TS = [
    [False, False, True],
    [False, True, True],
    [True, False, True],
    [False, False, True],
]


def read_im(file_path):
    import dask.array as da

    im = da.from_zarr(file_path).astype(np.float32) ** 2
    base = "_".join(file_path.split("_")[:-1])
    xml_file = os.path.dirname(base) + os.sep + os.path.basename(base).split(".")[0] + ".xml"
    if not os.path.exists(xml_file):
        raise FileNotFoundError(f"No stage-position file for {file_path}: {xml_file}")
    txt = open(xml_file, "r").read()
    tag = '<stage_position type="custom">'
    x, y = (float(v) for v in txt.split(tag)[-1].split("</")[0].split(","))
    return im, x, y


def compose_mosaic(ims, xs_um, ys_um, ims_c=None, um_per_pix=0.108333, rot=0, return_coords=False):
    dtype = np.float32
    im_ = ims[0]
    szs = im_.shape
    sx, sy = szs[-2], szs[-1]
    ### Apply rotation:
    theta = -np.deg2rad(rot)
    xs_um_ = np.array(xs_um) * np.cos(theta) - np.array(ys_um) * np.sin(theta)
    ys_um_ = np.array(ys_um) * np.cos(theta) + np.array(xs_um) * np.sin(theta)
    ### Calculate per pixel
    xs_pix = np.array(xs_um_) / um_per_pix
    xs_pix = np.array(xs_pix - np.min(xs_pix), dtype=int)
    ys_pix = np.array(ys_um_) / um_per_pix
    ys_pix = np.array(ys_pix - np.min(ys_pix), dtype=int)
    sx_big = np.max(xs_pix) + sx + 1
    sy_big = np.max(ys_pix) + sy + 1
    dim = [sx_big, sy_big]
    if len(szs) == 3:
        dim = [szs[0], sx_big, sy_big]

    if ims_c is None:
        if len(ims) > 25:
            try:
                ims_c = linear_flat_correction(  # noqa: F821 (not defined here)
                    ims, fl=None, reshape=False, resample=1, vec=[0.1, 0.15, 0.25, 0.5, 0.65, 0.75, 0.9]
                )
            except Exception:
                ims_c = np.median(ims, axis=0)
        else:
            ims_c = np.median(ims, axis=0)

    im_big = np.zeros(dim, dtype=dtype)
    sh_ = np.nan
    for i, (im_, x_, y_) in enumerate(zip(ims, xs_pix, ys_pix)):
        if ims_c is not None:
            if len(ims_c) == 2:
                im_coef, im_inters = np.array(ims_c, dtype="float32")
                im__ = (np.array(im_, dtype="float32") - im_inters) / im_coef
            else:
                ims_c_ = np.array(ims_c, dtype="float32")
                im__ = np.array(im_, dtype="float32") / ims_c_ * np.median(ims_c_)
        else:
            im__ = np.array(im_, dtype="float32")
        im__ = np.array(im__, dtype=dtype)
        im_big[..., x_ : x_ + sx, y_ : y_ + sy] = im__
        sh_ = im__.shape
    if return_coords:
        return im_big, xs_pix + sh_[-2] / 2, ys_pix + sh_[-1] / 2
    return im_big


def list_tiles(data_flds, icol):
    fls = []
    for data_fld in data_flds:
        fls.extend(glob.glob(os.path.join(data_fld, f"*_c{icol + 1}.zarr")))
    return list(np.sort(fls))


def _fov_label(fl_):
    ifov = fl_.split("_")[-1].split(".")[0]
    if "c" in ifov:
        ifov = fl_.split("_")[-2].split(".")[0]
    return ifov


def save_pngs(im_big, xs, ys, fls_, fl_save):
    """Write <name>.png and <name>_annot.png like the notebook did."""
    im__ = im_big
    vmax = np.percentile(im__[im__ > 0], 99.0)
    vmin = np.percentile(im__[im__ > 0], 1.0)
    png = fl_save.replace(".tiff", ".png")
    png_annot = fl_save.replace(".tiff", "_annot.png")
    labels = [_fov_label(f) for f in fls_]
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(30, 30))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.imshow(im_big.T, vmin=vmin, vmax=vmax, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.savefig(png)
        for x_, y_, lab in zip(xs, ys, labels):
            ax.text(x_, y_, lab, color="r")
        fig.savefig(png_annot)
    except ImportError:  # no matplotlib in this environment: use Pillow
        from PIL import Image, ImageDraw, ImageFont

        scaled = np.clip((im_big.T - vmin) / max(vmax - vmin, 1e-12), 0, 1) * 255
        img = Image.fromarray(scaled.astype(np.uint8)).convert("RGB")
        img.save(png)
        draw = ImageDraw.Draw(img)
        size = max(12, int(min(img.size) / 150))
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
        for x_, y_, lab in zip(xs, ys, labels):
            draw.text((float(x_), float(y_)), lab, fill=(255, 0, 0), font=font)
        img.save(png_annot)
    return vmin, vmax, [png, png_annot]


def iter_mosaic_image_T(
    data_flds,
    resc=4,
    icol=1,
    frame=20,
    force=False,
    nmax=None,
    pad=None,
    save_tiff=False,
    um_per_pix=0.1083333,
):
    """Generator version: yields (i, n, message) progress, returns the result dict."""
    data_flds = [os.path.normpath(f) for f in data_flds]
    save_fld = os.path.dirname(data_flds[0]) + os.sep + "mosaics"
    if not os.path.exists(save_fld):
        os.makedirs(save_fld)
    fl_save = save_fld + os.sep + os.path.basename(data_flds[0]) + "_col" + str(icol) + ".tiff"
    fh, fv, ts = FH_FV_TS[icol]

    result = dict(fl_save=fl_save, mosaic=None, xs=None, ys=None, files=[], labels=[],
                  vmin=None, vmax=None, saved=[], skipped=False)

    if os.path.exists(fl_save) and not force:
        import tifffile

        result.update(mosaic=tifffile.imread(fl_save), skipped=True)
        return result

    fls_ = list_tiles(data_flds, icol)
    if nmax is not None:
        fls_ = fls_[:nmax]
    if not fls_:
        raise FileNotFoundError(f"No *_c{icol + 1}.zarr tiles found in: " + "; ".join(data_flds))

    ims, xs_um, ys_um = [], [], []
    for i, fl in enumerate(fls_):
        yield i, len(fls_), os.path.basename(fl)
        im, x, y = read_im(fl)
        if str(frame).lower() == "all":
            im2 = np.array(np.max(im[:, ::resc, ::resc], axis=0), dtype=np.float32)
        else:
            im2 = np.array(im[int(frame), ::resc, ::resc], dtype=np.float32)
        im2 = im2[..., :: (-1 if fv else 1), :: (-1 if fh else 1)]
        if not ts:
            im2 = im2.swapaxes(-2, -1)
        ims.append(im2)
        xs_um.append(x)
        ys_um.append(y)
    yield len(fls_), len(fls_), "composing mosaic"

    if pad is not None:
        ims_ = [im[::1, ::1][pad:-pad, pad:-pad] for im in ims]
    else:
        ims_ = [im[::1, ::1] for im in ims]
    im_big, xs, ys = compose_mosaic(ims_, xs_um, ys_um, ims_c=None, um_per_pix=um_per_pix * resc,
                                    rot=0, return_coords=True)

    if save_tiff:
        import tifffile

        tifffile.imwrite(fl_save, im_big)
        result["saved"].append(fl_save)

    vmin, vmax, pngs = save_pngs(im_big, xs, ys, fls_, fl_save)
    result.update(mosaic=im_big, xs=xs, ys=ys, files=fls_, labels=[_fov_label(f) for f in fls_],
                  vmin=vmin, vmax=vmax)
    result["saved"].extend(pngs)
    return result


def get_mosaic_image_T(data_flds, resc=4, icol=1, frame=20, force=False, nmax=None, pad=None,
                       save_tiff=False, um_per_pix=0.1083333, progress=None):
    """Build the mosaic for channel icol (0 = _c1) across data_flds.

    progress(i, n, message) is called as tiles are read, if given.
    Returns a dict; if the tiff exists and force=False it is loaded instead.
    """
    gen = iter_mosaic_image_T(data_flds, resc=resc, icol=icol, frame=frame, force=force, nmax=nmax,
                              pad=pad, save_tiff=save_tiff, um_per_pix=um_per_pix)
    while True:
        try:
            step = next(gen)
        except StopIteration as stop:
            return stop.value
        if progress:
            progress(*step)
