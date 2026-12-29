"""Fit independent focus surfaces once per Make Mask export."""

import os

import numpy as np


def fit_z_ransac(x, y, z, degree=1, *, threshold, n_trials=1000, seed=0):
    """Return a surface predictor and an inlier mask, ignoring nonfinite triples."""
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")
    if not isinstance(n_trials, (int, np.integer)) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")

    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    if not x.shape == y.shape == z.shape:
        raise ValueError("x, y and z must have matching shapes")
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xv, yv, zv = x[valid], y[valid], z[valid]
    p = 3 if degree == 1 else 6
    if zv.size < p:
        raise ValueError(f"Need at least {p} finite positions")

    # Center before squaring to handle large absolute stage coordinates.
    x0, y0 = xv.mean(), yv.mean()
    sx, sy = xv.std(), yv.std()
    if sx == 0 or sy == 0:
        raise ValueError("Both x and y must vary")

    def design(a, b):
        u, v = np.broadcast_arrays((np.asarray(a, float) - x0) / sx,
                                   (np.asarray(b, float) - y0) / sy)
        terms = [np.ones_like(u), u, v]
        if degree == 2:
            terms.extend([u*u, u*v, v*v])
        return np.stack(terms, axis=-1)

    A = design(xv, yv)
    if np.linalg.matrix_rank(A) < p:
        raise ValueError("The XY positions do not uniquely determine this surface")

    rng = np.random.default_rng(seed)
    best_score = (0, -np.inf)
    best_mask = None
    for _ in range(n_trials):
        idx = rng.choice(zv.size, size=p, replace=False)
        coeff, _, rank, _ = np.linalg.lstsq(A[idx], zv[idx], rcond=None)
        if rank < p:
            continue
        error = np.abs(A @ coeff - zv)
        mask = error <= threshold
        count = np.count_nonzero(mask)
        if count < p or count < best_score[0]:
            continue
        score = (count, -np.sum(error[mask]**2))
        if score > best_score:
            best_score, best_mask = score, mask
            if count == zv.size:
                break
    if best_mask is None:
        raise RuntimeError("No valid fit found. Check the calibration points.")

    mask = best_mask
    for _ in range(10):
        coeff, _, rank, _ = np.linalg.lstsq(A[mask], zv[mask], rcond=None)
        if rank < p:
            raise RuntimeError("Inliers do not uniquely determine the surface")
        updated = np.abs(A @ coeff - zv) <= threshold
        if np.array_equal(mask, updated):
            break
        mask = updated

    if mask.sum() < p or np.linalg.matrix_rank(A[mask]) < p:
        raise RuntimeError("Insufficient independent inliers. Check the calibration points.")

    def predict(x_new, y_new):
        return design(x_new, y_new) @ coeff

    inliers = np.zeros_like(valid)
    inliers[valid] = mask
    return predict, inliers


class MaskFocus:
    """Calibration file rows are X,Y,Z,offset in stage units, without a header."""

    def __init__(self, filename, global_offset):
        self.filename = os.path.abspath(filename)
        self.global_offset = float(global_offset)
        if not np.isfinite(self.global_offset):
            raise ValueError("Global offset must be finite")
        data = np.loadtxt(self.filename, delimiter=",", ndmin=2, encoding="utf-8-sig")
        if data.shape[1] != 4:
            raise ValueError("Expected four comma-separated columns of X,Y,Z,offset")
        x, y, z, offset = data.T
        self.offset, offset_inliers = fit_z_ransac(x, y, offset, degree=2, threshold=3.0)
        self.z, z_inliers = fit_z_ransac(x, y, z, degree=2, threshold=20.0)
        self.z_origin = self.z(0, 0)
        print("Make Mask: {} control points, {} Z inliers, {} offset inliers."
              .format(len(data), z_inliers.sum(), offset_inliers.sum()), flush=True)

    def extend(self, route, output_filename):
        """Evaluate at the exact XY coordinates Steve writes, preserving visit order."""
        if os.path.exists(output_filename) and os.path.samefile(self.filename, output_filename):
            raise ValueError("The calibration file is also an output file. "
                             "Move it or change the output directory before exporting.")
        x, y = route.T
        z = np.round(self.z(x, y) - self.z_origin, 1)
        offset = np.round(self.offset(x, y) + self.global_offset, 4)
        rows = np.column_stack((x, y, z, offset))
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite mask position. Check the calibration and XY coordinates.")
        return rows
