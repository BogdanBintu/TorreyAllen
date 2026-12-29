"""Best focus-lock offset estimate at every movie frame, from a TorreyAllen .off file.

    from frame_offsets import frame_offsets
    offset = frame_offsets("Conv_zscan1__1042.off")        # offset[0] is frame 1

Why not read the "offset" column directly? HAL writes it when the frame callback
runs, not when the frame was exposed. Callbacks stall and then arrive in bursts, so
many rows repeat one old IR reading. This function instead:
  1. keeps each fresh, good IR reading once, timed by the IR camera's own clock;
  2. rebuilds the exposure times of the movie frames, which are evenly spaced
     because the camera free-runs after its first encoder trigger;
  3. puts both on the host clock using the fastest deliveries (delays only add time);
  4. fits a smooth curve offset(time) and evaluates it at each frame's mid-exposure.
"""
import sys
import warnings

import numpy as np


def _read_off(path):
    with open(path) as f:
        names = f.readline().split()
        rows = [line.split() for line in f if line.strip()]
    # A line cut short by a crash is dropped.
    rows = [r for r in rows if len(r) == len(names)]
    need = ("frame", "offset", "good-offset", "main-ms", "ir-new", "ir-time-ns",
            "ir-received-ms")
    missing = [n for n in need if n not in names]
    if missing:
        raise ValueError("{}: missing columns {} (older .off format?)".format(path, missing))
    if not rows:
        raise ValueError("{}: no complete rows".format(path))
    return {n: [r[i] for r in rows] for i, n in enumerate(names)}


def _robust_polyfit(x, y, degree):
    """Huber-weighted polynomial fit. Returns coefficients, covariance, AICc."""
    A = np.vander(x, degree + 1)
    w = np.ones_like(y)
    for _ in range(30):
        s = np.sqrt(w)[:, None]
        coef = np.linalg.lstsq(A * s, y * s[:, 0], rcond=None)[0]
        res = y - A @ coef
        scale = max(1.4826 * np.median(np.abs(res)), 1e-6)
        w = 1.0 / np.maximum(1.0, np.abs(res) / (1.5 * scale))
    n, k = len(y), degree + 1
    rss = max(np.sum(w * res**2), 1e-12)
    cov = np.linalg.inv(A.T @ (A * w[:, None])) * rss / (n - k)
    p = k + 1
    aicc = n * np.log(rss / n) + 2 * p + 2 * p * (p + 1) / (n - p - 1)
    return coef, cov, aicc


def frame_offsets(path, n_frames=None, frame_ms=25.0, cam_latency_ms=18.0,
                  ir_latency_ms=37.0, timing_sd_ms=12.0, max_degree=2, details=False):
    """Return the estimated offset (.off units) at frames 1..n_frames.

    n_frames        default: the last frame number in the file.
    frame_ms        movie frame period. 25 ms in humanTorrey.xml / mouseTorreyV2.xml.
    cam_latency_ms  mid-exposure -> fastest frame callback of the movie camera.
                    ~ 25/2 exposure + ~11/2 rolling-shutter readout.
    ir_latency_ms   mid-exposure -> fastest receipt of the IR frame.
                    ~ 33.3/2 exposure + ~20 readout and transfer.
    timing_sd_ms    uncertainty of (ir_latency_ms - cam_latency_ms), used only in "sd".
    max_degree      highest polynomial degree tried (chosen by AICc).
    details         True returns a dict: frame, offset, sd, extrapolated, and the fit.

    The latencies are estimates, not measurements. Only their difference matters: a
    1 ms error shifts every offset by slope * 1 ms (about 0.0015 at 20 um/s).
    """
    c = _read_off(path)
    num = {k: np.array(c[k], dtype=float) for k in
           ("frame", "offset", "good-offset", "main-ms", "ir-new", "ir-received-ms")}

    # 1. Fresh, valid IR readings.
    ok = ((num["ir-new"] == 1) & (num["good-offset"] == 1) & np.isfinite(num["offset"])
          & np.isfinite(num["ir-received-ms"]))
    ok &= np.array([s.lower() != "nan" for s in c["ir-time-ns"]])
    idx = np.flatnonzero(ok)
    if len(idx) < 6:
        raise ValueError("{}: only {} fresh good IR readings, need 6".format(path, len(idx)))
    # Integer subtraction: these timestamps are too large for exact float arithmetic.
    ns = [int(c["ir-time-ns"][i]) for i in idx]
    t_ir = np.array([v - ns[0] for v in ns]) / 1e6
    if np.any(np.diff(t_ir) <= 0):
        raise ValueError("{}: IR timestamps are not increasing".format(path))
    y = num["offset"][idx]

    # 2-3. Fastest delivery on each path fixes its clock. Host times are rounded down to
    # ~15.6 ms Windows ticks, which biases both minima alike and so nearly cancels.
    k = num["frame"] - 1
    lag = num["main-ms"] - frame_ms * k
    half = k < k.max() / 2
    if half.any() and (~half).any() and lag[~half].min() < lag[half].min() - 16:
        warnings.warn("{}: frames arrive faster than frame_ms={} allows".format(path, frame_ms))
    ir_zero = (num["ir-received-ms"][idx] - t_ir).min() - ir_latency_ms
    n = int(n_frames or num["frame"].max())
    t = lag.min() - cam_latency_ms + frame_ms * np.arange(n) - ir_zero

    # 4. Smooth curve. Time is scaled to about [-1, 1] for conditioning.
    mid, span = t_ir.mean(), np.ptp(t_ir) / 2
    fits = []
    for degree in range(1, max_degree + 1):
        if len(y) < degree + 4:
            break
        coef, cov, aicc = _robust_polyfit((t_ir - mid) / span, y, degree)
        slope = np.polyval(np.polyder(coef), (np.r_[t, t_ir] - mid) / span) / span
        # The stage moves one way, so a curve that turns round is not physical.
        if degree == 1 or np.all(slope > 0) or np.all(slope < 0):
            fits.append((aicc, degree, coef, cov, slope[:n]))
    _, degree, coef, cov, slope = min(fits, key=lambda f: f[0])

    u = (t - mid) / span
    offset = np.polyval(coef, u)
    if not details:
        return offset
    A = np.vander(u, degree + 1)
    sd = np.sqrt(np.einsum("ij,jk,ik->i", A, cov, A) + (slope * timing_sd_ms)**2)
    return {"frame": np.arange(1, n + 1), "offset": offset, "sd": sd,
            "extrapolated": (t < t_ir[0]) | (t > t_ir[-1]),
            "frame_time_ms": t, "ir_time_ms": t_ir, "ir_offset": y, "degree": degree,
            "residual_sd": np.std(y - np.polyval(coef, (t_ir - mid) / span), ddof=degree + 1)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python frame_offsets.py movie.off [more.off ...]")
    for name in sys.argv[1:]:
        r = frame_offsets(name, details=True)
        print("# {}: {} IR readings, degree {} fit".format(name, len(r["ir_offset"]), r["degree"]))
        print("frame offset sd extrapolated")
        for row in zip(r["frame"], r["offset"], r["sd"], r["extrapolated"]):
            print("{:d} {:.4f} {:.4f} {:d}".format(*row[:3], int(row[3])))
