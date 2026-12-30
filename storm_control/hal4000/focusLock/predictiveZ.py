"""Numerics for Predictive Z. All positions and IR offsets use HAL microns."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Settings:
    surface_history_size: int = 50
    surface_radius_um: float = 1000.
    surface_min_neighbors: int = 10
    surface_fit_order: int = 1
    distance_sigma_um: float = 500.
    initialization_radius_um: float = 300.
    initialization_z_step_um: float = 3.
    calibration_history_size: int = 100
    calibration_fit_order: int = 3
    calibration_update_interval: int = 1
    calibration_min_frames: int = 10
    calibration_max_gap_ms: float = 150.
    calibration_trim_fraction: float = 0.15
    calibration_min_r2: float = 0.90
    ir_frames: int = 3
    ir_timeout_s: float = 2.
    initialization_timeout_s: float = 20.
    warning_window: int = 5
    warning_same_sign: int = 4
    warning_threshold_um: float = 3.
    warning_cooldown_fovs: int = 20
    surface_max_extrapolation_um: float = 8.
    probe_discard_frames: int = 2
    probe_frames: int = 5

    def __post_init__(self):
        for key, value in vars(self).items():
            if key == "probe_discard_frames" and value == 0:
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Predictive Z requires positive finite " + key)
        if (self.surface_fit_order not in (1, 2) or self.calibration_fit_order not in (1, 2, 3)
                or self.calibration_trim_fraction >= .4 or self.calibration_min_r2 >= 1
                or self.calibration_min_frames < 6 or self.probe_frames < 3
                or self.warning_same_sign > self.warning_window
                or not 5 <= self.surface_min_neighbors <= self.surface_history_size
                or self.initialization_radius_um > self.surface_radius_um):
            raise ValueError("Inconsistent Predictive Z settings")


def robust_fit(x, y, weights):
    """Huber IRLS with a MAD scale and a rank check on the weighted design."""
    w = weights
    for _ in range(8):
        root = np.sqrt(w)
        beta, _, rank, s = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)
        if rank < x.shape[1] or s[-1] < s[0] * 1.e-4:
            return None
        r = y - x @ beta
        scale = max(1.e-6, 1.4826 * np.median(abs(r - np.median(r))))
        w = weights * np.minimum(1., 1.345 * scale / np.maximum(abs(r), 1.e-12))
    return beta


@dataclass(frozen=True)
class Calibration:
    center: float
    span: float
    coefficients: np.ndarray

    def covers(self, offset):
        return abs(offset - self.center) <= self.span + 1.e-9

    def __call__(self, offset):
        x = (np.asarray(offset) - self.center) / self.span
        return np.polynomial.polynomial.polyval(x, self.coefficients)


MAX_PROBE_ERROR = .30


class CenterProbeDisagreement(ValueError):
    """Two arms agree and the center triplet fails the same slope test."""


def probe_error(curve, group):
    """Worst pairwise Z difference error, relative to the measured Z span."""
    return np.ptp(curve(group[:, 0]) - group[:, 1]) / np.ptp(group[:, 1])


def fit_calibration(anchors, scans, order, sign):
    """Fit a single relative f(O). Each trajectory has its own unknown intercept.

    Subtract within-trajectory means of *each polynomial feature* and Z.
    Stationary probes retain at least half of total trajectory weight.
    """
    groups = list(anchors) + list(scans)
    offsets = np.concatenate([g[:, 0] for g in groups])
    center = (offsets.min() + offsets.max()) / 2.
    span = np.ptp(offsets) / 2.
    if span < 1.e-6:
        return None
    xs, ys, ws = [], [], []
    for i, g in enumerate(groups):
        x = np.vander((g[:, 0] - center) / span, order + 1, increasing=True)[:, 1:]
        xs.append(x - x.mean(axis=0))
        ys.append(g[:, 1] - g[:, 1].mean())
        weight = 1. if i < len(anchors) else min(1., len(anchors) / len(scans))
        ws.append(np.full(len(g), weight / len(g)))
    x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(ws)
    # If a cubic turns around, try a lower order. Never extrapolate a fit.
    for degree in range(order, 0, -1):
        beta = robust_fit(x[:, :degree], y, w)
        if beta is None or not np.all(np.isfinite(beta)):
            continue
        c = np.r_[0., beta]
        d = np.polynomial.polynomial.polyder(c)
        sites = [-1., 1.]
        if degree == 3 and d[2]:
            sites.append(np.clip(-d[1] / (2 * d[2]), -1., 1.))
        if np.min(sign * np.polynomial.polynomial.polyval(sites, d)) <= 0:
            continue
        curve = Calibration(center, span, c)
        # Cross-check physical step sizes against the stationary probes.
        errors = np.array([probe_error(curve, g) for g in anchors])
        if (np.median(errors) <= MAX_PROBE_ERROR and
                np.count_nonzero(errors <= MAX_PROBE_ERROR) >= 3):
            return curve
    return None


def stationary_fit(probes, step, order, sign):
    """Try the full fit first. If necessary, give each probe site one vote.

    A single extreme offset can dominate the polynomial design even with
    Huber weights on Z residuals. Use the median signed endpoint response
    to identify mutually consistent sites before retrying the shared fit.
    """
    anchors, labels, details = [], [], []
    for label, rows in zip(("L", "D", "R", "U", "C"), probes):
        g = np.asarray(sorted(rows, key=lambda row: row[1]), dtype=float)
        if g.shape != (3, 2) or not np.isfinite(g).all():
            details.append(label + " incomplete")
            continue
        dz = np.ptp(g[:, 1])
        offsets = "/".join("{:.5f}".format(o) for o in g[:, 0])
        details.append("{} {} (Z {:.2f}, span {:.2f})".format(label, offsets, g[1, 1], dz))
        if dz >= step and np.all(np.diff(g[:, 0]) * sign > 0):
            anchors.append(g)
            labels.append(label)
    report = "\nIR at -/lock/+, lock Z and span (um)\n" + "\n".join(details)
    if len(anchors) < 3:
        raise ValueError("Only {}/5 monotone probe sites with enough Z span. Need 3.".format(
            len(anchors)) + report)

    curve = fit_calibration(anchors, [], order, sign)
    if curve is not None:
        return curve, anchors

    # All sites were locked to the same target. Use a common secant only
    # for agreement near that target, including the middle reading.
    slopes = [np.ptp(g[:, 1]) / (g[-1, 0] - g[0, 0]) for g in anchors
              if np.ptp(g[:, 0]) >= 2.e-6]
    if len(slopes) < 3:
        raise ValueError("Insufficient IR span at three probe sites." + report)
    slope = float(np.median(slopes))
    # Only differences matter. Use a unit scale during screening and
    # restrict the final calibration domain to the sites that agree.
    candidate = Calibration(np.median([g[1, 0] for g in anchors]), 1., np.array([0., slope]))
    errors = [probe_error(candidate, g) for g in anchors]
    agreed = [g for g, e in zip(anchors, errors) if e <= MAX_PROBE_ERROR]
    if len(agreed) < 3:
        scores = ", ".join("{} {:.0%}".format(k, e) for k, e in zip(labels, errors))
        spans = ", ".join("{} {:.0%}".format(k, probe_error(candidate, g[[0, 2]]))
                          for k, g in zip(labels, anchors))
        failure = ValueError
        if len(agreed) == 2 and "C" in labels and errors[labels.index("C")] > MAX_PROBE_ERROR:
            failure = CenterProbeDisagreement
        raise failure(("Shared fit failed. Only {}/5 sites agree within {:.0%} (need 3)."
                       "\nMedian slope test {}\nEndpoint errors {}").format(
                           len(agreed), MAX_PROBE_ERROR, scores, spans) + report)
    # Refit without the high-leverage sites. Never let a discarded probe
    # extend the domain used for motion or enter subsequent scan updates.
    curve = fit_calibration(agreed, [], order, sign)
    if curve is None:
        offsets = np.concatenate([g[:, 0] for g in agreed])
        span = np.ptp(offsets) / 2.
        curve = Calibration(offsets.min() + span, span, np.array([0., slope * span]))
    return curve, agreed


def scan_group(rows, speed, duration, cfg, sign):
    """Rows are (integer camera timestamp in ns, offset), one per fresh sample."""
    if (len(rows) < cfg.calibration_min_frames or not np.isfinite(speed) or
            speed == 0 or not np.isfinite(duration) or duration <= 0):
        return None
    t = np.array([ns - rows[0][0] for ns, _ in rows], dtype=float) * 1.e-9
    o = np.array([offset for _, offset in rows])
    gaps = np.diff(t)
    if (not np.isfinite(o).all() or np.any(gaps <= 0) or
            gaps.max() * 1000 > cfg.calibration_max_gap_ms or
            not .75 * duration <= t[-1] <= 1.1 * duration):
        return None
    trim = cfg.calibration_trim_fraction * t[-1]
    keep = (t >= trim) & (t <= t[-1] - trim)
    o, z = o[keep], speed * t[keep]
    if len(o) < 5 or np.ptp(o) < 1.e-6:
        return None
    slope, intercept = np.polyfit(z, o, 1)
    r2 = 1. - np.sum((o - slope * z - intercept)**2) / np.sum((o - o.mean())**2)
    if slope * sign <= 0 or r2 < cfg.calibration_min_r2:
        return None
    return np.column_stack((o, z))


class Predictor:
    def __init__(self, cfg, sign):
        self.cfg, self.sign = cfg, sign
        self.surface = deque(maxlen=cfg.surface_history_size)
        self.scans = deque(maxlen=cfg.calibration_history_size)
        self.errors = deque(maxlen=cfg.warning_window)
        self.seeds, self.anchors = [], []
        self.curve = None
        self.cooldown = self.since_fit = 0

    def initialize(self, seeds, probes):
        # One independent group per XY, each containing settled (offset,Z) pairs.
        curve, anchors = stationary_fit(probes, self.cfg.initialization_z_step_um,
                                        self.cfg.calibration_fit_order, self.sign)
        # Keep the shared response across a spatial jump when the new probes
        # overlap its domain and still validate its step sizes.
        combined = None
        if self.scans and self.curve is not None and self.curve.covers(curve.center):
            combined = fit_calibration(anchors, self.scans, self.cfg.calibration_fit_order, self.sign)
        if combined is None:
            self.scans.clear()
        self.curve, self.seeds, self.anchors = combined or curve, list(seeds), anchors
        self.errors.clear()
        self.cooldown = self.since_fit = 0

    def covers(self, offset):
        """Whether an IR reading may be translated to another offset."""
        return self.curve.covers(offset)

    def height(self, offset):
        return self.curve(offset)

    def predict(self, x, y, target, seed_only=False):
        c, cfg = self.curve, self.cfg
        if c is None or not c.covers(target):
            return None
        points = []
        def collect(group):
            for xx, yy, z, o in group:
                dx, dy = xx - x, yy - y
                if not self.covers(o) or math.hypot(dx, dy) > cfg.surface_radius_um:
                    continue
                if any(math.hypot(dx - a, dy - b) < 1. for a, b, _ in points):
                    continue
                points.append((dx, dy, z + self.height(target) - self.height(o)))
        if not seed_only:
            collect(reversed(self.surface))
        if len(points) < cfg.surface_min_neighbors:
            # Only allow a smaller fit while there is local bootstrap support.
            if not any(self.covers(o) and math.hypot(xx-x, yy-y) <= cfg.surface_radius_um
                       for xx, yy, _, o in self.seeds):
                return None
            collect(self.seeds)
        if len(points) < 5:
            return None
        u, v, z = np.asarray(points).T
        u, v = u / cfg.distance_sigma_um, v / cfg.distance_sigma_um
        w = np.exp(-.5 * (u*u + v*v))
        design = np.column_stack((np.ones(len(u)), u, v))
        if cfg.surface_fit_order == 2 and len(points) >= 20:
            quadratic = np.column_stack((design, u*u, u*v, v*v))
            beta = robust_fit(quadratic, z, w)
        else:
            beta = None
        if beta is None:
            beta = robust_fit(design, z, w)
        if beta is None or not np.isfinite(beta[0]):
            return None
        # Bound the fit relative to the offset-corrected local Z range.
        margin = cfg.surface_max_extrapolation_um
        if not z.min() - margin <= beta[0] <= z.max() + margin:
            return None
        return float(beta[0])

    def tangentHeight(self, offset):
        """f(offset), continued along the boundary tangent outside the fit."""
        c = self.curve
        edge = np.clip(offset, c.center - c.span, c.center + c.span)
        derivative = np.polynomial.polynomial.polyder(c.coefficients)
        slope = np.polynomial.polynomial.polyval((edge-c.center)/c.span, derivative) / c.span
        return c(edge) + (offset-edge)*slope

    def residual(self, target, observed):
        # A large scattering error can leave the fitted interval. Use a
        # boundary tangent for warning magnitude only, never for motion.
        return float(self.tangentHeight(target) - self.tangentHeight(observed))

    def commit(self, point, residual, rows, speed, duration):
        """Only called after a completed film. A rejected trace never replaces a good curve."""
        self.surface.append(point)
        if np.isfinite(residual):
            self.errors.append(residual)
        cfg = self.cfg
        group = scan_group(rows, speed, duration, cfg, self.sign)
        if group is not None:
            self.since_fit += 1
            candidate = (list(self.scans) + [group])[-cfg.calibration_history_size:]
            if self.since_fit >= cfg.calibration_update_interval:
                self.since_fit = 0
                try:
                    curve = fit_calibration(self.anchors, candidate, cfg.calibration_fit_order, self.sign)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    curve = None
                if curve is not None:
                    self.curve = curve
                    self.scans.append(group)
            else:
                self.scans.append(group)
        if self.cooldown:
            self.cooldown -= 1
        elif len(self.errors) == cfg.warning_window:
            median = float(np.median(self.errors))
            n = sum(e * median > 0 for e in self.errors)
            if n >= cfg.warning_same_sign and abs(median) >= cfg.warning_threshold_um:
                self.cooldown = cfg.warning_cooldown_fovs
                return ("Predictive Z deviation {:+.2f} um (median over {} fields, {} with same sign)."
                        .format(median, len(self.errors), n))
