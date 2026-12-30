"""Image focus for Predictive Z Image. Heights are HAL microns, frames count from 0."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import math

import numpy as np

from storm_control.hal4000.focusLock import predictiveZ

try:
    import cv2
except ImportError:
    cv2 = None
    import scipy.ndimage


@dataclass(frozen=True)
class ImageSettings:
    blur_size_px: int = 51
    subsample: int = 5
    peak_fraction: float = 0.9
    max_min_std: float = 0.75
    center_frame: float = 20.
    min_neighbors: int = 4
    radius_um: float = 1500.
    quadratic_sigma_um: float = 1500.
    max_ir_difference_um: float = 15.
    reimage: bool = False
    reimage_max_frames: float = 5.
    reimage_max_attempts: int = 2

    def __post_init__(self):
        for key, value in vars(self).items():
            if isinstance(value, bool):
                continue
            if not math.isfinite(value) or value < 0 or (value == 0 and key != "center_frame"):
                raise ValueError("Predictive Z Image requires positive finite " + key)
        if (self.blur_size_px % 2 == 0 or self.min_neighbors < 3 or
                self.peak_fraction >= 1 or self.max_min_std > 1):
            raise ValueError("Predictive Z Image requires an odd blur_size_px, min_neighbors >= 3,"
                             " peak_fraction < 1 and max_min_std <= 1")


def focus_std(image, blur_size):
    """Std of the high-pass filtered, already subsampled image."""
    image = np.asarray(image, dtype=np.float32)
    if cv2 is not None:
        smooth = cv2.GaussianBlur(image, (blur_size, blur_size), 0)
    else:
        # The sigma and border that OpenCV derives from the kernel size.
        sigma = 0.3 * ((blur_size - 1) * 0.5 - 1) + 0.8
        smooth = scipy.ndimage.gaussian_filter(image, sigma, mode="mirror",
                                               truncate=(blur_size // 2) / sigma)
    return float(np.std(image - smooth))


def best_focus(stds, cfg):
    """Return (best frame, min(stds)/max(stds)). Missing frames give (None, None)."""
    stds = np.asarray(stds, dtype=float)
    if not len(stds) or not np.isfinite(stds).all() or stds.max() <= 0:
        return None, None
    stdsn = stds / stds.max()
    keep = stdsn > cfg.peak_fraction
    return float(np.average(np.where(keep)[0], weights=stdsn[keep])), float(stdsn.min())


class FocusMetric:
    """Score each frame of one movie as it arrives.

    The camera slot only copies the subsampled pixels. One worker computes the
    score, so that the GUI thread stays free for IR updates and frame callbacks.
    """
    def __init__(self, camera, cfg):
        self.camera, self.cfg = camera, cfg
        self.jobs = {}
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="focus-metric")
        camera.newFrame.connect(self.handleNewFrame)

    def handleNewFrame(self, frame):
        n = self.cfg.subsample
        image = frame.getData().reshape(frame.image_y, frame.image_x)[::n, ::n].astype(np.float32)
        self.jobs[frame.frame_number] = self.worker.submit(focus_std, image, self.cfg.blur_size_px)

    def ready(self, frame_number):
        job = self.jobs.get(frame_number)
        return job is not None and job.done()

    def value(self, frame_number):
        """nan if the camera did not deliver this frame or its score failed."""
        job = self.jobs.get(frame_number)
        if job is None:
            return math.nan
        try:
            return job.result()
        except Exception:
            logging.exception("Focus metric failed")
            return math.nan

    def finish(self):
        """Stop listening and wait for the frames already received."""
        if self.camera is not None:
            self.camera.newFrame.disconnect(self.handleNewFrame)
            self.camera = None
            self.worker.shutdown(wait=True)


@dataclass(frozen=True)
class Plan:
    """Where a field's Z came from. ir is what the IR surface alone predicts,
    or nan if it has no prediction."""
    z: float
    ir: float
    source: str
    neighbors: int = 0


class ImagePredictor(predictiveZ.Predictor):
    """Use the image surface where it has support, otherwise the IR surface.

    An image height is the pre-scan Z that puts the best frame of that field at
    center_frame. The saved target offset has no influence on it.
    """
    MIN_SPREAD_UM = 100.
    QUADRATIC_MIN_FIELDS = 10
    # Leverage of a fit at the new field: the variance of the prediction in units
    # of the scatter of single fields. It grows quickly with extrapolation.
    MAX_LEVERAGE = 4.
    MAX_LEVERAGE_IR_FAILED = 25.
    # Fields within this many distance_sigma_um support the nearby plane.
    NEAR_SIGMAS = 2.
    # A field repeated after more than this many others starts a new pass.
    NEW_PASS_FIELDS = 5
    # After Start Verified, how far to reuse the Z of a single field.
    NEAREST_MAX_UM = 800.

    def __init__(self, cfg, sign, image_cfg):
        super().__init__(cfg, sign)
        self.image_cfg = image_cfg
        self.focus = []  # All fields that count, latest last, each XY once.
        self.fresh = 0   # How many of them belong to the current pass over the sample.
        self.verified = None  # (x, y, z) of a field that the user focused.
        self.plan = None
        self.expected_shift = 0.

    # Fields placed by image are away from the target offset, possibly outside
    # the fitted IR interval. Continue the curve so that they still support the
    # IR surface, up to the distance that images may move Z away from it.
    def covers(self, offset):
        edge = np.clip(offset, self.curve.center - self.curve.span, self.curve.center + self.curve.span)
        return abs(self.tangentHeight(offset) - self.curve(edge)) <= self.image_cfg.max_ir_difference_um

    def height(self, offset):
        return self.tangentHeight(offset)

    def residual(self, target, observed):
        if self.curve is None:
            return math.nan  # Start Verified runs without a cross.
        # An image-driven field is away from the target offset on purpose.
        return super().residual(target, observed) + self.expected_shift

    def addFocus(self, x, y, z, ir):
        """Add a field that counts: its image height, and the IR prediction for it."""
        # A repeated field replaces its older measurement.
        for i in reversed(range(len(self.focus))):
            if math.hypot(self.focus[i][0] - x, self.focus[i][1] - y) < 5.:
                if i >= len(self.focus) - self.NEW_PASS_FIELDS:
                    self.fresh -= i >= len(self.focus) - self.fresh     # Reimaged at once
                elif i >= len(self.focus) - self.fresh:
                    self.fresh = 0      # Back at a field of this pass
                del self.focus[i]
        self.focus.append((x, y, z, ir))
        self.fresh += 1

    def predict(self, x, y, target, seed_only=False):
        self.plan = None
        ir = super().predict(x, y, target, seed_only)
        if ir is None:
            # A new cross (seed_only) has to stand on its own.
            if not seed_only:
                self.plan = self.planWithoutIR(x, y)
            return None if self.plan is None else self.plan.z
        z, count, source = self.imageEstimate(x, y)
        if z is None:
            self.plan = Plan(ir, ir, "IR", count)
        elif abs(z - ir) > self.image_cfg.max_ir_difference_um:
            self.plan = Plan(ir, ir, "IR, image estimate {:+.1f} um away".format(z - ir), count)
        else:
            self.plan = Plan(z, ir, source, count)
        return self.plan.z

    def imageEstimate(self, x, y):
        """Return (z or None, number of fields, source) from the fields that count.

        The nearby plane needs few fields and is as good as a quadratic where
        fields are close. Across a gap the curvature of the sample matters.
        """
        z, count = self.imageHeight(x, y, self.NEAR_SIGMAS * self.cfg.distance_sigma_um)
        if z is not None:
            return z, count, "image"
        z, count = self.weightedQuadratic(x, y)
        if z is not None:
            return z, count, "weighted quadratic fit"
        z, count = self.imageHeight(x, y)
        return z, count, "image"

    def nearestFields(self, x, y, radius, needed, limit=None):
        """Rows (dx, dy, z) of the nearest fields within radius, nearest first.

        Focus can drift between two passes over the sample. Use only fields of
        the current pass as soon as there are enough of them.
        """
        fields = np.asarray(self.focus, dtype=float).reshape(-1, 4)[:, :3] - (x, y, 0.)
        distance = np.hypot(fields[:, 0], fields[:, 1])
        inside = distance <= radius
        fresh = inside & (np.arange(len(fields)) >= len(fields) - self.fresh)
        if fresh.sum() >= needed:
            inside = fresh
        index = np.flatnonzero(inside)
        return fields[index[np.argsort(distance[index], kind="stable")]][:limit]

    def weightedQuadratic(self, x, y):
        """Robust quadratic Z(x, y), weighted by distance. Returns (z or None, count)."""
        sigma = self.image_cfg.quadratic_sigma_um
        points = self.nearestFields(x, y, 3. * sigma, self.QUADRATIC_MIN_FIELDS)
        if len(points) < self.QUADRATIC_MIN_FIELDS:
            return None, len(points)
        u, v = points[:, :2].T / sigma
        w = np.exp(-.5 * (u*u + v*v))
        w /= w.max()
        a = np.column_stack((np.ones(len(u)), u, v, u*u, u*v, v*v))
        beta = predictiveZ.robust_fit(a, points[:, 2], w)
        if beta is None:
            return None, len(points)
        # The fit at this field is the sum of gain * z. The sum of gain**2 is the
        # variance of the prediction in units of the scatter of single fields.
        gain = w * (a @ np.linalg.inv((a.T * w) @ a)[0])
        if not gain @ gain <= self.MAX_LEVERAGE:
            return None, len(points)
        return float(beta[0]), len(points)

    def imageHeight(self, x, y, radius=None):
        """Robust, distance-weighted plane through the nearest image heights at (x, y)."""
        points = self.nearestFields(x, y, min(radius or math.inf, self.image_cfg.radius_um),
                                    self.image_cfg.min_neighbors, self.cfg.surface_history_size)
        if len(points) < self.image_cfg.min_neighbors:
            return None, len(points)
        xy, z = points[:, :2] / self.cfg.distance_sigma_um, points[:, 2]
        w = np.exp(-.5 * np.sum(xy**2, axis=1))
        # Fit a slope only along directions that the fields span. With a single
        # row of fields, stage jitter must not define the slope across it.
        centered = xy - np.average(xy, axis=0, weights=w)
        variance, axes = np.linalg.eigh((centered * w[:, None]).T @ centered / w.sum())
        axes = axes[:, variance >= (self.MIN_SPREAD_UM / self.cfg.distance_sigma_um)**2]
        beta = predictiveZ.robust_fit(np.column_stack((np.ones(len(z)), xy @ axes)), z, w)
        if beta is None or not np.isfinite(beta[0]):
            return None, len(points)
        margin = self.cfg.surface_max_extrapolation_um
        if not z.min() - margin <= beta[0] <= z.max() + margin:
            return None, len(points)
        return float(beta[0]), len(points)

    def fitAll(self, x, y, order, max_leverage):
        """Robust polynomial Z(x, y) through all fields that count, or None."""
        fields = np.asarray(self.focus, dtype=float).reshape(-1, 4)
        if len(fields) < (self.QUADRATIC_MIN_FIELDS if order == 2 else self.image_cfg.min_neighbors):
            return None
        center = fields[:, :2].mean(axis=0)
        scale = max(1., abs(fields[:, :2] - center).max())
        def design(xy):
            u, v = ((np.atleast_2d(xy) - center) / scale).T
            columns = [np.ones(len(u)), u, v]
            return np.column_stack(columns + [u*u, u*v, v*v] if order == 2 else columns)
        a, b = design(fields[:, :2]), design((x, y))[0]
        beta = predictiveZ.robust_fit(a, fields[:, 2], np.ones(len(fields)))
        # robust_fit rejects a singular design, so that this inverse exists.
        if beta is None or b @ np.linalg.inv(a.T @ a) @ b > max_leverage:
            return None
        return float(b @ beta)

    def planWithoutIR(self, x, y, ir_failed=False):
        """Predict Z only from the fields that count. None if they do not allow it.

        ir_failed: a new cross failed as well. The alternative is to stop the
        run, so accept a fit of all fields and a longer extrapolation.
        """
        z, count, source = self.imageEstimate(x, y)
        if z is not None:
            return Plan(z, math.nan, source + ", no IR prediction", count)
        z = self.nearestHeight(x, y)
        if z is not None:
            return Plan(z, math.nan, "nearest valid field", 1)
        if ir_failed:
            # One surface cannot follow a whole sample. Better than to stop.
            for order, name in ((2, "quadratic"), (1, "plane")):
                z = self.fitAll(x, y, order, self.MAX_LEVERAGE_IR_FAILED)
                if z is not None:
                    return Plan(z, math.nan, name + " fit of all valid fields", len(self.focus))
        return None

    def nearestHeight(self, x, y):
        """Until enough fields count after Start Verified, keep the nearest Z."""
        if self.verified is None:
            return None
        fields = [self.verified] + [f[:3] for f in self.focus]
        # Of two equally near fields the later one wins: a measured focus
        # replaces the Z that the user set for the same field.
        distance, _, z = min((math.hypot(fx - x, fy - y), -i, fz)
                             for i, (fx, fy, fz) in enumerate(fields))
        return z if distance <= self.NEAREST_MAX_UM else None

    def rescanHeight(self, x, y, ir):
        """Z for a field that has no usable image focus, from the fields that do.

        Prefer the image estimate. Without enough fields for that, correct the
        IR prediction by the median image-IR difference.
        """
        z, _, _ = self.imageEstimate(x, y)
        if z is None:
            shifts = [f[2] - f[3] for f in self.focus if math.isfinite(f[3])]
            if math.isfinite(ir) and len(shifts) >= self.image_cfg.min_neighbors:
                z = ir + float(np.median(shifts))
        return z
