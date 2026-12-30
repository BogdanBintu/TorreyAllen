"""Image focus for Predictive Z Image. Heights are HAL microns, frames count from 0."""
from collections import deque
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
    """Where a field's Z came from. ir is what the IR surface alone predicts."""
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

    def __init__(self, cfg, sign, image_cfg):
        super().__init__(cfg, sign)
        self.image_cfg = image_cfg
        self.focus = deque(maxlen=cfg.surface_history_size)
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
        # An image-driven field is away from the target offset on purpose.
        return super().residual(target, observed) + self.expected_shift

    def addFocus(self, x, y, z, ir):
        """Add a field that counts: its image height, and the IR prediction for it."""
        self.focus.append((x, y, z, ir))

    def predict(self, x, y, target, seed_only=False):
        self.plan = None
        ir = super().predict(x, y, target, seed_only)
        if ir is None:
            return None
        z, count = self.imageHeight(x, y)
        if z is None:
            self.plan = Plan(ir, ir, "IR", count)
        elif abs(z - ir) > self.image_cfg.max_ir_difference_um:
            self.plan = Plan(ir, ir, "IR, image estimate {:+.1f} um away".format(z - ir), count)
        else:
            self.plan = Plan(z, ir, "image", count)
        return self.plan.z

    def imageHeight(self, x, y):
        """Robust, distance-weighted plane through nearby image heights at (x, y)."""
        points = []
        for xx, yy, z, _ in reversed(self.focus):
            dx, dy = xx - x, yy - y
            # A repeated field replaces its older measurement.
            if (math.hypot(dx, dy) <= self.image_cfg.radius_um and
                    not any(math.hypot(dx - a, dy - b) < 5. for a, b, _ in points)):
                points.append((dx, dy, z))
        if len(points) < self.image_cfg.min_neighbors:
            return None, len(points)
        points = np.asarray(points)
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

    def rescanHeight(self, x, y, ir):
        """Z for a field that has no usable image focus, from the fields that do.

        Prefer the nearby image heights. Without enough of them, correct the IR
        prediction by the median image-IR difference of all fields that count.
        """
        z, _ = self.imageHeight(x, y)
        if z is not None:
            return z
        fields = []
        for xx, yy, zz, field_ir in reversed(self.focus):
            if not any(math.hypot(xx - a, yy - b) < 5. for a, b, _ in fields):
                fields.append((xx, yy, zz - field_ir))
        if len(fields) < self.image_cfg.min_neighbors:
            return None
        return ir + float(np.median([shift for _, _, shift in fields]))
