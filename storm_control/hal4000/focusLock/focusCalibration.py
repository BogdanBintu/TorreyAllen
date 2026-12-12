"""Motorized-Z calibration recording and inverse calibration interpolation."""

import csv
import json
import math
import os
from pathlib import Path

import numpy
from PyQt5 import QtCore


DEFAULT_MOVING_AVERAGE_WINDOW = 5


def validateMovingAverageWindow(window):
    if not isinstance(window, (int, numpy.integer)) or window < 1:
        raise ValueError("calibrated_z.moving_average_window must be a positive integer (1 disables smoothing).")
    return int(window)


def readCalibration(source, default_metric, moving_average_window=DEFAULT_MOVING_AVERAGE_WINDOW):
    """Average repeated encoder Z, smooth neighboring Z pairs, then invert."""
    window = validateMovingAverageWindow(moving_average_window)
    source = source.strip()
    metric = default_metric
    if source.startswith("["):
        pairs = numpy.asarray(json.loads(source), dtype=float)
    else:
        path = Path(os.path.expandvars(os.path.expanduser(source)))
        if path.suffix.lower() == ".json":
            with path.open(encoding="utf-8-sig") as fp:
                pairs = numpy.asarray(json.load(fp), dtype=float)
        else:
            rows = []
            metrics = set()
            with path.open(newline="", encoding="utf-8-sig") as fp:
                reader = csv.DictReader(fp)
                if not {"z_um", "offset_nm"}.issubset(reader.fieldnames or []):
                    raise ValueError("Calibration CSV must contain z_um and offset_nm columns.")
                for row in reader:
                    recorded_metric = (row.get("offset_metric") or "").strip().lower()
                    if recorded_metric:
                        metrics.add(recorded_metric)
                    if (row.get("valid") or "").strip().lower() in ("0", "false", "no"):
                        continue
                    value = (row.get("offset_nm") or "").strip()
                    if not value:
                        continue
                    offset = float(value)
                    # Missing two-spot fits are recorded as NaN. They do not
                    # contribute a zero or other fabricated calibration point.
                    if math.isnan(offset):
                        continue
                    rows.append((float(row["z_um"]), offset))
            if len(metrics) > 1:
                raise ValueError("The calibration file contains multiple IR offset metrics.")
            if metrics:
                metric = metrics.pop()
            pairs = numpy.asarray(rows, dtype=float)

    if (pairs.ndim != 2 or pairs.shape[0] < 2 or pairs.shape[1] != 2 or
            not numpy.isfinite(pairs).all()):
        raise ValueError("Enter at least two finite [Z in microns, IR offset in nm] pairs.")

    positions, inverse = numpy.unique(pairs[:, 0], return_inverse=True)
    if positions.size < 2:
        raise ValueError("Calibration requires at least two distinct encoder Z positions.")
    offsets = 0.001 * (numpy.bincount(inverse, weights=pairs[:, 1]) / numpy.bincount(inverse))

    # Smooth only after reducing all frames at each Z to a single offset.
    # Average both coordinates over complete windows. This preserves a linear
    # Z/offset relationship even when valid encoder positions are irregularly
    # spaced, and avoids padding artifacts in the extrapolation slopes.
    # Keep short tables unchanged if fewer than two full windows would fit.
    applied_window = 1
    if 1 < window < positions.size:
        kernel = numpy.full(window, 1.0 / window)
        positions = numpy.convolve(positions, kernel, mode="valid")
        offsets = numpy.convolve(offsets, kernel, mode="valid")
        applied_window = window

    if not numpy.isfinite(positions).all() or numpy.any(numpy.diff(positions) <= 0.0):
        raise ValueError("Calibration requires distinct, finite Z positions after smoothing.")
    if offsets[-1] < offsets[0]:
        offsets, positions = offsets[::-1], positions[::-1]
    if not numpy.isfinite(offsets).all() or numpy.any(numpy.diff(offsets) <= 0.0):
        message = "Averaged IR offsets must increase or decrease consistently across Z"
        if applied_window > 1:
            message += " even after a {}-position moving average".format(applied_window)
        message += "."
        if window > 1 and applied_window == 1:
            message += " Too few valid Z positions for a {}-position moving average. Use a smaller window or record more positions.".format(window)
        else:
            message += " Try increasing calibrated_z.moving_average_window or recalibrating over a monotonic range."
        raise ValueError(message)
    with numpy.errstate(over="ignore", divide="ignore", invalid="ignore"):
        slopes = numpy.diff(positions) / numpy.diff(offsets)
    if not numpy.isfinite(slopes).all():
        raise ValueError("The calibration contains a nonfinite Z versus offset slope.")
    return (offsets, positions), metric


def interpolateZ(calibration, offset):
    """Interpolate, using the two nearest endpoint points for extrapolation."""
    offsets, positions = calibration
    values = numpy.asarray(offset, dtype=float)
    result = numpy.interp(values, offsets, positions)
    with numpy.errstate(over="ignore", invalid="ignore"):
        low = positions[0] + (values - offsets[0]) * (
            (positions[1] - positions[0]) / (offsets[1] - offsets[0]))
        high = positions[-1] + (values - offsets[-1]) * (
            (positions[-1] - positions[-2]) / (offsets[-1] - offsets[-2]))
        result = numpy.where(values < offsets[0], low, result)
        result = numpy.where(values > offsets[-1], high, result)
    return float(result) if values.ndim == 0 else result


def validateScanSettings(settings):
    zmin, zmax, zstep = (settings.get(name) for name in ("zmin", "zmax", "zstep"))
    timeout = settings.get("frame_timeout_s")
    if (not all(math.isfinite(value) for value in (zmin, zmax, zstep, timeout)) or
            zmax <= zmin or zstep <= 0.0 or settings.get("nframes") < 1 or timeout <= 0.0 or
            settings.get("discard_frames") < 0):
        raise ValueError("Calibration needs finite zmin < zmax, positive zstep, nframes and frame_timeout_s, "
                         "and nonnegative discard_frames.")


class CalibrationScan(QtCore.QObject):
    """One relative Z scan, with a verified readback and fresh IR frames at each stop."""

    def __init__(self, stage, settings, filename, metric, finished,
                 moving_average_window=DEFAULT_MOVING_AVERAGE_WINDOW, **kwds):
        super().__init__(**kwds)
        validateScanSettings(settings)
        self.moving_average_window = validateMovingAverageWindow(moving_average_window)
        self.stage = stage
        self.zmin, self.zmax, self.zstep = (settings.get(name) for name in ("zmin", "zmax", "zstep"))
        self.nframes = settings.get("nframes")
        self.discard_frames = settings.get("discard_frames")
        self.return_to_start = settings.get("return_to_start")
        self.filename = filename
        self.metric = metric
        self.finished = finished
        self.phase = "read_start"
        self.reserved = False
        self.moving = False
        self.start_z = None
        self.scan_start = None
        self.scan_end = None
        self.target = None
        self.index = 0
        self.fp = None
        self.writer = None
        self.frames_at_position = 0
        self.last_sample_at = None
        self.total_frames = 0
        self.valid_frames = 0
        self.positions_recorded = 0
        self.frame_timer = QtCore.QTimer(self)
        self.frame_timer.setSingleShot(True)
        self.frame_timer.setInterval(max(1, int(1000.0 * settings.get("frame_timeout_s"))))
        self.frame_timer.timeout.connect(self.handleMissingFrame)

    def start(self):
        if not self.stage.beginCalibrationScan():
            self.finish("The motorized Z stage is unavailable. Wait for stage motion or an acquisition to finish.")
            return
        self.reserved = True
        self.stage.focusSearchPosition.connect(self.handlePosition)
        self.moveTo(None)

    def moveTo(self, z):
        self.frame_timer.stop()
        self.moving = True
        self.move_generation = self.stage.focus_sample_generation
        self.stage.requestFocusSearchPosition(z)

    def handlePosition(self, result):
        self.moving = False
        raw_z, error = result
        external_move = self.move_generation != self.stage.focus_sample_generation
        if raw_z is not None:
            self.stage.setHardwarePosition(raw_z)
            self.stage.zStagePosition.emit(self.stage.getCurrentPosition())
        if self.phase == "cancelled":
            self.finish("Calibration stopped.")
        elif error is not None:
            self.finish(error)
        elif raw_z is None or external_move or self.stage.xy_is_moving() or self.stage.encoder_scan_active:
            self.finish("Stage motion interrupted the calibration.")
        else:
            self.stage.invalidateFocusSample()
            if self.phase == "read_start":
                self.prepareScan()
            elif self.phase == "return":
                self.finish(None)
            else:
                self.actual_z = self.stage.getCurrentPosition()
                self.sample_generation = self.stage.focus_sample_generation
                self.frames_at_position = 0
                self.discard_remaining = self.discard_frames
                self.last_sample_at = None
                self.phase = "sample"
                self.frame_timer.start()

    def prepareScan(self):
        self.start_z = self.stage.getCurrentPosition()
        self.scan_start = self.start_z + self.zmin
        self.scan_end = self.start_z + self.zmax
        try:
            # Check the entire requested interval before opening/truncating
            # the chosen file or commanding the first Z move.
            self.stage.feedbackTarget(self.scan_start)
            self.stage.feedbackTarget(self.scan_end)
            self.fp = open(self.filename, "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.fp)
            self.writer.writerow(("z_um", "offset_nm", "relative_z_um", "valid", "offset_metric"))
            self.fp.flush()
        except Exception as error:
            self.finish(str(error))
            return
        self.target = self.scan_start
        self.phase = "move"
        self.moveTo(self.target)

    def handleReading(self, qpd_state):
        if self.phase != "sample" or self.moving:
            return
        if (self.stage.focus_sample_generation != self.sample_generation or
                self.stage.xy_is_moving() or self.stage.encoder_scan_active):
            self.finish("Stage motion interrupted the calibration.")
            return
        timestamp = qpd_state.get("sample_started_at", -math.inf)
        if (not qpd_state.get("has_new_frame") or not math.isfinite(timestamp) or
                not self.stage.focusSampleIsFresh(timestamp) or
                (self.last_sample_at is not None and timestamp <= self.last_sample_at)):
            return
        self.last_sample_at = timestamp
        # A new SDK frame can still have been exposed during the move.
        # Discard initial frames after settling to drain the camera buffers.
        if self.discard_remaining > 0:
            self.discard_remaining -= 1
            self.frame_timer.start()
            return
        offset = qpd_state.get("two_spot_offset")
        valid = bool(qpd_state.get("is_good") and offset is not None and math.isfinite(offset))
        offset_nm = 1000.0 * offset if valid else float("nan")
        valid = valid and math.isfinite(offset_nm)
        try:
            self.writer.writerow((self.actual_z, offset_nm if valid else float("nan"),
                                  self.actual_z - self.start_z, int(valid), self.metric))
            self.fp.flush()
        except OSError as error:
            self.finish("Could not write the calibration file. {}".format(error))
            return
        self.total_frames += 1
        self.valid_frames += int(valid)
        self.frames_at_position += 1
        if self.frames_at_position < self.nframes:
            self.frame_timer.start()
            return
        self.positions_recorded += 1
        self.advance()

    def advance(self):
        if self.target >= self.scan_end:
            if self.return_to_start and self.actual_z != self.start_z:
                self.phase = "return"
                self.moveTo(self.start_z)
            else:
                self.finish(None)
            return
        self.index += 1
        next_z = min(self.scan_end, self.scan_start + self.index * self.zstep)
        if next_z <= self.target:
            self.finish("The Z step is too small to advance the calibration scan.")
            return
        self.target = next_z
        self.phase = "move"
        self.moveTo(self.target)

    def handleMissingFrame(self):
        self.finish("Calibration timed out waiting for a fresh IR camera frame.")

    def cancel(self):
        if self.phase == "finished":
            return
        self.frame_timer.stop()
        self.phase = "cancelled"
        if self.reserved:
            self.stage.invalidateFocusSample()
        self.closeFile()
        if not self.moving:
            self.finish("Calibration stopped.")

    def closeFile(self):
        if self.fp is not None:
            fp, self.fp = self.fp, None
            try:
                fp.close()
            except OSError as error:
                return str(error)
        return None

    def finish(self, error):
        if self.phase == "finished":
            return
        self.frame_timer.stop()
        close_error = self.closeFile()
        if self.reserved:
            self.stage.focusSearchPosition.disconnect(self.handlePosition)
            self.stage.handleFeedbackMoveFinished(None)
            self.reserved = False
        error = error or close_error
        if error is None:
            # The raw file is also useful if the optical response is not
            # invertible. Report this immediately rather than hiding it.
            try:
                readCalibration(self.filename, self.metric, self.moving_average_window)
            except (OSError, ValueError, csv.Error, TypeError, OverflowError) as exc:
                error = "Calibration recorded, but the table cannot be used for locking. {}".format(exc)
        self.phase = "finished"
        summary = "{} valid / {} recorded frames at {} completed positions.\n{}".format(
            self.valid_frames, self.total_frames, self.positions_recorded, self.filename)
        self.finished((error or "Calibration saved.") + "\n" + summary, error is not None)
        self.deleteLater()
