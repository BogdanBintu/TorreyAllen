"""Opt-in Predictive Z mode. The GUI thread sequences verified Tiger workers."""
from collections import deque
import json
import logging
import math
import time

import numpy as np
from PyQt5 import QtCore

from storm_control.hal4000.focusLock import focusCalibration, imageFocus, lockModes, predictiveZ
from storm_control.sc_library import parameters as params


class IRFailure(ValueError):
    """The IR readings do not give a Z here, although the stage works."""


class PredictiveZLockMode(lockModes.BracketedCalibratedZLockMode):
    """Use active feedback only while finding each stationary reference."""
    arrived = QtCore.pyqtSignal(object, object)
    supports_verified_start = False
    keep_z = False  # Move only XY.
    movie_fields = {}  # Extra acquisition values for the last movie's XML.

    def __init__(self, **kwds):
        super().__init__(**kwds)
        self.name = "Predictive Z"
        self.message = self.model = self.ready = self.movie = None
        self.phase = "idle"
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timeout)
        self.arrived.connect(self.onArrival, QtCore.Qt.QueuedConnection)
        if not self.parameters.has("predictive_z"):
            section = self.parameters.addSubSection("predictive_z")
            for key, default in vars(predictiveZ.Settings()).items():
                cls = params.ParameterInt if isinstance(default, int) else params.ParameterFloat
                section.add(cls(name=key, value=default, description=key.replace("_", " ")))

    def newParameters(self, parameters):
        previous = self.calibration
        super().newParameters(parameters)
        p = parameters.get("predictive_z")
        try:
            cfg = predictiveZ.Settings(**{k: p.get(k) for k in vars(predictiveZ.Settings())})
        except ValueError as error:
            self.calibration = None
            self.calibration_error = str(error)
            self.resetRun()
            return
        if (getattr(self, "cfg", None) != cfg or previous is None or self.calibration is None
                or any(not np.array_equal(a, b) for a, b in zip(previous, self.calibration))):
            self.resetRun()
        self.cfg = cfg

    @property
    def stage(self):
        return lockModes.LockMode.z_stage_functionality

    def startLock(self, target=None):
        self.resetRun()
        super().startLock(target)

    def stopLock(self):
        self.resetRun()
        super().stopLock()

    def resetRun(self):
        if self.message is not None:
            self.finish("Preparation cancelled")
        self.ready = self.movie = self.model = None
        self.clearSamples()
        self.resetRefinement()

    def handleJump(self, jumpsize):
        if self.message is None and self.movie is None:
            super().handleJump(jumpsize)

    def setLockTarget(self, target):
        if self.message is not None and target != self.lm_target:
            self.finish("Lock target changed during preparation")
        if target != self.lm_target:
            self.ready = None
        super().setLockTarget(target)

    def atSite(self, site):
        xy = self.controller.stage_functionality
        pos = xy.getCurrentPosition()
        return (pos is not None and not xy.am_moving and
                max(abs(pos["x"] - site[0]), abs(pos["y"] - site[1])) <= xy.move_wait_settings["tolerance"])

    def checkScanRange(self, z):
        # Tiger uses the opposite sign from HAL. Validate both absolute ends.
        settings = self.stage.encoder_scan.settings
        start = z - settings.start_offset_um
        self.stage.feedbackTarget(start)
        self.stage.feedbackTarget(start - settings.travel_distance_um)

    def isGoodLock(self):
        if self.phase == "lock":
            return super().isGoodLock()
        return self.movie is not None or (self.ready is not None and
                self.amLocked() and self.atSite(self.ready) and self.stage.encoder_scan.settings == self.ready_scan and
                not self.stage.focusIsSuspended() and
                not self.stage.focus_move_pending and self.ready_generation == self.stage.focus_sample_generation
                and abs(self.stage.getCurrentPosition() - self.ready[2]) <= self.stage.focus_move_tolerance
                and time.monotonic() - self.ready_at <= self.cfg.ir_timeout_s)

    def prepare(self, controller, message, target, file_z):
        tcp = message.getData()["tcp message"]
        if self.message is not None or self.movie is not None:
            tcp.setError(True, "Predictive Z is busy.")
            return
        self.ready = None
        if tcp.getData("verified_start") and not self.supports_verified_start:
            tcp.setError(True, "Start Verified requires the Predictive Z Image lock mode.")
            return
        if not self.amLocked() or self.calibration is None:
            tcp.setError(True, "Engage Lock in Predictive Z before running Dave.")
            return
        scan = self.stage.encoder_scan
        if (scan is None or not scan.settings.enabled or not controller.stage_functionality.move_feedback
                or self.stage.focus_move_pending or self.stage.focus_move_failed
                or controller.encoder_scan_for_film or scan.scan_started):
            tcp.setError(True, "Predictive Z requires an available Z stage, XY feedback and encoder scanning.")
            return
        message.incRefCount()
        self.message = message
        self.controller = controller
        self.recovered = False
        try:
            x, y = float(tcp.getData("stage_x")), float(tcp.getData("stage_y"))
            if target is None or not all(map(math.isfinite, (x, y, target, file_z))):
                raise ValueError("Provide four finite columns X, Y, HAL Z and offset")
            self.stage.feedbackTarget(file_z)
            self.xy = x, y
            self.file_z = file_z
            super().setLockTarget(target)
            if self.model is None:
                sign = np.sign(self.calibration[1][-1] - self.calibration[1][0])
                self.model = self.makeModel(sign)
            z = self.predictZ(tcp, x, y, target)
            if z is None:
                self.initialize()
            else:
                self.move(x, y, z, "passive")
        except Exception as error:
            self.finish(str(error))

    def makeModel(self, sign):
        return predictiveZ.Predictor(self.cfg, sign)

    def predictZ(self, tcp, x, y, target):
        return self.model.predict(x, y, target)

    def initialize(self):
        x, y = self.xy
        r = self.cfg.initialization_radius_um
        self.cross = deque([(x-r, y), (x, y-r), (x+r, y), (x, y+r), (x, y)])
        self.seeds, self.probes, self.probe_noise = [], [], []
        self.center_repeat = None
        self.move(*self.cross.popleft(), self.file_z, "lock")

    def move(self, x, y, z, phase):
        self.timer.stop()
        if phase == "passive":
            self.checkScanRange(z)
        self.phase = "moving"
        self.clearSamples()
        self.resetRefinement()
        self.next_phase = phase
        self.destination = (x, y, z)
        self.controller.moveForPrediction(self.message, x, y, math.nan if self.keep_z else z, self.arrived)

    def onArrival(self, message, pos):
        if self.message is not message:
            return
        if pos is None:
            self.finish(message.getData()["tcp message"].getErrorMessage() or "XYZ move failed")
            return
        self.site = pos["x"], pos["y"]
        self.settled_z = self.stage.getCurrentPosition() if self.keep_z else -pos["z"]
        self.resamples = 0
        self.phase = self.next_phase
        self.readings = []
        self.retried = False
        self.last_reading = time.monotonic()
        self.generation = self.stage.focus_context_generation
        if self.phase != "passive":
            self.resetProbeFrames()
        if self.phase == "lock":
            self.lock_frames = self.lock_usable = 0
            self.last_lock_window = None
            self.last_retry_delta = None
        seconds = self.cfg.initialization_timeout_s if self.phase == "lock" else self.cfg.ir_timeout_s
        self.timer.start(max(1, int(1000 * seconds)))

    def resetProbeFrames(self):
        self.probe_generation = self.stage.focus_sample_generation
        self.discard_remaining = self.cfg.probe_discard_frames
        if self.phase.startswith("repeat_"):
            self.discard_remaining = max(4, self.discard_remaining)
        self.probe_frame_at = time.monotonic()
        self.readings.clear()
        self.probe_positions = []

    def probeFrameReady(self, state):
        # The camera poll time is not the exposure time. Like Calibrate,
        # drain queued exposures only after the verified motion completes.
        if self.probe_generation != self.stage.focus_sample_generation:
            self.resetProbeFrames()
        timestamp = state.get("sample_started_at", -math.inf)
        if (not state.get("has_new_frame") or not math.isfinite(timestamp)
                or timestamp <= self.probe_frame_at or self.stage.focusIsSuspended()
                or not self.stage.focusSampleIsFresh(timestamp)):
            return False
        self.probe_frame_at = timestamp
        if self.discard_remaining:
            self.discard_remaining -= 1
            return False
        return True

    def calibrationRange(self):
        offsets = self.calibration[0]
        status = ("inside" if offsets[0] <= self.lm_target <= offsets[-1] else "OUTSIDE")
        return "Target {:.5f} {} active lock calibration [{:.5f}, {:.5f}] um.".format(
            self.lm_target, status, offsets[0], offsets[-1])

    def siteDescription(self):
        phase = self.next_phase
        label = ("pre-scan" if phase == "passive" else
                 "cross {}/5, {}".format(5 - len(self.cross), phase))
        xy = self.controller.stage_functionality.getCurrentPosition()
        current = ("XY unavailable" if xy is None else
                   "X {:.3f}, Y {:.3f}".format(xy["x"], xy["y"]))
        return ("{} | move requested XYZ ({:.3f}, {:.3f}, {:.3f}) um"
                " | last readback {}, Z {:.3f} um").format(
                    label, *self.destination, current, self.stage.getCurrentPosition())

    def checkSite(self):
        stage = self.stage
        if stage.focus_move_failed:
            raise ValueError(stage.focus_failure_detail or "Z stage operation failed")
        if not self.atSite(self.site):
            raise ValueError("XY moving, unavailable or outside {:.3f} um of arrival".format(
                self.controller.stage_functionality.move_wait_settings["tolerance"]))
        generation = stage.focus_context_generation
        if generation == self.generation:
            return

        # Only a single stale reference during active initialization may be
        # retried. Manual moves, scan transitions and any other invalidation
        # still abort. Never move using the offset from the old Z.
        mismatch = stage.focus_reference_mismatch
        if (self.phase != "lock" or generation != self.generation + 1 or
                mismatch is None or stage.focusIsSuspended() or not self.amLocked()):
            raise ValueError("Stage or lock state changed while waiting for IR")
        reference, actual = mismatch
        limit = stage.focus_move_tolerance
        # Bound accumulated readback changes since the last verified move too.
        if (abs(actual - reference) > limit + 1.e-9 or
                abs(actual - self.settled_z) > limit + 1.e-9):
            raise ValueError(("Z changed beyond {:.3f} um (IR reference {:.3f},"
                              " settled {:.3f}, measured {:.3f} um)").format(
                                  limit, reference, self.settled_z, actual))
        self.generation = generation
        self.resamples += 1
        self.last_retry_delta = actual - reference
        self.clearSamples()
        self.resetRefinement()
        # The existing site deadline still applies. The bracketed lock
        # requires new IR samples acquired after Tiger invalidated the old set.

    def clearSamples(self):
        super().clearSamples()
        self.confirm_frames = deque()

    def confirmAtRest(self, limit):
        # The parent has already checked frame freshness, signal, Z and
        # generation. Extend its short window with each IR exposure only once.
        width = max(3, self.samples.maxlen)
        count = 5 * width
        for timestamp, offset in self.samples:
            if not self.confirm_frames or timestamp > self.confirm_frames[-1][0]:
                self.confirm_frames.append((timestamp, offset))
        newest = self.confirm_frames[-1][0]
        while (len(self.confirm_frames) > count or
               newest - self.confirm_frames[0][0] > self.sample_timeout_s):
            self.confirm_frames.popleft()
        if len(self.confirm_frames) < count:
            return False, "Stationary frames {}/{}.".format(len(self.confirm_frames), count)

        offsets = np.asarray([o for _, o in self.confirm_frames])
        errors = (focusCalibration.interpolateZ(self.calibration, offsets) -
                  focusCalibration.interpolateZ(self.calibration, self.lm_target))
        blocks = np.median(errors.reshape(5, width), axis=1)
        center = np.median(blocks)
        score = abs(center) + 2. * np.median(abs(blocks - center))
        inside = np.count_nonzero(abs(errors) <= limit)
        worst = np.max(abs(blocks))
        passed = (inside >= 4 * width and worst <= limit and score <= limit)
        return passed, ("Stationary frames in range {}/{}, worst block {:.3f},"
                        " block score {:.3f} um.".format(inside, count, worst, score))

    def chooseCorrection(self, sample, stage):
        correction, accepted = super().chooseCorrection(sample, stage)
        response = self.local_response or self.learned_response or 1.0
        source = "local" if self.local_response else ("learned" if self.learned_response else "default")
        tolerance = max(self.tolerance_um, stage.focus_minimum_step)
        limit = tolerance * response
        score = abs(sample.error) + 2. * sample.noise
        detail = ""
        # Only reconsider a noise-limited decision at fixed Z. A live
        # bracket, a requested move or an out-of-range center takes priority.
        if (self.phase == "lock" and sample.z is not None and not correction and
                self.bracket is None and abs(sample.error) <= limit):
            confirmed, detail = self.confirmAtRest(limit)
            accepted = accepted or confirmed
        else:
            self.confirm_frames.clear()
            if self.bracket is not None:
                detail = "Bracket active."
            elif self.stalled_sample is not None:
                detail = "Correction stalled."
            elif not sample.hasReliableSign():
                detail = "Error direction uncertain."
        self.last_lock_test = ("Short score {:.3f} um. Limit {:.3f} um"
                               " ({:.3f} um x {:.3f} {}). {}".format(
                                   score, limit, tolerance, response, source, detail))
        self.last_lock_window = (sample, float(np.median([o for _, o in self.samples])),
                                 correction, accepted)
        return correction, accepted

    def lockTimeoutMessage(self):
        lines = ["Timed out during lock after {} Z readback retries (limit {:g} s).".format(
            self.resamples, self.cfg.initialization_timeout_s),
            "Usable IR frames {}/{} reviewed. Target {:.5f} um.".format(
                self.lock_usable, self.lock_frames, self.lm_target)]
        if self.last_lock_window is None:
            lines.append("No complete window of {} IR samples.".format(self.samples.maxlen))
        else:
            sample, offset, correction, accepted = self.last_lock_window
            age = time.monotonic() - sample.timestamp
            lines.append("Last IR median {:.5f} at Z {:.3f} um ({:.2f} s ago).".format(
                offset, sample.z, age))
            lines.append("Calibrated Z error {:+.3f} um, noise {:.3f} um.".format(
                sample.error, sample.noise))
            lines.append(self.last_lock_test)
            if self.stage.focus_move_pending:
                lines.append("Z correction pending.")
            elif accepted:
                lines.append("Last window passed. Lock confirmation incomplete.")
            elif correction:
                lines.append("Last proposed correction {:+.3f} um.".format(correction))
            else:
                lines.append("Last window did not pass and produced no correction.")
        if self.last_retry_delta is not None:
            lines.append("Last Z readback change {:+.3f} um.".format(self.last_retry_delta))
        lines.append(self.calibrationRange())
        return "\n".join(lines)

    def timeout(self):
        if self.message is None:
            return
        try:
            self.checkSite()
            if self.stage.focusIsSuspended():
                self.finish("Stage state changed while waiting for IR")
            elif self.phase == "lock":
                self.irFailed(self.lockTimeoutMessage())
            elif self.phase == "passive" and not self.retried:
                self.retried = True
                self.readings.clear()
                self.timer.start(int(1000 * self.cfg.ir_timeout_s))
            elif self.phase == "passive" and not self.recovered:
                self.recovered = True
                self.initialize()
            else:
                self.irFailed("Timed out during {} after {} Z readback retries. Check IR signal and Z.".format(
                    self.phase, self.resamples))
        except Exception as error:
            self.finish(str(error))

    def irFailed(self, error):
        self.finish(error)

    def finish(self, error=None):
        self.timer.stop()
        message, self.message = self.message, None
        if error and self.phase != "idle":
            error += " [" + self.siteDescription() + "]"
        self.phase = "idle"
        if message is None:
            return
        if error:
            self.ready = None
            self.stage.invalidateFocusSample()
            self.clearSamples()
            message.getData()["tcp message"].setError(True, "Predictive Z: " + error)
        message.decRefCount()

    def handleQPDUpdate(self, state):
        # Keep the normal display and .off writer alive even while Z is reserved.
        lockModes.LockMode.qpd_state = state
        if self.phase in ("idle", "moving"):
            if self.phase == "idle" and self.movie is None and self.good_lock and not self.isGoodLock():
                self.setLockStatus(False)
            return
        try:
            self.readPosition(state)
        except IRFailure as error:
            logging.warning("Predictive Z: %s", error)
            self.irFailed(str(error))
        except Exception as error:
            logging.exception("Predictive Z preparation failed")
            self.finish(str(error))

    def readPosition(self, state):
        stage = self.stage
        self.checkSite()
        if self.phase != "passive" and not self.probeFrameReady(state):
            return
        if self.phase == "lock":
            correction = stage.last_focus_correction
            if (not stage.focus_move_pending and correction is not None and
                    correction[0] + 1 == stage.focus_sample_generation):
                self.settled_z = correction[2]
            previous = self.last_frame_at
            super().handleQPDUpdate(state)
            # The parent advances last_frame_at only for fresh frames while
            # stationary. An incomplete or weak fit clears its sample buffer.
            if self.last_frame_at != previous and self.last_frame_at is not None:
                self.lock_frames += 1
                if self.samples:
                    self.lock_usable += 1
            if not super().isGoodLock():
                return
            # Keep Z stationary. The readings that caused the lock to pass
            # must not double as the middle calibration measurement.
            self.phase = self.next_phase = "reference"
            self.settled_z = stage.getCurrentPosition()
            self.resetProbeFrames()
            self.timer.start(max(1, int(1000 * self.cfg.ir_timeout_s)))
            return

        timestamp = state.get("sample_started_at", -math.inf)
        offset = state.get("two_spot_offset")
        if (stage.focusIsSuspended() or not state.get("has_new_frame") or
                not math.isfinite(timestamp) or timestamp <= self.last_reading or
                time.monotonic() - timestamp > self.cfg.ir_timeout_s or
                offset is None or not self.hasGoodSignal(dict(state, offset=offset))):
            return
        self.last_reading = timestamp
        if self.phase != "passive":
            z = stage.getCurrentPosition()
            if abs(z - self.settled_z) > stage.focus_move_tolerance + 1.e-9:
                raise ValueError("Z left the stationary probe tolerance")
            self.probe_positions.append(z)
            if max(self.probe_positions) - min(self.probe_positions) > stage.focus_move_tolerance + 1.e-9:
                raise ValueError("Z varied beyond tolerance during probe sampling")
        self.readings.append(offset)
        count = self.cfg.ir_frames if self.phase == "passive" else self.cfg.probe_frames
        if self.phase.startswith("repeat_"):
            count = max(15, count)
        if len(self.readings) < count:
            return
        z = stage.getCurrentPosition()
        offset = float(np.median(self.readings))
        if self.phase == "passive":
            self.checkScanRange(z)
            self.ready = (*self.site, z, offset)
            self.ready_scan = stage.encoder_scan.settings
            self.ready_at = time.monotonic()
            self.ready_generation = stage.focus_sample_generation
            self.setLockStatus(True)
            self.finish()
            return

        z = float(np.median(self.probe_positions))
        noise = float(np.median(np.abs(np.asarray(self.readings) - offset)))
        if self.phase.startswith("repeat_"):
            self.recordCenterRepeat(offset, z, noise)
            return
        if self.phase == "reference":
            dz = self.cfg.initialization_z_step_um
            stage.feedbackTarget(z + dz)
            stage.feedbackTarget(z - dz)
            self.seeds.append((*self.site, z, offset))
            self.probes.append([(offset, z)])
            self.probe_noise.append([noise])
            self.move(*self.site, z - dz, "minus")
            return
        self.probe_noise[-1].append(noise)
        self.probes[-1].append((offset, z))
        center = self.seeds[-1][2]
        if self.phase == "minus":
            self.move(*self.site, center + self.cfg.initialization_z_step_um, "plus")
        elif self.cross:
            self.move(*self.cross.popleft(), center, "lock")
        else:
            self.fitCross()

    def fitCross(self):
        try:
            self.model.initialize(self.seeds, self.probes)
        except ValueError as error:
            if (isinstance(error, predictiveZ.CenterProbeDisagreement) and
                    self.center_repeat is None and self.phase == "plus"):
                # Still at the center's upper probe. Collect a whole new
                # triplet in reverse order with only two additional moves.
                self.center_repeat = []
                self.phase = self.next_phase = "repeat_plus"
                self.resetProbeFrames()
                self.timer.start(max(1, int(1000 * self.cfg.ir_timeout_s)))
                return
            spread = ", ".join("{} {:.5f}".format(label, max(site))
                               for label, site in zip("LDRUC", self.probe_noise))
            repeat = "" if self.center_repeat is None else (
                "\nCenter repeated once. Original -/lock/+ " + self.original_center)
            raise IRFailure("{}{}\nMax IR MAD (um) {}\n{}".format(
                error, repeat, spread, self.calibrationRange())) from error
        predicted = self.model.predict(*self.xy, self.lm_target, seed_only=True)
        if predicted is None:
            raise IRFailure("Five-point fit lacks reliable support at this target")
        self.move(*self.xy, predicted, "passive")

    def recordCenterRepeat(self, offset, z, noise):
        self.center_repeat.append((offset, z, noise))
        x, y, center, _ = self.seeds[-1]
        if self.phase == "repeat_plus":
            self.move(x, y, center, "repeat_reference")
        elif self.phase == "repeat_reference":
            self.move(x, y, center - self.cfg.initialization_z_step_um, "repeat_minus")
        else:
            # Replace all three readings together. Never count the same XY
            # twice, or mix the best readings from different attempts.
            plus, reference, minus = self.center_repeat
            self.original_center = "/".join("{:.5f}".format(o)
                                             for o, _ in sorted(self.probes[-1], key=lambda r: r[1]))
            triplet = (reference, minus, plus)
            self.probes[-1] = [(o, zz) for o, zz, _ in triplet]
            self.probe_noise[-1] = [mad for _, _, mad in triplet]
            self.seeds[-1] = (x, y, reference[1], reference[0])
            self.fitCross()

    def beginMovie(self, settings):
        self.rows, self.last_sample = [], None
        self.movie = None
        self.movie_fields = {}
        if self.ready is not None and settings.isTCPRequest() and settings.isSaved():
            self.movie = self.ready
            # Median IR offset at the settled Z, before the scan moves to its start.
            self.movie_fields["prescan_offset"] = self.movie[3]
            self.movie_target = self.lm_target
        self.ready = None

    def handleNewFrame(self, frame):
        if self.movie is None:
            return
        state = self.getQPDState() or {}
        stamp = state.get("ir_timestamp_ns")
        received = state.get("ir_received_at")
        scan = self.stage.encoder_scan
        sent = getattr(scan, "scan_sent_at", None)
        offset = state.get("two_spot_offset")
        if (sent is None or received is None or received < sent or stamp is None or offset is None or
                stamp == self.last_sample or not state.get("has_new_frame") or
                not self.hasGoodSignal(dict(state, offset=offset))):
            return
        self.last_sample = stamp
        self.rows.append((int(stamp), offset))

    def completeMovie(self, settings, count):
        point, self.movie = self.movie, None
        self.setLockStatus(False)
        if point is None or not settings.isFixedLength() or count != settings.getFilmLength():
            return None
        scan = self.stage.encoder_scan.settings
        speed = -1000. * scan.speed_mm_per_s
        residual = self.model.residual(self.movie_target, point[3])
        return self.model.commit(point, residual, self.rows, speed,
                                 scan.travel_distance_um / abs(speed))


class PredictiveZImageLockMode(PredictiveZLockMode):
    """Predictive Z that centers the scan on the sharpest frame of nearby movies.

    LockControl supplies focus_camera, and one focus_metric for each saved movie.
    """
    FROM_VALID = "reimage from valid fields"
    supports_verified_start = True

    def __init__(self, **kwds):
        super().__init__(**kwds)
        self.name = "Predictive Z Image"
        self.focus_camera = self.focus_metric = self.movie_plan = None
        self.attempt = self.movie_attempt = 0
        self.ir_error = self.movie_ir_error = None  # Why this field was placed without IR.
        if not self.parameters.has("predictive_z_image"):
            self.parameters.addSubSection("predictive_z_image")
        section = self.parameters.get("predictive_z_image")
        for key, default in vars(imageFocus.ImageSettings()).items():
            # An older setup file lacks the newer settings.
            if not section.has(key):
                cls = (params.ParameterSetBoolean if isinstance(default, bool) else
                       params.ParameterInt if isinstance(default, int) else params.ParameterFloat)
                section.add(cls(name=key, value=default, description=key.replace("_", " ")))

    def newParameters(self, parameters):
        super().newParameters(parameters)
        p = parameters.get("predictive_z_image")
        try:
            cfg = imageFocus.ImageSettings(**{k: p.get(k) for k in vars(imageFocus.ImageSettings())})
        except ValueError as error:
            self.calibration = None
            self.calibration_error = str(error)
            self.resetRun()
            return
        if getattr(self, "image_cfg", None) != cfg:
            self.resetRun()
        self.image_cfg = cfg

    def makeModel(self, sign):
        return imageFocus.ImagePredictor(self.cfg, sign, self.image_cfg)

    def prepare(self, controller, message, target, file_z):
        if self.focus_camera is None:
            message.getData()["tcp message"].setError(
                True, "Predictive Z Image requires focus_camera in the HAL focuslock configuration.")
            return
        if self.message is None and self.movie is None:
            self.ir_error = None
            self.keep_z = bool(message.getData()["tcp message"].getData("verified_start"))
            if self.keep_z:
                # Ignore the positions file. Z and the lock target stay as they are.
                target, file_z = self.lm_target, self.stage.getCurrentPosition()
        super().prepare(controller, message, target, file_z)

    def irFailed(self, error):
        """Continue from the fields that count, instead of stopping the run."""
        # In the passive phase there is no IR signal at the final Z. That can be
        # lost immersion or the edge of the sample, so still stop there.
        plan = None
        if self.phase != "passive" and self.ir_error is None:
            plan = self.model.planWithoutIR(*self.xy, ir_failed=True)
        if plan is None:
            self.finish(error)
            return
        self.timer.stop()
        self.ir_error = error
        self.model.plan = plan
        self.recovered = True   # Do not try another cross at this field.
        self.phase = "moving"   # No more lock corrections.
        self.moveWithoutIR(self.message, plan.z)

    def moveWithoutIR(self, message, z):
        if self.message is not message:
            return
        if self.stage.focus_move_pending or self.controller.worker is not None:
            # The last lock correction is still running.
            QtCore.QTimer.singleShot(100, lambda: self.moveWithoutIR(message, z))
            return
        try:
            self.move(*self.xy, z, "passive")
        except Exception as error:
            self.finish("{}\nThe fit of the valid fields gives Z {:.1f} um. {}".format(
                self.ir_error, z, error))

    def predictZ(self, tcp, x, y, target):
        if self.keep_z:
            # Start a new map from the field that the user focused.
            self.attempt = 0
            self.recovered = True   # Never move Z for a cross here.
            self.model = self.makeModel(self.model.sign)
            self.model.verified = x, y, self.file_z
            self.model.plan = imageFocus.Plan(self.file_z, math.nan, "verified")
            return self.file_z
        z = super().predictZ(tcp, x, y, target)
        self.attempt = int(tcp.getData("reimage_attempt", 0))
        if self.attempt:
            # completeMovie chose this Z from the previous movie of this field.
            z = float(tcp.getData("reimage_z"))
            ir = math.nan if self.model.plan is None else self.model.plan.ir
            self.model.plan = imageFocus.Plan(z, ir, tcp.getData("reimage_source", "reimage"))
        return z

    def beginMovie(self, settings):
        super().beginMovie(settings)
        self.movie_attempt = self.attempt
        self.movie_ir_error = self.ir_error
        self.movie_plan = None if self.movie is None else self.model.plan

    def completeMovie(self, settings, count):
        point, plan, metric = self.movie, self.movie_plan, self.focus_metric
        self.movie_plan = self.focus_metric = None
        if plan is not None:
            self.model.expected_shift = plan.z - plan.ir
        warnings = [super().completeMovie(settings, count)]
        if point is not None and self.movie_ir_error:
            warnings.append("IR failed, Z from the {}. {}".format(
                plan.source, self.movie_ir_error.splitlines()[0]))
        if (point is None or metric is None or not settings.isFixedLength() or
                count != settings.getFilmLength()):
            return "\n".join(w for w in warnings if w) or None

        cfg = self.image_cfg
        best, lowest = imageFocus.best_focus([metric.value(i) for i in range(count)], cfg)
        fields = self.movie_fields
        fields.update(z_source=plan.source, z_source_neighbors=plan.neighbors,
                      reimage_attempt=self.movie_attempt)
        if best is None:
            warnings.append("No image focus. Frames from the focus camera are missing or blank.")
        elif cfg.center_frame > count - 1:
            warnings.append("No image focus. center_frame {:g} is outside the movie.".format(
                cfg.center_frame))
        else:
            good = lowest < cfg.max_min_std
            # HAL Z decreases during the scan. An early best frame therefore
            # needs a higher pre-scan Z.
            step = self.stage.encoder_scan.settings.step_size_um
            z = point[2] + (cfg.center_frame - best) * step
            fields.update(focus_frame=best, focus_min_std=lowest, focus_used=good, focus_z=z)
            if good:
                self.model.addFocus(point[0], point[1], z, plan.ir)
                if cfg.reimage and abs(best - cfg.center_frame) > cfg.reimage_max_frames:
                    warnings.append(self.requestReimage(
                        "Best focus at frame {:.1f}, center {:g}".format(best, cfg.center_frame),
                        z, plan, "reimage"))
            elif cfg.reimage:
                # Empty or far out of focus. Its own best frame means nothing.
                # Repeat it only where the other fields put the focus elsewhere,
                # as the same Z would give the same images.
                text = "No clear focus, min std {:.2f}".format(lowest)
                z = self.model.rescanHeight(point[0], point[1], plan.ir)
                if z is not None and abs(z - point[2]) > cfg.reimage_max_frames * step:
                    warnings.append(self.requestReimage(text, z, plan, self.FROM_VALID))
                elif self.movie_attempt:
                    warnings.append(text + " after {} reimaging attempts.".format(self.movie_attempt))
        return "\n".join(w for w in warnings if w) or None

    def requestReimage(self, text, z, plan, source):
        """Ask Dave to repeat this field at z. Return a warning if that is not possible."""
        cfg = self.image_cfg
        if self.movie_attempt >= cfg.reimage_max_attempts:
            return text + " after {} reimaging attempts.".format(self.movie_attempt)
        # A rescan from the valid fields, and a correction of that rescan by its
        # own focus, may go any distance from IR. So may a field without an IR
        # prediction (nan). The Z limits still apply.
        if (self.FROM_VALID not in (source, plan.source) and
                abs(z - plan.ir) > cfg.max_ir_difference_um):
            return text + ". Not reimaged, Z would be {:+.1f} um from the IR estimate.".format(z - plan.ir)
        try:
            self.stage.feedbackTarget(z)
            self.checkScanRange(z)
        except Exception as error:
            return text + ". Not reimaged. {}".format(error)
        attempt = self.movie_attempt + 1
        self.movie_fields["reimage_request"] = json.dumps({
            "reason": "{}. Reimaging {}/{}.".format(text, attempt, cfg.reimage_max_attempts),
            "move": {"stage_x": self.xy[0], "stage_y": self.xy[1], "stage_z": self.file_z,
                     "lock_target": self.movie_target, "reimage_attempt": attempt, "reimage_z": z,
                     "reimage_source": source}})
        return None
