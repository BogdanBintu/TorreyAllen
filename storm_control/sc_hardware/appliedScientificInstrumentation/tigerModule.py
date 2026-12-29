#!/usr/bin/env python
"""
HAL module for controlling a Tiger controller.

Hazen 05/18
"""
import logging
import math
import time
from PyQt5 import QtCore

import storm_control.sc_library.halExceptions as halExceptions
import storm_control.sc_library.parameters as params
from storm_control.sc_library import acquisitionTiming

import storm_control.hal4000.halLib.halMessage as halMessage

import storm_control.sc_hardware.baseClasses.amplitudeModule as amplitudeModule
import storm_control.sc_hardware.baseClasses.hardwareModule as hardwareModule
import storm_control.sc_hardware.baseClasses.stageModule as stageModule
import storm_control.sc_hardware.baseClasses.stageZModule as stageZModule
import storm_control.sc_hardware.baseClasses.voltageZModule as voltageZModule

import storm_control.sc_hardware.appliedScientificInstrumentation.tiger as tiger
from storm_control.sc_hardware.appliedScientificInstrumentation.tigerEncoderScan import (
    EncoderScanError, EncoderScanSettings, TigerEncoderScan)


logger = logging.getLogger(__name__)


class TigerLEDFunctionality(amplitudeModule.AmplitudeFunctionalityBuffered):
    def __init__(self, address = None, channel = None, ttl_mode = None, led = None, **kwds):
        """
        ttl_mode is the TTL control mode to use when filming. Usually this is mode 22, which
        requires firmware 3.30 and above. Note also that due to how this mode is implemented
        the power will only get updated when the shutter line goes high, so for always on you
        should include short pulses so that the power updates.
        """
        super().__init__(**kwds)
        self.address = address
        self.channel = channel
        self.cur_power = 0
        self.led = led
        self.on = False
        self.ttl_mode = ttl_mode

        # Make sure we are mode 0.
        self.mustRun(task = self.led.setTTLMode,
                     args = [self.address, 0])

    def onOff(self, power, state):
        self.mustRun(task = self.led.setLED,
                     args = [self.address, self.channel, power])
        self.on = state
    
    def output(self, power):
        if self.on:
            self.maybeRun(task = self.led.setLED,
                          args = [self.address, self.channel, power])

    def setFilmPower(self):
        #
        # Bypass the queue because we need to be sure that this
        # gets done before the film starts.
        #
        self.device_mutex.lock()
        self.led.setLED(self.address, self.channel, self.cur_power)
        self.device_mutex.unlock()

    def setFilmTTLMode(self, filming):
        #
        # Bypass the queue because we need to be sure that this
        # gets done before the film starts.
        #
        if (self.ttl_mode > 0):
            self.device_mutex.lock()
            if filming:
                self.led.setTTLMode(self.address, self.ttl_mode)
            else:
                self.led.setTTLMode(self.address, 0)
            self.device_mutex.unlock()
                    
    def startFilm(self, power):
        self.cur_power = power

import numpy as np
class TigerStageFunctionality(stageModule.StageFunctionalityNF):
    """
    According to the documentation, this stage has a maximum velocity of 7.5mm / second.
    """
    feedbackMoveFinished = QtCore.pyqtSignal(object)

    def __init__(self, velocity = None, move_feedback = False,
                 move_poll_interval_ms = 20.0, move_timeout_s = 10.0,
                 move_settle_ms = 0.0, move_tolerance_um = 0.5, **kwds):
        super().__init__(**kwds)
        self.max_velocity = 1.0e+3 * velocity # Maximum velocity in um/s
        self.move_feedback = move_feedback
        self.encoder_motion_reserved = False
        self.move_wait_settings = {
            "poll_interval": float(move_poll_interval_ms) / 1000.0,
            "timeout": float(move_timeout_s),
            "settle_time": float(move_settle_ms) / 1000.0,
            "tolerance": float(move_tolerance_um)}
        settings = self.move_wait_settings
        if (not all(math.isfinite(value) for value in settings.values()) or
                settings["poll_interval"] <= 0 or settings["timeout"] <= 0 or
                settings["settle_time"] < 0 or settings["tolerance"] < 0):
            raise ValueError("Invalid XY move feedback settings")
        self.feedbackMoveFinished.connect(self.handleFeedbackMoveFinished)

        self.velocity = float(velocity)
        self.mustRun(task = self.stage.setVelocity,
                     args = [velocity, velocity])

    def applyVelocity(self, velocity):
        """
        Set the XY speed (mm/s). Caller holds the Tiger mutex. Used when
        a HAL parameters file sets tiger_controller.xy_stage.velocity.
        """
        self.stage.setVelocity(velocity, velocity)
        self.velocity = float(velocity)
        self.max_velocity = 1.0e+3 * self.velocity

    # Do not allow software manual/drag moves while the encoder scan or its
    # deferred return owns the motion. Dave's verified move uses its own path.
    def goAbsolute(self, x, y):
        if not self.encoder_motion_reserved:
            super().goAbsolute(x, y)

    def goRelative(self, dx, dy):
        if not self.encoder_motion_reserved:
            super().goRelative(dx, dy)

    def jog(self, x_speed, y_speed):
        if not self.encoder_motion_reserved:
            super().jog(x_speed, y_speed)

    def dragMove(self, x, y):
        if not self.encoder_motion_reserved:
            super().dragMove(x, y)

    def zero(self):
        if not self.encoder_motion_reserved:
            super().zero()

    def position(self):
        # Ignore a queued position poll from before the reservation.
        if self.encoder_motion_reserved:
            return self.pos_dict
        return super().position()

    def handleUpdateTimer(self):
        if not self.encoder_motion_reserved:
            super().handleUpdateTimer()

    def beginFeedbackMove(self):
        """Called on the GUI thread before starting a Dave move worker."""
        if self.am_moving:
            raise tiger.TigerMoveError("An XY move is already in progress")
        self.am_moving = True
        self.update_timer.stop()
        self.isMoving.emit(True)

    @acquisitionTiming.timed("Tiger XY feedback move", fields=lambda self, x, y: dict(x=x, y=y))
    def moveWithFeedback(self, x, y):
        """Called only in a hardware worker; serialize all controller access."""
        with acquisitionTiming.span("Tiger XY mutex wait"):
            self.device_mutex.lock()
        try:
            return self.stage.moveXYAndWait(x, y, **self.move_wait_settings)
        finally:
            self.device_mutex.unlock()

    def handleFeedbackMoveFinished(self, pos):
        self.am_moving = False
        if pos is not None:
            self.handlePositionUpdate({"x": pos["x"], "y": pos["y"]})
            self.isMoving.emit(False)
        # A failed move has no successful 'arrived' signal. The TCP reply
        # carries the error so Dave does not advance to DATakeMovie.
        if not self.encoder_motion_reserved:
            self.update_timer.start()

    def calculateMoveTime(self, dx, dy):
        vx,vy = self.stage.getVelocity()
        print("Velocity estimation: ",vx*1000,vy*1000)
        print("Distance estimation: ",dx,dy)
        #time_estimate = math.sqrt(dx*dx + dy*dy)/self.max_velocity/0.75 + 1.0
        vx,vy=vx*1000.,vy*1000.
        
        time_estimate = max(np.abs(dx)/vx,np.abs(dy)/vy)+1.0
        #print("> stage move time estimate is {0:.3f} seconds".format(time_estimate))
        return time_estimate


class TigerVoltageZFunctionality(voltageZModule.VoltageZFunctionality):
    """
    External voltage control of piezo Z stage.
    """
    def __init__(self, **kwds):
        super().__init__(**kwds)
    
class TigerZStageFunctionality(stageZModule.ZStageFunctionalityBuffered):
    """
    The z sign convention of this stage is the opposite from the expected
    so we have to adjust.
    """
    feedbackMoveFinished = QtCore.pyqtSignal(object)
    focusSearchPosition = QtCore.pyqtSignal(object)
    # A Dave Move Stage may carry a new focus lock target (offset, microns).
    # Emitted on the GUI thread once the lock is suspended for that move, so
    # the lock re-engages on the new target and never corrects toward the
    # old one at the new field. LockControl connects to it.
    lockTargetRequested = QtCore.pyqtSignal(float)

    def __init__(self, update_interval = None, velocity = None, encoder_scan = None,
                 xy_is_moving = None, **kwds):
        super().__init__(**kwds)
        self.encoder_scan = encoder_scan
        self.encoder_scan_active = False
        self.feedback_move_active = False
        self.calibration_scan_active = False
        self.feedback_polling_timers = []
        self.xy_is_moving = xy_is_moving or (lambda: False)
        self.have_position = False
        self.manual_move_until = 0.0
        self.focus_lock_active = False
        self.focus_move_pending = False
        self.focus_move_failed = False
        self.focus_failure_detail = None
        self.focus_reference_mismatch = None
        self.focus_sample_generation = 0
        self.focus_sample_after = 0.0
        self.focus_context_generation = 0
        self.last_focus_correction = None
        self.focus_lock_enabled = self.hasParameter("focus_lock")
        if self.focus_lock_enabled:
            settings = self.getParameter("focus_lock")
            self.focus_minimum_step = settings.get("minimum_step_um")
            self.focus_maximum_step = settings.get("maximum_step_um")
            if not (0.0 < self.focus_minimum_step <= self.focus_maximum_step < math.inf):
                raise ValueError("Invalid motorized focus lock step limits")
            self.calibrated_focus_maximum_step = settings.get("calibrated_maximum_step_um", self.focus_maximum_step)
            if not self.focus_minimum_step <= self.calibrated_focus_maximum_step < math.inf:
                raise ValueError("Invalid Calibrated Z maximum step")
            self.focus_move_tolerance = settings.get("move_tolerance_um", 0.5)
            if not 0.0 < self.focus_move_tolerance < math.inf:
                raise ValueError("Motorized focus lock move_tolerance_um must be finite and positive")
            self.encoder_return_tolerance_um = settings.get("encoder_return_tolerance_um", 0.5)
            if not 0.0 < self.encoder_return_tolerance_um < math.inf:
                raise ValueError("encoder_return_tolerance_um must be finite and positive")
            self.focus_settle_time = settings.get("move_settle_ms", 80.0) / 1000.0
            if not 0.0 <= self.focus_settle_time < math.inf:
                raise ValueError("Motorized focus lock move_settle_ms must be finite and nonnegative")
            self.focus_move_timeout_s = settings.get("move_timeout_s", 5.0)
            if not 0.0 < self.focus_move_timeout_s < math.inf:
                raise ValueError("Motorized focus lock move_timeout_s must be finite and positive")
            self.focus_check_move_tolerance = settings.get("check_move_tolerance", True)
        self.move_velocity = float(velocity)
        if not math.isfinite(self.move_velocity) or self.move_velocity <= 0:
            raise ValueError("Motorized Z positioning velocity must be finite and positive")
        self.feedbackMoveFinished.connect(self.handleFeedbackMoveFinished)

        self.maximum = self.getParameter("maximum")
        self.minimum = self.getParameter("minimum")
        print("Zstage_max:",self.maximum,self.minimum)
        # Set initial z velocity.
        self.mustRun(task = self.z_stage.zSetVelocity,
                     args = [velocity])
        
        # This timer to restarts the update timer after a move. It appears
        # that if you query the position during a move the stage will stop
        # moving.
        self.restart_timer = QtCore.QTimer()
        self.restart_timer.setInterval(2000)
        self.restart_timer.timeout.connect(self.handleRestartTimer)
        self.restart_timer.setSingleShot(True)

        # Each time this timer fires we'll query the z stage position. We need
        # to do this as the user might use the controller to directly change
        # the stage z position.
        self.update_timer = QtCore.QTimer()
        self.update_timer.setInterval(update_interval)
        self.update_timer.timeout.connect(self.handleUpdateTimer)
        self.update_timer.start()

    def goAbsolute(self, z_pos):
        if self.encoder_scan_active or self.feedback_move_active or not math.isfinite(z_pos):
            return
        # We have to stop the update timer because if it goes off during the
        # move it will stop the move.
        self.invalidateFocusSample()
        self.manual_move_until = time.monotonic() + self.restart_timer.interval() / 1000.0
        self.update_timer.stop()
        super().goAbsolute(z_pos)
        self.restart_timer.start()

    def goRelative(self, z_delta):
        if self.have_position or not self.focus_lock_enabled:
            super().goRelative(z_delta)

    def recenter(self):
        # Changing or unlocking a focus mode should leave the motorized stage
        # at the specimen. The Z Stage window still provides explicit homing.
        if not self.focus_lock_enabled:
            super().recenter()

    def setFocusLockActive(self, active):
        self.invalidateFocusSample()
        self.focus_move_failed = False
        self.focus_failure_detail = None
        self.focus_lock_active = active

    def invalidateFocusSample(self, *, correction=False, reference_mismatch=None):
        self.focus_sample_generation += 1
        self.focus_sample_after = time.monotonic()
        # Corrections require a fresh IR frame, but their measured endpoints
        # belong to the same convergence episode. Other moves reset it.
        if not correction:
            # Publish the cause before the generation. A manual move, lock
            # change or scan always clears any previous readback mismatch.
            self.focus_reference_mismatch = reference_mismatch
            self.focus_context_generation += 1

    def focusSampleIsFresh(self, sample_started_at):
        return (not self.focus_move_pending and
                sample_started_at >= max(self.focus_sample_after, self.manual_move_until))

    def focusIsSuspended(self):
        return (not self.focus_lock_enabled or self.focus_move_failed or
                self.encoder_scan_active or self.feedback_move_active or
                self.xy_is_moving() or time.monotonic() < self.manual_move_until)

    def correctFocus(self, z_delta, *, calibrated=False, reference_z=None, sample_generation=None):
        if (not self.running or not self.focus_lock_active or self.focus_move_pending or
                self.focusIsSuspended() or not math.isfinite(z_delta) or
                abs(z_delta) < self.focus_minimum_step):
            return False
        if reference_z is not None and not math.isfinite(reference_z):
            return False
        generation = self.focus_sample_generation if sample_generation is None else sample_generation
        if generation != self.focus_sample_generation:
            return False
        self.last_focus_correction = None
        self.focus_move_pending = True
        maximum_step = self.calibrated_focus_maximum_step if calibrated else self.focus_maximum_step
        step = math.copysign(min(abs(z_delta), maximum_step), z_delta)
        acquisitionTiming.event("focus correction requested", step_um=step,
                                calibrated=calibrated, generation=generation,
                                reference_z=reference_z, current_z=self.z_position)
        self.mustRun(task=self.applyFocusCorrection,
                     args=[step, generation, reference_z],
                     ret_signal=self.zStagePosition)
        return True

    @acquisitionTiming.timed("Tiger focus correction",
                             fields=lambda self, step, generation, reference_z=None:
                             dict(step_um=step, generation=generation, reference_z=reference_z))
    def applyFocusCorrection(self, step, generation, reference_z=None):
        """Run under the shared Tiger mutex. Use a measured, settled Z position."""
        target = None
        move_requested = False
        try:
            if (not self.running or generation != self.focus_sample_generation or
                    self.focusIsSuspended() or self.z_stage.axisIsBusy("Z")):
                return self.z_position
            self.setHardwarePosition(self.z_stage.axesPositionStrict(("Z",))["z"])
            start_z = self.z_position
            self.feedbackTarget(start_z)
            if reference_z is not None and not math.isclose(start_z, reference_z, rel_tol=0.0, abs_tol=1.0e-6):
                # The IR measurement was paired with an older encoder
                # position (for example after movement from the joystick).
                # Require a new sample instead of moving from the old pose.
                self.invalidateFocusSample(reference_mismatch=(reference_z, start_z))
                return self.z_position
            target = min(self.maximum, max(self.minimum, start_z + step))
            if target != start_z and generation == self.focus_sample_generation and not self.focusIsSuspended():
                self.invalidateEncoderRange()
                move_requested = True
                actual_z = self.z_stage.moveZAndWait(-target, timeout=self.focus_move_timeout_s,
                                                     settle_time=self.focus_settle_time,
                                                     tolerance=self.focus_move_tolerance,
                                                     check_tolerance=self.focus_check_move_tolerance)
                self.setHardwarePosition(actual_z)
                self.feedbackTarget(self.z_position)
            self.last_focus_correction = (generation, start_z, self.z_position)
        except tiger.TigerPositionBusy:
            # The next IR reading can try again after the axis stops.
            pass
        except Exception as error:
            self.focus_failure_detail = ("Z correction failed" +
                (" before motion" if target is None else " toward {:.3f} um".format(target)) +
                " ({})".format(error))
            self.focus_move_failed = True
            if target is None:
                logger.exception("Motorized Z focus correction failed before commanding motion")
            else:
                logger.exception("Motorized Z focus correction failed (HAL Z start %.3f um, target %.3f um)",
                                 start_z, target)
        finally:
            if move_requested:
                self.invalidateFocusSample(correction=True)
            self.focus_move_pending = False
        acquisitionTiming.event("focus correction result", target_z=target,
                                actual_z=self.z_position, moved=move_requested,
                                failed=self.focus_move_failed)
        return self.z_position

    def invalidateEncoderRange(self):
        if self.encoder_scan is not None:
            self.encoder_scan.prepared_settings = None

    def setHardwarePosition(self, raw_z):
        self.z_position = -raw_z
        self.have_position = True

    def feedbackTarget(self, z_pos):
        """Validate a HAL-display coordinate and convert it to hardware Z."""
        if not math.isfinite(z_pos):
            raise tiger.TigerMoveError("stage_z must be finite")
        if z_pos < self.minimum or z_pos > self.maximum:
            raise tiger.TigerMoveError("stage_z {:.3f} is outside HAL Z limits [{:.3f}, {:.3f}]".format(
                z_pos, self.minimum, self.maximum))
        return -z_pos

    def beginFeedbackMove(self, *, encoder_return=False):
        if self.feedback_move_active or (self.encoder_scan_active and not encoder_return):
            raise tiger.TigerMoveError("Motorized Z is already in use")
        self.feedback_move_active = True
        self.invalidateFocusSample()
        self.feedback_polling_timers = []
        for timer in (self.update_timer, self.restart_timer):
            self.feedback_polling_timers.append((timer, timer.isActive()))
            timer.stop()

    def handleFeedbackMoveFinished(self, raw_z):
        if raw_z is not None:
            self.setHardwarePosition(raw_z)
            self.zStagePosition.emit(self.z_position)
        self.invalidateFocusSample()
        self.feedback_move_active = False
        self.calibration_scan_active = False
        for timer, was_active in self.feedback_polling_timers:
            if was_active:
                timer.start()
        self.feedback_polling_timers = []

    def beginFocusSearch(self):
        if (not self.running or not self.focus_lock_active or
                self.focus_move_pending or self.focusIsSuspended()):
            return False
        self.beginFeedbackMove()
        return True

    def beginCalibrationScan(self):
        # Calibration reserves the same verified-motion path as recovery,
        # while the actual focus lock remains disengaged.
        if (not self.running or self.focus_lock_active or self.focus_move_pending or
                self.focusIsSuspended()):
            return False
        self.beginFeedbackMove()
        self.calibration_scan_active = True
        return True

    def requestFocusSearchPosition(self, z_pos=None):
        self.mustRun(task=self.readOrMoveFocusSearchZ,
                     args=[z_pos, self.focus_sample_generation],
                     ret_signal=self.focusSearchPosition)

    @acquisitionTiming.timed("Tiger focus search move",
                             fields=lambda self, z_pos, generation: dict(z=z_pos, generation=generation))
    def readOrMoveFocusSearchZ(self, z_pos, generation):
        """Read or move Z in the hardware worker with the Tiger mutex held."""
        if (not self.running or not (self.focus_lock_active or self.calibration_scan_active) or
                generation != self.focus_sample_generation or
                not self.feedback_move_active or self.encoder_scan_active or self.xy_is_moving()):
            return None, "The Z stage became unavailable during the focus search."
        try:
            if self.z_stage.axisIsBusy("Z"):
                raise tiger.TigerMoveError("Motorized Z is busy")
            if z_pos is None:
                raw_z = self.z_stage.axesPositionStrict(("Z",))["z"]
            else:
                target = self.feedbackTarget(z_pos)
                self.invalidateEncoderRange()
                raw_z = self.moveAtPositioningSpeed(lambda: self.z_stage.moveZAndWait(
                    target, timeout=self.focus_move_timeout_s if self.calibration_scan_active else 10.0,
                    settle_time=self.focus_settle_time,
                    tolerance=self.focus_move_tolerance, check_tolerance=self.focus_check_move_tolerance))
            self.feedbackTarget(-raw_z)
            return raw_z, None
        except Exception as error:
            self.focus_move_failed = True
            logger.exception("Motorized Z focus search failed")
            return None, "Motorized Z focus search failed. {}".format(error)

    @acquisitionTiming.timed("Tiger positioning speed and move")
    def moveAtPositioningSpeed(self, move):
        """Caller holds the Tiger mutex while changing speeds and moving."""
        self.z_stage.checkMoveAck(self.z_stage.zSetVelocity(self.move_velocity),
                                  "motorized Z positioning speed")
        # Only TigerEncoderScan.start_scan() selects scan speed. Leave Z at
        # positioning speed for focus correction, recovery and manual movement.
        return move()

    def handleRestartTimer(self):
        if not self.encoder_scan_active and not self.feedback_move_active:
            self.update_timer.start()
        
    def handleUpdateTimer(self):
        if (not self.encoder_scan_active and not self.feedback_move_active and not self.busy and
                not self.focus_move_pending):
            self.mustRun(task=self.position, ret_signal=self.zStagePosition)

    def position(self):
        # A polling job may already be queued when filming starts.
        if not self.encoder_scan_active and not self.feedback_move_active:
            if self.focus_lock_enabled:
                try:
                    if time.monotonic() >= self.manual_move_until and not self.z_stage.axisIsBusy("Z"):
                        self.setHardwarePosition(self.z_stage.axesPositionStrict(("Z",))["z"])
                except tiger.TigerPositionBusy:
                    pass
                except Exception as error:
                    if not self.focus_move_failed:
                        self.focus_failure_detail = "Z position read failed ({})".format(error)
                        logger.exception("Could not read the motorized Z position")
                    self.focus_move_failed = True
            else:
                self.setHardwarePosition(self.z_stage.zPosition()["z"])
        return self.z_position

    def zero(self):
        if not self.encoder_scan_active and not self.feedback_move_active:
            self.invalidateFocusSample()
            self.mustRun(task=self.zeroHardwarePosition, ret_signal=self.zStagePosition)

    def zeroHardwarePosition(self):
        if not self.encoder_scan_active and not self.feedback_move_active:
            self.invalidateEncoderRange()
            try:
                self.z_stage.checkMoveAck(self.z_stage.zZero(), "zeroing motorized Z")
                self.setHardwarePosition(0.0)
            except Exception:
                self.focus_move_failed = True
                logger.exception("Could not zero the motorized Z position")
        return self.z_position
    
    def zMoveTo(self, z_pos):
        if not self.encoder_scan_active and not self.feedback_move_active:
            if self.focus_lock_enabled:
                self.invalidateEncoderRange()
            try:
                self.z_stage.checkMoveAck(self.z_stage.zMoveTo(-z_pos), "motorized Z move")
                self.z_position = z_pos
            except Exception:
                self.focus_move_failed = True
                logger.exception("Could not move the motorized Z stage")
        return self.z_position
    
        
#
# Inherit from stageModule.StageModule instead of the base class so we don't
# have to duplicate most of the stage stuff, particularly the TCP control.
#
class TigerController(stageModule.StageModule):
    encoderFilmFinished = QtCore.pyqtSignal()
    # Allowed XY speeds (mm/s) from HAL parameter files. ASI documents
    # 7.5 mm/s as this stage's maximum.
    XY_MIN_VELOCITY = 0.01
    XY_MAX_VELOCITY = 7.5

    def __init__(self, module_params = None, qt_settings = None, **kwds):
        super().__init__(**kwds)
        self.controller_mutex = QtCore.QMutex()
        self.functionalities = {}
        self.z_stage_fn = None
        self.encoder_scan = None
        self.encoder_scan_for_film = False
        self.encoder_scan_triggered = False
        self.encoder_reuse_setup = False
        self.encoder_focus_z = None
        self.encoder_defer_focus_return = False
        self.encoder_focus_return_pending = False
        self.encoder_return_timer = QtCore.QTimer(self)
        self.encoder_return_timer.setSingleShot(True)
        # If Dave pauses/aborts or the planned move never arrives, return Z
        # at the current XY instead of leaving focus suspended indefinitely.
        self.encoder_return_timer.setInterval(500)
        self.encoder_return_timer.timeout.connect(self.requestDeferredFocusReturn)
        self.encoderFilmFinished.connect(self.finishEncoderFilm)
        self.encoder_polling_timers = []
        self.encoder_cameras = {}
        self.encoder_trigger_sources = set()
        # This module's section in HAL parameter files: encoder_scan (when
        # supported) and xy_stage (speed), despite the name.
        self.encoder_parameters = params.StormXMLObject()
        self.xy_default_velocity = None
        scan_p = self.encoder_parameters.addSubSection("encoder_scan")
        scan_p.add(params.ParameterSetBoolean(name = "enabled", value = False))
        scan_p.add(params.ParameterSetBoolean(name = "combine_focus_return_with_xy", value = False))
        for name, value in (("step_size_um", 0.5), ("travel_distance_um", 20.0),
                            ("fps", 40.0), ("start_offset_um", 3.0)):
            scan_p.add(params.ParameterFloat(name = name, value = value))

        # These are used for the Z piezo stage.
        self.z_piezo_configuration = None
        self.z_piezo_functionality = None

        configuration = module_params.get("configuration")
        self.encoder_scan_supported = configuration.get("encoder_scan_supported", False)
        if self.encoder_scan_supported:
            halMessage.addMessage("restore deferred encoder focus", check_exists=False)
        self.controller = tiger.Tiger(baudrate = configuration.get("baudrate"),
                                      fast_serial = configuration.get("fast_serial", False),
                                      serial_response_timeout = configuration.get("serial_response_timeout", 1.0),
                                      port = configuration.get("port"))
        
        if self.controller.getStatus():
            if self.encoder_scan_supported:
                self.encoder_scan = TigerEncoderScan(self.controller)
                # Initialize once, before creating any position-polling timers.
                self.encoder_scan.initialize()

            # Note: We are not checking whether the devices that the user requested
            #       are actually available, we're just assuming that they know what
            #       they are doing.
            #
            devices = configuration.get("devices")
            for dev_name in devices.getAttrs():

                # XY stage.
                if (dev_name == "xy_stage"):
                    settings = devices.get(dev_name)

                    # We do this so that the superclass works correctly.
                    self.stage = self.controller

                    self.stage_functionality = TigerStageFunctionality(device_mutex = self.controller_mutex,
                                                                       stage = self.stage,
                                                                       update_interval = 500,
                                                                       move_feedback = settings.get("move_feedback", False),
                                                                       move_poll_interval_ms = settings.get("move_poll_interval_ms", 20.0),
                                                                       move_timeout_s = settings.get("move_timeout_s", 10.0),
                                                                       move_settle_ms = settings.get("move_settle_ms", 0.0),
                                                                       move_tolerance_um = settings.get("move_tolerance_um", 0.5),
                                                                       velocity = settings.get("velocity", 7.5))
                    self.functionalities[self.module_name + "." + dev_name] = self.stage_functionality

                elif (dev_name == "z_piezo"):
                    self.z_piezo_configuration = devices.get(dev_name)

                elif (dev_name == "z_stage"):
                    settings = devices.get(dev_name)
                    z_stage_fn = TigerZStageFunctionality(device_mutex = self.controller_mutex,
                                                          encoder_scan = self.encoder_scan,
                                                          parameters = settings,
                                                          update_interval = 500,
                                                          velocity = settings.get("velocity", 1.0),
                                                          xy_is_moving = self.xyIsMoving,
                                                          z_stage = self.controller)
                    
                    self.functionalities[self.module_name + "." + dev_name] = z_stage_fn
                    self.z_stage_fn = z_stage_fn
                    if self.encoder_scan is not None:
                        self.encoder_scan.positioning_speed_mm_per_s = z_stage_fn.move_velocity
                elif (dev_name.startswith("led")):
                    settings = devices.get(dev_name)
                    led_fn = TigerLEDFunctionality(address = settings.get("address"),
                                                   channel = settings.get("channel"),
                                                   device_mutex = self.controller_mutex,
                                                   maximum = 100,
                                                   ttl_mode = configuration.get("ttl_mode", -1),
                                                   led = self.controller)
                    self.functionalities[self.module_name + "." + dev_name] = led_fn

                else:
                    raise halExceptions.HardwareException("Unknown device " + str(dev_name))

            if self.z_stage_fn is not None and self.stage_functionality is not None:
                self.stage_functionality.isMoving.connect(self.handleXYMoving)

            if self.stage_functionality is not None:
                # XY speed in HAL parameter files (tiger_controller.xy_stage
                # .velocity, mm/s). The hardware configuration's xy_stage
                # velocity is the default, used when a file leaves it out.
                self.xy_default_velocity = self.stage_functionality.velocity
                xy_p = self.encoder_parameters.addSubSection("xy_stage")
                xy_p.add(params.ParameterRangeFloat(
                    description = "XY stage speed (mm/s)",
                    name = "velocity",
                    value = self.xy_default_velocity,
                    min_value = self.XY_MIN_VELOCITY,
                    max_value = max(self.XY_MAX_VELOCITY, self.xy_default_velocity)))

        else:
            self.controller = None
    
    def cleanUp(self, qt_settings):
        self.encoder_return_timer.stop()
        if self.controller is not None:
            #if self.z_piezo_functionality is not None:
            #    self.z_piezo_functionality.goAbsolute(
            #        self.z_piezo_functionality.getMinimum())
            
            for fn in self.functionalities.values():
                if hasattr(fn, "wait"):
                    fn.wait()
            try:
                if self.encoder_scan is not None and not self.controller.serial_failed:
                    self.runEncoderTask(self.encoder_scan.stop_scan)
                    self.runEncoderTask(self.encoder_scan.restore_speed)
                    if self.encoder_focus_return_pending:
                        # Only move after verified idle; never guess after a
                        # failed/unsynchronized motion.
                        try:
                            self.runEncoderTask(self.restoreDeferredFocusZ)
                        except Exception:
                            logger.exception("Could not return deferred encoder focus during shutdown")
            finally:
                self.controller.shutDown()

    def runEncoderTask(self, task):
        fields = dict(function=acquisitionTiming.function_name(task))
        with acquisitionTiming.span("Tiger encoder mutex wait", **fields):
            self.controller_mutex.lock()
        try:
            with acquisitionTiming.span("Tiger encoder task", **fields):
                return task()
        finally:
            self.controller_mutex.unlock()

    def xyIsMoving(self):
        return self.stage_functionality is not None and self.stage_functionality.am_moving

    def handleXYMoving(self, moving):
        self.z_stage_fn.invalidateFocusSample()

    def hasHalParameters(self):
        """True if this module has a section in HAL parameter files."""
        return self.encoder_scan_supported or self.stage_functionality is not None

    def checkXYVelocity(self, value):
        try:
            velocity = float(value)
        except (TypeError, ValueError):
            raise halExceptions.HardwareException(
                "tiger_controller.xy_stage.velocity must be a number, not {!r}".format(value))
        maximum = max(self.XY_MAX_VELOCITY, self.xy_default_velocity)
        if not (math.isfinite(velocity) and self.XY_MIN_VELOCITY <= velocity <= maximum):
            raise halExceptions.HardwareException(
                "tiger_controller.xy_stage.velocity must be between {} and {} mm/s, not {}".format(
                    self.XY_MIN_VELOCITY, maximum, value))
        return velocity

    def updateParameters(self, message, settings, xy_velocity):
        if settings is not None:
            if self.encoder_focus_return_pending:
                self.runEncoderTask(self.restoreDeferredFocusZ)
                self.encoderFilmFinished.emit()
            if self.encoder_scan is not None:
                self.runEncoderTask(lambda: self.encoder_scan.apply_settings(settings))
            for name in settings.__dataclass_fields__:
                self.encoder_parameters.setv("encoder_scan." + name, getattr(settings, name))
        if xy_velocity is not None:
            # Under the Tiger mutex, so it never interleaves with a move
            # command from another worker.
            self.runEncoderTask(lambda: self.stage_functionality.applyVelocity(xy_velocity))
            self.encoder_parameters.setv("xy_stage.velocity", xy_velocity)
            acquisitionTiming.event("Tiger XY velocity set", velocity_mm_per_s=xy_velocity)
        message.addResponse(halMessage.HalMessageResponse(
            source = self.module_name,
            data = {"new parameters" : self.encoder_parameters.copy()}))

    def pauseEncoderPolling(self):
        self.encoder_polling_timers = []
        # Keep all controller position polling quiet during the scan.
        for fn in (self.stage_functionality, self.z_stage_fn):
            if fn is not None:
                if fn is self.z_stage_fn:
                    fn.encoder_scan_active = True
                    fn.invalidateFocusSample()
                elif fn is self.stage_functionality:
                    fn.encoder_motion_reserved = True
                for name in ("update_timer", "restart_timer"):
                    timer = getattr(fn, name, None)
                    if timer is not None:
                        self.encoder_polling_timers.append((timer, timer.isActive()))
                        timer.stop()

    def resumeEncoderPolling(self):
        if self.stage_functionality is not None:
            self.stage_functionality.encoder_motion_reserved = False
        if self.z_stage_fn is not None:
            self.z_stage_fn.invalidateFocusSample()
            self.z_stage_fn.encoder_scan_active = False
        for timer, was_active in self.encoder_polling_timers:
            if was_active:
                timer.start()
        self.encoder_polling_timers = []

    @acquisitionTiming.timed("Tiger prepare encoder film")
    def prepareEncoderFilm(self, run_shutters):
        if self.stage_functionality is not None:
            # StageModule.startFilm normally disables X, Y AND Z motors.
            def prepare():
                # A new movie may have been requested instead of the promised
                # XY move (e.g. after pausing/restarting Dave). Resolve the old
                # return before the next scan, keeping polling suspended.
                if self.encoder_focus_return_pending:
                    self.restoreDeferredFocusZ()
                self.encoder_scan.prepare_film()
            self.runEncoderTask(prepare)
        if run_shutters:
            self.startLED()

    @acquisitionTiming.timed("Tiger start encoder scan",
                             fields=lambda self: dict(reuse=self.encoder_reuse_setup))
    def startEncoderScan(self):
        fn = self.z_stage_fn
        focus_z = None
        if fn is not None and fn.feedback_move_active:
            raise EncoderScanError("Wait for the motorized Z move to finish before starting an encoder scan")
        if fn is not None and fn.focus_lock_active:
            if self.controller.axisIsBusy("Z"):
                raise EncoderScanError("Wait for motorized Z to settle before starting an encoder scan")
            focus_z = self.controller.axesPositionStrict(("Z",))["z"]
            fn.feedbackTarget(-focus_z)
        try:
            self.encoder_scan.start_scan(reuse_setup=self.encoder_reuse_setup)
        finally:
            if self.encoder_scan.scan_started:
                self.encoder_focus_z = focus_z

    @acquisitionTiming.timed("Tiger wait for Z idle after scan")
    def waitForEncoderZIdle(self):
        """Wait for a stopped scan's Z axis to settle, without commanding motion."""
        if self.encoder_scan.scan_started or self.encoder_scan.original_speed is not None:
            raise EncoderScanError("Encoder scan or its speed restoration is not complete")
        deadline = time.monotonic() + 5.0
        while self.controller.axisIsBusy("Z"):
            if time.monotonic() >= deadline:
                raise tiger.TigerMoveError("Encoder Z did not become idle for focus return")
            time.sleep(0.02)

    def verifyDeferredEncoderReturnReady(self):
        """Worker with the Tiger mutex held; never read Z or move while busy."""
        self.waitForEncoderZIdle()
        # Check XY as well, immediately before the return. An unrelated
        # XY motion must not be interrupted by a deferred return.
        if any(self.controller.axisIsBusy(axis) for axis in "XY"):
            raise tiger.TigerMoveError("XY stage is still moving; cannot start the deferred focus return")
        raw_z = self.controller.axesPositionStrict(("Z",))["z"]
        self.z_stage_fn.feedbackTarget(-raw_z)
        acquisitionTiming.event("encoder deferred focus return ready",
                                raw_target_z=self.encoder_focus_z, raw_z=raw_z)

    @acquisitionTiming.timed("Tiger restore focus Z",
                             fields=lambda self: dict(raw_target_z=self.encoder_focus_z))
    def restoreEncoderFocusZ(self):
        focus_z = self.encoder_focus_z
        if focus_z is None:
            return

        # stop_scan has already restored the configured positioning speed.
        # Validate the saved coordinate, then require an idle, valid readback.
        stage = self.z_stage_fn
        stage.feedbackTarget(-focus_z)
        if self.encoder_focus_return_pending:
            self.verifyDeferredEncoderReturnReady()
        else:
            self.waitForEncoderZIdle()
        raw_z = self.controller.moveZAndWait(focus_z, timeout=10.0, check_tolerance=False)
        self.checkEncoderFocusReturn(raw_z, focus_z)
        self.encoder_focus_z = None

    def checkEncoderFocusReturn(self, raw_z, focus_z, *, publish=True):
        """Keep the previous return-tolerance warning, but enforce Z bounds."""
        stage = self.z_stage_fn
        actual_z = -raw_z
        stage.feedbackTarget(actual_z)
        if publish:
            stage.setHardwarePosition(raw_z)
            stage.zStagePosition.emit(actual_z)
        tolerance = stage.encoder_return_tolerance_um
        error_um = abs(raw_z - focus_z)
        if error_um > tolerance + 1.0e-9:
            stage.invalidateEncoderRange()
            logger.warning(
                "Encoder Z return missed by %.3f um (HAL Z target %.3f, readback %.3f, tolerance %.3f um).",
                error_um, -focus_z, actual_z, tolerance)

    def restoreDeferredFocusZ(self):
        """Worker, with the Tiger mutex held. Do not interrupt a moving axis."""
        if not self.encoder_focus_return_pending:
            return
        # restoreEncoderFocusZ waits for Z, verifies XY and reads actual Z
        # before commanding the standalone return.
        self.restoreEncoderFocusZ()
        self.encoder_focus_return_pending = False
        acquisitionTiming.event("encoder deferred focus returned", method="standalone")

    def requestDeferredFocusReturn(self):
        if self.encoder_focus_return_pending:
            self.sendMessage(halMessage.HalMessage(m_type="restore deferred encoder focus"))

    def finishDeferredFocusReturn(self):
        """Exceptional fallback, run via HAL's serialized module worker."""
        if not self.encoder_focus_return_pending:
            return
        try:
            self.runEncoderTask(self.restoreDeferredFocusZ)
        except Exception:
            # Do not start more motion on unknown/failed readback. Leave the
            # saved target and the suspended focus lock for operator recovery.
            logger.exception("Deferred encoder focus return failed; focus remains suspended")
            return
        self.encoderFilmFinished.emit()

    @acquisitionTiming.timed("Tiger stop encoder film")
    def stopEncoderFilm(self):
        def finish_motion():
            if self.encoder_defer_focus_return and self.encoder_focus_z is not None:
                # Stop and speed restoration must be complete, but Z may
                # still be busy. Do not poll or read Z here. Keep the saved
                # target, focus lock and stage polling reserved until the
                # next movement worker verifies idle and safe readback.
                if self.encoder_scan.scan_started or self.encoder_scan.original_speed is not None:
                    raise EncoderScanError("Encoder scan or its speed restoration is not complete")
                self.z_stage_fn.feedbackTarget(-self.encoder_focus_z)
                self.encoder_focus_return_pending = True
                acquisitionTiming.event("encoder focus return deferred",
                                        raw_target_z=self.encoder_focus_z,
                                        raw_z=None, awaiting_idle=True)
                return
            self.restoreEncoderFocusZ()
        try:
            self.runEncoderTask(finish_motion)
        finally:
            self.stopLED()
        self.encoderFilmFinished.emit()

    def finishEncoderFilm(self):
        self.encoder_scan_for_film = False
        self.encoder_scan_triggered = False
        self.encoder_reuse_setup = False
        self.encoder_defer_focus_return = False
        if self.encoder_focus_return_pending:
            # Stay reserved, letting the *next actual* Dave move consume it.
            self.encoder_return_timer.start()
        else:
            self.encoder_return_timer.stop()
            self.resumeEncoderPolling()

    def processEncoderMessage(self, message):
        """Return True for messages handled completely by the encoder integration."""
        if self.encoder_scan_supported and message.isType("restore deferred encoder focus"):
            if message.sourceIs(self.module_name) and self.encoder_focus_return_pending:
                self.encoder_return_timer.stop()
                hardwareModule.runHardwareTask(self, message, self.finishDeferredFocusReturn)
            return True

        if message.isType("configuration"):
            properties = message.getData()["properties"]
            if message.sourceIs("tcp_control") and properties.get("connected") is False:
                self.encoder_defer_focus_return = False
                self.requestDeferredFocusReturn()
            if properties.get("is camera", False):
                self.encoder_cameras[message.getSourceName()] = properties["is master"]
            elif properties.get("is master", False):
                self.encoder_trigger_sources.add(message.getSourceName())

        elif message.isType("configure1"):
            if self.hasHalParameters():
                self.sendMessage(halMessage.HalMessage(
                    m_type = "initial parameters",
                    data = {"parameters" : self.encoder_parameters.copy()}))

        elif message.isType("current parameters"):
            if self.hasHalParameters():
                message.addResponse(halMessage.HalMessageResponse(
                    source = self.module_name,
                    data = {"parameters" : self.encoder_parameters.copy()}))
                return True

        elif message.isType("new parameters"):
            root = message.getData()["parameters"]
            module_p = root.get(self.module_name) if root.has(self.module_name) else None
            scan_p = module_p.get("encoder_scan") if module_p is not None and module_p.has("encoder_scan") else None
            xy_p = module_p.get("xy_stage") if module_p is not None and module_p.has("xy_stage") else None
            if not self.hasHalParameters() and scan_p is None:
                return False
            if self.encoder_scan_for_film:
                raise EncoderScanError("Cannot change Tiger parameters during a film")
            settings = None
            if self.encoder_scan_supported or scan_p is not None:
                defaults = EncoderScanSettings()
                settings = EncoderScanSettings(**{
                    name: scan_p.get(name, getattr(defaults, name)) if scan_p is not None
                    else getattr(defaults, name) for name in defaults.__dataclass_fields__})
            xy_velocity = None
            if self.stage_functionality is not None:
                # Left out of the file -> the hardware configuration's speed.
                xy_velocity = self.checkXYVelocity(
                    xy_p.get("velocity", self.xy_default_velocity) if xy_p is not None
                    else self.xy_default_velocity)
            message.addResponse(halMessage.HalMessageResponse(
                source = self.module_name,
                data = {"old parameters" : self.encoder_parameters.copy()}))
            if settings is not None and settings.enabled:
                if self.encoder_scan is None:
                    raise EncoderScanError("Set encoder_scan_supported=True in the Tiger hardware configuration")
                focus_p = root.get("focuslock") if root.has("focuslock") else None
                if focus_p is not None and focus_p.get("hardware_z_scan.z_offsets", "").strip():
                    raise EncoderScanError("Clear focuslock.hardware_z_scan.z_offsets for encoder scans")
                timing_p = root.get("timing") if root.has("timing") else None
                if timing_p is not None and timing_p.get("time_base", "") == "hardware_timing":
                    raise EncoderScanError("Use a camera time_base, not the free-running hardware_timing counter")
            hardwareModule.runHardwareTask(
                self, message, lambda: self.updateParameters(message, settings, xy_velocity))
            return True

        elif message.isType("start camera"):
            if self.encoder_scan_for_film and message.getData()["master"]:
                if not self.encoder_scan_triggered:
                    self.encoder_scan_triggered = True
                    hardwareModule.runHardwareTask(
                        self, message, lambda: self.runEncoderTask(self.startEncoderScan))
                return True

        elif message.isType("stop camera"):
            if self.encoder_scan_for_film and message.getData()["master"]:
                hardwareModule.runHardwareTask(
                    self, message, lambda: self.runEncoderTask(self.encoder_scan.stop_scan))
                return True

        elif message.isType("stop film"):
            if self.hasHalParameters():
                message.addResponse(halMessage.HalMessageResponse(
                    source = self.module_name,
                    data = {"parameters" : self.encoder_parameters.copy()}))
            # Continue into the ordinary stage/LED stop-film handling.
        return False

    def getFunctionality(self, message):
        if message.getData()["name"] in self.functionalities:
            fn = self.functionalities[message.getData()["name"]]
            message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                              data = {"functionality" : fn}))

    def handleResponse(self, message, response):
        if message.isType("get functionality"):
            if (message.getData()["extra data"] == "z_piezo"):
                self.z_piezo_functionality = TigerVoltageZFunctionality(
                    ao_fn = response.getData()["functionality"],
                    parameters = self.z_piezo_configuration.get("parameters"),
                    microns_to_volts = self.z_piezo_configuration.get("microns_to_volts"))
                
                # Configure controller for voltage Z control.
                self.controller_mutex.lock()
                axis = self.z_piezo_configuration.get("axis")
                mode = self.z_piezo_configuration.get("mode")
                self.controller.zConfigurePiezo(axis, mode)
                self.controller_mutex.unlock()
        
                # Add to dictionary of available functionalities.
                self.functionalities[self.module_name + ".z_piezo"] = self.z_piezo_functionality
            
    def processMessage(self, message):
        if self.processEncoderMessage(message):
            return
        if message.isType("configure1"):
            if self.z_piezo_configuration is not None:
                self.sendMessage(halMessage.HalMessage(
                    m_type = "get functionality",
                    data = {"name" : self.z_piezo_configuration.get("ao_fn_name"),
                            "extra data" : "z_piezo"}))
            
        elif message.isType("get functionality"):
            self.getFunctionality(message)
            
        #
        # The rest of the message are only relevant if we actually have a XY stage.
        #
        if self.stage_functionality is None:
            # A Z-only controller still participates in film start/stop.
            if message.isType("start film"):
                self.startFilm(message)
            elif message.isType("stop film"):
                self.stopFilm(message)
            return

        if message.isType("configuration"):
            if message.sourceIs("tcp_control"):
                self.tcpConnection(message.getData()["properties"]["connected"])

            elif message.sourceIs("mosaic"):
                self.pixelSize(message.getData()["properties"]["pixel_size"])

        elif message.isType("start film"):
            self.startFilm(message)

        elif message.isType("stop film"):
            self.stopFilm(message)
            
        elif message.isType("tcp message"):
            self.tcpMessage(message)

    def tcpMessage(self, message):
        tcp_message = message.getData()["tcp message"]
        fn = self.stage_functionality
        # Opt in so existing XY stage tracking keeps its original behavior.
        if self.encoder_focus_return_pending and not tcp_message.isTest() and not tcp_message.isType("Move Stage"):
            self.requestDeferredFocusReturn()
        if tcp_message.isType("Get Stage Position") and tcp_message.getData("include_z", False):
            message.addResponse(halMessage.HalMessageResponse(
                source=self.module_name, data={"handled": True}))
            if tcp_message.isTest():
                return
            try:
                if self.z_stage_fn is None:
                    raise tiger.TigerMoveError("A motorized z_stage must be configured to record XYZ")
                if (self.encoder_scan_for_film or
                        (self.encoder_scan is not None and self.encoder_scan.scan_started) or
                        fn.am_moving or self.z_stage_fn.feedback_move_active or
                        self.z_stage_fn.encoder_scan_active):
                    raise tiger.TigerMoveError("Wait for the stage move or encoder movie to finish before recording XYZ")
            except Exception as error:
                tcp_message.setError(True, str(error))
                return

            def read_position():
                try:
                    pos = self.readCurrentXYZ()
                    for axis, value in pos.items():
                        tcp_message.addResponse("stage_" + axis, value)
                except Exception as error:
                    tcp_message.setError(True, str(error))

            hardwareModule.runHardwareTask(self, message, read_position)
            return
        if tcp_message.isType("Move Stage") and not tcp_message.isTest():
            try:
                # NaN (or no stage_z) means leave Z unchanged. Every other
                # value, including -1 and other negatives, is a real Z target.
                value = tcp_message.getData("stage_z", None)
                z_target = math.nan if value is None else float(value)
                keep_z = math.isnan(z_target)
                if math.isinf(z_target):
                    raise ValueError("stage_z must be finite or NaN")
                # Optional new focus lock target for this field. NaN or
                # absent leaves the current lock target unchanged.
                value = tcp_message.getData("lock_target", None)
                try:
                    lock_target = None if value is None else float(value)
                except (TypeError, ValueError):
                    raise ValueError("lock_target must be a number, not {!r}".format(value))
                if lock_target is not None and math.isnan(lock_target):
                    lock_target = None
                if lock_target is not None:
                    if math.isinf(lock_target):
                        raise ValueError("lock_target must be finite or NaN")
                    if self.z_stage_fn is None or not self.z_stage_fn.focus_lock_enabled:
                        raise tiger.TigerMoveError("lock_target requires the motorized Z focus lock")
                if self.z_stage_fn is not None and self.z_stage_fn.feedback_move_active:
                    raise tiger.TigerMoveError("Wait for the motorized Z move or focus search to finish")
            except (TypeError, ValueError, tiger.TigerMoveError) as error:
                tcp_message.setError(True, str(error))
                message.addResponse(halMessage.HalMessageResponse(
                    source=self.module_name, data={"handled": True}))
                return
            # Preserve XY-only behavior for NaN. Every other value,
            # including zero/negative positions, requests verified motorized Z.
            returning_focus = self.encoder_focus_return_pending
            if keep_z and not fn.move_feedback and not returning_focus and lock_target is None:
                super().tcpMessage(message)
                return
            message.addResponse(halMessage.HalMessageResponse(
                source=self.module_name, data={"handled": True}))
            predictive = getattr(self.z_stage_fn, "predictive_mode", None)
            if predictive is not None:
                predictive.prepare(self, message, lock_target, z_target)
                return
            self.runStageMove(message, tcp_message.getData("stage_x"), tcp_message.getData("stage_y"),
                              z_target, lock_target)
            return
        super().tcpMessage(message)

    def moveForPrediction(self, message, x, y, z, arrived):
        if self.worker is not None or self.z_stage_fn.focus_move_pending:
            raise tiger.TigerMoveError("Wait for the previous motor worker to finish")
        self.runStageMove(message, x, y, z, None, arrived=arrived)

    def runStageMove(self, message, x, y, z_target, lock_target, arrived=None):
        fn = self.stage_functionality
        tcp_message = message.getData()["tcp message"]
        keep_z = math.isnan(z_target)
        returning_focus = self.encoder_focus_return_pending
        z_fn = None
        xy_started = False
        try:
            if (self.encoder_scan_for_film or
                    (self.encoder_scan is not None and self.encoder_scan.scan_started)):
                raise tiger.TigerMoveError("Cannot move the stage during an encoder movie")
            raw_z = None
            if not keep_z or returning_focus:
                z_fn = self.z_stage_fn
                if z_fn is None:
                    raise tiger.TigerMoveError("stage_z requires a configured motorized z_stage")
                # NaN uses the measured *previous* focus Z as the
                # first guess at the next FOV. Explicit Z still wins.
                target = -self.encoder_focus_z if keep_z else z_target
                raw_z = z_fn.feedbackTarget(target)
            fn.beginFeedbackMove()
            xy_started = True
            if z_fn is not None:
                z_fn.beginFeedbackMove(encoder_return=returning_focus)
            if returning_focus:
                self.encoder_return_timer.stop()
            if lock_target is not None:
                # The lock is suspended now (XY and, if used, Z feedback
                # moves are active), and stays so until this move's
                # worker finishes. Apply the new target before it can
                # re-engage.
                self.z_stage_fn.lockTargetRequested.emit(lock_target)
                acquisitionTiming.event("focus lock target set for move",
                                        lock_target=lock_target)
        except Exception as error:
            if xy_started:
                fn.handleFeedbackMoveFinished(None)
            if arrived is not None:
                raise
            tcp_message.setError(True, str(error))
            return

        def move_stage():
            pos = None
            try:
                if z_fn is None:
                    pos = fn.moveWithFeedback(x, y)
                else:
                    pos = self.moveXYZWithFeedback(
                        x, y, raw_z, returning_focus=returning_focus,
                        use_saved_focus=returning_focus and keep_z)
                if returning_focus:
                    self.encoder_focus_z = None
                    self.encoder_focus_return_pending = False
                    acquisitionTiming.event("encoder deferred focus returned", method="XYZ")
            except Exception as error:
                tcp_message.setError(True, str(error))
            finally:
                if z_fn is not None:
                    z_fn.feedbackMoveFinished.emit(None if pos is None else pos["z"])
                fn.feedbackMoveFinished.emit(pos)
                if returning_focus and pos is not None:
                    self.encoderFilmFinished.emit()
                if arrived is not None:
                    arrived.emit(message, pos)

        # Holding this HAL message delays the TCP acknowledgement. Dave
        # starts the next action only after the worker finishes or fails.
        hardwareModule.runHardwareTask(self, message, move_stage)

    def readCurrentXYZ(self):
        """Worker only: query hardware, return microns in HAL display sign."""
        self.controller_mutex.lock()
        try:
            busy = [self.controller.axisIsBusy(axis) for axis in "XYZ"]
            if any(busy):
                raise tiger.TigerMoveError("Wait for X, Y and Z to stop before recording the current position")
            pos = self.controller.axesPositionStrict(("X", "Y", "Z"))
            pos["z"] = -pos["z"]
            return pos
        finally:
            self.controller_mutex.unlock()

    @acquisitionTiming.timed("Tiger XYZ feedback move",
                             fields=lambda self, x, y, raw_z, **kwds:
                             dict(x=x, y=y, raw_z=raw_z, **kwds))
    def moveXYZWithFeedback(self, x, y, raw_z, *, returning_focus=False, use_saved_focus=False):
        """Worker only: command XY and Z before polling, using positioning speed."""
        with acquisitionTiming.span("Tiger XYZ mutex wait"):
            self.controller_mutex.lock()
        try:
            self.z_stage_fn.invalidateEncoderRange()
            settings = self.stage_functionality.move_wait_settings
            if returning_focus:
                self.verifyDeferredEncoderReturnReady()
                pos = self.controller.moveXYZAndWait(
                    x, y, raw_z, **settings, check_z_tolerance=not use_saved_focus,
                    z_settle_time=0.080, z_first=True)
                if use_saved_focus:
                    self.checkEncoderFocusReturn(pos["z"], raw_z, publish=False)
            else:
                pos = self.z_stage_fn.moveAtPositioningSpeed(lambda: self.controller.moveXYZAndWait(
                    x, y, raw_z, **settings))
            self.z_stage_fn.feedbackTarget(-pos["z"])
            self.z_stage_fn.setHardwarePosition(pos["z"])
            return pos
        finally:
            self.controller_mutex.unlock()

    def startFilm(self, message):
        if self.encoder_parameters.get("encoder_scan.enabled"):
            if (self.encoder_scan.scan_started or self.encoder_scan.original_speed is not None or
                    (self.encoder_focus_z is not None and not self.encoder_focus_return_pending)):
                raise EncoderScanError("The previous encoder scan has not finished restoring Z")
            if any(self.encoder_cameras.values()):
                raise EncoderScanError("All acquisition cameras must have master=False for encoder scans")
            if self.encoder_trigger_sources:
                raise EncoderScanError("Remove independent trigger modules for encoder scans: " +
                                       ", ".join(sorted(self.encoder_trigger_sources)))
            self.encoder_scan_for_film = True
            self.encoder_scan_triggered = False
            film_settings = message.getData()["film settings"]
            # SCANR contains absolute Z coordinates. A prediction needs its own range.
            self.encoder_reuse_setup = (film_settings.reuseEncoderScan() and
                                        getattr(self.z_stage_fn, "predictive_mode", None) is None)
            self.encoder_defer_focus_return = (
                self.encoder_scan.settings.combine_focus_return_with_xy and
                film_settings.isTCPRequest() and film_settings.followedByXYMove() and
                self.stage_functionality is not None and self.stage_functionality.move_feedback and
                self.z_stage_fn is not None and self.z_stage_fn.focus_lock_active)
            if self.encoder_focus_return_pending:
                # prepareEncoderFilm resolves the pending return. Do not
                # overwrite the saved polling-timer states with stopped timers.
                self.encoder_return_timer.stop()
            else:
                self.pauseEncoderPolling()
            run_shutters = film_settings.runShutters()
            hardwareModule.runHardwareTask(
                self, message, lambda: self.prepareEncoderFilm(run_shutters))
            return
        if self.stage_functionality is not None:
            if self.z_stage_fn is not None and self.z_stage_fn.focus_lock_enabled:
                self.stage_functionality.mustRun(task=self.controller.joystickOnOff,
                                                 args=[False, True])
            else:
                super().startFilm(message)
        #
        # Need to use runHardwareTask() here so that we can be sure that the
        # Tiger LED controller will be in the correct state before we start
        # filming.
        #
        if (message.getData()["film settings"].runShutters()):
            hardwareModule.runHardwareTask(self, message, self.startLED)

    def startLED(self):
        #
        # Set TTL mode for one functionality sets the mode for all functionalities,
        # assuming there is only a single LED driver card.
        #
        set_ttl = False
        for fn_name in self.functionalities:
            if ("led" in fn_name):
                if not set_ttl:
                    self.functionalities[fn_name].setFilmTTLMode(True)
                    set_ttl = True
                self.functionalities[fn_name].setFilmPower()
                    

    def stopFilm(self, message):
        # Save this before resetting the encoder flags.
        was_encoder_film = self.encoder_scan_for_film

        if was_encoder_film and (self.encoder_scan.scan_started or self.encoder_scan.original_speed is not None):
            raise EncoderScanError("ASI scan or positioning-speed restoration is not complete; polling remains suspended")

        if self.stage_functionality is not None:
            if was_encoder_film:
                # Save XY position without restoring joystick/motor controls.
                pos = self.stage_functionality.getCurrentPosition()
                pos_string = "{0:.2f},{1:.2f}".format(pos["x"], pos["y"])

                pos_param = params.ParameterCustom(
                    name="stage_position",
                    value=pos_string
                )

                message.addResponse(
                    halMessage.HalMessageResponse(
                        source=self.module_name,
                        data={"acquisition": [pos_param]}
                    )
                )
            else:
                # Preserve the original behavior for non-encoder movies.
                super().stopFilm(message)

        work = self.stopEncoderFilm if was_encoder_film else self.stopLED
        hardwareModule.runHardwareTask(self, message, work)
    def stopLED(self):
        for fn_name in self.functionalities:
            if ("led" in fn_name):
                self.functionalities[fn_name].setFilmTTLMode(False)
                break
