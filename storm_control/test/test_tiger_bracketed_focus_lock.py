"""Bracketed focus tracking using measured encoder positions and synthetic IR."""

from pathlib import Path
import time
import unittest
from unittest import mock

from PyQt5 import QtWidgets

from storm_control.hal4000.focusLock import focusLock, lockControl, lockModes
from storm_control.hal4000.halLib import halMessage
from storm_control.sc_hardware.appliedScientificInstrumentation import tigerModule
from storm_control.sc_library import parameters, tcpMessage
from storm_control.test.test_tiger_motorized_focus_lock import FocusTiger


class BracketedFocusLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def patch(self, owner, name, replacement):
        patcher = mock.patch.object(owner, name, replacement)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def runInPlace(fn, task, args=(), ret_signal=None):
        fn.run(task, args, ret_signal)

    def setUp(self):
        self.fake = FocusTiger()
        self.patch(halMessage, "valid_messages", {})
        halMessage.initializeMessages()
        self.patch(tigerModule.hardwareModule, "runHardwareTask",
                   lambda module, message, task: task())
        parameter_dir = Path(__file__).resolve().parents[2] / "Paramaters"
        modules = parameters.config(parameter_dir / "Hal_paramaters4camWithIR.xml").get("modules")
        z_settings = modules.get("tiger_controller.configuration.devices.z_stage")
        z_settings.setv("minimum", -250.0)
        z_settings.setv("maximum", 250.0)
        z_settings.setv("focus_lock.minimum_step_um", 0.1)
        z_settings.setv("focus_lock.calibrated_maximum_step_um", 50.0)
        z_settings.setv("focus_lock.check_move_tolerance", False)
        with mock.patch.object(tigerModule.tiger, "Tiger", return_value=self.fake), mock.patch.object(
                tigerModule.hardwareModule.BufferedFunctionality, "mustRun", new=self.runInPlace):
            self.controller = tigerModule.TigerController(
                module_name="tiger_controller", module_params=modules.get("tiger_controller"))
        self.stage = self.controller.functionalities[modules.get("focuslock.configuration.z_stage")]
        self.stage.update_timer.stop()
        self.controller.stage_functionality.update_timer.stop()
        self.stage.position()
        self.jobs = []
        self.stage.mustRun = lambda **job: self.jobs.append(job)

        old_stage = lockModes.LockMode.z_stage_functionality
        old_qpd = lockModes.LockMode.qpd_state
        self.addCleanup(setattr, lockModes.LockMode, "z_stage_functionality", old_stage)
        self.addCleanup(setattr, lockModes.LockMode, "qpd_state", old_qpd)
        configuration = modules.get("focuslock.configuration")
        self.view = focusLock.FocusLockView(configuration=configuration, module_name="focuslock")
        self.control = lockControl.LockControl(configuration=configuration)
        self.control.setFunctionality("z_stage", self.stage)
        self.view.modeChanged.connect(self.control.handleModeChanged)
        self.view.lockStarted.connect(self.control.handleLockStarted)
        self.view.lockTarget.connect(self.control.handleLockTarget)
        self.view.setEnabled(True)
        self.control.working = True
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", "[[-1000,-100000],[1000,100000]]")
        settings.setv("calibrated_z.tolerance_um", 0.1)
        settings.setv("bracketed_z.samples_per_position", 3)
        settings.setv("locked.buffer_length", 3)
        self.view.newParameters(settings)
        self.view.start()
        self.view.ui.modeComboBox.setCurrentText("Bracketed Calibrated Z")
        self.mode = self.control.lock_mode
        self.assertIsInstance(self.mode, lockModes.BracketedCalibratedZLockMode)
        self.focus_z = 46.0
        self.sensitivity = 1.0
        self.ir_response = lambda z: 0.1 * self.sensitivity * (z - self.focus_z)
        self.fake.commands.clear()

    def tearDown(self):
        self.control.check_focus_timer.stop()
        self.stage.update_timer.stop()
        self.stage.restart_timer.stop()
        self.controller.stage_functionality.update_timer.stop()
        self.view.close()

    def sendReading(self, offset=None, *, good=True, has_frame=True, paired=True, timestamp=None):
        if offset is None:
            offset = self.ir_response(-0.1 * self.fake.z_units)
        if timestamp is None:
            timestamp = time.monotonic()
        self.mode.handleQPDUpdate({
            "is_good": good, "offset": offset, "sum": 50000.0,
            "two_spot_offset": offset if good and paired else None,
            "has_new_frame": has_frame, "sample_started_at": timestamp})

    def feed(self, count=8):
        for _ in range(count):
            self.sendReading()

    def arm(self):
        self.view.ui.lockButton.click()
        self.feed(10)
        self.assertTrue(self.mode.isGoodLock())
        self.assertFalse(self.jobs)

    def runJob(self):
        self.assertEqual(len(self.jobs), 1)
        self.runInPlace(self.stage, **self.jobs.pop(0))

    def moves(self):
        return [-0.1 * float(command.split("=")[1])
                for command in self.fake.commands if command.startswith("M Z=")]

    def settle(self, max_moves=12):
        self.feed()
        for _ in range(max_moves):
            if not self.jobs:
                break
            self.runJob()
            self.feed()
        self.assertFalse(self.jobs)
        self.assertTrue(self.mode.isGoodLock())
        self.assertFalse(self.stage.focus_move_failed)

    def test_accurate_calibration_reaches_focus_in_one_move(self):
        self.arm()
        self.focus_z = 48.0
        self.settle()
        self.assertEqual(self.moves(), [48.0])
        self.assertIsNone(self.mode.bracket)
        self.assertAlmostEqual(self.mode.learned_response, 1.0)

    def test_overshoot_brackets_root_and_learns_for_later_drift(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.feed()
        self.runJob()
        self.feed()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 48.0)
        self.assertIsNotNone(self.mode.bracket)
        self.assertEqual([point.z for point in self.mode.bracket], [46.0, 48.0])
        self.runJob()
        self.feed()
        self.assertTrue(self.mode.isGoodLock())
        self.assertEqual(self.moves(), [48.0, 47.0])
        self.assertIsNone(self.mode.bracket)
        self.assertAlmostEqual(self.mode.learned_response, 2.0)

        # The target height can move beyond the old absolute bracket.
        for i in range(1, 7):
            self.focus_z = 47.0 + 0.5 * i
            count = len(self.moves())
            self.settle()
            self.assertEqual(len(self.moves()), count + 1)
            self.assertAlmostEqual(self.stage.getCurrentPosition(), self.focus_z)
            self.assertIsNone(self.mode.bracket)
        self.assertAlmostEqual(self.mode.getLockTarget(), 0.0)

    def test_underestimated_move_uses_measured_response_without_a_bracket(self):
        self.sensitivity = 0.5
        self.arm()
        self.focus_z = 48.0
        self.settle()
        self.assertEqual(self.moves(), [47.0, 48.0])
        self.assertAlmostEqual(self.mode.learned_response, 0.5)

    def test_sensitivity_can_change_between_drift_episodes(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.settle()
        for i in range(1, 5):
            self.sensitivity -= 0.15
            self.focus_z += 1.0
            count = len(self.moves())
            self.settle()
            self.assertLessEqual(len(self.moves()) - count, 3)
            self.assertLessEqual(abs(self.stage.getCurrentPosition() - self.focus_z), 0.1)
            self.assertIsNone(self.mode.bracket)
        self.assertLess(abs(self.mode.learned_response - self.sensitivity), 0.2)

    def test_near_endpoint_secant_falls_back_to_bisection(self):
        self.arm()
        self.ir_response = lambda z: 0.1 * (z - 55.0) * (10.0 / 9.0 if z <= 55.0 else 0.5)
        self.feed()
        self.runJob()
        self.feed()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 56.0)
        self.assertEqual([point.z for point in self.mode.bracket], [46.0, 56.0])
        self.runJob()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 51.0)
        self.settle()
        self.assertLessEqual(abs(self.stage.getCurrentPosition() - 55.0), 0.11)

    def test_bracket_uses_actual_encoder_readback_instead_of_command(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.fake.z_move_error_units = -2.0
        self.feed()
        self.runJob()
        self.fake.z_move_error_units = 0.0
        self.feed()
        self.assertAlmostEqual(self.mode.bracket[1].z, 48.2)
        self.runJob()
        self.feed()
        self.assertTrue(self.mode.isGoodLock())
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 47.0)

    def test_quantized_encoder_can_lock_between_two_motor_steps(self):
        original = self.fake.commWithResp

        def quantized(command):
            reply = original(command)
            if command.startswith("M Z="):
                self.fake.z_units = round(self.fake.z_units)
            return reply

        self.patch(self.fake, "commWithResp", quantized)
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.05
        self.settle()
        self.assertLessEqual(abs(self.stage.getCurrentPosition() - self.focus_z), 0.1)
        self.assertIsNone(self.mode.bracket)

    def test_decreasing_ir_calibration_also_converges(self):
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", "[[-1000,100000],[1000,-100000]]")
        self.view.newParameters(settings)
        self.sensitivity = 2.0
        self.ir_response = lambda z: -0.1 * self.sensitivity * (z - self.focus_z)
        self.arm()
        self.focus_z = 47.0
        self.settle()
        self.assertEqual(self.moves(), [48.0, 47.0])
        self.assertAlmostEqual(self.mode.learned_response, 2.0)

    def test_xy_move_resets_bracket_and_discards_queued_correction(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.feed()
        self.runJob()
        self.feed()
        self.assertIsNotNone(self.mode.bracket)
        self.controller.stage_functionality.beginFeedbackMove()
        self.controller.stage_functionality.handleFeedbackMoveFinished({"x": 100.0, "y": 100.0})
        self.focus_z = 49.0
        self.runJob()  # The old refinement request is invalidated.
        self.assertEqual(self.moves(), [48.0])
        self.feed()
        self.assertIsNone(self.mode.bracket)
        self.settle()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 49.0)

    def test_drift_during_refinement_can_invalidate_the_bracket(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.feed()
        self.runJob()
        self.feed()
        self.assertIsNotNone(self.mode.bracket)
        self.focus_z = 50.0
        self.runJob()
        self.feed()
        self.assertIsNone(self.mode.bracket)
        self.assertFalse(self.mode.isGoodLock())
        self.settle()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 50.0)

    def test_encoder_pause_and_resume_preserve_only_relative_response(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.settle()
        self.controller.pauseEncoderPolling()
        self.focus_z = 48.0
        self.feed()
        self.assertFalse(self.jobs)
        self.assertFalse(self.mode.isGoodLock())
        self.controller.resumeEncoderPolling()
        self.stage.update_timer.stop()
        self.controller.stage_functionality.update_timer.stop()
        count = len(self.moves())
        self.settle()
        self.assertEqual(len(self.moves()), count + 1)
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 48.0)
        self.assertAlmostEqual(self.mode.learned_response, 2.0)

    def test_changed_lock_target_starts_a_new_refinement(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 47.0
        self.settle()
        self.view.ui.lockTargetSpinBox.setValue(100)
        self.assertIsNone(self.mode.learned_response)
        self.assertIsNone(self.mode.bracket)
        self.settle()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 47.5)
        self.assertAlmostEqual(self.mode.getLockTarget(), 0.1)

    def test_changed_encoder_position_requires_fresh_measurement(self):
        self.arm()
        self.focus_z = 47.0
        self.feed()
        self.fake.z_units = -465.0  # Movement outside HAL between the IR sample and command.
        self.runJob()
        self.assertFalse(self.moves())
        self.settle()
        self.assertEqual(self.moves(), [47.0])

    def test_old_history_is_not_used_for_interpolation(self):
        self.sensitivity = 2.0
        self.arm()
        self.mode.history_max_age_s = 0.001
        self.focus_z = 47.0
        self.feed()
        self.runJob()
        self.feed()
        self.assertIsNone(self.mode.bracket)
        self.assertIsNone(self.mode.local_response)

    def test_empty_polls_and_one_outlier_do_not_erase_good_lock(self):
        self.arm()
        for _ in range(5):
            self.sendReading(0.0, good=False, has_frame=False)
        self.assertTrue(self.mode.isGoodLock())
        self.sendReading(1.0)
        self.assertTrue(self.mode.isGoodLock())
        self.assertFalse(self.jobs)
        self.sendReading(0.0, good=False)
        self.assertFalse(self.mode.isGoodLock())

    def test_camera_gap_requires_fresh_lock_confirmation(self):
        self.arm()
        later = self.mode.last_frame_at + self.mode.sample_timeout_s + 0.1
        with mock.patch.object(lockModes.time, "monotonic", return_value=later):
            self.assertFalse(self.mode.isGoodLock())
            self.sendReading()
            self.assertFalse(self.mode.isGoodLock())
            self.assertFalse(self.jobs)

    def test_no_encoder_displacement_stops_repeated_corrections(self):
        self.arm()
        self.focus_z = 47.0
        self.fake.z_move_error_units = 10.0
        self.feed()
        self.runJob()
        self.feed(30)
        self.assertEqual(len(self.moves()), 1)
        self.assertFalse(self.jobs)
        self.assertFalse(self.mode.isGoodLock())
        self.assertIsNotNone(self.mode.stalled_sample)

    def test_absolute_and_relative_stage_limits(self):
        self.stage.parameters.setv("maximum", 47.0)
        self.stage.maximum = 47.0
        self.stage.calibrated_focus_maximum_step = 0.5
        self.arm()
        self.focus_z = 50.0
        self.feed()
        for _ in range(4):
            if not self.jobs:
                break
            self.runJob()
            self.feed()
        self.assertEqual(self.moves(), [46.5, 47.0])
        self.assertFalse(self.jobs)
        self.assertFalse(self.mode.isGoodLock())

    def test_dave_search_recovers_pair_and_refines_original_target(self):
        self.sensitivity = 2.0
        self.arm()
        self.focus_z = 48.0
        self.sendReading(0.0, good=False)
        request = tcpMessage.TCPMessage(message_type="Check Focus Lock", message_data={
            "num_focus_checks": 1, "focus_scan": True, "scan_range": 2.0, "scan_step": 1.0})
        message = halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})
        message.incRefCount()
        self.assertTrue(self.control.handleTCPMessage(message))
        message.decRefCount()
        self.control.handleCheckFocusLock()
        self.assertIsNotNone(self.mode.focus_sweep)
        self.runJob()  # Read pre-search Z.
        for z in (44.0, 45.0, 46.0, 47.0):
            self.runJob()
            self.assertAlmostEqual(self.stage.getCurrentPosition(), z)
            self.sendReading(good=(z == 47.0))
        self.assertIsNone(self.mode.focus_sweep)
        self.assertIsNone(request.getResponse("focus_status"))
        self.settle()
        self.control.handleCheckFocusLock()
        self.assertTrue(request.getResponse("focus_status"))
        self.assertEqual(message.getRefCount(), 0)
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 48.0)
        self.assertAlmostEqual(self.mode.getLockTarget(), 0.0)
