"""Motorized focus lock and encoder handoff without a microscope."""

from pathlib import Path
from dataclasses import replace
import math
import time
import unittest
from unittest import mock

from PyQt5 import QtCore, QtWidgets

from storm_control.hal4000.film import filmSettings
from storm_control.hal4000.focusLock import focusLock, lockControl, lockModes
from storm_control.hal4000.halLib import halMessage
from storm_control.sc_hardware.appliedScientificInstrumentation import tiger, tigerModule
from storm_control.sc_hardware.appliedScientificInstrumentation.tigerEncoderScan import EncoderScanError
from storm_control.sc_library import parameters, tcpMessage
from storm_control.test.test_tiger_encoder_scan import FakeTiger


class FocusTiger(FakeTiger, tiger.Tiger):
    def __init__(self):
        super().__init__()
        self.z_units = -460.0
        self.unit_to_um = 0.1
        self.um_to_unit = 10.0
        self.z_busy = False
        self.xy_busy = False
        self.xy_units = {"X": 0.0, "Y": 0.0}
        self.xy_move_error_units = 0.0
        self.z_move_error_units = 0.0

    def commWithResp(self, command):
        reply = super().commWithResp(command)
        if reply.startswith(":N"):
            return reply
        if command == "RS Z?":
            return ":A B" if self.z_busy else ":A N"
        if command in ("RS X?", "RS Y?"):
            return ":A B" if self.xy_busy else ":A N"
        if command in ("W X", "W Y"):
            return ":A " + str(self.xy_units[command[-1]])
        if command == "W X Y":
            return ":A {} {}".format(self.xy_units["X"], self.xy_units["Y"])
        if command.startswith("M X="):
            if self.scan_state != "I" or self.xy_busy:
                raise AssertionError("XY move interrupted active motion")
            for token in command.split()[1:]:
                axis, val = token.split("=")
                self.xy_units[axis] = float(val) + self.xy_move_error_units
        if command.startswith("M Z="):
            if self.scan_state != "I" or self.z_busy:
                raise AssertionError("Z correction interrupted a move")
            self.z_units = float(command.split("=")[1]) + self.z_move_error_units
        if command == "2SCAN":
            self.z_units += 150.0
        return reply


class MotorizedFocusLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.fake = FocusTiger()
        self.patch(halMessage, "valid_messages", {})
        halMessage.initializeMessages()
        for name in ("new parameters", "current parameters", "start camera", "stop camera"):
            halMessage.addMessage(name)
        self.real_run_hardware_task = tigerModule.hardwareModule.runHardwareTask
        self.patch(tigerModule.hardwareModule, "runHardwareTask",
                   lambda module, message, task: task())
        self.parameters_dir = Path(__file__).resolve().parents[2] / "Paramaters"
        modules = parameters.config(self.parameters_dir / "Bogdan" / "Hal_paramaters4camWithIR.xml").get("modules")
        with mock.patch.object(tigerModule.tiger, "Tiger", return_value=self.fake), mock.patch.object(
                tigerModule.hardwareModule.BufferedFunctionality, "mustRun", new=self.runInPlace):
            self.controller = tigerModule.TigerController(
                module_name="tiger_controller", module_params=modules.get("tiger_controller"))
        self.stage = self.controller.functionalities[modules.get("focuslock.configuration.z_stage")]
        self.stage.update_timer.stop()
        self.controller.stage_functionality.update_timer.stop()
        self.corrections = []
        self.stage.mustRun = lambda **job: self.corrections.append(job)
        self.old_qpd_state = lockModes.LockMode.qpd_state
        self.old_stage = lockModes.LockMode.z_stage_functionality
        configuration = modules.get("focuslock.configuration")
        self.view = focusLock.FocusLockView(configuration=configuration, module_name="focuslock")
        self.control = lockControl.LockControl(configuration=configuration)
        self.control.setFunctionality("z_stage", self.stage)
        self.view.modeChanged.connect(self.control.handleModeChanged)
        self.view.lockStarted.connect(self.control.handleLockStarted)
        self.view.lockTarget.connect(self.control.handleLockTarget)
        self.view.setEnabled(True)
        self.control.working = True
        self.fake.commands.clear()
        self.view.start()
        self.view.ui.modeComboBox.setCurrentText("Always On")
        self.mode = self.control.lock_mode

    def tearDown(self):
        self.controller.encoder_return_timer.stop()
        self.stage.update_timer.stop()
        self.stage.restart_timer.stop()
        self.controller.stage_functionality.update_timer.stop()
        self.control.check_focus_timer.stop()
        self.view.close()
        lockModes.LockMode.qpd_state = self.old_qpd_state
        lockModes.LockMode.z_stage_functionality = self.old_stage

    def patch(self, owner, name, value):
        patcher = mock.patch.object(owner, name, new=value)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def runInPlace(fn, task, args=(), ret_signal=None):
        fn.run(task, args, ret_signal)

    def runCorrection(self):
        self.runInPlace(self.stage, **self.corrections.pop(0))

    def sendReading(self, offset, good=True, sample_started_at=None, paired=True, has_frame=True):
        if sample_started_at is None:
            sample_started_at = time.monotonic()
        self.mode.handleQPDUpdate({"is_good": good, "offset": offset, "sum": 50000.0,
                                   "sample_started_at": sample_started_at, "has_new_frame": has_frame,
                                   "two_spot_offset": offset if good and paired else None})

    def selectCalibratedZ(self, points):
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", points)
        self.view.newParameters(settings)
        self.view.ui.modeComboBox.setCurrentText("Calibrated Z")
        self.mode = self.control.lock_mode

    def enableEncoderScan(self):
        preset = parameters.parameters(self.parameters_dir / "Bogdan" / "4cam_slaves_main.xml", recurse=True)
        self.controller.processEncoderMessage(halMessage.HalMessage(
            m_type="new parameters", data={"parameters": preset}))
        self.fake.commands.clear()

    def startFilm(self, **kwds):
        self.settings = filmSettings.FilmSettings(reuse_encoder_scan=True, **kwds)
        self.controller.startFilm(halMessage.HalMessage(
            m_type="start film", data={"film settings": self.settings}))

    def cameraMessage(self, start):
        self.controller.processEncoderMessage(halMessage.HalMessage(
            m_type="start camera" if start else "stop camera", data={"master": True}))

    def stopFilm(self):
        self.controller.stopFilm(halMessage.HalMessage(
            m_type="stop film", data={"film settings": self.settings}))

    def checkFocus(self, **settings):
        data = {"num_focus_checks": 1, "focus_scan": True, "scan_range": 2.0, "scan_step": 1.0}
        data.update(settings)
        request = tcpMessage.TCPMessage(message_type="Check Focus Lock", message_data=data)
        message = halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})
        message.incRefCount()
        self.assertTrue(self.control.handleTCPMessage(message))
        message.decRefCount()
        return request, message

    def armForFocusSearch(self):
        self.selectCalibratedZ("[[42, -400], [46, 0], [50, 400]]")
        settings = self.view.getParameters().copy()
        settings.setv("scan.offset_threshold", 150.0)
        self.view.newParameters(settings)
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        self.sendReading(0.0, good=False)

    def test_always_on_latches_valid_ir_and_unlocks_in_place(self):
        self.assertEqual(self.mode.getName(), "Always On")
        self.assertFalse(self.mode.amLocked())
        self.view.ui.lockButton.click()
        self.sendReading(0.8, good=False)
        self.assertTrue(self.mode.capture_target)
        self.sendReading(0.2)
        self.assertEqual(self.mode.getLockTarget(), 0.2)
        self.mode.startFilm()
        self.mode.stopFilm()
        self.assertTrue(self.mode.amLocked())
        self.view.ui.lockButton.click()
        self.assertFalse(self.stage.focus_lock_active)
        self.assertEqual(self.corrections, [])
        self.assertEqual(self.fake.commands, [])

    def test_corrections_use_idle_encoder_position_and_respect_step_limits(self):
        self.stage.setFocusLockActive(True)
        self.stage.correctFocus(0.04)
        self.assertEqual(len(self.corrections), 0)
        self.stage.correctFocus(3.0)
        self.stage.correctFocus(-1.0)
        self.assertEqual(len(self.corrections), 1)
        self.runCorrection()
        self.assertIn("M Z=-480.00", self.fake.commands)
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 48.0)
        self.fake.z_busy = True
        self.fake.commands.clear()
        self.stage.correctFocus(-0.2)
        self.runCorrection()
        self.assertEqual(self.fake.commands, ["RS Z?"])

    def test_encoder_scan_holds_corrections_and_returns_to_armed_z(self):
        self.enableEncoderScan()
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        self.sendReading(0.5)
        self.assertEqual(len(self.corrections), 1)
        self.startFilm()
        self.cameraMessage(start=True)
        self.runCorrection()
        self.sendReading(0.6)
        self.assertEqual(self.corrections, [])
        self.assertFalse(any(command.startswith("M Z=") for command in self.fake.commands))
        self.cameraMessage(start=False)
        self.assertFalse(any(command.startswith("M Z=") for command in self.fake.commands))
        self.assertTrue(self.stage.focusIsSuspended())
        self.stopFilm()
        self.assertLess(self.fake.commands.index("2SCAN X=80"), self.fake.commands.index("M Z=-460.00"))
        self.assertLess(self.fake.commands.index("S Z=0.012000"), self.fake.commands.index("2SCAN"))
        self.assertLess(self.fake.commands.index("2SCAN X=80"), self.fake.commands.index("S Z=1.000000"))
        self.assertLess(self.fake.commands.index("S Z=1.000000"), self.fake.commands.index("M Z=-460.00"))
        self.assertEqual(self.fake.speed, 1.0)
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertEqual(self.mode.getLockTarget(), 0.2)
        self.assertIsNotNone(self.controller.encoder_scan.prepared_settings)
        self.sendReading(0.5)
        self.runCorrection()
        self.assertLess(self.stage.getCurrentPosition(), 46.0)
        self.assertIsNone(self.controller.encoder_scan.prepared_settings)

    def enableCombinedReturn(self):
        self.enableEncoderScan()
        scan = self.controller.encoder_scan
        scan.apply_settings(replace(scan.settings, combine_focus_return_with_xy=True))
        self.controller.stage_functionality.move_feedback = True
        self.view.ui.lockButton.click()
        self.sendReading(0.2)

    def deferReturn(self):
        self.enableCombinedReturn()
        self.startFilm(tcp_request=True, followed_by_xy_move=True)
        self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.stopFilm()
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.assertFalse(self.controller.encoder_scan_for_film)
        self.assertTrue(self.stage.focusIsSuspended())
        self.assertTrue(self.controller.encoder_return_timer.isActive())
        self.assertEqual(self.fake.speed, 1.0)
        self.assertFalse(any(c.startswith("M Z=") for c in self.fake.commands))

    def moveStage(self, z=math.nan, **extra):
        data = {"stage_x": 100.0, "stage_y": 200.0, "stage_z": z}
        data.update(extra)
        request = tcpMessage.TCPMessage(message_type="Move Stage", message_data=data)
        self.controller.tcpMessage(halMessage.HalMessage(
            m_type="tcp message", data={"tcp message": request}))
        return request

    def test_deferred_return_uses_saved_focus_and_overlaps_xyz(self):
        self.deferReturn()
        sample = time.monotonic()
        self.sendReading(0.5)
        self.assertFalse(self.corrections)
        self.fake.commands.clear()
        reply = self.moveStage()
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        ix = self.fake.commands.index("M X=1000.0 Y=2000.0")
        iz = self.fake.commands.index("M Z=-460.00")
        # Accept Z before commanding XY, with both moves launched before
        # waiting for the first completion poll.
        self.assertEqual(ix, iz+1)
        self.assertEqual(self.fake.commands[ix+1], "RS X?")
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertFalse(self.controller.encoder_focus_return_pending)
        self.assertFalse(self.stage.focusIsSuspended())
        self.assertFalse(self.stage.feedback_move_active)
        self.assertFalse(self.controller.stage_functionality.encoder_motion_reserved)
        self.assertFalse(self.controller.encoder_return_timer.isActive())
        self.assertIsNone(self.controller.encoder_scan.prepared_settings)
        self.sendReading(0.5, sample_started_at=sample)
        self.assertFalse(self.corrections)

    def test_busy_z_after_forced_scan_stop_defers_idle_check_to_xyz(self):
        self.enableCombinedReturn()
        self.startFilm(tcp_request=True, followed_by_xy_move=True)
        self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.assertIn("2SCAN X=80", self.fake.commands)
        speed_index = self.fake.commands.index("S Z=1.000000")
        self.assertLess(self.fake.commands.index("2SCAN X=80"), speed_index)

        # Finish the movie while the axis is busy: neither status queries
        # nor an actual position readback belong in movie shutdown.
        self.fake.z_busy = True
        self.stopFilm()
        stop_commands = self.fake.commands[speed_index+1:]
        self.assertNotIn("RS Z?", stop_commands)
        self.assertNotIn("W Z", stop_commands)
        self.assertFalse(any(c.startswith("M ") for c in stop_commands))
        self.assertTrue(self.fake.z_busy)
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.assertTrue(self.stage.focusIsSuspended())
        self.assertTrue(self.controller.encoder_return_timer.isActive())

        # Simulate two busy status replies in the next move's worker.
        self.fake.commands.clear()
        original_comm = self.fake.commWithResp
        busy = iter([True, True, False])

        def settling_z(command):
            if command == "RS Z?":
                self.fake.z_busy = next(busy, False)
            if command == "W Z":
                self.assertFalse(self.fake.z_busy, "Position read while Z is busy")
            return original_comm(command)

        with mock.patch.object(self.fake, "commWithResp", side_effect=settling_z):
            reply = self.moveStage()
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual([c for c in self.fake.commands if c.startswith("M Z=")],
                         ["M Z=-460.00"])
        iz = self.fake.commands.index("M Z=-460.00")
        self.assertEqual(self.fake.commands[:iz],
                         ["RS Z?", "RS Z?", "RS Z?", "RS X?", "RS Y?", "W Z"])
        self.assertEqual(self.fake.commands[iz+1], "M X=1000.0 Y=2000.0")
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertFalse(self.controller.encoder_focus_return_pending)
        self.assertFalse(self.stage.focusIsSuspended())

    def test_z_idle_timeout_does_not_command_a_return(self):
        self.deferReturn()
        self.fake.z_busy = True
        self.fake.commands.clear()
        clock = mock.Mock()
        clock.monotonic.side_effect = [0.0, 5.0]
        wait_idle = self.controller.waitForEncoderZIdle

        def expire_wait():
            with mock.patch.object(tigerModule, "time", clock):
                wait_idle()

        with mock.patch.object(self.controller, "waitForEncoderZIdle", side_effect=expire_wait):
            reply = self.moveStage()
        self.assertTrue(reply.hasError())
        self.assertIn("did not become idle", reply.getErrorMessage())
        self.assertEqual(self.fake.speed, 1.0)
        self.assertNotIn("W Z", self.fake.commands)
        self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.assertEqual(self.controller.encoder_focus_z, -46.0)
        self.assertTrue(self.stage.focusIsSuspended())
        self.assertFalse(self.controller.encoder_return_timer.isActive())

    def test_deferred_readback_outside_z_limits_blocks_both_moves(self):
        self.deferReturn()
        self.fake.commands.clear()
        self.fake.z_units = -(self.stage.maximum + 1.0) / self.fake.unit_to_um
        reply = self.moveStage()
        self.assertTrue(reply.hasError())
        self.assertIn("outside HAL Z limits", reply.getErrorMessage())
        self.assertIn("W Z", self.fake.commands)
        self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.assertTrue(self.stage.focusIsSuspended())

    def test_rejected_z_move_does_not_start_xy(self):
        self.deferReturn()
        self.fake.commands.clear()
        self.fake.fail_prefix = "M Z="
        reply = self.moveStage()
        self.assertTrue(reply.hasError())
        self.assertFalse(any(c.startswith("M X=") for c in self.fake.commands))
        self.assertTrue(self.stage.focusIsSuspended())

    def test_real_worker_completes_feedback_before_tcp_ack(self):
        self.deferReturn()
        request = tcpMessage.TCPMessage(message_type="Move Stage",
            message_data={"stage_x": 100.0, "stage_y": 200.0, "stage_z": math.nan})
        message = halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})
        message.source = mock.Mock(module_name="tcp_control")
        observed = []
        loop = QtCore.QEventLoop()
        def on_processed(message):
            observed.append((request.hasError(), self.stage.focusIsSuspended(),
                             self.stage.feedback_move_active,
                             self.controller.stage_functionality.am_moving))
            loop.quit()
        message.processed.connect(on_processed)
        message.incRefCount()  # Simulate the module dispatch reference.
        with mock.patch.object(tigerModule.hardwareModule, "runHardwareTask",
                               self.real_run_hardware_task):
            self.controller.tcpMessage(message)
            message.decRefCount()
            timeout = QtCore.QTimer()
            timeout.setSingleShot(True)
            timeout.timeout.connect(loop.quit)
            timeout.start(3000)
            if not observed:
                loop.exec_()
            timeout.stop()
        self.assertEqual(observed, [(False, False, False, False)])
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)

    def test_disconnect_while_waiting_triggers_standalone_return(self):
        self.deferReturn()
        self.fake.commands.clear()
        self.controller.newMessage.connect(self.controller.processEncoderMessage)
        message = halMessage.HalMessage(
            m_type="configuration", data={"properties": {"connected": False}})
        message.source = mock.Mock(module_name="tcp_control")
        self.controller.processEncoderMessage(message)
        self.assertIn("M Z=-460.00", self.fake.commands)
        self.assertFalse(self.stage.focusIsSuspended())

    def test_opt_out_preserves_normal_return_for_a_dave_move(self):
        self.enableEncoderScan()
        self.controller.stage_functionality.move_feedback = True
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        self.startFilm(tcp_request=True, followed_by_xy_move=True)
        self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.stopFilm()
        self.assertFalse(self.controller.encoder_focus_return_pending)
        self.assertIn("M Z=-460.00", self.fake.commands)

    def test_z_settles_during_xy_without_an_additional_dwell(self):
        # Simulate Z stopping at 40 ms, XY stopping at 250 ms.
        class Clock:
            now = 0.0
            def monotonic(self):
                return self.now
            def sleep(self, delay):
                self.now += delay
        clock = Clock()
        def busy(axis):
            return clock.now < (0.04 if axis == "Z" else 0.25)
        with mock.patch.object(tiger, "time", clock), mock.patch.object(
                self.fake, "axisIsBusy", side_effect=busy):
            self.fake.moveXYZAndWait(100.0, 200.0, -46.0, z_first=True,
                                     z_settle_time=0.080)
        self.assertGreaterEqual(clock.now, 0.25)
        self.assertLess(clock.now, 0.29)  # not XY time + an extra 80 ms

    def test_no_hint_or_manual_movie_returns_immediately_even_with_opt_in(self):
        self.enableCombinedReturn()
        for tcp_request, hint in ((False, True), (True, False)):
            with self.subTest(tcp_request=tcp_request, hint=hint):
                self.fake.commands.clear()
                self.startFilm(tcp_request=tcp_request, followed_by_xy_move=hint)
                self.cameraMessage(start=True)
                self.cameraMessage(start=False)
                self.stopFilm()
                self.assertFalse(self.controller.encoder_focus_return_pending)
                self.assertFalse(self.stage.focusIsSuspended())
                self.assertIn("M Z=-460.00", self.fake.commands)
                self.assertEqual(self.fake.speed, 1.0)

    def test_timeout_returns_z_at_current_xy(self):
        self.deferReturn()
        self.fake.commands.clear()
        self.controller.newMessage.connect(self.controller.processEncoderMessage)
        self.fake.z_busy = True
        busy = iter([True, True, False])
        original_comm = self.fake.commWithResp

        def settling_z(command):
            if command == "RS Z?":
                self.fake.z_busy = next(busy, False)
            return original_comm(command)

        with mock.patch.object(self.fake, "commWithResp", side_effect=settling_z):
            self.controller.encoder_return_timer.timeout.emit()
        self.assertIn("M Z=-460.00", self.fake.commands)
        iz = self.fake.commands.index("M Z=-460.00")
        self.assertEqual(self.fake.commands[:iz],
                         ["RS Z?", "RS Z?", "RS Z?", "RS X?", "RS Y?", "W Z"])
        self.assertFalse(any(c.startswith("M X=") for c in self.fake.commands))
        self.assertFalse(self.controller.encoder_focus_return_pending)
        self.assertFalse(self.stage.focusIsSuspended())
        self.assertFalse(self.controller.encoder_return_timer.isActive())

    def test_pending_return_resolved_before_new_movie(self):
        self.deferReturn()
        self.fake.commands.clear()
        self.startFilm()
        self.assertIn("M Z=-460.00", self.fake.commands)
        self.assertFalse(self.controller.encoder_focus_return_pending)
        self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.stopFilm()
        self.assertFalse(self.stage.focusIsSuspended())

    def test_explicit_next_z_overrides_saved_focus(self):
        self.deferReturn()
        self.fake.commands.clear()
        reply = self.moveStage(z=45.0)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertIn("M Z=-450.00", self.fake.commands)
        self.assertNotIn("M Z=-460.00", self.fake.commands)
        self.assertEqual(self.stage.getCurrentPosition(), 45.0)
        self.assertFalse(self.controller.encoder_focus_return_pending)

    def test_minus_one_is_a_real_z_target_and_nan_keeps_z(self):
        # NaN, not -1, means "leave Z unchanged".
        self.fake.commands.clear()
        reply = self.moveStage(z=-1.0)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertIn("M Z=10.00", self.fake.commands)  # -1 um in Tiger units
        self.fake.commands.clear()
        reply = self.moveStage(z=math.nan)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual([c for c in self.fake.commands if c.startswith("M ")],
                         ["M X=1000.0 Y=2000.0"])
        self.fake.commands.clear()
        reply = self.moveStage(z=math.inf)
        self.assertTrue(reply.hasError())
        self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))

    def watchLockTarget(self):
        """Record lock target, suspension and motion so far at each request."""
        seen = []
        def record(target):
            seen.append(dict(target=target, suspended=self.stage.focusIsSuspended(),
                             moves=[c for c in self.fake.commands if c.startswith("M ")]))
        self.stage.lockTargetRequested.connect(record)
        self.addCleanup(self.stage.lockTargetRequested.disconnect, record)
        return seen

    def test_deferred_return_goes_to_new_xyz_and_lock_target(self):
        # x,y,z,offset: skip the return to the pre-scan focus, move XYZ
        # straight to the new field and relock on the new target.
        self.deferReturn()
        self.assertEqual(self.mode.getLockTarget(), 0.2)
        seen = self.watchLockTarget()
        self.fake.commands.clear()
        reply = self.moveStage(z=45.0, lock_target=0.35)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual(seen, [dict(target=0.35, suspended=True, moves=[])])
        moves = [c for c in self.fake.commands if c.startswith("M ")]
        self.assertEqual(moves, ["M Z=-450.00", "M X=1000.0 Y=2000.0"])
        self.assertNotIn("M Z=-460.00", self.fake.commands)
        self.assertEqual(self.mode.getLockTarget(), 0.35)
        self.assertTrue(self.mode.amLocked())
        self.assertFalse(self.mode.capture_target)
        self.assertFalse(self.controller.encoder_focus_return_pending)
        self.assertFalse(self.stage.focusIsSuspended())
        # The lock now holds the new target: a reading at the old offset
        # asks for a correction.
        self.sendReading(0.2)
        self.sendReading(0.2)
        self.assertTrue(self.corrections)

    def test_deferred_return_with_z_only_keeps_lock_target(self):
        # x,y,z: move straight to the new Z, lock target unchanged.
        self.deferReturn()
        seen = self.watchLockTarget()
        self.fake.commands.clear()
        reply = self.moveStage(z=45.0)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual(seen, [])
        self.assertIn("M Z=-450.00", self.fake.commands)
        self.assertNotIn("M Z=-460.00", self.fake.commands)
        self.assertEqual(self.mode.getLockTarget(), 0.2)
        self.assertTrue(self.mode.amLocked())

    def test_deferred_return_xy_only_with_lock_target_uses_saved_focus(self):
        # x,y,nan,offset: saved focus Z as before, plus the new target.
        self.deferReturn()
        seen = self.watchLockTarget()
        self.fake.commands.clear()
        reply = self.moveStage(lock_target=-0.1)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual([s["target"] for s in seen], [-0.1])
        self.assertTrue(seen[0]["suspended"])
        self.assertIn("M Z=-460.00", self.fake.commands)
        self.assertEqual(self.mode.getLockTarget(), -0.1)

    def test_lock_target_with_plain_xy_move_is_applied_while_suspended(self):
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        # Without XY feedback a plain XY move would take the old fire-and-
        # forget path; a lock target forces the verified, suspended move.
        self.controller.stage_functionality.move_feedback = False
        seen = self.watchLockTarget()
        self.fake.commands.clear()
        reply = self.moveStage(lock_target=0.5)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual(seen, [dict(target=0.5, suspended=True, moves=[])])
        self.assertIn("M X=1000.0 Y=2000.0", self.fake.commands)
        self.assertEqual(self.mode.getLockTarget(), 0.5)
        self.assertFalse(self.stage.focusIsSuspended())

    def test_nan_or_bad_lock_target(self):
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        seen = self.watchLockTarget()
        reply = self.moveStage(lock_target=math.nan)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual(seen, [])
        for bad in (math.inf, "abc"):
            self.fake.commands.clear()
            reply = self.moveStage(z=45.0, lock_target=bad)
            self.assertTrue(reply.hasError())
            self.assertIn("lock_target", reply.getErrorMessage())
            self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))
        self.assertEqual(seen, [])
        self.assertEqual(self.mode.getLockTarget(), 0.2)

    def test_lock_target_survives_calibrated_mode_retarget(self):
        self.selectCalibratedZ("[[42, -400], [46, 0], [50, 400]]")
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        reply = self.moveStage(z=45.0, lock_target=0.3)
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        self.assertEqual(self.mode.getLockTarget(), 0.3)
        self.assertTrue(self.mode.amLocked())

    def loadXYPreset(self, velocity=None):
        """Send 'new parameters' as HAL does when a parameters file is loaded."""
        import os, tempfile
        xy = ("" if velocity is None else
              "<xy_stage><velocity type=\"float\">{}</velocity></xy_stage>".format(velocity))
        text = ("<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><settings>"
                "<tiger_controller><encoder_scan><enabled type=\"boolean\">False</enabled>"
                "</encoder_scan>" + xy + "</tiger_controller></settings>")
        with tempfile.TemporaryDirectory() as directory:
            name = os.path.join(directory, "preset.xml")
            with open(name, "w") as handle:
                handle.write(text)
            preset = parameters.parameters(name, recurse=True)
        message = halMessage.HalMessage(m_type="new parameters", data={"parameters": preset})
        self.fake.commands.clear()
        self.controller.processEncoderMessage(message)
        return message

    def responseParameters(self, message, key):
        return [r.getData()[key] for r in message.getResponses() if key in r.getData()]

    def test_xy_velocity_is_a_hal_parameter(self):
        sent = []
        self.controller.sendMessage = sent.append
        self.controller.processEncoderMessage(halMessage.HalMessage(m_type="configure1"))
        initial = [m.getData()["parameters"] for m in sent if m.isType("initial parameters")]
        self.assertEqual(initial[0].get("xy_stage.velocity"), 5.0)

    def test_parameters_file_sets_xy_velocity(self):
        message = self.loadXYPreset(2.0)
        self.assertIn("S X=2.00 Y=2.00", self.fake.commands)
        self.assertEqual(self.responseParameters(message, "old parameters")[0].get("xy_stage.velocity"), 5.0)
        self.assertEqual(self.responseParameters(message, "new parameters")[0].get("xy_stage.velocity"), 2.0)
        self.assertEqual(self.controller.stage_functionality.max_velocity, 2000.0)
        self.assertEqual(self.controller.encoder_parameters.get("xy_stage.velocity"), 2.0)

    def test_parameters_file_without_xy_velocity_restores_configured_speed(self):
        self.loadXYPreset(2.0)
        message = self.loadXYPreset(None)
        self.assertIn("S X=5.00 Y=5.00", self.fake.commands)
        self.assertEqual(self.responseParameters(message, "new parameters")[0].get("xy_stage.velocity"), 5.0)

    def test_bad_xy_velocity_is_refused_without_changing_speed(self):
        for bad in ("0.0", "100.0", "nan"):
            with self.assertRaises(Exception):
                self.loadXYPreset(bad)
            self.assertFalse(any(c.startswith("S X=") for c in self.fake.commands), bad)
        self.assertEqual(self.controller.stage_functionality.velocity, 5.0)

    def test_xy_velocity_cannot_change_during_film(self):
        self.controller.encoder_scan_for_film = True
        with self.assertRaises(EncoderScanError):
            self.loadXYPreset(2.0)
        self.assertFalse(any(c.startswith("S X=") for c in self.fake.commands))

    def test_xy_velocity_change_resolves_pending_return_first(self):
        self.deferReturn()
        self.loadXYPreset(3.0)
        self.assertFalse(self.controller.encoder_focus_return_pending)
        commands = self.fake.commands
        self.assertLess(commands.index("M Z=-460.00"), commands.index("S X=3.00 Y=3.00"))

    def test_combined_return_warns_about_in_bounds_z_error(self):
        self.deferReturn()
        self.fake.z_move_error_units = 6.0
        with mock.patch.object(tigerModule.logger, "warning") as warning:
            reply = self.moveStage()
        self.assertFalse(reply.hasError(), reply.getErrorMessage())
        warning.assert_called_once()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 45.4)
        self.assertFalse(self.stage.focusIsSuspended())

    def test_combined_return_does_not_relax_xy_verification(self):
        self.deferReturn()
        self.fake.xy_move_error_units = 10.0
        reply = self.moveStage()
        self.assertTrue(reply.hasError())
        self.assertIn("tolerance on X", reply.getErrorMessage())
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.assertTrue(self.stage.focusIsSuspended())

    def test_busy_xy_axis_blocks_combined_move_and_preserves_pending_target(self):
        self.deferReturn()
        self.fake.xy_busy = True
        self.fake.commands.clear()
        reply = self.moveStage()
        self.assertTrue(reply.hasError())
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.assertTrue(self.stage.focusIsSuspended())
        self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))
        self.fake.xy_busy = False
        self.controller.finishDeferredFocusReturn()
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertFalse(self.stage.focusIsSuspended())

    def test_failed_scan_preparation_does_not_command_a_return(self):
        self.enableEncoderScan()
        self.view.ui.lockButton.click()
        self.startFilm()
        self.fake.fail_prefix = "2SCANR "
        with self.assertRaises(EncoderScanError):
            self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.stopFilm()
        self.assertFalse(any(command.startswith("M Z=") for command in self.fake.commands))
        self.assertFalse(self.stage.encoder_scan_active)

    def test_return_failure_keeps_lock_suspended_until_a_successful_return(self):
        self.enableEncoderScan()
        self.view.ui.lockButton.click()
        self.startFilm()
        self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.fake.fail_prefix = "M Z="
        with self.assertRaises(tiger.TigerMoveError):
            self.stopFilm()
        self.assertTrue(self.stage.focusIsSuspended())
        self.fake.fail_prefix = None
        self.stopFilm()
        self.assertFalse(self.stage.focusIsSuspended())

    def test_encoder_return_warns_only_above_configured_tolerance(self):
        self.assertEqual(self.stage.encoder_return_tolerance_um, 0.5)
        self.enableEncoderScan()
        self.view.ui.lockButton.click()

        cases = [(0.5, -1.0, False), (0.1, -1.0, False), (0.5, -6.0, True), (0.25, -3.0, True)]
        for tolerance, error_units, expect_warning in cases:
            with self.subTest(tolerance=tolerance, error_units=error_units):
                self.stage.encoder_return_tolerance_um = tolerance
                self.fake.z_units = -75.0
                self.startFilm()
                self.cameraMessage(start=True)
                self.cameraMessage(start=False)
                self.fake.z_move_error_units = error_units
                with mock.patch.object(tigerModule.logger, "warning") as warning:
                    self.stopFilm()

                self.assertEqual(warning.called, expect_warning)
                self.assertAlmostEqual(self.stage.getCurrentPosition(), 7.5 - 0.1 * error_units)
                self.assertIsNone(self.controller.encoder_focus_z)
                self.assertFalse(self.controller.encoder_scan_for_film)
                self.assertFalse(self.stage.focusIsSuspended())
                self.assertEqual(self.controller.encoder_scan.prepared_settings is None, expect_warning)

    def test_encoder_return_outside_z_limits_keeps_focus_suspended(self):
        self.enableEncoderScan()
        self.view.ui.lockButton.click()
        self.fake.z_units = -2498.0
        self.startFilm()
        self.cameraMessage(start=True)
        self.cameraMessage(start=False)
        self.fake.z_move_error_units = -4.0

        with self.assertRaisesRegex(tiger.TigerMoveError, "outside HAL Z limits"):
            self.stopFilm()
        self.assertTrue(self.stage.focusIsSuspended())
        self.assertIsNotNone(self.controller.encoder_focus_z)

    def test_scripted_z_move_discards_an_earlier_focus_sample(self):
        self.stage.setFocusLockActive(True)
        self.stage.correctFocus(0.15)
        self.stage.beginFeedbackMove()
        self.stage.handleFeedbackMoveFinished(-48.0)
        self.runCorrection()
        self.assertEqual(self.stage.getCurrentPosition(), 48.0)
        self.assertEqual(self.fake.commands, [])

    def test_motorized_mode_does_not_turn_find_sum_into_a_z_sweep(self):
        self.sendReading(0.0, good=False)
        request = tcpMessage.TCPMessage(message_type="Find Sum", message_data={"min_sum": 60000.0})
        self.assertTrue(self.control.handleTCPMessage(
            halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})))
        self.assertFalse(request.getResponse("focus_status"))
        self.assertEqual(self.corrections, [])

    def test_non_encoder_movie_keeps_z_motor_on(self):
        with mock.patch.object(tigerModule.hardwareModule.BufferedFunctionality, "mustRun", new=self.runInPlace):
            self.startFilm()
            self.assertIn("MC X- Y- Z+", self.fake.commands)
            self.stopFilm()
            self.assertIn("MC X+ Y+ Z+", self.fake.commands)

    def test_calibrated_z_requires_valid_calibration(self):
        self.assertEqual(self.mode.getName(), "Always On")
        for points in ("", "[[0, 100], [1, 100]]", "[[0, 100], [0, 400]]", "[[0, 100]]"):
            with self.subTest(points=points):
                self.selectCalibratedZ(points)
                self.assertFalse(self.view.ui.lockButton.isEnabled())
                self.assertTrue(self.view.ui.lockButton.toolTip())
        self.selectCalibratedZ("[[0, 100], [1, 400]]")
        self.assertTrue(self.view.ui.lockButton.isEnabled())
        self.view.ui.lockButton.click()
        self.assertTrue(self.stage.focus_lock_active)
        self.selectCalibratedZ("")
        self.assertFalse(self.stage.focus_lock_active)
        self.assertFalse(self.view.amLocked())

    def test_calibrated_z_returns_to_target_in_one_move_and_rejects_old_readings(self):
        self.selectCalibratedZ("[[48, -200], [44, 900], [46, 200]]")
        self.view.ui.lockButton.click()
        for _ in range(4):
            self.sendReading(0.2)
        self.assertTrue(self.mode.isGoodLock())

        old_sample = time.monotonic()
        self.stage.beginFeedbackMove()
        self.fake.z_units = -475.0
        self.stage.handleFeedbackMoveFinished(-47.5)
        self.assertFalse(self.mode.isGoodLock())
        self.sendReading(-0.1, sample_started_at=old_sample)
        self.assertFalse(self.corrections)

        self.sendReading(-0.1)
        self.assertAlmostEqual(self.corrections[0]["args"][0], -1.5)
        during_correction = time.monotonic()
        self.sendReading(-0.1)
        self.assertEqual(len(self.corrections), 1)
        self.runCorrection()
        self.sendReading(-0.1, sample_started_at=during_correction)
        self.assertFalse(self.corrections)

        for _ in range(3):
            self.assertFalse(self.mode.isGoodLock())
            self.sendReading(0.2)
        self.assertTrue(self.mode.isGoodLock())
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertEqual([cmd for cmd in self.fake.commands if cmd.startswith("M Z=")], ["M Z=-460.00"])

    def test_calibrated_z_extrapolates_and_applies_its_own_step_limit(self):
        self.selectCalibratedZ("[[46, 100], [51, 600]]")
        self.stage.calibrated_focus_maximum_step = 3.0
        self.view.ui.lockButton.click()
        self.sendReading(0.1)
        self.view.ui.lockTargetSpinBox.setValue(500)
        self.sendReading(0.9, good=False)
        self.assertFalse(self.corrections)
        self.sendReading(0.9)
        self.assertEqual(self.corrections[0]["args"][0], -3.0)
        self.runCorrection()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 43.0)
        self.sendReading(0.1)
        self.assertEqual(self.corrections[0]["args"][0], 3.0)
        self.runCorrection()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertEqual(self.stage.focus_maximum_step, 2.0)

    def test_calibrated_z_resumes_after_encoder_return(self):
        self.selectCalibratedZ("[[44, -200], [48, 600]]")
        self.view.ui.lockButton.click()
        self.sendReading(0.2)
        self.enableEncoderScan()
        self.startFilm()
        self.cameraMessage(start=True)
        during_scan = time.monotonic()
        self.sendReading(0.3)
        self.assertFalse(self.corrections)
        self.cameraMessage(start=False)
        self.stopFilm()

        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertEqual(self.mode.getLockTarget(), 0.2)
        self.sendReading(0.3, sample_started_at=during_scan)
        self.assertFalse(self.corrections)
        self.sendReading(0.3)
        self.assertAlmostEqual(self.corrections[0]["args"][0], -0.5)

    def test_dave_recovers_spot_pair_then_confirms_original_target(self):
        self.enableEncoderScan()
        self.armForFocusSearch()
        request, message = self.checkFocus()
        self.control.handleCheckFocusLock()
        self.runCorrection()  # Read the actual pre-search Z.
        during_move = time.monotonic()
        self.runCorrection()
        self.assertEqual(self.stage.getCurrentPosition(), 44.0)
        self.assertTrue(self.stage.focusIsSuspended())

        self.sendReading(0.2, sample_started_at=during_move)
        self.sendReading(0.2, has_frame=False)
        self.assertFalse(self.corrections)
        self.sendReading(0.2, paired=False)
        self.runCorrection()
        self.assertEqual(self.stage.getCurrentPosition(), 45.0)
        self.sendReading(0.0)  # Two valid spots but 200 nm from the target.
        self.runCorrection()
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.sendReading(0.15)
        self.assertEqual(message.getRefCount(), 1)
        self.assertIsNone(request.getResponse("focus_status"))
        self.assertFalse(self.stage.focusIsSuspended())
        self.assertAlmostEqual(self.mode.getLockTarget(), 0.2)

        self.sendReading(0.15)
        self.runCorrection()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 46.5)
        for _ in range(3):
            self.sendReading(0.2)
        self.control.handleCheckFocusLock()
        self.assertTrue(request.getResponse("focus_status"))
        self.assertEqual(message.getRefCount(), 0)
        self.assertNotIn("S Z=0.012000", self.fake.commands)
        self.assertIn("S Z=1.000000", self.fake.commands)
        self.assertIsNone(self.controller.encoder_scan.prepared_settings)

    def test_dave_exhausted_focus_search_obeys_limits_and_restores_z(self):
        self.armForFocusSearch()
        self.fake.z_units = -2490.0
        request, message = self.checkFocus()
        self.control.handleCheckFocusLock()
        self.runCorrection()
        for expected_z in (247.0, 248.0, 249.0, 250.0):
            self.runCorrection()
            self.assertEqual(self.stage.getCurrentPosition(), expected_z)
            self.sendReading(0.0, good=False)
        self.assertIsNone(request.getResponse("focus_status"))
        self.runCorrection()
        self.assertFalse(request.getResponse("focus_status"))
        self.assertIn("found no IR spot pair", request.getErrorMessage())
        self.assertEqual(message.getRefCount(), 0)
        self.assertEqual(self.stage.getCurrentPosition(), 249.0)
        self.assertFalse(self.stage.focusIsSuspended())
        self.assertEqual(self.mode.getLockTarget(), 0.2)

    def test_dave_focus_search_returns_to_start_if_camera_stops(self):
        self.armForFocusSearch()
        request, message = self.checkFocus()
        self.control.handleCheckFocusLock()
        self.runCorrection()
        self.runCorrection()
        self.mode.focus_sweep.handleMissingSample()
        self.runCorrection()

        self.assertFalse(request.getResponse("focus_status"))
        self.assertIn("waiting for a fresh IR image", request.getErrorMessage())
        self.assertEqual(message.getRefCount(), 0)
        self.assertEqual(self.stage.getCurrentPosition(), 46.0)
        self.assertFalse(self.stage.focusIsSuspended())

    def test_dave_does_not_search_when_a_usable_spot_pair_is_present(self):
        self.armForFocusSearch()
        self.sendReading(0.2)
        request, message = self.checkFocus()
        self.control.handleCheckFocusLock()

        self.assertFalse(request.getResponse("focus_status"))
        self.assertIn("IR spots are usable", request.getErrorMessage())
        self.assertEqual(message.getRefCount(), 0)
        self.assertFalse(self.corrections)

    def test_dave_focus_search_reports_rejected_motion_without_retrying(self):
        self.armForFocusSearch()
        request, message = self.checkFocus()
        self.control.handleCheckFocusLock()
        self.runCorrection()
        self.fake.fail_prefix = "M Z="
        with self.assertLogs(tigerModule.logger, level="ERROR"):
            self.runCorrection()

        self.assertFalse(request.getResponse("focus_status"))
        self.assertIn("Tiger rejected", request.getErrorMessage())
        self.assertEqual(message.getRefCount(), 0)
        self.assertTrue(self.stage.focusIsSuspended())
        self.assertFalse(self.corrections)

    def test_dave_cancelled_focus_search_discards_queued_move(self):
        self.armForFocusSearch()
        request, message = self.checkFocus()
        self.control.handleCheckFocusLock()
        self.runCorrection()  # The lower end of the sweep has been queued.
        self.control.cancelFocusCheck()
        self.assertIsNone(request.getResponse("focus_status"))

        self.runCorrection()
        self.assertFalse(request.getResponse("focus_status"))
        self.assertIn("cancelled", request.getErrorMessage())
        self.assertEqual(message.getRefCount(), 0)
        self.assertFalse(self.stage.focusIsSuspended())
        self.assertFalse(any(command.startswith("M Z=") for command in self.fake.commands))
