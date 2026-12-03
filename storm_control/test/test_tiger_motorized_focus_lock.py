"""Motorized focus lock and encoder handoff without a microscope."""

from pathlib import Path
import unittest
from unittest import mock

from PyQt5 import QtWidgets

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
        self.z_units = -46000.0
        self.unit_to_um = 0.1
        self.um_to_unit = 10.0
        self.z_busy = False

    def commWithResp(self, command):
        reply = super().commWithResp(command)
        if reply.startswith(":N"):
            return reply
        if command == "RS Z?":
            return ":A B" if self.z_busy else ":A N"
        if command.startswith("M Z="):
            if self.scan_state != "I" or self.z_busy:
                raise AssertionError("Z correction interrupted a move")
            self.z_units = float(command.split("=")[1])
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
        self.patch(tigerModule.hardwareModule, "runHardwareTask",
                   lambda module, message, task: task())
        self.parameters_dir = Path(__file__).resolve().parents[2] / "Paramaters"
        modules = parameters.config(self.parameters_dir / "Hal_paramaters4camWithIR.xml").get("modules")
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
        self.view.setEnabled(True)
        self.control.working = True
        self.fake.commands.clear()
        self.view.start()
        self.mode = self.control.lock_mode

    def tearDown(self):
        self.stage.update_timer.stop()
        self.stage.restart_timer.stop()
        self.controller.stage_functionality.update_timer.stop()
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

    def sendReading(self, offset, good=True):
        self.mode.handleQPDUpdate({"is_good": good, "offset": offset, "sum": 50000.0})

    def enableEncoderScan(self):
        preset = parameters.parameters(self.parameters_dir / "4cam_slaves_main.xml", recurse=True)
        self.controller.processEncoderMessage(halMessage.HalMessage(
            m_type="new parameters", data={"parameters": preset}))
        self.fake.commands.clear()

    def startFilm(self):
        self.settings = filmSettings.FilmSettings(reuse_encoder_scan=True)
        self.controller.startFilm(halMessage.HalMessage(
            m_type="start film", data={"film settings": self.settings}))

    def cameraMessage(self, start):
        self.controller.processEncoderMessage(halMessage.HalMessage(
            m_type="start camera" if start else "stop camera", data={"master": True}))

    def stopFilm(self):
        self.controller.stopFilm(halMessage.HalMessage(
            m_type="stop film", data={"film settings": self.settings}))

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
        self.stage.correctFocus(2.0)
        self.stage.correctFocus(-1.0)
        self.assertEqual(len(self.corrections), 1)
        self.runCorrection()
        self.assertIn("M Z=-46002.50", self.fake.commands)
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 4600.25)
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
        self.assertLess(self.fake.commands.index("2SCAN X=80"), self.fake.commands.index("M Z=-46000.00"))
        self.assertIn("S Z=0.012000", self.fake.commands)
        self.assertEqual(self.stage.getCurrentPosition(), 4600.0)
        self.assertEqual(self.mode.getLockTarget(), 0.2)
        self.assertIsNotNone(self.controller.encoder_scan.prepared_settings)
        self.sendReading(0.5)
        self.runCorrection()
        self.assertLess(self.stage.getCurrentPosition(), 4600.0)
        self.assertIsNone(self.controller.encoder_scan.prepared_settings)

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

    def test_scripted_z_move_discards_an_earlier_focus_sample(self):
        self.stage.setFocusLockActive(True)
        self.stage.correctFocus(0.15)
        self.stage.beginFeedbackMove()
        self.stage.handleFeedbackMoveFinished(-4602.0)
        self.runCorrection()
        self.assertEqual(self.stage.getCurrentPosition(), 4602.0)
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
