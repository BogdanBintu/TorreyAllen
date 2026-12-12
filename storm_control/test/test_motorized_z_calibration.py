"""Calibration files, fresh-frame Z scans and extrapolated focus feedback."""

import csv
import json
import math
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy

from storm_control.hal4000.focusLock import focusCalibration, focusLock, lockModes
from storm_control.test import test_tiger_bracketed_focus_lock as simulated


class CalibrationFileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_inline_repeated_z_is_averaged_and_sorted(self):
        calibration, metric = focusCalibration.readCalibration(
            "[[2,500],[1,300],[0,100],[1,100]]", "horizontal")
        numpy.testing.assert_allclose(calibration[0], [0.1, 0.2, 0.5])
        numpy.testing.assert_allclose(calibration[1], [0.0, 1.0, 2.0])
        self.assertEqual(metric, "horizontal")
        numpy.testing.assert_allclose(
            focusCalibration.interpolateZ(calibration, [0.0, 0.15, 0.35, 0.8]),
            [-1.0, 0.5, 1.5, 3.0])
        self.assertAlmostEqual(focusCalibration.interpolateZ(calibration, 0.0), -1.0)

    def test_decreasing_calibration_extrapolates_both_ends(self):
        calibration, _ = focusCalibration.readCalibration(
            "[[0,300],[2,100],[1,200]]", "horizontal")
        numpy.testing.assert_allclose(
            focusCalibration.interpolateZ(calibration, [0, 0.1, 0.2, 0.3, 0.4]),
            [3, 2, 1, 0, -1])

    def test_csv_metric_and_invalid_rows(self):
        filename = self.directory / "table.csv"
        filename.write_text(
            "z_um,offset_nm,valid,offset_metric\n"
            "2,300,1,lower_corners\n0,110,1,lower_corners\n"
            "0,90,1,lower_corners\n1,200,1,lower_corners\n"
            "1,nan,0,lower_corners\n3,,0,lower_corners\n", encoding="utf-8")
        calibration, metric = focusCalibration.readCalibration(str(filename), "horizontal")
        self.assertEqual(metric, "lower_corners")
        numpy.testing.assert_allclose(calibration[0], [0.1, 0.2, 0.3])
        numpy.testing.assert_allclose(calibration[1], [0, 1, 2])

    def test_plain_csv_and_json_path_use_configured_metric(self):
        csv_file = self.directory / "table.csv"
        csv_file.write_text("z_um,offset_nm\n1,200\n0,100\n", encoding="utf-8")
        json_file = self.directory / "table.json"
        json_file.write_text("[[1,200],[0,100]]", encoding="utf-8")
        for filename in (csv_file, json_file):
            calibration, metric = focusCalibration.readCalibration(str(filename), "euclidean")
            self.assertEqual(metric, "euclidean")
            numpy.testing.assert_allclose(calibration[0], [0.1, 0.2])

    def test_reject_ambiguous_or_mixed_metric_calibration(self):
        for source in ("[[0,100],[0,200]]", "[[0,100],[1,200],[2,150]]", "[[0,100],[1,100]]"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                focusCalibration.readCalibration(source, "horizontal")
        filename = self.directory / "mixed.csv"
        filename.write_text("z_um,offset_nm,offset_metric\n0,100,horizontal\n1,200,lower_corners\n")
        with self.assertRaisesRegex(ValueError, "multiple IR offset metrics"):
            focusCalibration.readCalibration(str(filename), "horizontal")

    def test_five_position_average_removes_noise_reversals_without_editing_csv(self):
        filename = self.directory / "noisy.csv"
        positions = numpy.arange(11) * 0.5
        noise = 40.0 * (-1.0)**numpy.arange(11)
        offsets = 1000.0 + 100.0 * positions + noise
        with filename.open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(("z_um", "offset_nm", "valid", "offset_metric"))
            # Unsorted positions, several frames per Z, and invalid fits.
            for z, offset in reversed(list(zip(positions, offsets))):
                writer.writerow((z, offset - 10, 1, "lower_corners"))
                writer.writerow((z, offset + 10, 1, "lower_corners"))
                writer.writerow((z, "nan", 0, "lower_corners"))
        raw = filename.read_bytes()
        with self.assertRaisesRegex(ValueError, "increase or decrease"):
            focusCalibration.readCalibration(str(filename), "horizontal", 1)
        calibration, metric = focusCalibration.readCalibration(str(filename), "horizontal", 5)
        numpy.testing.assert_allclose(calibration[1], positions[2:-2])
        numpy.testing.assert_allclose(calibration[0],
                                      (1000.0 + 100.0 * positions[2:-2] + noise[2:-2] / 5.0) / 1000.0)
        self.assertEqual(metric, "lower_corners")
        self.assertEqual(filename.read_bytes(), raw)

    def test_smoothing_preserves_linear_response_and_extrapolation_at_irregular_z_positions(self):
        positions = numpy.array([0, 0.5, 1.0, 2.5, 3.0, 4.0, 5.5, 6.0])
        pairs = numpy.column_stack((positions, 1000.0 - 100.0 * positions)).tolist()
        for window in (1, 3, 4, 5, 20):
            with self.subTest(window=window):
                calibration, _ = focusCalibration.readCalibration(json.dumps(pairs), "horizontal", window)
                self.assertTrue(numpy.all(numpy.diff(calibration[0]) > 0))
                self.assertTrue(numpy.all(numpy.diff(calibration[1]) < 0))
                numpy.testing.assert_allclose(
                    focusCalibration.interpolateZ(calibration, [0.2, 0.5, 0.85, 1.2]),
                    [8.0, 5.0, 1.5, -2.0])

    def test_smoothing_does_not_accept_a_genuinely_nonmonotonic_or_flat_curve(self):
        for offsets in ([0, 100, 200, 300, 400, 500, 400, 300, 200, 100, 0], [100] * 11):
            pairs = json.dumps(list(enumerate(offsets)))
            with self.assertRaisesRegex(ValueError, "after a 5-position moving average"):
                focusCalibration.readCalibration(pairs, "horizontal", 5)

    def test_invalid_smoothing_window_is_rejected(self):
        for window in (0, -1, 2.5, "5"):
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, "positive integer"):
                focusCalibration.readCalibration("[[0,0],[1,100]]", "horizontal", window)


class MotorizedCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        simulated.BracketedFocusLockTests.setUpClass()

    def setUp(self):
        self.fixture = simulated.BracketedFocusLockTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.addCleanup(self.fixture.tearDown)
        self.view = self.fixture.view
        self.control = self.fixture.control
        self.stage = self.fixture.stage
        self.view.calibrationStarted.connect(self.control.startCalibration)
        self.view.ui.modeComboBox.setCurrentText("Calibrate")
        self.fixture.mode = self.control.lock_mode
        self.mode = self.fixture.mode
        self.assertIsInstance(self.mode, lockModes.MotorizedZCalibrationMode)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.filename = Path(directory.name) / "calibration.csv"
        self.view.chooseCalibrationFilename = mock.Mock(return_value=str(self.filename))
        self.message_box = mock.Mock()
        self.fixture.patch(focusLock.halMessageBox, "halMessageBoxInfo", self.message_box)
        qpd = types.SimpleNamespace(getParameter=lambda name: 20000, getOffsetMetric=lambda: "lower_corners")
        with mock.patch.object(self.view.lock_display, "setFunctionality"), mock.patch.object(
                self.view.lock_display, "haveAllFunctionalities", return_value=True):
            self.view.setFunctionality("qpd", qpd)
        self.setScan(zmin=-1.0, zmax=0.25, zstep=0.5, nframes=3, discard_frames=0, return_to_start=True)
        self.addCleanup(self.cancelIfActive)

    def cancelIfActive(self):
        if self.mode.isCalibrating():
            self.mode.cancelCalibration(notify=False)
            if self.fixture.jobs:
                self.fixture.runJob()

    def setScan(self, **values):
        settings = self.view.getParameters().copy()
        for name, value in values.items():
            settings.setv("calibration_scan." + name, value)
        self.view.newParameters(settings)

    def start(self):
        self.assertEqual(self.view.ui.lockButton.text(), "Calibrate")
        self.view.ui.lockButton.click()
        self.assertTrue(self.mode.isCalibrating())
        self.assertEqual(self.view.ui.lockButton.text(), "Stop Calibration")
        self.assertFalse(self.view.ui.modeComboBox.isEnabled())
        self.assertFalse(self.stage.focus_lock_active)
        self.assertTrue(self.stage.calibration_scan_active)

    def assertFinished(self):
        self.assertFalse(self.mode.isCalibrating())
        self.assertFalse(self.stage.calibration_scan_active)
        self.assertFalse(self.stage.feedback_move_active)
        self.assertFalse(self.view.ui.lockButton.isChecked())
        self.assertEqual(self.view.ui.lockButton.text(), "Calibrate")
        self.assertTrue(self.view.ui.modeComboBox.isEnabled())

    def test_dialog_cancel_does_not_move_or_create_file(self):
        self.view.chooseCalibrationFilename.return_value = ""
        self.view.ui.lockButton.click()
        self.assertFinished()
        self.assertFalse(self.fixture.jobs)
        self.assertFalse(self.filename.exists())
        self.assertFalse(self.fixture.moves())

    def test_relative_scan_records_actual_z_and_distinct_frames_then_loads_file(self):
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", str(self.filename))
        # The configured file does not exist until we record it. Its
        # metric metadata should also take precedence over this old label.
        settings.setv("calibrated_z.offset_metric", "horizontal")
        self.view.newParameters(settings)
        # The first move must use the fresh encoder position, not this cache.
        self.stage.z_position = 12.0
        self.start()
        self.fixture.runJob()  # strict starting Z read
        self.fixture.fake.z_move_error_units = -1.0
        old_frame = time.monotonic()
        actual_positions = [45.1, 45.5, 46.0, 46.25]
        for index, expected in enumerate(actual_positions):
            self.fixture.runJob()
            self.fixture.fake.z_move_error_units = 0.0
            self.assertAlmostEqual(self.stage.getCurrentPosition(), expected)
            self.fixture.sendReading(timestamp=old_frame)
            self.fixture.sendReading(has_frame=False)
            offset = 0.1 * (expected - 46.0)
            stamp = time.monotonic()
            self.fixture.sendReading(offset - 0.01, timestamp=stamp)
            self.fixture.sendReading(offset - 0.01, timestamp=stamp)
            self.assertFalse(self.fixture.jobs)
            self.fixture.sendReading(offset, good=(index != 0))
            self.assertFalse(self.fixture.jobs)
            self.fixture.sendReading(offset + 0.01)
            self.assertEqual(len(self.fixture.jobs), 1)
        self.fixture.runJob()  # restore the original Z
        self.assertFinished()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 46.0)
        numpy.testing.assert_allclose(self.fixture.moves(), [45.0, 45.5, 46.0, 46.25, 46.0])
        with self.filename.open(newline="") as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(int(row["valid"]) for row in rows), 11)
        self.assertTrue(math.isnan(float(rows[1]["offset_nm"])))
        numpy.testing.assert_allclose([float(row["z_um"]) for row in rows],
                                      numpy.repeat(actual_positions, 3))
        numpy.testing.assert_allclose([float(row["relative_z_um"]) for row in rows],
                                      numpy.repeat(actual_positions, 3) - 46.0)
        self.assertEqual({row["offset_metric"] for row in rows}, {"lower_corners"})
        self.assertFalse(self.message_box.call_args.kwargs["is_error"])

        # Selecting either calibrated mode reloads the newly recorded file.
        for mode_name in ("Calibrated Z", "Bracketed Calibrated Z"):
            self.view.ui.modeComboBox.setCurrentText(mode_name)
            mode = self.control.lock_mode
            self.assertTrue(mode.shouldEnableLockButton())
            numpy.testing.assert_allclose(mode.calibration[1], actual_positions)
            numpy.testing.assert_allclose(mode.calibration[0], 0.1 * (numpy.array(actual_positions) - 46.0))

    def recordNoisyScan(self, window):
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", str(self.filename))
        settings.setv("calibrated_z.moving_average_window", window)
        self.view.newParameters(settings)
        self.setScan(zmin=0.0, zmax=5.0, zstep=0.5, nframes=2, return_to_start=False)
        self.start()
        self.fixture.runJob()
        positions = 46.0 + numpy.arange(11) * 0.5
        offsets = 1.0 + 0.1 * (positions - 46.0) + 0.04 * (-1.0)**numpy.arange(11)
        for offset in offsets:
            self.fixture.runJob()
            self.fixture.sendReading(offset - 0.01)
            self.fixture.sendReading(offset + 0.01)
        self.assertFinished()
        return positions, offsets

    def test_scan_completion_accepts_noisy_calibration_after_smoothing(self):
        positions, offsets = self.recordNoisyScan(5)
        self.assertFalse(self.message_box.call_args.kwargs["is_error"])
        self.view.ui.modeComboBox.setCurrentText("Bracketed Calibrated Z")
        self.assertTrue(self.view.ui.lockButton.isEnabled())
        numpy.testing.assert_allclose(self.control.lock_mode.calibration[1], positions[2:-2])

    def test_scan_validation_and_both_lock_modes_share_window_and_reuse_raw_file(self):
        positions, offsets = self.recordNoisyScan(1)
        self.assertTrue(self.message_box.call_args.kwargs["is_error"])
        self.assertIn("increase or decrease", self.message_box.call_args.args[0])
        raw = self.filename.read_bytes()
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.moving_average_window", 3)
        self.view.newParameters(settings)
        for mode_name in ("Calibrated Z", "Bracketed Calibrated Z"):
            self.view.ui.modeComboBox.setCurrentText(mode_name)
            self.assertTrue(self.view.ui.lockButton.isEnabled())
            calibration = self.control.lock_mode.calibration
            numpy.testing.assert_allclose(calibration[1], positions[1:-1])
            numpy.testing.assert_allclose(calibration[0], (offsets[:-2] + offsets[1:-1] + offsets[2:]) / 3.0)
        self.assertEqual(self.filename.read_bytes(), raw)

    def test_out_of_bounds_interval_is_rejected_before_any_motion_or_file_write(self):
        self.setScan(zmin=-300.0)
        self.start()
        self.fixture.runJob()
        self.assertFinished()
        self.assertFalse(self.fixture.moves())
        self.assertFalse(self.filename.exists())
        self.assertIn("outside HAL Z limits", self.message_box.call_args.args[0])

    def test_discard_frames_drains_buffer_before_recording(self):
        self.setScan(zmin=0.0, zmax=0.5, nframes=1, discard_frames=2, return_to_start=False)
        self.start()
        self.fixture.runJob()
        self.fixture.runJob()
        for offset in (0.0, 1.0):
            for _ in range(2):
                self.fixture.sendReading(100.0)
                self.assertFalse(self.fixture.jobs)
            self.fixture.sendReading(offset)
            if self.fixture.jobs:
                self.fixture.runJob()
        self.assertFinished()
        with self.filename.open(newline="") as fp:
            self.assertEqual([float(row["offset_nm"]) for row in csv.DictReader(fp)], [0.0, 1000.0])

    def test_file_open_failure_occurs_before_motion(self):
        self.view.chooseCalibrationFilename.return_value = str(self.filename.parent / "missing" / "table.csv")
        self.start()
        self.fixture.runJob()
        self.assertFinished()
        self.assertFalse(self.fixture.moves())
        self.assertTrue(self.message_box.call_args.kwargs["is_error"])

    def test_cancel_discards_queued_move(self):
        self.start()
        self.fixture.runJob()
        self.view.ui.lockButton.click()
        self.assertFalse(self.view.ui.lockButton.isEnabled())
        self.fixture.runJob()
        self.assertFinished()
        self.assertFalse(self.fixture.moves())

    def test_cancel_preserves_partial_frame_data(self):
        self.start()
        self.fixture.runJob()
        self.fixture.runJob()
        self.fixture.sendReading()
        self.view.ui.lockButton.click()
        self.assertFinished()
        with self.filename.open(newline="") as fp:
            self.assertEqual(len(list(csv.DictReader(fp))), 1)
        self.assertEqual(self.fixture.moves(), [45.0])

    def test_camera_timeout_stops_scan(self):
        self.start()
        self.fixture.runJob()
        self.fixture.runJob()
        self.mode.calibration_scan.handleMissingFrame()
        self.assertFinished()
        self.assertEqual(self.fixture.moves(), [45.0])
        self.assertIn("fresh IR camera frame", self.message_box.call_args.args[0])

    def test_motion_error_is_reported_and_releases_stage(self):
        self.start()
        self.fixture.runJob()
        self.fixture.fake.fail_prefix = "M Z="
        with self.assertLogs("storm_control.sc_hardware.appliedScientificInstrumentation.tigerModule", level="ERROR"):
            self.fixture.runJob()
        self.assertFinished()
        self.assertTrue(self.stage.focus_move_failed)
        self.assertIn("Tiger rejected", self.message_box.call_args.args[0])

    def test_external_xy_move_invalidates_calibration(self):
        self.start()
        self.fixture.runJob()
        self.fixture.runJob()
        self.fixture.controller.stage_functionality.beginFeedbackMove()
        self.fixture.controller.stage_functionality.handleFeedbackMoveFinished({"x": 0.0, "y": 0.0})
        self.fixture.sendReading()
        self.assertFinished()
        self.assertIn("interrupted", self.message_box.call_args.args[0])

    def test_return_to_start_can_be_disabled(self):
        self.setScan(zmin=0.0, zmax=0.5, nframes=1, return_to_start=False)
        self.start()
        self.fixture.runJob()
        self.fixture.runJob()
        self.fixture.sendReading()
        self.fixture.runJob()
        self.fixture.sendReading()
        self.assertFinished()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 46.5)
        self.assertEqual(self.fixture.moves(), [46.0, 46.5])

    def test_acquisition_interlock(self):
        self.control.setFilmLockout(True)
        self.view.ui.lockButton.click()
        self.assertFinished()
        self.assertFalse(self.fixture.jobs)
        self.assertFalse(self.filename.exists())
        self.control.setFilmLockout(False)
        self.start()
        self.fixture.runJob()
        lockout = mock.Mock()
        self.control.setFilmLockout(True, message=lockout)
        lockout.incRefCount.assert_called_once()
        lockout.decRefCount.assert_not_called()
        self.assertTrue(self.stage.calibration_scan_active)
        self.fixture.runJob()
        self.assertFinished()
        self.assertFalse(self.fixture.moves())
        lockout.decRefCount.assert_called_once()

    def test_bracketed_mode_tracks_a_target_outside_the_measured_offsets(self):
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", "[[0,0],[1,100]]")
        settings.setv("calibrated_z.offset_metric", "lower_corners")
        self.view.newParameters(settings)
        self.view.ui.modeComboBox.setCurrentText("Bracketed Calibrated Z")
        self.fixture.mode = self.control.lock_mode
        self.fixture.ir_response = lambda z: 0.3 + 0.1 * (z - self.fixture.focus_z)
        self.fixture.arm()
        self.fixture.focus_z += 2.0
        self.fixture.settle()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 48.0)
        self.assertAlmostEqual(self.control.lock_mode.getLockTarget(), 0.3)
        self.assertEqual(self.fixture.moves(), [48.0])
