"""Focus-offset geometry and calibration selection without a physical camera."""

import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy
from PyQt5 import QtWidgets

try:
    from storm_control.sc_hardware.thorlabs import ucScientificCamera as ir
except ModuleNotFoundError as error:
    if error.name not in ("thorlabs_tsi_sdk", "thorlabs_tsi_sdk.tl_camera"):
        raise
    # The hardware is mocked below. Permit these tests on machines without
    # the Windows Thorlabs SDK.
    sdk = types.ModuleType("thorlabs_tsi_sdk")
    camera_sdk = types.ModuleType("thorlabs_tsi_sdk.tl_camera")
    camera_sdk.TLCameraSDK = None
    sdk_modules = {"thorlabs_tsi_sdk": sdk, "thorlabs_tsi_sdk.tl_camera": camera_sdk}
    old_modules = {name: sys.modules.get(name) for name in sdk_modules}
    sys.modules.update(sdk_modules)
    try:
        from storm_control.sc_hardware.thorlabs import ucScientificCamera as ir
    finally:
        for name, previous in old_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

from storm_control.sc_hardware.thorlabs import ucScientificCameraModule
from storm_control.hal4000.focusLock import focusLock, lockModes
from storm_control.sc_library import parameters


class FakeCamera:
    def __init__(self, camera_id, ini_file=None, transpose=False):
        self.transpose = transpose
        self.has_new_frame = True
        self.raw_data = None

    def setAOI(self, x, y, width, height):
        self.im_width, self.im_height = (height, width) if self.transpose else (width, height)
        self.data = numpy.zeros((self.im_height, self.im_width), dtype=numpy.uint8)

    def setPixelClock(self, clock):
        pass

    def setFrameRate(self, verbose=False):
        pass

    def captureImage(self):
        return self.data


class IROffsetMetricTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.offset_file = Path(directory.name) / "offset.txt"
        self.offset_file.write_text("0,0")
        for owner, name, value in ((ir, "Camera", FakeCamera), (ir, "saLPF", mock.Mock())):
            patcher = mock.patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def makeQPD(self, metric="horizontal", transpose=True, allow_single_fits=False, **kwds):
        # These tests check the fit geometry, so the pre-fit blur is off.
        kwds.setdefault("gaussian_blur_size", 0)
        width, height = (101, 201) if transpose else (201, 101)
        return ir.CameraQPDSAFit(
            allow_single_fits=allow_single_fits, background=0, ini_file="unused.ini",
            offset_file=str(self.offset_file), pixel_clock=5, sigma=3.0,
            x_width=width, y_width=height, transpose=transpose, offset_metric=metric, **kwds)

    def setSpots(self, qpd, left, right, right_good=True, left_good=True):
        # Reproduce the actual storm-analysis wrapper's (row, column, status)
        # convention and its local coordinates in the right half.
        start = qpd.right_fit_start
        if start < 0:
            start += qpd.cam.im_width
        qpd.fit_hl = mock.Mock()
        qpd.fit_hr = mock.Mock()
        qpd.fit_hl.findFitPeak.return_value = (left[1], left[0], left_good)
        qpd.fit_hr.findFitPeak.return_value = (right[1], right[0] - start, right_good)

    def readOffset(self, qpd, left, right):
        self.setSpots(qpd, left, right)
        result = qpd.qpdScan(reps=1, include_fit_details=True)
        self.assertTrue(result[2])
        self.assertTrue(result[3])
        self.assertAlmostEqual(result[1], result[4])
        return result[1]

    def test_all_metrics_use_full_image_coordinates(self):
        left, right = (40.0, 30.0), (165.0, 80.0)
        corner_reference = math.hypot(50.0, 50.0)
        expected = {
            "horizontal": 125.0 - 100.5,
            "euclidean": math.hypot(125.0, 50.0) - 100.5,
            "lower_corners": 0.5 * (math.hypot(40.0, 70.0) + math.hypot(35.0, 20.0)) - corner_reference,
            "upper_corners": 0.5 * (math.hypot(40.0, 30.0) + math.hypot(35.0, 80.0)) - corner_reference,
        }
        for metric, offset in expected.items():
            with self.subTest(metric=metric):
                qpd = self.makeQPD(metric)
                self.assertAlmostEqual(self.readOffset(qpd, left, right), offset)
                self.assertEqual(qpd.fit_hl.findFitPeak.call_args[0][0].shape, (101, 100))
                self.assertEqual(qpd.fit_hr.findFitPeak.call_args[0][0].shape, (101, 101))

    def test_corner_reference_uses_actual_pixel_centers(self):
        for metric in ("lower_corners", "upper_corners"):
            qpd = self.makeQPD(metric)
            self.assertAlmostEqual(self.readOffset(qpd, (50, 50), (150, 50)), 0.0)
            qpd.adjustZeroDist(0.1)
            self.assertAlmostEqual(self.readOffset(qpd, (50, 50), (150, 50)), -0.1)

    def test_2d_separation_is_translation_invariant(self):
        qpd = self.makeQPD("euclidean")
        original = self.readOffset(qpd, (40, 30), (165, 80))
        shifted = self.readOffset(qpd, (45, 35), (170, 85))
        self.assertAlmostEqual(original, shifted)
        self.assertGreater(self.readOffset(qpd, (40, 25), (165, 85)), original)

    def test_common_vertical_motion_changes_the_corner_metrics_in_opposite_directions(self):
        changes = {}
        for metric in ("horizontal", "euclidean", "lower_corners", "upper_corners"):
            qpd = self.makeQPD(metric)
            initial = self.readOffset(qpd, (50, 50), (150, 50))
            changes[metric] = self.readOffset(qpd, (50, 60), (150, 60)) - initial
        self.assertAlmostEqual(changes["horizontal"], 0.0)
        self.assertAlmostEqual(changes["euclidean"], 0.0)
        self.assertLess(changes["lower_corners"], 0.0)
        self.assertGreater(changes["upper_corners"], 0.0)

    def test_nontransposed_odd_width_and_sdk_reported_dimensions(self):
        class InclusiveCamera(FakeCamera):
            def setAOI(self, x, y, width, height):
                super().setAOI(x, y, width + 1, height + 1)

        with mock.patch.object(ir, "Camera", InclusiveCamera):
            qpd = ir.CameraQPDSAFit(
                background=0, ini_file="unused.ini", offset_file=str(self.offset_file),
                pixel_clock=5, sigma=3.0, x_width=200, y_width=100, transpose=False,
                offset_metric="upper_corners", gaussian_blur_size=0)
        self.assertAlmostEqual(self.readOffset(qpd, (50, 50), (150, 50)), 0.0)
        self.assertEqual(qpd.fit_hr.findFitPeak.call_args[0][0].shape, (101, 101))

    def test_missing_spot_is_invalid_for_2d_metrics(self):
        for metric in ("euclidean", "lower_corners", "upper_corners"):
            qpd = self.makeQPD(metric, allow_single_fits=True)
            self.setSpots(qpd, (50, 40), (150, 60), right_good=False)
            result = qpd.qpdScan(reps=1, include_fit_details=True)
            self.assertFalse(result[2])
            self.assertIsNone(result[4])
        qpd = self.makeQPD("horizontal", allow_single_fits=True)
        self.setSpots(qpd, (50, 40), (150, 60), right_good=False)
        result = qpd.qpdScan(reps=1, include_fit_details=True)
        self.assertTrue(result[2])
        self.assertAlmostEqual(result[1], -0.25)
        self.assertIsNone(result[4])

    def test_fit_centers_outside_their_halves_are_invalid(self):
        qpd = self.makeQPD("lower_corners")
        for left, right in (((50, -1), (150, 60)), ((101, 40), (150, 60)),
                            ((50, 40), (200, 102)), ((50, 40), (math.nan, 60))):
            with self.subTest(left=left, right=right):
                self.setSpots(qpd, left, right)
                result = qpd.qpdScan(reps=1, include_fit_details=True)
                self.assertFalse(result[2])
                self.assertIsNone(result[4])

    def test_pair_averaging_does_not_double_the_corner_distance(self):
        qpd = self.makeQPD("lower_corners")
        self.setSpots(qpd, (50, 50), (150, 50))
        qpd.fit_hl.findFitPeak.side_effect = [(50, 50, True), (60, 50, True), (60, 50, False)]
        qpd.fit_hr.findFitPeak.side_effect = [(50, 50, True), (60, 50, True), (60, 50, False)]
        result = qpd.qpdScan(reps=3, include_fit_details=True)
        expected = 0.5 * (math.hypot(50, 40) - math.hypot(50, 50))
        self.assertTrue(result[2])
        self.assertAlmostEqual(result[1], expected)
        self.assertAlmostEqual(result[4], expected)

    def test_2d_moments_measure_the_actual_vertical_centroids(self):
        qpd = self.makeQPD("euclidean")
        qpd.changeFitMode(0)
        qpd.cam.data[30, 40] = 100
        qpd.cam.data[80, 165] = 100
        result = qpd.qpdScan(reps=1, include_fit_details=True)
        self.assertTrue(result[2])
        self.assertAlmostEqual(result[4], math.hypot(125, 50) - 100.5)

    def test_scipy_gaussian_fits_also_use_both_coordinates(self):
        qpd = ir.CameraQPDScipyFit(
            background=0, ini_file="unused.ini", offset_file=str(self.offset_file),
            pixel_clock=5, sigma=3.0, x_width=201, y_width=101,
            offset_metric="euclidean", gaussian_blur_size=0)
        rows, cols = numpy.indices(qpd.cam.data.shape)
        qpd.cam.data = numpy.rint(
            180.0 * numpy.exp(-((rows - 30)**2 + (cols - 40)**2) / 18.0) +
            180.0 * numpy.exp(-((rows - 80)**2 + (cols - 165)**2) / 18.0)).astype(numpy.uint8)
        result = qpd.qpdScan(reps=1, include_fit_details=True)
        self.assertTrue(result[2])
        self.assertAlmostEqual(result[4], math.hypot(125, 50) - 100.5, delta=0.1)

    def test_invalid_metric_is_rejected_before_camera_open(self):
        with mock.patch.object(ir, "Camera") as camera:
            with self.assertRaisesRegex(ValueError, "offset_metric"):
                self.makeQPD("unknown")
            camera.assert_not_called()

    def test_single_spot_corner_metrics_use_only_the_chosen_spot(self):
        left, right = (40.0, 30.0), (165.0, 80.0)
        corner_reference = math.hypot(50.0, 50.0)
        expected = {
            ("lower_corners", "left"): math.hypot(40.0, 70.0) - corner_reference,
            ("lower_corners", "right"): math.hypot(35.0, 20.0) - corner_reference,
            ("upper_corners", "left"): math.hypot(40.0, 30.0) - corner_reference,
            ("upper_corners", "right"): math.hypot(35.0, 80.0) - corner_reference,
        }
        for (metric, spots), offset in expected.items():
            with self.subTest(metric=metric, spots=spots):
                qpd = self.makeQPD(metric, offset_spots=spots)
                self.assertEqual(qpd.offset_metric_name, metric + "_" + spots)
                self.assertAlmostEqual(self.readOffset(qpd, left, right), offset)
                # Moving the unused spot does not change the reading.
                if spots == "left":
                    self.assertAlmostEqual(self.readOffset(qpd, left, (130.0, 10.0)), offset)
                else:
                    self.assertAlmostEqual(self.readOffset(qpd, (70.0, 90.0), right), offset)

    def test_single_spot_offsets_average_to_the_two_spot_offset(self):
        # One spot is on the same scale as both, so zero_dist, units_to_microns
        # and the lock gain keep their meaning.
        left, right = (40.0, 30.0), (165.0, 80.0)
        for metric in ("horizontal", "lower_corners", "upper_corners"):
            with self.subTest(metric=metric):
                both = self.readOffset(self.makeQPD(metric), left, right)
                one = [self.readOffset(self.makeQPD(metric, offset_spots=spots), left, right)
                       for spots in ("left", "right")]
                self.assertAlmostEqual(0.5 * sum(one), both)
                # Symmetric spots read the same with one spot or both.
                nominal = self.readOffset(self.makeQPD(metric), (50, 50), (150, 50))
                for spots in ("left", "right"):
                    self.assertAlmostEqual(
                        self.readOffset(self.makeQPD(metric, offset_spots=spots), (50, 50), (150, 50)), nominal)

    def test_single_spot_does_not_need_the_other_spot(self):
        for metric in ("horizontal", "lower_corners", "upper_corners"):
            with self.subTest(metric=metric):
                qpd = self.makeQPD(metric, offset_spots="left")
                self.setSpots(qpd, (50, 60), (150, 60), right_good=False)
                result = qpd.qpdScan(reps=1, include_fit_details=True)
                self.assertTrue(result[2])
                self.assertIsNotNone(result[4])
                self.assertAlmostEqual(result[1], result[4])

                qpd = self.makeQPD(metric, offset_spots="right")
                self.setSpots(qpd, (50, 60), (150, 60), left_good=False)
                result = qpd.qpdScan(reps=1, include_fit_details=True)
                self.assertTrue(result[2])
                self.assertIsNotNone(result[4])

        # A right spot fit that lands in the wrong half is ignored in left mode.
        qpd = self.makeQPD("lower_corners", offset_spots="left")
        self.setSpots(qpd, (50, 60), (90, 60))
        self.assertTrue(qpd.qpdScan(reps=1, include_fit_details=True)[2])

    def test_single_spot_reading_is_invalid_without_the_chosen_spot(self):
        for metric in ("horizontal", "lower_corners", "upper_corners"):
            for spots, left_good, right_good in (("left", False, True), ("right", True, False)):
                with self.subTest(metric=metric, spots=spots):
                    qpd = self.makeQPD(metric, offset_spots=spots, allow_single_fits=True)
                    self.setSpots(qpd, (50, 60), (150, 60), left_good=left_good, right_good=right_good)
                    result = qpd.qpdScan(reps=1, include_fit_details=True)
                    self.assertFalse(result[2])
                    self.assertIsNone(result[4])
        qpd = self.makeQPD("lower_corners", offset_spots="right")
        self.setSpots(qpd, (50, 60), (90, 60))
        self.assertFalse(qpd.qpdScan(reps=1, include_fit_details=True)[2])

    def test_single_spot_moments(self):
        qpd = self.makeQPD("lower_corners", offset_spots="left")
        qpd.changeFitMode(0)
        qpd.cam.data[30, 40] = 100
        result = qpd.qpdScan(reps=1, include_fit_details=True)
        self.assertTrue(result[2])
        self.assertAlmostEqual(result[4], math.hypot(40, 70) - math.hypot(50, 50))

    def test_both_spots_is_the_default_and_keeps_the_metric_name(self):
        qpd = self.makeQPD("lower_corners")
        self.assertEqual(qpd.offset_spots, "both")
        self.assertEqual(qpd.offset_metric_name, "lower_corners")
        self.assertEqual(self.makeQPD("lower_corners", offset_spots=" Right ").offset_metric_name,
                         "lower_corners_right")

    def test_invalid_spot_choices_are_rejected_before_camera_open(self):
        with mock.patch.object(ir, "Camera") as camera:
            with self.assertRaisesRegex(ValueError, "offset_spots"):
                self.makeQPD("lower_corners", offset_spots="middle")
            with self.assertRaisesRegex(ValueError, "euclidean"):
                self.makeQPD("euclidean", offset_spots="left")
            camera.assert_not_called()

    def test_startup_spot_choice_reaches_camera_and_scan_readout(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        self.assertIn(config.get("offset_spots"), ("both", "left", "right"))
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        config.setv("offset_metric", "lower_corners")
        config.setv("offset_spots", "left")
        config.setv("x_width", 101)
        config.setv("y_width", 201)
        module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        self.assertEqual(module.camera_functionality.getOffsetMetric(), "lower_corners_left")
        qpd = module.camera
        self.setSpots(qpd, (50, 60), (150, 60), right_good=False)
        messages = []
        thread = module.camera_functionality.scan_thread

        def receive(reading):
            messages.append(reading)
            thread.running = False

        thread.qpd_update_signal = types.SimpleNamespace(emit=receive)
        thread.run()
        expected = 0.1 * (math.hypot(50, 40) - math.hypot(50, 50))
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0]["is_good"])
        self.assertAlmostEqual(messages[0]["two_spot_offset"], expected)

    def test_startup_configuration_reaches_camera_and_scan_readout(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        config.setv("offset_metric", "lower_corners")
        config.setv("offset_spots", "both")
        config.setv("x_width", 101)
        config.setv("y_width", 201)
        module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        self.assertEqual(module.camera_functionality.getOffsetMetric(), "lower_corners")
        qpd = module.camera
        self.setSpots(qpd, (50, 60), (150, 60))
        messages = []
        thread = module.camera_functionality.scan_thread

        def receive(reading):
            messages.append(reading)
            thread.running = False

        thread.qpd_update_signal = types.SimpleNamespace(emit=receive)
        thread.run()
        expected = 0.1 * (math.hypot(50, 40) - math.hypot(50, 50))
        self.assertEqual(len(messages), 1)
        self.assertAlmostEqual(messages[0]["offset"], expected)
        self.assertAlmostEqual(messages[0]["two_spot_offset"], expected)


class CalibrationMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_camera_metric_must_match_calibration_in_all_calibrated_modes(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        configuration = parameters.config(parameter_file).get("modules.focuslock.configuration")
        configuration.setv("parameters.calibrated_z.offset_metric", "horizontal")
        configuration.setv("parameters.calibrated_z.calibration_points", "[[0, 1000], [10, -1000]]")
        view = focusLock.FocusLockView(configuration=configuration, module_name="focuslock")
        self.addCleanup(view.close)
        view.setEnabled(True)
        view.start()
        view.ui.modeComboBox.setCurrentText("Calibrated Z")
        qpd = types.SimpleNamespace(getParameter=lambda name: 20000, getOffsetMetric=lambda: "lower_corners")
        with mock.patch.object(view.lock_display, "setFunctionality"), mock.patch.object(
                view.lock_display, "haveAllFunctionalities", return_value=True):
            view.setFunctionality("qpd", qpd)
        calibrated_modes = [mode for mode in view.modes if isinstance(mode, lockModes.CalibratedZLockMode)]
        self.assertFalse(view.ui.lockButton.isEnabled())
        for mode in calibrated_modes:
            self.assertIsNone(mode.calibration)
            self.assertIn("lower_corners", mode.getLockButtonToolTip())

        settings = view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", "[[0, 1000], [10, -1000]]")
        settings.setv("calibrated_z.offset_metric", "lower_corners")
        view.newParameters(settings)
        self.assertTrue(view.ui.lockButton.isEnabled())
        for mode in calibrated_modes:
            self.assertTrue(mode.shouldEnableLockButton())
            self.assertEqual(mode.calibration[0].tolist(), [-1.0, 1.0])
            self.assertEqual(mode.calibration[1].tolist(), [10.0, 0.0])

    def test_one_spot_camera_needs_a_one_spot_calibration(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        configuration = parameters.config(parameter_file).get("modules.focuslock.configuration")
        configuration.setv("parameters.calibrated_z.offset_metric", "lower_corners")
        configuration.setv("parameters.calibrated_z.calibration_points", "[[0, 1000], [10, -1000]]")
        view = focusLock.FocusLockView(configuration=configuration, module_name="focuslock")
        self.addCleanup(view.close)
        view.setEnabled(True)
        view.start()
        qpd = types.SimpleNamespace(getParameter=lambda name: 20000, getOffsetMetric=lambda: "lower_corners_left")
        with mock.patch.object(view.lock_display, "setFunctionality"), mock.patch.object(
                view.lock_display, "haveAllFunctionalities", return_value=True):
            view.setFunctionality("qpd", qpd)
        calibrated_modes = [mode for mode in view.modes if isinstance(mode, lockModes.CalibratedZLockMode)]
        calibration_modes = [mode for mode in view.modes if isinstance(mode, lockModes.MotorizedZCalibrationMode)]
        self.assertTrue(calibrated_modes)
        # A new calibration is recorded under the one-spot name.
        for mode in calibration_modes:
            self.assertEqual(mode.qpd_offset_metric, "lower_corners_left")
        # A both-spot calibration is refused.
        for mode in calibrated_modes:
            self.assertIsNone(mode.calibration)
            self.assertIn("lower_corners_left", mode.getLockButtonToolTip())

        # A CSV recorded with the left spot is accepted.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        csv_file = Path(directory.name) / "left.csv"
        csv_file.write_text("z_um,offset_nm,valid,offset_metric\n"
                            "0,1000,1,lower_corners_left\n10,-1000,1,lower_corners_left\n")
        settings = view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", str(csv_file))
        settings.setv("calibrated_z.moving_average_window", 1)
        view.newParameters(settings)
        for mode in calibrated_modes:
            self.assertTrue(mode.shouldEnableLockButton())
            self.assertEqual(mode.calibration[1].tolist(), [10.0, 0.0])

        # A CSV recorded with the right spot is not.
        csv_file.write_text("z_um,offset_nm,valid,offset_metric\n"
                            "0,1000,1,lower_corners_right\n10,-1000,1,lower_corners_right\n")
        view.newParameters(settings)
        for mode in calibrated_modes:
            self.assertIsNone(mode.calibration)
