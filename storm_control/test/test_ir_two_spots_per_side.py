"""Choosing between a spot and its reflected double in each half of the IR image."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy

import storm_control.sc_hardware.utility.lock_peak_choice as choice
# Imported first: it stands in for the Windows-only Thorlabs SDK when needed.
from storm_control.test.test_ir_camera_offset_metrics import FakeCamera, ir
from storm_control.sc_hardware.thorlabs import ucScientificCameraModule
from storm_control.sc_library import parameters

try:
    import storm_control.sc_hardware.utility.sa_lock_peak_finder as saLPF
except ImportError:
    saLPF = None

try:
    import storm_control.sc_hardware.utility.corr_lock_c2dg as cl2DG
except (ImportError, OSError):
    cl2DG = None

needs_storm_analysis = unittest.skipIf(saLPF is None, "storm-analysis is not installed")
needs_correlation_fitter = unittest.skipIf(cl2DG is None, "the correlation fitter is not available")


def spot(shape, row, col, amplitude, sigma):
    rows, cols = numpy.mgrid[:shape[0], :shape[1]]
    return amplitude * numpy.exp(-0.5 * (((rows - row) / sigma) ** 2 + ((cols - col) / sigma) ** 2))


def doubleSpot(shape, upper, lower, upper_amplitude, lower_amplitude, sigma=12, seed=0):
    image = spot(shape, *upper, upper_amplitude, sigma) + spot(shape, *lower, lower_amplitude, sigma)
    noise = numpy.random.default_rng(seed).normal(0, 2, shape)
    return numpy.clip(image + noise, 0, 255)


class ChoosePeakTests(unittest.TestCase):
    def test_one_spot_per_side_is_the_brightest(self):
        self.assertEqual(choice.choosePeak([10, 50], [12.0, 10.0], spots=1), 0)
        self.assertEqual(choice.choosePeak([50], [3.0], spots=2), 0)

    def test_comparable_spots_use_the_lower_one(self):
        # Rows grow downwards, so the larger row is the lower spot.
        self.assertEqual(choice.choosePeak([10, 50], [14.0, 10.0], spots=2), 1)
        self.assertEqual(choice.choosePeak([50, 10], [14.0, 10.0], spots=2), 0)
        self.assertEqual(choice.choosePeak([10, 50], [10.0, 14.0], spots=2), 1)
        # Exactly 1.5 times as bright still counts as comparable.
        self.assertEqual(choice.choosePeak([10, 50], [15.0, 10.0], spots=2), 1)

    def test_a_much_brighter_spot_wins_wherever_it_is(self):
        self.assertEqual(choice.choosePeak([10, 50], [15.1, 10.0], spots=2), 0)
        self.assertEqual(choice.choosePeak([10, 50], [30.0, 10.0], spots=2, brightness_ratio=2.0), 0)
        self.assertEqual(choice.choosePeak([10, 50], [19.0, 10.0], spots=2, brightness_ratio=2.0), 1)

    def test_baseline_is_removed_before_comparing(self):
        # Raw heights 25 vs 18 look comparable (1.39x), but above a
        # background of 10 they are 15 vs 8 (1.9x).
        self.assertEqual(choice.choosePeak([10, 50], [25.0, 18.0], spots=2), 1)
        self.assertEqual(choice.choosePeak([10, 50], [25.0, 18.0], spots=2, baseline=10.0), 0)
        # A second peak at or below the background is never comparable.
        self.assertEqual(choice.choosePeak([10, 50], [25.0, 10.0], spots=2, baseline=10.0), 0)

    def test_only_the_two_brightest_spots_are_compared(self):
        self.assertEqual(choice.choosePeak([10, 90, 50], [14.0, 2.0, 10.0], spots=2), 2)

    def test_settings_are_checked(self):
        self.assertEqual(choice.checkSpotChoice(2, "1.5"), (2, 1.5))
        for spots in (0, 3, 1.5, True, "2"):
            with self.subTest(spots=spots), self.assertRaisesRegex(ValueError, "spots_per_side"):
                choice.checkSpotChoice(spots, 1.5)
        for ratio in (0.9, -1, float("nan"), float("inf"), "x", None):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "spot_brightness_ratio"):
                choice.checkSpotChoice(2, ratio)


@needs_storm_analysis
class StormAnalysisFinderTests(unittest.TestCase):
    shape = (400, 450)
    upper = (165, 240)
    lower = (235, 230)

    def fitRow(self, image, **kwds):
        finder = saLPF.LockPeakFinder(offset=5.0, sigma=17, threshold=10, **kwds)
        self.addCleanup(finder.cleanup)
        row, col, ok = finder.findFitPeak(image)
        self.assertTrue(ok)
        return row

    def test_comparable_double_fits_the_lower_spot(self):
        image = doubleSpot(self.shape, self.upper, self.lower, 65, 50)
        self.assertAlmostEqual(self.fitRow(image, spots=2), self.lower[0], delta=1.0)
        # The old behaviour fits the brighter, upper spot.
        self.assertAlmostEqual(self.fitRow(image, spots=1), self.upper[0], delta=1.0)
        # Finders keep fitting the brightest spot unless asked otherwise.
        self.assertAlmostEqual(self.fitRow(image), self.upper[0], delta=1.0)

    def test_much_brighter_upper_spot_is_fit(self):
        image = doubleSpot(self.shape, self.upper, self.lower, 100, 50)
        self.assertAlmostEqual(self.fitRow(image, spots=2), self.upper[0], delta=1.0)
        self.assertAlmostEqual(self.fitRow(image, spots=2, brightness_ratio=2.5), self.lower[0], delta=1.0)

    def test_brighter_lower_spot_and_single_spot(self):
        image = doubleSpot(self.shape, self.upper, self.lower, 30, 70)
        self.assertAlmostEqual(self.fitRow(image, spots=2), self.lower[0], delta=1.0)
        single = numpy.clip(spot(self.shape, *self.upper, 60, 12)
                            + numpy.random.default_rng(1).normal(0, 2, self.shape), 0, 255)
        self.assertAlmostEqual(self.fitRow(single, spots=2), self.upper[0], delta=1.0)


@needs_correlation_fitter
class CorrelationFitterTests(unittest.TestCase):
    shape = (400, 450)

    def fitRow(self, image, **kwds):
        fitter = cl2DG.CorrLockFitter(roi_size=51, sigma=17, threshold=10, **kwds)
        self.addCleanup(fitter.cleanup)
        row, col, ok = fitter.findFitPeak(image)
        self.assertTrue(ok)
        return row

    def test_comparable_double_fits_the_lower_spot(self):
        image = doubleSpot(self.shape, (165, 240), (235, 230), 65, 50)
        self.assertAlmostEqual(self.fitRow(image, spots=2), 235, delta=1.5)
        self.assertAlmostEqual(self.fitRow(image), 165, delta=1.5)
        image = doubleSpot(self.shape, (165, 240), (235, 230), 100, 50)
        self.assertAlmostEqual(self.fitRow(image, spots=2), 165, delta=1.5)


class CameraSettingsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.offset_file = Path(directory.name) / "offset.txt"
        self.offset_file.write_text("0,0")
        patcher = mock.patch.object(ir, "Camera", FakeCamera)
        patcher.start()
        self.addCleanup(patcher.stop)

    def makeQPD(self, **kwds):
        # These tests check the two-spot choice, so the pre-fit blur is off.
        kwds.setdefault("gaussian_blur_size", 0)
        return ir.CameraQPDSAFit(
            background=0, ini_file="unused.ini", offset_file=str(self.offset_file), pixel_clock=5,
            sigma=17.0, x_width=400, y_width=900, transpose=True,
            offset_metric="lower_corners", **kwds)

    def test_two_spots_per_side_is_the_default_and_reaches_the_finders(self):
        finder_module = mock.Mock()
        with mock.patch.object(ir, "saLPF", finder_module):
            qpd = self.makeQPD()
            self.assertEqual((qpd.spots_per_side, qpd.spot_brightness_ratio), (2, 1.5))
            finder_module.LockPeakFinder.return_value.findFitPeak.return_value = (0, 0, False)
            qpd.doFit(qpd.cam.data.astype(float))
            for call in finder_module.LockPeakFinder.call_args_list:
                self.assertEqual((call.kwargs["spots"], call.kwargs["brightness_ratio"]), (2, 1.5))
            self.assertEqual(finder_module.LockPeakFinder.call_count, 2)

            qpd = self.makeQPD(spots_per_side=1, spot_brightness_ratio=2.0)
            finder_module.reset_mock()
            qpd.doFit(qpd.cam.data.astype(float))
            self.assertEqual(finder_module.LockPeakFinder.call_args.kwargs["spots"], 1)
            self.assertEqual(finder_module.LockPeakFinder.call_args.kwargs["brightness_ratio"], 2.0)

    def test_bad_settings_are_rejected_before_the_camera_opens(self):
        with mock.patch.object(ir, "Camera") as camera:
            with self.assertRaisesRegex(ValueError, "spots_per_side"):
                self.makeQPD(spots_per_side=3)
            with self.assertRaisesRegex(ValueError, "spot_brightness_ratio"):
                self.makeQPD(spot_brightness_ratio=0.5)
            camera.assert_not_called()

    def test_startup_settings_reach_the_camera(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        self.assertEqual((config.get("spots_per_side"), config.get("spot_brightness_ratio")), (2, 1.5))
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        config.setv("spot_brightness_ratio", 1.8)
        with mock.patch.object(ir, "saLPF", mock.Mock()):
            module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        self.assertEqual((module.camera.spots_per_side, module.camera.spot_brightness_ratio), (2, 1.8))

    @needs_storm_analysis
    def test_lock_offset_uses_the_lower_spot_of_a_comparable_double(self):
        with mock.patch.object(ir, "saLPF", saLPF):
            qpd = self.makeQPD(offset_spots="right")
            self.addCleanup(lambda: qpd.fit_hl is not None and (qpd.fit_hl.cleanup(), qpd.fit_hr.cleanup()))
            height, width = qpd.cam.data.shape
            self.assertEqual((height, width), (400, 900))
            upper, lower = (160, 700), (230, 690)
            image = numpy.zeros((height, width))
            image[:, 450:] = doubleSpot((height, 450), (upper[0], upper[1] - 450),
                                        (lower[0], lower[1] - 450), 65, 50, seed=3)
            image[:, :450] = doubleSpot((height, 450), (150, 200), (220, 215), 60, 50, seed=4)
            qpd.cam.data = image.astype(numpy.uint8)
            power, n_good, offset, has_new_frame, two_spot_offset = qpd.qpdScan(reps=1, include_fit_details=True)
            self.assertIsNotNone(two_spot_offset)
            fit_row, fit_col = qpd.half_y + qpd.x_off2, qpd.half_x + qpd.y_off2
            self.assertAlmostEqual(fit_row, lower[0], delta=1.0)
            self.assertAlmostEqual(fit_col, lower[1], delta=1.0)
            expected = numpy.hypot(width - 1 - fit_col, height - 1 - fit_row) - qpd.zero_dist
            self.assertAlmostEqual(two_spot_offset, expected, places=6)
            # The left half picks its lower spot too (shown on the display).
            self.assertAlmostEqual(qpd.half_y + qpd.x_off1, 220, delta=1.0)
