"""How close to the image edges a focus-lock spot may be and still be fit."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy

# Imported first: it stands in for the Windows-only Thorlabs SDK when needed.
from storm_control.test.test_ir_camera_offset_metrics import FakeCamera, ir
from storm_control.sc_hardware.thorlabs import ucScientificCameraModule
from storm_control.sc_library import parameters

try:
    import storm_control.sc_hardware.utility.sa_lock_peak_finder as saLPF
except ImportError:
    saLPF = None

needs_storm_analysis = unittest.skipIf(saLPF is None, "storm-analysis is not installed")


def spot(shape, row, col, amplitude, sigma):
    rows, cols = numpy.mgrid[:shape[0], :shape[1]]
    return amplitude * numpy.exp(-0.5 * (((rows - row) / sigma) ** 2 + ((cols - col) / sigma) ** 2))


def noisy(image, seed=0):
    return numpy.clip(image + numpy.random.default_rng(seed).normal(0, 2, image.shape), 0, 255)


class MarginCheckTests(unittest.TestCase):
    def test_margin_in_sigmas_is_checked(self):
        self.assertEqual(ir.checkFitEdgeMargin(2), 2.0)
        self.assertEqual(ir.checkFitEdgeMargin("3.5"), 3.5)
        for margin in (1.9, 0, -2, float("nan"), float("inf"), "x", None):
            with self.subTest(margin=margin), self.assertRaisesRegex(ValueError, "fit_edge_margin"):
                ir.checkFitEdgeMargin(margin)


@needs_storm_analysis
class FinderMarginTests(unittest.TestCase):
    sigma = 27
    shape = (500, 600)

    def fit(self, row, **kwds):
        image = noisy(spot(self.shape, row, 300, 150, 15), seed=row)
        finder = saLPF.LockPeakFinder(offset=5.0, sigma=self.sigma, threshold=10, **kwds)
        self.addCleanup(finder.cleanup)
        return finder.findFitPeak(image)

    def test_two_sigma_margin_fits_spots_near_the_edge(self):
        for row in (56, 70, 100):
            with self.subTest(row=row):
                fit_row, fit_col, ok = self.fit(row, margin=2 * self.sigma)
                self.assertTrue(ok)
                self.assertAlmostEqual(fit_row, row, delta=1.0)

    def test_default_margin_is_still_four_sigma(self):
        # Other focus-lock cameras use the finder without a margin.
        self.assertFalse(self.fit(100)[2])
        self.assertTrue(self.fit(112)[2])

    def test_margin_is_never_less_than_half_the_fit_window(self):
        self.assertFalse(self.fit(40, margin=10)[2])
        self.assertTrue(self.fit(56, margin=10)[2])


class CameraMarginTests(unittest.TestCase):
    sigma = 27.0

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.offset_file = Path(directory.name) / "offset.txt"
        self.offset_file.write_text("0,0")
        patcher = mock.patch.object(ir, "Camera", FakeCamera)
        patcher.start()
        self.addCleanup(patcher.stop)

    def makeQPD(self, **kwds):
        # Margins in full-resolution pixels (fit_subsample divides them).
        kwds.setdefault("fit_subsample", 1)
        return ir.CameraQPDSAFit(
            background=0, ini_file="unused.ini", offset_file=str(self.offset_file), pixel_clock=5,
            sigma=self.sigma, x_width=500, y_width=1200, transpose=True,
            offset_metric="lower_corners", **kwds)

    def test_default_two_sigma_reaches_the_finders(self):
        finder_module = mock.Mock()
        finder_module.LockPeakFinder.return_value.findFitPeak.return_value = (0, 0, False)
        with mock.patch.object(ir, "saLPF", finder_module):
            qpd = self.makeQPD()
            self.assertEqual(qpd.fit_edge_margin, 2.0)
            qpd.doFit(qpd.cam.data.astype(float))
            self.assertEqual(finder_module.LockPeakFinder.call_count, 2)
            for call in finder_module.LockPeakFinder.call_args_list:
                self.assertEqual(call.kwargs["margin"], 2 * self.sigma)

            finder_module.reset_mock()
            qpd = self.makeQPD(fit_edge_margin=4)
            qpd.doFit(qpd.cam.data.astype(float))
            self.assertEqual(finder_module.LockPeakFinder.call_args.kwargs["margin"], 4 * self.sigma)

    def test_bad_margin_is_rejected_before_the_camera_opens(self):
        with mock.patch.object(ir, "Camera") as camera, mock.patch.object(ir, "saLPF", mock.Mock()):
            with self.assertRaisesRegex(ValueError, "fit_edge_margin"):
                self.makeQPD(fit_edge_margin=1)
            camera.assert_not_called()

    def test_startup_setting_reaches_the_camera(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        self.assertEqual(config.get("fit_edge_margin"), 2.0)
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        config.setv("fit_edge_margin", 3.0)
        with mock.patch.object(ir, "saLPF", mock.Mock()):
            module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        self.assertEqual(module.camera.fit_edge_margin, 3.0)

    @needs_storm_analysis
    def test_spots_near_the_top_edge_lock_with_two_sigma_but_not_four(self):
        # Your crop: 1200 x 500 after transposing, halves 600 pixels wide.
        height, width = 500, 1200
        image = noisy(spot((height, width), 65, 300, 150, 15) + spot((height, width), 65, 900, 150, 15), seed=7)
        with mock.patch.object(ir, "saLPF", saLPF):
            for margin, should_fit in ((2.0, True), (4.0, False)):
                with self.subTest(fit_edge_margin=margin):
                    qpd = self.makeQPD(fit_edge_margin=margin)
                    self.assertEqual(qpd.cam.data.shape, (height, width))
                    qpd.cam.data = image.astype(numpy.uint8)
                    result = qpd.qpdScan(reps=1, include_fit_details=True)
                    self.assertEqual(result[2], should_fit)
                    if should_fit:
                        self.assertAlmostEqual(qpd.half_y + qpd.x_off1, 65, delta=1.5)
                        self.assertAlmostEqual(qpd.half_y + qpd.x_off2, 65, delta=1.5)
                    qpd.fit_hl.cleanup()
                    qpd.fit_hr.cleanup()
