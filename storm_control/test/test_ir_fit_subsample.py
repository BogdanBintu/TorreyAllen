"""Fitting a block-averaged copy of the blurred IR image (fit_subsample)."""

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


def blurredFrame(shape, spots, seed=0):
    image = sum(spot(shape, row, col, amplitude, 12) for row, col, amplitude in spots)
    image = numpy.clip(image + numpy.random.default_rng(seed).normal(0, 2, shape), 0, 255)
    return ir.gaussianBlur(image, 151)


class SubsampleTests(unittest.TestCase):
    def test_factor_is_checked(self):
        self.assertEqual(ir.checkFitSubsample(5, 35.0), 5)
        self.assertEqual(ir.checkFitSubsample(numpy.int64(1), 35.0), 1)
        self.assertEqual(ir.checkFitSubsample(17, 35.0), 17)
        for factor in (0, -1, 2.5, True, "5", None):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "whole number"):
                ir.checkFitSubsample(factor, 35.0)
        with self.assertRaisesRegex(ValueError, "too large"):
            ir.checkFitSubsample(10, 15.0)
        # Without the blur the factor is not used, so sigma does not limit it.
        self.assertEqual(ir.checkFitSubsample(10, 3.0, blurred=False), 10)

    def test_block_average_and_coordinates(self):
        inner = mock.Mock()
        inner.findFitPeak.return_value = [1.0, 2.5, True]
        fitter = ir.SubsampledFitter(inner, 5)
        image = numpy.arange(12 * 18, dtype=float).reshape(12, 18)
        row, col, status = fitter.findFitPeak(image)
        small = inner.findFitPeak.call_args.args[0]
        # 12 x 18 keeps complete 5 x 5 blocks only: 2 x 3.
        self.assertEqual(small.shape, (2, 3))
        self.assertAlmostEqual(small[1, 2], image[5:10, 10:15].mean())
        # Small pixel i is centred on full pixel 5 i + 2.
        self.assertEqual((row, col, status), (7.0, 14.5, True))
        fitter.cleanup()
        inner.cleanup.assert_called_once_with()

    @needs_storm_analysis
    def test_subsampled_fit_matches_the_spot_and_the_full_resolution_fit(self):
        shape = (380, 516)
        rng = numpy.random.default_rng(3)
        for index in range(6):
            row, col = rng.uniform(110, 270), rng.uniform(110, 400)
            image = blurredFrame(shape, [(row, col, 120)], seed=index)
            results = []
            for factor in (1, 5):
                sigma = 35.0 / factor
                finder = saLPF.LockPeakFinder(offset=5.0, sigma=sigma, threshold=2, spots=2, margin=2 * sigma)
                fitter = ir.SubsampledFitter(finder, factor) if factor > 1 else finder
                results.append(fitter.findFitPeak(image))
                fitter.cleanup()
            for fit_row, fit_col, ok in results:
                with self.subTest(index=index):
                    self.assertTrue(ok)
                    self.assertAlmostEqual(fit_row, row, delta=1.0)
                    self.assertAlmostEqual(fit_col, col, delta=1.0)


class CameraSubsampleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.offset_file = Path(directory.name) / "offset.txt"
        self.offset_file.write_text("0,0")
        patcher = mock.patch.object(ir, "Camera", FakeCamera)
        patcher.start()
        self.addCleanup(patcher.stop)

    def makeQPD(self, cls=None, **kwds):
        return (cls or ir.CameraQPDSAFit)(
            background=0, ini_file="unused.ini", offset_file=str(self.offset_file), pixel_clock=5,
            sigma=35.0, x_width=380, y_width=1032, transpose=True, offset_metric="lower_corners", **kwds)

    def fitWithMockFinder(self, **kwds):
        finder_module = mock.Mock()
        finder_module.LockPeakFinder.return_value.findFitPeak.return_value = (0, 0, False)
        with mock.patch.object(ir, "saLPF", finder_module):
            qpd = self.makeQPD(**kwds)
            qpd.doFit(qpd.cam.data.astype(float))
        return qpd, finder_module.LockPeakFinder

    def test_default_subsamples_by_five_with_the_blur(self):
        qpd, finder = self.fitWithMockFinder()
        self.assertEqual((qpd.fit_subsample, qpd.fitScale()), (5, 5))
        self.assertEqual(finder.call_count, 2)
        for call in finder.call_args_list:
            self.assertEqual(call.kwargs["sigma"], 7.0)
            self.assertEqual(call.kwargs["margin"], 14.0)
        self.assertIsInstance(qpd.fit_hl, ir.SubsampledFitter)
        self.assertEqual(qpd.fit_hr.factor, 5)

    def test_full_resolution_without_the_blur_or_with_factor_one(self):
        for kwds in ({"gaussian_blur_size": 0}, {"fit_subsample": 1}):
            with self.subTest(**kwds):
                qpd, finder = self.fitWithMockFinder(**kwds)
                self.assertEqual(qpd.fitScale(), 1)
                self.assertEqual(finder.call_args.kwargs["sigma"], 35.0)
                self.assertNotIsInstance(qpd.fit_hl, ir.SubsampledFitter)

    def test_correlation_fitter_is_subsampled_too(self):
        corr_module = mock.Mock()
        corr_module.CorrLockFitter.return_value.findFitPeak.return_value = (0, 0, False)
        with mock.patch.object(ir, "cl2DG", corr_module):
            qpd = self.makeQPD(cls=ir.CameraQPDCorrFit)
            qpd.doFit(qpd.cam.data.astype(float))
        call = corr_module.CorrLockFitter.call_args
        self.assertEqual((call.kwargs["sigma"], call.kwargs["roi_size"]), (7.0, 21))
        self.assertIsInstance(qpd.fit_hl, ir.SubsampledFitter)

    def test_too_large_factor_is_rejected_before_the_camera_opens(self):
        with mock.patch.object(ir, "Camera") as camera, mock.patch.object(ir, "saLPF", mock.Mock()):
            with self.assertRaisesRegex(ValueError, "fit_subsample"):
                self.makeQPD(fit_subsample=20)
            camera.assert_not_called()

    def test_startup_setting_reaches_the_camera(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        self.assertEqual(config.get("fit_subsample"), 5)
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        config.setv("fit_subsample", 3)
        with mock.patch.object(ir, "saLPF", mock.Mock()):
            module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        self.assertEqual(module.camera.fit_subsample, 3)

    @needs_storm_analysis
    def test_lock_offset_is_the_same_with_and_without_subsampling(self):
        height, width = 380, 1032
        raw = sum(spot((height, width), row, col, amplitude, 12)
                  for row, col, amplitude in ((171.3, 263.7, 110), (188.6, 774.2, 120)))
        raw = numpy.clip(raw + numpy.random.default_rng(9).normal(0, 2, raw.shape), 0, 255).astype(numpy.uint8)
        offsets, centres = [], []
        with mock.patch.object(ir, "saLPF", saLPF):
            for factor in (5, 1):
                qpd = self.makeQPD(fit_subsample=factor, spots_per_side=1)
                self.assertEqual(qpd.cam.data.shape, (height, width))
                qpd.cam.data = raw
                result = qpd.qpdScan(reps=1, include_fit_details=True)
                self.assertTrue(result[2])
                offsets.append(result[4])
                centres.append((qpd.half_y + qpd.x_off1, qpd.half_x + qpd.y_off1,
                                qpd.half_y + qpd.x_off2, qpd.half_x + qpd.y_off2))
                qpd.fit_hl.cleanup()
                qpd.fit_hr.cleanup()
        self.assertAlmostEqual(offsets[0], offsets[1], delta=1.0)
        numpy.testing.assert_allclose(centres[0], centres[1], atol=1.0)
        numpy.testing.assert_allclose(centres[0], (171.3, 263.7, 188.6, 774.2), atol=1.0)
