"""The optional Gaussian blur applied to the IR image before fitting."""

from pathlib import Path
import sys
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

needs_cv2 = unittest.skipIf(ir.cv2 is None, "OpenCV is not installed")
needs_storm_analysis = unittest.skipIf(saLPF is None, "storm-analysis is not installed")


def spot(shape, row, col, amplitude, sigma):
    rows, cols = numpy.mgrid[:shape[0], :shape[1]]
    return amplitude * numpy.exp(-0.5 * (((rows - row) / sigma) ** 2 + ((cols - col) / sigma) ** 2))


class BlurFunctionTests(unittest.TestCase):
    def setUp(self):
        self.image = (numpy.random.default_rng(0).random((101, 201)) * 200).astype(numpy.uint8)

    def test_size_check(self):
        self.assertEqual(ir.checkGaussianBlurSize(151), 151)
        self.assertEqual(ir.checkGaussianBlurSize(numpy.int64(31)), 31)
        self.assertEqual((ir.checkGaussianBlurSize(0), ir.checkGaussianBlurSize(1)), (0, 0))
        for size in (150, 2, -1, -151, 151.0, True, "151", None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "gaussian_blur_size"):
                ir.checkGaussianBlurSize(size)

    def test_kernel_size_151_is_sigma_23(self):
        self.assertAlmostEqual(ir.gaussianBlurSigma(151), 23.0)

    @needs_cv2
    def test_matches_cv2_gaussian_blur_of_a_float32_copy(self):
        original = self.image.copy()
        blurred = ir.gaussianBlur(self.image, 151)
        self.assertEqual(blurred.dtype, numpy.float32)
        expected = ir.cv2.GaussianBlur(self.image.astype(numpy.float32), (151, 151), 0)
        numpy.testing.assert_array_equal(blurred, expected)
        numpy.testing.assert_array_equal(self.image, original)

    def test_scipy_fallback_gives_the_same_blur(self):
        with mock.patch.object(ir, "cv2", None):
            blurred = ir.gaussianBlur(self.image, 151)
            self.assertEqual(blurred.dtype, numpy.float32)
            self.assertEqual(ir.checkGaussianBlurSize(151), 151)
        if ir.cv2 is not None:
            expected = ir.cv2.GaussianBlur(self.image.astype(numpy.float32), (151, 151), 0)
            numpy.testing.assert_allclose(blurred, expected, atol=1e-3)
        # A blur keeps the total signal.
        self.assertAlmostEqual(blurred.sum() / self.image.sum(), 1.0, places=2)

    def test_needs_opencv_or_scipy(self):
        with mock.patch.object(ir, "cv2", None), \
                mock.patch.dict(sys.modules, {"scipy": None, "scipy.ndimage": None}):
            with self.assertRaisesRegex(ValueError, "OpenCV"):
                ir.checkGaussianBlurSize(151)
            self.assertEqual(ir.checkGaussianBlurSize(0), 0)


class CameraBlurTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.offset_file = Path(directory.name) / "offset.txt"
        self.offset_file.write_text("0,0")
        for name, value in (("Camera", FakeCamera), ("saLPF", saLPF or mock.Mock())):
            patcher = mock.patch.object(ir, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def makeQPD(self, **kwds):
        return ir.CameraQPDSAFit(
            background=0, ini_file="unused.ini", offset_file=str(self.offset_file), pixel_clock=5,
            sigma=30.0, x_width=400, y_width=900, transpose=True,
            offset_metric="lower_corners", **kwds)

    def scanWithCapturedFitData(self, qpd):
        captured = []

        def doFit(data):
            captured.append(data)
            return [0, 0.0, 0.0]

        with mock.patch.object(qpd, "doFit", side_effect=doFit):
            power = qpd.singleQpdScan()[0]
        return power, captured[0]

    def test_blur_is_on_by_default_and_only_changes_the_fit_image(self):
        qpd = self.makeQPD()
        self.assertEqual(qpd.gaussian_blur_size, 151)
        raw = numpy.clip(spot((400, 900), 160, 700, 120, 12) + spot((400, 900), 230, 690, 100, 12), 0, 255)
        qpd.cam.data = raw.astype(numpy.uint8)
        power, fit_data = self.scanWithCapturedFitData(qpd)
        numpy.testing.assert_allclose(fit_data, ir.gaussianBlur(qpd.cam.data, 151))
        self.assertLess(fit_data.max(), 0.6 * qpd.cam.data.max())
        # The unblurred image is kept, and the sum signal is unchanged.
        numpy.testing.assert_array_equal(qpd.image, qpd.cam.data)
        unblurred = self.makeQPD(gaussian_blur_size=0)
        unblurred.cam.data = qpd.cam.data.copy()
        unblurred_power, unblurred_fit_data = self.scanWithCapturedFitData(unblurred)
        self.assertEqual(power, unblurred_power)
        numpy.testing.assert_array_equal(unblurred_fit_data, qpd.cam.data)
        self.assertIsNot(unblurred_fit_data, unblurred.image)

    def test_bad_size_is_rejected_before_the_camera_opens(self):
        with mock.patch.object(ir, "Camera") as camera:
            with self.assertRaisesRegex(ValueError, "odd"):
                self.makeQPD(gaussian_blur_size=150)
            camera.assert_not_called()

    def test_startup_setting_reaches_the_camera(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        self.assertEqual(config.get("gaussian_blur_size"), 151)
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        config.setv("gaussian_blur_size", 0)
        with mock.patch.object(ir, "saLPF", mock.Mock()):
            module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        self.assertEqual(module.camera.gaussian_blur_size, 0)

    @needs_storm_analysis
    def test_blur_merges_a_doublet_into_one_fitted_spot(self):
        # Two equally bright spots 70 px apart in each half. Unblurred, the
        # sigma 30 fit does not converge on such a pair. Blurred, it fits
        # one merged spot between them.
        height, width = 400, 900
        image = (spot((height, width), 165, 230, 130, 15) + spot((height, width), 235, 220, 130, 15) +
                 spot((height, width), 165, 680, 130, 15) + spot((height, width), 235, 670, 130, 15))
        image = numpy.clip(image + numpy.random.default_rng(5).normal(0, 2, image.shape), 0, 255).astype(numpy.uint8)
        with mock.patch.object(ir, "saLPF", saLPF):
            for blur, should_fit in ((151, True), (0, False)):
                with self.subTest(gaussian_blur_size=blur):
                    qpd = self.makeQPD(gaussian_blur_size=blur, spots_per_side=1)
                    qpd.cam.data = image
                    result = qpd.qpdScan(reps=1, include_fit_details=True)
                    self.assertEqual(result[2], should_fit)
                    if should_fit:
                        self.assertAlmostEqual(qpd.half_y + qpd.x_off1, 200, delta=3)
                        self.assertAlmostEqual(qpd.half_y + qpd.x_off2, 200, delta=3)
                        self.assertIsNotNone(result[4])
                    qpd.fit_hl.cleanup()
                    qpd.fit_hr.cleanup()


class BlurredDisplayTests(unittest.TestCase):
    """Showing the blurred fit image on the IR display."""

    @classmethod
    def setUpClass(cls):
        from PyQt5 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.offset_file = Path(directory.name) / "offset.txt"
        self.offset_file.write_text("0,0")
        for name, value in (("Camera", FakeCamera), ("saLPF", mock.Mock())):
            patcher = mock.patch.object(ir, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.raw = numpy.clip(spot((400, 900), 160, 700, 120, 12) + spot((400, 900), 230, 690, 100, 12) +
                              spot((400, 900), 190, 230, 90, 12), 0, 255).astype(numpy.uint8)

    def makeQPD(self, **kwds):
        qpd = ir.CameraQPDSAFit(
            background=0, ini_file="unused.ini", offset_file=str(self.offset_file), pixel_clock=5,
            sigma=30.0, x_width=400, y_width=900, transpose=True, offset_metric="lower_corners", **kwds)
        qpd.cam.data = self.raw.copy()
        return qpd

    def scan(self, qpd):
        with mock.patch.object(qpd, "doFit", return_value=[0, 0.0, 0.0]):
            qpd.singleQpdScan()

    def test_blurred_image_is_shown_by_default(self):
        qpd = self.makeQPD()
        self.assertTrue(qpd.display_blurred_image)
        self.scan(qpd)
        self.assertTrue(qpd.displayImageIsBlurred())
        self.assertEqual(qpd.getImage()[0].max(), 255)

    def test_unblurred_image_can_be_shown(self):
        qpd = self.makeQPD(display_blurred_image=False)
        self.scan(qpd)
        self.assertIs(qpd.getImage()[0], qpd.image)
        self.assertFalse(qpd.displayImageIsBlurred())

    def test_blurred_image_is_shown_scaled_from_zero_to_its_maximum(self):
        qpd = self.makeQPD(display_blurred_image=True)
        # Nothing has been fit yet, so the unblurred image is shown.
        self.assertIs(qpd.getImage()[0], qpd.image)
        self.scan(qpd)
        self.assertTrue(qpd.displayImageIsBlurred())
        blurred = ir.gaussianBlur(self.raw, 151)
        self.assertAlmostEqual(qpd.getFitImageMax(), float(blurred.max()), places=3)
        self.assertLess(qpd.getFitImageMax(), 0.6 * self.raw.max())
        shown = qpd.getImage()[0]
        self.assertEqual((shown.dtype, shown.shape), (numpy.uint8, self.raw.shape))
        self.assertTrue(shown.flags["C_CONTIGUOUS"])
        self.assertEqual(shown.max(), 255)
        numpy.testing.assert_array_equal(
            shown, numpy.clip(numpy.rint(blurred * (255.0 / blurred.max())), 0, 255).astype(numpy.uint8))
        # The blurred image's peak is shown at full brightness.
        self.assertEqual(shown[numpy.unravel_index(blurred.argmax(), blurred.shape)], 255)

    def test_dark_frame_and_blur_off(self):
        qpd = self.makeQPD(display_blurred_image=True)
        qpd.cam.data = numpy.zeros_like(self.raw)
        self.scan(qpd)
        numpy.testing.assert_array_equal(qpd.getImage()[0], 0)
        qpd = self.makeQPD(display_blurred_image=True, gaussian_blur_size=0)
        self.scan(qpd)
        self.assertFalse(qpd.displayImageIsBlurred())
        self.assertIs(qpd.getImage()[0], qpd.image)

    def test_module_setting_toggle_and_scan_thread_output(self):
        parameter_file = Path(__file__).resolve().parents[2] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
        module_params = parameters.config(parameter_file).get("modules.uc480_camera")
        config = module_params.get("configuration")
        self.assertIs(config.get("display_blurred_image"), True)
        config.setv("offset_file", str(self.offset_file))
        config.setv("background_image", "")
        module = ucScientificCameraModule.UC480Camera(module_name="uc480_camera", module_params=module_params)
        functionality, camera = module.camera_functionality, module.camera
        self.assertTrue(camera.display_blurred_image)
        functionality.toggleBlurredImage()
        self.assertFalse(camera.display_blurred_image)
        functionality.toggleBlurredImage()
        self.assertTrue(camera.display_blurred_image)

        camera.cam.data = self.raw.copy()
        thread = functionality.scan_thread
        messages = []

        def receive(reading):
            messages.append(reading)
            thread.running = False

        thread.qpd_update_signal = mock.Mock(emit=receive)
        with mock.patch.object(camera, "doFit", return_value=[0, 0.0, 0.0]):
            thread.run()
        self.assertTrue(messages[0]["image_is_blurred"])
        self.assertAlmostEqual(messages[0]["blurred_max"], camera.getFitImageMax())
        self.assertEqual(messages[0]["image"].max(), 255)

        functionality.toggleBlurredImage()
        self.assertFalse(camera.display_blurred_image)
        messages.clear()
        with mock.patch.object(camera, "doFit", return_value=[0, 0.0, 0.0]):
            thread.run()
        self.assertFalse(messages[0]["image_is_blurred"])
        self.assertIsNone(messages[0]["blurred_max"])

    def test_display_widget_key_and_label(self):
        from PyQt5 import QtCore, QtGui
        import storm_control.hal4000.focusLock.lockDisplay as lockDisplay
        widget = lockDisplay.QQPDCamDisplay()
        self.addCleanup(widget.deleteLater)
        widget.resize(200, 200)
        widget.functionality = mock.Mock()
        update = {"image": self.raw, "sigma": 30.0, "x_off1": 1.0, "y_off1": 1.0,
                  "x_off2": 1.0, "y_off2": 1.0}

        def yellowPixels():
            image = widget.grab().toImage()
            return sum(1 for x in range(0, 90) for y in range(0, 20)
                       if QtGui.QColor(image.pixel(x, y)).getRgb()[:3] == (255, 255, 0))

        widget.handleQPDUpdate(dict(update))
        self.assertFalse(widget.image_is_blurred)
        self.assertEqual(yellowPixels(), 0)
        widget.handleQPDUpdate(dict(update, image_is_blurred=True, blurred_max=37.4))
        self.assertTrue(widget.image_is_blurred)
        self.assertEqual(widget.blurred_max, 37.4)
        self.assertGreater(yellowPixels(), 0)

        # The b key switches views, only in adjust mode.
        press = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_B, QtCore.Qt.NoModifier)
        widget.keyPressEvent(press)
        widget.functionality.toggleBlurredImage.assert_not_called()
        widget.adjust_mode = True
        widget.keyPressEvent(press)
        widget.functionality.toggleBlurredImage.assert_called_once_with()
        self.assertIn("<b>", widget.tooltips[1])
