"""Predictive Z Image tests. No camera, TCP server or physical motion."""
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np
from PyQt5 import QtCore

from storm_control.dave import daveActions
from storm_control.hal4000.camera.frame import Frame
from storm_control.hal4000.focusLock import focusLock, imageFocus as im, predictiveZ as p
from storm_control.hal4000.halLib import halMessage
from storm_control.hal4000.tcpControl import tcpControl
from storm_control.sc_library import parameters, tcpMessage
from storm_control.test import test_predictive_z as predictive
from storm_control.test import test_tiger_motorized_focus_lock as motor
from xml.etree import ElementTree


class Camera(QtCore.QObject):
    newFrame = QtCore.pyqtSignal(object)


def peak(best, floor=.2, n=40):
    x = np.arange(n) - best
    return floor + (1 - floor) * np.exp(-x**2 / 60.)


class NumericsTests(unittest.TestCase):
    def test_metric_matches_offline_get_stds(self):
        # The offline function subsamples and squares the sqrt-encoded movie.
        root = np.random.default_rng(0).integers(5, 250, (300, 400)).astype(np.float32)
        a = (root**2)[::5, ::5]
        expected = np.std(a - cv2.GaussianBlur(a, (51, 51), 0))
        self.assertAlmostEqual(im.focus_std((root**2).astype(np.uint16)[::5, ::5], 51), expected, places=2)
        import scipy.ndimage
        with mock.patch.object(im, "cv2", None), mock.patch.object(im, "scipy", scipy, create=True):
            self.assertAlmostEqual(im.focus_std(a, 51) / expected, 1., places=4)

    def test_best_focus(self):
        cfg = im.ImageSettings()
        best, low = im.best_focus(peak(15.), cfg)
        self.assertAlmostEqual(best, 15., places=2)
        self.assertLess(low, .3)
        self.assertGreater(im.best_focus(peak(15., floor=.8), cfg)[1], .75)
        self.assertEqual(im.best_focus([1., math.nan, 2.], cfg), (None, None))
        self.assertEqual(im.best_focus([0., 0.], cfg), (None, None))

    def model(self, **kwds):
        model = im.ImagePredictor(p.Settings(), -1, im.ImageSettings(**kwds))
        model.curve = p.Calibration(0., 1., np.array([0., -10.]))
        for x in (-400, 0, 400):
            for y in (-400, 0, 400):
                model.surface.append((x, y, 40., 0.))
        model.surface.append((200, 200, 40., 0.))
        return model

    def test_image_takes_over_with_enough_fields_and_ignores_target(self):
        model = self.model()
        for i, (x, y) in enumerate([(-300, 0), (0, -300), (300, 0), (0, 300)]):
            self.assertAlmostEqual(model.predict(0, 0, .1), 39.)
            self.assertEqual((model.plan.source, model.plan.neighbors), ("IR", i))
            model.addFocus(x, y, 48. + x / 100., 40.)
        for target in (0., .1):
            self.assertAlmostEqual(model.predict(0, 0, target), 48.)
            self.assertEqual(model.plan.source, "image")
        self.assertAlmostEqual(model.predict(100, 0, 0.), 49., places=3)
        # Beyond the image radius the IR surface is used again.
        model.surface.extend((5000 + x, y, 40., 0.) for x in (0, 300, 600) for y in (-300, 0, 300, 600))
        self.assertAlmostEqual(model.predict(5000, 0, 0.), 40.)
        self.assertEqual(model.plan.source, "IR")

    def test_image_far_from_ir_is_rejected(self):
        model = self.model()
        for x, y in [(-300, 0), (0, -300), (300, 0), (0, 300)]:
            model.addFocus(x, y, 60., 40.)
        self.assertAlmostEqual(model.predict(0, 0, 0.), 40.)
        self.assertIn("+20.0 um away", model.plan.source)

    def test_single_row_does_not_define_a_cross_slope(self):
        model = self.model()
        rng = np.random.default_rng(1)
        for i in range(6):
            model.addFocus(i * 257., rng.normal(0, .5), 45. + i * .5 + rng.normal(0, .3), 40.)
        self.assertAlmostEqual(model.imageHeight(5 * 257., 257.)[0], 47.5, delta=.7)
        # Along the row the slope is kept.
        self.assertAlmostEqual(model.imageHeight(6 * 257., 0.)[0], 48., delta=.8)

    def test_repeated_field_replaces_old_height_and_outlier_is_damped(self):
        model = self.model()
        for x, y in [(-300, 0), (0, -300), (300, 0), (0, 300), (300, 300), (-300, -300)]:
            model.addFocus(x, y, 48., 40.)
        model.addFocus(1, 0, 30., 40.)
        self.assertGreater(model.imageHeight(0, 0)[0], 46.)
        model.addFocus(0, 0, 48., 40.)
        self.assertAlmostEqual(model.imageHeight(0, 0)[0], 48.)

    def test_displaced_fields_keep_supporting_ir_and_do_not_warn(self):
        # Fields placed 13 um from the target are outside the fit of +-10 um.
        model = self.model()
        model.surface.clear()
        for x in (-400, 0, 400, 800):
            for y in (-400, 0, 400):
                model.surface.append((x, y, 53., -1.3))
        self.assertIsNone(p.Predictor.predict(SimpleNamespace(
            cfg=model.cfg, curve=model.curve, surface=model.surface, seeds=[],
            covers=model.curve.covers, height=model.curve), 0, 0, 0.))
        self.assertAlmostEqual(model.predict(0, 0, 0.), 40.)
        model.expected_shift = 13.
        self.assertAlmostEqual(model.residual(0., -1.3), 0.)

    def test_settings(self):
        for bad in (dict(blur_size_px=50), dict(min_neighbors=2), dict(max_min_std=0.),
                    dict(peak_fraction=1.), dict(radius_um=math.inf)):
            with self.assertRaises(ValueError):
                im.ImageSettings(**bad)


class ImageModeTests(unittest.TestCase):
    base = predictive.PredictiveTests
    setUpClass = classmethod(base.setUpClass.__func__)
    patch, tearDown = base.patch, base.tearDown
    runInPlace = staticmethod(base.setup.runInPlace)
    setup = base.setup
    sendReading, runJob = base.sendReading, base.runJob
    startFilm, stopFilm, cameraMessage = base.startFilm, base.stopFilm, base.cameraMessage
    request, drive = base.request, base.drive

    def setUp(self):
        self.base.setUp(self)
        self.view.ui.lockButton.click()
        self.view.ui.modeComboBox.setCurrentText("Predictive Z Image")
        self.mode = self.control.lock_mode
        self.assertEqual(self.mode.name, "Predictive Z Image")
        self.camera = Camera()
        self.control.setFunctionality("focus_camera", self.camera)
        # The setup file holds the settings of the microscope. Test the defaults.
        self.configure(**vars(im.ImageSettings()))
        self.view.ui.lockButton.click()
        # Keep the simulated scans inside the simulated Z range.
        self.stage.encoder_scan.apply_settings(motor.replace(
            self.stage.encoder_scan.settings, step_size_um=.5, travel_distance_um=20., start_offset_um=3.))
        self.stage.minimum, self.stage.maximum = -500., 500.

    def configure(self, **kwds):
        settings = self.view.getParameters().copy()
        for key, value in kwds.items():
            settings.setv("predictive_z_image." + key, value)
        self.view.newParameters(settings)

    def film(self, stds, count=40):
        """One whole movie. stds are per frame, None is a lost camera frame."""
        self.startFilm(tcp_request=True, followed_by_xy_move=True, film_length=40)
        self.mode.focus_metric = SimpleNamespace(value=lambda i: math.nan if stds[i] is None else stds[i])
        self.mode.beginMovie(self.settings)
        self.cameraMessage(True)
        self.cameraMessage(False)
        self.stopFilm()
        return self.mode.completeMovie(self.settings, count)

    def test_hal_starts_locked_in_this_mode_without_moving_z(self):
        for mode in ("Predictive Z Image", "Always On"):
            self.view.ui.lockButton.setChecked(False)
            self.view.ui.modeComboBox.setCurrentText(mode)
            self.view.start()
            self.assertFalse(self.view.amLocked())
            self.view.startLocked()
            self.assertIs(self.control.lock_mode, self.mode)
            self.assertTrue(self.mode.amLocked())
            self.assertEqual(self.view.ui.lockButton.text(), "Unlock")
            z = self.stage.getCurrentPosition()
            self.fake.commands.clear()
            for offset in (0., 3., -3.) * 10:
                self.sendReading(offset=offset)
            self.assertEqual((self.jobs, self.stage.getCurrentPosition()), ([], z))
            self.assertFalse([c for c in self.fake.commands if c.startswith(("M ", "R "))])
        self.request()
        self.drive()

    def test_hal_starts_unlocked_without_calibration_or_this_mode(self):
        self.view.ui.lockButton.click()
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", "")
        self.view.newParameters(settings)
        self.view.start()
        self.view.startLocked()
        self.assertFalse(self.view.amLocked() or self.mode.amLocked())
        self.assertIn("calibration_points", self.view.ui.lockButton.toolTip())
        self.view.modes.remove(self.mode)
        self.view.start()
        self.view.startLocked()
        self.assertEqual(self.view.ui.modeComboBox.currentIndex(), 0)
        self.assertFalse(self.view.amLocked() or self.control.lock_mode.amLocked())

    def test_setup_without_focus_camera_starts(self):
        for names in (("ir_laser", "qpd", "z_stage"), ("ir_laser", "qpd", "z_stage", "focus_camera")):
            configuration, sent = parameters.StormXMLObject(), []
            for name in names:
                configuration.set(name, "my_" + name)
            module = SimpleNamespace(configuration=configuration, sendMessage=sent.append)
            focusLock.FocusLock.processMessage(module, halMessage.HalMessage(m_type="configure2"))
            self.assertEqual([m.getData()["name"] for m in sent], ["my_" + name for name in names])

    def test_requires_camera(self):
        self.mode.focus_camera = None
        self.request()
        self.assertIn("focus_camera", self.request_tcp.getErrorMessage())

    def test_image_controls_next_move(self):
        self.request()
        self.drive()
        z0 = self.mode.ready[2]
        # Best frame 10 is 10 frames early: start the scan 5 um higher.
        self.assertIsNone(self.film(peak(10.)))
        fields = self.mode.movie_fields
        self.assertAlmostEqual(fields["focus_z"], z0 + 5., places=2)
        self.assertTrue(fields["focus_used"])
        self.assertEqual(fields["z_source"], "IR")
        self.assertEqual(fields["prescan_offset"], self.mode.model.surface[-1][3])
        for x, y in ((200, 0), (0, 200), (200, 200)):
            self.request(x, y)
            self.drive()
            shift = self.mode.ready[2] - z0
            self.film(peak(10. + 2 * shift))
        self.request(100, 100)
        self.drive()
        self.assertEqual(self.mode.model.plan.source, "image")
        self.assertAlmostEqual(self.mode.ready[2], z0 + 5., places=1)
        self.assertIsNone(self.film(peak(20.)))
        self.assertAlmostEqual(self.mode.model.errors[-1], 0., delta=.3)

    def test_scan_direction(self):
        # Take a structure at a fixed height and the scan range sent to Tiger.
        self.request()
        self.drive()
        structure, step = 41., self.stage.encoder_scan.settings.step_size_um
        def scanStart():
            command = [c for c in self.fake.commands if c.startswith("2SCANR")][-1]
            return -1000. * float(command.split("X=")[1].split()[0])
        self.film(peak(20.))
        best = (scanStart() - structure) / step
        self.assertTrue(0 < best < 10)
        self.configure(reimage=True)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.request()
        self.drive()
        self.film(peak(best))
        move = json.loads(self.mode.movie_fields["reimage_request"])["move"]
        self.request_tcp = tcpMessage.TCPMessage(message_type="Move Stage", message_data=move)
        self.msg = halMessage.HalMessage(m_type="tcp message", data={"tcp message": self.request_tcp})
        self.controller.tcpMessage(self.msg)
        self.drive()
        self.film(peak(20.))
        self.assertAlmostEqual((scanStart() - structure) / step, 20., places=1)

    def test_module_messages(self):
        """The focuslock module requests the camera and saves the movie fields."""
        module = focusLock.FocusLock.__new__(focusLock.FocusLock)
        module.module_name, module.control, module.view = "focuslock", self.control, self.view
        module.configuration = parameters.config(
            Path(focusLock.__file__).parents[3] / "Paramaters" / "Hal_paramaters4camWithIR.xml"
            ).get("modules.focuslock.configuration")
        sent = []
        module.sendMessage = sent.append
        module.processMessage(SimpleNamespace(isType=lambda t: t == "configure2"))
        self.assertEqual(sent[-1].getData(), {"name": "camera4", "extra data": "focus_camera"})
        self.mode.completeMovie = lambda *args: None
        self.mode.movie_fields = {"focus_used": True, "focus_frame": 3.9, "z_source": "IR",
                                  "reimage_attempt": 0}
        message = halMessage.HalMessage(m_type="stop film", data={"film settings": None, "number frames": 40})
        module.processMessage(message)
        saved = {f.getName(): f.getv() for r in message.getResponses()
                 for f in r.getData().get("acquisition", [])}
        self.assertEqual({k: saved[k] for k in self.mode.movie_fields}, self.mode.movie_fields)

    def test_fields_that_do_not_count(self):
        for stds in (peak(10., floor=.8), [None] + list(peak(10.))[1:]):
            self.request()
            self.drive()
            self.film(stds)
            self.assertFalse(self.mode.model.focus)
        self.configure(max_min_std=.9)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.request()
        self.drive()
        self.film(peak(10., floor=.8))
        self.assertEqual(len(self.mode.model.focus), 1)

    def test_reimage_twice_then_warn(self):
        self.request()
        self.drive()
        self.film(peak(10.))
        self.assertNotIn("reimage_request", self.mode.movie_fields)   # Off by default
        self.configure(reimage=True)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.request()
        self.drive()
        z = self.mode.ready[2]
        self.film(peak(16.))
        self.assertNotIn("reimage_request", self.mode.movie_fields)   # 4 frames
        self.request()
        self.drive()
        for attempt in (1, 2):
            z = self.mode.ready[2]
            self.assertIsNone(self.film(peak(12.)))
            move = json.loads(self.mode.movie_fields["reimage_request"])["move"]
            self.assertEqual(move["reimage_attempt"], attempt)
            self.assertAlmostEqual(move["reimage_z"], z + 4., places=2)
            self.request_tcp = tcpMessage.TCPMessage(message_type="Move Stage", message_data=move)
            self.msg = halMessage.HalMessage(m_type="tcp message", data={"tcp message": self.request_tcp})
            self.controller.tcpMessage(self.msg)
            self.drive()
            self.assertAlmostEqual(self.mode.ready[2], z + 4., places=1)
        self.assertIn("after 2 reimaging attempts", self.film(peak(12.)))
        self.assertEqual(self.mode.movie_fields["reimage_attempt"], 2)
        self.assertNotIn("reimage_request", self.mode.movie_fields)
        # The next ordinary field starts from zero again.
        self.request(200, 0)
        self.drive()
        self.film(peak(20.))
        self.assertEqual(self.mode.movie_fields["reimage_attempt"], 0)

    def repeat(self):
        """Run the move that the last movie requested. Return it."""
        move = json.loads(self.mode.movie_fields["reimage_request"])["move"]
        self.request_tcp = tcpMessage.TCPMessage(message_type="Move Stage", message_data=move)
        self.msg = halMessage.HalMessage(m_type="tcp message", data={"tcp message": self.request_tcp})
        self.controller.tcpMessage(self.msg)
        self.drive()
        return move

    def test_field_without_focus_uses_valid_fields(self):
        self.configure(reimage=True, min_neighbors=3)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        blank = peak(10., floor=.8)
        def place(x, y):
            self.request(x, y)
            self.drive()
            return self.mode.ready[2]
        # Too few valid fields: nothing to go by, so no repeat.
        z0 = place(0, 0)
        self.assertIsNone(self.film(blank))
        self.assertNotIn("reimage_request", self.mode.movie_fields)
        model = self.mode.model
        # Three valid fields far away, 8 um above their own IR predictions.
        for i in range(3):
            model.addFocus(9000. + 300 * i, 0., 100. + 5 * i + 8., 100. + 5 * i)
        z = place(200, 0)
        self.assertEqual(model.plan.source, "IR")
        self.assertIsNone(self.film(blank))
        move = self.repeat()
        self.assertAlmostEqual(move["reimage_z"], z + 8., places=1)
        self.assertAlmostEqual(self.mode.ready[2], z + 8., places=1)
        # Still nothing at the right Z: stop after one repeat, with a warning.
        warning = self.film(blank)
        self.assertIn("No clear focus", warning)
        self.assertIn("after 1 reimaging", warning)
        self.assertEqual(self.mode.movie_fields["z_source"], "reimage from valid fields")
        self.assertNotIn("reimage_request", self.mode.movie_fields)
        # A repeat that finds the tissue off center continues with its own focus.
        z = place(0, 200)
        self.film(blank)
        self.repeat()
        self.film(peak(12.))
        move = self.repeat()
        self.assertEqual((move["reimage_attempt"], move["reimage_source"]), (2, "reimage"))
        self.assertAlmostEqual(self.mode.ready[2], z + 12., places=1)
        self.assertIsNone(self.film(peak(20.)))
        # Nearby valid fields already set this Z, so an empty field is not repeated.
        for x, y in ((300, 200), (300, -200), (-300, 0)):
            model.addFocus(x, y, z0 + 12., z0)
        self.assertAlmostEqual(place(100, 100), z0 + 12., places=1)
        self.assertEqual(model.plan.source, "image")
        self.assertIsNone(self.film(blank))
        self.assertNotIn("reimage_request", self.mode.movie_fields)

    def test_rescan_from_valid_fields_ignores_ir_limit(self):
        self.configure(reimage=True, min_neighbors=3, max_ir_difference_um=6.)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        blank = peak(10., floor=.8)
        self.request()
        self.drive()
        z = self.mode.ready[2]
        self.film(peak(20.))
        for x, y in ((300, 0), (0, 300), (-300, 0), (0, -300)):
            self.mode.model.addFocus(x, y, z + 20., z)
        self.request(150, 150)
        self.drive()
        # The first movie still obeys the limit.
        self.assertIn("um away", self.mode.model.plan.source)
        self.assertIsNone(self.film(blank))
        ready = self.repeat()["reimage_z"]
        self.assertGreater(ready - z, 10.)
        self.assertAlmostEqual(self.mode.ready[2], ready, places=1)
        # Its own focus may then correct it, still beyond the limit.
        self.assertIsNone(self.film(peak(12.)))
        self.assertAlmostEqual(self.repeat()["reimage_z"], ready + 4., places=1)
        self.film(peak(20.))
        # A field that counts at once obeys the limit.
        self.request(1200, 1200)
        self.drive()
        self.assertIn("from the IR estimate", self.film(peak(5.)))
        # The Z limits always apply.
        self.request(150, -150)
        self.drive()
        with mock.patch.object(self.stage, "maximum", self.mode.ready[2] + 1.):
            self.assertIn("outside HAL Z limits", self.film(blank))
        self.assertNotIn("reimage_request", self.mode.movie_fields)

    def test_rescan_height(self):
        model = NumericsTests.model(self, min_neighbors=3)
        for x, z in ((5000., 48.), (5300., 47.), (5001., 70.)):
            model.addFocus(x, 0., z, 40.)
        self.assertIsNone(model.rescanHeight(0., 0., 40.))     # 5000 and 5001 are one field
        model.addFocus(6000., 0., 49., 41.)
        model.addFocus(5000., 0., 48., 40.)
        self.assertAlmostEqual(model.rescanHeight(0., 0., 30.), 38.)
        for x, y in ((-300, 0), (300, 0), (0, 300)):
            model.addFocus(x, y, 45., 40.)
        self.assertAlmostEqual(model.rescanHeight(0., 0., 30.), 45.)

    # A tilted, curved sample, as in the run that stopped at field 954.
    @staticmethod
    def sample(x, y):
        return 45. + .012 * x - .002 * y - 4.e-7 * x * x

    def imagedRun(self):
        """One real field, then 25 valid fields without any IR support near them."""
        self.request()
        self.drive()
        self.film(peak(20.))
        model = self.mode.model
        for i in range(5):
            for j in range(5):
                x, y = 6000. + 257. * i, 257. * j
                model.addFocus(x, y, self.sample(x, y), math.nan)
        return model

    def test_no_ir_prediction_uses_nearby_fields_without_cross(self):
        model = self.imagedRun()
        self.fake.commands.clear()
        self.request(7285., 1285.)
        self.drive()
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 1)
        self.assertEqual(model.plan.source, "image, no IR prediction")
        self.assertAlmostEqual(self.mode.ready[2], self.sample(7285., 1285.), delta=1.)
        self.assertIsNone(self.film(peak(20.)))
        self.assertEqual(self.mode.movie_fields["z_source_neighbors"], 8)
        # A nan IR prediction must not stop the IR deviation warnings.
        self.assertTrue(all(math.isfinite(e) for e in model.errors))

    def failCross(self, x, y):
        """Request a field too far away to skip the cross, and let the cross fail."""
        with mock.patch.object(self.mode.model, "initialize",
                               side_effect=ValueError("Shared fit failed. Only 1/5 sites agree")):
            self.request(x, y)
            self.drive_until_done()

    def drive_until_done(self):
        for _ in range(3000):
            self.app.processEvents()
            if self.mode.message is None:
                return
            if self.jobs:
                self.runJob()
            else:
                self.sendReading()
        self.fail("Preparation did not finish")

    def test_failed_cross_continues_from_valid_fields(self):
        model = self.imagedRun()
        x, y = 7900., 500.
        model.focus = [f for f in model.focus if f[0] > 100.]
        self.assertIsNone(model.fitAll(x, y, 2, model.MAX_LEVERAGE))
        with mock.patch.object(model, "imageEstimate", return_value=(None, 0, "")):
            self.failCross(x, y)
        self.assertFalse(self.request_tcp.hasError(), self.request_tcp.getErrorMessage())
        self.assertAlmostEqual(self.mode.ready[2], self.sample(x, y), delta=1.)
        self.assertTrue(self.mode.isGoodLock())
        warning = self.film(peak(20.))
        self.assertIn("IR failed, Z from the quadratic fit of all valid fields", warning)
        self.assertIn("Only 1/5 sites agree", warning)
        # The next field starts without the warning.
        self.request(7900., 700.)
        self.drive()
        self.assertIsNone(self.film(peak(20.)))

    def test_failed_cross_without_valid_fields_still_stops(self):
        self.request()
        self.drive()
        self.film(peak(10., floor=.8))
        self.failCross(9000., 0.)
        self.assertIn("Only 1/5 sites agree", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)
        self.assertEqual(self.msg.getRefCount(), 0)

    def test_lock_timeout_waits_for_last_correction(self):
        model = self.imagedRun()
        with mock.patch.object(model, "imageEstimate", return_value=(None, 0, "")):
            self.request(7285., 1285.)
            self.app.processEvents()
            while self.jobs:
                self.runJob()
                self.app.processEvents()
            self.assertEqual(self.mode.phase, "lock")
            while not self.jobs:
                self.sendReading(offset=.3)
            self.assertTrue(self.stage.focus_move_pending)
            self.mode.timeout()
            self.assertIsNotNone(self.mode.message)
            jobs = len(self.jobs)
            self.sendReading(offset=.3)
            self.assertEqual(len(self.jobs), jobs)      # No more corrections
            self.runJob()
            deadline = time.monotonic() + 5.
            while self.mode.phase != "passive" and time.monotonic() < deadline:
                self.app.processEvents()
                while self.jobs:
                    self.runJob()
            self.drive()
        self.assertAlmostEqual(self.mode.ready[2], self.sample(7285., 1285.), delta=1.)

    def test_no_ir_signal_before_movie_still_stops(self):
        model = self.imagedRun()
        self.request(7285., 1285.)
        while self.mode.phase != "passive":
            self.app.processEvents()
            while self.jobs:
                self.runJob()
        self.mode.recovered = True      # The cross had its chance.
        self.mode.timeout()
        self.mode.timeout()
        self.assertIn("Timed out during passive", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)

    def startVerified(self, x, y):
        self.request_tcp = tcpMessage.TCPMessage(message_type="Move Stage",
            message_data=dict(stage_x=x, stage_y=y, verified_start=True))
        self.msg = halMessage.HalMessage(m_type="tcp message", data={"tcp message": self.request_tcp})
        self.controller.tcpMessage(self.msg)

    def zCommands(self):
        return [c for c in self.fake.commands if c.startswith("M ") and "Z=" in c]

    def test_start_verified_moves_only_xy_then_continues_from_images(self):
        self.configure(reimage=True, min_neighbors=3)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.stage.zMoveTo(80.)
        target = self.mode.getLockTarget()
        self.fake.commands.clear()
        self.startVerified(1000., 500.)
        self.drive()
        self.assertEqual(self.zCommands(), [])
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 1)
        self.assertAlmostEqual(self.mode.ready[2], 80., places=2)
        self.assertAlmostEqual(self.mode.ready[0], 1000., places=1)
        self.assertEqual(self.mode.getLockTarget(), target)
        # Eight frames off: repeat with its own focus.
        self.assertIsNone(self.film(peak(12.)))
        self.assertEqual(self.mode.movie_fields["z_source"], "verified")
        move = self.repeat()
        self.assertAlmostEqual(move["reimage_z"], 84., places=1)
        self.assertAlmostEqual(self.mode.ready[2], 84., places=1)
        self.assertIsNone(self.film(peak(20.)))
        # The next fields have too few neighbors for a fit. No cross, and the Z
        # and target in the positions file do not matter.
        self.fake.commands.clear()
        for i, z in ((1, 84.), (2, 84.)):
            self.request(1000. + 257. * i, 500., z=20., target=.4)
            self.drive()
            self.assertEqual(self.mode.model.plan.source, "nearest valid field")
            self.assertAlmostEqual(self.mode.ready[2], z, places=1)
            self.assertIsNone(self.film(peak(20.)))
        self.request(1000. + 257. * 3, 500., z=20., target=.4)
        self.drive()
        self.assertEqual(self.mode.model.plan.source, "image, no IR prediction")
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 3)

    def test_start_verified_centered_field_is_not_repeated(self):
        self.configure(reimage=True)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.stage.zMoveTo(80.)
        self.startVerified(0., 0.)
        self.drive()
        self.assertIsNone(self.film(peak(16.)))
        self.assertNotIn("reimage_request", self.mode.movie_fields)

    def test_empty_verified_field_still_sets_the_next_z(self):
        self.stage.zMoveTo(90.)
        self.startVerified(0., 0.)
        self.drive()
        self.assertIsNone(self.film(peak(10., floor=.8)))
        self.assertFalse(self.mode.model.focus)
        self.request(257., 0., z=20.)
        self.drive()
        self.assertAlmostEqual(self.mode.ready[2], 90., places=1)

    def test_start_verified_never_moves_z_without_ir(self):
        self.stage.zMoveTo(80.)
        self.fake.commands.clear()
        self.startVerified(1000., 500.)
        while self.mode.phase != "passive":
            self.app.processEvents()
            while self.jobs:
                self.runJob()
        self.mode.timeout()
        self.mode.timeout()
        self.assertIn("Timed out during passive", self.request_tcp.getErrorMessage())
        self.assertEqual(self.zCommands(), [])

    def test_start_verified_needs_the_image_mode(self):
        self.view.ui.lockButton.click()
        self.view.ui.modeComboBox.setCurrentText("Predictive Z")
        self.view.ui.lockButton.click()
        self.startVerified(0., 0.)
        self.assertIn("requires the Predictive Z Image", self.request_tcp.getErrorMessage())

    def test_nearest_field_limits(self):
        model = NumericsTests.model(self, min_neighbors=3)
        model.addFocus(0., 0., 50., 40.)
        self.assertIsNone(model.nearestHeight(100., 0.))    # Only after Start Verified
        model.verified = (0., 0., 48.)
        self.assertEqual(model.nearestHeight(100., 0.), 50.)
        self.assertIsNone(model.nearestHeight(900., 0.))

    def test_nearby_fields_beat_a_global_quadratic(self):
        """A local bump in a large sample, as in the run that repeated every field."""
        def height(x, y):
            return .012 * x - 2.e-7 * x * x - 25. * math.exp(-((x - 15000.)**2 + (y - 3000.)**2) / 2.e6)
        model = NumericsTests.model(self, min_neighbors=3)
        for i in range(62):
            for j in range(20):
                if (i, j) < (58, 12):
                    model.addFocus(257. * i, 257. * j, height(257. * i, 257. * j), math.nan)
        x, y = 257. * 58, 257. * 12
        self.assertGreater(abs(model.fitAll(x, y, 2, 25.) - height(x, y)), 10.)
        plan = model.planWithoutIR(x, y)
        self.assertEqual(plan.source, "image, no IR prediction")
        # The previous column is more than 50 fields ago for a longer column.
        self.assertLess(abs(plan.z - height(x, y)), 2.5)

    def test_nearest_not_latest_fields_are_used(self):
        model = NumericsTests.model(self, min_neighbors=3)
        for x, y in ((-257, 0), (-257, 257), (0, 257)):
            model.addFocus(x, y, 40., math.nan)
        for i in range(200):
            model.addFocus(20000. + 257. * (i % 20), 257. * (i // 20), 90., math.nan)
        self.assertAlmostEqual(model.planWithoutIR(0., 0.).z, 40.)
        for i in range(100):
            model.addFocus(-500. + 10. * i, -900., 40., math.nan)
        self.assertEqual(model.imageHeight(0., 0.)[1], 50)

    def test_weighted_quadratic_bridges_a_gap(self):
        def height(x, y):
            return 1.e-6 * x * x + .01 * y
        model = NumericsTests.model(self, min_neighbors=3)
        for i in range(12):
            for j in range(12):
                model.addFocus(-257. * i, 257. * j, height(-257. * i, 257. * j), math.nan)
        for i in range(400):        # Another section does not matter.
            model.addFocus(60000. + 257. * (i % 20), 257. * (i // 20), -300., math.nan)
        plan = model.planWithoutIR(1100., 1400.)
        self.assertEqual(plan.source, "weighted quadratic fit, no IR prediction")
        self.assertAlmostEqual(plan.z, height(1100., 1400.), delta=.2)
        self.assertIsNone(model.planWithoutIR(12000., 900.))
        # A single row does not define a quadratic.
        row = NumericsTests.model(self, min_neighbors=3)
        rng = np.random.default_rng(4)
        for i in range(20):
            row.addFocus(257. * i, rng.normal(0, .3), 40., math.nan)
        self.assertIsNone(row.weightedQuadratic(2000., 257.)[0])

    def test_second_pass_does_not_mix_with_drifted_first_pass(self):
        model = NumericsTests.model(self, min_neighbors=3)
        sites = [(257. * (i % 6), 257. * (i // 6)) for i in range(36)]
        for x, y in sites:
            model.addFocus(x, y, 40., math.nan)
        model.addFocus(*sites[-1], 40., math.nan)       # Reimaged at once
        self.assertEqual((len(model.focus), model.fresh), (36, 36))
        for n, (x, y) in enumerate(sites[:8]):
            model.addFocus(x, y, 48., math.nan)         # 8 um drift
            self.assertEqual((len(model.focus), model.fresh), (36, n + 1))
        self.assertAlmostEqual(model.planWithoutIR(*sites[8]).z, 48.)

    def test_setup_without_the_new_setting(self):
        from storm_control.hal4000.focusLock import predictiveMode
        old = self.view.getParameters().copy()
        del old.get("predictive_z_image").parameters["quadratic_sigma_um"]
        mode = predictiveMode.PredictiveZImageLockMode.__new__(predictiveMode.PredictiveZImageLockMode)
        with mock.patch.object(predictiveMode.PredictiveZLockMode, "__init__",
                               lambda self, **kwds: setattr(self, "parameters", old)):
            mode.__init__()
        self.assertEqual(old.get("predictive_z_image.quadratic_sigma_um"), 1500.)

    def test_fit_order_and_extrapolation(self):
        model = NumericsTests.model(self, min_neighbors=3)
        self.assertIsNone(model.planWithoutIR(0., 0., ir_failed=True))
        points = [(300. * i, 300. * j) for i in range(4) for j in range(4)]
        for x, y in points[:9]:
            model.addFocus(x, y, self.sample(x, y), math.nan)
        self.assertIsNone(model.fitAll(400., 400., 2, 25.))         # Too few for a quadratic
        self.assertAlmostEqual(model.fitAll(400., 400., 1, 25.), self.sample(400., 400.), delta=.3)
        for x, y in points[9:]:
            model.addFocus(x, y, self.sample(x, y), math.nan)
        model.addFocus(310., 450., 200., math.nan)                  # Debris
        self.assertAlmostEqual(model.fitAll(1000., 1000., 2, 4.), self.sample(1000., 1000.), delta=.5)
        self.assertIsNone(model.fitAll(20000., 0., 2, 25.))
        self.assertIsNone(model.planWithoutIR(20000., 0.))
        # A single row says nothing about the slope across it.
        row = NumericsTests.model(self, min_neighbors=3)
        rng = np.random.default_rng(3)
        for i in range(20):
            row.addFocus(257. * i, rng.normal(0, .3), 40. + i, math.nan)
        self.assertIsNone(row.fitAll(2000., 257., 2, 25.))
        self.assertIsNone(row.fitAll(2000., 257., 1, 25.))
        self.assertEqual(row.planWithoutIR(2000., 257.).source, "image, no IR prediction")

    def test_reimage_respects_limits(self):
        self.configure(reimage=True, max_ir_difference_um=4.)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.request()
        self.drive()
        self.assertIn("from the IR estimate", self.film(peak(5.)))
        self.assertNotIn("reimage_request", self.mode.movie_fields)
        self.configure(max_ir_difference_um=15.)
        self.view.ui.lockButton.click()
        self.view.ui.lockButton.click()
        self.request()
        self.drive()
        with mock.patch.object(self.stage, "maximum", self.mode.ready[2] + 1.):
            self.assertIn("outside HAL Z limits", self.film(peak(5.)))

    def test_off_file_has_one_std_per_frame(self):
        self.request()
        self.drive()
        rng = np.random.default_rng(2)
        images = [rng.integers(0, 60000, (120, 160), dtype=np.uint16) for _ in range(4)]
        with tempfile.TemporaryDirectory() as folder:
            film = motor.filmSettings.FilmSettings(basename=str(Path(folder) / "fov"),
                                                   tcp_request=True, film_length=4)
            self.control.working = True
            with mock.patch.object(self.mode, "getWaveform", return_value=None), \
                 mock.patch.object(self.mode, "startFilm"), mock.patch.object(self.mode, "stopFilm"):
                self.control.startFilm(film)
                # Main callbacks can run before or after the focus camera's.
                self.control.handleNewFrame(SimpleNamespace(frame_number=0))
                for i in (0, 1, 3):
                    self.camera.newFrame.emit(Frame(images[i].ravel(), i, 160, 120, "camera4"))
                for i in (1, 2, 3):
                    self.control.handleNewFrame(SimpleNamespace(frame_number=i))
                self.control.stopFilm()
            lines = (Path(folder) / "fov.off").read_text().splitlines()
        header, rows = lines[0].split(), [line.split() for line in lines[1:]]
        self.assertEqual(header[-1], "focus-std")
        self.assertTrue(all(len(r) == len(header) for r in rows))
        self.assertEqual([r[0] for r in rows], ["1", "2", "3", "4"])
        for i in (0, 1, 3):
            self.assertAlmostEqual(float(rows[i][-1]), im.focus_std(images[i][::5, ::5], 51), places=3)
        self.assertEqual(rows[2][-1], "nan")
        self.assertEqual(self.camera.receivers(self.camera.newFrame), 0)


class ReimageProtocolTests(unittest.TestCase):
    def movie(self):
        movie = daveActions.DATakeMovie()
        movie.setup(ElementTree.fromstring(
            "<DATakeMovie><name>fov_1</name><length>40</length></DATakeMovie>"))
        self.sent, self.done, self.warned, self.failed = [], [], [], []
        client = mock.Mock()
        client.sendMessage.side_effect = lambda m: self.sent.append(m.toJSON())
        movie.complete_signal.connect(self.done.append)
        movie.warning_signal.connect(self.warned.append)
        movie.error_signal.connect(self.failed.append)
        movie.start(client, False)
        return movie

    def reply(self, movie, error=None, **response):
        message = tcpMessage.TCPMessage.fromJSON(self.sent[-1])
        for key, value in response.items():
            message.addResponse(key, value)
        if error:
            message.setError(True, error)
        movie.handleReply(message)
        return message

    @staticmethod
    def again(n):
        return {"reason": "Reimaging {}/2.".format(n), "move": {"stage_x": 1., "stage_y": 2.,
                "stage_z": 3., "lock_target": 0., "reimage_attempt": n, "reimage_z": 5.}}

    def test_dave_repeats_move_and_movie(self):
        movie = self.movie()
        for n in (1, 2):
            self.reply(movie, reimage=self.again(n))
            move = json.loads(self.sent[-1])
            self.assertEqual(move["message_type"], "Move Stage")
            self.assertEqual(move["message_data"]["reimage_attempt"], n)
            self.reply(movie)
            again = json.loads(self.sent[-1])
            self.assertEqual((again["message_type"], again["message_data"]["name"],
                              again["message_data"]["reimage_attempt"]), ("Take Movie", "fov_1", n))
        self.assertFalse(self.done or self.warned or self.failed)
        final = self.reply(movie, predictive_warning="still off")
        self.assertEqual(self.warned, [final])
        self.assertTrue(movie.isMinorWarning(final))
        self.assertEqual(final.getErrorMessage(), "Reimaging 1/2.\nReimaging 2/2.\nstill off")
        self.assertNotIn("reimage_attempt", movie.message.getMessageData())

    def test_failed_move_stops_and_abort_does_not_repeat(self):
        movie = self.movie()
        self.reply(movie, reimage=self.again(1))
        self.reply(movie, error="Predictive Z: XYZ move failed")
        self.assertEqual(len(self.failed), 1)
        movie = self.movie()
        self.reply(movie, reimage=self.again(1))
        movie.abort()
        self.assertEqual((len(self.done), len(self.sent)), (1, 2))
        movie = self.movie()
        movie.abort()
        self.reply(movie)
        self.assertEqual(len(self.sent), 2)

    def test_files_are_set_aside_without_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            mine = ["fov_1.xml", "fov_1.off", "fov_1.power", "fov_1_c4.inf"]
            others = ["fov_1_2.xml", "fov_10.xml", "fov_1_2_c4.inf"]
            for attempt in (1, 2):
                for name in mine + others:
                    (folder / name).write_text(str(attempt))
                (folder / "fov_1_c4.zarr").mkdir()
                (folder / "fov_1_c4.zarr" / "zarr.json").write_text(str(attempt))
                tcpControl.setMovieAside(str(folder), "fov_1")
                target = folder / "reimaged" / "try{}".format(attempt)
                self.assertEqual(sorted(f.name for f in target.iterdir()), sorted(mine + ["fov_1_c4.zarr"]))
                self.assertEqual((target / "fov_1_c4.zarr" / "zarr.json").read_text(), str(attempt))
                self.assertEqual(sorted(f.name for f in folder.iterdir()), sorted(others + ["reimaged"]))
            for name in mine:
                (folder / name).write_text("3")
            real, calls = tcpControl.os.rename, []
            def rename(a, b):
                calls.append(a)
                if len(calls) == 3:
                    raise PermissionError("in use")
                real(a, b)
            with mock.patch.object(tcpControl.os, "rename", rename), self.assertRaises(OSError):
                tcpControl.setMovieAside(str(folder), "fov_1")
            self.assertTrue(all((folder / name).read_text() == "3" for name in mine))

    def test_hal_reply_carries_request(self):
        request = tcpMessage.TCPMessage(message_type="Take Movie", message_data={"name": "a", "length": 40})
        action = tcpControl.TCPActionTakeMovie(tcp_message=request)
        acq = parameters.StormXMLObject()
        acq.add(parameters.ParameterString(name="reimage_request", value=json.dumps(self.again(1))))
        self.assertTrue(action.processMessage(halMessage.HalMessage(m_type="film lockout",
            data={"locked out": False, "acquisition parameters": acq})))
        self.assertEqual(tcpMessage.TCPMessage.fromJSON(request.toJSON()).getResponse("reimage"), self.again(1))


if __name__ == "__main__":
    unittest.main()
