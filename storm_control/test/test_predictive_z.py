"""Predictive focus tests. No camera, TCP server or physical motion."""
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
from types import SimpleNamespace
import numpy as np

from storm_control.hal4000.focusLock import predictiveZ as p
from storm_control.hal4000.halLib import halMessage
from storm_control.sc_library import parameters, tcpMessage
from storm_control.test import test_tiger_bracketed_focus_lock as bracket
from storm_control.test import test_tiger_motorized_focus_lock as motor


# Measured IR offsets in ascending Z order. The three center readings
# disagree with the half steps even though the full span agrees.
ASYMMETRIC_CROSS = [
    (-5.05921, -5.21495, -5.34449),
    (-5.09826, -5.19216, -5.38793),
    (-5.05888, -5.36353, -5.42765),
    (-5.23138, -5.26618, -5.46292),
    (-5.01287, -5.27749, -5.28916)]


class ModelTests(unittest.TestCase):
    def test_endpoint_agreement_cannot_override_bad_half_steps(self):
        groups = [np.column_stack((o, [z-3., z, z+h-3.]))
                  for o, z, h in zip(ASYMMETRIC_CROSS, [-151.6, -146.1, -153.6, -149.5, -152.2],
                                     [5.9, 5.9, 6., 5.9, 5.9])]
        with self.assertRaises(p.CenterProbeDisagreement) as exc:
            p.stationary_fit(groups, 3., 3, -1)
        self.assertIn("L 4%, D 19%, R 55%, U 39%, C 45%", str(exc.exception))
        self.assertIn("Endpoint errors L 0%, D 2%, R 27%, U 19%, C 3%", str(exc.exception))
        groups[0], groups[4] = groups[4], groups[0]
        with self.assertRaises(ValueError) as exc:
            p.stationary_fit(groups, 3., 3, -1)
        self.assertNotIsInstance(exc.exception, p.CenterProbeDisagreement)

    @staticmethod
    def cross(scales, sign=-1):
        # Different lock heights, common offset and symmetric 3 um probes.
        target = -6.9488
        return [np.array([[target, z], [target - sign*.12*s, z-3],
                          [target + sign*.12*s, z+3]])
                for s, z in zip(scales, [4., 2., 5., 6., 3.5])]

    def test_one_extreme_site_does_not_overrule_four(self):
        probes = self.cross([1, 1, 1, 1, 3])
        self.assertIsNone(p.fit_calibration(probes, [], 3, -1))
        model = p.Predictor(p.Settings(), -1)
        model.initialize([], probes)
        self.assertEqual(len(model.anchors), 4)
        self.assertFalse(model.curve.covers(-6.9488 + .36))
        self.assertAlmostEqual(model.curve(-6.9488 + .12) - model.curve(-6.9488), -3.)
        self.assertTrue(all(p.probe_error(model.curve, g) <= .30 for g in model.anchors))

    def test_quorum_can_update_from_new_scan(self):
        model = p.Predictor(p.Settings(), 1)
        model.initialize([], self.cross([1, 1, 1, 5, 10], sign=1))
        self.assertEqual(len(model.anchors), 3)
        rows = [(i*33000000, -6.9488 - i*.033*.8) for i in range(30)]
        model.commit((1, 2, 3, -6.9488), 0., rows, -20., 1.)
        self.assertEqual(len(model.scans), 1)
        self.assertAlmostEqual(model.curve(-7.3488) - model.curve(-6.9488), -10., places=5)

    def test_two_sites_are_not_enough_and_old_fit_is_unchanged(self):
        model = p.Predictor(p.Settings(), -1)
        model.initialize([], self.cross([1]*5))
        previous = model.curve
        for scales in ([1, 1, 0, 0, 2], [1, 1, 0, -1, -1], [.1, .25, 1, 3, 9]):
            with self.assertRaises(ValueError) as failure:
                model.initialize([], self.cross(scales))
            self.assertIn("IR at -/lock/+", str(failure.exception))
            self.assertIn("C ", str(failure.exception))
            self.assertIs(model.curve, previous)

    def test_relative_cubic_and_independent_intercepts(self):
        def f(o):
            return -22*o + 5*o**2 - 2*o**3
        def group(offsets, b):
            return np.column_stack((offsets, f(offsets) + b))
        anchors = [group(np.array([-.15, 0., .15]), i*100) for i in range(5)]
        scans = [group(np.linspace(-.04, 1., 18), -i*20) for i in range(30)]
        c = p.fit_calibration(anchors, scans, 3, -1)
        self.assertAlmostEqual(c(.8)-c(-.04), f(.8)-f(-.04), places=8)
        self.assertFalse(c.covers(-1))
        self.assertIsNone(p.fit_calibration(anchors, scans, 3, 1))

    def test_surface_uses_measured_offset_and_ignores_outlier(self):
        model = p.Predictor(p.Settings(), -1)
        model.curve = p.Calibration(0., 1., np.array([0., -10.]))
        for i in range(-2, 3):
            for j in range(-2, 3):
                off = (i+j)*.05
                model.surface.append((i*200, j*200, 42 + i-j - 10*off, off))
        model.surface.append((80, 80, 100, 0.))
        self.assertAlmostEqual(model.predict(100, 100, .1), 41., places=3)
        self.assertIsNone(model.predict(9000, 100, .1))
        self.assertIsNone(model.predict(0, 0, 2.))
        model.surface.clear()
        for i in range(10):
            model.surface.append((i*50, 0., 10., 0.))
        self.assertIsNone(model.predict(10, 10, .1))

    def test_surface_margin_is_independent_of_probe_step(self):
        # Plane Z = X / 20. The observed range is [-2, 2] um.
        for step in (2., 10.):
            for margin in (3., 8.):
                cfg = p.Settings(initialization_z_step_um=step,
                                 surface_max_extrapolation_um=margin)
                model = p.Predictor(cfg, -1)
                model.curve = p.Calibration(0., 1., np.array([0., -10.]))
                for x in (-40, -20, 0, 20, 40):
                    for y in (-50, 50):
                        model.surface.append((x, y, x / 20., 0.))
                for side in (-1, 1):
                    inside = side * (2. + margin - .01)
                    outside = side * (2. + margin + .01)
                    self.assertAlmostEqual(model.predict(20*inside, 0., 0.), inside)
                    self.assertIsNone(model.predict(20*outside, 0., 0.))

    def test_bad_scans(self):
        rows = [(1000000000000000+i*33000000, -7.+i*.04) for i in range(30)]
        self.assertIsNotNone(p.scan_group(rows, -20., 1., p.Settings(), -1))
        for bad in (rows[:5], rows[:10]+rows[17:], rows[::-1], rows[:10]+rows[9:],
                    [(t, -o) for t, o in rows], rows[:16]):
            self.assertIsNone(p.scan_group(bad, -20., 1., p.Settings(), -1))

    def test_shared_calibration_survives_compatible_new_cross(self):
        model = p.Predictor(p.Settings(), -1)
        probes = [[(-.15, 3.), (0., 0.), (.15, -3.)]] * 5
        model.initialize([], probes)
        rows = [(i*33000000, -.1 + i*.033) for i in range(30)]
        model.commit((0,0,0,0), 0., rows, -20., 1.)
        model.initialize([], probes)
        self.assertEqual(len(model.scans), 1)
        self.assertTrue(model.curve.covers(.5))
        model.initialize([], [[(o+2, z) for o, z in probes[0]]] * 5)
        self.assertFalse(model.scans)
        self.assertFalse(model.curve.covers(.5))

    def test_warnings_and_cooldown(self):
        model = p.Predictor(p.Settings(), -1)
        for error in [4., 5., -1., 5.]:
            self.assertIsNone(model.commit((0,0,0,0), error, [], -20, 1))
        self.assertIn("Predictive Z", model.commit((0,0,0,0), 5., [], -20, 1))
        self.assertIsNone(model.commit((0,0,0,0), 5., [], -20, 1))


class PredictiveTests(unittest.TestCase):
    # Reuse the real HAL view, IR simulation and Tiger serial fixture.
    setup = bracket.BracketedFocusLockTests
    setUpClass = classmethod(setup.setUpClass.__func__)
    patch = setup.patch
    runInPlace = staticmethod(setup.runInPlace)
    tearDown = setup.tearDown
    sendReading = setup.sendReading
    runJob = setup.runJob
    startFilm = motor.MotorizedFocusLockTests.startFilm
    stopFilm = motor.MotorizedFocusLockTests.stopFilm
    cameraMessage = motor.MotorizedFocusLockTests.cameraMessage

    def setUp(self):
        self.setup.setUp(self)
        self.stage.mustRun = lambda **job: self.jobs.append(job)
        self.controller.stage_functionality.move_feedback = True
        self.controller.encoder_parameters.setv("encoder_scan.enabled", True)
        self.stage.encoder_scan.apply_settings(motor.replace(self.stage.encoder_scan.settings,
            enabled=True, combine_focus_return_with_xy=True))
        self.view.ui.modeComboBox.setCurrentText("Predictive Z")
        self.mode = self.control.lock_mode
        self.assertEqual(self.mode.name, "Predictive Z")
        self.view.ui.lockButton.click()
        self.assertTrue(self.mode.amLocked())

    def request(self, x=0., y=0., z=45., target=0.):
        self.request_tcp = tcpMessage.TCPMessage(message_type="Move Stage",
            message_data=dict(stage_x=x, stage_y=y, stage_z=z, lock_target=target))
        self.msg = halMessage.HalMessage(m_type="tcp message", data={"tcp message": self.request_tcp})
        self.controller.tcpMessage(self.msg)

    def drive(self):
        for _ in range(300):
            self.app.processEvents()
            if self.mode.message is None:
                break
            if self.jobs:
                self.runJob()
            self.sendReading()
        self.assertFalse(self.request_tcp.hasError(), self.request_tcp.getErrorMessage())
        self.assertEqual(self.msg.getRefCount(), 0)
        self.assertTrue(self.mode.isGoodLock())

    def test_seed_then_passive_deferred_move(self):
        self.request()
        self.drive()
        self.assertEqual(len(self.mode.model.anchors), 5)
        self.assertEqual([s[:2] for s in self.mode.model.seeds],
                         [(-300,0),(0,-300),(300,0),(0,300),(0,0)])
        self.assertAlmostEqual(self.mode.ready[2], 46.)
        self.assertTrue(all(abs(g[-1,1]-g[0,1]-6.) < .01 for g in self.mode.model.anchors))
        self.assertNotIn("2SCAN", self.fake.commands)
        self.assertIsNone(self.control.predictiveGuard())
        self.startFilm(tcp_request=True, followed_by_xy_move=True, film_length=40)
        self.assertFalse(self.controller.encoder_reuse_setup)
        self.mode.beginMovie(self.settings)
        self.cameraMessage(True)
        self.cameraMessage(False)
        self.stopFilm()
        self.mode.completeMovie(self.settings, 40)
        self.assertEqual(len(self.mode.model.surface), 1)
        self.assertTrue(self.controller.encoder_focus_return_pending)
        self.fake.commands.clear()
        self.request(200, 0, 83, .1)
        self.drive()
        self.assertAlmostEqual(self.mode.ready[2], 47.)
        self.assertEqual(len([c for c in self.fake.commands if c.startswith("M Z=")]), 1)
        for i in range(10):
            self.sendReading(offset=3.)
        self.assertEqual(self.jobs, [])
        self.assertFalse(self.controller.encoder_focus_return_pending)

    def test_extrapolation_setting_does_not_change_probe_moves(self):
        self.assertEqual(self.mode.cfg.surface_max_extrapolation_um, 8.)
        settings = self.view.getParameters().copy()
        settings.setv("predictive_z.surface_max_extrapolation_um", 5.)
        self.view.newParameters(settings)
        self.assertEqual(self.mode.cfg.surface_max_extrapolation_um, 5.)
        self.request()
        self.drive()
        for group in self.mode.model.anchors:
            np.testing.assert_allclose(group[:, 1] - group[1, 1], [-3., 0., 3.])

    def test_moved_xy_or_range_violation(self):
        self.request()
        self.drive()
        self.controller.stage_functionality.pos_dict["x"] += 50.
        self.assertIsNotNone(self.control.predictiveGuard())
        from storm_control.sc_hardware.appliedScientificInstrumentation import tiger
        with self.assertRaises(tiger.TigerMoveError):
            self.mode.checkScanRange(-249.)

    def simulateCross(self, scales):
        target = -6.9488
        self.request(x=-10316.63, y=1723.34, z=20.3, target=target)
        for _ in range(300):
            self.app.processEvents()
            if self.mode.message is None:
                break
            if self.jobs:
                self.runJob()
            factor = scales[4-len(self.mode.cross)] if self.mode.phase in ("minus", "plus") else 1.
            self.sendReading(offset=target + .1 * factor * (self.stage.getCurrentPosition()-3.5))
        self.assertEqual(self.msg.getRefCount(), 0)
        self.assertNotIn("2SCAN", self.fake.commands)

    def test_cross_recovers_without_extra_motion(self):
        self.simulateCross([1, 1, 1, 1, 3])
        self.assertFalse(self.request_tcp.hasError(), self.request_tcp.getErrorMessage())
        self.assertEqual(len(self.mode.model.seeds), 5)
        self.assertEqual(len(self.mode.model.anchors), 4)
        self.assertAlmostEqual(self.mode.ready[2], 3.5, places=3)
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 16)

    def test_probe_drains_frames_and_remeasures_lock_at_fixed_z(self):
        self.request(z=46.)
        self.app.processEvents()
        self.sendReading(has_frame=False)
        self.sendReading(timestamp=self.mode.probe_frame_at - .01)
        self.assertEqual(self.mode.discard_remaining, 2)
        for _ in range(2):
            self.sendReading(offset=4.)
        self.assertEqual(self.mode.lock_frames, 0)
        for _ in range(5):
            self.sendReading(offset=0.)
        self.assertEqual(self.mode.phase, "reference")
        self.assertFalse(self.mode.seeds)
        for phase, value in [("reference", .005), ("minus", -.295), ("plus", .305)]:
            self.app.processEvents()
            self.assertEqual(self.mode.phase, phase)
            for _ in range(2):
                self.sendReading(offset=5.)
            self.assertFalse(self.mode.readings)
            for _ in range(4):
                self.sendReading(offset=value)
            self.assertEqual(self.mode.phase, phase)
            self.sendReading(offset=-4.)
        np.testing.assert_allclose(self.mode.probes[0],
                                   [[.005, 46.], [-.295, 43.], [.305, 49.]])
        self.assertEqual(self.mode.seeds[0][3], .005)
        self.drive()
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 16)

    def test_unstable_reference_cannot_advance(self):
        self.request(z=46.)
        self.app.processEvents()
        for _ in range(7):
            self.sendReading()
        self.assertEqual(self.mode.phase, "reference")
        self.stage.z_position += .7
        for _ in range(3):
            self.sendReading()
        self.assertIn("stationary probe tolerance", self.request_tcp.getErrorMessage())
        self.assertFalse(self.mode.seeds)
        self.assertIsNotNone(self.control.predictiveGuard())

    def test_inconsistent_cross_stops_with_probe_details(self):
        self.simulateCross([.1, .25, 1, 3, 9])
        error = self.request_tcp.getErrorMessage()
        self.assertTrue(self.request_tcp.hasError())
        self.assertIn("Median slope test", error)
        self.assertIn("cross 5/5, plus", error)
        self.assertIn("Z 6.500", error)
        self.assertIn("span 6.00", error)
        self.assertIn("Max IR MAD", error)
        self.assertIn("inside active lock calibration", error)
        self.assertIsNotNone(self.control.predictiveGuard())
        self.assertIsNone(self.mode.ready)

    def startCenterRepeat(self):
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", "[[-1000,100000],[1000,-100000]]")
        self.view.newParameters(settings)
        self.request(z=46., target=-5.2563)
        for _ in range(200):
            self.app.processEvents()
            if self.mode.phase == "repeat_plus":
                break
            self.assertFalse(self.request_tcp.hasError(), self.request_tcp.getErrorMessage())
            if self.mode.phase == "lock":
                self.sendReading(offset=-5.2563)
            else:
                row = ASYMMETRIC_CROSS[4-len(self.mode.cross)]
                self.sendReading(offset=row[("minus", "reference", "plus").index(self.mode.phase)])
        self.assertEqual(self.mode.phase, "repeat_plus")
        self.assertFalse(self.mode.readings)
        self.assertIsNone(self.mode.model.curve)
        self.assertEqual(len(self.mode.seeds), 5)
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 15)

    def repeatCenter(self, row):
        self.startCenterRepeat()
        for phase, value in zip(("repeat_plus", "repeat_reference", "repeat_minus"), reversed(row)):
            self.app.processEvents()
            self.assertEqual(self.mode.phase, phase)
            self.assertEqual(self.mode.discard_remaining, 4)
            for _ in range(4):
                self.sendReading(offset=8.)
            self.assertFalse(self.mode.readings)
            for _ in range(14):
                self.sendReading(offset=value)
            self.assertEqual(self.mode.phase, phase)
            self.sendReading(offset=value)
        self.assertNotIn("2SCAN", self.fake.commands)

    def test_center_repeat_uses_one_fresh_triplet(self):
        self.repeatCenter((-5.11630, -5.25630, -5.39630))
        self.drive()
        self.assertEqual(len(self.mode.model.seeds), 5)
        self.assertAlmostEqual(self.mode.model.seeds[-1][3], -5.2563)
        np.testing.assert_allclose(self.mode.probes[-1],
                                   [[-5.2563, 46.], [-5.1163, 43.], [-5.3963, 49.]])
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 18)

    def test_persistent_disagreement_stops_after_one_center_repeat(self):
        self.repeatCenter(ASYMMETRIC_CROSS[-1])
        self.assertIn("Center repeated once. Original -/lock/+ -5.01287/-5.27749/-5.28916",
                      self.request_tcp.getErrorMessage())
        self.assertIn("Only 2/5", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.model.curve)
        self.assertIsNone(self.mode.ready)
        self.assertEqual(self.msg.getRefCount(), 0)
        self.assertEqual(sum(c.startswith("M X=") for c in self.fake.commands), 17)

    def test_repeat_timeout_blocks_movie(self):
        self.startCenterRepeat()
        self.mode.timeout()
        self.assertIn("Timed out during repeat_plus", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)
        self.assertEqual(self.msg.getRefCount(), 0)
        self.assertNotIn("2SCAN", self.fake.commands)

    def simulateReadbackChange(self, delta):
        self.app.processEvents()
        self.assertEqual(self.mode.phase, "lock")
        for _ in range(10):
            if self.jobs:
                break
            self.sendReading()
        self.assertEqual(len(self.jobs), 1)
        self.fake.z_units -= delta / self.fake.unit_to_um
        self.fake.commands.clear()
        self.runJob()
        self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))
        self.sendReading(timestamp=self.stage.focus_sample_after - .01)

    def test_cross_reacquires_after_small_z_change(self):
        self.focus_z = 25.2
        self.ir_response = lambda z: -7.0663 + .1 * (z - self.focus_z)
        self.request(x=-8001.01, y=-1106.86, z=24.2, target=-7.0663)
        self.simulateReadbackChange(-.1)
        self.assertFalse(self.request_tcp.hasError(), self.request_tcp.getErrorMessage())
        self.assertEqual(self.mode.resamples, 1)
        self.assertFalse(self.mode.samples)
        self.assertIsNone(self.mode.pending_sample)
        self.assertIsNone(self.mode.ready)
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 24.1)
        for _ in range(self.mode.samples.maxlen - 1):
            self.sendReading()
            self.assertFalse(self.jobs)
        self.drive()
        self.assertEqual(len(self.mode.model.seeds), 5)
        self.assertAlmostEqual(self.mode.ready[2], 25.2, places=4)
        self.assertNotIn("2SCAN", self.fake.commands)

    def test_repeated_readback_drift_stops_at_limit(self):
        self.request()
        self.simulateReadbackChange(-.3)
        self.assertFalse(self.request_tcp.hasError())
        self.simulateReadbackChange(-.3)
        self.assertTrue(self.request_tcp.hasError())
        error = self.request_tcp.getErrorMessage()
        self.assertIn("Z changed beyond 0.500", error)
        self.assertIn("cross 1/5, lock", error)
        self.assertIn("measured 44.400", error)
        self.assertEqual(self.msg.getRefCount(), 0)

    def test_readback_retry_does_not_extend_timeout(self):
        self.request()
        self.app.processEvents()
        self.mode.timer.start(1500)
        self.simulateReadbackChange(.5)
        self.assertTrue(self.mode.timer.isActive())
        self.assertLess(self.mode.timer.remainingTime(), 2000)
        self.mode.timeout()
        self.assertIn("Timed out during lock after 1 Z readback", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)

    def test_four_readback_retries_share_one_lock_deadline(self):
        self.focus_z = -93.4
        self.ir_response = lambda z: -6.7993 + .1 * (z - self.focus_z)
        self.request(x=-24982.21, y=2752.51, z=-81.7, target=-6.7993)
        self.app.processEvents()
        self.assertEqual(self.mode.timer.interval(), 20000)
        with mock.patch.object(self.mode.timer, "start", wraps=self.mode.timer.start) as start:
            for delta in (-.1, .1, -.1, .1):
                self.simulateReadbackChange(delta)
            start.assert_not_called()
        self.assertEqual(self.mode.resamples, 4)
        self.assertIn("Last Z readback change +0.100 um", self.mode.lockTimeoutMessage())
        self.drive()
        self.assertEqual(len(self.mode.model.anchors), 5)
        self.assertAlmostEqual(self.mode.ready[2], self.focus_z)
        self.assertEqual(self.mode.timer.interval(), 2000)

    def test_timeout_reports_no_fresh_window_and_respects_custom_limit(self):
        settings = self.view.getParameters().copy()
        settings.setv("predictive_z.initialization_timeout_s", 12.5)
        self.view.newParameters(settings)
        self.request()
        self.app.processEvents()
        self.assertEqual(self.mode.timer.interval(), 12500)
        for _ in range(self.mode.cfg.probe_discard_frames):
            self.sendReading()
        self.sendReading(has_frame=False)
        self.sendReading(paired=False)
        self.sendReading(good=False)
        self.sendReading()
        self.mode.timeout()
        error = self.request_tcp.getErrorMessage()
        self.assertIn("limit 12.5 s", error)
        self.assertIn("Usable IR frames 1/3 reviewed", error)
        self.assertIn("No complete window", error)
        self.assertIsNotNone(self.control.predictiveGuard())
        self.assertNotIn("2SCAN", self.fake.commands)

    def test_timeout_retains_last_window_after_signal_loss(self):
        self.request(z=46.)
        self.app.processEvents()
        for _ in range(self.mode.cfg.probe_discard_frames):
            self.sendReading()
        for offset in [-.05, .01, .04]:
            self.sendReading(offset=offset)
        self.sendReading(good=False)
        self.mode.timeout()
        error = self.request_tcp.getErrorMessage()
        self.assertIn("Usable IR frames 3/4 reviewed", error)
        self.assertIn("Last IR median 0.01000 at Z 46.000", error)
        self.assertIn("Z error +0.100 um, noise 0.300 um", error)
        self.assertEqual(self.msg.getRefCount(), 0)
        self.assertIsNone(self.mode.ready)
        self.assertFalse(self.jobs)

    def test_stationary_confirmation_v11_near_target(self):
        from pathlib import Path
        v11 = Path(__file__).resolve().parents[2] / "bats" / "focus_calibrationV11.csv"
        settings = self.view.getParameters().copy()
        settings.setv("calibrated_z.calibration_points", str(v11))
        settings.setv("calibrated_z.moving_average_window", 50)
        settings.setv("calibrated_z.tolerance_um", .75)
        self.view.newParameters(settings)
        self.request(z=46., target=-3.64790)
        self.app.processEvents()
        # Illustrative response and synthetic side readings. The screenshot
        # provides the median and MAD, not the actual frames or response.
        self.mode.learned_response = .4
        offsets, z = self.mode.calibration
        center = np.interp(-3.65589, offsets, z)
        readings = np.interp(center + np.array([-.149, 0., .149]), z[::-1], offsets[::-1])
        for _ in range(getattr(self.mode, "discard_remaining", 0)):
            self.sendReading()
        for i in range(14):
            self.sendReading(offset=readings[i % 3])
        report = self.mode.lockTimeoutMessage()
        self.assertIn("Z error +0.095 um, noise 0.149 um", report)
        self.assertIn("Short score 0.393 um. Limit 0.300 um", report)
        self.assertIn("0.400 learned", report)
        self.assertIn("Stationary frames 14/15", report)
        self.assertEqual(self.mode.phase, "lock")
        for i in range(14, 16):
            self.sendReading(offset=readings[i % 3])
            self.assertEqual(self.mode.phase, "lock")
        self.sendReading(offset=readings[1])
        self.assertNotEqual(self.mode.phase, "lock")
        self.assertFalse(self.jobs)
        self.assertFalse(self.request_tcp.hasError())
        self.assertNotIn("2SCAN", self.fake.commands)

    def test_stationary_confirmation_rejects_wide_scatter_and_bad_centers(self):
        self.request(z=46.)
        self.app.processEvents()
        for _ in range(getattr(self.mode, "discard_remaining", 0)):
            self.sendReading()
        for offset in [-.04, .001, .04] * 10:
            self.sendReading(offset=offset)
        self.assertEqual(self.mode.phase, "lock")
        self.assertIn("Stationary frames in range 5/15", self.mode.lockTimeoutMessage())
        for offset in [-.01, .012, .034] * 10:
            self.sendReading(offset=offset)
        self.assertFalse(self.mode.confirm_frames)
        self.assertFalse(self.jobs)
        self.mode.timeout()
        self.assertTrue(self.request_tcp.hasError())
        self.assertIn("direction uncertain", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)
        self.assertNotIn("2SCAN", self.fake.commands)

    def test_stationary_confirmation_resets_on_lost_signal_and_motion(self):
        self.request(z=46.)
        self.app.processEvents()
        for _ in range(getattr(self.mode, "discard_remaining", 0)):
            self.sendReading()
        for offset in [-.007, 0., .007] * 4:
            self.sendReading(offset=offset)
        self.assertEqual(len(self.mode.confirm_frames), 12)
        self.sendReading(good=False)
        self.assertFalse(self.mode.confirm_frames)
        for offset in [-.007, 0., .007] * 4:
            self.sendReading(offset=offset)
        self.assertEqual(len(self.mode.confirm_frames), 12)
        self.stage.z_position += .1
        self.sendReading(offset=.007)
        self.assertFalse(self.mode.confirm_frames)
        self.assertEqual(self.mode.phase, "lock")
        self.assertFalse(self.jobs)

    def test_large_z_change_stops_without_correction(self):
        self.request()
        self.simulateReadbackChange(.6)
        self.assertIn("Z changed beyond", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)
        self.assertFalse(self.jobs)

    def test_retry_uses_last_correction_as_settled_z(self):
        self.stage.calibrated_focus_maximum_step = 1.
        self.request(z=43.)
        self.app.processEvents()
        for _ in range(10):
            self.sendReading()
            if self.jobs:
                break
        self.runJob()
        self.assertAlmostEqual(self.stage.getCurrentPosition(), 44.)
        self.simulateReadbackChange(-.1)
        self.assertEqual(self.mode.resamples, 1)
        self.drive()
        self.assertAlmostEqual(self.mode.ready[2], 46.)

    def test_stale_reference_cannot_mask_a_second_stage_change(self):
        self.request()
        self.app.processEvents()
        for _ in range(10):
            self.sendReading()
            if self.jobs:
                break
        self.fake.z_units += 1.
        self.runJob()
        self.stage.invalidateFocusSample()
        self.sendReading()
        self.assertIn("Stage or lock state changed", self.request_tcp.getErrorMessage())
        self.assertIsNone(self.mode.ready)

    def test_cross_distinguishes_xy_and_context_changes(self):
        self.request()
        self.app.processEvents()
        self.controller.stage_functionality.pos_dict["x"] += .6
        self.sendReading()
        self.assertIn("XY moving", self.request_tcp.getErrorMessage())
        self.assertIn("X -299.400", self.request_tcp.getErrorMessage())
        self.request()
        self.app.processEvents()
        self.stage.invalidateFocusSample()
        self.sendReading()
        self.assertIn("Stage or lock state changed", self.request_tcp.getErrorMessage())

    def test_correction_error_reports_target(self):
        self.request()
        self.app.processEvents()
        self.fake.fail_prefix = "M Z="
        for _ in range(10):
            self.sendReading()
            if self.jobs:
                break
        self.runJob()
        self.sendReading()
        self.assertIn("Z correction failed toward 46.000", self.request_tcp.getErrorMessage())
        self.assertIn("cross 1/5, lock", self.request_tcp.getErrorMessage())
        self.assertIsNotNone(self.control.predictiveGuard())

    def test_invalid_input_and_test_messages(self):
        self.request(z=math.nan)
        self.assertTrue(self.request_tcp.hasError())
        self.request(target=None)
        self.assertTrue(self.request_tcp.hasError())
        self.request(z=300.)
        self.assertTrue(self.request_tcp.hasError())
        self.assertFalse(any(c.startswith("M ") for c in self.fake.commands))
        self.assertIsNotNone(self.control.predictiveGuard())

    def test_cancel_pending_and_timeout(self):
        self.request()
        self.mode.resetRun()
        self.app.processEvents()
        self.assertTrue(self.request_tcp.hasError())
        self.assertEqual(self.msg.getRefCount(), 0)
        self.request()
        self.app.processEvents()
        self.mode.timeout()
        self.assertEqual(self.msg.getRefCount(), 0)
        self.assertTrue(self.request_tcp.hasError())
        self.assertIsNone(self.mode.ready)

    def test_measured_offset_before_scan_is_saved(self):
        from storm_control.hal4000.focusLock import focusLock
        module = focusLock.FocusLock.__new__(focusLock.FocusLock)
        module.module_name, module.control, module.view = "focuslock", self.control, self.view
        def save(tcp_request):
            """Film through the focuslock module, and read the values back from XML."""
            self.request(target=.1)
            self.drive()
            x, y, z, _ = self.mode.ready
            self.mode.ready = x, y, z, -7.0123
            settings = motor.filmSettings.FilmSettings(tcp_request=tcp_request, film_length=40)
            self.mode.beginMovie(settings)
            message = halMessage.HalMessage(m_type="stop film", data={"film settings": settings,
                                                                      "number frames": 40})
            module.processMessage(message)
            saved = parameters.StormXMLObject()
            for response in message.getResponses():
                for field in response.getData().get("acquisition", []):
                    saved.add(field)
            with tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder) / "fov.xml")
                saved.saveToFile(path)
                return parameters.parameters(path, recurse=True)
        saved = save(True)
        self.assertAlmostEqual(saved.get("prescan_offset"), -7.0123)
        self.assertAlmostEqual(saved.get("lock_target"), .1)
        # A later movie without a prediction must not repeat the old value.
        self.assertFalse(save(False).has("prescan_offset"))

    def test_stale_field_and_incomplete_film(self):
        self.request()
        self.drive()
        self.mode.ready_at -= 10
        self.assertIsNotNone(self.control.predictiveGuard())
        settings = motor.filmSettings.FilmSettings(tcp_request=True, film_length=40)
        self.mode.beginMovie(settings)
        self.mode.completeMovie(settings, 35)
        self.assertFalse(self.mode.model.surface)

    def test_worker_queue_and_far_reinitialization(self):
        from storm_control.hal4000.halLib.halModule import runWorkerTask
        from storm_control.sc_hardware.appliedScientificInstrumentation import tigerModule
        with mock.patch.object(tigerModule.hardwareModule, "runHardwareTask", runWorkerTask):
            for x in (0., 3000.):
                self.request(x=x)
                self.msg.source = SimpleNamespace(module_name="tcp_control")
                end = time.monotonic() + 6.
                while self.msg.getRefCount() and time.monotonic() < end:
                    self.app.processEvents()
                    if self.jobs:
                        self.runJob()
                    self.sendReading()
                    time.sleep(.002)
                self.assertEqual(self.msg.getRefCount(), 0)
                self.assertFalse(self.request_tcp.hasError(), self.request_tcp.getErrorMessage())
                self.assertEqual(self.mode.model.seeds[-1][:2], (x, 0.))

    def test_recovery_and_motion_failure(self):
        self.request()
        self.drive()
        self.request(x=100.)
        self.app.processEvents()
        self.assertEqual(self.mode.phase, "passive")
        self.mode.timeout()
        self.assertTrue(self.mode.retried)
        self.mode.timeout()
        self.app.processEvents()
        self.assertEqual(self.mode.phase, "lock")
        self.drive()
        self.fake.fail_prefix = "M Z="
        self.request(x=150.)
        self.app.processEvents()
        self.assertTrue(self.request_tcp.hasError())
        self.assertIsNotNone(self.control.predictiveGuard())
        self.assertEqual(self.msg.getRefCount(), 0)

    def test_scan_samples_and_check_focus(self):
        self.request()
        self.drive()
        request = tcpMessage.TCPMessage(message_type="Check Focus Lock",
            message_data={"focus_scan": True})
        msg = halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})
        self.assertTrue(self.control.handleTCPMessage(msg))
        self.assertTrue(request.getResponse("focus_status"))
        self.assertFalse(self.jobs)
        settings = motor.filmSettings.FilmSettings(tcp_request=True, film_length=40)
        self.mode.beginMovie(settings)
        scan = self.stage.encoder_scan
        scan.scan_sent_at = time.monotonic()
        for i in range(30):
            stamp = int(i * 1e9 / 30)
            self.mode.handleQPDUpdate(dict(is_good=True, has_new_frame=True, offset=-i/15, two_spot_offset=-i/15,
                ir_timestamp_ns=stamp, ir_received_at=time.monotonic(), sample_started_at=time.monotonic(), sum=50000.))
            self.mode.handleNewFrame(None)
            self.mode.handleNewFrame(None)
        self.assertEqual(len(self.mode.rows), 30)
        # A positive stationary slope and negative HAL velocity imply decreasing offsets.
        scan.settings = motor.replace(scan.settings, step_size_um=.5, fps=40., travel_distance_um=20.)
        self.mode.completeMovie(settings, 40)
        self.assertEqual(len(self.mode.model.scans), 1)

    def test_warning_is_minor_and_real_error_wins(self):
        from storm_control.dave import daveActions
        from storm_control.hal4000.tcpControl import tcpControl
        from storm_control.sc_library import parameters
        from xml.etree import ElementTree
        movie = daveActions.DATakeMovie()
        movie.setup(ElementTree.fromstring(
            "<DATakeMovie><name>test</name><length>40</length></DATakeMovie>"))
        reply = tcpMessage.TCPMessage.fromJSON(movie.message.toJSON())
        action = tcpControl.TCPActionTakeMovie(tcp_message=reply)
        acq = parameters.StormXMLObject()
        acq.add(parameters.ParameterString(name="predictive_warning", value="Predictive Z deviation"))
        action.processMessage(halMessage.HalMessage(m_type="film lockout",
            data={"locked out": False, "acquisition parameters": acq}))
        warnings, errors = [], []
        movie.warning_signal.connect(warnings.append)
        movie.error_signal.connect(errors.append)
        movie.handleReply(reply)
        self.assertEqual(warnings, [reply])
        self.assertTrue(movie.isMinorWarning(reply))
        reply.setError(True, "write failed")
        movie.handleReply(reply)
        self.assertEqual(errors, [reply])
        self.assertFalse(movie.isMinorWarning(reply))
