"""Exercise the saved .off format with a simulated camera and stage."""
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PyQt5 import QtCore
from storm_control.hal4000.focusLock.lockControl import LockControl, OffsetColumns
from storm_control.test.test_ir_camera_offset_metrics import ir, ucScientificCameraModule
from storm_control.test.test_tiger_encoder_scan import FakeTiger, TigerEncoderScan, EncoderScanSettings


class OffsetFileTests(unittest.TestCase):
    def test_movie(self):
        self.check_movie(False)

    def test_optional_tiff_counter(self):
        with mock.patch("storm_control.hal4000.focusLock.lockControl.tifffile.TiffWriter"):
            self.check_movie(True)

    def check_movie(self, diagnostics):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "fov"
            ctrl = LockControl(configuration={"diagnostics_mode": diagnostics})
            ctrl.qpd_functionality = mock.Mock()
            ctrl.qpd_functionality.getType.return_value = "camera"
            ctrl.working = True
            ctrl.lock_mode = mock.Mock()
            ctrl.lock_mode.lm_target = 0.3
            ctrl.lock_mode.getWaveform.return_value = None
            scan = TigerEncoderScan(FakeTiger())
            scan.initialize()
            scan.apply_settings(EncoderScanSettings(enabled=True, step_size_um=0.3,
                                                    travel_distance_um=12., fps=40.))
            ctrl.z_stage_functionality = mock.Mock(encoder_scan=scan)
            ctrl.z_stage_functionality.getCurrentPosition.return_value = -20.
            film = mock.Mock()
            film.isSaved.return_value = True
            film.getBasename.return_value = str(base)
            ctrl.startFilm(film)
            scan.start_scan()
            now = time.monotonic()
            state = dict(offset=0.4, sum=54, is_good=True, ir_sample=6, ir_frame=111,
                         ir_timestamp_ns=10000000000000001, ir_received_at=now,
                         ir_fit_finished=now, ir_exposure_us=33334)
            ctrl.lock_mode.getQPDState.return_value = state
            for n in (0, 1):
                ctrl.handleNewFrame(SimpleNamespace(frame_number=n))
            ctrl.lock_mode.getQPDState.return_value = None
            ctrl.handleNewFrame(SimpleNamespace(frame_number=2))
            scan.stop_scan()
            ctrl.stopFilm()
            path = base.with_suffix(".off")
            self.assertEqual(list(Path(folder).iterdir()), [path])
            header, first, second, missing = path.read_text().splitlines()
            self.assertEqual(header.split()[:5], "frame offset power stage-z good-offset".split())
            self.assertTrue(first.startswith("1 0.400000 54.000000 -20.000000 1 "))
            if diagnostics:
                self.assertEqual(header.split()[5:7], ["tif-counter", "main-ms"])
                self.assertEqual(first.split()[5], "0")
            else:
                self.assertEqual(header.split()[5], "main-ms")
            for row in (first, second, missing):
                self.assertEqual(len(row.split()), len(header.split()))
                list(map(float, row.split()))
            a, b, m = [dict(zip(header.split(), row.split())) for row in (first, second, missing)]
            self.assertEqual((a["ir-new"], b["ir-new"]), ("1", "0"))
            self.assertEqual(a["ir-time-ns"], "10000000000000001")
            self.assertEqual(a["ir-frame"], b["ir-frame"])
            self.assertEqual(float(a["scan-vz-um-s"]), -12.)
            self.assertLessEqual(float(a["scan-send-ms"]), float(a["scan-ack-ms"]))
            self.assertEqual(m["ir-time-ns"], "nan")
            self.assertEqual(m["good-offset"], "0")
            self.assertGreaterEqual(float(b["ir-age-ms"]), float(a["ir-age-ms"]))

    def test_prefilm_sample_old_scan_and_absent_sdk_fields(self):
        cols = OffsetColumns()
        cols.origin = 10.0
        stage = SimpleNamespace(encoder_scan=SimpleNamespace(scan_sent_at=9.0))
        state = dict(ir_sample=1, ir_received_at=9.99, ir_fit_finished=10.001)
        values = cols.values(state, stage, None, 10.025)
        row = dict(zip(cols.headers, map(float, values.split())))
        self.assertEqual(row["ir-new"], 0)
        self.assertEqual(row["ir-process-ms"], 11.)
        self.assertEqual(row["ir-age-ms"], 35.)
        self.assertTrue(math.isnan(row["ir-time-ns"]))
        self.assertTrue(math.isnan(row["scan-send-ms"]))

    def test_sdk_metadata_and_missed_poll(self):
        pixels = np.ones((2, 2), dtype=np.uint16)
        sdk = mock.Mock(is_armed=True)
        sdk.get_pending_frame_or_null.side_effect = [
            SimpleNamespace(frame_count=7, time_stamp_relative_ns_or_null=0, image_buffer=pixels),
            None, SimpleNamespace(image_buffer=pixels)]
        cam = ir.Camera.__new__(ir.Camera)
        cam.camera, cam.transpose, cam.disposed = sdk, False, False
        cam.getImage()
        self.assertEqual((cam.frame_count, cam.frame_time_ns), (7, 0))
        cam.getImage()
        self.assertIsNone(cam.received_at)
        self.assertIsNone(cam.frame_count)
        cam.getImage()
        self.assertIsNotNone(cam.received_at)
        self.assertIsNone(cam.frame_time_ns)

    def test_worker_preserves_metadata_per_update(self):
        camera, signal = mock.Mock(), mock.Mock()
        camera.cam = SimpleNamespace(frame_count=5, frame_time_ns=1234,
                                     received_at=1.0, exposure_set_us=33334)
        camera.getImage.return_value = [None] * 6
        camera.displayImageIsBlurred.return_value = False
        camera.qpdScan.return_value = (500, 2., True, True, 2.)
        thread = ucScientificCameraModule.UC480ScanThread(
            camera=camera, device_mutex=QtCore.QMutex(), qpd_update_signal=signal,
            reps=1, units_to_microns=0.1)
        signal.emit.side_effect = lambda state: setattr(thread, "running", False)
        thread.run()
        first = signal.emit.call_args[0][0]
        self.assertEqual(first["ir_frame"], 5)
        self.assertEqual(first["ir_timestamp_ns"], 1234)
        self.assertEqual(first["offset"], 0.2)
        thread.reps = 2
        thread.run()
        second = signal.emit.call_args[0][0]
        self.assertEqual(second["ir_sample"], 2)
        self.assertIsNone(second["ir_frame"])
        self.assertEqual(first["ir_sample"], 1)
