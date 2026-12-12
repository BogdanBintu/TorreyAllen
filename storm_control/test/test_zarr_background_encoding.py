"""Background square-root encoding with real Zarr stores, no camera hardware."""

import ctypes
import gc
import importlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import weakref

import numpy as np
import zarr
from PyQt5 import QtCore

from storm_control.hal4000.camera import cameraControl, frame
from storm_control.hal4000.film import filmSettings
from storm_control.hal4000.halLib import imagewriters as iw
from storm_control.sc_library import acquisitionTiming as timing


def reference_encode(raw):
    # The original HAL pixel mapping, including saturation at 255.
    return np.clip(np.rint(np.sqrt(raw.astype(np.float32))), 0, 255).astype(np.uint8)


class FakeCamera(QtCore.QObject):
    newFrame = QtCore.pyqtSignal(object)
    stopped = QtCore.pyqtSignal()

    def __init__(self, shape, extension="c1"):
        super().__init__()
        h, w = shape
        self.parameters = {"x_pixels": w, "y_pixels": h,
                           "bytes_per_frame": 2 * w * h, "extension": extension,
                           "x_bin_cam": 1, "y_bin_cam": 1}

    def getParameter(self, name):
        return self.parameters[name]


class BackgroundEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The real Numba function, warmed in the same way as ZarrFastFile.
        iw.uint16_to_sqrt_uint8(np.zeros(1, dtype=np.uint16), iw.SQRT_LUT)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def streamer(self, shape=(4, 8), **kwds):
        return iw.ZarrStreamer(str(self.directory / "stream.zarr"), shape,
                               sqrt_encode=True, **kwds)

    def writer(self, shape=(4, 8), extension="c1"):
        camera = FakeCamera(shape, extension)
        settings = filmSettings.FilmSettings(basename=str(self.directory / "movie"),
                                             filetype=".comp.zarr", film_length=40)
        writer = iw.createFileWriter(camera, settings)
        self.assertIsInstance(writer, iw.ZarrCompFile)
        return writer, camera

    def finish(self, writer, camera):
        with mock.patch.object(iw, "get_free_space_mb", return_value=100000.0):
            camera.stopped.emit()
        writer.closeWriter()
        self.assertFalse(writer.streamer.thread.is_alive())

    def saved(self, writer):
        return zarr.open_array(writer.filename, mode="r")

    def test_all_uint16_values_match_original_mapping_on_disk(self):
        raw = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        streamer = self.streamer(raw.shape, batch_size=8)
        try:
            streamer.add_frame(raw)
        finally:
            streamer.close()
        saved = zarr.open_array(streamer.filename, mode="r")
        self.assertEqual(saved.dtype, np.dtype("uint8"))
        self.assertEqual(saved.shape, (1, 256, 256))
        np.testing.assert_array_equal(saved[0], reference_encode(raw))
        self.assertEqual(int(saved[0, -1, -1]), 255)

    def test_stable_frame_uses_existing_buffer_on_background_thread(self):
        raw = np.arange(32, dtype=np.uint16).reshape(4, 8).copy()
        expected = reference_encode(raw)
        owner = weakref.ref(raw)
        address = raw.ctypes.data
        entered, release = threading.Event(), threading.Event()
        calls = []
        real_encoder = iw.uint16_to_sqrt_uint8

        def encoder(data, lut):
            if data.size > 1:
                calls.append((threading.get_ident(), data.ctypes.data, data.dtype))
                entered.set()
                if not release.wait(5.0):
                    raise RuntimeError("Test timed out waiting for encoder release")
            return real_encoder(data, lut)

        with mock.patch.object(iw, "uint16_to_sqrt_uint8", side_effect=encoder):
            writer, camera = self.writer()
            try:
                camera.newFrame.emit(frame.Frame(raw, 0, 8, 4, "camera1",
                                                 data_is_stable=True))
                # The encoder is blocked, yet saveFrame returned promptly and
                # counted this frame. The worker, not HAL, owns the lookup.
                self.assertTrue(entered.wait(3.0))
                self.assertEqual(writer.number_frames, 1)
                self.assertEqual(calls, [(writer.streamer.thread.ident, address,
                                          np.dtype("uint16"))])
                self.assertNotEqual(calls[0][0], threading.get_ident())
                del raw
                gc.collect()
                self.assertIsNotNone(owner(), "Queued frame lost its backing array")
                self.assertEqual(writer.streamer.queue.maxsize, 8)
                self.assertEqual(writer.streamer.input_dtype.itemsize * 8, 16)
            finally:
                release.set()
                self.finish(writer, camera)
        np.testing.assert_array_equal(self.saved(writer)[0], expected)

    def test_reused_and_strided_buffers_get_independent_snapshots(self):
        reusable = np.zeros((4, 8), dtype=np.uint16)
        backing = np.arange(64, dtype=np.uint16).reshape(4, 16)
        view = backing[:, ::2]
        expected = []
        entered, release = threading.Event(), threading.Event()
        real_encoder = iw.uint16_to_sqrt_uint8

        def encoder(data, lut):
            if data.size > 1:
                entered.set()
                if not release.wait(5.0):
                    raise RuntimeError("Test timed out waiting for encoder release")
            return real_encoder(data, lut)

        with mock.patch.object(iw, "uint16_to_sqrt_uint8", side_effect=encoder):
            writer, camera = self.writer()
            try:
                for i, value in enumerate((49, 121)):
                    reusable.fill(value)
                    expected.append(reference_encode(reusable))
                    # Default Frame ownership is deliberately conservative.
                    writer.saveFrame(frame.Frame(reusable, i, 8, 4, "camera1"))
                    if i == 0:
                        self.assertTrue(entered.wait(3.0))
                reusable.fill(65535)
                expected.append(reference_encode(view))
                writer.saveFrame(frame.Frame(view, 2, 8, 4, "camera1"))
                backing.fill(65535)
            finally:
                release.set()
                self.finish(writer, camera)
        np.testing.assert_array_equal(self.saved(writer)[:], np.stack(expected))

    def test_four_channels_keep_order_counts_and_existing_metadata(self):
        writers = [self.writer(extension="c" + str(n + 1)) for n in range(4)]
        finished = set()
        expected = [[] for _ in writers]
        try:
            # Thirteen frames per camera exercise full batches and a final
            # partial batch, across four independent background workers.
            for n in range(13):
                for channel, (writer, camera) in enumerate(writers):
                    raw = (np.arange(32, dtype=np.uint16).reshape(4, 8)
                           + np.uint16(200 * channel + 41 * n))
                    expected[channel].append(reference_encode(raw))
                    writer.saveFrame(frame.Frame(raw, n, 8, 4,
                                                 "camera" + str(channel + 1),
                                                 data_is_stable=True))
            for writer, camera in writers:
                self.finish(writer, camera)
                finished.add(writer)
        finally:
            for writer, camera in writers:
                if writer not in finished:
                    writer.streamer.close()
        for channel, (writer, _) in enumerate(writers):
            saved = self.saved(writer)
            self.assertEqual(saved.shape, (13, 4, 8))
            self.assertEqual(saved.dtype, np.dtype("uint8"))
            self.assertEqual(saved.chunks, (1, 4, 8))
            self.assertEqual(saved.metadata.zarr_format, 3)
            self.assertEqual(saved.attrs["axes"], ["t", "y", "x"])
            self.assertEqual(saved.attrs["raw_dtype"], "uint16")
            self.assertEqual(saved.attrs["encoding"],
                             "clip(round(sqrt(raw)), 0, 255).astype(uint8)")
            self.assertEqual(saved.attrs["number_frames"], 13)
            self.assertIn("number of frames = 13",
                          Path(writer.basename + ".inf").read_text())
            np.testing.assert_array_equal(saved[:], np.stack(expected[channel]))

    def test_bounded_queue_applies_backpressure_without_dropping_frames(self):
        streamer = self.streamer(queue_size=1, batch_size=1)
        entered, release, done = threading.Event(), threading.Event(), threading.Event()
        errors = []
        encoder = iw.uint16_to_sqrt_uint8

        def gated(data, lut):
            entered.set()
            if not release.wait(5.0):
                raise RuntimeError("Test timed out waiting for encoder release")
            return encoder(data, lut)

        def enqueue_third():
            try:
                streamer.add_frame(np.full((4, 8), 144, dtype=np.uint16))
            except Exception as error:
                errors.append(error)
            finally:
                done.set()

        producer = None
        with mock.patch.object(iw, "uint16_to_sqrt_uint8", side_effect=gated):
            try:
                streamer.add_frame(np.full((4, 8), 16, dtype=np.uint16))
                self.assertTrue(entered.wait(3.0))
                streamer.add_frame(np.full((4, 8), 64, dtype=np.uint16))
                producer = threading.Thread(target=enqueue_third)
                producer.start()
                self.assertFalse(done.wait(0.05), "Queue no longer enforces its bound")
                release.set()
                self.assertTrue(done.wait(5.0))
                self.assertEqual(errors, [])
            finally:
                release.set()
                if producer is not None:
                    producer.join(5.0)
                streamer.close()
        saved = zarr.open_array(streamer.filename, mode="r")[:]
        np.testing.assert_array_equal(saved[:, 0, 0], [4, 8, 12])
        self.assertEqual(saved.shape, (3, 4, 8))

    def test_encode_failure_surfaces_during_close_without_success_metadata(self):
        writer, camera = self.writer()
        with mock.patch.object(iw, "uint16_to_sqrt_uint8",
                               side_effect=ValueError("simulated conversion failure")):
            try:
                writer.saveFrame(frame.Frame(np.zeros(32, dtype=np.uint16),
                                             0, 8, 4, "camera1"))
            except RuntimeError:
                # Failure can be noticed by the producer immediately.
                pass
            writer.streamer.thread.join(5.0)
            self.assertFalse(writer.streamer.thread.is_alive())
            with self.assertRaisesRegex(RuntimeError, "Background Zarr writing failed") as cm:
                self.finish(writer, camera)
            self.assertIsInstance(cm.exception.__cause__, ValueError)
            self.assertFalse(Path(writer.basename + ".inf").exists())
            self.assertNotIn("number_frames", self.saved(writer).attrs)

    def test_invalid_data_is_rejected_before_enqueuing(self):
        writer, camera = self.writer()
        try:
            with self.assertRaisesRegex(TypeError, "Expected uint16"):
                writer.saveFrame(frame.Frame(np.zeros(32, dtype=np.uint8),
                                             0, 8, 4, "camera1"))
            with self.assertRaisesRegex(ValueError, "Expected 32 pixels"):
                writer.saveFrame(frame.Frame(np.zeros(8, dtype=np.uint16),
                                             0, 8, 4, "camera1"))
            self.assertEqual(writer.number_frames, 0)
            with self.assertRaises(TypeError):
                writer.streamer.add_frame(np.zeros((4, 8), dtype=np.uint8))
        finally:
            self.finish(writer, camera)
        self.assertEqual(self.saved(writer).shape[0], 0)
        with self.assertRaisesRegex(ValueError, "requires uint8 output"):
            self.streamer(dtype="uint16")

    def test_existing_nonencoding_streamer_still_writes_raw_dtype(self):
        raw = np.arange(32, dtype=np.uint16).reshape(4, 8) + 300
        streamer = iw.ZarrStreamer(str(self.directory / "raw.zarr"), raw.shape,
                                   dtype="uint16")
        try:
            streamer.add_frame(raw)
        finally:
            streamer.close()
        saved = zarr.open_array(streamer.filename, mode="r")
        self.assertEqual(saved.dtype, np.dtype("uint16"))
        np.testing.assert_array_equal(saved[0], raw)

    def test_profiler_distinguishes_producer_and_worker(self):
        encoder = iw.uint16_to_sqrt_uint8

        def timed_encoder(data, lut):
            if data.size > 1:
                time.sleep(0.01)  # Guarantee a slow-encoding trace record.
            return encoder(data, lut)

        with mock.patch.dict(os.environ, HAL_ACQUISITION_TIMING="1",
                             ACQUISITION_TIMING_DIR=str(self.directory)):
            with mock.patch.multiple(timing, _app="unknown", _stream=None,
                                     _filename=None, _failed=False):
                path = timing.configure("HAL")
                try:
                    with mock.patch.object(iw, "uint16_to_sqrt_uint8", side_effect=timed_encoder):
                        writer, camera = self.writer()
                        try:
                            writer.saveFrame(frame.Frame(np.ones(32, dtype=np.uint16),
                                                         0, 8, 4, "camera1",
                                                         data_is_stable=True))
                        finally:
                            self.finish(writer, camera)
                finally:
                    timing.close()
        records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        encoding = [r for r in records if r.get("operation") == "Zarr frame encoding"]
        enqueue = [r for r in records if r.get("operation") == "Zarr frame enqueue"]
        self.assertEqual(len(encoding), 1)
        self.assertEqual(len(enqueue), 1)
        self.assertEqual(encoding[0]["thread"], "zarr-writer")
        self.assertEqual(enqueue[0]["thread_id"], threading.get_ident())
        self.assertTrue(enqueue[0]["details"]["shared_buffer"])


class PhotometricsBufferTests(unittest.TestCase):
    def test_captured_frames_remain_owned_after_the_sdk_ring_is_reused(self):
        # PVCAM defines a Windows callback at import time. On Linux this
        # substitutes only the callback convention; no DLL is ever loaded.
        with mock.patch.object(ctypes, "WINFUNCTYPE",
                               getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE),
                               create=True):
            pvcam = importlib.import_module("storm_control.sc_hardware.photometrics.pvcam")

        class FakeSDK:
            def __init__(self):
                self.ring = np.zeros(32, dtype=np.uint16)
                self.index = 0

            def pl_exp_get_oldest_frame(self, camera, address):
                self.ring.fill(9 + 7 * self.index)
                ctypes.cast(address, ctypes.POINTER(ctypes.c_void_p))[0] = self.ring.ctypes.data
                return 1

            def pl_exp_unlock_oldest_frame(self, camera):
                self.ring.fill(65535)
                self.index += 1
                return 1

        camera = pvcam.PVCAMCamera.__new__(pvcam.PVCAMCamera)
        camera.n_captured = pvcam.pvc.uns32(2)
        camera.n_processed = 0
        camera.buffer_len = 5
        camera.frame_bytes = 64
        camera.frame_x, camera.frame_y = 8, 4
        camera.hcam = None
        sdk = FakeSDK()
        with mock.patch.object(pvcam, "pvcam", sdk):
            captured, size = camera.getFrames()
        self.assertTrue(all(item.data_is_stable for item in captured))
        np.testing.assert_array_equal(captured[0].getData(), np.full(32, 9))
        np.testing.assert_array_equal(captured[1].getData(), np.full(32, 16))
        self.assertFalse(np.shares_memory(captured[0].getData(), sdk.ring))
        self.assertFalse(np.shares_memory(captured[0].getData(), captured[1].getData()))

        # Check propagation through the real generic HWCameraControl loop.
        # An unmarked driver frame must remain conservative.
        borrowed = types.SimpleNamespace(getData=lambda: sdk.ring)
        driver = types.SimpleNamespace(startAcquisition=lambda: None,
                                       stopAcquisition=lambda: None,
                                       getFrames=lambda: ([*captured, borrowed], size))
        emitted = []
        control = types.SimpleNamespace(camera=driver, camera_name="camera1",
                                        camera_mutex=QtCore.QMutex(), frame_number=0,
                                        film_length=3, msleep=lambda ms: None,
                                        newData=types.SimpleNamespace(emit=emitted.extend))
        cameraControl.HWCameraControl.run(control)
        self.assertEqual([f.data_is_stable for f in emitted], [True, True, False])
        self.assertIs(emitted[0].getData(), captured[0].getData())
        self.assertIs(emitted[1].getData(), captured[1].getData())


if __name__ == "__main__":
    unittest.main()
