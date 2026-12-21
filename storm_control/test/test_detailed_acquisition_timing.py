"""Acquisition traces, asynchronous action lifetimes and timeline summaries."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from storm_control.sc_library import acquisitionTiming as timing
from storm_control.sc_library import analyzeAcquisitionTiming as analyze


class TraceFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        env = mock.patch.dict(os.environ, HAL_ACQUISITION_TIMING="1",
                              ACQUISITION_TIMING_DIR=str(self.directory))
        env.start()
        self.addCleanup(env.stop)
        for name, value in (("_app", "unknown"), ("_stream", None), ("_filename", None), ("_failed", False)):
            patcher = mock.patch.object(timing, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(timing.close)

    def configure(self, app="HAL"):
        with redirect_stderr(io.StringIO()):
            return Path(timing.configure(app))

    def records(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TraceTests(TraceFixture):
    def test_trace_records_spans_waits_and_error_propagation(self):
        path = self.configure()
        token = timing.begin("async action", tcp_id=1)
        start = timing.mark()
        timing.duration("queue wait", start, module="camera1")
        with self.assertRaisesRegex(RuntimeError, "real failure"):
            with timing.span("device function"):
                raise RuntimeError("real failure")
        timing.end(token, success=True)
        records = self.records(path)
        self.assertTrue(all(record["app"] == "hal" for record in records))
        completed = [r for r in records if "elapsed_ms" in r]
        self.assertEqual({r["operation"] for r in completed}, {"async action", "queue wait", "device function"})
        self.assertTrue(all(r["elapsed_ms"] >= 0 and "start_wall_ns" in r for r in completed))
        error = next(r for r in completed if r["operation"] == "device function")
        self.assertEqual(error["details"]["exception"], "RuntimeError")

    def test_worker_threads_write_complete_json_lines_with_distinct_span_ids(self):
        path = self.configure()
        def worker(i):
            for j in range(12):
                with timing.span("worker", index=i, iteration=j):
                    pass
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        rows = [r for r in self.records(path) if r.get("operation") == "worker"]
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r["span_id"] for r in rows}), 48)

    def test_disabled_timing_does_not_create_a_file_or_call_metadata(self):
        with mock.patch.dict(os.environ, HAL_ACQUISITION_TIMING="0"):
            self.assertIsNone(timing.configure("Dave"))
            meta = mock.Mock(side_effect=AssertionError("must not be called"))
            @timing.timed(fields=meta)
            def f(x):
                return x + 1
            self.assertEqual(f(2), 3)
            meta.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_logging_failure_does_not_mask_hardware_failure(self):
        timing._stream = mock.Mock()
        timing._stream.write.side_effect = OSError("disk full")
        with redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "device failed"):
                with timing.span("device"):
                    raise RuntimeError("device failed")
        self.assertTrue(timing._failed)


class QtTraceTests(TraceFixture):
    @classmethod
    def setUpClass(cls):
        try:
            from PyQt5 import QtWidgets
        except ImportError:
            raise unittest.SkipTest("Qt is not installed")
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_dave_actions_time_asynchronous_and_reentrant_completion(self):
        from PyQt5 import QtCore
        from xml.etree import ElementTree
        from storm_control.dave import dave, daveActions

        path = self.configure("Dave")

        class FakeClient(QtCore.QObject):
            messageReceived = QtCore.pyqtSignal(object)
            def sendMessage(self, message):
                if message.isType("Check Focus Lock"):
                    message.addResponse("focus_status", False)
                # Simulate a reply even before startCommand returns.
                self.messageReceived.emit(message)

        engine = dave.CommandEngine()
        engine.HALClient = FakeClient()
        recipes = [
            (daveActions.DAMoveStage,
             "<DAMoveStage><stage_x>1</stage_x><stage_y>2</stage_y><stage_z>nan</stage_z></DAMoveStage>"),
            (daveActions.DACheckFocus, "<DACheckFocus><num_focus_checks>50</num_focus_checks></DACheckFocus>"),
            (daveActions.DATakeMovie, "<DATakeMovie><name>movie</name><length>40</length></DATakeMovie>"),
        ]
        actions = []
        for cls, xml in recipes:
            action = cls()
            action.setup(ElementTree.fromstring(xml))
            actions.append(action)
        pending = iter(actions)
        def next_action():
            action = next(pending, None)
            if action is not None:
                engine.startCommand(action)
        engine.done.connect(next_action)
        next_action()
        records = [r for r in self.records(path) if r.get("operation") == "Dave action"]
        self.assertEqual(len(records), 6)
        ends = [r["details"] for r in records if r["phase"] == "end"]
        self.assertEqual([r["action"] for r in ends], ["DAMoveStage", "DACheckFocus", "DATakeMovie"])
        self.assertEqual([r["outcome"] for r in ends], ["ok", "warning", "ok"])
        self.assertEqual(ends[0]["stage_y"], 2)
        self.assertIs(ends[1]["focus_status"], False)
        self.assertEqual(ends[2]["movie"], "movie")
        self.assertIsNone(engine._timing_action)

    def test_hal_message_queue_worker_and_buffered_mutex_timing(self):
        from PyQt5 import QtCore
        from storm_control.hal4000.halLib import halModule, halMessage
        from storm_control.sc_hardware.baseClasses import hardwareModule
        path = self.configure()
        module = halModule.HalModule(module_name="test_module")
        message = halMessage.HalMessage(m_type="sync", source=module)
        message.incRefCount()
        with redirect_stdout(io.StringIO()):
            module.handleMessage(message)
            module.queued_messages_timer.stop()
            module.nextMessage()
        self.assertEqual(message.getRefCount(), 0)

        task = mock.Mock()
        worker = halModule.HalWorker(message=message, task=task, module_name="test_module")
        worker.timing_queued = timing.mark()
        worker.run()
        task.assert_called_once()
        self.assertTrue(worker.isFinished())

        fn = hardwareModule.BufferedFunctionality(device_mutex=QtCore.QMutex())
        buffered = hardwareModule.HardwareWorker(task=fn.run, args=[lambda: 42, [], None],
                                                 timing_fields={"function": "sample"})
        buffered.timing_queued = timing.mark()
        buffered.run()
        self.assertTrue(buffered.isFinished())
        self.assertFalse(fn.busy)
        operations = {r.get("operation") for r in self.records(path)}
        self.assertTrue({"HAL module queue", "HAL module handler", "HAL worker queue",
                         "HAL worker task", "hardware worker queue", "hardware task",
                         "hardware mutex wait"}.issubset(operations))


BASE = 1700000000000000000


def stamp(app, ms):
    return dict(version=1, app=app, pid=1 if app == "dave" else 2,
                wall_ns=BASE + int(ms * 1.0e6),
                mono_ns=int(ms * 1.0e6) + (1000000 if app == "hal" else 700000000))


def event(app, ms, name, **details):
    return dict(stamp(app, ms), event=name, phase="event", details=details)


def interval(app, start, end, operation, **details):
    begin = stamp(app, start)
    return dict(stamp(app, end), event=operation + " end", operation=operation, phase="end",
                details=details, elapsed_ms=end-start,
                start_wall_ns=begin["wall_ns"], start_mono_ns=begin["mono_ns"])


def synthetic_traces():
    dave = [
        interval("dave", 0, 10, "Dave action", tcp_type="Take Movie", test=True, movie="validate"),
        interval("dave", 20, 90, "Dave action", tcp_type="Set Directory", outcome="ok"),
        interval("dave", 100, 300, "Dave action", tcp_type="Move Stage", stage_x=0, stage_y=0),
        interval("dave", 325, 625, "Dave action", tcp_type="Check Focus Lock", focus_status=True),
        interval("dave", 650, 2650, "Dave action", tcp_type="Take Movie",
                 movie="FOV_1", tcp_id=10, length=40, outcome="ok"),
        interval("dave", 2700, 3200, "Dave action", tcp_type="Move Stage",
                 stage_x=0, stage_y=257.29, tcp_id=11),
        interval("dave", 3250, 3450, "Dave action", tcp_type="Check Focus Lock", focus_status=True),
        interval("dave", 3500, 5500, "Dave action", tcp_type="Take Movie",
                 movie="FOV_2", tcp_id=10, length=40, outcome="ok"),
    ]
    hal = []
    for name, offset in (("FOV_1", 0), ("FOV_2", 2850)):
        path = r"E:\Data" + "/" + name
        for ms, label in ((680, "movie request"), (730, "initial camera stop finished"),
                          (820, "prepare film modules"), (1000, "first time-base frame"),
                          (2000, "last time-base frame"), (2050, "time-base camera finished"),
                          (2200, "cameras and writer signals stopped"), (2470, "stop-film modules finished")):
            hal.append(event("hal", ms + offset, label, movie=path))
        hal.append(event("hal", 660 + offset, "TCP receive", tcp_id=10, tcp_type="Take Movie"))
        hal.append(event("hal", 2600 + offset, "TCP send", tcp_id=10, tcp_type="Take Movie"))
        hal.append(event("hal", 900 + offset, "start cameras", phase="run"))
        hal.append(event("hal", 2350 + offset, "HAL message queued", hal_type="stop film",
                         hal_id=100 + offset, movie=path))
        hal.append(event("hal", 2520 + offset, "film lockout", locked=False))
        hal.append(interval("hal", 2200 + offset, 2300 + offset, "close writer"))
        hal.append(interval("hal", 2350 + offset, 2420 + offset, "Tiger restore focus Z"))
        # Concurrent camera starts: their sum must not replace actual
        # camera-arm wall time in the FOV table.
        hal.append(interval("hal", 910 + offset, 970 + offset, "camera SDK start", camera="camera1"))
        hal.append(interval("hal", 910 + offset, 980 + offset, "camera SDK start", camera="camera2"))
    hal.append(event("hal", 2710, "TCP receive", tcp_id=11, tcp_type="Move Stage"))
    hal.append(event("hal", 3190, "TCP send", tcp_id=11, tcp_type="Move Stage"))
    hal.append(interval("hal", 2720, 3170, "XY move and wait"))
    hal.append(event("hal", 3255, "focus check poll", good_lock=False))
    hal.append(event("hal", 3355, "focus check poll", good_lock=True))
    hal.append(event("hal", 3265, "focus correction requested"))
    hal.append(interval("hal", 3270, 3330, "Tiger focus correction"))
    return dave, hal


class AnalyzerTests(unittest.TestCase):
    def test_fov_partition_and_cross_process_alignment(self):
        dave, hal = synthetic_traces()
        first, second = analyze.summarize_fovs(dave, hal)
        self.assertEqual(first["movie"], "FOV_1")
        self.assertEqual(first["move_stage_ms"], 200)
        self.assertEqual(first["focus_check_ms"], 300)
        self.assertEqual(first["other_pre_movie_ms"], 50)
        self.assertEqual(first["movie_startup_ms"], 350)
        self.assertEqual(first["first_to_last_frame_ms"], 1000)
        self.assertEqual(first["movie_teardown_ms"], 650)
        self.assertEqual(first["camera_arm_and_trigger_ms"], 100)
        self.assertEqual(first["writer_close_ms"], 100)
        self.assertEqual(first["restore_focus_z_ms"], 70)
        self.assertEqual(first["stop_film_modules_ms"], 120)
        self.assertEqual(first["hal_movie_tcp_ms"], 1940)
        self.assertIsNone(first["previous_last_to_first_ms"])
        self.assertEqual(second["previous_last_to_first_ms"], 1850)
        self.assertEqual(second["previous_first_to_first_ms"], 2850)
        self.assertAlmostEqual(second["xy_jump_um"], 257.29)
        self.assertEqual(second["other_pre_movie_ms"], 150)
        self.assertEqual(second["hal_move_tcp_ms"], 480)
        self.assertEqual(second["xy_hardware_move_ms"], 450)
        self.assertEqual(second["focus_polls"], 2)
        self.assertEqual(second["focus_corrections"], 1)
        self.assertEqual(second["focus_correction_ms"], 60)
        # The repeated TCP ID is matched within this movie, not to FOV_1.
        self.assertEqual(second["hal_movie_tcp_ms"], 1940)

    def test_missing_markers_are_not_reported_as_zero(self):
        dave, hal = synthetic_traces()
        rows = analyze.summarize_fovs(dave, [])
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]["first_to_last_frame_ms"])
        self.assertIsNone(rows[0]["movie_startup_ms"])
        self.assertIsNone(rows[1]["focus_polls"])
        self.assertEqual(rows[0]["take_movie_ms"], 2000)

    def test_message_lifetimes_and_sync(self):
        records = [
            event("hal", 10, "HAL message queued", hal_id=1, hal_type="start film", source="film"),
            event("hal", 30, "HAL message sent", hal_id=1, hal_type="start film", source="film"),
            event("hal", 70, "HAL module acknowledged", hal_id=1, module="camera1"),
            event("hal", 110, "HAL module acknowledged", hal_id=1, module="tiger_controller"),
            event("hal", 120, "HAL message processed", hal_id=1),
            event("hal", 40, "HAL message queued", hal_id=2, hal_type="sync", source="film"),
            event("hal", 120, "HAL message sync reached", hal_id=2),
        ]
        rows = {r["hal_id"]: r for r in analyze.summarize_hal_messages(records)}
        self.assertEqual(rows[1]["queue_ms"], 20)
        self.assertEqual(rows[1]["dispatch_ms"], 90)
        self.assertEqual(rows[1]["last_ack_module"], "tiger_controller")
        self.assertEqual(rows[2]["queue_ms"], 80)
        self.assertIsNone(rows[2]["dispatch_ms"])

    def test_command_stats_and_cli_reports(self):
        dave, hal = synthetic_traces()
        hal.extend([interval("hal", 200, 210, "Tiger serial", command="M X=10.0 Y=-20.0"),
                    interval("hal", 300, 330, "Tiger serial", command="M X=5.0 Y=12.0")])
        stats = analyze.summarize_functions(hal)
        commands = [r for r in stats if r["operation"] == "Tiger serial"]
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0]["calls"], 2)
        self.assertEqual(commands[0]["median_ms"], 20)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, records in (("hal", hal), ("dave", dave)):
                path = root / (name + "_timing_test.jsonl")
                path.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(analyze.main([directory]), 0)
            self.assertIn("previous_last_to_first_ms", output.getvalue())
            for name in ("fov_timing.csv", "function_timing.csv", "hal_message_timing.csv"):
                self.assertTrue((root / name).stat().st_size > 100)


if __name__ == "__main__":
    unittest.main()
