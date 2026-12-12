"""Opt-in acquisition wall-clock timing, including asynchronous waits.

HAL_ACQUISITION_TIMING=1 enables timing in both HAL and Dave. If
ACQUISITION_TIMING_DIR is set, each process writes its own JSON-lines trace
there. Otherwise retain the original human-readable [ACQ ...] output.
Monotonic clocks measure durations; wall-clock timestamps correlate processes
on the same acquisition PC. No acquisition behavior depends on tracing.
"""

import atexit
from contextlib import contextmanager
from functools import wraps
import itertools
import json
import os
import sys
import threading
import time


_lock = threading.RLock()
_counter = itertools.count()
_app = "unknown"
_stream = None
_filename = None
_failed = False


def enabled():
    return os.environ.get("HAL_ACQUISITION_TIMING", "").strip().lower() in ("1", "true", "yes")


def _warn(message):
    try:
        print("Acquisition timing: " + message, file=sys.stderr, flush=True)
    except Exception:
        pass


def close():
    global _stream
    with _lock:
        if _stream is not None:
            try:
                _stream.close()
            except OSError:
                pass
            _stream = None


atexit.register(close)


def configure(app):
    """Called once by the application entry point; return the trace path."""
    global _app, _stream, _filename, _failed
    _app = app.lower()
    if not enabled():
        return None
    directory = os.environ.get("ACQUISITION_TIMING_DIR", "").strip()
    if not directory:
        return None
    with _lock:
        if _stream is not None:
            return _filename
        try:
            os.makedirs(directory, exist_ok=True)
            filename = "{}_timing_{}_{}.jsonl".format(_app, os.getpid(), time.time_ns())
            _filename = os.path.join(directory, filename)
            # One local file per process; avoid high-volume console output
            # and make the trace readable even before the process exits.
            _stream = open(_filename, "w", encoding="utf-8", buffering=1)
            _failed = False
        except OSError as error:
            _failed = True
            _warn("cannot open trace in {}: {}".format(directory, error))
            return None
    event("trace opened", file=_filename)
    _warn("writing " + _filename)
    return _filename


def mark():
    """Timestamp for a duration which does not need its own begin event."""
    if enabled():
        return time.perf_counter_ns(), time.time_ns()
    return None


def _emit(label, fields, clock=None, *, phase="event", span_id=None,
          operation=None, started=None):
    global _failed
    if _failed:
        return
    try:
        monotonic, wall = clock or (time.perf_counter_ns(), time.time_ns())
        record = {"version": 1, "app": _app, "pid": os.getpid(),
                  "thread_id": threading.get_ident(),
                  "thread": threading.current_thread().name,
                  "wall_ns": wall, "mono_ns": monotonic,
                  "event": label, "phase": phase, "details": fields}
        if span_id is not None:
            record["span_id"] = span_id
        if operation is not None:
            record["operation"] = operation
        if started is not None:
            record["start_wall_ns"] = started[1]
            record["start_mono_ns"] = started[0]
            record["elapsed_ms"] = (monotonic - started[0]) / 1.0e6
        with _lock:
            if _stream is not None:
                _stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            else:
                # Maintain compatibility with the earlier console profiler.
                printable = dict(fields)
                if started is not None:
                    printable["elapsed_ms"] = round(record["elapsed_ms"], 3)
                text = " ".join("{}={!r}".format(key, value) for key, value in printable.items())
                print("[ACQ {:.6f}] {} {}".format(monotonic / 1.0e9, label, text).rstrip(), flush=True)
    except Exception as error:
        # A full disk, bad trace path, or logging failure must not interrupt
        # a movie or change the original hardware exception behavior.
        _failed = True
        _warn("trace writing failed; timing disabled: " + str(error))


def event(label, **details):
    if enabled():
        _emit(label, details)


def duration(label, started, **details):
    """Record one elapsed interval (e.g. queue or mutex wait)."""
    if started is not None:
        _emit(label, details, phase="complete", operation=label, started=started)


def duration_if_slow(label, started, minimum_ms=5.0, **details):
    """Avoid a trace write for short per-frame operations."""
    if started is not None and time.perf_counter_ns() - started[0] >= minimum_ms * 1.0e6:
        duration(label, started, **details)


def begin(label, **details):
    started = mark()
    if started is None:
        return None
    token = (label, started, next(_counter), details)
    _emit(label + " begin", details, started, phase="begin",
          operation=label, span_id=token[2])
    return token


def end(token, **details):
    if token is not None:
        label, started, span_id, initial = token
        fields = dict(initial)
        fields.update(details)
        _emit(label + " end", fields, phase="end", operation=label,
              span_id=span_id, started=started)


@contextmanager
def span(label, **details):
    token = begin(label, **details)
    try:
        yield
    except BaseException as error:
        end(token, exception=type(error).__name__)
        raise
    else:
        end(token)


def timed(label=None, fields=None):
    """Time a synchronous function, without changing its signature/return."""
    def decorate(function):
        operation = label or function.__qualname__

        @wraps(function)
        def wrapper(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            details = {}
            if fields is not None:
                try:
                    details = fields(*args, **kwargs)
                except Exception:
                    # Diagnostic metadata must not affect the real call.
                    pass
            with span(operation, **details):
                return function(*args, **kwargs)
        return wrapper
    return decorate


def function_name(function):
    return getattr(function, "__qualname__", type(function).__name__)


def tcp_fields(message):
    """Only small timing-relevant fields, never full parameters or frame data."""
    if message is None or not enabled():
        return {}
    details = {}
    try:
        details.update(tcp_id=message.getID(), tcp_type=message.getType(),
                       test=message.isTest(), tcp_error=message.hasError())
        for key in ("stage_x", "stage_y", "stage_z", "length",
                    "reuse_encoder_scan", "num_focus_checks", "focus_scan",
                    "scan_range", "scan_step", "z_center"):
            value = message.getData(key)
            if value is not None:
                details[key] = value
        if message.getType() == "Take Movie":
            details["movie"] = message.getData("name")
        value = message.getResponse("focus_status")
        if value is not None:
            details["focus_status"] = value
    except Exception:
        pass
    return details


def hal_fields(message):
    if message is None or not enabled():
        return {}
    details = {}
    try:
        details.update(hal_id=message.m_id, hal_type=message.getType(),
                       source=getattr(message.source, "module_name", None))
        data = message.getData()
        if isinstance(data, dict):
            if "tcp message" in data:
                details.update(tcp_fields(data["tcp message"]))
            film = data.get("film settings", data.get("request"))
            if film is not None and hasattr(film, "getBasename"):
                details["movie"] = film.getBasename()
            for key in ("master", "locked out", "number frames"):
                if key in data:
                    details[key.replace(" ", "_")] = data[key]
    except Exception:
        pass
    return details
