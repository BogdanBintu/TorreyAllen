r"""Summarize paired HAL/Dave acquisition traces without loading GUI/hardware.

Usage: python -m storm_control.sc_library.analyzeAcquisitionTiming C:\Data\AcquisitionTiming
The latest trace for each application is selected unless --hal/--dave are set.
Durations within a process use its monotonic clock; cross-process boundaries
use wall timestamps. Nested/parallel operations are not additive.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import json
import math
import ntpath
from pathlib import Path
import re
import statistics


def fields(record):
    return record.get("details", {})


def startpoint(record):
    return dict(app=record["app"], pid=record["pid"],
                wall_ns=record["start_wall_ns"], mono_ns=record["start_mono_ns"])


def elapsed(a, b):
    if a is None or b is None:
        return None
    key = "mono_ns" if (a["app"], a["pid"]) == (b["app"], b["pid"]) else "wall_ns"
    value = (b[key] - a[key]) / 1.0e6
    # A clock discontinuity or missing/out-of-order phase must not appear
    # as a successful zero-duration operation.
    return value if value >= 0 else None


class Timeline:
    def __init__(self, records):
        self.records = sorted(records, key=lambda record: record["wall_ns"])
        self.times = [record["wall_ns"] for record in self.records]

    def window(self, start, end):
        return self.records[bisect_left(self.times, start):bisect_right(self.times, end)]


def read_trace(path):
    records, invalid = [], 0
    if path is not None:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    if record.get("version") != 1 or not all(
                            key in record for key in ("app", "pid", "wall_ns", "mono_ns", "event", "phase")):
                        raise ValueError("Unrecognized trace format")
                    records.append(record)
                except (ValueError, TypeError, AttributeError):
                    invalid += 1
    if invalid:
        print("Warning: ignored {} invalid/incomplete trace lines in {}.".format(invalid, path))
    return records


def _event(records, name, match=lambda record: True, last=False):
    candidates = reversed(records) if last else records
    return next((r for r in candidates if r["event"] == name and match(r)), None)


def _completed(records, operation):
    return [r for r in records if r.get("operation") == operation and
            r["phase"] in ("end", "complete") and isinstance(r.get("elapsed_ms"), (int, float))]


def _sum_duration(records, operations):
    values = [r["elapsed_ms"] for r in records
              if r.get("operation") in operations and r["phase"] in ("end", "complete")
              and isinstance(r.get("elapsed_ms"), (int, float))]
    return sum(values) if values else None


def _tcp_roundtrip(action, hal):
    if action is None:
        return None
    data = fields(action)
    records = hal.window(action["start_wall_ns"], action["wall_ns"])
    match = lambda r: (fields(r).get("tcp_id") == data.get("tcp_id") and
                       fields(r).get("tcp_type") == data.get("tcp_type") and
                       not fields(r).get("test", False))
    return elapsed(_event(records, "TCP receive", match),
                   _event(records, "TCP send", match, last=True))


def _action_duration(actions, tcp_type):
    values = [a["elapsed_ms"] for a in actions if fields(a).get("tcp_type") == tcp_type]
    return sum(values) if values else None


def summarize_fovs(dave_records, hal_records):
    """One row per actual Take Movie action; missing phases remain blank."""
    actions = [r for r in _completed(dave_records, "Dave action") if not fields(r).get("test", False)]
    actions.sort(key=lambda r: r["start_wall_ns"])
    hal = Timeline(hal_records)
    pending = []
    previous_movie = previous_first = previous_last = None
    previous_xy = None
    rows = []
    for action in actions:
        data = fields(action)
        if data.get("tcp_type") != "Take Movie":
            pending.append(action)
            continue

        start = startpoint(action)
        movie_records = hal.window(action["start_wall_ns"], action["wall_ns"])
        movie = data.get("movie")

        def same_movie(record):
            name = fields(record).get("movie")
            return bool(movie and name and ntpath.basename(str(name)) == ntpath.basename(str(movie)))

        request = _event(movie_records, "movie request", same_movie)
        first = _event(movie_records, "first time-base frame", same_movie)
        last = _event(movie_records, "last time-base frame", same_movie, last=True)
        camera_stopped = _event(movie_records, "initial camera stop finished", same_movie)
        prepare = _event(movie_records, "prepare film modules", same_movie)
        camera_start = _event(movie_records, "start cameras", lambda r: fields(r).get("phase") == "run")
        timebase_stop = _event(movie_records, "time-base camera finished", same_movie)
        writers_ready = _event(movie_records, "cameras and writer signals stopped", same_movie)
        stop_film = _event(movie_records, "HAL message queued",
                           lambda r: fields(r).get("hal_type") == "stop film" and same_movie(r))
        modules_stopped = _event(movie_records, "stop-film modules finished", same_movie)
        unlock = _event(movie_records, "film lockout",
                        lambda r: fields(r).get("locked") is False, last=True)

        move = next((a for a in reversed(pending) if fields(a).get("tcp_type") == "Move Stage"), None)
        focus = next((a for a in reversed(pending) if fields(a).get("tcp_type") == "Check Focus Lock"), None)
        # Include Dave's gaps, legacy flag reads, GUI work and any additional
        # actions between successive movie replies. For the first movie
        # begin at its first move/focus action, excluding initial setup.
        relevant = [a for a in pending if fields(a).get("tcp_type") in ("Move Stage", "Check Focus Lock")]
        pre_start = previous_movie or (startpoint(relevant[0]) if relevant else start)
        pre_records = hal.window(pre_start["wall_ns"], action["start_wall_ns"])
        move_ms = _action_duration(pending, "Move Stage")
        focus_ms = _action_duration(pending, "Check Focus Lock")
        pre_ms = elapsed(pre_start, start)
        overhead = None if pre_ms is None else max(0.0, pre_ms - (move_ms or 0) - (focus_ms or 0))

        xy = None
        stage = fields(move) if move is not None else {}
        if isinstance(stage.get("stage_x"), (int, float)) and isinstance(stage.get("stage_y"), (int, float)):
            xy = (stage["stage_x"], stage["stage_y"])
        jump = math.hypot(xy[0] - previous_xy[0], xy[1] - previous_xy[1]) if xy and previous_xy else None

        row = {
            "movie": movie, "outcome": data.get("outcome"), "frames": data.get("length"),
            "reuse_encoder_scan": data.get("reuse_encoder_scan"),
            "stage_x": stage.get("stage_x"), "stage_y": stage.get("stage_y"),
            "stage_z": stage.get("stage_z"), "xy_jump_um": jump,
            "move_stage_ms": move_ms, "focus_check_ms": focus_ms,
            "focus_status": fields(focus).get("focus_status") if focus else None,
            "other_pre_movie_ms": overhead,
            "take_movie_ms": action["elapsed_ms"],
            "movie_startup_ms": elapsed(start, first),
            "first_to_last_frame_ms": elapsed(first, last),
            "movie_teardown_ms": elapsed(last, action),
            "previous_last_to_first_ms": elapsed(previous_last, first),
            "previous_first_to_first_ms": elapsed(previous_first, first),
            "hal_move_tcp_ms": _tcp_roundtrip(move, hal),
            "hal_focus_tcp_ms": _tcp_roundtrip(focus, hal),
            "hal_movie_tcp_ms": _tcp_roundtrip(action, hal),
            "xy_hardware_move_ms": _sum_duration(pre_records, ("XY move and wait", "XYZ move and wait")),
            "focus_polls": sum(r["event"] == "focus check poll" for r in pre_records) if focus and pre_records else None,
            "focus_recovery_ms": _sum_duration(pre_records, ("focus recovery scan",)),
            "focus_corrections": sum(r["event"] == "focus correction requested" for r in pre_records) if pre_records else None,
            "focus_correction_ms": _sum_duration(pre_records, ("Tiger focus correction",)),
            "request_dispatch_ms": elapsed(start, request),
            "initial_camera_stop_ms": elapsed(request, camera_stopped),
            "writer_creation_phase_ms": elapsed(camera_stopped, prepare),
            "film_module_prepare_ms": elapsed(prepare, camera_start),
            "camera_arm_and_trigger_ms": elapsed(camera_start, first),
            "encoder_setup_start_ms": _sum_duration(movie_records, ("Tiger start encoder scan",)),
            "last_frame_to_timebase_stop_ms": elapsed(last, timebase_stop),
            "camera_stop_writer_signal_ms": elapsed(timebase_stop, writers_ready),
            "writer_close_ms": _sum_duration(movie_records, ("close writer",)),
            "stop_film_modules_ms": elapsed(stop_film, modules_stopped),
            "encoder_stop_ms": _sum_duration(movie_records, ("ASI encoder stop and idle wait",)),
            "restore_focus_z_ms": _sum_duration(movie_records, ("Tiger restore focus Z",)),
            "xml_and_unlock_ms": elapsed(modules_stopped, unlock),
            "unlock_to_dave_reply_ms": elapsed(unlock, action),
            "zarr_backpressure_ms": _sum_duration(movie_records, ("Zarr queue backpressure",)),
        }
        rows.append(row)
        previous_movie, previous_first, previous_last = action, first, last
        if xy is not None:
            previous_xy = xy
        pending = []
    return rows


def summarize_hal_messages(records):
    """Preserve full queue/dispatch latency separately from module timings."""
    messages = {}
    for record in sorted(records, key=lambda r: r["wall_ns"]):
        label, data = record["event"], fields(record)
        if label not in ("HAL message queued", "HAL message sent", "HAL message processed",
                         "HAL message sync reached", "HAL module acknowledged"):
            continue
        if "hal_id" not in data:
            continue
        key = (record["pid"], data["hal_id"])
        entry = messages.setdefault(key, {"data": data})
        if label == "HAL module acknowledged":
            entry["last_ack"] = record
        else:
            entry[label] = record
    rows = []
    for (pid, mid), entry in messages.items():
        data = entry["data"]
        queued = entry.get("HAL message queued")
        sent = entry.get("HAL message sent")
        sync = entry.get("HAL message sync reached")
        processed = entry.get("HAL message processed")
        rows.append(dict(pid=pid, hal_id=mid, hal_type=data.get("hal_type"),
                         source=data.get("source"), tcp_id=data.get("tcp_id"), movie=data.get("movie"),
                         queue_ms=elapsed(queued, sent or sync),
                         dispatch_ms=elapsed(sent, processed),
                         total_ms=elapsed(queued, processed or sync),
                         last_ack_module=fields(entry.get("last_ack", {})).get("module")))
    return rows


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def _operation_key(record):
    details = fields(record)
    name = record.get("operation", record["event"])
    function = details.get("function", details.get("action", ""))
    if name == "Tiger serial":
        # Group commands with different requested numeric positions.
        function = re.sub(r"=[-+0-9.eE]+", "=*", str(details.get("command", "")))
    elif name == "Lumencor HTTP":
        parts = str(details.get("command", "")).split()
        function = " ".join(parts[:2]) if parts and parts[0] == "SET" else " ".join(parts[:1])
    return (record["app"], name, details.get("module", details.get("functionality", "")),
            function, details.get("hal_type", ""), details.get("camera", ""))


def summarize_functions(records):
    groups = defaultdict(list)
    for record in records:
        duration = record.get("elapsed_ms")
        if (record["phase"] in ("end", "complete") and isinstance(duration, (int, float))
                and math.isfinite(duration) and duration >= 0 and not fields(record).get("test", False)):
            groups[_operation_key(record)].append(duration)
    rows = []
    for (app, operation, module, function, message_type, camera), values in groups.items():
        rows.append(dict(app=app, operation=operation, module=module, function=function,
                         hal_type=message_type, camera=camera, calls=len(values),
                         total_ms=sum(values), median_ms=statistics.median(values),
                         p95_ms=percentile(values, 0.95), max_ms=max(values)))
    return sorted(rows, key=lambda row: row["total_ms"], reverse=True)


def write_table(filename, rows):
    with Path(filename).open("w", encoding="utf-8", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: round(value, 3) if isinstance(value, float) else value
                                 for key, value in row.items()})


def _latest(directory, app):
    choices = list(directory.glob(app + "_timing_*.jsonl"))
    return max(choices, key=lambda path: (path.stat().st_mtime_ns, path.name)) if choices else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Trace directory")
    parser.add_argument("--hal", type=Path, help="Exact HAL JSONL trace (default: newest)")
    parser.add_argument("--dave", type=Path, help="Exact Dave JSONL trace (default: newest)")
    parser.add_argument("--output", type=Path, help="Summary directory (default: trace directory)")
    args = parser.parse_args(argv)
    hal_path = args.hal or _latest(args.directory, "hal")
    dave_path = args.dave or _latest(args.directory, "dave")
    if hal_path is None and dave_path is None:
        parser.exit(1, "No acquisition trace files found. Start both applications with timing enabled.\n")
    print("HAL trace:", hal_path)
    print("Dave trace:", dave_path)
    hal, dave = read_trace(hal_path), read_trace(dave_path)
    rows = summarize_fovs(dave, hal)
    # Limit rankings to actual Dave execution, rather than idle camera
    # polling during configuration or after the sequence ends.
    actions = [r for r in _completed(dave, "Dave action") if not fields(r).get("test", False)]
    if actions:
        lo, hi = min(r["start_wall_ns"] for r in actions), max(r["wall_ns"] for r in actions)
        hal = Timeline(hal).window(lo, hi)
        dave = Timeline(dave).window(lo, hi)
    functions = summarize_functions(hal + dave)
    messages = summarize_hal_messages(hal)
    output = args.output or args.directory
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "fov_timing.csv", rows)
    write_table(output / "function_timing.csv", functions)
    write_table(output / "hal_message_timing.csv", messages)
    print("\nPer-FOV timing, in milliseconds (median / 95th percentile):")
    for key in ("move_stage_ms", "focus_check_ms", "other_pre_movie_ms",
                "movie_startup_ms", "first_to_last_frame_ms", "movie_teardown_ms",
                "previous_last_to_first_ms", "previous_first_to_first_ms",
                "initial_camera_stop_ms", "writer_creation_phase_ms", "film_module_prepare_ms",
                "camera_arm_and_trigger_ms", "encoder_setup_start_ms",
                "last_frame_to_timebase_stop_ms", "camera_stop_writer_signal_ms",
                "writer_close_ms", "stop_film_modules_ms", "restore_focus_z_ms", "xml_and_unlock_ms"):
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            print("  {:38s} {:9.2f} / {:9.2f} (n={})".format(
                key, statistics.median(values), percentile(values, 0.95), len(values)))
    complete = sum(row["first_to_last_frame_ms"] is not None for row in rows)
    if complete < len(rows) or not rows:
        print("Warning: matched frame events for {} of {} Dave movies. Check that the HAL and Dave traces overlap.".format(
            complete, len(rows)))
    print("\nLongest individual operations by 95th percentile (inclusive, not additive):")
    for row in sorted(functions, key=lambda r: r["p95_ms"], reverse=True)[:15]:
        label = " / ".join(str(row[key]) for key in ("app", "operation", "module", "function", "hal_type", "camera")
                           if row[key])
        print("  {:9.2f} ms (n={:5d}) {}".format(row["p95_ms"], row["calls"], label))
    print("\nSaved:", output / "fov_timing.csv", output / "function_timing.csv",
          output / "hal_message_timing.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
