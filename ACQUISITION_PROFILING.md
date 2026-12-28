# Detailed Dave/HAL acquisition profiling

This update adds optional timing only. It does not change motion, focus-lock
thresholds, encoder scan reuse, camera triggering, image saving, or Dave's
sequence. The existing HAL console timing still works.

1. Close normal HAL and Dave and apply the patch to your TorreyAllen checkout.
2. Launch `bats/Hal-DetailedTiming.bat`, then `bats/Dave-DetailedTiming.bat`.
   These use the same merfishpp environment and IR hardware configuration as
   the standard launchers. They write separate, timestamped HAL and Dave
   JSONL traces in `C:\Data\AcquisitionTiming` (local disk, not the data share).
3. Load your usual acquisition preset and a short sequence of 5–10 FOVs.
   Preserve the same Live Mode state, focus parameters, and reuse_encoder_scan
   flag for this initial measurement. Include some nearby positions and any
   representative long move. Run the real sequence, not only validation.
4. Allow the final movie to finish. The traces are line-buffered; they can be
   analyzed before quitting the applications.
5. From Anaconda Prompt:

```bat
cd /d C:\TorreyAllen
python -m storm_control.sc_library.analyzeAcquisitionTiming C:\Data\AcquisitionTiming
```

The analyzer selects the newest HAL and Dave trace by default and prints
their filenames. Use `--hal PATH --dave PATH` to select a different matching
pair, or `--output PATH` for a different report directory.

Send the two selected JSONL files and/or the generated reports:

- `fov_timing.csv`: one row per ended Dave Take Movie action (including
  errors and aborts). Validation commands and actions still in progress when
  the trace ends are excluded. It includes XY
  distance, move and focus durations, camera/writer startup and shutdown
  phases, encoder start/stop/return, and the gap from the previous movie.
- `function_timing.csv`: number of calls, median, p95, maximum and summed
  wall-clock durations by function/worker/module/serial or HTTP operation.
- `hal_message_timing.csv`: HAL message queuing and dispatch lifetimes.
  This helps identify synchronization barriers and delayed acknowledgements.

## Interpreting the times

The primary per-movie partition is:

| Field | Meaning |
| --- | --- |
| move_stage_ms | Dave request to completed stage-move reply |
| focus_check_ms | Dave focus confirmation, including any recovery search |
| other_pre_movie_ms | Remaining time since previous movie reply before this movie request, including Dave bookkeeping, other actions and any operator pause |
| movie_startup_ms | Dave Take Movie request to first delivered time-base frame |
| first_to_last_frame_ms | Interval between delivered first and last time-base frames (39 intervals for 40 frames) |
| movie_teardown_ms | Last delivered frame to completed Dave movie reply |
| previous_last_to_first_ms | Gap from previous last frame to this first frame |
| previous_first_to_first_ms | Full start-to-start FOV cycle |

Other columns break down the startup and teardown phases. Blank values mean
the corresponding marker was not observed, not that the operation took zero
time. HAL and Dave must run on the same PC for the cross-process wall-clock
alignment. Individual local timings use a monotonic clock. Do not sum the
function rows to infer total cycle time: workers overlap, and nested functions
are inclusive. Use the per-FOV boundaries and message/worker trace to find
what actually blocks the next step.

The detailed log includes every HAL message handler and hardware worker,
mutex waits, TCP actions, focus polls and moves, ASI serial commands,
camera SDK start/stop, illumination HTTP calls, writer creation, Zarr batch
appends, per-frame enqueue durations, slow queue/encoding operations (at least
5 ms), and writer join/close. It intentionally does not instrument every trivial Python helper
or every IR frame fitting function, which would distort acquisition timing.

For square-root-encoded `.comp.zarr` movies, `Zarr frame enqueue` measures the
HAL thread's validation, any necessary snapshot/copy and queue submission.
`shared_buffer=true` denotes retention of a stable camera-owned array without
another pixel copy. `Zarr frame encoding` now runs on the `zarr-writer` threads,
alongside `Zarr batch append`. The encoder queue holds eight raw uint16 frames
instead of sixteen encoded uint8 frames, preserving the maximum queued pixel
memory. Check the queue-backpressure and writer-join timings too: moving work
off the HAL thread does not make it disappear.

## Turn profiling off

Launch the normal `Hal-Microscope.bat` and `Dave-Automation.bat` after closing
the profiling instances. Or, before launching either process, set
`HAL_ACQUISITION_TIMING=0`. The trace directory is only used with timing on.
Do not leave detailed profiling enabled during long production scans.

## Z-stage speed and optional overlapping focus return

The hardware configuration's `tiger_controller.configuration.devices.z_stage.velocity`
(in mm/s, 1.0 in Hal_paramaters4camWithIR.xml) is the normal positioning
speed. Encoder speed is `step_size_um * fps / 1000` mm/s. Loading a
preset no longer selects the slow speed; it is selected immediately before
starting the scan and the positioning speed restored after the scan is idle.
The timing trace records the associated `S Z=...` commands.

The optional acquisition-preset setting
`tiger_controller.encoder_scan.combine_focus_return_with_xy` defaults
to False. Enable it **only after establishing safe objective/sample
clearance over the full path during simultaneous XY and Z movement**.
The existing software Z bounds are not collision detection. The current
root hardware XML and the Bogdan copy have different Z limits. Do not
change those limits as part of a speed test.

With True, a movie for which Dave's next valid action is a Move Stage,
and for which motorized focus lock is active and XY feedback enabled, can
defer the return to the saved pre-scan Z. An XY-only move (stage_z=nan or
omitted) then goes to the saved pre-scan Z; a move with its own stage_z goes
straight there from the end of the scan, never via the pre-scan Z. The
opt-in does not change any scan offsets, frame counts, target lock offset,
or focus thresholds. Both control applications must use the new code;
the existing Dave XML sequence does not require edits. The Z command is
acknowledged before launching XY. All axes must be idle and verified
before the next focus confirmation; the original 80 ms Z settling interval
overlaps XY where possible. Explicit Z targets still take priority.

A manual Record, last movie, validation, or movie not followed by an XY
move returns normally. If the next move does not arrive within 500 ms
of film hardware completion, the watchdog requests a standalone return.
A forced scan stop (2SCAN X=80) can leave Z briefly busy, even after
restoring the positioning speed. For eligible movies, HAL completes
the movie without an RS Z? poll or W Z readback, keeping the saved
focus position, stage polling and focus lock reserved. The next XYZ
worker waits for Z to become idle (up to 5 seconds), verifies XY is
idle, and checks actual Z against the configured limits before sending
either motion command. The watchdog and other standalone return paths
perform the same verification. The Z display may retain its pre-scan
value until the movement completes; it is not a fresh readback.
The wait is logged as `Tiger wait for Z idle after scan`; a timeout
leaves focus suspended and does not start XY or Z movement.
A disconnect also requests that return. A motion failure does not cause
a blind retry: the lock remains suspended until a verified return/move.
Do not enable the optimization for a trajectory that is not physically
safe at every intermediate Z.

## Per-position Z and focus lock target from a positions file

A Dave positions file (the `file_path` of a `loop_variable`) may have
2, 3 or 4 columns: `x,y[,z[,focus_offset]]`. Steve's "Record current
position" writes all four. Per row:

| Columns | Z after the scan | Focus lock target |
| --- | --- | --- |
| `x,y` (or z = nan) | saved pre-scan Z (as before) | unchanged |
| `x,y,z` | moves straight to z | unchanged |
| `x,y,z,offset` | moves straight to z | set to offset |

A nan offset leaves the target unchanged. Dave sends the offset with the
Move Stage (`lock_target`, microns, the same units as Set Lock Target).
HAL's Tiger module applies it only after it has suspended the lock for
that move, so the lock re-engages on the new target and never corrects
toward the previous field's target at the new position. A lock target
requires the motorized Z focus lock; an invalid value fails the move
before any motion. Don't also put `<lock_target>` in the same `<movie>`:
its separate Set Lock Target runs after the move and would override the
file's offset.

"Moves straight to z" uses the deferred return above, so it applies only
with `combine_focus_return_with_xy` True. Otherwise HAL returns Z to the
pre-scan focus first, as before, then moves to z.

In the JSONL traces, `encoder focus return deferred` marks the deferred
state, with `awaiting_idle=True` and no actual Z readback. The
`encoder deferred focus return ready` event reports actual and saved Z
after the idle check, and `encoder deferred focus returned` reports
either method XYZ or standalone. The idle wait is now before the
combined move, inside `Tiger XYZ feedback move`. A fused return is
included in `XYZ move and wait` and hence
in `xy_hardware_move_ms` for the next FOV. It is not a second
`restore_focus_z_ms` entry for the previous movie. The analyzer already
counts both XY and XYZ move operations there. Compare the full FOV
cycle and focus confirmation duration as well as the individual moves.

## XY stage speed from HAL parameter files

A HAL parameters file (preset) can set the Tiger XY speed in mm/s:

```xml
<tiger_controller validate="True">
  <xy_stage validate="True">
    <velocity type="float">2.0</velocity>
  </xy_stage>
</tiger_controller>
```

The speed is applied when the file is loaded or selected, before any later
move. A file without `xy_stage.velocity` uses the hardware configuration's
`devices.xy_stage.velocity`, so each preset fully sets the speed. Allowed
values are 0.01 to 7.5 mm/s (or up to the configured speed, if higher); an
invalid value is refused and the speed is not changed. It cannot change
during a film. The value is saved with each movie's parameters and logged
as `Tiger XY velocity set`.
