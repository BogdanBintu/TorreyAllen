# Predictive Z for Dave and HAL

Predictive Z is an opt-in HAL focus-lock mode for the motorized Tiger stage and encoder-triggered movies. The patch builds on the informative `.off` changes. It keeps the existing file format and reads the same IR samples in memory. It adds no separate logger or evaluation mode.

## First run

1. With HAL and Dave closed, apply the incremental patch in the TorreyAllen checkout. Start HAL with the updated `Paramaters/Hal_paramaters4camWithIR.xml` or its Bogdan variant. HAL starts in Predictive Z Image, already locked, if the setup lists it. Otherwise it starts in the first listed mode, unlocked.
2. Load your usual encoder preset **before** moving. Verify the IR metric, spots and calibration match, and that Bracketed Calibrated Z works with this sample. Predictive Z uses that calibration to acquire the initial reference sites. It needs XY move feedback, the motorized Z lock and encoder scanning enabled.
3. Start with two or three nearby fields in a region with valid IR signal. Leave at least 300 µm clearance along both XY axes around any potential initialization center. The cross does not consult the Steve mask. Verify the actual travel limits, initial Z estimate, bracketed correction settings and scan range. The ±3 µm probes are additional to any movement needed to acquire the lock.
4. In HAL's Focus Lock window select **Predictive Z** and click **Lock**. This arms the mode. The first Dave move starts the cross. Use a comma-separated four-column positions file without a header. Supply finite X, Y, approximate HAL Z and desired offset in microns, as saved by Steve. The target spin box in HAL displays nanometers.
5. Run the normal Dave sequence with one move per saved, fixed-length movie. Keep the existing Confirm Focus action if present. Avoid pauses or changing the preset between the move and the movie. HAL checks the prepared position again before starting the film. If it expires, repeat the move.
6. Confirm that the cross produces no movies, the first movie is at the requested center and the next supported field uses a direct move. Inspect the actual image stacks for focus and depth coverage before scaling up. An IR residual alone cannot establish image focus.
7. To leave this workflow, unlock and select the previous mode, for example **Bracketed Calibrated Z**. Switch back before XY-only commands or Steve mosaics. Unlocking, disconnecting the TCP client or changing the calibration or predictive settings clears the in-memory model. Unlock and re-arm after changing the sample or IR optics.

## What HAL does

- When local data are insufficient, HAL visits left, down, right, up and the center, in stage coordinates. The first move uses the file Z. Each site locks to the center's requested offset with bracketed feedback. HAL records the settled Z and offset, then measures at Z minus and plus the probe step. It needs at least three monotone triplets and a usable surface fit. The center movie uses the fitted Z.
- During active locking at a cross site, Tiger rechecks Z before correcting. If the readback has changed slightly, HAL discards the old IR readings and collects fresh ones at the same site within the original timeout. Both the change from the IR reference and the accumulated change from the last verified Z must be within the motorized Z `focus_lock.move_tolerance_um` (default 0.5 µm). This check applies even when `check_move_tolerance` is false. Larger changes, manual moves and hardware errors stop preparation. The error includes the cross site and phase, requested move and last known coordinates. The arm coordinates can differ from the movie center shown in Dave.
- At a supported field, HAL uses a verified XYZ move and measures the median of fresh, complete IR fits at fixed Z. It never corrects a valid prediction in response to a single offset discrepancy. The focus check indicates readiness for acquisition. A missing passive reading gets one retry at fixed Z, followed by at most one recovery cross. A failed move, failed initialization or stale position returns an error to Dave.
- HAL checks the commanded and measured pre-scan Z and both scan endpoints against its configured Z limits. It refreshes the absolute Tiger scan range for each field even if the recipe requests encoder range reuse. The combined move to the next field is still available.
- Only a saved TCP movie with the expected fixed frame count contributes its pre-scan measurement. An unusable IR trajectory is excluded from calibration independently. No partial movie is needed for initialization.

## Two estimates

For the local surface HAL translates each measured neighbor to the requested offset using
`Z_i + f(target) - f(offset_i)`. It fits these heights with a distance-weighted robust plane centered on the new XY. Its intercept gives the requested Z. The new field's observed offset is only needed after arrival. HAL retains raw points so that all heights reflect the current curve.

For the shared calibration HAL fits `Z = b_i + f(offset)` with a separate intercept per trajectory. It centers Z and each polynomial feature within a trajectory. Stationary probes supply measured Z differences. Scan differences come from distinct IR camera timestamps and the signed velocity derived from the active encoder settings. This assumes constant speed over the retained part of the scan. It does not require one IR exposure per main frame or use the cached stage-Z column as a moving encoder readout. Use single-exposure IR samples with sensor timestamps for online updates.

The fit uses robust regression, tries lower degrees if necessary, checks the derivative sign and checks the predicted probe spans against measured spans. Failed updates leave the previous curve in place. Compatible scan history can survive a new cross. Motion predictions require supported offsets. Only the warning estimate can extend beyond the fitted interval using the tangent at its edge.

### If the five-point fit fails

During initialization, the IR camera may still return frames exposed during a move. Predictive Z discards the first two fresh frames after arrival and after each active correction. Once the lock passes, it holds Z and takes an independent reference. At the reference and each probe end it discards two fresh frames and collects five usable readings. It uses the median offset and median Z readback at each level. This adds IR sampling time only during initialization. The number of stage moves for the cross, ordinary pre-scan sampling and the scan triggers are unchanged.

On fit failure, the message includes the maximum median absolute deviation (MAD) of the three IR sampling windows at each site. This reports short-term scatter in offset units. A small MAD does not rule out systematic shifts between levels. The message also compares the target with the active bracketed-lock calibration after smoothing. If it is outside, check the loaded calibration file, the spot selection and the covered offset interval before relying on the initial lock. The shared fit uses the new stationary readings separately.

The last positive probe at the center triggers the fit across all five sites. The text `cross 5/5, plus` identifies when the fit ran. It does not identify an outlier. HAL requires at least three sites with the expected offset direction and a maximum pairwise Z difference error of at most 30% of each site's measured Z span. With ±3 µm probes, a 6 µm span gives a 1.8 µm error limit.

If the pooled fit fails, HAL computes the median of the signed endpoint slopes ΔZ/Δoffset and tests all three readings at each site against that common response. If at least three sites agree, HAL refits the shared curve using their probe triplets. If that refit fails, the validated median response supplies a temporary shared linear calibration over the agreeing sites' measured offset range. Later accepted encoder scans still update the shared nonlinear model. The surface fit keeps the original five settled lock observations separately. This retry adds no moves or exposures.

If exactly two arms pass the median slope test and a monotone center triplet fails, HAL repeats the center once. It stays at the positive probe for fresh readings, returns to the original center Z and then moves to the negative probe. These two additional moves stay at the same XY and use the original probe range. HAL discards at least four fresh frames and collects at least 15 usable readings at each repeat level. Higher configured probe counts still apply. Each level uses the existing `ir_timeout_s` deadline. HAL replaces the entire center triplet and its surface reference, then applies the original fit criteria to five distinct sites. It never counts the repeat as a sixth site.

If agreement is still insufficient, Dave stops before the movie. The error lists the IR offsets in increasing Z order (minus probe, lock, plus probe), lock Z and measured Z span, all in microns. L, D, R, U and C identify the negative X, negative Y, positive X, positive Y and center sites, respectively. The median slope test reports the maximum pairwise Z difference error as a percentage of measured span for each eligible site. Endpoint errors use only the two outer probes for comparison. After a completed repeat, the original center offsets are included on failure. Save a screenshot for troubleshooting since these measurements precede the movie's `.off` file.

## Settings

These settings live under `focuslock.configuration.parameters.predictive_z` in the HAL setup XML. The corresponding preset section is `focuslock.predictive_z`. Values below are starting points for instrument testing.

| Setting | Default | Meaning |
|---|---:|---|
| surface_history_size | 50 | Most recent completed fields retained |
| surface_radius_um | 1000 | Maximum XY distance to the requested field |
| surface_min_neighbors | 10 | Distinct local movie sites needed to use movies alone. During startup include local cross sites, with at least five distinct, well-distributed sites overall |
| distance_sigma_um | 500 | Gaussian distance weighting scale |
| surface_fit_order | 1 | Plane. Set to 2 to allow a quadratic with at least 20 sites and adequate rank |
| initialization_radius_um | 300 | Distance of each cross arm from the center |
| initialization_z_step_um | 3 | Probe displacement on each side of the settled Z during five-point calibration |
| surface_max_extrapolation_um | 8 | Allowed distance above or below the range of nearby Z values corrected to the requested offset. A prediction outside this margin triggers another cross. Set to 3 to restore the original default margin |
| initialization_timeout_s | 20 | Maximum seconds to acquire bracketed lock at each cross site after arrival. A successful lock advances immediately. Readback retries share this deadline |
| probe_discard_frames | 2 | Initial fresh frames to discard during cross sampling, including after each move. Zero disables discarding |
| probe_frames | 5 | Usable IR readings per stationary level in the cross. Minimum 3 |
| ir_frames | 3 | Fresh readings per ordinary passive pre-scan measurement |
| ir_timeout_s | 2 | Time per measurement attempt and maximum age of the prepared field before film request |
| calibration_history_size | 100 | Maximum number of scan trajectories retained |
| calibration_fit_order | 3 | Highest allowed degree of the monotone polynomial |
| calibration_update_interval | 1 | Refit after this many qualifying scans |
| calibration_min_frames | 10 | Minimum distinct usable IR samples before trimming |
| calibration_max_gap_ms | 150 | Maximum gap between consecutive usable IR samples |
| calibration_trim_fraction | 0.15 | Fraction of elapsed time removed at each end |
| calibration_min_r2 | 0.90 | Minimum linear trend R² for the trimmed IR trace |
| warning_window | 5 | Number of recent residuals considered |
| warning_same_sign | 4 | Minimum number matching the median sign |
| warning_threshold_um | 3 | Minimum absolute median equivalent Z discrepancy |
| warning_cooldown_fovs | 20 | Subsequent fields to suppress repeat warnings |

A scan also needs increasing timestamps, the expected response direction, a duration between 75% and 110% of nominal travel time and at least five retained samples. A warning reports the signed median of `f(target) - f(measured)` in Dave as a minor warning and in that movie's XML. It does not pause or move the stage.

### Initialization lock timeouts

The active HAL preset can override the setup XML. Check `focuslock.predictive_z.initialization_timeout_s` if the error displays a different time limit. The separate `ir_timeout_s` still applies to the stationary probes and passive pre-scan reading.

On timeout, Dave reports the number of usable IR fits among fresh frames reviewed by the lock, excluding polls discarded during motion. If a complete window was available, it reports its median offset, Z position, age, calibrated Z error and noise (median absolute deviation). An older window may precede a later correction or loss of signal. The proposed correction is the controller's calculation before motor step limits or readback checks. The readback change is the difference between the encoder reading and the Z paired with the IR sample at the last retry. No movie is started on failure.

The short lock score is the absolute median calibrated Z error plus twice its median absolute deviation (MAD). The limit is the larger of the calibrated tolerance and the minimum motor step, multiplied by the current response factor. The timeout reports both values and the source of that factor. A local factor comes from motion at this site. A learned factor comes from earlier successful locks. The default is 1. A score above the limit can block confirmation even when the estimated direction is too uncertain for another move.

During Predictive Z initialization only, HAL also tests a longer stationary window when the short median is in range and there is no active bracket or correction. Five nonoverlapping blocks each contain the larger of three frames and `bracketed_z.samples_per_position`. All frames must fit within `bracketed_z.sample_timeout_s`. At least 80% of individual errors and all five block medians must be within the same limit. The absolute median of the five medians plus twice their MAD must also fit that limit. This allows more short-term noise when the center is stable. Either check can contribute to the existing consecutive lock confirmations. Signal loss, motion or sample invalidation clears the extra history. The original deadline and probe validation still apply.

## Offset before the scan

In both Predictive Z modes the movie XML records `prescan_offset` in its `acquisition` section. It is the median IR offset (same units as `offset` in the `.off` file) at the settled Z, before the scan moves to its start. It pairs with `stage-z` in the `.off` file. The `lock_target` next to it is the requested offset. Manual movies do not have this value.

## Predictive Z Image

This separate mode (`PredictiveZImageLockMode`) runs Predictive Z and corrects it with the images. It needs `<focus_camera type="string">camera4</focus_camera>` in HAL's `focuslock` configuration, and that camera must be saved. HAL starts in this mode with the lock on. That does not move Z, the first Dave move does. If the lock stays off, hold the mouse over the **Lock** button for the reason, usually a missing IR calibration file. After you unlock or change modes, select **Predictive Z Image** and click **Lock** again. The Dave sequence, positions file and initial cross are the same as above. Update and restart both HAL and Dave.

- During each saved movie HAL scores every focus camera frame as it arrives, on the raw pixels: subsample, subtract a Gaussian blur, take the std. The scores go to the `focus-std` column of the `.off` file.
- When the movie ends, `stdsn = stds / max(stds)`. The best frame is the average frame number where `stdsn > peak_fraction`, weighted by `stdsn`. Frames count from 0. The field counts if `min(stdsn) < max_min_std` and no frame is missing.
- A field that counts gives an image height: the pre-scan Z that would have put its best frame at `center_frame`. HAL Z decreases during a scan, so this is `Z + (center_frame - best) * step_size_um`.
- For the next move HAL estimates Z from the image heights and ignores the saved target offset:
  1. With at least `min_neighbors` of them within 2 `distance_sigma_um` (1000 um): a robust plane through the nearest `surface_history_size` heights. The weight falls off with distance (`distance_sigma_um`). The plane has a slope only along directions that the fields span, so that a single row of fields cannot define a slope across it.
  2. Otherwise, across a gap: a robust quadratic, weighted by distance with `quadratic_sigma_um`, through at least 10 heights within 3 `quadratic_sigma_um`. It is rejected if it would extrapolate too far.
  3. Otherwise: the plane of step 1, with heights up to `radius_um` away.
- Without any of these it uses the IR surface and the target offset. The fields can be from any time since Lock. When the same positions are imaged again, HAL uses the heights of the new pass as soon as there are enough of them, as focus may have drifted.
- The IR surface is always computed. If the image height is more than `max_ir_difference_um` from it, HAL uses IR. This bounds a drift caused by repeated false peaks. IR is still needed for the first cross and for the reading before each movie.

If the IR surface has no prediction for a field, or a new cross fails, the run continues from the fields that count:

- No IR prediction: HAL uses the image estimate above. It skips the cross and moves there directly. It runs a cross only if there is no image estimate.
- A cross that fails or times out: HAL uses a quadratic through all fields that count (at least 10), all with equal weight, or else a plane. This is only a last resort, as one surface cannot follow a large sample. Dave lists a minor warning with the first line of the IR error. The run stops with the original error only if neither fit is possible, for example before enough fields count.
- `max_ir_difference_um` does not apply to these fields, as there is no IR prediction to compare. The Z limits do.
- HAL still stops if there is no IR signal at the final Z, or if the stage reports an error.

### Start Verified

Use this Dave button to start, or resume after an error, at a field that you focused by hand. IR does not need to match the positions file.

1. Check that Predictive Z Image is locked. Find a good Z for the field with HAL's Z controls and stop moving Z.
2. In Dave, double-click the field's move stage command, then click **Start Verified**.

For that one command Dave sends only X and Y. HAL keeps the current Z and lock target, does not run a cross, and waits for a usable IR reading. It stops with an error if there is none. After the movie, with `reimage` set to True, a field that is more than `reimage_max_frames` off center is repeated with its own measured focus, as below.

HAL starts a new map at this field and discards earlier ones. Until `min_neighbors` fields count, the next fields within 800 um use the Z of the nearest field that counts, or the Z that you set. Then the image estimate takes over. Beyond that distance HAL runs a cross as usual. Without a cross there is no IR surface, so `max_ir_difference_um` has nothing to check. The XML records `z_source` as verified and nearest valid field.

With `reimage` set to True, a field that counts and whose best frame is more than `reimage_max_frames` from `center_frame` is repeated immediately, up to `reimage_max_attempts` times. Its own measured error sets the new Z. A field that does not count (`min(stdsn) >= max_min_std`) has no usable focus of its own, so the other fields set its new Z: the image estimate or, if there is none, the IR prediction plus the median image-IR difference of all fields that count so far. HAL repeats it only if that Z is more than `reimage_max_frames` steps from the Z already used, because the same Z would give the same images. A field that is empty at the right Z is therefore not repeated. `max_ir_difference_um` does not apply to this repeat, nor to a correction of it by its own focus. The Z limits do.

For every repeat Dave moves, takes the movie again and lists a minor warning. The earlier files move to `reimaged/try1` (then `try2`) in the movie folder, so the original name always holds the last attempt. If they cannot be moved, for example because a copy is running, the first movie stays and the run continues. HAL does not repeat a field if the new Z breaks the Z limits or, for a field that counts, `max_ir_difference_um`. Every repeat exposes the field again and uses the disk space of a full movie.

| Setting (`predictive_z_image`) | Default | Meaning |
|---|---:|---|
| blur_size_px | 51 | Gaussian kernel size after subsampling. Odd |
| subsample | 5 | Use every nth pixel in X and Y |
| peak_fraction | 0.9 | Frames averaged for the best frame |
| max_min_std | 0.75 | A field counts if its lowest normalized std is below this |
| center_frame | 20 | Frame that should be in focus, from 0 |
| min_neighbors | 4 | Image heights needed to use images instead of IR. Minimum 3 |
| radius_um | 1500 | Maximum XY distance of those fields |
| quadratic_sigma_um | 1500 | Distance weight of the quadratic that bridges gaps |
| max_ir_difference_um | 15 | Largest distance between image and IR heights |
| reimage | False | Repeat fields that are out of focus or do not count |
| reimage_max_frames | 5 | Allowed distance of the best frame from center_frame. For fields that do not count, the smallest Z change worth a repeat, in frames |
| reimage_max_attempts | 2 | Maximum number of repeats per field |

The movie XML records `z_source` (IR, image, weighted quadratic fit, reimage, reimage from valid fields, quadratic or plane fit of all valid fields; "no IR prediction" is added where IR had none), `z_source_neighbors`, `focus_frame`, `focus_min_std`, `focus_used`, `focus_z` and `reimage_attempt`. Changing these settings, unlocking or disconnecting Dave clears the model.

## Software checks

Run `python -m unittest storm_control.test.test_predictive_z storm_control.test.test_predictive_z_image` from the repository root in the HAL environment. These tests simulate the Tiger and IR camera. Physical focus precision, sample clearance, timing and calibration stability require validation on the microscope.
