# Interpreting a saved HAL .off file

The file has one whitespace-delimited row per timing-camera callback, normally
camera1. The original five columns retain their order and meaning. If enabled,
the original tif-counter remains sixth. Read the appended fields by header
name. Unavailable values are numeric nan. Existing readers that unpack a fixed
number of values can use numpy.loadtxt(path, skiprows=1, usecols=range(5)).

| Column | Meaning |
| --- | --- |
| main-ms | Host time of the main frame callback, in ms from opening the movie's .off file |
| ir-sample | IR worker update number for a sample containing a fresh frame, across films |
| ir-new | 1 on the first row seeing that in-film IR sample, 0 for repeats, pre-film samples or empty polls |
| ir-frame | Frame counter reported by the IR camera if available |
| ir-time-ns | Camera-relative timestamp in ns if available, with a separate origin from HAL |
| ir-received-ms | Host time when the IR frame poll returned, on the main-ms clock |
| ir-age-ms | Time from IR receipt to this main callback, including processing and delivery |
| ir-process-ms | Time from IR receipt to the end of offset computation, including image conversion |
| ir-exposure-us | Requested IR exposure in microseconds |
| scan-send-ms | Host time just before sending the Tiger 2SCAN start command |
| scan-ack-ms | Host time when the start command returned successfully |
| scan-vz-um-s | Nominal scan velocity in HAL coordinates, negative for increasing raw motor Z |
| target-offset | Current lock target in the same units as offset (µm) when available |
| focus-std | Predictive Z Image movies only. Focus score of the focus camera's frame with this frame number: std of the subsampled raw image minus its Gaussian blur. nan if that frame was not received |

For an initial slope analysis, select ir-new = 1 and good-offset = 1. An
IR fit can be fresh but invalid. Use differences in ir-time-ns within one
camera run when available. Host receipt time includes USB and buffering
delays. A skipped sample number means some updates were never reflected
in a main frame. This is a snapshot format, so those offsets cannot be
recovered from the file. Multi-frame averages (reps > 1) have no unique IR
frame number or receipt and exposure timestamp. Their sample number still
identifies repeated averages.

The serial command times are on the main-ms clock. Neither these times
nor callback times identify the exact first exposure or the constant-speed
interval. The original stage-z is cached during scans. Verify the usable
interval and velocity independently before estimating a physical slope.
No additional camera triggers, stage position queries or files are required.
