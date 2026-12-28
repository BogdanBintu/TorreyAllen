#!/usr/bin/env python
"""
Captures pictures from a Thorlabs Scientific series cameras (such as Zelux).
This follows the structure of uc480 written by Hazen

Run python setup.py install inside: Temp1_Scientific_Camera_Interfaces-Rev_H.zip\Scientific Camera Interfaces\SDK\Python Compact Scientific Camera Toolkit\thorlabs_tsi_camera_python_sdk_package.zip\thorlabs_tsi_sdk-0.0.5
Also added this to enviromental paths: C:\Program Files\Thorlabs\Scientific Imaging\ThorCam

Bogdan 1/21
"""
from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
import ctypes
import ctypes.util
import ctypes.wintypes
import math
import numpy
import os
from pathlib import Path
import tempfile
import time

import tifffile

# OpenCV is used for the optional pre-fit Gaussian blur. Without it the
# same blur is done with scipy (slower).
try:
    import cv2
except ImportError:
    cv2 = None

import storm_control.sc_library.hdebug as hdebug
import storm_control.sc_hardware.utility.lock_peak_choice as lockPeakChoice

# Import fitting libraries.

# Numpy fitter, this should always be available.
import storm_control.sc_hardware.utility.np_lock_peak_finder as npLPF

# Finding/fitting using the storm-analysis project.
saLPF = None
try:
    import storm_control.sc_hardware.utility.sa_lock_peak_finder as saLPF
except ModuleNotFoundError as mnfe:
    print(">> Warning! Storm analysis lock fitting module not found. <<")
    print(mnfe)
    pass

# Finding using the storm-analysis project, fitting using image correlation.
cl2DG = None
try:
    import storm_control.sc_hardware.utility.corr_lock_c2dg as cl2DG
except ModuleNotFoundError as mnfe:
    # Only need one warning about the lack of storm-analysis.
    pass
except OSError as ose:
    print(">> Warning! Correlation lock fitting C library not found. <<")
    print(ose)
    pass

Handle = ctypes.wintypes.HANDLE    
class CameraInfo(ctypes.Structure):
    """
    The uc480 camera info structure.
    """
    _fields_ = [("CameraID", ctypes.wintypes.DWORD),
                ("DeviceID", ctypes.wintypes.DWORD),
                ("SensorID", ctypes.wintypes.DWORD),
                ("InUse", ctypes.wintypes.DWORD),
                ("SerNo", ctypes.c_char * 16),
                ("Model", ctypes.c_char * 16),
                ("Reserved", ctypes.wintypes.DWORD * 16)]

class CameraProperties(ctypes.Structure):
    """
    The uc480 camera properties structure.
    """
    _fields_ = [("SensorID", ctypes.wintypes.WORD),
                ("strSensorName", ctypes.c_char * 32),
                ("nColorMode", ctypes.c_char),
                ("nMaxWidth", ctypes.wintypes.DWORD),
                ("nMaxHeight", ctypes.wintypes.DWORD),
                ("bMasterGain", ctypes.wintypes.BOOL),
                ("bRGain", ctypes.wintypes.BOOL),
                ("bGGain", ctypes.wintypes.BOOL),
                ("bBGain", ctypes.wintypes.BOOL),
                ("bGlobShutter", ctypes.wintypes.BOOL),
                ("Reserved", ctypes.c_char * 16)]

class AOIRect(ctypes.Structure):
    """
    The uc480 camera AOI structure.
    """
    _fields_ = [("s32X", ctypes.wintypes.INT),
                ("s32Y", ctypes.wintypes.INT),
                ("s32Width", ctypes.wintypes.INT),
                ("s32Height", ctypes.wintypes.INT)]



def loadDLL(dll_name):
    pass


OFFSET_METRICS = ("horizontal", "euclidean", "lower_corners", "upper_corners")
OFFSET_SPOTS = ("both", "left", "right")


def checkGaussianBlurSize(size):
    """
    Return the pre-fit Gaussian blur kernel size, or 0 for no blur.

    0 or 1 turns the blur off. Otherwise the size must be odd, as OpenCV
    requires. Raises ValueError for anything else.
    """
    if isinstance(size, bool) or not isinstance(size, (int, numpy.integer)) or size < 0:
        raise ValueError("gaussian_blur_size must be 0 (off) or an odd number of pixels, not {!r}.".format(size))
    size = int(size)
    if size <= 1:
        return 0
    if (size % 2) == 0:
        raise ValueError("gaussian_blur_size must be odd (OpenCV needs an odd kernel), not {}.".format(size))
    if cv2 is None:
        try:
            import scipy.ndimage
        except ImportError:
            raise ValueError("gaussian_blur_size needs OpenCV (cv2) or scipy. Install one, or set it to 0.")
    return size


def checkFitEdgeMargin(margin):
    """
    Return the fit edge margin in units of sigma, or raise ValueError.

    The storm-analysis fit window is 4 sigma wide and centred on the spot,
    so spots closer than 2 sigma to an edge cannot be fit.
    """
    try:
        margin = float(margin)
    except (TypeError, ValueError):
        raise ValueError("fit_edge_margin must be a number of sigmas, not {!r}.".format(margin))
    if not (math.isfinite(margin) and margin >= 2.0):
        raise ValueError("fit_edge_margin must be at least 2 (sigmas), not {!r}.".format(margin))
    return margin


def checkFitSubsample(factor, sigma, blurred = True):
    """
    Return the subsampling factor for fitting the blurred image, or raise
    ValueError. 1 means no subsampling. The fit sigma becomes sigma / factor,
    which must stay at least 2 pixels for the fit to work. Without the blur
    (blurred = False) the factor is not used, so only its type is checked.
    """
    if isinstance(factor, bool) or not isinstance(factor, (int, numpy.integer)) or factor < 1:
        raise ValueError("fit_subsample must be a whole number, 1 or more, not {!r}.".format(factor))
    factor = int(factor)
    if blurred and factor > 1 and sigma / factor < 2.0:
        raise ValueError("fit_subsample {} is too large for sigma {}: sigma / fit_subsample must be "
                         "at least 2.".format(factor, sigma))
    return factor


class SubsampledFitter(object):
    """
    Fit a block-averaged copy of the image, and report the result in
    full-resolution pixels.

    The image is averaged in factor x factor blocks (any last partial row
    or column of blocks is dropped), then fit by fitter, which must be set
    up for the reduced image (sigma / factor). Small pixel i covers full
    pixels factor * i to factor * i + factor - 1, so its centre is at
    factor * i + (factor - 1) / 2.
    """
    def __init__(self, fitter, factor):
        self.fitter = fitter
        self.factor = factor

    def subsample(self, image):
        f = self.factor
        rows, cols = (image.shape[0] // f) * f, (image.shape[1] // f) * f
        blocks = numpy.asarray(image[:rows, :cols], dtype = numpy.float32)
        return blocks.reshape(rows // f, f, cols // f, f).mean(axis = (1, 3))

    def findFitPeak(self, image):
        [row, col, status] = self.fitter.findFitPeak(self.subsample(image))
        half = 0.5 * (self.factor - 1)
        return [self.factor * row + half, self.factor * col + half, status]

    def cleanup(self):
        self.fitter.cleanup()


def gaussianBlurSigma(size):
    """The sigma in pixels that OpenCV uses for this kernel size when sigma is 0 (23 for 151)."""
    return 0.3 * ((size - 1) * 0.5 - 1) + 0.8


def gaussianBlur(image, size):
    """
    Return image as float32 blurred like cv2.GaussianBlur(image, (size, size), 0).

    The kernel is size pixels wide with sigma = gaussianBlurSigma(size).
    Without OpenCV, scipy applies the same kernel and edge handling.
    """
    image = numpy.asarray(image, dtype = numpy.float32)
    if cv2 is not None:
        return cv2.GaussianBlur(image, (size, size), 0)
    import scipy.ndimage
    sigma = gaussianBlurSigma(size)
    return scipy.ndimage.gaussian_filter(image, sigma, mode = "mirror",
                                         truncate = ((size - 1) // 2) / sigma)


def offsetMetricName(offset_metric, offset_spots = "both"):
    """
    The name recorded with, and checked against, a Z calibration.

    Offsets measured from one spot are not interchangeable with offsets
    measured from both, so a one-spot choice is part of the name, for
    example lower_corners_left. Both spots keep the plain metric name, so
    existing calibration files stay valid.
    """
    if offset_spots == "both":
        return offset_metric
    return "{}_{}".format(offset_metric, offset_spots)



class Camera(Handle):
    """
    UC480 Camera Interface Class
    """
    def __init__(self, camera_id, ini_file = "uc480_settings.ini", transpose = False):
        super().__init__(camera_id)
        # Initialize sdk and camera.
        self.camera_id = int(camera_id)-1 #camera id in the list
        self.sdk = TLCameraSDK() #remember to dispose
        available_cameras = self.sdk.discover_available_cameras()
        self.camera = self.sdk.open_camera(available_cameras[self.camera_id])

        # Get some information about the camera.
        self.info = CameraProperties()
        self.info.nMaxWidth = self.camera.image_width_pixels
        self.info.nMaxHeight = self.camera.image_height_pixels

        self.im_width = self.info.nMaxWidth
        self.im_height = self.info.nMaxHeight
        self.transpose = transpose
        if self.transpose:
            self.im_width, self.im_height = self.im_height, self.im_width
        # Initialize some general camera settings.
        self.camera.exposure_time_us = 30000  # set exposure to 30 ms
        self.camera.frames_per_trigger_zero_for_unlimited = 0  # start camera in continuous mode
        self.timeout = 1000
        self.camera.image_poll_timeout_ms = self.timeout  # 1 second polling timeout

        # Setup capture parameters.
        self.bitpixel = 8     # This is correct for a BW camera anyway..
        self.cur_frame = 0
        self.data = False
        self.id = 0
        self.image = False
        self.running = False
        self.disposed=False
        self.setBuffers()
    def captureImage(self):
        """
        Wait for the next frame from the camera, then call self.getImage().
        """
        return self.getImage()

    def captureImageTest(self):
        """
        For testing..
        """
        pass

    def getCameraStatus(self, status_code):
        return self.camera.is_armed

    def getImage(self):
        """
        Copy an image from the camera into self.data and return self.data
        """
        self.startCapture()
        frame=None
        try:
            if self.camera.is_armed and not self.disposed:
                frame = self.camera.get_pending_frame_or_null()
        except:
            print("Failed at most important step?")
        # Snapshot the SDK metadata before the next poll can replace the buffer.
        # This host clock measures receipt, not camera exposure.
        self.received_at = time.monotonic() if frame is not None else None
        self.frame_count = getattr(frame, "frame_count", None)
        self.frame_time_ns = getattr(frame, "time_stamp_relative_ns_or_null", None)
        self.has_new_frame = frame is not None
        if frame is not None:
            self.raw_data = numpy.copy(frame.image_buffer)
            self.data = numpy.clip(self.raw_data,0,255).astype(numpy.uint8)
            #print(self.data.shape)
            if self.transpose:
                self.data = numpy.ascontiguousarray(self.data.T)
            #print(self.data.shape)
        return self.data

    def getNextImage(self):
        """
        Waits until an image is available from the camera, then 
        call self.getImage() to return the new image.
        """
        self.cur_frame += 1
        return self.getImage()

    def getSensorInfo(self):
        return self.info

    def getTimeout(self):
        return self.timeout

    def loadParameters(self, filename):
        pass

    def saveParameters(self, filename):
        """
        Save the current camera settings to a file.
        """
        pass

    def setAOI(self, x_start, y_start, width, height):
        x_start = int(x_start)
        y_start = int(y_start)
        self.stopCapture()
        self.camera.roi = (x_start, y_start, int(x_start+width), int(y_start+height))
        self.im_width = self.camera.image_width_pixels
        self.im_height = self.camera.image_height_pixels
        if self.transpose:
            self.im_width, self.im_height = self.im_height, self.im_width
        print(self.im_width,self.im_height)
        self.setBuffers()
        self.startCapture()

    def setBuffers(self):
        """
        Based on the AOI, create the internal buffer that the camera will use and
        the intermediate buffer that we will copy the data from the camera into.
        """
        self.has_new_frame = False
        self.raw_data = None
        self.data = numpy.zeros((self.im_height, self.im_width), dtype = numpy.uint8)

    def setFrameRate(self, frame_rate = 30, verbose = False):
        self.stopCapture()
        self.exposure_set_us = int(1000000./frame_rate) + 1
        self.camera.exposure_time_us = self.exposure_set_us
        if verbose:
            print("uc480: Set frame rate to {0:.1f} FPS".format(frame_rate))
        self.startCapture()
    def setPixelClock(self, pixel_clock_MHz):
        """
        43MHz seems to be the max for this camera?
        """
        pass

    def setTimeout(self, timeout):
        self.stopCapture()
        self.timeout = timeout
        self.camera.image_poll_timeout_ms = timeout  # 1 second polling timeout
        self.startCapture()
    def shutDown(self):
        """
        Shut down the camera.
        """
        if self.camera.is_armed:
            self.camera.disarm()
        self.camera.dispose()
        self.sdk.dispose()
        self.disposed=True
    def startCapture(self):
        """
        Start video capture (as opposed to single frame capture, which is done with self.captureImage().
        """
        try:
            if not self.camera.is_armed and not self.disposed:
                self.camera.arm(2)
                self.camera.issue_software_trigger()
        except:
            print("Camera is dead.")
    def stopCapture(self):
        """
        Stop video capture.
        """
        try:
            if self.camera.is_armed:
                self.camera.disarm()
        except:
            print("Camera Dead?")


class CameraQPD(object):
    """
    QPD emulation class. The default camera ROI of 200x200 pixels.
    The focus lock is configured so that there are two laser spots on the camera.
    The distance between these spots is fit and the difference between this distance and the
    zero distance is returned as the focus lock offset. The maximum value of the camera
    pixels is returned as the focus lock sum.

    gaussian_blur_size (default 151) blurs a float32 copy of the
    background-subtracted image before fitting, like
    cv2.GaussianBlur(image, (151, 151), 0), i.e. sigma 23 pixels. This
    merges a spot and a nearby reflected double into one. The focus-lock
    sum uses the unblurred image. 0 turns the blur off.
    fit_edge_margin (default 2) is how close to the edges of each half of
    the image, in sigmas, a spot may be and still be fit by the
    storm-analysis fitter (it used to be 4). The fit window is 4 sigma
    wide, so 2 is the smallest value.

    fit_subsample (default 5) is used with the blur: the blurred image is
    averaged in 5 x 5 pixel blocks and fit with sigma / 5, which is much
    faster. Results are reported in full-resolution pixels. 1 fits the
    full-resolution blurred image. It applies to the storm-analysis and
    correlation fitters; without the blur the full image is always fit.

    display_blurred_image = True (default) shows the blurred image, scaled
    from 0 to its maximum so the spots are visible. False shows the
    unblurred image.

    offset_spots chooses which spots the offset uses: "both" (default),
    or only the "left" or "right" spot. Both spots are still fit so the
    display shows them, but with one spot the other may be missing.

    spots_per_side = 2 (default) looks for two spots in each half, for a
    setup with a reflected double. If they are of comparable brightness
    (the brighter is at most spot_brightness_ratio times the dimmer) the
    lower one is fit, otherwise the brighter. With only one spot in a half
    that spot is fit. spots_per_side = 1 always fits the brightest spot.
    This applies to the storm-analysis and correlation fitters in fit mode.
    The scipy fitter and the moment mode always use the brightest spot.
    """
    def __init__(self,
                 allow_single_fits = False,
                 background = None,                 
                 camera_id = 1,
                 display_blurred_image = True,
                 fit_edge_margin = 2.0,
                 fit_subsample = 5,
                 gaussian_blur_size = 151,
                 ini_file = None,
                 offset_file = None,
                 pixel_clock = None,
                 sigma = None,
                 x_width = None,
                 y_width = None,
                 transpose = False,
                 offset_metric = "horizontal",
                 offset_spots = "both",
                 spots_per_side = 2,
                 spot_brightness_ratio = 1.5,
                 **kwds):
        super().__init__(**kwds)

        self.offset_metric = offset_metric.strip().lower()
        if self.offset_metric not in OFFSET_METRICS:
            raise ValueError("Unknown IR offset_metric {!r}. Use horizontal, euclidean, lower_corners or upper_corners.".format(
                offset_metric))
        self.offset_spots = offset_spots.strip().lower()
        if self.offset_spots not in OFFSET_SPOTS:
            raise ValueError("Unknown IR offset_spots {!r}. Use both, left or right.".format(offset_spots))
        if self.offset_metric == "euclidean" and self.offset_spots != "both":
            raise ValueError("The euclidean IR offset_metric is the distance between the spots, "
                             "so it needs offset_spots = both.")
        self.offset_metric_name = offsetMetricName(self.offset_metric, self.offset_spots)
        [self.spots_per_side, self.spot_brightness_ratio] = lockPeakChoice.checkSpotChoice(
            spots_per_side, spot_brightness_ratio)
        self.spot_good = {"left": False, "right": False}
        self.allow_single_fits = allow_single_fits
        self.background = background
        self.background_reference = None
        self.gaussian_blur_size = checkGaussianBlurSize(gaussian_blur_size)
        self.display_blurred_image = bool(display_blurred_image)
        self.fit_edge_margin = checkFitEdgeMargin(fit_edge_margin)
        self.fit_subsample = checkFitSubsample(fit_subsample, sigma, bool(self.gaussian_blur_size))
        self.fit_image = None
        self.fit_mode = 1
        self.fit_size = int(1.5 * sigma)
        self.image = None
        self.last_power = 0
        self.offset_file = offset_file
        self.sigma = sigma
        self.x_off1 = 0.0
        self.y_off1 = 0.0
        self.x_off2 = 0.0
        self.y_off2 = 0.0

        # Add path information to files that should be in the same directory.
        ini_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ini_file)

        # Open camera
        self.cam = Camera(camera_id, ini_file = ini_file, transpose = transpose)

        # Set timeout
        #self.cam.setTimeout(1000)

        # Set camera AOI x_start, y_start.
        with open(self.offset_file) as fp:
            [self.x_start, self.y_start] = map(int, fp.readline().split(",")[:2])

        # Set camera AOI.
        self.x_width = x_width
        self.y_width = y_width
        self.setAOI()

        # Run at maximum speed.
        self.cam.setPixelClock(pixel_clock)
        self.cam.setFrameRate(verbose = True)

        # The 2D metrics use actual pixel coordinates in the fitted image.
        # Retain the historical split and reference for horizontal mode.
        use_reported_size = transpose or self.offset_metric != "horizontal"
        fit_width = self.cam.im_width if use_reported_size else self.x_width
        fit_height = self.cam.im_height if use_reported_size else self.y_width
        self.half_x = int(fit_width // 2)
        self.half_y = int(fit_height // 2)
        self.right_fit_start = self.half_x if use_reported_size else -self.half_x
        self.X = numpy.arange(fit_height) - 0.5 * fit_height
        self.zero_dist = 0.5 * fit_width
        if self.offset_metric in ("lower_corners", "upper_corners"):
            # Mean corner distance for a nominal pair centered vertically,
            # one quarter of the image width in from either side. This is
            # also the corner distance of either spot alone.
            self.zero_dist = math.hypot((fit_width - 1) / 4.0, (fit_height - 1) / 2.0)

    def adjustAOI(self, dx, dy):
        if self.cam.transpose:
            dx, dy = dy, dx
        self.x_start += dx
        self.y_start += dy
        if(self.x_start < 0):
            self.x_start = 0
        if(self.y_start < 0):
            self.y_start = 0
        if((self.x_start + self.x_width + 2) > self.cam.info.nMaxWidth):
            self.x_start = self.cam.info.nMaxWidth - (self.x_width + 2)
        if((self.y_start + self.y_width + 2) > self.cam.info.nMaxHeight):
            self.y_start = self.cam.info.nMaxHeight - (self.y_width + 2)
        self.setAOI()

    def adjustZeroDist(self, inc):
        self.zero_dist += inc

    def capture(self):
        """
        Get the next image from the camera.
        """
        self.image = self.cam.captureImage()
        return self.image

    def changeFitMode(self, mode):
        """
        mode 1 = gaussian fit, any other value = first moment calculation.
        """
        self.fit_mode = mode

    def doMoments(self, data):
        """
        Perform a moment based calculation of the distances.
        """
        self.x_off1 = 1.0e-6
        self.y_off1 = 0.0
        self.x_off2 = 1.0e-6
        self.y_off2 = 0.0
        self.spot_good = {"left": False, "right": False}

        total_good = 0
        use_2d = self.offset_metric != "horizontal"
        # The historical moment mode measures a narrow horizontal band.
        # For a 2D metric we need the vertical centroid of each whole half.
        data_band = data if use_2d else data[self.half_y-15:self.half_y+15,:]

        # Moment for the object in the left half of the picture.
        data_ave = numpy.average(data_band[:,:self.half_x], axis = 0)
        power1 = numpy.sum(data_ave)

        dist1 = 0.0
        if (power1 > 0.0):
            total_good += 1
            self.spot_good["left"] = True
            x = numpy.arange(data_ave.size)
            self.y_off1 = numpy.sum(x * data_ave) / power1 - self.half_x
            dist1 = abs(self.y_off1)
            if use_2d:
                rows = numpy.sum(data_band[:, :self.half_x], axis=1, dtype=float)
                self.x_off1 = numpy.dot(numpy.arange(rows.size), rows) / numpy.sum(rows) - self.half_y

        # Moment for the object in the right half of the picture.
        data_ave = numpy.average(data_band[:,self.half_x:], axis = 0)
        power2 = numpy.sum(data_ave)

        dist2 = 0.0
        if (power2 > 0.0):
            total_good += 1
            self.spot_good["right"] = True
            x = numpy.arange(data_ave.size)
            self.y_off2 = numpy.sum(x * data_ave) / power2
            dist2 = abs(self.y_off2)
            if use_2d:
                rows = numpy.sum(data_band[:, self.half_x:], axis=1, dtype=float)
                self.x_off2 = numpy.dot(numpy.arange(rows.size), rows) / numpy.sum(rows) - self.half_y

        # The moment calculation is too fast. This is to slow things
        # down so that (hopefully) the camera doesn't freeze up.
        time.sleep(0.02)
        
        return [total_good, dist1, dist2]

    def spotCenter(self, side, width, height):
        """
        Return the full-image (column, row) of the left or right fit, or
        None if it is not inside its own half of the image.
        """
        # The fitters store row offsets in x_off and column offsets in
        # y_off. Convert the half-image fit to full-image (column, row).
        if side == "left":
            x, y = self.half_x + self.y_off1, self.half_y + self.x_off1
            in_half = 0.0 <= x < self.half_x
        else:
            x, y = self.half_x + self.y_off2, self.half_y + self.x_off2
            in_half = self.half_x <= x < width
        if in_half and 0.0 <= y < height:
            return x, y
        return None

    def cornerDistance(self, side, center, width, height):
        """Distance in pixels from a spot to its own lower or upper corner."""
        corner_x = 0 if side == "left" else width - 1
        corner_y = height - 1 if self.offset_metric == "lower_corners" else 0
        return math.hypot(center[0] - corner_x, center[1] - corner_y)

    def twoSpotDistance(self, data, dist1, dist2):
        """Return the chosen distance in pixels for two valid spot centers."""
        if self.offset_metric == "horizontal":
            return dist1 + dist2

        height, width = data.shape
        left = self.spotCenter("left", width, height)
        right = self.spotCenter("right", width, height)
        if left is None or right is None:
            return None

        if self.offset_metric == "euclidean":
            return math.hypot(right[0] - left[0], right[1] - left[1])

        return 0.5 * (self.cornerDistance("left", left, width, height) +
                      self.cornerDistance("right", right, width, height))

    def singleSpotDistance(self, data, dist1, dist2):
        """
        Return the chosen distance in pixels from the spot picked with
        offset_spots alone, or None if that spot was not fit. The value is
        on the same scale as the two-spot distance, so zero_dist and
        units_to_microns keep their meaning.
        """
        side = self.offset_spots
        if not self.spot_good[side]:
            return None

        if self.offset_metric == "horizontal":
            # The two-spot value adds each spot's distance from the
            # mid-line, so double the distance of the one spot.
            distance = 2.0 * (dist1 if side == "left" else dist2)
            return distance if math.isfinite(distance) else None

        height, width = data.shape
        center = self.spotCenter(side, width, height)
        if center is None:
            return None
        # The two-spot value is the mean of the two corner distances.
        return self.cornerDistance(side, center, width, height)

    def getImage(self):
        return [self.getDisplayImage(), self.x_off1, self.y_off1, self.x_off2, self.y_off2, self.sigma]

    def displayImageIsBlurred(self):
        """True if getImage() returns the blurred fit image."""
        return bool(self.display_blurred_image and self.gaussian_blur_size and
                    self.fit_image is not None and self.fit_image.shape == self.image.shape)

    def getDisplayImage(self):
        """
        Return the 8-bit image to display: the unblurred image, or, with
        display_blurred_image, the blurred fit image scaled from 0 to its
        maximum.
        """
        if not self.displayImageIsBlurred():
            return self.image
        maximum = self.getFitImageMax()
        if maximum <= 0.0:
            return numpy.zeros(self.fit_image.shape, dtype = numpy.uint8)
        scaled = self.fit_image * (255.0 / maximum)
        return numpy.ascontiguousarray(numpy.clip(numpy.rint(scaled), 0, 255).astype(numpy.uint8))

    def getFitImageMax(self):
        """The maximum of the last image used for fitting, or None."""
        if self.fit_image is None:
            return None
        return float(numpy.max(self.fit_image))

    def setDisplayBlurredImage(self, show):
        self.display_blurred_image = bool(show)

    def getBackgroundFrame(self):
        raw = self.cam.raw_data
        if raw is None:
            return None
        if self.cam.transpose:
            raw = raw.T
        return raw, (self.x_start, self.y_start)

    def loadBackgroundImage(self, filename):
        filename = os.path.expanduser(os.path.expandvars(filename))
        with tifffile.TiffFile(filename) as tiff:
            image = tiff.asarray()
            metadata = (tiff.shaped_metadata or ({},))[0] or {}
        if metadata.get("hal_focus_lock_transpose", self.cam.transpose) != self.cam.transpose:
            image = image.T
        origin = metadata.get("hal_focus_lock_origin", (self.x_start, self.y_start))
        self.background_reference = self.prepareBackgroundImage(image, origin)

    def prepareBackgroundImage(self, image, origin):
        expected_shape = (self.cam.im_height, self.cam.im_width)
        if image.shape != expected_shape or image.dtype.kind not in "uif":
            raise ValueError(f"Expected a grayscale IR background TIFF with shape {expected_shape}. Got {image.shape}.")
        image = numpy.ascontiguousarray(image, dtype=numpy.float32)
        if not numpy.isfinite(image).all() or numpy.any(image < 0):
            raise ValueError("IR background pixel values must be finite and nonnegative.")
        x_start, y_start = map(int, origin)
        return image, (x_start, y_start)

    def saveBackgroundImage(self, filename, frame):
        image, origin = frame
        reference = self.prepareBackgroundImage(image, origin)
        filename = Path(filename)
        with tempfile.TemporaryDirectory(dir=filename.parent) as temp_dir:
            temporary_path = Path(temp_dir) / "background.tif"
            tifffile.imwrite(temporary_path, image, photometric="minisblack", metadata={
                "hal_focus_lock_origin": origin,
                "hal_focus_lock_transpose": self.cam.transpose
            })
            temporary_path.replace(filename)
        self.background_reference = reference

    def subtractBackground(self, image, frame, reference):
        raw, (x_start, y_start) = frame
        background, (ref_x_start, ref_y_start) = reference
        dx, dy = x_start - ref_x_start, y_start - ref_y_start
        if self.cam.transpose:
            dx, dy = dy, dx

        # Match the overlapping sensor pixels if the operator moved the crop.
        left, top = max(0, dx), max(0, dy)
        right = min(background.shape[1], dx + raw.shape[1])
        bottom = min(background.shape[0], dy + raw.shape[0])
        if left >= right or top >= bottom:
            return image

        rows = slice(top - dy, bottom - dy)
        cols = slice(left - dx, right - dx)
        difference = numpy.subtract(raw[rows, cols], background[top:bottom, left:right],
                                    dtype=numpy.float32)
        corrected = image.copy()
        corrected[rows, cols] = numpy.clip(difference, 0, 255, out=difference)
        return corrected

    def fitScale(self):
        """The subsampling factor used for fitting (1 without the blur)."""
        return self.fit_subsample if self.gaussian_blur_size else 1

    def wrapFitter(self, fitter):
        """Wrap a fitter made for sigma / fitScale() so it takes full-resolution images."""
        scale = self.fitScale()
        return SubsampledFitter(fitter, scale) if scale > 1 else fitter

    def fitImage(self, image):
        """
        Return the image used for fitting: a blurred float32 copy if
        gaussian_blur_size is set, otherwise a plain copy.
        """
        if self.gaussian_blur_size:
            return gaussianBlur(image, self.gaussian_blur_size)
        return image.copy()

    def getZeroDist(self):
        return self.zero_dist

    def qpdScan(self, reps = 4, include_fit_details = False):
        """
        Returns [power, offset, is_good]
        With fit details, append whether a new frame arrived and the
        average offset from frames with two fitted spots. When
        offset_spots picks one spot, frames where that spot was fit
        count as complete readings here.
        """
        power_total = 0.0
        offset_total = 0.0
        good_total = 0.0
        has_new_frame = False
        two_spot_offsets = []
        for i in range(reps):
            [power, n_good, offset] = self.singleQpdScan()
            power_total += power
            good_total += n_good
            offset_total += offset
            if include_fit_details:
                has_new_frame = has_new_frame or self.cam.has_new_frame
                if n_good == 2.0:
                    two_spot_offsets.append(0.5 * offset)
            
        power_total = power_total/float(reps)
        if (good_total > 0):
            result = [power_total, offset_total/good_total, True]
        else:
            result = [power_total, 0, False]
        if include_fit_details:
            two_spot_offset = sum(two_spot_offsets) / len(two_spot_offsets) if two_spot_offsets else None
            result.extend([has_new_frame, two_spot_offset])
        return result

    def setAOI(self):
        """
        Set the camera AOI to current AOI.
        """
        self.cam.setAOI(self.x_start,
                        self.y_start,
                        self.x_width,
                        self.y_width)

    def shutDown(self):
        """
        Save the current camera AOI location and offset. Shutdown the camera.
        """
        if self.offset_file:
            with open(self.offset_file, "w") as fp:
                fp.write(str(self.x_start) + "," + str(self.y_start))
        self.cam.shutDown()

    def singleQpdScan(self):
        """
        Perform a single measurement of the focus lock offset and camera sum signal.

        Returns [power, total_good, offset]
        """
        image = self.capture()

        # Keep the focus-lock sum based on the original camera signal.
        power = numpy.sum(image, dtype=numpy.int64) - self.background
        duplicate = not self.cam.has_new_frame
        reference = self.background_reference
        if reference is not None:
            frame = self.getBackgroundFrame()
            if frame is not None:
                self.image = self.subtractBackground(image, frame, reference)
        
        # (Simple) Check for duplicate frames.
        if duplicate:
            #print("> UC480-QPD: Duplicate image detected!")
            time.sleep(0.05)
            return [self.last_power, 0, 0]

        self.last_power = power
        data = self.fitImage(self.image)
        self.fit_image = data

        # Determine offset by fitting gaussians to the two beam spots.
        # In the event that only beam spot can be fit then this will
        # attempt to compensate. However this assumes that the two
        # spots are centered across the mid-line of camera ROI.
        #
        if (self.fit_mode == 1):
            [total_good, dist1, dist2] = self.doFit(data)

        # Determine offset by moments calculation.
        else:
            [total_good, dist1, dist2] = self.doMoments(data)
                        
        # Calculate offset.
        #

        # No good fits.
        if (total_good == 0):
            return [power, 0.0, 0.0]

        # Only one chosen spot is used. The other spot may be missing or
        # badly fit. A good reading of the chosen spot is a complete
        # measurement, so it gets the same weight as two good fits.
        elif self.offset_spots != "both":
            distance = self.singleSpotDistance(data, dist1, dist2)
            if distance is None:
                return [power, 0.0, 0.0]
            return [power, 2.0, 2.0 * (distance - self.zero_dist)]

        # One good fit.
        elif (total_good == 1):
            if self.allow_single_fits and self.offset_metric == "horizontal":
                return [power, 1.0, ((dist1 + dist2) - 0.5*self.zero_dist)]
            else:
                return [power, 0.0, 0.0]

        # Two good fits. This gets twice the weight of one good fit
        # if we are averaging.
        else:
            distance = self.twoSpotDistance(data, dist1, dist2)
            if distance is None:
                return [power, 0.0, 0.0]
            return [power, 2.0, 2.0 * (distance - self.zero_dist)]


class CameraQPDCorrFit(CameraQPD):
    """
    This version uses storm-analyis to do the peak finding and
    image correlation to do the peak fitting.
    """
    def __init__(self, **kwds):
        super().__init__(**kwds)

        assert (cl2DG is not None), "Correlation fitting not available."

        self.fit_hl = None
        self.fit_hr = None

    def doFit(self, data):
        dist1 = 0
        dist2 = 0
        self.x_off1 = 0.0
        self.y_off1 = 0.0
        self.x_off2 = 0.0
        self.y_off2 = 0.0
        self.spot_good = {"left": False, "right": False}

        if self.fit_hl is None:
            # With subsampling the fitters see an image fitScale() times smaller.
            sigma = self.sigma / self.fitScale()
            roi_size = int(3.0 * sigma)
            self.fit_hl = self.wrapFitter(cl2DG.CorrLockFitter(roi_size = roi_size,
                                                               sigma = sigma,
                                                               threshold = 2,
                                                               spots = self.spots_per_side,
                                                               brightness_ratio = self.spot_brightness_ratio))
            self.fit_hr = self.wrapFitter(cl2DG.CorrLockFitter(roi_size = roi_size,
                                                               sigma = sigma,
                                                               threshold = 2,
                                                               spots = self.spots_per_side,
                                                               brightness_ratio = self.spot_brightness_ratio))

        total_good = 0
        [x1, y1, status] = self.fit_hl.findFitPeak(data[:,:self.half_x])
        if status:
            total_good += 1
            self.spot_good["left"] = True
            self.x_off1 = x1 - self.half_y
            self.y_off1 = y1 - self.half_x
            dist1 = abs(self.y_off1)
                
        [x2, y2, status] = self.fit_hr.findFitPeak(data[:,self.right_fit_start:])
        if status:
            total_good += 1
            self.spot_good["right"] = True
            self.x_off2 = x2 - self.half_y
            self.y_off2 = y2
            dist2 = abs(self.y_off2)

        return [total_good, dist1, dist2]

    def shutDown(self):
        super().shutDown()
        
        if self.fit_hl is not None:
            self.fit_hl.cleanup()
            self.fit_hr.cleanup()
            

class CameraQPDSAFit(CameraQPD):
    """
    This version uses the storm-analysis project to do the fitting.
    """
    def __init__(self, **kwds):
        super().__init__(**kwds)

        assert (saLPF is not None), "Storm-analysis fitting not available."

        self.fit_hl = None
        self.fit_hr = None

    def doFit(self, data):
        dist1 = 0
        dist2 = 0
        self.x_off1 = 0.0
        self.y_off1 = 0.0
        self.x_off2 = 0.0
        self.y_off2 = 0.0
        self.spot_good = {"left": False, "right": False}

        if self.fit_hl is None:
            # With subsampling the fitters see an image fitScale() times smaller.
            sigma = self.sigma / self.fitScale()
            self.fit_hl = self.wrapFitter(saLPF.LockPeakFinder(offset = 5.0,
                                                               sigma = sigma,
                                                               threshold = 2,
                                                               spots = self.spots_per_side,
                                                               brightness_ratio = self.spot_brightness_ratio,
                                                               margin = self.fit_edge_margin * sigma))
            self.fit_hr = self.wrapFitter(saLPF.LockPeakFinder(offset = 5.0,
                                                               sigma = sigma,
                                                               threshold = 2,
                                                               spots = self.spots_per_side,
                                                               brightness_ratio = self.spot_brightness_ratio,
                                                               margin = self.fit_edge_margin * sigma))

        total_good = 0
        [x1, y1, status] = self.fit_hl.findFitPeak(data[:,:self.half_x])
        if status:
            total_good += 1
            self.spot_good["left"] = True
            self.x_off1 = x1 - self.half_y
            self.y_off1 = y1 - self.half_x
            dist1 = abs(self.y_off1)
                
        [x2, y2, status] = self.fit_hr.findFitPeak(data[:,self.right_fit_start:])
        if status:
            total_good += 1
            self.spot_good["right"] = True
            self.x_off2 = x2 - self.half_y
            self.y_off2 = y2
            dist2 = abs(self.y_off2)

        return [total_good, dist1, dist2]

    def shutDown(self):
        super().shutDown()
        
        if self.fit_hl is not None:
            self.fit_hl.cleanup()
            self.fit_hr.cleanup()

            
class CameraQPDScipyFit(CameraQPD):
    """
    This version uses scipy to do the fitting.
    """
    def __init__(self, fit_mutex = False, **kwds):
        super().__init__(**kwds)

        self.fit_mutex = fit_mutex

    def doFit(self, data):
        dist1 = 0
        dist2 = 0
        self.x_off1 = 0.0
        self.y_off1 = 0.0
        self.x_off2 = 0.0
        self.y_off2 = 0.0
        self.spot_good = {"left": False, "right": False}

        # numpy finder/fitter.
        #
        # Fit first gaussian to data in the left half of the picture.
        total_good =0
        [max_x, max_y, params, status] = self.fitGaussian(data[:,:self.half_x])
        if status:
            total_good += 1
            self.spot_good["left"] = True
            self.x_off1 = float(max_x) + params[2] - self.half_y
            self.y_off1 = float(max_y) + params[3] - self.half_x
            dist1 = abs(self.y_off1)

        # Fit second gaussian to data in the right half of the picture.
        [max_x, max_y, params, status] = self.fitGaussian(data[:,self.right_fit_start:])
        if status:
            total_good += 1
            self.spot_good["right"] = True
            self.x_off2 = float(max_x) + params[2] - self.half_y
            self.y_off2 = float(max_y) + params[3]
            dist2 = abs(self.y_off2)

        return [total_good, dist1, dist2]
        
    def fitGaussian(self, data):
        if (numpy.max(data) < 25):
            return [False, False, False, False]
        x_width = data.shape[0]
        y_width = data.shape[1]
        max_i = data.argmax()
        max_x = int(max_i/y_width)
        max_y = int(max_i%y_width)
        if (max_x > (self.fit_size-1)) and (max_x < (x_width - self.fit_size)) and (max_y > (self.fit_size-1)) and (max_y < (y_width - self.fit_size)):
            if self.fit_mutex:
                self.fit_mutex.lock()
            #[params, status] = npLPF.fitSymmetricGaussian(data[max_x-self.fit_size:max_x+self.fit_size,max_y-self.fit_size:max_y+self.fit_size], 8.0)
            #[params, status] = npLPF.fitFixedEllipticalGaussian(data[max_x-self.fit_size:max_x+self.fit_size,max_y-self.fit_size:max_y+self.fit_size], 8.0)
            [params, status] = npLPF.fitFixedEllipticalGaussian(data[max_x-self.fit_size:max_x+self.fit_size,max_y-self.fit_size:max_y+self.fit_size], self.sigma)
            if self.fit_mutex:
                self.fit_mutex.unlock()
            params[2] -= self.fit_size
            params[3] -= self.fit_size
            return [max_x, max_y, params, status]
        else:
            return [False, False, False, False]




        
# Testing
if (__name__ == "__main__"):

    from PIL import Image

    #loadDLL(r"C:\Program Files\Thorlabs\Scientific Imaging\ThorCam\uc480_64.dll")
    #loadDLL(r'C:\Program Files\Thorlabs\Scientific Imaging\ThorCam\thorlabs_tsi_camera_sdk.dll')

    cam = Camera(1)
    reps = 100

    if False:
        cam.setAOI(772, 566, 200, 200)
        cam.setFrameRate(verbose = True)
        for i in range(100):
            print("start", i)
            for j in range(100):
                image = cam.captureImage()
            print(" stop")

        #im = Image.fromarray(image)
        #im.save("temp.png")

    if False:
        cam.setAOI(100, 100, 300, 300)
        cam.setPixelClock(10)
        cam.setFrameRate()
        cam.startCapture()
        st = time.time()
        for i in range(reps):
            #print i
            image = cam.getNextImage()
            #print i, numpy.sum(image)
        print("time:", time.time() - st)
        cam.stopCapture()

    if False:
        cam.setAOI(100, 100, 700, 100)
        cam.setPixelClock(25)
        cam.setFrameRate(verbose = True)
        st = time.time()
        print("starting")
        for i in range(reps):
            #print i
            image = cam.captureImage()
            #print(i, numpy.sum(image))
        elapsed_time = time.time() - st
        print("{0:0d} frames in {1:.3f} seconds, {2:.3f} FPS".format(reps, elapsed_time, reps/elapsed_time))

    if False:
        image = cam.captureImage()
        im = Image.fromarray(image)
        im.save("temp.png")
        cam.saveParameters("cam1.ini")

    cam.shutDown()

#
# The MIT License
#
# Copyright (c) 2013 Zhuang Lab, Harvard University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
