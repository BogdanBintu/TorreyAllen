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

import storm_control.sc_library.hdebug as hdebug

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
        self.camera.exposure_time_us =int(1000000./frame_rate)+1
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
    """
    def __init__(self,
                 allow_single_fits = False,
                 background = None,                 
                 camera_id = 1,
                 ini_file = None,
                 offset_file = None,
                 pixel_clock = None,
                 sigma = None,
                 x_width = None,
                 y_width = None,
                 transpose = False,
                 offset_metric = "horizontal",
                 **kwds):
        super().__init__(**kwds)

        self.offset_metric = offset_metric.strip().lower()
        if self.offset_metric not in ("horizontal", "euclidean", "lower_corners", "upper_corners"):
            raise ValueError("Unknown IR offset_metric {!r}. Use horizontal, euclidean, lower_corners or upper_corners.".format(
                offset_metric))
        self.allow_single_fits = allow_single_fits
        self.background = background
        self.background_reference = None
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
            # one quarter of the image width in from either side.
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

    def twoSpotDistance(self, data, dist1, dist2):
        """Return the chosen distance in pixels for two valid spot centers."""
        if self.offset_metric == "horizontal":
            return dist1 + dist2

        height, width = data.shape
        # The fitters store row offsets in x_off and column offsets in
        # y_off. Convert both half-image fits to full-image (column, row).
        left_x = self.half_x + self.y_off1
        right_x = self.half_x + self.y_off2
        left_y = self.half_y + self.x_off1
        right_y = self.half_y + self.x_off2
        if not (0.0 <= left_x < self.half_x <= right_x < width and
                0.0 <= left_y < height and 0.0 <= right_y < height):
            return None

        if self.offset_metric == "euclidean":
            return math.hypot(right_x - left_x, right_y - left_y)

        corner_y = height - 1 if self.offset_metric == "lower_corners" else 0
        left_distance = math.hypot(left_x, left_y - corner_y)
        right_distance = math.hypot(width - 1 - right_x, right_y - corner_y)
        return 0.5 * (left_distance + right_distance)

    def getImage(self):
        return [self.image, self.x_off1, self.y_off1, self.x_off2, self.y_off2, self.sigma]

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

    def getZeroDist(self):
        return self.zero_dist

    def qpdScan(self, reps = 4, include_fit_details = False):
        """
        Returns [power, offset, is_good]
        With fit details, append whether a new frame arrived and the
        average offset from frames with two fitted spots.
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
        data = self.image.copy()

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

        if self.fit_hl is None:
            roi_size = int(3.0 * self.sigma)
            self.fit_hl = cl2DG.CorrLockFitter(roi_size = roi_size,
                                               sigma = self.sigma,
                                               threshold = 10)
            self.fit_hr = cl2DG.CorrLockFitter(roi_size = roi_size,
                                               sigma = self.sigma,
                                               threshold = 10)

        total_good = 0
        [x1, y1, status] = self.fit_hl.findFitPeak(data[:,:self.half_x])
        if status:
            total_good += 1
            self.x_off1 = x1 - self.half_y
            self.y_off1 = y1 - self.half_x
            dist1 = abs(self.y_off1)
                
        [x2, y2, status] = self.fit_hr.findFitPeak(data[:,self.right_fit_start:])
        if status:
            total_good += 1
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

        if self.fit_hl is None:
            self.fit_hl = saLPF.LockPeakFinder(offset = 5.0,
                                               sigma = self.sigma,
                                               threshold = 10)
            self.fit_hr = saLPF.LockPeakFinder(offset = 5.0,
                                               sigma = self.sigma,
                                               threshold = 10)

        total_good = 0
        [x1, y1, status] = self.fit_hl.findFitPeak(data[:,:self.half_x])
        if status:
            total_good += 1
            self.x_off1 = x1 - self.half_y
            self.y_off1 = y1 - self.half_x
            dist1 = abs(self.y_off1)
                
        [x2, y2, status] = self.fit_hr.findFitPeak(data[:,self.right_fit_start:])
        if status:
            total_good += 1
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

        # numpy finder/fitter.
        #
        # Fit first gaussian to data in the left half of the picture.
        total_good =0
        [max_x, max_y, params, status] = self.fitGaussian(data[:,:self.half_x])
        if status:
            total_good += 1
            self.x_off1 = float(max_x) + params[2] - self.half_y
            self.y_off1 = float(max_y) + params[3] - self.half_x
            dist1 = abs(self.y_off1)

        # Fit second gaussian to data in the right half of the picture.
        [max_x, max_y, params, status] = self.fitGaussian(data[:,self.right_fit_start:])
        if status:
            total_good += 1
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
