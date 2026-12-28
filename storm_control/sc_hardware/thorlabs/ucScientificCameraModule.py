#!/usr/bin/env python
"""
ucScientific Camera QPD functionality.

Bogdan 01/21
"""

import time

from PyQt5 import QtCore

import storm_control.hal4000.halLib.halMessage as halMessage
import storm_control.sc_library.hdebug as hdebug

import storm_control.sc_hardware.baseClasses.hardwareModule as hardwareModule
import storm_control.sc_hardware.baseClasses.lockModule as lockModule
import storm_control.sc_hardware.thorlabs.ucScientificCamera as uc480Camera


class UC480QPDCameraFunctionality(hardwareModule.BufferedFunctionality, lockModule.QPDCameraFunctionalityMixin):
    qpdUpdate = QtCore.pyqtSignal(dict)
    threadUpdate = QtCore.pyqtSignal(dict)

    def __init__(self, camera = None, reps = None, **kwds):
        super().__init__(**kwds)
        self.camera = camera
        self.scan_thread = UC480ScanThread(camera = self.camera,
                                           device_mutex = self.device_mutex,
                                           qpd_update_signal = self.threadUpdate,
                                           reps = reps,
                                           units_to_microns = self.units_to_microns)
        self.threadUpdate.connect(self.handleThreadUpdate)

    def adjustAOI(self, dx, dy):
        self.maybeRun(task = self.camera.adjustAOI,
                      args = [dx, dy])

    def adjustZeroDist(self, inc):
        self.maybeRun(task = self.camera.adjustZeroDist,
                      args = [inc])

    def changeFitMode(self, mode):
        self.mustRun(task = self.camera.changeFitMode,
                     args = [mode])

    def handleThreadUpdate(self, qpd_dict):
        #
        # Why are we doing this? In testing we found that bouncing the update signal
        # from the scan_thread through this class meant we could sample about twice
        # as fast as having scan_thread directly emit the qpdUpdate() signal. It is
        # not that clear why this should be the case. Perhaps signals are not buffered
        # so scan_thread was having to wait for the focus lock control / GUI to
        # process the signal before it could start on the next sample?
        #
        self.qpdUpdate.emit(qpd_dict)

    def getMinimumInc(self):
        #
        # The minimum step size of AOI adjustments for these cameras is 2 pixels.
        #
        return 2

    def toggleBlurredImage(self):
        # Switch the display between the unblurred and the blurred fit image.
        self.camera.setDisplayBlurredImage(not self.camera.display_blurred_image)

    def getOffsetMetric(self):
        # Includes the spot choice (e.g. lower_corners_left) so calibrations
        # are recorded with, and checked against, the spots actually used.
        return self.camera.offset_metric_name
        
    def getOffset(self):
        #
        # lockControl.LockControl will call this each time the qpdUpdate signal
        # is emitted, but we only want the thread to get started once.
        #
        if not self.scan_thread.isRunning():
            self.scan_thread.startScan()

    def saveBackgroundImage(self, filename, frame):
        self.camera.saveBackgroundImage(filename, frame)
            
    def wait(self):
        super().wait()
        self.scan_thread.stopScan()


class UC480ScanThread(QtCore.QThread):
    """
    Handles periodic polling of the camera to determine the current offset. 
    In testing this approach appeared more performant than starting a new
    QRunnable for each scan.
    """
    def __init__(self,
                 camera = None,
                 device_mutex = None,
                 qpd_update_signal = None,
                 reps = None,
                 units_to_microns = None,
                 **kwds):
        super().__init__(**kwds)
        self.camera = camera
        self.device_mutex = device_mutex
        self.qpd_update_signal = qpd_update_signal
        self.reps = reps
        self.sample_number = 0
        self.running = False
        self.units_to_microns = units_to_microns
    
    def isRunning(self):
        return self.running
        
    def run(self):
        self.running = True
        while(self.running):
            with QtCore.QMutexLocker(self.device_mutex):
                sample_started_at = time.monotonic()
                power, offset, is_good, has_new_frame, two_spot_offset = self.camera.qpdScan(
                    reps=self.reps, include_fit_details=True)
                fit_finished = time.monotonic()
                if has_new_frame:
                    self.sample_number += 1
                # An average of multiple exposures has no single SDK frame ID.
                sensor = self.camera.cam if has_new_frame and self.reps == 1 else None
                timing = {"ir_sample": self.sample_number if has_new_frame else None,
                          "ir_frame": getattr(sensor, "frame_count", None),
                          "ir_timestamp_ns": getattr(sensor, "frame_time_ns", None),
                          "ir_received_at": getattr(sensor, "received_at", None),
                          "ir_fit_finished": fit_finished,
                          "ir_exposure_us": getattr(self.camera.cam, "exposure_set_us", None)}
                [image, x_off1, y_off1, x_off2, y_off2, sigma] = self.camera.getImage()
                image_is_blurred = self.camera.displayImageIsBlurred()
                blurred_max = self.camera.getFitImageMax() if image_is_blurred else None
                background_frame = self.camera.getBackgroundFrame()
            self.qpd_update_signal.emit({**timing,
                                         "is_good" : is_good, # This is the flag for good fit values.
                                         "sample_started_at" : sample_started_at,
                                         "has_new_frame" : has_new_frame,
                                         "two_spot_offset" : (None if two_spot_offset is None
                                                              else two_spot_offset * self.units_to_microns),
                                         "image" : image,
                                         "image_is_blurred" : image_is_blurred,
                                         "blurred_max" : blurred_max,
                                         "background_frame" : background_frame,
                                         "offset" : offset * self.units_to_microns,
                                         "sigma" : sigma,
                                         "sum" : power,
                                         "x_off1" : x_off1,
                                         "y_off1" : y_off1,
                                         "x_off2" : x_off2,
                                         "y_off2" : y_off2})

    def startScan(self):
        self.start(QtCore.QThread.NormalPriority)

    def stopScan(self):
        self.running = False
        self.wait()
            

class UC480Camera(hardwareModule.HardwareModule):
    """
    HAL module that interfaces with a Thorlabs UC480 camera.
    """
    def __init__(self, module_params = None, qt_settings = None, **kwds):
        super().__init__(**kwds)
        self.camera = None
        self.camera_functionality = None

        configuration = module_params.get("configuration")
        #uc480Camera.loadDLL(configuration.get("uc480_dll"))

        # Use the storm-analysis project for finding and image correlation for
        # fitting. This is hopefully less sensitive to the fringes than a
        # Gaussian fitting approach.
        #
        if (configuration.get("use_correlation", False)):
            print("> using correlation for fitting.")
            self.camera = uc480Camera.CameraQPDCorrFit(allow_single_fits = configuration.get("allow_single_fits", False),
                                                       background = configuration.get("background"),
                                                       camera_id = configuration.get("camera_id"),
                                                       display_blurred_image = configuration.get("display_blurred_image", True),
                                                       fit_edge_margin = configuration.get("fit_edge_margin", 2.0),
                                                       fit_subsample = configuration.get("fit_subsample", 5),
                                                       gaussian_blur_size = configuration.get("gaussian_blur_size", 151),
                                                       ini_file = configuration.get("ini_file"),
                                                       offset_file = configuration.get("offset_file"),
                                                       pixel_clock = configuration.get("pixel_clock", 30),
                                                       sigma = configuration.get("sigma"),
                                                       transpose = configuration.get("transpose", False),
                                                       offset_metric = configuration.get("offset_metric", "horizontal"),
                                                       offset_spots = configuration.get("offset_spots", "both"),
                                                       spots_per_side = configuration.get("spots_per_side", 2),
                                                       spot_brightness_ratio = configuration.get("spot_brightness_ratio", 1.5),
                                                       x_width = configuration.get("x_width"),
                                                       y_width = configuration.get("y_width"))
            
        # Use the storm-analysis project for fitting. This is hopefully both faster
        # and more accurate than the Numpy/Scipy fitter.
        #
        elif (configuration.get("use_storm_analysis", False)):
            print("> using storm-analysis for fitting.")
            self.camera = uc480Camera.CameraQPDSAFit(allow_single_fits = configuration.get("allow_single_fits", False),
                                                     background = configuration.get("background"),
                                                     camera_id = configuration.get("camera_id"),
                                                     display_blurred_image = configuration.get("display_blurred_image", True),
                                                     fit_edge_margin = configuration.get("fit_edge_margin", 2.0),
                                                     fit_subsample = configuration.get("fit_subsample", 5),
                                                     gaussian_blur_size = configuration.get("gaussian_blur_size", 151),
                                                     ini_file = configuration.get("ini_file"),
                                                     offset_file = configuration.get("offset_file"),
                                                     pixel_clock = configuration.get("pixel_clock", 30),
                                                     sigma = configuration.get("sigma"),
                                                     transpose = configuration.get("transpose", False),
                                                     offset_metric = configuration.get("offset_metric", "horizontal"),
                                                     offset_spots = configuration.get("offset_spots", "both"),
                                                     spots_per_side = configuration.get("spots_per_side", 2),
                                                     spot_brightness_ratio = configuration.get("spot_brightness_ratio", 1.5),
                                                     x_width = configuration.get("x_width"),
                                                     y_width = configuration.get("y_width"))

        # Use the Numpy/Scipy fitter.
        else:
            print("> using numpy/scipy for fitting.")
            self.camera = uc480Camera.CameraQPDScipyFit(allow_single_fits = configuration.get("allow_single_fits", False),
                                                        background = configuration.get("background"),
                                                        camera_id = configuration.get("camera_id"),
                                                        display_blurred_image = configuration.get("display_blurred_image", True),
                                                        fit_edge_margin = configuration.get("fit_edge_margin", 2.0),
                                                        fit_subsample = configuration.get("fit_subsample", 5),
                                                        gaussian_blur_size = configuration.get("gaussian_blur_size", 151),
                                                        ini_file = configuration.get("ini_file"),
                                                        offset_file = configuration.get("offset_file"),
                                                        pixel_clock = configuration.get("pixel_clock", 30),
                                                        sigma = configuration.get("sigma"),
                                                        transpose = configuration.get("transpose", False),
                                                        offset_metric = configuration.get("offset_metric", "horizontal"),
                                                        offset_spots = configuration.get("offset_spots", "both"),
                                                        spots_per_side = configuration.get("spots_per_side", 2),
                                                        spot_brightness_ratio = configuration.get("spot_brightness_ratio", 1.5),
                                                        x_width = configuration.get("x_width"),
                                                        y_width = configuration.get("y_width"))
            
        background_image = configuration.get("background_image", "").strip()
        if background_image:
            try:
                self.camera.loadBackgroundImage(background_image)
            except (OSError, TypeError, ValueError) as error:
                hdebug.logText(f"Could not load IR focus-lock background {background_image}. {error}",
                               to_console=True)

        self.camera_functionality = UC480QPDCameraFunctionality(camera = self.camera,
                                                                device_mutex = QtCore.QMutex(),
                                                                parameters = configuration.get("parameters"),
                                                                reps = configuration.get("reps", 1),
                                                                units_to_microns = configuration.get("units_to_microns"))

    def cleanUp(self, qt_settings):
        self.camera_functionality.wait()
        self.camera.shutDown()

    def getFunctionality(self, message):
        if (message.getData()["name"] == self.module_name):
            message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                              data = {"functionality" : self.camera_functionality}))

    def processMessage(self, message):
        
        if message.isType("get functionality"):
            self.getFunctionality(message)            
