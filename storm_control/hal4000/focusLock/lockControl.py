#!/usr/bin/env python
"""
This class handles focus lock control, i.e. updating the
position if the focus lock is locked, etc.

Hazen 04/17
"""

import collections
import math
import time

from PyQt5 import QtCore
import tifffile

import storm_control.hal4000.halLib.halMessage as halMessage
from storm_control.sc_library import acquisitionTiming
from storm_control.hal4000.focusLock.imageFocus import FocusMetric
from storm_control.hal4000.focusLock.predictiveMode import PredictiveZImageLockMode, PredictiveZLockMode


class OffsetColumns:
    """Extra numeric fields for a saved movie. No hardware queries."""
    headers = ("main-ms", "ir-sample", "ir-new", "ir-frame", "ir-time-ns",
               "ir-received-ms", "ir-age-ms", "ir-process-ms", "ir-exposure-us",
               "scan-send-ms", "scan-ack-ms", "scan-vz-um-s", "target-offset")

    def __init__(self):
        self.origin = time.monotonic()
        self.last_sample = None

    def values(self, state, stage, mode, now):
        def relative(t):
            return None if t is None else (t - self.origin) * 1000.0

        sample = state.get("ir_sample")
        received = state.get("ir_received_at")
        finished = state.get("ir_fit_finished")
        fresh = None
        if "ir_sample" in state:
            sample_time = received if received is not None else state.get("sample_started_at")
            fresh = int(sample is not None and sample != self.last_sample and
                        sample_time is not None and self.origin <= sample_time <= now)
            if sample is not None:
                self.last_sample = sample

        # Tiger motor Z increases during the scan. HAL displays the opposite sign.
        scan = getattr(stage, "encoder_scan", None)
        sent = getattr(scan, "scan_sent_at", None)
        ack = speed = None
        if sent is not None and self.origin <= sent <= now:
            ack = scan.scan_ack_at
            if ack is not None and ack > now:
                ack = None
            speed = -1000.0 * scan.settings.speed_mm_per_s
        else:
            sent = None
        fields = (relative(now), sample, fresh, state.get("ir_frame"),
                  state.get("ir_timestamp_ns"), relative(received),
                  (now - received) * 1000.0 if received is not None else None,
                  (finished - received) * 1000.0 if None not in (finished, received) else None,
                  state.get("ir_exposure_us"), relative(sent), relative(ack), speed,
                  getattr(mode, "lm_target", None))
        return " ".join("nan" if value is None else
                        ("{:.6f}".format(value) if isinstance(value, float) else str(value))
                        for value in fields)


class LockControl(QtCore.QObject):
    controlMessage = QtCore.pyqtSignal(object)

    def __init__(self, configuration = None, **kwds):
        super().__init__(**kwds)
        self.current_state = None
        self.lock_mode = None
        self.offset_fp = None
        self.focus_camera = None
        self.focus_metric = None
        self.offset_rows = collections.deque()
        self.qpd_functionality = None
        self.timing_functionality = None
        self.working = False
        self.filming = False
        self.z_stage_functionality = None

        # These are used for diagnostics.
        self.diagnostics_mode = configuration.get("diagnostics_mode", False)
        self.tiff_counter = None
        self.tiff_fp = None
        
        # Qt timer for checking focus lock
        self.check_focus_timer = QtCore.QTimer()
        self.check_focus_timer.setSingleShot(True)
        self.check_focus_timer.timeout.connect(self.handleCheckFocusLock)
        
    def getLockModeName(self):
        return self.lock_mode.getName()
    
    def getLockTarget(self):
        return self.lock_mode.getLockTarget()

    def getQPDOffset(self):
        """
        The current focus lock (IR / QPD) offset in microns, or None if
        there is no valid reading. This is the value shown as the offset
        in the focus lock display and has the same units as the lock target.
        """
        if self.lock_mode is None:
            return None
        qpd_state = self.lock_mode.getQPDState()
        if qpd_state is None or not qpd_state.get("is_good"):
            return None
        try:
            offset = float(qpd_state.get("offset"))
        except (TypeError, ValueError):
            return None
        return offset if math.isfinite(offset) else None

    def getQPDSumSignal(self):
        qpd_state = self.lock_mode.getQPDState()
        return 0.0 if qpd_state is None else qpd_state["sum"]

    def handleCheckFocusLock(self):
        """
        This handles the 'Check Focus Lock' TCP message.
        """

        state = self.current_state
        if state is None:
            return

        good_lock = self.isGoodLock()
        if acquisitionTiming.enabled():
            stage = self.z_stage_functionality
            acquisitionTiming.event(
                "focus check poll", remaining=state["num_checks"], good_lock=good_lock,
                recovering=bool(state.get("confirming_recovery")),
                pending_z=getattr(stage, "focus_move_pending", None),
                encoder_active=getattr(stage, "encoder_scan_active", None),
                feedback_move_active=getattr(stage, "feedback_move_active", None),
                **acquisitionTiming.tcp_fields(state["tcp_message"]))
        if good_lock:
            self.handleDone(True)
            return

        state["num_checks"] -= 1
        if state["num_checks"] > 0:
            self.check_focus_timer.start(100)
            return

        if state.get("confirming_recovery"):
            self.handleDone(False, "The IR spots were found, but the focus lock did not settle.")
            return

        tcp_message = state["tcp_message"]
        if tcp_message.getData("focus_scan"):
            scan_params = {"scan_range": tcp_message.getData("scan_range")}
            for name in ("z_center", "scan_step"):
                if tcp_message.getData(name) is not None:
                    scan_params[name] = tcp_message.getData(name)
            state["timing_scan"] = acquisitionTiming.begin(
                "focus recovery scan", **acquisitionTiming.tcp_fields(tcp_message))
            if self.lock_mode.startFocusScan(scan_params, self.handleFocusScanFinished):
                return
            acquisitionTiming.end(state.pop("timing_scan", None), started_scan=False)
        self.handleDone(False)

    def handleFocusScanFinished(self, error):
        state = self.current_state
        if state is None:
            return
        acquisitionTiming.end(state.pop("timing_scan", None), success=error is None)
        if error is not None:
            self.handleDone(False, error)
            return

        # Finding a pair of spots only puts the calibrated lock back in range.
        # Give it the usual confirmation window to reach the original target.
        state["confirming_recovery"] = True
        state["num_checks"] = state["tcp_message"].getData("num_focus_checks") + 1
        self.handleCheckFocusLock()

    def handleDone(self, success, error=None):
        """
        Called by the lock mode when a behavior finishes.

        Note: self.current_state will only not be None if we are handling 
              a HAL TCP message.
        """
        state = self.current_state
        if state is not None:
            self.current_state = None
            self.check_focus_timer.stop()

            # Add the TCP message response.
            tcp_message = state["tcp_message"]
            
            if tcp_message.isType("Check Focus Lock"):
                tcp_message.addResponse("focus_status", success)
                if error is not None:
                    tcp_message.setError(True, error)

            elif tcp_message.isType("Find Sum"):
                tcp_message.addResponse("focus_status", success)
                if success:
                    tcp_message.addResponse("found_sum", self.lock_mode.getFindSumMaxSum())
                
            else:
                raise Exception("No response handling for " + tcp_message.getType())

            # Relock if we were locked.
            if error is None and state["locked"] and not self.lock_mode.amLocked():
                self.startLock(lock_target = state["lock_target"])

            # This lets HAL know we have handled this message.
            acquisitionTiming.end(state.pop("timing_scan", None), success=False)
            acquisitionTiming.end(state.pop("timing_check", None), success=success,
                                  focus_error=error is not None)
            state["message"].decRefCount()

    def cancelFocusCheck(self):
        if self.current_state is None or self.lock_mode.cancelFocusScan():
            return
        if self.check_focus_timer.isActive():
            self.handleDone(False, "The focus check was cancelled.")

    def handleJump(self, delta_z):
        self.lock_mode.handleJump(delta_z)

    def handleLockStarted(self, on):
        """
        Called when the user clicks the lock button on the GUI.
        """
        if on:
            self.startLock()
        else:
            if self.current_state is not None:
                self.current_state["locked"] = False
            self.stopLock()
            self.cancelFocusCheck()
        
    def handleLockTarget(self, new_target):
        self.lock_mode.setLockTarget(new_target)

    def handleModeChanged(self, new_mode):
        """
        new_mode is a focusLock.LockMode object (listed in the mode combo box).

        Note: The only way to activate the 'locked' behavior is with the GUI.
              When you change lock modes the GUI will turn off the 'locked'
              behavior.
        """
        if self.lock_mode is not None:
            self.lock_mode.done.disconnect(self.handleDone)

        self.z_stage_functionality.predictive_mode = (
            new_mode if isinstance(new_mode, PredictiveZLockMode) else None)
        self.lock_mode = new_mode
        if isinstance(new_mode, PredictiveZImageLockMode):
            new_mode.focus_camera = self.focus_camera
        self.lock_mode.done.connect(self.handleDone)

        # FIXME: We only need to do this once, maybe not that big a deal.
        self.lock_mode.setZStageFunctionality(self.z_stage_functionality)

        self.z_stage_functionality.recenter()

    def handleNewFrame(self, frame):
        if self.offset_fp is not None:
            now = time.monotonic()
            frame_number = frame.frame_number + 1
            pos_dict = self.lock_mode.getQPDState()
            if pos_dict is None:
                pos_dict = {"is_good": False, "offset": float("nan"), "sum": 0.0}
            is_good = int(pos_dict["is_good"])
            offset = pos_dict["offset"]
            power = pos_dict["sum"]
            stage_z = self.z_stage_functionality.getCurrentPosition()

            # Preserve the original prefix, including the optional TIFF counter.
            row = "{:d} {:.6f} {:.6f} {:.6f} {:d}".format(
                frame_number, offset, power, stage_z, is_good)
            if self.tiff_counter is not None:
                row += " {:d}".format(self.tiff_counter)
            extra = self.offset_columns.values(pos_dict, self.z_stage_functionality,
                                               self.lock_mode, now)
            self.offset_rows.append((frame.frame_number, row + " " + extra))
            self.writeOffsetRows()
        self.lock_mode.handleNewFrame(frame)

    def writeOffsetRows(self, final=False):
        """
        Write the waiting .off rows in order. With an image focus metric a row
        waits until the focus camera's matching frame has been scored.
        """
        metric = self.focus_metric
        while self.offset_rows:
            frame_number, row = self.offset_rows[0]
            if metric is not None:
                if not final and not metric.ready(frame_number):
                    return
                row += " {:.6f}".format(metric.value(frame_number))
            self.offset_fp.write(row + "\n")
            self.offset_rows.popleft()

    def handleQPDUpdate(self, qpd_dict):
        """
        Basically this is where all the action happens. The current
        mode tells us to move (or not) based on the current QPD signal, 
        then we poll the QPD again by calling the getOffset() method.

        Note: Some QPDs are configured so that after the first call to 
              getOffset() they will continuously emit the qpdUpdate() 
              signal. We always call getOffset() again anyway, but if 
              this was changed there is no guarantee that we'd stop
              getting this signal from the QPD.
        """
        # Even if the current QPD reading is bad the mode needs to know, so
        # just pass the QPD reading through here.
        #
        # Reasons:
        #
        # 1. If the QPD is always bad then the mode will have LockMode.qpd_state
        #    as 'None' and this will be a problem when we query for state
        #    at the end of a film.
        #
        # 2. If the QPD reading goes bad the mode will keep a stale value
        #    of the QPD state.
        #
        # FIXME: If we have a qpd_functionality and a z_stage_functionality but
        #        are missing some other functionality then self.lock_mode could
        #        be None. Not sure whether it is best to just fail here as we do
        #        now or whether we should check for this.
        #
        self.lock_mode.handleQPDUpdate(qpd_dict)

        # Save image if we have a valid tiff counter.
        #
        # There is some kind of race condition here as checking self.tiff_fp
        # will sometimes fail. Not sure if checking self.tiff_counter will
        # always work.
        if self.tiff_counter is not None:
            self.tiff_counter += 1
            self.tiff_fp.save(self.lock_mode.getQPDState()["image"])
            
        # Poll QPD again.
        self.qpd_functionality.getOffset()

    def handleLockTargetRequested(self, target):
        """
        Set the lock target requested with a stage move. The stage emits
        this while the lock is suspended for that move, so the lock will
        re-engage on the new target.
        """
        if self.lock_mode is not None:
            self.lock_mode.setLockTarget(target)

    def predictiveGuard(self, tcp=True):
        mode = self.lock_mode
        if isinstance(mode, PredictiveZLockMode):
            if mode.message is not None:
                return "Predictive Z preparation still running."
            if tcp and not mode.isGoodLock():
                return "Predictive Z has no fresh, verified position. Repeat the Dave move."
        return None

    def handleTCPMessage(self, message):
        """
        Handles TCP messages from tcpControl.TCPControl.
        """
        if not self.working:
            return False

        if not self.lock_mode.canHandleTCPMessages():
            return False
        
        tcp_message = message.getData()["tcp message"]
        if tcp_message.isType("Check Focus Lock"):
            if isinstance(self.lock_mode, PredictiveZLockMode) and not tcp_message.isTest():
                # No conventional search or correction on a passive field.
                error = self.predictiveGuard()
                tcp_message.addResponse("focus_status", error is None)
                if error:
                    tcp_message.setError(True, error)
                return True
            if tcp_message.isTest():
                tcp_message.addResponse("duration", 2)
                
            else:
                # Record current state.
                if self.current_state is not None:
                    tcp_message.setError(True, "A focus check is already in progress.")
                    return True
                self.current_state = {"locked" : self.lock_mode.amLocked(),
                                      "lock_target" : self.lock_mode.getLockTarget(),
                                      "num_checks" : tcp_message.getData("num_focus_checks") + 1,
                                      "message" : message,
                                      "tcp_message" : tcp_message}

                if acquisitionTiming.enabled():
                    self.current_state["timing_check"] = acquisitionTiming.begin(
                        "focus confirmation", mode=self.getLockModeName(),
                        **acquisitionTiming.tcp_fields(tcp_message))
                # The first check can complete synchronously.
                message.incRefCount()
                self.handleCheckFocusLock()

            return True

        elif tcp_message.isType("Find Sum"):
            if tcp_message.isTest():
                tcp_message.addResponse("duration", 10)
                
            else:

                # Check if we already have enough sum signal.
                if (self.getQPDSumSignal() > tcp_message.getData("min_sum")):
                    tcp_message.addResponse("focus_status", True)
                    tcp_message.addResponse("found_sum", self.getQPDSumSignal())

                elif not self.lock_mode.canScanForFocus():
                    tcp_message.addResponse("focus_status", False)

                # If the mode supports it, look for sufficient signal.
                else:
                     
                    # Record current state.
                    assert (self.current_state == None)
                    self.current_state = {"locked" : self.lock_mode.amLocked(),
                                          "lock_target" : self.lock_mode.getLockTarget(),
                                          "message" : message,
                                          "tcp_message" : tcp_message}
                
                    # Start find sum mode.
                    self.startLockBehavior("find_sum",
                                           {"requested_sum" : tcp_message.getData("min_sum")})
                
                    # Increment the message reference count so that HAL
                    # knows that it has not been fully processed.
                    message.incRefCount()

            return True

        elif tcp_message.isType("Set Lock Target"):
            if not tcp_message.isTest():
                self.lock_mode.setLockTarget(tcp_message.getData("lock_target"))
            return True
        
        return False
    
    def isGoodLock(self):
        """
        This is whether or not the focus lock mode has a 'good' 
        lock, not just whether or not it is on.
        """
        return self.lock_mode.isGoodLock()
        
    def setFunctionality(self, name, functionality):
        if (name == "qpd"):
            self.qpd_functionality = functionality
            self.qpd_functionality.qpdUpdate.connect(self.handleQPDUpdate)
        elif (name == "z_stage"):
            self.z_stage_functionality = functionality
            # The motorized Tiger Z stage can ask for a new lock target as
            # part of a Dave Move Stage (the per-position focus offset).
            if hasattr(functionality, "lockTargetRequested"):
                functionality.lockTargetRequested.connect(self.handleLockTargetRequested)
        elif (name == "focus_camera"):
            self.focus_camera = functionality
            if isinstance(self.lock_mode, PredictiveZImageLockMode):
                self.lock_mode.focus_camera = functionality

    def setTimingFunctionality(self, functionality):
        if self.working:
            self.timing_functionality = functionality.getCameraFunctionality()
            self.timing_functionality.newFrame.connect(self.handleNewFrame)

    def start(self):
        if (self.qpd_functionality is not None) and (self.z_stage_functionality is not None):
            self.working = True
            # Start polling the QPD.
            self.qpd_functionality.getOffset()
        
    def setFilmLockout(self, locked_out, message=None):
        self.filming = locked_out
        if locked_out and hasattr(self.lock_mode, "cancelCalibration"):
            mode = self.lock_mode
            if message is not None and mode.isCalibrating():
                # Keep the film lockout message pending until the current Z
                # worker has returned and released the stage. Film sends a
                # synchronous start-film message, so encoder preparation
                # cannot begin during a calibration move.
                message.incRefCount()

                def calibrationFinished(_message, _is_error):
                    mode.calibrationFinished.disconnect(calibrationFinished)
                    message.decRefCount()

                mode.calibrationFinished.connect(calibrationFinished)
            mode.cancelCalibration(notify=False)

    def startCalibration(self, filename):
        if not hasattr(self.lock_mode, "startCalibration"):
            return
        if not self.working or self.filming or self.current_state is not None:
            self.lock_mode.calibrationFinished.emit(
                "Wait until the focus-lock hardware is ready and the acquisition or focus check has finished.",
                True)
            return
        self.lock_mode.startCalibration(filename)

    @acquisitionTiming.timed("focus lock startFilm")
    def startFilm(self, film_settings):
        self.setFilmLockout(True)
        # Open file to save the lock status at each frame.
        if self.working:
            if film_settings.isSaved():

                # Only save images when in diagnostics mode and only for a QPDCameraFunctionality.
                if self.diagnostics_mode and (self.qpd_functionality.getType() == "camera"):
                    self.tiff_counter = 0
                    self.tiff_fp = tifffile.TiffWriter(film_settings.getBasename() + "_qpd.tif",
                                                       bigtiff = True)
                self.offset_file = film_settings.getBasename() + ".off"
                self.offset_fp = open(self.offset_file, "w")
                #self.offset_fp = open(film_settings.getBasename() + ".off", "w")

                headers = ["frame", "offset", "power", "stage-z", "good-offset"]
                if self.tiff_fp is not None:
                    headers.append("tif-counter")

                self.offset_columns = OffsetColumns()
                headers.extend(self.offset_columns.headers)
                self.offset_rows.clear()
                if isinstance(self.lock_mode, PredictiveZImageLockMode) and self.focus_camera is not None:
                    headers.append("focus-std")
                    self.focus_metric = FocusMetric(self.focus_camera, self.lock_mode.image_cfg)
                    self.lock_mode.focus_metric = self.focus_metric
                self.offset_fp.write(" ".join(headers) + "\n")

            # Check for a waveform from a hardware timed lock mode that uses the DAQ.
            waveform = self.lock_mode.getWaveform()
            if waveform is not None:
                self.controlMessage.emit(halMessage.HalMessage(m_type = "daq waveforms",
                                                               data = {"waveforms" : [waveform]}))
                
            if isinstance(self.lock_mode, PredictiveZLockMode):
                self.lock_mode.beginMovie(film_settings)
            self.lock_mode.startFilm()
        
    def startLock(self, lock_target = None):
        if self.working:
            self.lock_mode.startLock(lock_target)

    def startLockBehavior(self, sub_mode_name, sub_mode_params):
        """
        Not sure if this is the best name, but all the modes have a 'normal'
        functionality as well as the possibility to perform things like a
        scan for sum signal. Which of these is active can be specified by 
        calling this function.
        """
        if self.working:
            self.lock_mode.startLockBehavior(sub_mode_name, sub_mode_params)

    @acquisitionTiming.timed("focus lock stopFilm")
    def stopFilm(self):
        self.filming = False
        if self.working:
            if self.offset_fp is not None:
                # All writers have stopped, so every saved camera frame arrived.
                if self.focus_metric is not None:
                    self.focus_metric.finish()
                self.writeOffsetRows(final=True)
                self.focus_metric = None
                self.offset_fp.close()
                self.offset_fp = None
                
                if False: ### This patch has been removed now
                    ### test if stage failed BBEdit
                    import numpy as np
                    def read_ir_power(fl,nfrm=10):
                        fl_ = fl.replace('.zarr','.off')
                        sig = np.array([ln[:-1].split(' ') for ln in open(fl_,'r')][1:],dtype=float)[:,2]
                        return np.all(np.abs(np.diff(sig))[-nfrm:]==0)
                    frame_stuck = read_ir_power(self.offset_file,nfrm=10)
                    lines = [ln for ln in open(self.offset_file, "r") if len(ln)>1]
                    last_stage = float(lines[-1].split(' ')[-2])
                    fl_Stage = r'C:\Data\errorStage.txt'
                    if (last_stage<20) or frame_stuck:
                        ###stage failed flag as error for dave to repeat the imaging
                        print("BadStage")
                        fid = open(fl_Stage,'w')
                        fid.write('True')
                        fid.close()
                    else:
                        print("GoodStage")
                        fid = open(fl_Stage,'w')
                        fid.write('False')
                        fid.close()
                    
                
            if self.tiff_fp is not None:
                self.tiff_counter = None
                self.tiff_fp.close()
                self.tiff_fp = None
                
            self.lock_mode.stopFilm()
        if self.timing_functionality is not None:
            self.timing_functionality.newFrame.disconnect(self.handleNewFrame)
        
        self.timing_functionality = None

    def stopLock(self):
        if self.working:
            self.lock_mode.stopLock()
