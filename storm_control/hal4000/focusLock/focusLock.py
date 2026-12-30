#!/usr/bin/env python
"""
(single) focus lock.

Hazen 04/17
"""
import importlib

from PyQt5 import QtCore, QtWidgets

import storm_control.sc_library.parameters as params

import storm_control.hal4000.halLib.halDialog as halDialog
import storm_control.hal4000.halLib.halMessage as halMessage
import storm_control.hal4000.halLib.halMessageBox as halMessageBox
import storm_control.hal4000.halLib.halModule as halModule

import storm_control.hal4000.focusLock.lockControl as lockControl
import storm_control.hal4000.focusLock.lockDisplay as lockDisplay
import storm_control.hal4000.focusLock.lockModes as lockModes
from storm_control.hal4000.focusLock.predictiveMode import PredictiveZImageLockMode, PredictiveZLockMode

# UI.
import storm_control.hal4000.qtdesigner.focuslock_ui as focuslockUi


class FocusLockView(halDialog.HalDialog):
    """
    Manages the focus lock GUI.

    Changes to the lock mode state are expected to go through the
    LockControl class, rather than being done by directly working
    with the lock mode.
    """
    jump = QtCore.pyqtSignal(float)
    lockStarted = QtCore.pyqtSignal(bool)
    calibrationStarted = QtCore.pyqtSignal(str)
    lockTarget = QtCore.pyqtSignal(float)
    modeChanged = QtCore.pyqtSignal(object)

    def __init__(self, configuration = None, **kwds):
        super().__init__(**kwds)
        self.current_mode = None
        self.modes = []
        self.parameters = params.StormXMLObject()
        self.qpd_minimum_sum = None

        self.ui = focuslockUi.Ui_Dialog()
        self.ui.setupUi(self)

        # Add parameters
        self.parameters.add(params.ParameterFloat(description = "Z stage jump size",
                                                  name = "jump_size",
                                                  value = 0.1))
        
        # Set up lock display.
        self.lock_display = lockDisplay.LockDisplay(configuration = configuration,
                                                    jump_signal = self.jump,
                                                    parent = self)
        layout = QtWidgets.QGridLayout(self.ui.lockDisplayWidget)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.lock_display)

        # Configure modes.
        lockModes.FindSumMixin.addParameters(self.parameters)
        lockModes.LockedMixin.addParameters(self.parameters)
        lockModes.ScanMixin.addParameters(self.parameters)
        for mode_class_name in configuration.get("lock_modes").split(","):
            name = mode_class_name.strip()
            a_class = {"PredictiveZLockMode": PredictiveZLockMode,
                       "PredictiveZImageLockMode": PredictiveZImageLockMode}.get(name)
            if a_class is None:
                a_class = getattr(lockModes, name)
            a_object = a_class(parameters = self.parameters,
                               parent = self)
            self.ui.modeComboBox.addItem(a_object.getName())
            self.modes.append(a_object)
            if isinstance(a_object, lockModes.MotorizedZCalibrationMode):
                a_object.calibrationFinished.connect(self.handleCalibrationFinished)

        # Set parameters values based on the config file parameters.
        c_params = configuration.get("parameters")
        if c_params.has("calibration_scan"):
            lockModes.MotorizedZCalibrationMode.addParameters(self.parameters)
        for attr in params.difference(c_params, self.parameters):
            self.parameters.setv(attr, c_params.get(attr))
        self.newParameters(self.parameters)

        # Connect signals.
        self.ui.jumpNButton.clicked.connect(self.handleJumpNButton)
        self.ui.jumpPButton.clicked.connect(self.handleJumpPButton)
        self.ui.lockButton.clicked.connect(self.handleLockButton)
        self.ui.lockTargetSpinBox.valueChanged.connect(self.handleLockTarget)
        self.ui.modeComboBox.currentIndexChanged.connect(self.handleModeComboBox)

        self.setEnabled(False)

    def amLocked(self):
        return self.ui.lockButton.isChecked()
    
    def getParameters(self):
        return self.parameters

    def handleJumpNButton(self):
        self.jump.emit(-self.ui.jumpSpinBox.value())

    def handleJumpPButton(self):
        self.jump.emit(self.ui.jumpSpinBox.value())

    def handleLockButton(self):
        if isinstance(self.current_mode, lockModes.MotorizedZCalibrationMode):
            if self.amLocked():
                filename = self.chooseCalibrationFilename()
                if not filename:
                    self.ui.lockButton.setChecked(False)
                    self.updateLockButton()
                    return
                self.setCalibrationControls(True)
                self.ui.lockButton.setText("Stop Calibration")
                self.calibrationStarted.emit(filename)
            else:
                self.ui.lockButton.setText("Stopping...")
                self.ui.lockButton.setEnabled(False)
                self.lockStarted.emit(False)
            return

        # This is called after the button's state has changed.
        if self.amLocked():
            self.ui.lockButton.setText("Unlock")
            self.lockStarted.emit(True)
        else:
            self.ui.lockButton.setText("Lock")
            self.lockStarted.emit(False)

    def chooseCalibrationFilename(self):
        dialog = QtWidgets.QFileDialog(self, "Save Z Focus Calibration", "", "CSV files (*.csv)")
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptSave)
        dialog.setDefaultSuffix("csv")
        dialog.selectFile("focus_calibration.csv")
        filename = dialog.selectedFiles()[0] if dialog.exec_() else ""
        dialog.deleteLater()
        return filename

    def setCalibrationControls(self, active):
        for widget in (self.ui.modeComboBox, self.ui.jumpNButton, self.ui.jumpPButton,
                       self.ui.jumpSpinBox, self.ui.lockTargetSpinBox):
            widget.setEnabled(not active)

    def handleCalibrationFinished(self, message, is_error):
        self.ui.lockButton.setChecked(False)
        self.setCalibrationControls(False)
        self.updateLockButton()
        if message:
            halMessageBox.halMessageBoxInfo(message, is_error=is_error)

    def handleLockTarget(self, new_target):
        # For convenience targets appear in the GUI as nanometers, but
        # the focus lock uses microns.
        self.lockTarget.emit(0.001 * new_target)
            
    def handleModeComboBox(self, index):

        # Clean up previous mode.
        if self.current_mode is not None:
            if (isinstance(self.current_mode, lockModes.MotorizedZCalibrationMode) and
                    self.current_mode.isCalibrating()):
                self.ui.modeComboBox.blockSignals(True)
                self.ui.modeComboBox.setCurrentIndex(self.modes.index(self.current_mode))
                self.ui.modeComboBox.blockSignals(False)
                return

            # This will turn off the lock, if it is on.
            if self.amLocked():
                self.ui.lockButton.click()

            # Disconnect signals.
            self.current_mode.lockTarget.disconnect(self.setLockTargetSpinBox)
            self.current_mode.goodLock.disconnect(self.lock_display.handleGoodLock)

        # Storing the modes in data in the combobox does not seem to work
        # as it looks like copies of the mode get stored, messing up
        # newParameters().
        self.current_mode = self.modes[index]
        if isinstance(self.current_mode, lockModes.CalibratedZLockMode):
            # A calibration scan may just have created or replaced the file
            # at calibrated_z.calibration_points. Reload it on selection.
            self.current_mode.newParameters(self.parameters)
        self.updateLockButton()

        # Connect signals.
        self.current_mode.lockTarget.connect(self.setLockTargetSpinBox)
        self.current_mode.goodLock.connect(self.lock_display.handleGoodLock)

        self.modeChanged.emit(self.current_mode)

    def handleTCPMessage(self, message):
        #
        # Technically you can't change the focus lock mode or locked status
        # via TCP, but this ability is necessary for unit tests..
        #
        tcp_message = message.getData()["tcp message"]
        if tcp_message.isType("Set Focus Lock Mode"):
            if tcp_message.isTest():
                return True

            mode_name = tcp_message.getData("mode_name")
            locked = tcp_message.getData("locked")
            if (isinstance(self.current_mode, lockModes.MotorizedZCalibrationMode) and
                    self.current_mode.isCalibrating()):
                tcp_message.setError(True, "Wait for the Z calibration to finish or stop it first.")
                return True

            for i in range(self.ui.modeComboBox.count()):
                if (mode_name == self.ui.modeComboBox.itemText(i)):
                    if locked and isinstance(self.modes[i], lockModes.MotorizedZCalibrationMode):
                        tcp_message.setError(True, "Start calibration from the Focus Lock window to select a CSV file.")
                        return True
                    self.ui.modeComboBox.setCurrentIndex(i)
                    if locked and not self.amLocked() and self.ui.lockButton.isEnabled():
                        self.ui.lockButton.click()
                    return True

            tcp_message.setError(True, "Requested mode '" + mode_name + "' not found.")
            return True
        
        else:
            return False

    def newParameters(self, parameters):
        for attr in params.difference(parameters, self.parameters):
            self.parameters.setv(attr, parameters.get(attr))
        if self.qpd_minimum_sum is not None:
            for pname in (lockModes.LockedMixin.lm_pname, lockModes.ScanMixin.sm_pname):
                if self.parameters.get(pname + ".minimum_sum") == -1.0:
                    self.parameters.setv(pname + ".minimum_sum", self.qpd_minimum_sum)
        self.lock_display.newParameters(parameters)
        for mode in self.modes:
            mode.newParameters(self.parameters)
        if self.current_mode is not None:
            self.updateLockButton()

    def updateLockButton(self):
        if isinstance(self.current_mode, lockModes.MotorizedZCalibrationMode):
            if self.current_mode.isCalibrating():
                self.ui.lockButton.setText("Stop Calibration" if self.amLocked() else "Stopping...")
                self.ui.lockButton.setEnabled(self.amLocked())
                return
            self.ui.lockButton.setText("Calibrate")
        else:
            self.ui.lockButton.setText("Unlock" if self.amLocked() else "Lock")
        enabled = self.current_mode.shouldEnableLockButton()
        if not enabled and self.amLocked():
            self.ui.lockButton.click()
        self.ui.lockButton.setEnabled(enabled)
        self.ui.lockButton.setToolTip(self.current_mode.getLockButtonToolTip())

    def setFunctionality(self, name, functionality):
        #
        # If this is the QPD and 'minimum_sum' (to be considered locked) was
        # not specified in the config file then use the QPDs 'sum_warning_low'
        # parameter as the minimum sum.
        #
        if (name == "qpd"):
            self.qpd_minimum_sum = functionality.getParameter("sum_warning_low")
            get_metric = getattr(functionality, "getOffsetMetric", None)
            metric = get_metric() if get_metric is not None else "horizontal"
            for mode in self.modes:
                if isinstance(mode, (lockModes.CalibratedZLockMode, lockModes.MotorizedZCalibrationMode)):
                    mode.qpd_offset_metric = metric

        self.lock_display.setFunctionality(name, functionality)

        # Enable UI if we have everything we need to work. Also call newParameters()
        # so that the 'minimum_sum' is set.
        if self.lock_display.haveAllFunctionalities():
            self.setEnabled(True)
            self.newParameters(self.parameters)

    def setLockTargetSpinBox(self, new_value):
        self.ui.lockTargetSpinBox.valueChanged.disconnect(self.handleLockTarget)
        self.ui.lockTargetSpinBox.setValue(int(1000.0 * new_value))
        self.ui.lockTargetSpinBox.valueChanged.connect(self.handleLockTarget)

    def show(self):
        super().show()
        self.setFixedSize(self.width(), self.height())

    def start(self):
        """
        This is called when the module receives the 'start' message. At this point
        all the functionalities should have been found (if available). We create a
        mode combo box event so that the initial LockMode() is sent to LockControl().

        The initial mode is Predictive Z Image, or the first mode without it.
        """
        if self.isEnabled():
            index = next((i for i, mode in enumerate(self.modes)
                          if isinstance(mode, PredictiveZImageLockMode)), 0)
            if (self.ui.modeComboBox.currentIndex() != index):
                self.ui.modeComboBox.setCurrentIndex(index)
            else:
                self.handleModeComboBox(index)

    def startLocked(self):
        """
        Engage Predictive Z Image without a click. Unlike the other modes it
        does not move Z until Dave asks for a position. LockControl must have
        been started. The button is disabled without a valid calibration.
        """
        if (isinstance(self.current_mode, PredictiveZImageLockMode) and
                self.ui.lockButton.isEnabled() and not self.amLocked()):
            self.ui.lockButton.click()

        
class FocusLock(halModule.HalModule):

    def __init__(self, module_params = None, qt_settings = None, **kwds):
        super().__init__(**kwds)
        self.configuration = module_params.get("configuration")

        self.control = lockControl.LockControl(configuration = module_params.get("configuration"))
        self.view = FocusLockView(module_name = self.module_name,
                                  configuration = module_params.get("configuration"))
        self.view.halDialogInit(qt_settings,
                                module_params.get("setup_name") + " focus lock")

        # Connect signals.
        self.control.controlMessage.connect(self.handleControlMessage)
        self.view.jump.connect(self.control.handleJump)
        self.view.lockStarted.connect(self.control.handleLockStarted)
        self.view.calibrationStarted.connect(self.control.startCalibration)
        self.view.lockTarget.connect(self.control.handleLockTarget)
        self.view.modeChanged.connect(self.control.handleModeChanged)

        # This message is usually used by a USB joystick or Bluetooth control to
        # to request that the piezo stage move.
        halMessage.addMessage("lock jump",
                              validator = {"data" : {"delta" : [True, float]},
                                           "resp" : None})
        
    def cleanUp(self, qt_settings):
        if isinstance(self.control.lock_mode, lockModes.MotorizedZCalibrationMode):
            self.control.lock_mode.cancelCalibration(notify=False)
        if isinstance(self.control.lock_mode, PredictiveZLockMode):
            self.control.lock_mode.resetRun()
        self.view.cleanUp(qt_settings)

    def handleControlMessage(self, message):
        self.sendMessage(message)

    def handleResponse(self, message, response):
        if message.isType("get functionality"):
            self.control.setFunctionality(message.getData()["extra data"],
                                          response.getData()["functionality"])
            self.view.setFunctionality(message.getData()["extra data"],
                                       response.getData()["functionality"])
            
    def processMessage(self, message):

        if message.isType("configuration"):
            if message.sourceIs("timing"):
                self.control.setTimingFunctionality(message.getData()["properties"]["functionality"])
            elif message.sourceIs("tcp_control") and not message.getData()["properties"]["connected"]:
                self.control.cancelFocusCheck()
                if isinstance(self.control.lock_mode, PredictiveZLockMode):
                    self.control.lock_mode.resetRun()

        elif message.isType("configure1"):
            self.sendMessage(halMessage.HalMessage(m_type = "add to menu",
                                                   data = {"item name" : "Focus Lock",
                                                           "item data" : "focus lock"}))

            self.sendMessage(halMessage.HalMessage(m_type = "initial parameters",
                                                   data = {"parameters" : self.view.getParameters()}))

            # Tell other modules the names of the various functionalities related to the
            # focus lock.
            self.sendMessage(halMessage.HalMessage(m_type = "configuration",
                                                   data = {"properties" : {"predictive guard": self.control.predictiveGuard,
                                                                           "ir laser functionality name" : self.configuration.get("ir_laser"),
                                                                           "qpd functionality name" : self.configuration.get("qpd"),
                                                                           "z stage functionality name" : self.configuration.get("z_stage")}}))

        elif message.isType("configure2"):
            
            # Get functionalities. Do this here because the modules that provide these functionalities
            # will likely need functionalities from other modules. The IR laser for example might
            # need a functionality from a DAQ module.
            self.sendMessage(halMessage.HalMessage(m_type = "get functionality",
                                                   data = {"name" : self.configuration.get("ir_laser"),
                                                           "extra data" : "ir_laser"}))

            self.sendMessage(halMessage.HalMessage(m_type = "get functionality",
                                                   data = {"name" : self.configuration.get("qpd"),
                                                           "extra data" : "qpd"}))
            
            self.sendMessage(halMessage.HalMessage(m_type = "get functionality",
                                                   data = {"name" : self.configuration.get("z_stage"),
                                                           "extra data" : "z_stage"}))

            # The camera whose images measure focus for Predictive Z Image.
            if self.configuration.has("focus_camera"):
                self.sendMessage(halMessage.HalMessage(m_type = "get functionality",
                                                       data = {"name" : self.configuration.get("focus_camera"),
                                                               "extra data" : "focus_camera"}))

        elif message.isType("film lockout"):
            self.control.setFilmLockout(message.getData()["locked out"], message=message)

        elif message.isType("lock jump"):
            self.control.handleJump(message.getData()["delta"])
            
        elif message.isType("new parameters"):
            p = message.getData()["parameters"]
            message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                              data = {"old parameters" : self.view.getParameters().copy()}))
            self.view.newParameters(p.get(self.module_name))
            message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                              data = {"new parameters" : self.view.getParameters()}))

        elif message.isType("show"):
            if (message.getData()["show"] == "focus lock"):
                self.view.show()

        elif message.isType("start"):
            self.view.start()
            self.control.start()
            self.view.startLocked()
            if message.getData()["show_gui"]:
                self.view.showIfVisible()

        elif message.isType("start film"):
            self.control.startFilm(message.getData()["film settings"])

        elif message.isType("stop film"):
            self.control.stopFilm()
            message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                              data = {"parameters" : self.view.getParameters().copy()}))
            isnone = False
            if self.control is None:
                isnone=True
            elif self.control.lock_mode is None:
                isnone=True
                
            if isnone:
                lock_goodv = True
                lock_modev = 'none'
                lock_sumv = 0
                lock_targetv =0
            else:
                lock_goodv = self.control.isGoodLock()
                lock_modev = self.control.getLockModeName()
                lock_sumv = self.control.getQPDSumSignal()
                lock_targetv = self.control.getLockTarget()
        
            lock_good = params.ParameterSetBoolean(name = "good_lock",
                                                   value = lock_goodv)
            lock_mode = params.ParameterString(name = "lock_mode",
                                               value = lock_modev)
            lock_sum = params.ParameterFloat(name = "lock_sum",
                                                value = lock_sumv)
            lock_target = params.ParameterFloat(name = "lock_target",
                                                value = lock_targetv)
            message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                              data = {"acquisition" : [lock_good,
                                                                                       lock_mode,
                                                                                       lock_sum,
                                                                                       lock_target]}))

            if isinstance(self.control.lock_mode, PredictiveZLockMode):
                warning = self.control.lock_mode.completeMovie(
                    message.getData()["film settings"], message.getData()["number frames"])
                if warning:
                    field = params.ParameterString(name="predictive_warning", value=warning)
                    message.addResponse(halMessage.HalMessageResponse(
                        source=self.module_name, data={"acquisition": [field]}))
                fields = [(params.ParameterSetBoolean if isinstance(value, bool) else
                           params.ParameterInt if isinstance(value, int) else
                           params.ParameterFloat if isinstance(value, float) else
                           params.ParameterString)(name=name, value=value)
                          for name, value in self.control.lock_mode.movie_fields.items()]
                if fields:
                    message.addResponse(halMessage.HalMessageResponse(
                        source=self.module_name, data={"acquisition": fields}))

        elif message.isType("tcp message"):

            # Steve's 'Record current position' asks for the focus lock offset
            # along with the stage position. The stage module answers the
            # XYZ part of the same message.
            tcp_message = message.getData()["tcp message"]
            if (tcp_message.isType("Get Stage Position") and
                    tcp_message.getData("include_focus_offset", False)):
                if not tcp_message.isTest():
                    offset = self.control.getQPDOffset()
                    if offset is None:
                        tcp_message.setError(True,
                                             "The focus lock has no valid IR offset reading. "
                                             "Check that the IR laser is on and the sum signal is good.")
                    else:
                        tcp_message.addResponse("focus_offset", offset)
                message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                                  data = {"handled" : True}))
                return

            # See control handles this message.
            handled = self.control.handleTCPMessage(message)

            # If not, check view.
            if not handled:
                handled = self.view.handleTCPMessage(message)

            # Mark if we handled the message.
            if handled:
                message.addResponse(halMessage.HalMessageResponse(source = self.module_name,
                                                                  data = {"handled" : True}))

