"""Per-preset live preview and startup display, using HAL's emulated cameras."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from PyQt5 import QtCore, QtWidgets

from storm_control.hal4000 import hal4000
from storm_control.hal4000.camera import noneCameraControl
from storm_control.hal4000.film import filmRequest, filmSettings
from storm_control.hal4000.halLib import halMessage, halMessageBox
from storm_control.sc_library import parameters as params


class RecordingCameraControl(noneCameraControl.NoneCameraControl):
    """Real emulated camera; record the relevant worker transitions."""

    calls = []

    def __init__(self, **kwds):
        self.reject_next_update = False
        super().__init__(**kwds)

    def startCamera(self):
        self.calls.append(("start", self.camera_name, self.running))
        super().startCamera()
        self.calls.append(("started", self.camera_name, self.running))

    def stopCamera(self):
        self.calls.append(("stop", self.camera_name, self.running))
        super().stopCamera()
        self.calls.append(("stopped", self.camera_name, self.running))

    def newParameters(self, parameters, initialization=False):
        if not initialization:
            self.calls.append(("configure", self.camera_name, self.running))
            if self.reject_next_update:
                self.reject_next_update = False
                raise ValueError("Simulated rejected camera settings")
        super().newParameters(parameters, initialization=initialization)


class LiveModeParameterTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.old_quit = cls.app.quitOnLastWindowClosed()
        cls.app.setQuitOnLastWindowClosed(False)

    @classmethod
    def tearDownClass(cls):
        cls.app.setQuitOnLastWindowClosed(cls.old_quit)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        RecordingCameraControl.calls = []
        # No physical cameras, controller, laser or output files are used.
        # A rejected setting must not open a modal error dialog in a test.
        dialog = mock.patch.object(halMessageBox, "halMessageBoxInfo")
        self.warning = dialog.start()
        self.addCleanup(dialog.stop)

    def start_hal(self, live_mode=True, default_camera="camera4", ui_type="classic",
                  strict=True):
        config = params.config(str(Path(__file__).parent / "hal" /
                                   "none_classic_dual_config.xml"))
        config.setv("directory", str(self.directory) + "/")
        config.setv("setup_name", "live-mode-simulation")
        config.setv("ui_type", ui_type)
        config.setv("strict", strict)
        modules = config.get("modules")
        keep = {"hal", "film", "settings", "display", "feeds", "timing",
                "camera1", "camera2"}
        for name in list(modules.getAttrs()):
            if name not in keep:
                modules.delete(name)
        modules.addSubSection("camera4", svalue=modules.get("camera2").copy())
        modules.delete("camera2")
        # A mixed master/slave setup exercises the same ordering barriers
        # as the four-camera setup without any motion hardware.
        modules.setv("camera1.camera.master", True)
        modules.setv("camera4.camera.master", False)
        for name in ("camera1", "camera4"):
            modules.setv(name + ".camera.module_name", __name__)
            modules.setv(name + ".camera.class_name", "RecordingCameraControl")
            modules.add(name + ".camera.parameters.mean_pause", 0.001)
        if default_camera is not None:
            modules.add("display.parameters.default_camera", default_camera)
        if live_mode is not None:
            modules.add("film.parameters.live_mode", params.ParameterSetBoolean(
                name="live_mode", value=live_mode))
        qt_settings = QtCore.QSettings(str(self.directory / "qt.ini"),
                                       QtCore.QSettings.IniFormat)
        with mock.patch.object(hal4000.QtCore, "QSettings", return_value=qt_settings):
            self.core = hal4000.HalCore(config=config, testing_mode=True, show_gui=False)
        self.addCleanup(self.close_hal)
        self.modules = {m.module_name: m for m in self.core.modules}
        self.film = self.modules["film"]
        self.settings = self.modules["settings"]
        self.drain()

    def close_hal(self):
        if self.core.running:
            self.core.cleanUp()
        self.core.queued_messages_timer.stop()
        for module in self.core.modules:
            module.queued_messages_timer.stop()
        self.app.processEvents()

    def drain(self, predicate=lambda: True):
        # Pump the actual Qt/HAL message queues and worker tasks.
        deadline = time.monotonic() + 15.0
        empty = 0
        while time.monotonic() < deadline:
            self.app.processEvents()
            self.assertTrue(self.core.running, "HAL stopped unexpectedly")
            if (not self.core.queued_messages and not self.core.sent_messages
                    and predicate()):
                empty += 1
                if empty >= 3:
                    return
            else:
                empty = 0
            time.sleep(0.001)
        self.fail("Timed out waiting for HAL messages")

    def assert_live(self, expected):
        self.assertEqual(self.film.view.amInLiveMode(), expected)
        self.assertEqual(self.film.view.getParameters().get("live_mode"), expected)
        for camera in ("camera1", "camera4"):
            self.assertEqual(self.modules[camera].camera_control.running, expected)
        self.assertFalse(self.settings.locked_out)
        self.assertFalse(self.film.parameters_changing)
        self.assertTrue(self.film.view.ui.liveModeCheckBox.isEnabled())

    def selected_camera(self):
        return self.modules["display"].viewers[0].frame_viewer.getFeedName()

    def add_preset(self, name, live_mode=None, feed=None):
        film = ('<film><live_mode type="boolean">%s</live_mode></film>' % live_mode
                if live_mode is not None else "")
        display = ('<display00 validate="False"><feed_name type="string">%s</feed_name>'
                   '</display00>' % feed if feed is not None else "")
        path = self.directory / (name + ".xml")
        path.write_text('<settings>' + film + display +
                        '<camera1><exposure_time type="float">0.03</exposure_time>'
                        '</camera1></settings>', encoding="utf-8")
        self.settings.view.newParametersFile(str(path), False)

    def select_preset(self, name):
        self.settings.view.setParameters(name)
        self.drain(lambda: not self.settings.locked_out and not self.film.parameters_changing)

    def test_default_preview_and_camera4(self):
        self.start_hal()
        self.assert_live(True)
        self.assertEqual(self.selected_camera(), "camera4")
        calls = RecordingCameraControl.calls
        self.assertLess(calls.index(("started", "camera4", True)),
                        calls.index(("start", "camera1", False)))

    def test_explicit_false_at_startup(self):
        self.start_hal(live_mode=False)
        self.assert_live(False)
        self.assertEqual(self.selected_camera(), "camera4")
        self.assertFalse(any(call[0] == "start" for call in RecordingCameraControl.calls))

    def test_select_acquisition_preset_then_default(self):
        self.start_hal()
        self.add_preset("acquisition", live_mode=False)
        # Merely adding the file must not change the active settings.
        self.assert_live(True)
        RecordingCameraControl.calls.clear()
        self.select_preset("acquisition")
        self.assert_live(False)
        self.assertFalse(self.settings.view.getCurrentParameters().get("film.live_mode"))
        calls = RecordingCameraControl.calls
        # Master is stopped, then slave, then both cameras are configured.
        self.assertLess(calls.index(("stopped", "camera1", False)),
                        calls.index(("stop", "camera4", True)))
        stopped = max(i for i, call in enumerate(calls) if call[0] == "stopped")
        configured = [i for i, call in enumerate(calls) if call[0] == "configure"]
        self.assertEqual(len(configured), 2)
        self.assertTrue(all(stopped < i and not calls[i][2] for i in configured))
        self.assertFalse(any(call[0] == "start" for call in calls))

        RecordingCameraControl.calls.clear()
        self.select_preset("default")
        self.assert_live(True)
        self.assertEqual(self.selected_camera(), "camera4")
        calls = RecordingCameraControl.calls
        self.assertEqual(sum(call[0] == "start" for call in calls), 2)
        self.assertLess(max(i for i, call in enumerate(calls) if call[0] == "configure"),
                        min(i for i, call in enumerate(calls) if call[0] == "start"))
        self.assertLess(calls.index(("started", "camera4", True)),
                        calls.index(("start", "camera1", False)))

    def test_checkbox_and_parameter_editor(self):
        self.start_hal()
        self.film.view.ui.liveModeCheckBox.setChecked(False)
        self.drain()
        self.assert_live(False)
        self.film.view.ui.liveModeCheckBox.setChecked(True)
        self.drain()
        self.assert_live(True)
        p = self.settings.view.getCurrentParameters().copy()
        p.setv("film.live_mode", False)
        self.settings.handleNewParameters(p, True)
        self.drain()
        self.assert_live(False)

    def test_profile_display_override(self):
        self.start_hal()
        self.add_preset("acquisition", live_mode=False, feed="camera1")
        self.select_preset("acquisition")
        self.assert_live(False)
        self.assertEqual(self.selected_camera(), "camera1")

    def test_unavailable_default_camera_falls_back(self):
        self.start_hal(live_mode=False, default_camera="not-a-camera")
        self.assertEqual(self.selected_camera(), "camera1")
        self.assert_live(False)

    def test_legacy_config_and_preset_inherit_defaults(self):
        self.start_hal(live_mode=None, default_camera=None)
        self.assert_live(True)
        self.assertEqual(self.selected_camera(), "camera1")
        self.add_preset("legacy")
        self.select_preset("legacy")
        self.assert_live(True)

    def test_detached_viewer_default_camera(self):
        self.start_hal(live_mode=False, ui_type="detached")
        self.assertEqual(self.selected_camera(), "camera4")
        self.assert_live(False)

    def test_bad_preset_restores_previous_live_state(self):
        self.start_hal(strict=False)
        self.add_preset("bad", live_mode=False)
        self.modules["camera4"].camera_control.reject_next_update = True
        RecordingCameraControl.calls.clear()
        self.select_preset("bad")
        self.warning.assert_called()
        self.assert_live(True)
        self.assertTrue(all(not call[2] for call in RecordingCameraControl.calls
                            if call[0] == "configure"))
        self.assertEqual(sum(call[0] == "start" for call in RecordingCameraControl.calls), 2)

    def test_live_off_stays_off_after_movie(self):
        self.start_hal(live_mode=False)
        # Exercise the actual start/stop film messages without any file
        # writer dependency or an unsaved-film confirmation dialog.
        settings = filmSettings.FilmSettings(basename=str(self.directory / "simulation"),
                                             filetype=".dax", film_length=3, save_film=False,
                                             run_shutters=False)
        with mock.patch.object(self.film.view, "getFilmSettings", return_value=settings):
            self.core.handleMessage(halMessage.HalMessage(
                source=self.core, m_type="start film request",
                data={"request": filmRequest.FilmRequest()}))
            self.drain(lambda: self.film.number_frames == 3 and
                       self.film.film_state == "idle" and not self.film.locked_out)
        self.assert_live(False)
        self.assertEqual(sum(call[0] == "start" for call in RecordingCameraControl.calls), 2)


if __name__ == "__main__":
    unittest.main()
