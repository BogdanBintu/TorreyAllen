"""HAL starts in the working directory of the last session."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PyQt5 import QtCore, QtWidgets

from storm_control.hal4000 import hal4000
from storm_control.sc_library import parameters


class WorkingDirectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.default, self.movies = str(self.folder / "default"), str(self.folder / "my movies")
        os.mkdir(self.default)
        os.mkdir(self.movies)

    def start(self):
        """A new HAL window. The previous one never ran cleanUp()."""
        params = parameters.StormXMLObject()
        params.set("directory", self.default)
        params.set("setup_name", "test")
        settings = QtCore.QSettings(str(self.folder / "settings.ini"), QtCore.QSettings.IniFormat)
        return hal4000.ClassicView(module_name="hal", module_params=params, qt_settings=settings)

    def test_directory_survives_a_crash(self):
        view = self.start()
        self.assertEqual(view.getFilmDirectory(), self.default)
        view.setFilmDirectory(self.default)     # HAL sends this when it starts.
        view.setFilmDirectory(self.movies)
        self.assertEqual(self.start().getFilmDirectory(), self.movies)

    def test_missing_directory(self):
        self.start().setFilmDirectory(self.movies)
        os.rmdir(self.movies)
        view = self.start()
        self.assertEqual(view.getFilmDirectory(), self.default)
        view.setFilmDirectory(self.default)
        # Not forgotten, for example while a drive is disconnected.
        os.mkdir(self.movies)
        self.assertEqual(self.start().getFilmDirectory(), self.movies)

    def test_menu_changes_and_saves_the_directory(self):
        view = self.start()
        view.guiMessage.connect(lambda m: view.setFilmDirectory(m.getData()["directory"]))
        with mock.patch.object(hal4000.QtWidgets.QFileDialog, "getExistingDirectory",
                               return_value=self.movies):
            view.handleDirectory(True)
        self.assertEqual(self.start().getFilmDirectory(), self.movies)


if __name__ == "__main__":
    unittest.main()
