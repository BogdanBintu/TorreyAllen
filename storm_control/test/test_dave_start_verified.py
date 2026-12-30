"""Dave's Start Verified button. No TCP server or HAL."""
import json
import os
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree

from PyQt5 import QtWidgets

import storm_control.dave.dave as dave
import storm_control.sc_library.parameters as params
import storm_control.sc_library.tcpMessage as tcpMessage
import storm_control.test as test

SEQUENCE = """<dave>{}</dave>"""
FIELD = """<branch name="f{0}"><DAMoveStage><stage_x>{0}00</stage_x><stage_y>5</stage_y><stage_z>-278.1</stage_z>
<lock_target>-6.5</lock_target></DAMoveStage>
<DATakeMovie><name>fov_{0}</name><length>40</length></DATakeMovie></branch>"""


class StartVerifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = dave.Dave(params.parameters(test.daveXmlFilePathAndName("test_default.xml")))
        self.window.check_legacy_acquisition_errors = False
        self.addCleanup(self.window.close)
        self.sent = []
        client = self.window.command_engine.HALClient
        for name, value in (("sendMessage", lambda m: self.sent.append(json.loads(m.toJSON()))),
                            ("stopCommunication", mock.Mock())):
            patcher = mock.patch.object(client, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(self.window, "validateAndStartTCP", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        # A dialog would block the test.
        patcher = mock.patch.object(QtWidgets.QMessageBox, "information",
                                    side_effect=lambda *args: self.fail(args[2]))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.load()

    def load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "run.xml")
            with open(path, "w") as handle:
                handle.write(SEQUENCE.format("".join(FIELD.format(i) for i in (1, 2))))
            self.window.newSequence(path)
        self.window.sequence_validated = True
        self.tree = self.window.ui.commandSequenceTreeView
        self.model = self.tree.dv_model

    def reply(self):
        message = tcpMessage.TCPMessage.fromJSON(json.dumps(self.sent[-1]))
        self.window.command_engine.command.handleReply(message)

    def test_selected_move_sends_only_xy_once(self):
        button = self.window.ui.startVerifiedButton
        self.assertTrue(button.isEnabled())
        self.model.dave_action_index = 2
        button.click()
        self.assertEqual(self.sent[-1]["message_type"], "Move Stage")
        self.assertEqual(self.sent[-1]["message_data"],
                         {"stage_x": 200., "stage_y": 5., "verified_start": True})
        self.assertFalse(button.isEnabled())
        self.assertEqual(self.window.ui.runButton.text(), "Pause")
        self.reply()
        self.assertEqual(self.sent[-1]["message_type"], "Take Movie")
        self.reply()
        self.assertFalse(self.window.running)
        self.assertTrue(button.isEnabled())
        # An ordinary start of the same command sends everything again.
        self.model.dave_action_index = 2
        self.window.ui.runButton.click()
        self.assertEqual(self.sent[-1]["message_data"], {"stage_x": 200., "stage_y": 5.,
                                                         "stage_z": -278.1, "lock_target": -6.5})

    def test_later_moves_are_ordinary(self):
        self.window.ui.startVerifiedButton.click()
        self.reply()
        self.reply()
        self.assertEqual(self.sent[-1]["message_data"]["stage_z"], -278.1)
        self.assertNotIn("verified_start", self.sent[-1]["message_data"])

    def test_other_commands_are_refused_and_cancel_clears_the_flag(self):
        self.model.dave_action_index = 1
        with mock.patch.object(QtWidgets.QMessageBox, "information") as box:
            self.window.ui.startVerifiedButton.click()
        self.assertIn("Select a move stage command", box.call_args[0][2])
        self.assertFalse(self.sent or self.window.running)
        self.model.dave_action_index = 0
        self.window.sequence_validated = False
        with mock.patch.object(QtWidgets.QMessageBox, "exec_", return_value=QtWidgets.QMessageBox.No):
            self.window.ui.startVerifiedButton.click()
        self.assertFalse(self.sent or self.window.running)
        self.assertFalse(self.tree.getCurrentItem().getDaveAction().verified_start)


if __name__ == "__main__":
    unittest.main()
