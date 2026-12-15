"""Minor Dave warnings are listed but do not count towards pausing a run."""

import types
import unittest
from unittest import mock

from PyQt5 import QtCore, QtWidgets

import storm_control.sc_library.parameters as params
import storm_control.sc_library.tcpMessage as tcpMessage
import storm_control.test as test

import storm_control.dave.dave as dave
import storm_control.dave.daveActions as daveActions
import storm_control.dave.daveWarnings as daveWarnings


MINOR = "The IR spots are usable, but the focus lock did not settle."


def focusReply(error_message):
    message = tcpMessage.TCPMessage(message_type="Check Focus Lock")
    message.setError(True, error_message)
    return message


def sequenceItem(action, parent_name="Conv_zscan1__0182"):
    return types.SimpleNamespace(getDaveAction=lambda: action, getParentName=lambda: parent_name)


class MinorWarningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_only_the_listed_focus_check_message_is_minor(self):
        check = daveActions.DACheckFocus()
        self.assertTrue(check.isMinorWarning(focusReply(MINOR)))
        self.assertTrue(check.isMinorWarning(focusReply("  " + MINOR + "\n")))
        for serious in ("The focus is not locked.",
                        "The IR spots were found, but the focus lock did not settle.",
                        "The focus search found no IR spot pair within the scan threshold.",
                        "The focus search timed out waiting for a fresh IR image."):
            with self.subTest(message=serious):
                self.assertFalse(check.isMinorWarning(focusReply(serious)))
        # Other actions keep counting every warning.
        self.assertFalse(daveActions.DAMoveStage().isMinorWarning(focusReply(MINOR)))

    def test_warning_list_counts_only_counted_warnings(self):
        viewer = daveWarnings.DaveWarningsViewer()
        item = sequenceItem(daveActions.DACheckFocus())
        viewer.addWarning(item, message_str="minor", descriptor="Minor warning 1", counted=False)
        viewer.addWarning(item, message_str="serious", descriptor="Warning 1")
        viewer.addWarning(item, message_str="minor", descriptor="Minor warning 2", counted=False)
        self.assertEqual(viewer.count(), 1)
        self.assertEqual(viewer.minorCount(), 2)
        self.assertEqual(viewer.warnings_model.rowCount(), 3)
        summary = viewer.getSummaryMessage()
        self.assertIn("serious", summary)
        self.assertNotIn("minor", summary)
        minor_item = viewer.warnings_model.item(0)
        self.assertEqual(minor_item.foreground().color(), QtCore.Qt.gray)
        viewer.clearWarnings()
        self.assertEqual((viewer.count(), viewer.minorCount()), (0, 0))

    def test_minor_focus_warnings_never_pause_dave(self):
        parameters = params.parameters(test.daveXmlFilePathAndName("test_default.xml"))
        window = dave.Dave(parameters)
        self.addCleanup(window.close)
        window.test_mode = False
        window.ui.numWarningsToPause.setValue(2)
        item = sequenceItem(daveActions.DACheckFocus())
        with mock.patch.object(window.ui.commandSequenceTreeView, "getCurrentItem", return_value=item), \
                mock.patch.object(window, "handleProblem") as handle_problem:
            for _ in range(5):
                window.handleWarning(focusReply(MINOR))
            handle_problem.assert_not_called()
            warnings = window.ui.currentWarnings
            self.assertEqual((warnings.count(), warnings.minorCount()), (0, 5))
            self.assertEqual(warnings.warnings_model.item(4).getDescriptor(),
                             "Minor warning 5 (not counted)")
            self.assertIn(MINOR, warnings.warnings_model.item(4).getFullInfo())

            window.handleWarning(focusReply("The focus is not locked."))
            handle_problem.assert_not_called()
            self.assertEqual(warnings.warnings_model.item(5).getDescriptor(), "Warning 1")
            window.handleWarning(focusReply("The IR spots were found, but the focus lock did not settle."))
            handle_problem.assert_called_once()
            self.assertEqual(warnings.count(), 2)
