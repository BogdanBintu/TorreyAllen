"""
Steve 'Record current position' saves X, Y, Z and the focus lock offset.

Covers the Steve request/response handling, the positions file and mosaic
round trips, Dave's text-position parser, and HAL's focus lock reply.
"""

import os
import tempfile
import types
import unittest
from unittest import mock
from xml.etree import ElementTree

from PyQt5 import QtWidgets

from storm_control.hal4000.focusLock import focusLock, lockControl
from storm_control.hal4000.halLib import halMessage
from storm_control.sc_library import tcpMessage
from storm_control.steve import comm, coord, positions, steveItems


def stageResponse(focus_offset=0.123, **xyz):
    request = tcpMessage.TCPMessage(message_type="Get Stage Position")
    values = {"stage_x": 1.0, "stage_y": 2.0, "stage_z": 3.0}
    values.update(xyz)
    for key, value in values.items():
        request.addResponse(key, value)
    if focus_offset is not None:
        request.addResponse("focus_offset", focus_offset)
    return request


class StevePositionFocusOffsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.store = steveItems.SteveItemsStore()
        self.view = positions.Positions(
            item_store=self.store,
            parameters={"step_size": 5.0, "pen_width": 20, "rectangle_size": 325.0})
        self.errors = []
        self.view.handleCurrentPositionError = self.errors.append

    def tearDown(self):
        self.view.close()

    def texts(self):
        model = self.view.position_list_model
        return [model.item(i).text() for i in range(model.rowCount())]

    def test_request_asks_hal_for_xyz_and_focus_offset(self):
        sent = []
        self.view.comm = types.SimpleNamespace(isBusy=lambda: False,
                                               sendMessage=lambda m: sent.append(m))
        self.view.handleRecordCurrentPosition()
        tcp = sent[0].getMessage() if hasattr(sent[0], "getMessage") else sent[0].tcp_message
        self.assertTrue(tcp.getData("include_z"))
        self.assertTrue(tcp.getData("include_focus_offset"))
        # Other users of CommMessagePosition keep the plain XY request.
        plain = comm.CommMessagePosition().tcp_message
        self.assertIsNone(plain.getData("include_focus_offset"))
        self.assertIsNone(plain.getData("include_z"))

    def test_records_xyz_and_offset(self):
        self.view.handleCurrentPosition(None, stageResponse(focus_offset=-0.4567))
        self.assertEqual(self.errors, [])
        self.assertEqual(self.texts(), ["1.00,2.00,3.00,-0.457"])
        item = next(self.store.itemIterator(item_type=positions.PositionItem))
        self.assertAlmostEqual(item.focus_offset, -0.4567)
        self.assertEqual(item.saveItem(None, None), "1.00,2.00,3.00,-0.4567")
        self.assertEqual(item.z_um, 3.0)

    def test_missing_or_bad_offset_records_nothing(self):
        for value in (None, float("nan"), "abc"):
            self.view.handleCurrentPosition(None, stageResponse(focus_offset=value))
        self.assertEqual(len(self.errors), 3)
        self.assertIn("focus lock offset", self.errors[0])
        self.assertEqual(self.texts(), [])

    def test_offset_survives_move_save_and_load(self):
        self.view.addPosition(coord.Point(10, 20, "um"))  # cursor position, XY only
        self.view.handleCurrentPosition(None, stageResponse(focus_offset=0.25))
        self.view.position_list_model.item(1).movePosition(5.0, 0.0)
        self.assertEqual(self.texts(), ["10.00,20.00", "6.00,2.00,3.00,0.250"])
        with tempfile.TemporaryDirectory() as directory:
            name = os.path.join(directory, "positions.txt")
            self.view.savePositions(name)
            with open(name) as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines, ["10.00,20.00,nan,nan", "6.00,2.00,3.00,0.250"])

            other = positions.Positions(
                item_store=steveItems.SteveItemsStore(),
                parameters={"step_size": 5.0, "pen_width": 20, "rectangle_size": 325.0})
            other.loadPositions(name)
            model = other.position_list_model
            self.assertEqual([model.item(i).text() for i in range(model.rowCount())],
                             ["10.00,20.00", "6.00,2.00,3.00,0.250"])
            other.close()

    def test_old_files_still_load(self):
        with tempfile.TemporaryDirectory() as directory:
            name = os.path.join(directory, "positions.txt")
            with open(name, "w") as handle:
                handle.write("1,2\n3,4,5\n6,7,8,0.1\n9,9,nan,0.1\n"
                             "5,5,nan\n7,7,-1\nnan,1,2\n8,8,inf\n")
            self.view.loadPositions(name)
        # nan Z = leave Z unchanged; -1 is now an ordinary Z.
        self.assertEqual(self.texts(), ["1.00,2.00", "3.00,4.00,5.00", "6.00,7.00,8.00,0.100",
                                        "9.00,9.00,nan,0.100", "5.00,5.00", "7.00,7.00,-1.00"])
        items = list(self.store.itemIterator(item_type=positions.PositionItem))
        self.assertIsNone(items[3].z_um)
        self.assertEqual(items[5].z_um, -1.0)

    def test_mosaic_round_trip_keeps_offset(self):
        self.view.handleCurrentPosition(None, stageResponse(focus_offset=0.031))
        item = next(self.store.itemIterator(item_type=positions.PositionItem))
        line = "position," + item.saveItem(None, None)
        data = line.split(",")
        loaded = positions.PositionItemLoader().load(None, *data[1:])
        self.assertEqual(loaded.getText(), "1.00,2.00,3.00,0.031")
        # Mosaics saved before this change still load.
        self.assertEqual(positions.PositionItemLoader().load(None, "1", "2", "3").getText(),
                         "1.00,2.00,3.00")
        no_z = positions.PositionItemLoader().load(None, "1", "2", "nan", "0.5")
        self.assertIsNone(no_z.z_um)
        self.assertEqual(no_z.getText(), "1.00,2.00,nan,0.500")


class DavePositionFileTests(unittest.TestCase):
    def test_four_column_file_loads_xyz(self):
        from storm_control.dave.xml_generators import v2Generator
        with tempfile.TemporaryDirectory() as directory:
            pos = os.path.join(directory, "positions.txt")
            with open(pos, "w") as handle:
                handle.write("10.00,20.00,nan,nan\n6.00,2.00,-1.00,0.250\n1,2\n")
            generator = v2Generator.XMLRecipeParser.__new__(v2Generator.XMLRecipeParser)
            generator.directory = directory
            generator.verbose = False
            loop = ElementTree.Element("loop_variable", {"name": "Position Loop"})
            ElementTree.SubElement(loop, "file_path").text = pos
            generator.loop_variables = [loop]
            generator.loop_variable_names = ["Position Loop"]
            generator.loop_iterator = []
            generator.loadXML = lambda path, **kwds: (None, path)
            generator.parseLoopVariables()
            values = loop.findall("value")
            self.assertEqual([(v.findtext("stage_x"), v.findtext("stage_y"), v.findtext("stage_z"))
                              for v in values],
                             [("10.00", "20.00", "nan"), ("6.00", "2.00", "-1.00"), ("1", "2", "nan")])


class DaveMoveStageNanTests(unittest.TestCase):
    def test_missing_z_is_nan_and_minus_one_is_kept(self):
        import math
        from storm_control.dave import daveActions
        block = daveActions.DAMoveStage().createETree({"stage_x": 1.0, "stage_y": 2.0})
        self.assertEqual(block.findtext("stage_z"), "nan")
        action = daveActions.DAMoveStage()
        action.setup(block)
        self.assertTrue(math.isnan(action.message.getData("stage_z")))
        block = daveActions.DAMoveStage().createETree({"stage_x": 1.0, "stage_y": 2.0, "stage_z": -1.0})
        self.assertEqual(block.findtext("stage_z"), "-1.0")


class HalFocusLockOffsetTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(halMessage, "valid_messages", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        halMessage.initializeMessages()
        halMessage.addMessage("tcp message",
                              validator={"data": {"tcp message": [True, tcpMessage.TCPMessage]},
                                         "resp": {"handled": [True, bool]}})

    def control(self, qpd_state):
        control = lockControl.LockControl.__new__(lockControl.LockControl)
        control.lock_mode = types.SimpleNamespace(getQPDState=lambda: qpd_state)
        return control

    def ask(self, control, include_focus_offset=True, is_test=False):
        data = {"include_z": True}
        if include_focus_offset:
            data["include_focus_offset"] = True
        request = tcpMessage.TCPMessage(message_type="Get Stage Position",
                                        message_data=data, test_mode=is_test)
        message = halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})
        module = types.SimpleNamespace(control=control, view=None, module_name="focuslock")
        focusLock.FocusLock.processMessage(module, message)
        return request, message

    def test_get_qpd_offset(self):
        self.assertEqual(self.control({"is_good": True, "offset": 0.2, "sum": 10}).getQPDOffset(), 0.2)
        self.assertIsNone(self.control({"is_good": False, "offset": 0.2}).getQPDOffset())
        self.assertIsNone(self.control({"is_good": True, "offset": float("nan")}).getQPDOffset())
        self.assertIsNone(self.control(None).getQPDOffset())
        no_mode = lockControl.LockControl.__new__(lockControl.LockControl)
        no_mode.lock_mode = None
        self.assertIsNone(no_mode.getQPDOffset())

    def test_focus_lock_answers_with_offset(self):
        request, message = self.ask(self.control({"is_good": True, "offset": -0.31, "sum": 10}))
        self.assertFalse(request.hasError())
        self.assertEqual(request.getResponse("focus_offset"), -0.31)
        self.assertTrue(message.hasResponses())

    def test_focus_lock_reports_bad_signal(self):
        request, message = self.ask(self.control({"is_good": False, "offset": 0.0, "sum": 0}))
        self.assertTrue(request.hasError())
        self.assertIn("IR", request.getErrorMessage())
        self.assertIsNone(request.getResponse("focus_offset"))

    def test_plain_position_requests_are_left_to_the_stage(self):
        control = self.control({"is_good": True, "offset": 0.1})
        control.handleTCPMessage = lambda message: False
        module_view = types.SimpleNamespace(handleTCPMessage=lambda message: False)
        request = tcpMessage.TCPMessage(message_type="Get Stage Position")
        message = halMessage.HalMessage(m_type="tcp message", data={"tcp message": request})
        module = types.SimpleNamespace(control=control, view=module_view, module_name="focuslock")
        focusLock.FocusLock.processMessage(module, message)
        self.assertIsNone(request.getResponse("focus_offset"))
        self.assertFalse(message.hasResponses())


if __name__ == "__main__":
    unittest.main()
