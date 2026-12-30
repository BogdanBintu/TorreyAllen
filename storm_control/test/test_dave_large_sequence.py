"""Generating and loading long Dave sequences."""
import contextlib
import io
import os
import tempfile
import time
import unittest
from unittest import mock
from xml.dom import minidom
from xml.etree import ElementTree

from PyQt5 import QtWidgets

from storm_control.dave import daveActions, sequenceViewer
from storm_control.dave.xml_generators import v2Generator

RECIPE = """<?xml version="1.0" encoding="ISO-8859-1"?>
<recipe>
<command_sequence>
  <change_directory>D:\\A &amp; B</change_directory>
  <loop name="Positions" increment="name"><item name="Conv"></item></loop>
  <delay>2000</delay>
</command_sequence>
<item name="Conv">
  <movie>
    <name increment="Yes">Conv_</name>
    <length>40</length>
    <progression>
      <type>lockedout</type>
      <frame> 1 </frame>
    </progression>
    <check_focus>
    <num_focus_checks>50</num_focus_checks><focus_scan/>
    <scan_range>300.0</scan_range>
    </check_focus>
    <variable_entry name="Positions"></variable_entry>
  </movie>
</item>
<loop_variable name="Positions"><file_path>pos.txt</file_path></loop_variable>
</recipe>
"""


def minidomXML(element):
    """How Dave formatted sequences before."""
    return minidom.parseString(ElementTree.tostring(element, "utf-8")).toprettyxml(
        indent="  ", encoding="ISO-8859-1").decode("ISO-8859-1")


class LargeSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def generate(self, count, directory="D:\\A &amp; B"):
        with open(os.path.join(self.folder, "pos.txt"), "w") as handle:
            for i in range(count):
                handle.write("{},{},{},-7.05\n".format(i * 257.3, i % 70, -i / 100.))
        recipe, output = (os.path.join(self.folder, n) for n in ("recipe.xml", "run.xml"))
        with open(recipe, "w", encoding="ISO-8859-1") as handle:
            handle.write(RECIPE.replace("D:\\A &amp; B", directory))
        parser = v2Generator.XMLRecipeParser(xml_filename=recipe, output_filename=output, verbose=False)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            parser.parseXML()
        # One line for the positions file, none for its positions.
        self.assertLessEqual(len(printed.getvalue().splitlines()), 1)
        with open(output, encoding="ISO-8859-1") as handle:
            return parser, output, handle.read()

    def test_file_is_formatted_as_before(self):
        parser, _, text = self.generate(12)
        self.assertEqual(text, minidomXML(parser.da_primitives_xml))
        self.assertIn('<branch name="Conv__00">', text)
        node = ElementTree.fromstring('<a b="&lt;&amp;x"><c/>t &gt; &amp;<d><e>1</e>tail</d><f> </f></a>')
        self.assertEqual(v2Generator.prettyXML(node), minidomXML(node))

    def test_accents_are_saved(self):
        _, output, _ = self.generate(1, directory="D:\\Zürich")
        with contextlib.redirect_stdout(io.StringIO()):
            model = sequenceViewer.parseSequenceFile(output)
        self.assertIn("Zürich", model.getCurrentItem().getDaveAction().getDescriptor())

    def test_loading_groups_equal_ids_and_prints_nothing(self):
        _, output, _ = self.generate(5)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            model = sequenceViewer.parseSequenceFile(output)
        self.assertEqual(printed.getvalue(), "")
        ids = [i.getDaveAction().getID() for i in model.dave_actions_all if i.getDaveAction().getID()]
        self.assertEqual([i.getDaveAction().getID() for i in model.dave_actions_test], list(dict.fromkeys(ids)))
        self.assertEqual({k: len(v) for k, v in model.dave_actions_test_dict.items()},
                         {k: ids.count(k) for k in ids})

    def test_time_grows_linearly(self):
        times = []
        for count in (1000, 8000):
            _, output, _ = self.generate(count)
            start = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                sequenceViewer.parseSequenceFile(output)
            times.append(time.perf_counter() - start)
        self.assertLess(times[1], 25 * times[0])    # 8 if linear, 64 if quadratic

    def test_lost_message_timer_still_works(self):
        action = daveActions.DADelay.__mro__[1]()
        action.message = daveActions.tcpMessage.TCPMessage(message_type="Test")
        action.lost_message_delay = 1
        errors = []
        action.error_signal.connect(errors.append)
        action.start(mock.Mock(), True)
        deadline = time.monotonic() + 2.
        while not errors and time.monotonic() < deadline:
            self.app.processEvents()
        self.assertIn("never received", errors[0].getErrorMessage())
        # A reply in time stops it. Without test mode there is no timer.
        errors.clear()
        action.message = daveActions.tcpMessage.TCPMessage(message_type="Test")
        action.start(mock.Mock(), True)
        action.handleReply(action.message)
        self.assertFalse(action.lost_message_timer.isActive())
        other = daveActions.DAMoveStage()
        other.message = action.message
        other.handleReply(action.message)
        self.assertIsNone(other.lost_message_timer)


if __name__ == "__main__":
    unittest.main()
