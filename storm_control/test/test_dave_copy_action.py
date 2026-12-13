"""Dave's copy-folder step: protocol parsing, descriptor and launch, without robocopy."""

import sys
import unittest
from unittest import mock
from xml.etree import ElementTree

from PyQt5 import QtWidgets

from storm_control.dave import daveActions
from storm_control.dave.xml_generators import v2Generator


def recipe_node(source, target, delete):
    target_xml = "" if target is None else f"<target_path>{target}</target_path>"
    return ElementTree.fromstring(
        f"<copy_directory><source_path>{source}</source_path>{target_xml}"
        f"<delete_source>{delete}</delete_source></copy_directory>")


class DaveCopyActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def parser(self):
        return v2Generator.XMLRecipeParser(verbose=False)

    def build(self, source, target, delete):
        """Recipe dictionary -> sequence XML (written and re-read) -> configured action."""
        block = daveActions.DACopyFolders().createETree(
            {"source_path": source, "target_path": target, "delete_source": delete})
        node = ElementTree.fromstring(ElementTree.tostring(block))
        action = daveActions.DACopyFolders()
        action.setup(node)
        return action

    def test_copy_step_unchanged(self):
        action = self.build(r"D:\data\run1", r"R:\data\run1", True)
        self.assertEqual(action.target_path, r"R:\data\run1")
        self.assertEqual(action.getDescriptor(), r"Copy from  D:\data\run1 to R:\data\run1")

    def test_empty_target_with_delete_source_is_a_delete_step(self):
        for target in (None, "", "  "):
            with self.subTest(target=repr(target)):
                action = self.build(r"D:\data\run1", target, True)
                self.assertEqual(action.target_path, "")
                self.assertEqual(action.getDescriptor(), r"Delete D:\data\run1 (no copy)")

    def test_empty_target_without_delete_source_is_rejected(self):
        for target in (None, ""):
            with self.subTest(target=repr(target)), self.assertRaisesRegex(ValueError, "no target_path"):
                daveActions.DACopyFolders().createETree(
                    {"source_path": r"D:\data\run1", "target_path": target, "delete_source": False})
        node = ElementTree.fromstring(
            "<DACopyFolders><source_path>D:\\x</source_path><target_path /><delete_source>False"
            "</delete_source></DACopyFolders>")
        with self.assertRaisesRegex(ValueError, "no target_path"):
            daveActions.DACopyFolders().setup(node)

    def test_launch_passes_empty_destination(self):
        action = self.build(r"D:\data\run1", "", True)
        action.completeAction = mock.Mock()
        with mock.patch.object(daveActions.subprocess, "Popen") as popen, \
                mock.patch("builtins.print") as printed:
            action.start(None, False)
        args = popen.call_args.args[0]
        self.assertEqual(args[0], sys.executable)
        self.assertTrue(args[1].endswith("copyFolders_windows.py"))
        self.assertEqual(args[2:], [r"D:\data\run1", "", "True"])
        self.assertIn("Started deleting folder", printed.call_args.args[0])
        action.completeAction.assert_called_once()

    def test_recipe_generator_keeps_delete_only_step(self):
        """An empty or missing <target_path> used to drop the step silently."""
        for target in ("", None):
            with self.subTest(target=repr(target)):
                parser = self.parser()
                primitives = ElementTree.Element("sequence")
                parser.convertToDaveXMLPrimitives(
                    primitives, [recipe_node(r"D:\data\run1", target, "True")])
                steps = primitives.findall("DACopyFolders")
                self.assertEqual(len(steps), 1)
                self.assertEqual(steps[0].findtext("source_path"), r"D:\data\run1")
                self.assertFalse(steps[0].findtext("target_path"))

    def test_recipe_generator_rejects_empty_target_without_delete(self):
        parser = self.parser()
        with self.assertRaisesRegex(ValueError, "no target_path"):
            parser.convertToDaveXMLPrimitives(
                ElementTree.Element("sequence"), [recipe_node(r"D:\data\run1", "", "False")])

if __name__ == "__main__":
    unittest.main()
