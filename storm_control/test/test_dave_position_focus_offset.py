"""
Dave positions files with x,y[,z[,focus_offset]] columns.

x,y          -> XY move, saved focus Z, lock target unchanged (as before)
x,y,z        -> move straight to z after the scan, lock target unchanged
x,y,z,offset -> move straight to z and set the lock target with the move
"""

import math
import os
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree

from PyQt5 import QtWidgets

from storm_control.dave import dave, daveActions
from storm_control.dave.xml_generators import v2Generator


RECIPE = """<recipe>
  <command_sequence>
    <loop name="Position Loop">
      <movie>
        <name increment="Yes">fov</name>
        <length>10</length>
        <variable_entry name="Position Loop"></variable_entry>
      </movie>
    </loop>
  </command_sequence>
  <loop_variable name="Position Loop">
    <file_path>positions.txt</file_path>
  </loop_variable>
</recipe>
"""


def generateMoves(positions_text):
    """Run the recipe generator on a positions file; return the DAMoveStage nodes."""
    with tempfile.TemporaryDirectory() as directory:
        with open(os.path.join(directory, "positions.txt"), "w") as handle:
            handle.write(positions_text)
        recipe = os.path.join(directory, "recipe.xml")
        with open(recipe, "w") as handle:
            handle.write(RECIPE)
        parser = v2Generator.XMLRecipeParser(verbose=False)
        parser.directory = directory
        parser.saveDavePrimitives = lambda: None  # skip the save dialog
        parser.parseXML(recipe)
        primitives = parser.da_primitives_xml
        moves = []
        for node in primitives.iter("DAMoveStage"):
            action = daveActions.DAMoveStage()
            action.setup(node)
            moves.append(action)
        return moves


class PositionFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_columns_map_to_move_stage_messages(self):
        moves = generateMoves("1,2\n"
                              "3,4,5\n"
                              "6,7,8,0.25\n"
                              "9,10,nan,-0.5\n"
                              "11,12,13,nan\n")
        data = [action.message.getData("lock_target") for action in moves]
        self.assertEqual(data, [None, None, 0.25, -0.5, None])
        z = [action.message.getData("stage_z") for action in moves]
        self.assertTrue(math.isnan(z[0]))
        self.assertEqual(z[1:3], [5.0, 8.0])
        self.assertTrue(math.isnan(z[3]))
        self.assertEqual(z[4], 13.0)
        self.assertIn("lock target 0.25", moves[2].getDescriptor())
        self.assertNotIn("lock target", moves[1].getDescriptor())

    def test_move_stage_without_offset_sends_no_lock_target(self):
        block = daveActions.DAMoveStage().createETree({"stage_x": 1.0, "stage_y": 2.0, "stage_z": 3.0})
        self.assertIsNone(block.find("lock_target"))
        block = daveActions.DAMoveStage().createETree(
            {"stage_x": 1.0, "stage_y": 2.0, "focus_offset": float("nan")})
        self.assertIsNone(block.find("lock_target"))


class NextMoveHintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def hint(self, move_xml):
        movie = daveActions.DATakeMovie()
        movie.setup(ElementTree.fromstring(
            "<DATakeMovie><name>fov</name><length>40</length></DATakeMovie>"))
        move = daveActions.DAMoveStage()
        move.setup(ElementTree.fromstring(move_xml))
        with mock.patch.object(movie, "start"):
            dave.CommandEngine().startCommand(movie, next_command=move)
        return movie.message.getData("followed_by_xy_move")

    def test_any_next_move_lets_hal_skip_the_z_return(self):
        base = "<DAMoveStage><stage_x>1</stage_x><stage_y>2</stage_y><stage_z>{}</stage_z>{}</DAMoveStage>"
        self.assertIs(self.hint(base.format("nan", "")), True)
        self.assertIs(self.hint(base.format("45", "")), True)
        self.assertIs(self.hint(base.format("45", "<lock_target>0.3</lock_target>")), True)


if __name__ == "__main__":
    unittest.main()
