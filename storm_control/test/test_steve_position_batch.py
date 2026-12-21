"""Regression tests for batch position insertion without a microscope."""

import os
import tempfile
import unittest

from PyQt5 import QtWidgets

from storm_control.steve import coord, positions, steveItems


class PositionBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.store = steveItems.SteveItemsStore()
        self.view = positions.Positions(
            item_store=self.store,
            parameters={"step_size": 5.0, "pen_width": 20, "rectangle_size": 325.0})
        self.title = QtWidgets.QGroupBox()
        self.view.setTitleBar(self.title)

    def tearDown(self):
        self.view.close()

    def test_append_in_original_route_order_and_one_model_notification(self):
        self.view.addPosition(coord.Point(1, 2, "um"), z_um=3.0)
        updates = []
        self.view.position_list_model.rowsInserted.connect(
            lambda parent, first, last: updates.append((first, last)))
        route = [(coord.Point(100, 200, "um"), None),
                 (coord.Point(-10, 23, "um"), 14.2),
                 (coord.Point(100, 200, "um"), None)]
        self.view.addPositions(iter(route))
        self.assertEqual(updates, [(1, 3)])
        expected = ["1.00,2.00,3.00", "100.00,200.00",
                    "-10.00,23.00,14.20", "100.00,200.00"]
        model = self.view.position_list_model
        self.assertEqual([model.item(i).text() for i in range(model.rowCount())], expected)
        self.assertEqual([item.getText() for item in
                          self.store.itemIterator(item_type=positions.PositionItem)], expected)
        self.assertEqual(len(self.store.getScene().items()), 4)
        self.assertEqual(self.title.title(), "Positions (4 total)")
        # Same exact save order, including intentional repeat and optional Z.
        with tempfile.TemporaryDirectory() as directory:
            name = os.path.join(directory, "positions.txt")
            self.view.savePositions(name)
            with open(name) as handle:
                self.assertEqual(handle.read().splitlines(),
                                 ["1.00,2.00,3.00", "100.00,200.00,nan",
                                  "-10.00,23.00,14.20", "100.00,200.00,nan"])

    def test_batch_scene_bounds_match_single_insertion_and_ignore_duplicate_id(self):
        route = [(-7000, -100), (10, 500), (3000, 800)]
        single = steveItems.SteveItemsStore()
        for x, y in route:
            single.addItem(positions.PositionItem(coord.Point(x, y, "um")))
        batch = [positions.PositionItem(coord.Point(x, y, "um")) for x, y in route]
        self.store.addItems(batch)
        self.store.addItems([batch[0]])
        self.assertEqual(len(self.store.getScene().items()), len(route))
        self.assertEqual(self.store.getScene().sceneRect(), single.getScene().sceneRect())

    def test_load_positions_preserves_xyz_nan_z_and_ignores_invalid_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            name = os.path.join(directory, "positions.txt")
            with open(name, "w") as handle:
                handle.write("1,2\ninvalid,2\n3,4,5\n6,7,nan\n8,9\n")
            self.view.loadPositions(name)
        model = self.view.position_list_model
        self.assertEqual([model.item(i).text() for i in range(model.rowCount())],
                         ["1.00,2.00", "3.00,4.00,5.00", "6.00,7.00", "8.00,9.00"])

    def test_empty_batch_is_noop(self):
        self.view.addPositions([])
        self.assertEqual(self.view.position_list_model.rowCount(), 0)
        self.assertEqual(len(self.store.getScene().items()), 0)


if __name__ == "__main__":
    unittest.main()
