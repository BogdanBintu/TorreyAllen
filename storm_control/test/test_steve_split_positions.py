"""Position splitting and the Make Mask export callback, without a microscope."""

import os
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

from storm_control.steve import maskFocus, maskProcessing


class SplitRouteTests(unittest.TestCase):
    def test_one_keeps_per_mask_routes_even_if_some_are_empty(self):
        routes = [np.array([[1.,2.], [3.,4.]]), np.empty((0, 2)),
                  np.array([[8.,9.]])]
        self.assertIs(maskProcessing.split_position_routes(routes, 1), routes)

    def test_uneven_split_preserves_order_repeats_and_total(self):
        routes = [np.array([[1.,2.], [3.,4.], [1.,2.]]), np.empty((0, 2)),
                  np.array([[5.,6.], [7.,8.], [9.,10.], [5.,6.], [7.,8.]])]
        sets = maskProcessing.split_position_routes(routes, 3)
        self.assertEqual([len(part) for part in sets], [3, 3, 2])
        np.testing.assert_array_equal(np.concatenate(sets),
                                      np.concatenate(routes))

    def test_large_split(self):
        xy = np.arange(80006, dtype=float).reshape(-1, 2)
        sets = maskProcessing.split_position_routes([xy[:10000], xy[10000:]], 4)
        self.assertEqual([len(part) for part in sets], [10001, 10001, 10001, 10000])
        np.testing.assert_array_equal(np.concatenate(sets), xy)

    def test_empty_and_invalid_sets(self):
        self.assertEqual(maskProcessing.split_position_routes([np.empty((0, 2))], 2), [])
        for k in (0, -1, 1.5, True, 3):
            with self.subTest(k=k), self.assertRaises(ValueError):
                maskProcessing.split_position_routes([np.array([[1.,2.], [3.,4.]])], k)


class MakeMaskExportTests(unittest.TestCase):
    def setUp(self):
        from storm_control.steve import steve
        self.steve = steve
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.window = mock.Mock()
        self.window.snapshot_directory = self.directory.name
        self.added = []
        self.window.positions.addPositions.side_effect = lambda points: self.added.extend(
            (point.x_um, point.y_um, *values) for point, *values in points)
        self.preview = SimpleNamespace(target_fov_um=np.array([10.,10.]))
        self.routes = [
            np.array([[1.,1.], [1.,2.], [1.,3.], [1.,1.], [1.,2.]]),
            np.array([[10.,5.], [9.,5.], [10.,5.]])]
        self.masks = [object(), object()]

    def run_finish(self, options, routes=None, masks=None, reprompt=None):
        if routes is None:
            routes = self.routes
        if masks is None:
            masks = self.masks
        with mock.patch.object(self.steve.maskEditor, "get_export_options",
                               return_value=options) as prompt, mock.patch.object(
                self.steve.QtWidgets.QInputDialog, "getInt", return_value=reprompt) as retry, mock.patch.object(
                maskProcessing, "candidate_positions", side_effect=routes) as select, mock.patch.object(
                maskProcessing, "order_positions", side_effect=routes) as order:
            self.steve.Window.finishMaskSession(self.window, masks, self.preview)
            self.retry = retry
            return prompt, select, order

    def get_files(self):
        names = sorted(os.listdir(self.directory.name))
        result = {}
        for name in names:
            with open(os.path.join(self.directory.name, name)) as handle:
                result[name] = [tuple(map(float, line.split(","))) for line in handle]
        return result

    def test_default_preserves_per_mask_files_and_route_order(self):
        prompt, select, order = self.run_finish((1, None))
        self.assertEqual(prompt.call_count, 1)
        self.assertEqual(order.call_count, 2)
        files = self.get_files()
        self.assertEqual(files, {"pos_1.txt": list(map(tuple, self.routes[0])),
                                 "pos_2.txt": list(map(tuple, self.routes[1]))})
        self.assertEqual(self.added, [(x,y,None) for x,y in np.concatenate(self.routes)])

    def test_three_sets_writes_balanced_consecutive_files(self):
        prompt, select, order = self.run_finish((3, None))
        files = self.get_files()
        self.assertEqual(list(files), ["pos_1.txt", "pos_2.txt", "pos_3.txt"])
        self.assertEqual([len(rows) for rows in files.values()], [3,3,2])
        self.assertEqual([xy for rows in files.values() for xy in rows],
                         list(map(tuple, np.concatenate(self.routes))))
        self.assertEqual(self.added, [(x,y,None) for x,y in np.concatenate(self.routes)])

    @staticmethod
    def calibration(path):
        x, y = np.indices((6, 6)).reshape(2, -1).astype(float)
        z = 73 + 0.12*x*x + 2*x*y - y
        offset = -4.1234 + 0.01*y*y - 0.005*x*y
        z[0], offset[2] = 1000, 100   # Independent outliers.
        z[3], offset[4] = np.nan, np.nan
        np.savetxt(path, np.column_stack((x, y, z, offset)), delimiter=",")
        return maskFocus.MaskFocus(path, -0.6)

    def test_four_column_split_keeps_filenames_order_and_precision(self):
        with tempfile.TemporaryDirectory() as controls:
            model = self.calibration(os.path.join(controls, "control.txt"))
            self.run_finish((3, model))
        files = self.get_files()
        self.assertEqual(list(files), ["pos_1.txt", "pos_2.txt", "pos_3.txt"])
        self.assertEqual([len(rows) for rows in files.values()], [3, 3, 2])
        expected = [(x, y, round(0.12*x*x + 2*x*y - y, 1),
                     round(-4.7234 + 0.01*y*y - 0.005*x*y, 4))
                    for x, y in np.concatenate(self.routes)]
        self.assertEqual([row for rows in files.values() for row in rows], expected)
        self.assertEqual(self.added, expected)
        with open(os.path.join(self.directory.name, "pos_1.txt")) as handle:
            self.assertEqual(handle.readline(), "1.00,1.00,1.1,-4.7184\n")

    def test_bad_calibration_is_rejected(self):
        path = os.path.join(self.directory.name, "control.txt")
        for data in (np.ones((10, 2)), np.ones((5, 4)),
                     np.tile(np.arange(10).reshape(-1, 1), (1, 4))):
            np.savetxt(path, data, delimiter=",")
            with self.assertRaises(ValueError):
                maskFocus.MaskFocus(path, -0.6)
        with self.assertRaisesRegex(ValueError, "finite"):
            maskFocus.MaskFocus(path, "nan")

    def test_origin_subtraction_and_custom_global_offset(self):
        path = os.path.join(self.directory.name, "control.txt")
        self.calibration(path)
        model = maskFocus.MaskFocus(path, 0.125)
        result = model.extend(np.zeros((1, 2)), os.path.join(self.directory.name, "pos_1.txt"))
        np.testing.assert_array_equal(result, [[0., 0., 0., -3.9984]])

    def test_calibration_collision_does_not_overwrite_earlier_files(self):
        model = self.calibration(os.path.join(self.directory.name, "pos_2.txt"))
        with self.assertRaisesRegex(ValueError, "also an output"):
            self.run_finish((1, model))
        self.assertEqual(os.listdir(self.directory.name), ["pos_2.txt"])
        self.assertEqual(self.added, [])

    def test_cancel_does_not_start_routing_save_or_add(self):
        prompt, select, order = self.run_finish(None)
        select.assert_not_called()
        order.assert_not_called()
        self.assertFalse(self.get_files())
        self.assertEqual(self.added, [])

    def test_too_many_sets_reprompts_without_reoptimizing(self):
        prompt, select, order = self.run_finish((9, None), reprompt=(2, True))
        self.assertEqual(prompt.call_count, 1)
        self.assertEqual(self.retry.call_count, 1)
        self.assertEqual(self.retry.call_args.args[5], 8)
        self.assertEqual(order.call_count, 2)
        self.assertEqual([len(rows) for rows in self.get_files().values()], [4,4])

    def test_no_mask_does_not_prompt(self):
        prompt, select, order = self.run_finish(None, routes=[], masks=[])
        prompt.assert_not_called()
        self.assertFalse(self.get_files())
        self.assertEqual(self.added, [])

    def test_reprompt_cancel_does_not_write_files(self):
        self.run_finish((100, None), reprompt=(1, False))
        self.assertFalse(self.get_files())
        self.assertEqual(self.added, [])


if __name__ == "__main__":
    unittest.main()
