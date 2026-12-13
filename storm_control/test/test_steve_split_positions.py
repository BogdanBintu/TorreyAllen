"""Position splitting and the Make Mask export callback, without a microscope."""

import os
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

from storm_control.steve import maskProcessing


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
            (point.x_um, point.y_um, z) for point, z in points)
        self.preview = SimpleNamespace(target_fov_um=np.array([10.,10.]))
        self.routes = [
            np.array([[1.,1.], [1.,2.], [1.,3.], [1.,1.], [1.,2.]]),
            np.array([[10.,5.], [9.,5.], [10.,5.]])]
        self.masks = [object(), object()]

    def run_finish(self, dialog_responses, routes=None, masks=None):
        if routes is None:
            routes = self.routes
        if masks is None:
            masks = self.masks
        with mock.patch.object(self.steve.QtWidgets.QInputDialog, "getInt",
                               side_effect=dialog_responses) as prompt, mock.patch.object(
                maskProcessing, "candidate_positions", side_effect=routes) as select, mock.patch.object(
                maskProcessing, "order_positions", side_effect=routes) as order:
            self.steve.Window.finishMaskSession(self.window, masks, self.preview)
            return prompt, select, order

    def get_files(self):
        names = sorted(os.listdir(self.directory.name))
        result = {}
        for name in names:
            with open(os.path.join(self.directory.name, name)) as handle:
                result[name] = [tuple(map(float, line.split(","))) for line in handle]
        return result

    def test_default_preserves_per_mask_files_and_route_order(self):
        prompt, select, order = self.run_finish([(1, True)])
        self.assertEqual(prompt.call_args.args[3], 1)
        self.assertEqual(prompt.call_count, 1)
        self.assertEqual(order.call_count, 2)
        files = self.get_files()
        self.assertEqual(files, {"pos_1.txt": list(map(tuple, self.routes[0])),
                                 "pos_2.txt": list(map(tuple, self.routes[1]))})
        self.assertEqual(self.added, [(x,y,None) for x,y in np.concatenate(self.routes)])

    def test_three_sets_writes_balanced_consecutive_files(self):
        prompt, select, order = self.run_finish([(3, True)])
        files = self.get_files()
        self.assertEqual(list(files), ["pos_1.txt", "pos_2.txt", "pos_3.txt"])
        self.assertEqual([len(rows) for rows in files.values()], [3,3,2])
        self.assertEqual([xy for rows in files.values() for xy in rows],
                         list(map(tuple, np.concatenate(self.routes))))
        self.assertEqual(self.added, [(x,y,None) for x,y in np.concatenate(self.routes)])

    def test_cancel_does_not_start_routing_save_or_add(self):
        prompt, select, order = self.run_finish([(1, False)])
        select.assert_not_called()
        order.assert_not_called()
        self.assertFalse(self.get_files())
        self.assertEqual(self.added, [])

    def test_too_many_sets_reprompts_without_reoptimizing(self):
        prompt, select, order = self.run_finish([(9, True), (2, True)])
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(prompt.call_args.args[5], 8)
        self.assertEqual(order.call_count, 2)
        self.assertEqual([len(rows) for rows in self.get_files().values()], [4,4])

    def test_no_mask_does_not_prompt(self):
        prompt, select, order = self.run_finish([], routes=[], masks=[])
        prompt.assert_not_called()
        self.assertFalse(self.get_files())
        self.assertEqual(self.added, [])

    def test_reprompt_cancel_does_not_write_files(self):
        self.run_finish([(100, True), (1, False)])
        self.assertFalse(self.get_files())
        self.assertEqual(self.added, [])


if __name__ == "__main__":
    unittest.main()
