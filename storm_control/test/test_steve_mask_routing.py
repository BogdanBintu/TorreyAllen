"""Steve Make Mask route ordering; no GUI, stage, or camera required."""

import unittest

import numpy as np

from storm_control.steve import maskProcessing, maskRouting


def closed_lengths(xy):
    delta = xy - np.roll(xy, -1, axis=0)
    return np.hypot(delta[:, 0], delta[:, 1])


class MaskRoutingTests(unittest.TestCase):
    def test_moore_curve_is_a_closed_unit_hop_cycle(self):
        for side in (2, 4, 8, 16, 32):
            with self.subTest(side=side):
                cells = np.array([(x, y) for x in range(side) for y in range(side)])
                ranks = maskRouting.moore_ranks(cells)
                np.testing.assert_array_equal(np.sort(ranks), np.arange(len(cells)))
                np.testing.assert_array_equal(closed_lengths(cells[np.argsort(ranks)]),
                                              np.ones(len(cells)))

    def test_rank_sparse_grid_without_allocating_full_square(self):
        cells = np.array([[0, 0], [1000000, 5], [5, 1000000], [1000000, 1000000]])
        ranks = maskRouting.moore_ranks(cells)
        self.assertEqual(len(set(ranks)), 4)

    def test_no_large_mask_serpentine_bypass(self):
        # Old code skipped optimization at 251+ FOVs, and would leave this
        # 32-by-32 grid in its original serpentine order.
        cells = np.array([(x, y) for x in range(32)
                          for y in (range(32) if x % 2 == 0 else range(31, -1, -1))],
                         dtype=float)
        route = maskProcessing.order_positions(cells, grid_step_um=1.0)
        self.assertEqual(len(route), len(cells) + 2)
        self.assertFalse(np.array_equal(route[:-2], cells))
        self.assertEqual(set(map(tuple, route[:-2])), set(map(tuple, cells)))
        np.testing.assert_array_equal(route[-2:], route[:2])
        np.testing.assert_array_equal(closed_lengths(route[:-2]), np.ones(len(cells)))

    def test_irregular_mask_keeps_all_fields_and_reduces_long_jumps(self):
        n = 64
        mask = np.zeros((n, n), dtype=bool)
        for x in range(n):
            for y in range(n):
                mask[x, y] = ((x-n*.5)**2 + (y-n*.5)**2 < (n*.49)**2
                              and not (n*.35 < x < n*.7 and y < n*.65)
                              and (x+y) % 11 != 0)
        mosaic = maskProcessing.MaskMosaic(
            image=mask.astype(float), pixel_size_um=1.0,
            origin_um=np.array([-100.0, 120.0]), extent_um=np.array([n, n]),
            target_fov_um=np.array([1.0, 1.0]), source_shape=(1, 1),
            source_pixel_size_um=1.0, downsample=1, contrast_limits=(0.0, 1.0))
        xy = maskProcessing.candidate_positions(mask, mosaic, overlap=1.0)
        route = maskProcessing.order_positions(xy, grid_step_um=mosaic.target_fov_um)
        self.assertGreater(len(xy), 250)
        self.assertEqual(len(route), len(xy)+2)
        self.assertEqual(len(set(map(tuple, route[:-2]))), len(xy))
        self.assertEqual(set(map(tuple, route[:-2])), set(map(tuple, xy)))
        np.testing.assert_array_equal(route[-2:], route[:2])
        before, after = closed_lengths(xy), closed_lengths(route[:-2])
        self.assertLess(after.max(), before.max() / 4.0)
        self.assertLess(after.sum(), before.sum())
        self.assertLessEqual(after.max(), 3.0)

    def test_penalized_three_opt_can_escape_two_opt_local_minimum(self):
        # A small fixture whose route is a strict 2-opt local minimum under
        # this objective but for which a genuine three-edge change improves it.
        xy = np.array([[2,19], [18,24], [15,12], [13,15], [5,16],
                       [20,21], [6,0], [2,24], [23,1], [17,22]], dtype=float)
        original = np.array([0,4,3,6,8,2,5,1,9,7])
        cost = maskRouting.PenalizedDistance(xy, 4.0)
        before = cost.tour_cost(original)
        for i in range(len(original)):
            for j in range(i+2, len(original)):
                candidate = original.copy()
                candidate[i+1:j+1] = candidate[i+1:j+1][::-1]
                self.assertGreaterEqual(cost.tour_cost(candidate), before - 1.e-8)
        route = maskRouting.penalized_three_opt(original, cost)
        self.assertEqual(set(route), set(original))
        self.assertLess(cost.tour_cost(route), before)

    def test_large_concave_mask_uses_multiple_moore_seeds(self):
        # The cheapest unrefined Moore orientation alone can leave a long
        # jump across this concavity. Refining alternative Moore seeds
        # avoids that local minimum without reverting to a snake route.
        n = 100
        xy = np.array([(x, y) for x in range(n)
                       for y in (range(n) if x % 2 == 0 else range(n-1, -1, -1))
                       if (x-n*.5)**2 + (y-n*.5)**2 < (n*.49)**2
                       and not (n*.35 < x < n*.7 and y < n*.65)
                       and (x+y) % 11 != 0], dtype=float)
        route = maskRouting.optimize_route(xy, grid_step_um=1.0)
        self.assertGreater(len(xy), 4500)
        np.testing.assert_array_equal(np.sort(route), np.arange(len(xy)))
        self.assertLessEqual(closed_lengths(xy[route]).max(), 3.0)

    def test_refinement_cannot_increase_penalized_cost(self):
        rng = np.random.default_rng(103)
        for n in (8, 50, 300):
            xy = rng.uniform(-200, 200, (n, 2))
            seed = rng.permutation(n)
            cost = maskRouting.PenalizedDistance(xy, 10.0)
            route = maskRouting.penalized_three_opt(seed, cost)
            np.testing.assert_array_equal(np.sort(route), np.arange(n))
            self.assertLessEqual(cost.tour_cost(route), cost.tour_cost(seed) + 1.e-7)

    def test_preserve_anisotropic_geometry_and_start(self):
        xy = np.array([(10 + 2*x, -250.0 + 3*y)
                       for x in range(8) for y in range(16) if (x+y)%3 != 0])
        start = (24.0, -205.0)
        route = maskProcessing.order_positions(xy, start=start, grid_step_um=(2.0, 3.0))
        np.testing.assert_array_equal(route[0], xy[np.argmin(np.sum((xy-start)**2, axis=1))])
        self.assertEqual(set(map(tuple, route[:-2])), set(map(tuple, xy)))

    def test_empty_and_singleton_masks(self):
        self.assertEqual(maskProcessing.order_positions([]).shape, (0, 2))
        np.testing.assert_array_equal(maskProcessing.order_positions([[1., 2.]]),
                                      [[1., 2.], [1., 2.]])

    def test_nonfinite_positions_and_invalid_spacing_are_rejected(self):
        with self.assertRaises(ValueError):
            maskProcessing.order_positions([[1.0, np.nan]])
        with self.assertRaises(ValueError):
            maskProcessing.order_positions([[1.0, 2.0]], grid_step_um=0.0)


if __name__ == "__main__":
    unittest.main()
