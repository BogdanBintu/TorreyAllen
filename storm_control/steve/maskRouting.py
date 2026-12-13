"""Moore-curve seeds and bounded, spatial-candidate penalized 3-opt tours.

All distances are in stage microns. Rank occupied cells directly, rather than
allocating a padded square or a dense pairwise distance matrix.
"""

import numpy as np
from scipy.spatial import cKDTree


def _hilbert_ranks(x, y, side):
    x, y = np.array(x, dtype=np.int64, copy=True), np.array(y, dtype=np.int64, copy=True)
    ranks = np.zeros_like(x)
    s = side // 2
    while s:
        rx = (x & s) != 0
        ry = (y & s) != 0
        ranks += s * s * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))
        reflect = rx & ~ry
        x[reflect] = s - 1 - x[reflect]
        y[reflect] = s - 1 - y[reflect]
        swap = ~ry
        x[swap], y[swap] = y[swap], x[swap]
        s //= 2
    return ranks


def moore_ranks(cells):
    """Ranks on a closed Moore curve covering a power-of-two square.

    Four rotated Hilbert quadrants join across shared edges, including the
    final-to-first edge. Unoccupied cells simply do not appear in the tour.
    """
    cells = np.asarray(cells, dtype=np.int64)
    if not len(cells):
        return np.empty(0, dtype=np.int64)
    if np.any(cells < 0):
        raise ValueError("Moore grid coordinates must be nonnegative")
    side = 1 << int(int(cells.max()).bit_length())
    if side == 1:
        return np.zeros(len(cells), dtype=np.int64)
    if side > (1 << 31):
        raise ValueError("Mask grid is too large to rank safely")
    half = side // 2
    x, y = cells.T
    right, upper = x >= half, y >= half
    quadrant = np.where(right, np.where(upper, 2, 3), upper.astype(np.int64))
    lx, ly = x % half, y % half
    hx = np.where(right, half - 1 - ly, ly)
    hy = np.where(right, lx, half - 1 - lx)
    return quadrant * (half * half) + _hilbert_ranks(hx, hy, half)


def _grid_geometry(xy, grid_step_um):
    """Use actual mask lattice spacing; infer a lattice for older callers."""
    origin = xy.min(axis=0)
    if grid_step_um is None:
        differences = [np.diff(np.unique(xy[:, axis])) for axis in range(2)]
        positive = [d[d > 1.0e-9] for d in differences]
        available = [d.min() for d in positive if len(d)]
        default = min(available) if available else 1.0
        step = np.array([d.min() if len(d) else default for d in positive])
    else:
        step = np.broadcast_to(np.asarray(grid_step_um, dtype=float), (2,)).copy()
    if not np.isfinite(step).all() or np.any(step <= 0):
        raise ValueError("Mask grid spacing must be finite and positive")
    scaled = (xy - origin) / step
    if not np.isfinite(scaled).all() or scaled.max() >= (1 << 31):
        raise ValueError("Mask grid coordinates are too large to rank safely")
    cells = np.rint(scaled).astype(np.int64)
    on_lattice = np.allclose(scaled, cells, rtol=0.0, atol=1.0e-5)
    if not on_lattice:
        if grid_step_um is not None:
            raise ValueError("Mask positions do not match the supplied acquisition grid")
        # A caller with non-grid positions still gets a locality-preserving
        # Moore seed in ordinal coordinates, refined using true XY distances.
        cells = np.column_stack([np.unique(xy[:, axis], return_inverse=True)[1]
                                 for axis in range(2)])
    # No distinct edge can be shorter than min(step) on an exact lattice.
    # If duplicate/irregular points exist, use no lower bound.
    distinct = len(np.unique(cells, axis=0)) == len(cells)
    bound = float(step.min()) if on_lattice and distinct else 0.0
    return cells, step, bound


class PenalizedDistance:
    """Length plus a quadratic surcharge for moves longer than one grid hop."""

    def __init__(self, xy, hop_um, weight=4.0):
        self.xy = xy
        self.hop = float(hop_um)
        self.weight = float(weight)

    def lengths(self, a, b):
        delta = self.xy[a] - self.xy[b]
        return np.hypot(delta[..., 0], delta[..., 1])

    def __call__(self, a, b):
        distance = self.lengths(a, b)
        excess = np.maximum(distance - self.hop, 0.0)
        return distance + self.weight * excess * excess / self.hop

    def tour_cost(self, order):
        return float(np.sum(self(order, np.roll(order, -1))))


def _moore_seeds(cells, cost):
    """Rank distinct cycles from eight orientations, all Moore curves."""
    xmax, ymax = cells.max(axis=0)
    seeds, seen = [], set()
    for swap in (False, True):
        for flip_x in (False, True):
            for flip_y in (False, True):
                x = xmax - cells[:, 0] if flip_x else cells[:, 0]
                y = ymax - cells[:, 1] if flip_y else cells[:, 1]
                oriented = np.column_stack((y, x) if swap else (x, y))
                order = np.argsort(moore_ranks(oriented), kind="stable")
                # A rotation or reversal of the same cycle is redundant.
                canonical = np.roll(order, -int(np.flatnonzero(order == 0)[0]))
                if len(canonical) > 2 and canonical[1] > canonical[-1]:
                    canonical = np.concatenate((canonical[:1], canonical[:0:-1]))
                key = canonical.tobytes()
                if key not in seen:
                    seen.add(key)
                    seeds.append((cost.tour_cost(order), order))
    return sorted(seeds, key=lambda item: item[0])


def moore_seed(cells, cost):
    """Return the lowest-cost unrefined Moore cycle."""
    return _moore_seeds(cells, cost)[0][1]


def penalized_three_opt(order, cost, min_edge=0.0, neighbors=12, passes=4):
    """Candidate-restricted 2-opt and genuine 3-opt on a cyclic tour.

    The candidates are spatial neighbors of the two endpoints of each cut
    edge. Evaluate all four reconnections that change all three edges, and
    2-opt separately. Accept only a strict reduction in penalized distance.
    The degree and sweep count are bounded regardless of mask size; no
    large-mask serpentine fallback, all-pairs edge list, or cubic search.
    """
    tour = np.array(order, dtype=np.int64, copy=True)
    n = len(tour)
    if n < 4:
        return tour
    nn = cKDTree(cost.xy).query(cost.xy, k=min(neighbors + 1, n))[1]
    pos = np.empty(n, dtype=np.int64)
    pos[tour] = np.arange(n)
    epsilon = max(1.0e-9, cost.hop * 1.0e-9)

    for _ in range(passes):
        lengths = cost.lengths(tour, np.roll(tour, -1))
        # On a complete square-grid Moore cycle every edge is already a
        # shortest possible edge. No strictly improving reconnection exists.
        anchors = tour[np.argsort(-lengths, kind="stable")].copy()
        if np.all(lengths <= min_edge + epsilon):
            break
        improved = False
        for vertex in anchors:
            i = int(pos[vertex])
            a0, b0 = tour[i], tour[(i + 1) % n]
            if cost.lengths(a0, b0) <= min_edge + epsilon:
                continue
            near = pos[np.concatenate((nn[a0], nn[b0]))]
            pool = np.unique(np.concatenate((near, (near - 1) % n,
                                              [(i - 2) % n, (i + 2) % n])))
            pool = pool[pool != i]
            if not len(pool):
                continue

            # Standard 2-opt: reverse one segment between nonadjacent cuts.
            cuts = pool[(np.abs(pool - i) > 1) & (np.abs(pool - i) < n - 1)]
            gain, move = epsilon, None
            if len(cuts):
                c, d = tour[cuts], tour[(cuts + 1) % n]
                gains = cost(a0, b0) + cost(c, d) - cost(a0, c) - cost(b0, d)
                best = int(np.argmax(gains))
                if gains[best] > gain:
                    gain = float(gains[best])
                    l, r = sorted((i, int(cuts[best])))
                    move = (l, r, None, None)

            # Cut three nonadjacent edges, then splice their two interior
            # segments P and Q in either order and orientation. The four
            # variants below replace all three cut edges (not just 2-opt).
            if n >= 6 and len(pool) >= 2:
                jj, kk = np.triu_indices(len(pool), k=1)
                triples = np.sort(np.column_stack((np.full(len(jj), i),
                                                   pool[jj], pool[kk])), axis=1)
                l, m, r = triples.T
                valid = (m - l > 1) & (r - m > 1) & (n + l - r > 1)
                l, m, r = l[valid], m[valid], r[valid]
                if len(l):
                    a, b = tour[l], tour[(l + 1) % n]
                    c, d = tour[m], tour[(m + 1) % n]
                    e, f = tour[r], tour[(r + 1) % n]
                    old = cost(a, b) + cost(c, d) + cost(e, f)
                    # P reversed/Q reversed; Q/P; Q reversed/P;
                    # Q/P reversed.
                    for variant, new in enumerate((
                            cost(a, c) + cost(b, e) + cost(d, f),
                            cost(a, d) + cost(e, b) + cost(c, f),
                            cost(a, e) + cost(d, b) + cost(c, f),
                            cost(a, d) + cost(e, c) + cost(b, f))):
                        gains = old - new
                        best = int(np.argmax(gains))
                        if gains[best] > gain:
                            gain = float(gains[best])
                            move = (int(l[best]), int(r[best]), int(m[best]), variant)

            if move is None:
                continue
            l, r, m, variant = move
            if m is None:
                tour[l + 1:r + 1] = tour[l + 1:r + 1][::-1]
            else:
                p, q = tour[l + 1:m + 1], tour[m + 1:r + 1]
                replacement = (np.concatenate((p[::-1], q[::-1])) if variant == 0 else
                               np.concatenate((q, p)) if variant == 1 else
                               np.concatenate((q[::-1], p)) if variant == 2 else
                               np.concatenate((q, p[::-1])))
                tour[l + 1:r + 1] = replacement
            pos[tour[l + 1:r + 1]] = np.arange(l + 1, r + 1)
            improved = True
        if not improved:
            break
    return tour


def optimize_route(xy, grid_step_um=None):
    """Return a permutation of every point, with Moore seeds and 3-opt."""
    if not len(xy):
        return np.empty(0, dtype=np.int64)
    cells, step, min_edge = _grid_geometry(xy, grid_step_um)
    cost = PenalizedDistance(xy, step.max())
    seeds = _moore_seeds(cells, cost)
    best_cost, best = seeds[0]
    # A seed with slightly higher initial cost can refine to a much better
    # route around a hole or a narrow neck. Try up to three distinct Moore
    # orientations, keeping the lowest penalized cost.
    for _, seed in seeds[:3]:
        if best_cost <= len(xy) * min_edge + 1.0e-7 * cost.hop:
            break
        candidate = penalized_three_opt(seed, cost, min_edge)
        value = cost.tour_cost(candidate)
        if value < best_cost:
            best_cost, best = value, candidate
    return best
