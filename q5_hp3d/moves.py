"""Local moves on a cubic lattice. A proposal operates on a private copy."""
from functools import lru_cache

import numpy as np
from numba import njit

from lattice import DIRECTIONS, self_avoiding

END, CORNER, CRANK, PULL, END_PULL = range(5)


@lru_cache(maxsize=32)
def descriptors(n):
    """Rows are (move, residue, propagation direction, lattice direction, extra)."""
    rows = []
    for i, step in ((0, 1), (n - 1, -1)):
        for d in range(6):
            rows.append((END, i, step, d, 0))
            for e in range(6):
                if e != (d ^ 1):
                    rows.append((END_PULL, i, step, d, e))
    for i in range(1, n - 1):
        rows.append((CORNER, i, 0, 0, 0))
        for d in range(6):
            for step in (-1, 1):
                rows.append((PULL, i, step, d, 0))
            if i + 2 < n:
                rows.append((CRANK, i, 0, d, 0))
    return np.array(rows, dtype=np.int32)


@njit(cache=True)
def adjacent(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1]) + abs(a[2]-b[2]) == 1


@njit(cache=True)
def occupied(coords, point):
    for j in range(len(coords)):
        if (coords[j] == point).all():
            return True
    return False


@njit(cache=True)
def propose(coords, desc):
    kind, i, step, d, e = desc
    shift = DIRECTIONS[d]
    if kind == END:
        dest = coords[i + step] + shift
        if occupied(coords, dest):
            return None
        out = coords.copy()
        out[i] = dest
    elif kind == CORNER:
        dest = coords[i - 1] + coords[i + 1] - coords[i]
        if not adjacent(coords[i - 1], dest) or occupied(coords, dest):
            return None
        # A straight angle gives dest == coords[i].
        out = coords.copy()
        out[i] = dest
    elif kind == CRANK:
        a, b = coords[i - 1], coords[i + 2]
        if not adjacent(a, b):
            return None
        p, q = a + shift, b + shift
        if occupied(coords, p) or occupied(coords, q):
            return None
        out = coords.copy()
        out[i], out[i + 1] = p, q
    else:
        if kind == PULL:
            # L and C complete a square with i and its fixed neighbour.
            anchor = coords[i - step]
            if coords[i, d // 2] != anchor[d // 2]:
                return None
            dest, second = anchor + shift, coords[i] + shift
            if occupied(coords, dest):
                return None
            if occupied(coords, second) and not (second == coords[i + step]).all():
                return None
        else:
            # Two free cells from the old end, traversed in reverse by the new end.
            second = coords[i] + shift
            dest = second + DIRECTIONS[e]
            if occupied(coords, second) or occupied(coords, dest):
                return None
        out = coords.copy()
        out[i] = dest
        j = i + step
        if not adjacent(out[i], coords[j]):
            out[j] = second
            j += step
            while 0 <= j < len(coords) and not adjacent(out[j - step], coords[j]):
                out[j] = coords[j - 2 * step]
                j += step
    return out


@njit(cache=True)
def next_neighbor(coords, moves, order, cursor):
    while cursor < len(order):
        candidate = propose(coords, moves[order[cursor]])
        cursor += 1
        if candidate is not None and self_avoiding(candidate):
            return candidate, cursor
    return None, cursor


@njit(cache=True)
def _pairwise_sum(values):
    # Match NumPy's contiguous float64 sum, including rounding at rank ties.
    n = len(values)
    if n < 8:
        total = 0.
        for v in values:
            total += v
        return total
    if n > 128:
        mid = (n // 2) // 8 * 8
        return _pairwise_sum(values[:mid]) + _pairwise_sum(values[mid:])
    lanes = values[:8].copy()
    stop = n - n % 8
    for i in range(8, stop, 8):
        for k in range(8):
            lanes[k] += values[i + k]
    total = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
             ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7])))
    for i in range(stop, n):
        total += values[i]
    return total


@njit(cache=True)
def compactness(points, h):
    centre = np.zeros(3)
    count = 0
    for i in range(len(h)):
        if h[i]:
            count += 1
            for axis in range(3):
                centre[axis] += points[i, axis]
    if not count:
        return 0.
    centre /= count
    squares = np.empty(3 * count)
    k = 0
    for i in range(len(h)):
        if h[i]:
            for axis in range(3):
                delta = points[i, axis] - centre[axis]
                squares[k] = delta * delta
                k += 1
    return _pairwise_sum(squares)


def climb(coords, energy, evaluate, stopped, rng, steps, strategy, epsilon, h):
    """Return the best accepted phenotype, including an interrupted best sweep."""
    moves = descriptors(len(coords))

    current_rank = (energy, epsilon * compactness(coords, h) if epsilon else 0.)
    for _ in range(steps):
        if stopped():
            break
        order = rng.permutation(len(moves))
        cursor = 0
        best_rank, best_coords = current_rank, coords
        while cursor < len(order) and not stopped():
            candidate, cursor = next_neighbor(coords, moves, order, cursor)
            if candidate is None or stopped():
                break
            en, _ = evaluate(candidate)
            score = (en, epsilon * compactness(candidate, h) if epsilon else 0.)
            if score < best_rank:
                best_rank, best_coords = score, candidate
                if strategy == "first":
                    break
        if best_coords is coords:
            break
        coords, current_rank = best_coords, best_rank
    return coords, current_rank[0]
