"""Geometry and reusable O(n) contact scorer for the simple cubic lattice."""
from itertools import permutations, product

import numpy as np
from numba import njit

DIRECTIONS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                       (0, 0, 1), (0, 0, -1)], dtype=np.int32)


def rotations():
    index = {tuple(v): i for i, v in enumerate(DIRECTIONS)}
    maps = []
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            matrix = np.eye(3, dtype=int)[list(perm)] * signs
            if round(np.linalg.det(matrix)) == 1:
                maps.append([index[tuple(v)] for v in DIRECTIONS @ matrix])
    return np.asarray(maps, dtype=np.int32)


ROTATIONS = rotations()


@njit(cache=True)
def decode(genes):
    coords = np.zeros((len(genes) + 1, 3), dtype=np.int32)
    for i, d in enumerate(genes):
        if d < 0 or d >= 6:
            raise ValueError("invalid direction")
        for a in range(3):
            coords[i + 1, a] = coords[i, a] + DIRECTIONS[d, a]
    return coords


@njit(cache=True)
def encode(coords):
    genes = np.empty(len(coords) - 1, dtype=np.int32)
    for i in range(len(genes)):
        for d in range(6):
            if (coords[i + 1] == coords[i] + DIRECTIONS[d]).all():
                genes[i] = d
                break
        else:
            raise ValueError("non-unit bond")
    return genes


@njit(cache=True)
def _score(coords, hydrophobic, visits, hcount):
    # Translate the first residue to the centre, including moves of the first end.
    offset = len(coords) + 1 - coords[0]
    energy = collisions = 0
    for i in range(len(coords)):
        x, y, z = coords[i] + offset
        collisions += int(visits[x, y, z] > 0)
        visits[x, y, z] += 1
        if hydrophobic[i]:
            for dx, dy, dz in DIRECTIONS:
                energy -= hcount[x + dx, y + dy, z + dz]
            if i and hydrophobic[i - 1]:
                energy += 1
            hcount[x, y, z] += 1
    for i in range(len(coords)):
        x, y, z = coords[i] + offset
        visits[x, y, z] = hcount[x, y, z] = 0
    return energy, collisions


class Scorer:
    """Input is a unit-bond walk of the specified length."""
    def __init__(self, sequence):
        self.h = np.array([a == "H" for a in sequence])
        self.visits = np.zeros((2 * len(sequence) + 3,) * 3, np.int32)
        self.hcount = np.zeros_like(self.visits)

    def __call__(self, coords):
        if len(coords) != len(self.h):
            raise ValueError("sequence and walk lengths differ")
        return _score(coords, self.h, self.visits, self.hcount)


def random_walk(n, rng):
    """Randomized depth-first growth. Backtracking resumes the unused choices."""
    path = [(0, 0, 0)]
    occupied = set(path)
    choices = [list(rng.permutation(6))]
    genes = []
    while len(path) < n:
        if not choices[-1]:
            choices.pop()
            occupied.remove(path.pop())
            genes.pop()
            continue
        direction = choices[-1].pop()
        dest = tuple(int(a + b) for a, b in zip(path[-1], DIRECTIONS[direction]))
        if dest not in occupied:
            path.append(dest)
            occupied.add(dest)
            genes.append(direction)
            choices.append(list(rng.permutation(6)))
    return np.array(genes, np.int32)


@njit(cache=True)
def self_avoiding(coords):
    occupied = set()
    for x, y, z in coords:
        point = (x, y, z)
        if point in occupied:
            return False
        occupied.add(point)
    return True


def crossover(left, right, rng):
    cut = int(rng.integers(1, len(left)))
    for rotation in rng.permutation(24):
        child = np.concatenate((left[:cut], ROTATIONS[rotation, right[cut:]]))
        if self_avoiding(decode(child)):
            return child
    return left.copy()


def mutate(parent, rng, retries):
    for _ in range(1 + retries):
        child = parent.copy()
        k = int(rng.integers(len(child)))
        if rng.random() < 0.5:
            child[k:] = ROTATIONS[rng.integers(24), child[k:]]
        else:
            child[k] = (child[k] + rng.integers(1, 6)) % 6
        if self_avoiding(decode(child)):
            break
    return child
