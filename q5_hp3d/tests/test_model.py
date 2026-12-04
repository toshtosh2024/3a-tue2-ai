from collections import Counter

import numpy as np
import pytest

from lattice import DIRECTIONS, ROTATIONS, Scorer, crossover, decode, encode, mutate, random_walk
from moves import CORNER, CRANK, END, END_PULL, PULL, descriptors, next_neighbor, propose
from sequences import BENCHMARKS, HINT20, expand


def reference(sequence, points):
    coords = [tuple(p) for p in points]
    contacts = sum(sequence[i] == sequence[j] == "H" and
                   sum(abs(a-b) for a, b in zip(coords[i], coords[j])) == 1
                   for i in range(len(coords)) for j in range(i + 2, len(coords)))
    return -contacts, len(coords) - len(set(coords))


def assert_valid(coords):
    assert len(set(map(tuple, coords))) == len(coords)
    assert (np.abs(np.diff(coords, axis=0)).sum(axis=1) == 1).all()


def test_sequences_and_nested_parser():
    targets = [-32, -34, -34, -33, -32, -32, -32, -31, -34, -33]
    for i, target in enumerate(targets, 1):
        problem = BENCHMARKS[f"H{i}"]
        assert (len(problem.sequence), problem.target) == (48, target)
    for length in (36, 48, 64):
        problem = BENCHMARKS[f"UM{length}"]
        assert (len(problem.sequence), problem.target) == (length, None)
    assert len({p.sequence for p in BENCHMARKS.values()}) == 15
    assert BENCHMARKS["H1"].sequence == "HPHHPPHHHHPHHHPPHHPPHPHHHPHPHHPPHHPPPHPPPPPPPPHH"
    assert BENCHMARKS["H10"].sequence == "PHHPPPPPPHHPPPHHHPHPPHPHHPPHPPHPPHHPPHHHHHHHPPHH"
    assert expand(HINT20) == BENCHMARKS["easy20"].sequence
    assert len(expand(HINT20)) == 20
    assert expand("((P2H2)2H)2P10") == ("PPHHPPHHH" * 2 + "P" * 10)


@pytest.mark.parametrize("text", ["", "()", "(HP", "PH)", "H0", "2P", "(P)X"])
def test_invalid_expression(text):
    with pytest.raises(ValueError):
        expand(text)


def test_square_straight_and_false_contact():
    score = Scorer("HHHH")
    assert score(decode(np.array([0, 2, 1]))) == (-1, 0)
    assert score(decode(np.array([0, 0, 0]))) == (0, 0)
    # r[0]-r[3]=(0,-1,2); the supplied sample mistakes it for a unit bond.
    assert Scorer("HPPH")(decode(np.array([2, 5, 5]))) == (0, 0)


def test_score_matches_quadratic_oracle_with_repeated_visits():
    rng = np.random.default_rng(347)
    sequence = BENCHMARKS["easy20"].sequence
    score = Scorer(sequence)
    for _ in range(80):
        coords = decode(rng.integers(6, size=19)) + rng.integers(-100, 100, size=3)
        assert score(coords) == reference(sequence, coords)
    assert not score.visits.any()
    assert not score.hcount.any()


def test_symmetries_and_roundtrip():
    rng = np.random.default_rng(120)
    seq = BENCHMARKS["easy20"].sequence
    genes = random_walk(len(seq), rng)
    coords = decode(genes)
    score = Scorer(seq)
    expected = score(coords)
    assert len(set(map(tuple, ROTATIONS))) == 24
    for rotation in ROTATIONS:
        matrix = DIRECTIONS[rotation[::2]]
        assert round(np.linalg.det(matrix)) == 1
        rotated = coords @ matrix
        assert np.array_equal(decode(rotation[genes]), rotated)
        assert np.array_equal(encode(rotated + 14), rotation[genes])
        assert score(rotated) == score(rotated * np.array([-1, 1, 1])) == expected
    assert Scorer(seq[::-1])(coords[::-1]) == expected


def test_random_moves_1000_successes_per_family():
    rng = np.random.default_rng(5632)
    count = Counter()
    n = 16
    moves = descriptors(n)
    kinds = (END, CORNER, CRANK, PULL, END_PULL)
    available = {k: np.flatnonzero(moves[:, 0] == k) for k in kinds}
    for _ in range(10000):
        coords = decode(random_walk(n, rng))
        assert_valid(coords)
        for kind in kinds:
            if count[kind] < 1000:
                candidate, _ = next_neighbor(coords, moves, rng.permutation(available[kind]), 0)
                if candidate is not None:
                    assert_valid(candidate)
                    assert not np.array_equal(candidate, coords)
                    count[kind] += 1
        if all(count[k] == 1000 for k in kinds):
            break
    assert [count[k] for k in kinds] == [1000] * 5


def test_propagated_pull_in_both_directions():
    chain = decode(np.zeros(7, dtype=np.int32))
    for points in (chain, chain[::-1].copy()):
        out = propose(points, np.array([PULL, 2, 1, 2, 0]))
        assert_valid(out)
        assert np.array_equal(out[:2], points[:2])
        assert np.array_equal(out[4:], points[2:-2])


def test_crossover_and_mutation():
    rng = np.random.default_rng(72)
    for _ in range(100):
        parent, donor = (random_walk(20, rng) for _ in range(2))
        original = parent.copy()
        child = crossover(parent, donor, rng)
        assert_valid(decode(child))
        mutant = mutate(parent, rng, retries=2)
        assert ((mutant >= 0) & (mutant < 6)).all()
        assert np.array_equal(original, parent)
