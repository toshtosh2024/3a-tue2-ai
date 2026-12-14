"""Guard against survivor bias and invalid recorded solutions."""
import json
from pathlib import Path

import pytest

from verify_report import crossing, verify


def test_first_attainment_uses_all_runs_not_successful_subset():
    first = dict(E=-5, evals=10, generation=0, seconds=.9)
    late = dict(E=-7, evals=50, generation=5, seconds=2.)
    a = dict(target=-7, improvements=[first, late])
    b = dict(target=-7, improvements=[dict(first, E=-6)])
    c = dict(target=-7, improvements=[])
    assert crossing([a, b, c], 0) == (1, None, None, None)
    assert crossing([a, b, c], 1) == (2, 50, 5, 2.)
    assert crossing([a, c], 2) == (1, 10, 0, .9)


def test_saved_solution_and_history_are_independently_checked():
    path = Path(__file__).resolve().parents[1] / "results/strict.jsonl"
    with path.open() as source:
        row = json.loads(next(source))
    verify(row)
    with pytest.raises(ValueError, match="energy"):
        verify(dict(row, best_E=row["best_E"] - 1))
    with pytest.raises(ValueError, match="walk"):
        verify(dict(row, best_coords=[row["best_coords"][0]] * len(row["sequence"])))
    with pytest.raises(ValueError, match="history"):
        verify(dict(row, improvements=[row["improvements"][0]] + row["improvements"]))
