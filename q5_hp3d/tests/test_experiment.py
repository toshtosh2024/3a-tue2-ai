from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from analyze import first_hit, summary
from ga import Config, Ledger, assess, run
from lattice import Scorer, decode, random_walk
from run_suite import SCHEMA, execute
from sequences import BENCHMARKS

SEQ = BENCHMARKS["easy20"].sequence


@pytest.mark.parametrize("strategy", ["first", "best"])
@pytest.mark.parametrize("epsilon", [0, .01])
def test_learning_and_inheritance(strategy, epsilon):
    rng = np.random.default_rng(289)
    config = Config(strategy=strategy, epsilon=epsilon, steps=5)
    improved = 0
    for _ in range(12):
        genes = random_walk(20, rng)
        for method in ("darwin", "baldwin", "lamarck"):
            ledger = Ledger(Scorer(SEQ), config, None)
            p = assess(genes, method, ledger, np.random.default_rng(65))
            assert p.learned <= p.innate
            assert p.collisions == 0
            if method == "lamarck":
                assert p.learned == ledger.scorer(decode(p.genes))[0]
                improved += p.learned < p.innate
            else:
                assert np.array_equal(p.genes, genes)
            if method == "darwin":
                assert ledger.evals == 1 and p.learned == p.innate
            else:
                assert ledger.evals > 1
    assert improved


def test_penalty_for_invalid_child():
    config = Config(penalty=37)
    ledger = Ledger(Scorer("HHHH"), config, -1)
    individual = assess(np.array([0, 1, 0]), "lamarck", ledger, np.random.default_rng(7))
    assert individual.collisions == 2
    assert individual.fitness == individual.innate + 74
    assert ledger.best_coords is None and ledger.evals == 1


def test_target_discovered_inside_best_improvement_sweep():
    ledger = Ledger(Scorer("HHHH"), Config(strategy="best", steps=4), -1)
    # An L-shaped chain with E=0 can make a square by moving its last end.
    genes = np.array([0, 2, 2], dtype=np.int32)
    p = assess(genes, "baldwin", ledger, np.random.default_rng(4))
    assert np.array_equal(p.genes, genes)
    assert p.innate == 0 and p.learned == -1
    assert ledger.stopped() == "target" and ledger.history[-1]["evals"] == ledger.evals > 1


@pytest.mark.parametrize("method", ["darwin", "baldwin", "lamarck", "partial"])
def test_exact_budget_and_independent_counter(method, monkeypatch):
    original = Scorer.__call__
    counted = []
    def measured(scorer, coords):
        value = original(scorer, coords)
        counted.append(value)
        return value
    monkeypatch.setattr(Scorer, "__call__", measured)
    result = run(SEQ, method, 8, Config(max_evals=43, population=6, elite=2), None)
    assert result["stop"] == "evals" and len(counted) == result["evals"] == 43
    assert result["best_E"] == min(e for e, k in counted if not k)
    assert original(Scorer(SEQ), np.array(result["best_coords"])) == (result["best_E"], 0)
    for h in result["improvements"]:
        assert counted[h["evals"] - 1] == (h["E"], 0)
    assert result["generations"][-1]["evals"] == 43


def test_generation_time_and_target_stops(monkeypatch):
    config = Config(max_gens=2, max_evals=None, population=4, elite=1)
    result = run(SEQ, "darwin", 0, config, None)
    assert result["stop"] == "gens" and result["evals"] == 10
    assert [g["generation"] for g in result["generations"]] == [0, 1, 2]
    hit = run(SEQ, "baldwin", 0, config, 0)
    assert hit["stop"] == "target" and hit["hit"]["evals"] == hit["evals"] == 1
    ticks = iter(np.arange(0., 4., .01))
    monkeypatch.setattr("ga.perf_counter", lambda: next(ticks))
    timed = run(SEQ, "baldwin", 0, replace(config, max_seconds=.10), None)
    assert timed["stop"] == "time" and timed["evals"] < 10


@pytest.mark.parametrize(("p", "other"), [(0, "baldwin"), (1, "lamarck")])
def test_partial_extremes(p, other):
    config = Config(max_evals=1500, writeback=p, population=6, steps=2)
    a, b = [run(SEQ, method, 32, config, None) for method in ("partial", other)]
    assert a["best_coords"] == b["best_coords"]
    assert [{k: v for k, v in g.items() if k != "seconds"} for g in a["generations"]] == [
        {k: v for k, v in g.items() if k != "seconds"} for g in b["generations"]]


def test_resume_recovers_partial_append_and_distinguishes_configs(tmp_path):
    path = tmp_path / "runs.jsonl"
    job = dict(schema=SCHEMA, config=asdict(Config(max_evals=4)), seed=3, name="easy20",
               sequence=SEQ, algorithm="darwin", target=-11, budget="evals")
    execute(path, [job, job], 1)
    first = path.read_bytes()
    with path.open("ab") as f:
        f.write(b'{"schema":')
    execute(path, [job], 1)
    assert path.read_bytes() == first
    execute(path, [dict(job, config=asdict(Config(max_evals=5))), job], 1)
    assert [json.loads(line)["evals"] for line in path.read_text().splitlines()] == [4, 5]


def test_empirical_hits_and_failure_denominator():
    event = dict(E=-8, evals=13, generation=2, seconds=.1)
    row = dict(improvements=[dict(event, E=-3, evals=1), event], best_E=-8, seconds=.2)
    failed = dict(row, improvements=[], best_E=-6)
    assert first_hit(row, -8) == event
    stats = summary([row, failed], -8)
    assert stats["success_rate"] == .5 and stats["hit_evals_median"] == 13
    assert summary([failed], -8)["hit_evals_median"] is None


def numpy_compactness(points, h):
    sites = points[h]
    return float(((sites - sites.mean(axis=0)) ** 2).sum()) if len(sites) else 0.


def test_compactness_matches_previous_numpy_rank_exactly():
    from moves import compactness

    rng = np.random.default_rng(64)
    for n in (2, 3, 8, 20, 36, 42, 43, 48, 64, 128):
        points = decode(rng.integers(6, size=n - 1)) + np.array([37, -15, 9])
        for h in (np.zeros(n, bool), np.ones(n, bool), rng.random(n) < .6):
            assert compactness(points, h) == numpy_compactness(points, h)


@pytest.mark.parametrize("strategy", ["first", "best"])
def test_compactness_preserves_search_trajectory(monkeypatch, strategy):
    config = Config(epsilon=.001, steps=4, max_evals=2000, population=6, strategy=strategy)
    def trajectory():
        row = run(SEQ, "lamarck", 16, config, None)
        for event in row["improvements"] + row["generations"]:
            event.pop("seconds")
        return row["best_coords"], row["improvements"], row["generations"]

    compiled = trajectory()
    monkeypatch.setattr("moves.compactness", numpy_compactness)
    assert trajectory() == compiled
