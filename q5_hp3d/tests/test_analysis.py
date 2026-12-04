import csv
from dataclasses import asdict
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

import analyze
from ga import Config
from sequences import BENCHMARKS


def trial(method, seed, energies, name="easy20"):
    events = [dict(E=e, generation=i, evals=1 + 10*i, seconds=.1 + i)
              for i, e in enumerate(energies)]
    generations = [dict(generation=i, complete=i < len(events) - 1,
                        innate_mean=-i, learned_mean=-2*i)
                   for i in range(len(events))]
    return dict(name=name, sequence=BENCHMARKS[name].sequence, target=BENCHMARKS[name].target,
                budget="evals", config=asdict(Config()), algorithm=method, seed=seed,
                run_id=f"{name}-{method}-{seed}", improvements=events, generations=generations,
                evals=events[-1]["evals"], seconds=events[-1]["seconds"], stop="evals",
                best_E=energies[-1])


def records(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def test_shared_thresholds_deduplication_and_tables(tmp_path, monkeypatch):
    a = trial("darwin", 0, [-1, -6, -8])
    b = trial("darwin", 1, [-2, -6])
    c = trial("lamarck", 0, [-4, -9])
    d = trial("baldwin", 0, [-2, -7], "UM48")
    main = tmp_path / "main.jsonl"
    other = tmp_path / "other.jsonl"
    main.write_text("".join(json.dumps(r) + "\n" for r in [a, b, a, c, d]))
    other.write_text(json.dumps(trial("partial", 0, [-4, -10])) + "\n")
    chosen = []
    monkeypatch.setattr(analyze, "plots", lambda groups, thresholds, directory, draw:
                        chosen.append((directory.name.split("_")[0], draw)))
    analyze.analyze([main, other], tmp_path, ["UM48"], split_by_input=True)
    assert sorted(chosen) == [("UM48", True), ("easy20", False), ("easy20", False)]
    root = tmp_path / "figures_main"
    stats = next(r for r in records(root / "summary.csv") if r["algorithm"] == "darwin")
    assert (stats["runs"], stats["E_star"], stats["specified_E"]) == ("2", "-10", "-11")
    assert stats["specified_rate"] == stats["star_rate"] == "0.0"
    assert stats["star_hit_evals_median"] == ""
    assert float(stats["best_E_sd"]) == pytest.approx(np.sqrt(2))
    um = next(r for r in records(root / "summary.csv") if r["name"] == "UM48")
    assert (um["E_star"], um["star_rate"], um["specified_rate"]) == ("-7", "1.0", "")
    rates = [r for r in records(root / "threshold_summary.csv") if r["algorithm"] == "darwin"]
    assert {int(r["threshold"]) for r in rates} == {-11, -10, -9, -8}
    assert next(r for r in rates if r["threshold"] == "-8")["success_rate"] == "0.5"
    hits = [r for r in records(root / "first_hits.csv")
            if r["algorithm"] == "darwin" and r["threshold"] == "-8"]
    assert [(r["hit"], r["evals"], r["seconds"], r["generation"]) for r in hits] == [
        ("1", "21", "2.1", "2"), ("0", "", "", "")]
    assert len(records(root / "method_tests.csv")) == 1
    assert "UM48" in (root / "summary_table.md").read_text()
    assert analyze.thresholds_for(-11, -11, -11)[-11] == ["E*", "specified"]


def test_plots_use_common_completed_generations_and_all_run_ecdf(monkeypatch):
    a = trial("darwin", 0, [-1, -4, -8, -10])
    b = trial("baldwin", 0, [-2, -6, -8])
    c = trial("baldwin", 1, [-2, -4, -6])
    groups = {"darwin": [a], "baldwin": [b, c]}
    fig = analyze.convergence(groups, "easy20")
    assert len(fig.axes) == 3
    assert [max(max(line.get_xdata()) for line in ax.lines) for ax in fig.axes] == [31, 1, 3.1]
    plt.close(fig)

    def inspect(fig, directory, name):
        for ax, first, last in zip(fig.axes, (21, 2.1), (21, 2.1)):
            line = next(line for line in ax.lines if line.get_label() == "baldwin")
            assert list(line.get_xdata()) == [0, first, last]
            assert list(line.get_ydata()) == [0, .5, .5]
        plt.close(fig)
    monkeypatch.setattr(analyze, "save", inspect)
    analyze.ecdf(groups, {-8: ["E*"]}, None)
    assert analyze.generation_series([a], "innate_mean", "learned_mean") == [([0, 1, 2], [0, 1, 2])]


def test_two_sided_method_tests_and_holm_correction():
    groups = {m: [dict(best_E=e) for e in energies] for m, energies in
              [("darwin", range(-4, 0)), ("baldwin", range(-8, -4)), ("lamarck", range(-12, -8))]}
    tests = analyze.method_tests(groups)
    assert len(tests) == 3
    for t in tests:
        assert (t["n_a"], t["n_b"], t["U"]) == (4, 4, 16)
        assert t["p"] == pytest.approx(2 / 70)
        assert t["p_holm"] == pytest.approx(6 / 70)
