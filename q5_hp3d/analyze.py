"""Build comparison tables and plots from completed JSONL runs."""
import argparse
from collections import defaultdict
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from scipy.stats import mannwhitneyu

from run_suite import identifier
from sequences import BENCHMARKS

COLORS = dict(darwin="#3366a1", baldwin="#c56b16", lamarck="#24816a", partial="#8e5cb2")
STYLES = dict(darwin="-", baldwin="--", lamarck=":", partial="-.")


def first_hit(row, target):
    if target is not None:
        return next((event for event in row["improvements"] if event["E"] <= target), None)
    return None


def summary(rows, target):
    hits = [h for r in rows if (h := first_hit(r, target)) is not None]
    energies = [r["best_E"] for r in rows if r["best_E"] is not None]
    return dict(runs=len(rows), hits=len(hits), success_rate=len(hits)/len(rows),
                best_E_mean=np.mean(energies) if energies else None,
                best_E_sd=np.std(energies, ddof=1) if len(energies) > 1 else None,
                best_E_median=np.median(energies) if energies else None,
                best_E_min=min(energies, default=None),
                **{"hit_" + key + "_median": np.median([h[key] for h in hits]) if hits else None
                   for key in ("evals", "generation", "seconds")},
                run_seconds_median=np.median([r["seconds"] for r in rows]))


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / (name + ".png"), dpi=145)
    plt.close(fig)


def band(ax, grid, series, label, color):
    """Align step histories, leaving observations outside their domain missing."""
    values = []
    for x, y in series:
        if not len(x):
            continue
        indices = np.searchsorted(x, grid, side="right") - 1
        valid = indices >= 0
        valid &= grid <= x[-1]
        line = np.full(len(grid), np.nan)
        line[valid] = np.asarray(y, dtype=float)[indices[valid]]
        values.append(line)
    if not values:
        return
    matrix = np.stack(values)
    valid = np.isfinite(matrix).any(axis=0)
    if not valid.any():
        return
    low, median, high = np.nanpercentile(matrix[:, valid], [25, 50, 75], axis=0)
    line_low, line_median, line_high = np.full((3, len(grid)), np.nan)
    line_low[valid], line_median[valid], line_high[valid] = low, median, high
    ax.step(grid, line_median, where="post", color=color, label=label, ls=STYLES.get(label, "-"),
            marker="." if valid.sum() == 1 else None)
    ax.fill_between(grid, line_low, line_high, step="post", color=color, alpha=.17)


def format_axes(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.18)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)


def generation_series(rows, metric, subtract=None):
    series = []
    for row in rows:
        logs = [g for g in row["generations"] if g["complete"]]
        values = [g[metric] for g in logs]
        if subtract:
            values = [v - g[subtract] if v is not None and g[subtract] is not None else None
                      for v, g in zip(values, logs)]
        series.append(([g["generation"] for g in logs], values))
    return series


def convergence(groups, name):
    flat = [r for rows in groups.values() for r in rows]
    # A generation is comparable only after every run has completed its population.
    common = min(max((g["generation"] for g in r["generations"] if g["complete"]), default=-1)
                 for r in flat)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, key, label in zip(axes, ("evals", "generation", "seconds"),
                              ("Energy evaluations", "Completed generation", "Wall time (s)")):
        if key == "generation" and common < 0:
            ax.text(.5, .5, "No common completed generation", transform=ax.transAxes,
                    ha="center", fontsize=9)
        else:
            horizon = common if key == "generation" else max(r[key] for r in flat)
            series = defaultdict(list)
            grid = {horizon}
            for method, rows in groups.items():
                for r in rows:
                    events = [h for h in r["improvements"] if h[key] <= horizon]
                    if not events:
                        continue
                    end = horizon if key == "generation" or r["stop"] == "target" else r[key]
                    x = [h[key] for h in events] + [end]
                    y = [h["E"] for h in events] + [events[-1]["E"]]
                    grid.update(x)
                    if end < horizon:
                        grid.add(end + 1 if key == "evals" else np.nextafter(end, np.inf))
                    series[method].append((x, y))
            grid = np.array(sorted(grid))
            for method, curves in series.items():
                band(ax, grid, curves, method, COLORS[method])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=key != "seconds"))
        format_axes(ax, label, "Best feasible E so far" if ax is axes[0] else "")
    fig.suptitle(name)
    return fig


def ecdf(groups, thresholds, directory):
    if not thresholds:
        return
    fig, axes = plt.subplots(len(thresholds), 2, squeeze=False, sharey=True,
                             figsize=(9, 2.8 * len(thresholds)))
    for (threshold, sources), pair in zip(thresholds.items(), axes):
        for ax, key, label in zip(pair, ("evals", "seconds"), ("Energy evaluations", "Wall time (s)")):
            for method, rows in groups.items():
                times = sorted(h[key] for r in rows if (h := first_hit(r, threshold)) is not None)
                x = [0, *times, max(r[key] for r in rows)]
                y = [0, *np.arange(1, len(times) + 1) / len(rows), len(times) / len(rows)]
                ax.step(x, y, where="post", label=method, color=COLORS[method], ls=STYLES[method])
            ax.set(ylim=(-.025, 1.025), title=f"{' / '.join(sources)}  (E ≤ {threshold})")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=key == "evals"))
            format_axes(ax, label, "Fraction of all runs")
    save(fig, directory, "target_ecdf")


def learning(groups, directory):
    methods = [m for m in ("baldwin", "lamarck") if m in groups]
    if not methods:
        return
    fig, axes = plt.subplots(len(methods), 3, squeeze=False, sharey="col", sharex="row",
                             figsize=(12, 3.3 * len(methods)))
    for method, (mean_ax, best_ax, gain_ax) in zip(methods, axes):
        rows = groups[method]
        grid = np.array(sorted({g["generation"] for r in rows for g in r["generations"]
                                if g["complete"]}))
        for stat, ax, color in (("mean", mean_ax, "#3366a1"), ("best", best_ax, "#c56b16")):
            for field, field_color in (("innate", "#3366a1"), ("learned", "#c56b16")):
                band(ax, grid, generation_series(rows, f"{field}_{stat}"), field, field_color)
            band(gain_ax, grid, generation_series(rows, f"innate_{stat}", f"learned_{stat}"),
                 stat, color)
            format_axes(ax, "Generation", f"{method.capitalize()} population {stat} E")
        format_axes(gain_ax, "Generation", "Innate E − learned E")
        for ax in (mean_ax, best_ax, gain_ax):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if not grid.size:
                ax.text(.5, .5, "No completed generation", ha="center", transform=ax.transAxes)
    save(fig, directory, "baldwin_learning")


def plots(groups, thresholds, directory, plot_convergence):
    flat = [r for rows in groups.values() for r in rows]
    max_gen = max((g["generation"] for r in flat for g in r["generations"]), default=0)
    gen_grid = np.unique(np.linspace(0, max_gen, min(max_gen + 1, 600), dtype=int))
    if plot_convergence:
        save(convergence(groups, flat[0]["name"]), directory, "convergence")
    ecdf(groups, thresholds, directory)
    learning(groups, directory)
    fig, ax = plt.subplots()
    labels = list(groups)
    ax.boxplot([[r["best_E"] for r in groups[m] if r["best_E"] is not None] for m in labels])
    ax.set_xticks(range(1, len(labels) + 1), labels)
    format_axes(ax, "Algorithm", "Best feasible E per run")
    save(fig, directory, "best_E")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    for ax, metric, ylabel in zip(axes, ["unique", "hamming"],
                                  ["Unique direction strings", "Mean Hamming distance"]):
        for method, rows in groups.items():
            band(ax, gen_grid, generation_series(rows, metric), method, COLORS[method])
        format_axes(ax, "Generation", ylabel)
    save(fig, directory, "diversity")

    feasible = [r for r in flat if r["best_E"] is not None]
    if feasible:
        best = min(feasible, key=lambda r: (r["best_E"], r["algorithm"], r["seed"]))
        coords = np.array(best["best_coords"])
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(projection="3d")
        ax.plot(*coords.T, color=".45", lw=1.6)
        h = np.array(list(best["sequence"])) == "H"
        for mask, color, label in [(h, "#bf3232", "H"), (~h, "#2c66ae", "P")]:
            ax.scatter(*coords[mask].T, c=color, s=46, label=label, depthshade=False)
        hydrophobic = np.flatnonzero(h)
        for i in hydrophobic:
            for j in hydrophobic[hydrophobic > i + 1]:
                if np.abs(coords[i] - coords[j]).sum() == 1:
                    ax.plot(*coords[[i, j]].T, "--", color="#9c3434", lw=1)
        ax.set_box_aspect(np.maximum(np.ptp(coords, axis=0), 1))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="x", ylabel="y", zlabel="z",
               title=f"{best['name']}   {best['algorithm']}   seed {best['seed']}   E = {best['best_E']}")
        ax.legend()
        save(fig, directory, "best_structure")


def thresholds_for(star, specified, run_target):
    labels = defaultdict(list)
    if star is not None:
        for offset, name in enumerate(("E*", "E*+1", "E*+2")):
            labels[star + offset].append(name)
    if specified is not None:
        labels[specified].append("specified")
    if run_target is not None and run_target != specified:
        labels[run_target].append("run target")
    return labels


def method_tests(groups):
    """Two-sided tests of final energy, with Holm correction within this condition."""
    tests = []
    for a, b in combinations(groups, 2):
        x, y = ([r["best_E"] for r in groups[m] if r["best_E"] is not None] for m in (a, b))
        if x and y:
            u, p = mannwhitneyu(x, y, alternative="two-sided", method="auto")
            tests.append(dict(a=a, b=b, n_a=len(x), n_b=len(y), U=u, p=p))
    adjusted = 0.
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        adjusted = max(adjusted, (len(tests) - i) * t["p"])
        t["p_holm"] = min(adjusted, 1.)
    return tests


def write_csv(path, rows, fields):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def display(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown(table):
    lines = ["|配列|条件|方式|試行数|最良 E の平均 ± 標本SD|最良値|課題目標 (E) 到達率|"
             "E* (E) 到達率|E* 初到達評価数の中央値|実行秒の中央値|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        def rate(threshold, key):
            value = row[key]
            return "—" if value is None else f"{value:.0%} ({row[threshold]})"

        cells = [row["name"], row["condition"], row["algorithm"], row["runs"],
                 f"{display(row['best_E_mean'], 2)} ± {display(row['best_E_sd'], 2)}",
                 display(row["best_E_min"], 0), rate("specified_E", "specified_rate"),
                 rate("E_star", "star_rate"), display(row["star_hit_evals_median"]),
                 display(row["run_seconds_median"], 3)]
        lines.append("|" + "|".join(map(str, cells)) + "|")
    lines.append("\n到達率の分母は全試行。初到達評価数の中央値は E* に到達した試行で計算。"
                 " — は目標・観測値なし、または標本SDを計算できない場合。")
    return "\n".join(lines) + "\n"


HIT_FIELDS = ["name", "settings", "algorithm", "seed", "run_id", "threshold", "source",
              "hit", "evals", "seconds", "generation"]
TEST_FIELDS = ["name", "settings", "a", "b", "n_a", "n_b", "U", "p", "p_holm"]


def index_runs(paths, out, split_by_input):
    # Production Darwin logs contain thousands of population snapshots per seed.
    # Index byte offsets first, then load only one comparison at a time.
    index = defaultdict(lambda: defaultdict(list))
    empirical = {}
    seen = set()
    for path in paths:
        dest = out / f"figures_{path.stem}" if split_by_input else out
        with path.open("rb") as file:
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                r = json.loads(line)
                identity = (dest, r["run_id"])
                if identity in seen:
                    continue
                seen.add(identity)
                sequence = r["sequence"]
                key = (r["name"], sequence, r["target"], r["budget"], identifier(r["config"]))
                index[dest][key].append((path, offset))
                if r["best_E"] is not None:
                    empirical[sequence] = min(empirical.get(sequence, r["best_E"]), r["best_E"])
    if not index:
        raise ValueError("no completed runs")
    return index, empirical


def load_methods(locations):
    groups = defaultdict(list)
    for path, offset in locations:
        with path.open("rb") as file:
            file.seek(offset)
            row = json.loads(file.readline())
        groups[row["algorithm"]].append(row)
    return {method: groups[method] for method in COLORS if method in groups}


def condition_label(config, budget, method):
    limit = config[{"evals": "max_evals", "gens": "max_gens", "time": "max_seconds"}[budget]]
    label = f"{budget}={limit}, pop={config['population']}"
    if method != "darwin":
        label += f", steps={config['steps']}, ε={config['epsilon']}"
    if method == "partial":
        label += f", wb={config['writeback']}"
    return label


def analyze(paths, out, representatives=None, split_by_input=False):
    index, empirical = index_runs(paths, out, split_by_input)
    order = {name: i for i, name in enumerate(BENCHMARKS)}

    for dest, conditions in index.items():
        table, rates, hits, tests = [], [], [], []
        for key in sorted(conditions, key=lambda k: (order.get(k[0], len(order)), k[0])):
            name, sequence, run_target, budget, config_id = key
            groups = load_methods(conditions[key])
            problem = BENCHMARKS.get(name)
            specified = problem.target if problem and problem.sequence == sequence else run_target
            star = empirical.get(sequence)
            thresholds = thresholds_for(star, specified, run_target)
            folder = f"{name}_{budget}_{config_id[:10]}_t{run_target}"
            directory = dest / folder
            directory.mkdir(parents=True, exist_ok=True)
            plots(groups, thresholds, directory, representatives is None or name in representatives)
            for method, rows in groups.items():
                base = dict(name=name, settings=folder, algorithm=method)
                target = run_target if run_target is not None else star
                stats = summary(rows, target)
                star_stats = summary(rows, star)
                table.append(dict(**base, condition=condition_label(rows[0]["config"], budget, method),
                                  budget=budget, target=target,
                                  target_source="empirical" if run_target is None else "specified",
                                  **stats, specified_E=specified, E_star=star,
                                  specified_rate=summary(rows, specified)["success_rate"]
                                  if specified is not None else None,
                                  star_rate=star_stats["success_rate"] if star is not None else None,
                                  star_hit_evals_median=star_stats["hit_evals_median"]))
                for threshold, labels in thresholds.items():
                    fields = dict(**base, threshold=threshold, source="/".join(labels))
                    rates.append(dict(**fields, **summary(rows, threshold)))
                    for r in rows:
                        event = first_hit(r, threshold)
                        hits.append(dict(**fields, seed=r["seed"], run_id=r["run_id"],
                                         hit=int(event is not None),
                                         **{k: event[k] if event else None
                                            for k in ("evals", "generation", "seconds")}))
            tests.extend(dict(name=name, settings=folder, **t) for t in method_tests(groups))
        write_csv(dest / "summary.csv", table, table[0].keys())
        (dest / "summary_table.md").write_text(markdown(table))
        write_csv(dest / "threshold_summary.csv", rates,
                  ["name", "settings", "algorithm", "threshold", "source", *stats.keys()])
        write_csv(dest / "first_hits.csv", hits, HIT_FIELDS)
        write_csv(dest / "method_tests.csv", tests, TEST_FIELDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--representatives", nargs="+", metavar="SEQ",
                        help="draw the three-panel convergence plot for these sequences (default: all)")
    parser.add_argument("--split-by-input", action="store_true",
                        help="write figures_<input stem> subdirectories, with a shared E*")
    args = parser.parse_args()
    analyze(args.results, args.out, args.representatives, args.split_by_input)
