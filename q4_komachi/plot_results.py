"""Render plots from saved JSON, without starting a search."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import write_csv


def series_key(c, varying):
    return json.dumps({k: v for k, v in c.items() if k not in varying}, sort_keys=True)


def plot_search(plt, cases, out, tag):
    from matplotlib.lines import Line2D
    metrics = [("expanded", "Expanded nodes"), ("generated", "Generated nodes"),
               ("max_open", "Peak OPEN size"), ("seconds", "Elapsed seconds")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    lines = defaultdict(list)
    for case in cases:
        c = case["config"]
        label = c["algorithm"].upper()
        if c["heuristic"] != "none":
            label += " " + c["heuristic"]
        lines[label].append(case)
    ns = sorted({r["config"]["n"] for r in cases})
    handles = []
    for ax, (key, title) in zip(axes.flat, metrics):
        for i, (label, data) in enumerate(sorted(lines.items())):
            data = sorted(data, key=lambda row: row["config"]["n"])
            x = [r["config"]["n"] for r in data]
            y = [r[key] if r.get(key, 0) > 0 else float("nan") for r in data]
            color = plt.get_cmap("tab20")(i % 20)
            line, = ax.plot(x, y, color=color, alpha=0.85, linewidth=1.3, label=label,
                            linestyle=["-", "--", "-."][i // 10 % 3])
            if ax is axes.flat[0]:
                handles.append(line)
            for xi, yi, r in zip(x, y, data):
                marker = {"found": "o", "exhausted": "s"}.get(r["status"], "X")
                ax.scatter(xi, yi, color=color, marker=marker, s=30)
        ax.set(yscale="log", xticks=ns, xlabel="Number of digits", ylabel=title)
        ax.grid(True, which="major", alpha=.25)
    status_handles = [Line2D([], [], linestyle="", color=".3", marker=m, label=t)
                      for m, t in [("o", "Found"), ("s", "Exhausted"), ("X", "Cut off")]]
    fig.legend(handles=handles + status_handles, loc="outside lower center", ncols=5, fontsize=8)
    eps = cases[0]["config"]["epsilon"]
    fig.suptitle(f"First-solution search for √2   |   ε = {eps:g}")
    fig.savefig(out / f"search-eps-{eps:g}-{tag}.png", dpi=150)
    plt.close(fig)


def plot_precision(plt, cases, out, tag):
    by_n = defaultdict(dict)
    for case in cases:
        by_n[case["config"]["n"]][case["config"]["mode"]] = case
    comparisons = []
    for n, modes in sorted(by_n.items()):
        fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
        for mode, case in sorted(modes.items()):
            front = case.get("pareto", [])
            ax.plot([r["complexity"] for r in front], [r["digits"] for r in front],
                    marker="o", label=f"{mode} ({case['status']})")
        ax.set(title=f"Precision–complexity frontier   |   N = {n}",
               xlabel="Binary operations + factorials + decimal points", ylabel="Matching digits")
        from matplotlib.ticker import MaxNLocator
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.25)
        ax.legend()
        fig.savefig(out / f"pareto-n{n}-{tag}.png", dpi=150)
        plt.close(fig)
        row = dict(n=n)
        for mode, case in modes.items():
            sol = case.get("solution") or {}
            row[mode + "_digits"] = sol.get("digits")
            row[mode + "_status"] = case["status"]
            row[mode + "_expr"] = sol.get("expr")
            if n == 9 and sol:
                reference = 6 if mode == "ordered" else 11
                row[mode + "_digits_minus_example"] = sol["digits"] - reference
        if all(row.get(m + "_digits") is not None for m in ("free", "ordered")):
            row["free_minus_ordered_digits"] = row["free_digits"] - row["ordered_digits"]
        comparisons.append(row)
    write_csv(out / f"order-comparison-{tag}.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory containing case-*.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    batches = defaultdict(list)
    for path in sorted(args.input.glob("case-*.json")):
        case = json.loads(path.read_text())
        config = case["config"]
        varying = ("n", "algorithm", "heuristic") if config["kind"] == "search" else ("n", "mode")
        batches[series_key(config, varying)].append(case)
    if not batches:
        parser.error("no case JSON files in input")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as cache:
        os.environ["MPLCONFIGDIR"] = str(Path(cache).resolve())
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for key, cases in batches.items():
            tag = hashlib.sha256(key.encode()).hexdigest()[:8]
            plot = plot_search if cases[0]["config"]["kind"] == "search" else plot_precision
            plot(plt, cases, args.out, tag)


if __name__ == "__main__":
    main()
