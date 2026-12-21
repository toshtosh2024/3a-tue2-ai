"""Report figures/tables for Q4 from q4_komachi/colab_results (Colab production output).

usage: .venv/bin/python report/analysis/q4_figs.py
"""
import argparse
import csv
import glob
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "q4_komachi" / "colab_results" / "production"
OUT = ROOT / "report" / "figs" / "q4"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
JP_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "VL Gothic", "TakaoPGothic", "DejaVu Sans", "sans-serif"]
plt.rcParams.update({"font.family": JP_FONTS, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def read(pattern):
    rows = []
    for f in sorted(glob.glob(str(RES / pattern))):
        rows += list(csv.DictReader(open(f)))
    return rows


def label(r):
    a, h = r["algorithm"], r["heuristic"]
    name = {"dfs": "DFS", "bfs": "BFS", "astar": "A*", "ida": "IDA*", "greedy": "Greedy",
            "wa2": "WA*(w=2)", "wa5": "WA*(w=5)"}[a]
    return name if h == "none" else f"{name}・{h}"


rows = read("matrix_n*/results.csv")
METHODS = ["DFS", "BFS", "A*・h1", "A*・h2", "A*・h3", "IDA*・h2", "Greedy・h3"]


def search_figure():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    for ax, eps in zip(axes, [1e-2, 1e-3, 1e-4]):
        for i, m in enumerate(METHODS):
            pts = sorted((int(r["n"]), int(r["expanded"]), r["status"]) for r in rows
                         if label(r) == m and float(r["epsilon"]) == eps)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=PAL[i], lw=1.6, label=m, zorder=2)
            for x, y, s in pts:
                if s == "found":
                    ax.plot(x, y, "o", ms=5, color=PAL[i], mec="white", mew=1, zorder=3)
                elif s == "time_limit":
                    ax.plot(x, y, "x", ms=7, mew=2, color=PAL[i], zorder=3)
                else:  # exhausted: no solution exists in the grammar
                    ax.plot(x, y, "s", ms=5, mfc="white", mec=PAL[i], mew=1.4, zorder=3)
        ax.set_yscale("log")
        ax.set_title(f"ε = {eps:g}", fontsize=10)
        ax.set_xlabel("使う数字の個数 N")
        ax.set_xticks(range(4, 10))
    axes[0].set_ylabel("初解までの展開ノード数")
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], ls="", marker="o", color="#555"), Line2D([], [], ls="", marker="x", color="#555", mew=2),
          Line2D([], [], ls="", marker="s", mfc="white", mec="#555")]
    l += ["解を発見", "30秒で打切り", "解なしと確定"]
    fig.legend(h, l, loc="lower center", ncol=10, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "q4_search.png", dpi=200)
    plt.close(fig)


def success_table():
    labs = sorted({label(r) for r in rows}, key=lambda s: (["DFS", "BFS", "A*", "IDA*", "Greedy", "WA*(w=2)", "WA*(w=5)"].index(s.split("・")[0]), s))
    eps_list = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    lines = ["| 探索法 | " + " | ".join(f"ε={e:g}" for e in eps_list) + " | 合計 |", "|---|" + "---:|" * (len(eps_list) + 1)]
    for lab in labs:
        cnt = []
        for e in eps_list:
            rs = [r for r in rows if label(r) == lab and float(r["epsilon"]) == e and int(r["n"]) >= 6]
            cnt.append(sum(r["status"] == "found" for r in rs))
        lines.append(f"| {lab} | " + " | ".join(f"{c}/4" for c in cnt) + f" | {sum(cnt)} |")
    return "\n".join(lines)


def pareto_figure():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sets = [("precision/pareto.csv", "7", "N=7（連結≤5桁）"), ("precision/pareto.csv", "8", "N=8（連結≤5桁）"),
            ("precision/pareto.csv", "9", "N=9（連結≤5桁）"), ("all-splits-big/pareto.csv", "9", "N=9（連結≤9桁・大規模DP）")]
    for i, (f, n, lab) in enumerate(sets):
        pts = sorted((int(r["complexity"]), int(r["digits"])) for r in read(f) if r["n"] == n and r["mode"] == "ordered")
        pts = [p for p in pts if p[1] >= 1]
        ax.step([p[0] for p in pts], [p[1] for p in pts], where="post", color=PAL[i], lw=1.8, label=lab)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=5, color=PAL[i], mec="white", mew=1)
    ax.axhline(6, color="#999", lw=0.8, ls="--")
    ax.text(0.6, 6.15, "課題文の固定順の例（6桁）", fontsize=8, color="#555")
    ax.set_xlabel("複雑さ（演算子・階乗・小数点の数）")
    ax.set_ylabel("√2 との一致桁数")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "q4_pareto.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    if not args.no_plots:
        OUT = args.out
        OUT.mkdir(parents=True, exist_ok=True)
        search_figure()
        pareto_figure()
    print(success_table())
