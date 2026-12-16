"""Q5 report figures/tables from the Colab production results (written by the integrator, Claude).

Reads q5_hp3d/colab_results/results/{main_slim,learning_budget,partial_lamarck}.jsonl and writes
report/figs/q5/*.png; prints markdown tables to stdout.
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "q5_hp3d/colab_results/results"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "report/figs/q5")
ap.add_argument("--no-plots", action="store_true")
ARGS = ap.parse_args() if __name__ == "__main__" else argparse.Namespace(out=ROOT / "report/figs/q5", no_plots=False)
OUT = ARGS.out
if not ARGS.no_plots:
    OUT.mkdir(parents=True, exist_ok=True)
JP_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "VL Gothic", "TakaoPGothic", "DejaVu Sans", "sans-serif"]
plt.rcParams.update({"font.family": JP_FONTS, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
METHODS = ["darwin", "baldwin", "lamarck"]
LABEL = {"darwin": "ダーウィン型", "baldwin": "ボールドウィン型", "lamarck": "ラマルク型"}
COLOR = {"darwin": "#257de0", "baldwin": "#f47230", "lamarck": "#00b894"}
SEQS = ["easy20", "UM36", "UM48", "UM64"] + [f"H{i}" for i in range(1, 11)]


def load(name):
    return [json.loads(l) for l in open(RES / name)]


main = load("main_slim.jsonl")
by = defaultdict(list)
for r in main:
    by[(r["name"], r["algorithm"])].append(r)
# reference energy: task target if given, else best observed over all runs (E*)
ref = {}
for s in SEQS:
    tgt = next(r["target"] for r in main if r["name"] == s)
    obs = min(r["best_E"] for r in main if r["name"] == s)
    ref[s] = tgt if tgt is not None else obs


def ngen(r):
    return r.get("generations_n") or r["generations"][-1]["generation"]


# ---------- Table 5-2 ----------
print("| 配列 | 基準 $E$ | ダーウィン型 | ボールドウィン型 | ラマルク型 | 基準到達（D/B/L） |")
print("|---|---:|---:|---:|---:|---:|")
for s in SEQS:
    cells = []
    hits = []
    for m in METHODS:
        e = [r["best_E"] for r in by[(s, m)]]
        cells.append(f"{st.mean(e):.1f} ± {st.stdev(e):.1f}（{min(e)}）")
        hits.append(str(sum(x <= ref[s] for x in e)))
    tag = "" if next(r["target"] for r in main if r["name"] == s) is not None else "*"
    print(f"| {s} | {ref[s]}{tag} | " + " | ".join(cells) + f" | {'/'.join(hits)} |")
print()
print("| 方式 | 世代数の中央値 | 実行秒の中央値 | 評価/秒 |")
print("|---|---:|---:|---:|")
for m in METHODS:
    rs = [r for r in main if r["algorithm"] == m and r["name"].startswith("H")]
    g = st.median(ngen(r) for r in rs)
    sec = st.median(r["seconds"] for r in rs)
    ev = st.median(r["evals"] / r["seconds"] for r in rs)
    print(f"| {LABEL[m]} | {g:,.0f} | {sec:.0f} | {ev:,.0f} |")
print()

# ---------- gap numbers for the text ----------
for m in ["baldwin", "lamarck"]:
    runs = by[("H1", m)]
    gi = [r["generations"][-1] for r in runs]
    print(m, "H1 final innate_mean", round(st.median(g["innate_mean"] for g in gi), 2),
          "learned_mean", round(st.median(g["learned_mean"] for g in gi), 2))
for m in ["baldwin", "lamarck"]:
    allr = [r for r in main if r["algorithm"] == m and r["name"].startswith("H")]
    gi = [r["generations"][-1] for r in allr]
    print(m, "H1-10 final innate_mean", round(st.median(g["innate_mean"] for g in gi), 2),
          "learned_mean", round(st.median(g["learned_mean"] for g in gi), 2))
print()

# ---------- Tables for learning budget / partial Lamarck ----------
def table(rows, keyf, keyname):
    g = defaultdict(list)
    for r in rows:
        g[(r["name"], keyf(r), r["algorithm"])].append(r["best_E"])
    print(f"| 配列 | {keyname} | 方式 | 最良 $E$ 平均 ± SD | 最良 |")
    print("|---|---:|---|---:|---:|")
    for k in sorted(g, key=lambda k: (k[0], k[1], k[2])):
        e = g[k]
        print(f"| {k[0]} | {k[1]} | {k[2]} | {st.mean(e):.1f} ± {st.stdev(e):.1f} | {min(e)} |")
    print()


table(load("learning_budget.jsonl"), lambda r: r["config"]["steps"], "学習ステップ上限")
pl = load("partial_lamarck.jsonl")
table(pl, lambda r: r["config"]["writeback"], "書き戻し確率")

if ARGS.no_plots:
    raise SystemExit(0)

# ---------- Fig 5-1: gap to reference ----------
fig, ax = plt.subplots(figsize=(7.4, 3.1))
rng = np.random.default_rng(0)
for j, m in enumerate(METHODS):
    xs, ys, mx, my = [], [], [], []
    for i, s in enumerate(SEQS):
        gap = [r["best_E"] - ref[s] for r in by[(s, m)]]
        x0 = i + (j - 1) * 0.26
        xs += list(x0 + rng.uniform(-0.07, 0.07, len(gap)))
        ys += gap
        mx.append(x0); my.append(st.mean(gap))
    ax.scatter(xs, ys, s=9, color=COLOR[m], alpha=0.45, linewidths=0)
    ax.scatter(mx, my, s=34, marker="_", color=COLOR[m], linewidths=2.2, label=LABEL[m])
ax.set_xticks(range(len(SEQS)), SEQS, fontsize=8)
ax.set_ylabel("最良 $E$ − 基準 $E$（0 が最適）")
ax.axhline(0, color="#555", lw=0.8)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, markerscale=1.4)
ax.set_ylim(-0.6, None)
fig.tight_layout()
if not ARGS.no_plots:
    fig.savefig(OUT / "q5_gap.png", dpi=200)
plt.close(fig)

# ---------- Fig 5-2: convergence vs evaluations (H1, UM64) + Fig 5-3 innate/learned ----------
grid = np.unique(np.logspace(2, np.log10(2e6), 120).astype(int))


def best_curve(runs):
    out = []
    for r in runs:
        ev = np.array([g["evals"] for g in r["improvements"]])
        v = np.array([g["E"] for g in r["improvements"]], float)
        idx = np.searchsorted(ev, grid, side="right") - 1
        out.append(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan))
    a = np.array(out)
    return np.where(np.isnan(a).sum(0) > len(runs) // 2, np.nan, np.nanmedian(a, axis=0))


def curve(runs, key):
    out = []
    for r in runs:
        ev = np.array([g["evals"] for g in r["generations"]])
        v = np.array([g[key] if g[key] is not None else np.nan for g in r["generations"]], float)
        idx = np.searchsorted(ev, grid, side="right") - 1
        y = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
        out.append(y)
    return np.nanmedian(np.array(out), axis=0)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for ax, s in zip(axes, ["H1", "UM64"]):
    for m in METHODS:
        ax.plot(grid, best_curve(by[(s, m)]), color=COLOR[m], lw=2, label=LABEL[m], drawstyle="steps-post")
    ax.axhline(ref[s], color="#555", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_title(f"{s}（基準 $E$={ref[s]}）", fontsize=9)
    ax.set_xlabel("評価回数")
axes[0].set_ylabel("最良 $E$（10 試行の中央値）")
axes[0].legend(frameon=False, loc="upper right")
fig.tight_layout()
if not ARGS.no_plots:
    fig.savefig(OUT / "q5_convergence.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, m in zip(axes, ["baldwin", "lamarck"]):
    runs = by[("H1", m)]
    ax.plot(grid, curve(runs, "innate_mean"), color=COLOR[m], lw=2, ls="--", label="生得（学習前）の平均 $E$")
    ax.plot(grid, curve(runs, "learned_mean"), color=COLOR[m], lw=2, label="学習後の平均 $E$")
    ax.set_xscale("log"); ax.set_xlabel("評価回数")
    ax.set_title(f"{LABEL[m]}（H1）", fontsize=9)
    ax.legend(frameon=False, loc="upper right")
axes[0].set_ylabel("集団平均 $E$（中央値）")
fig.tight_layout()
fig.tight_layout()
fig.savefig(OUT / "q5_innate_learned.png", dpi=200)
plt.close(fig)

# ---------- Fig 5-4: best H1 structure ----------
best = min(by[("H1", "lamarck")], key=lambda r: r["best_E"])
c = np.array(best["best_coords"])
seq = best["sequence"]
fig = plt.figure(figsize=(3.4, 3.2))
ax = fig.add_subplot(projection="3d")
ax.plot(*c.T, color="#999", lw=1.2)
h = np.array([ch == "H" for ch in seq])
ax.scatter(*c[h].T, s=36, color="#d1495b", depthshade=False, label="H（疎水性）")
ax.scatter(*c[~h].T, s=28, facecolor="white", edgecolor="#257de0", depthshade=False, label="P（親水性）")
ax.set_title(f"H1 の最良構造（ラマルク型, $E$={best['best_E']}）", fontsize=9)
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.tight_layout()
fig.savefig(OUT / "q5_structure.png", dpi=200)
plt.close(fig)
