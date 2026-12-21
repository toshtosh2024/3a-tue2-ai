"""Q6 report figures from E8 shards and the IEC sessions (written by the integrator, Claude)."""
import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "q6_triangle/colab_results"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "report/figs/q6")
ap.add_argument("--no-plots", action="store_true")
ARGS = ap.parse_args() if __name__ == "__main__" else argparse.Namespace(out=ROOT / "report/figs/q6", no_plots=False)
OUT = ARGS.out
if not ARGS.no_plots:
    OUT.mkdir(parents=True, exist_ok=True)
JP_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "VL Gothic", "TakaoPGothic", "DejaVu Sans", "sans-serif"]
plt.rcParams.update({"font.family": JP_FONTS, "font.size": 8})

runs = []
for f in sorted(glob.glob(str(C / "e8_shards/*/E8/runs.csv"))):
    for r in csv.DictReader(open(f)):
        r["dir"] = Path(f).parent
        runs.append(r)

# ---- table: E8 ----
print("| 画像 | 三角形数 | 方式 | L1 誤差 | PSNR (dB) | 実行秒 |")
print("|---|---:|---|---:|---:|---:|")
for r in sorted(runs, key=lambda r: (r["image"], int(r["n_triangles"]), r["method"])):
    print(f"| {r['image']} | {r['n_triangles']} | {r['method']} | {float(r['best_err']):.4f} | {float(r['psnr']):.1f} | {float(r['elapsed_sec']):.0f} |")

s1, s2 = C / "iec_chelsea", C / "iec_chelsea_low"
for name, sdir in [("strong", s1), ("weak", s2)]:
    h = json.load(open(sdir / "history.json"))
    agree = sum(min(range(len(g["candidate_l1"])), key=lambda i: g["candidate_l1"][i]) in g["selected"] for g in h)
    print(name, "generations", len(h), "L1-argmin among selected:", agree,
          "selected L1:", [round(min(g["candidate_l1"][i] for i in g["selected"]), 4) for g in h],
          "pop mean:", [round(sum(g["candidate_l1"]) / len(g["candidate_l1"]), 4) for g in h])

if ARGS.no_plots:
    raise SystemExit(0)

# ---- fig: progression snapshots (N=100 standard GA) + high-res final ----
imgs = ["astronaut", "chelsea", "geometric"]
cols = ["目標画像", "1,000 評価", "10,000 評価", "100,000 評価", "250,000 評価", "最終（512² で再描画）"]
fig, axes = plt.subplots(3, 6, figsize=(7.4, 3.9))
for i, im in enumerate(imgs):
    r = next(r for r in runs if r["image"] == im and r["n_triangles"] == "100" and r["method"] == "standard_ga")
    d = r["dir"]
    paths = [d / "highres" / f"target_{im}.png"] + [d / "snapshots" / f"{im}_N100_standard_ga_seed0_at{k}.png" for k in (1000, 10000, 100000, 250000)] + [d / "highres" / f"{im}_N100_standard_ga_seed0.png"]
    for j, p in enumerate(paths):
        ax = axes[i, j]
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            ax.set_title(cols[j], fontsize=7.5)
fig.tight_layout(pad=0.3)
if not ARGS.no_plots:
    fig.savefig(OUT / "q6_e8_progress.png", dpi=220)
plt.close(fig)

# ---- fig: N comparison for chelsea (20/50/100) ----
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.1))
r0 = next(r for r in runs if r["image"] == "chelsea")
axes[0].imshow(Image.open(r0["dir"] / "highres" / "target_chelsea.png").convert("RGB")); axes[0].set_title("目標画像", fontsize=8)
for ax, n in zip(axes[1:], ["20", "50", "100"]):
    r = next(r for r in runs if r["image"] == "chelsea" and r["n_triangles"] == n and r["method"] == "standard_ga")
    ax.imshow(Image.open(r["dir"] / "highres" / f"chelsea_N{n}_standard_ga_seed0.png").convert("RGB"))
    ax.set_title(f"三角形 {n} 枚（L1={float(r['best_err']):.3f}）", fontsize=8)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout(pad=0.3)
if not ARGS.no_plots:
    fig.savefig(OUT / "q6_e8_ntri.png", dpi=220)
plt.close(fig)

# ---- fig: IEC ----
def final_pick(S):
    h = json.load(open(S / "history.json"))
    g = h[-1]
    k = g["selected"][0]
    return Image.open(S / f"gen_{g['generation']:03d}" / f"cand_{k}.png").convert("RGB"), g["candidate_l1"][k], h


s1, s2 = C / "iec_chelsea", C / "iec_chelsea_low"
im1, l1a, h1 = final_pick(s1)
im2, l1b, h2 = final_pick(s2)
g0 = h1[0]
start = Image.open(s1 / "gen_000" / "cand_0.png").convert("RGB")
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.45))
panels = [(Image.open(s1 / "target.png").convert("RGB"), "目標画像"),
          (start, f"GA の結果（出発点）\nL1={min(g0['candidate_l1']):.4f}"),
          (im1, f"IEC 強い変異・5 世代後\nL1={l1a:.4f}"),
          (im2, f"IEC 弱い変異・5 世代後\nL1={l1b:.4f}")]
for ax, (im, t) in zip(axes, panels):
    ax.imshow(im); ax.set_title(t, fontsize=7.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout(pad=0.6)
if not ARGS.no_plots:
    fig.savefig(OUT / "q6_iec.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---- fig: E1 grid (seed 0) ----
E1 = C / "results/production/E1"
if E1.exists():
    mets = ["l2", "l1", "lab", "edge_l1", "ssim", "ms_l1", "saliency_l1"]
    lab = {"l2": "L2", "l1": "L1", "lab": "CIELAB ΔE", "edge_l1": "エッジ重み L1", "ssim": "SSIM", "ms_l1": "多重解像度 L1", "saliency_l1": "顕著性重み L1"}
    ims = ["astronaut", "chelsea", "geometric"]
    fig, axes = plt.subplots(3, 8, figsize=(7.6, 3.2))
    for i, im in enumerate(ims):
        tgt = E1 / "images" / f"target_{im}.png"
        panels = [(tgt, "目標画像")] + [(E1 / "images" / f"{im}_{m}_seed0.png", lab[m]) for m in mets]
        for j, (p, t) in enumerate(panels):
            ax = axes[i, j]
            if p.exists():
                ax.imshow(Image.open(p).convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(t, fontsize=6.5)
    fig.tight_layout(pad=0.25)
    if not ARGS.no_plots:
        fig.savefig(OUT / "q6_e1_grid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
