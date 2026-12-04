"""Q6 report tables from the production results (written by the integrator, Claude).

usage: python q6_tables.py <results_dir>   (default q6_triangle/colab_results/results/production)
Prints markdown tables to stdout; missing experiments are skipped.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "q6_triangle/colab_results/results/production"
METRICS = ["l2", "l1", "lab", "edge_l1", "ssim", "ms_l1", "saliency_l1"]


def md(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def section(name):
    print(f"\n### {name}\n")


if (R / "E1/cross_eval_runs.csv").exists():
    section("E1 cross evaluation")
    d = pd.read_csv(R / "E1/cross_eval_runs.csv")
    m = d.groupby("train_metric")[METRICS + ["psnr"]].mean()
    # ratio to the best train metric for each eval metric (1.00 = best); psnr: higher is better
    ratio = m[METRICS] / m[METRICS].min()
    ratio["psnr(dB)"] = m["psnr"]
    rank = m[METRICS].rank(axis=0).mean(axis=1)
    ratio["mean_rank"] = rank
    ratio = ratio.loc[METRICS]
    print(md(ratio.reset_index(), "{:.3f}"))
    # per image ranks
    pi = d.groupby(["image", "train_metric"])[METRICS].mean()
    rk = pi.groupby(level=0).rank().mean(axis=1).unstack(0)
    print()
    print(md(rk.loc[METRICS].reset_index(), "{:.2f}"))
    print("n runs", len(d), "evals", d["total_evals"].median(), "N", d["n_triangles"].median())

if (R / "E2/runs.csv").exists() or (R / "E2/summary.csv").exists():
    section("E2 sweeps")
    s = pd.read_csv(R / "E2/summary.csv")
    t = s.groupby(["sweep", "setting"])[["best_err_mean", "psnr_mean", "elapsed_sec_mean"]].mean().reset_index()
    print(md(t))

if (R / "E3/summary.csv").exists():
    section("E3 crossover")
    s = pd.read_csv(R / "E3/summary.csv")
    print(md(s.pivot_table(index="method", columns="image", values="best_err_mean").reset_index()))
    print()
    print(md(s.groupby("method")[["best_err_mean", "psnr_mean", "elapsed_sec_mean"]].mean().reset_index()))
    if (R / "E3/runs.csv").exists():
        rr = pd.read_csv(R / "E3/runs.csv")
        print("\nE3 runs columns:", list(rr.columns)[:12], "n", len(rr))

if (R / "E4/lambda_runs.csv").exists():
    section("E4 lambda / NSGA-II")
    lr = pd.read_csv(R / "E4/lambda_runs.csv")
    print(md(lr.groupby("lambda_n")[["n_triangles", "err"]].mean().reset_index()))
    pf = pd.read_csv(R / "E4/nsga2_pareto.csv")
    print()
    print(md(pf.groupby(["image", "n_triangles"])["err"].min().unstack(0).reset_index()))

if (R / "E5/e5a_summary.csv").exists():
    section("E5a noise train/test")
    s = pd.read_csv(R / "E5/e5a_summary.csv")
    print(md(s.groupby(["noise", "n_triangles"])[["train_err_mean", "test_err_mean", "test_psnr_mean"]].mean().reset_index()))
if (R / "E5/e5b_summary.csv").exists():
    section("E5b transfer")
    s = pd.read_csv(R / "E5/e5b_summary.csv")
    print(md(s.groupby(["pair_variant", "mode"])[["best_err_mean", "elapsed_sec_mean"]].mean().reset_index()))

if (R / "E6/summary.csv").exists():
    section("E6 GA vs gradient vs memetic")
    s = pd.read_csv(R / "E6/summary.csv")
    print(md(s.pivot_table(index="method", columns="image", values="best_err_mean").reset_index()))
    print()
    print(md(s.groupby("method")[["best_err_mean", "psnr_mean", "elapsed_sec_mean"]].mean().reset_index()))

if (R / "E8").exists():
    section("E8 long runs")
    for f in sorted((R / "E8").glob("*.csv")):
        s = pd.read_csv(f)
        print(f.name, list(s.columns)[:14], len(s))
        num = [c for c in s.columns if c in ("err", "best_err", "l1", "psnr", "elapsed_sec", "best_err_mean", "psnr_mean", "elapsed_sec_mean")]
        keys = [c for c in s.columns if c in ("method", "n_triangles", "N", "image")]
        if num and keys:
            print(md(s.groupby(keys)[num].mean().reset_index()))
