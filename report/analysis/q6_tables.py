"""Q6 report tables from the production results (written by the integrator, Claude).

usage: python q6_tables.py <results_dir>   (default q6_triangle/colab_results/results/production)
Prints markdown tables to stdout; missing experiments are skipped.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COLAB = ROOT / "q6_triangle/colab_results"
R = Path(sys.argv[1]) if len(sys.argv) > 1 else COLAB / "results/production"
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
    rk["mean_of_ranks"] = rk.mean(axis=1)
    print()
    print(md(rk.loc[METRICS].reset_index(), "{:.2f}"))
    print("Raw L1:", m.l1.round(6).to_dict())
    paired = d.pivot(index=["image", "seed"], columns="train_metric", values="l1")
    if {"l1", "saliency_l1"} <= set(paired):
        print("Saliency beats L1 on raw L1:", (paired.saliency_l1 < paired.l1).sum(), "/", len(paired))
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
        print(md(rr.groupby("method")[["best_err", "l1", "psnr"]].mean().reset_index()))
        print(md(rr.pivot(index=["image", "seed"], columns="method", values="best_err").reset_index()))

if (R / "E4/lambda_runs.csv").exists():
    section("E4 lambda / NSGA-II")
    lr = pd.read_csv(R / "E4/lambda_runs.csv")
    print(md(lr[["image", "lambda_n", "n_triangles", "err"]], "{:.6f}"))
    print(md(lr.groupby("lambda_n")[["n_triangles", "err"]].mean().reset_index(), "{:.6f}"))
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

# E5, E6 and E8 timed out before the parallel runner could merge their CSVs.
# Report completed runs only; never silently substitute the small smoke results.
def shards(exp, file, keys, count, budget):
    files = sorted(COLAB.glob(f"{exp.lower()}_shards/*/{exp}/{file}.csv"))
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if (len(data) != count or data.duplicated(keys + ["seed"]).any()
            or not data.total_evals.eq(budget).all()):
        raise ValueError(f"Unexpected completed runs or evaluation budget: {exp}/{file}")
    return data


if len(sys.argv) == 1:
    section("E5a and E5b: completed Colab runs")
    noise = shards("E5", "e5a_runs", ["image", "noise", "n_triangles"], 28, 40000)
    print(md(noise[["image", "noise", "n_triangles", "train_err", "test_err"]]))
    transfer = shards("E5", "e5b_runs", ["image", "pair_variant", "mode"], 6, 40000)
    print(md(transfer.pivot(index=["image", "pair_variant"], columns="mode", values="best_err").reset_index()))
    section("E5c: held-out pixels on CPU")
    hold = pd.read_csv(ROOT / "q6_triangle/results/E5c/runs.csv")
    paired = hold.pivot(index=["image", "seed"], columns="train_metric", values="test_l1")
    if (paired.shape != (10, 2) or paired.isna().any().any() or not hold.total_evals.eq(8000).all()
            or not hold.train_pixels.eq(1024).all() or not hold.test_pixels.eq(8192).all()):
        raise ValueError("Missing or inconsistent CPU holdout runs")
    cols = ["train_l1", "test_l1", "repeated_fit_l1", "nearest_input_l1"]
    means = hold.groupby(["image", "train_metric"])[cols].mean()
    means["test_sd"] = hold.groupby(["image", "train_metric"]).test_l1.std()
    print(md(means.reset_index(), "{:.5f}"))
    print("Saliency beats L1:", (paired.saliency_l1 < paired.l1).groupby(level=0).sum().to_dict())
    print("Redraw beats repeated fit:", (hold.test_l1 < hold.repeated_fit_l1).sum(), "/", len(hold))
    section("E6: genotype, learned phenotype and time")
    e6 = shards("E6", "runs", ["image", "method"], 8, 20000)
    hist = pd.concat([pd.read_csv(p).tail(1) for p in sorted(COLAB.glob("e6_shards/*/E6/history.csv"))])
    e6 = e6.merge(hist[["image", "method", "seed", "generation", "best_plastic_err"]],
                  on=["image", "method", "seed"], validate="one_to_one")
    print(md(e6[["image", "method", "generation", "best_err", "best_plastic_err", "elapsed_sec"]]))
    print("Mean seconds per method:", e6.groupby("method").elapsed_sec.mean().to_dict())
    section("E7: VLM choices")
    for folder in ("iec_chelsea", "iec_chelsea_low"):
        history = json.loads((COLAB / folder / "history.json").read_text())
        for event in history:
            scores, picks = event["candidate_l1"], event["selected"]
            print(folder, event["generation"], "chosen:", [scores[i] for i in picks],
                  "minimum picked:", scores.index(min(scores)) in picks, "average:", sum(scores)/len(scores))
    section("E8: completed Colab runs")
    e8 = shards("E8", "runs", ["image", "method", "n_triangles"], 11, 250000)
    print(md(e8[["image", "n_triangles", "method", "l1", "psnr", "elapsed_sec"]]))
