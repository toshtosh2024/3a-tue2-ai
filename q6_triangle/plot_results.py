"""Standalone figure generation script reading saved CSV/JSON/PNG results from `results/<exp>/`.

Decoupled from `run_exp.py` per spec_q6.md so figures can be regenerated or restyled anytime
without re-running evolutionary experiments.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load_rgb(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _interp_curves_by_evals(
    df: pd.DataFrame,
    group_col: str,
    y_col: str = "best_err",
    n_grid: int = 60,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Interpolate asynchronous evaluation trajectories onto a shared evaluation grid."""
    if df.empty:
        return np.array([]), {}
    max_ev = float(df["evals"].max())
    min_ev = float(df["evals"].min())
    grid = np.linspace(min_ev, max_ev, n_grid)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for key, gdf in df.groupby(group_col, sort=False):
        seed_curves = []
        for _, sdf in gdf.groupby("seed"):
            sdf_s = sdf.sort_values("evals")
            xs = sdf_s["evals"].to_numpy(dtype=float)
            ys = sdf_s[y_col].to_numpy(dtype=float)
            seed_curves.append(np.interp(grid, xs, ys))
        arr = np.stack(seed_curves, axis=0)
        out[str(key)] = (arr.mean(axis=0), arr.std(axis=0))
    return grid, out


def plot_e1(results_root: Path) -> list[Path]:
    exp_dir = results_root / "E1"
    runs_csv = exp_dir / "cross_eval_runs.csv"
    if not runs_csv.exists():
        return []
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    runs_df = pd.read_csv(runs_csv)
    images = list(dict.fromkeys(runs_df["image"].tolist()))
    train_metrics = list(dict.fromkeys(runs_df["train_metric"].tolist()))
    known_eval_cols = [
        c
        for c in ["l2", "l1", "lab", "edge_l1", "ssim", "ms_l1", "saliency_l1", "lpips", "clip"]
        if c in runs_df.columns
    ]

    for img_name in images:
        sub = runs_df[runs_df["image"] == img_name]
        # 1. Visual comparison grid (best seed per training metric)
        n_cols = len(train_metrics) + 1
        fig, axes = plt.subplots(1, n_cols, figsize=(2.5 * n_cols, 2.9), dpi=160)
        if n_cols == 1:
            axes = [axes]

        tgt_img = _load_rgb(exp_dir / "images" / f"target_{img_name}.png")
        if tgt_img is not None:
            axes[0].imshow(tgt_img)
        axes[0].set_title(f"Target\n({img_name})", fontsize=9, fontweight="bold")
        axes[0].axis("off")

        for idx, m_name in enumerate(train_metrics, start=1):
            m_sub = sub[sub["train_metric"] == m_name]
            sort_col = m_name if m_name in m_sub.columns else "l1"
            best_row = m_sub.sort_values(sort_col).iloc[0]
            r_img = _load_rgb(exp_dir / str(best_row["image_path"]))
            if r_img is not None:
                axes[idx].imshow(r_img)
            psnr_v = float(best_row.get("psnr", 0.0))
            ssim_v = float(best_row.get("ssim", 0.0))
            axes[idx].set_title(f"Opt: {m_name}\nPSNR {psnr_v:.1f}dB | DSSIM {ssim_v:.3f}", fontsize=8.5)
            axes[idx].axis("off")

        fig.suptitle(f"E1: Fitness Function Comparison ({img_name})", fontsize=11, fontweight="bold", y=1.05)
        fig.tight_layout()
        p_grid = fig_dir / f"e1_grid_{img_name}.png"
        fig.savefig(p_grid, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_grid)

        # 2. Cross-evaluation heatmap table (column-normalized color, raw mean text)
        piv_mean = sub.groupby("train_metric", sort=False)[known_eval_cols].mean().reindex(train_metrics)
        piv_std = sub.groupby("train_metric", sort=False)[known_eval_cols].std().fillna(0.0).reindex(train_metrics)
        mat = piv_mean.to_numpy(dtype=float)
        col_min = mat.min(axis=0, keepdims=True)
        col_max = mat.max(axis=0, keepdims=True)
        norm_mat = (mat - col_min) / np.maximum(col_max - col_min, 1e-9)

        fig, ax = plt.subplots(
            figsize=(max(6.5, 1.15 * len(known_eval_cols)), max(3.6, 0.62 * len(train_metrics))),
            dpi=160,
        )
        im = ax.imshow(norm_mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(known_eval_cols)))
        ax.set_xticklabels(known_eval_cols, rotation=25, ha="right", fontsize=9)
        ax.set_yticks(range(len(train_metrics)))
        ax.set_yticklabels(train_metrics, fontsize=9)
        ax.set_xlabel("Evaluation Metric (lower error is better)")
        ax.set_ylabel("Training Fitness Objective")
        ax.set_title(f"E1 Cross-Evaluation Matrix ({img_name})")

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                sd = piv_std.to_numpy(dtype=float)[r, c]
                txt = f"{val:.4f}\n±{sd:.4f}" if len(sub["seed"].unique()) > 1 else f"{val:.4f}"
                color = "white" if norm_mat[r, c] > 0.62 else "black"
                ax.text(c, r, txt, ha="center", va="center", fontsize=7.5, color=color)

        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="Col-normalized relative error")
        fig.tight_layout()
        p_hm = fig_dir / f"e1_cross_eval_{img_name}.png"
        fig.savefig(p_hm, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_hm)

    return generated


def plot_e2(results_root: Path) -> list[Path]:
    exp_dir = results_root / "E2"
    hist_csv = exp_dir / "history.csv"
    runs_csv = exp_dir / "runs.csv"
    if not hist_csv.exists() or not runs_csv.exists():
        return []
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    hist_df = pd.read_csv(hist_csv)
    runs_df = pd.read_csv(runs_csv)

    for img_name, ihist in hist_df.groupby("image", sort=False):
        sweeps = list(dict.fromkeys(ihist["sweep"].tolist()))
        fig, axes = plt.subplots(1, len(sweeps), figsize=(5.2 * len(sweeps), 4.0), dpi=160)
        if len(sweeps) == 1:
            axes = [axes]
        for ax, sw in zip(axes, sweeps):
            sub = ihist[ihist["sweep"] == sw]
            grid, curves = _interp_curves_by_evals(sub, group_col="setting", y_col="best_err")
            for label, (mean_y, std_y) in curves.items():
                ax.plot(grid, mean_y, label=label, linewidth=1.8)
                ax.fill_between(grid, mean_y - std_y, mean_y + std_y, alpha=0.18)
            ax.set_title(f"Sweep: {sw}")
            ax.set_xlabel("Evaluated Individuals")
            ax.set_ylabel("Best Error")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.5)
        fig.suptitle(f"E2: Hyperparameter Sensitivity Convergence ({img_name})", fontsize=11, fontweight="bold")
        fig.tight_layout()
        p_conv = fig_dir / f"e2_convergence_{img_name}.png"
        fig.savefig(p_conv, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_conv)

        # Strip of N-sweep final images if present
        n_sub = runs_df[(runs_df["image"] == img_name) & (runs_df["sweep"] == "n_triangles")]
        if not n_sub.empty:
            n_vals = sorted(n_sub["n_triangles"].unique().tolist())
            fig2, axes2 = plt.subplots(1, len(n_vals) + 1, figsize=(2.4 * (len(n_vals) + 1), 2.8), dpi=160)
            tgt = _load_rgb(exp_dir / "images" / f"target_{img_name}.png")
            if tgt is not None:
                axes2[0].imshow(tgt)
            axes2[0].set_title("Target", fontsize=9, fontweight="bold")
            axes2[0].axis("off")
            for idx, nv in enumerate(n_vals, start=1):
                best_row = n_sub[n_sub["n_triangles"] == nv].sort_values("best_err").iloc[0]
                im = _load_rgb(exp_dir / str(best_row["image_path"]))
                if im is not None:
                    axes2[idx].imshow(im)
                axes2[idx].set_title(f"N={nv}\nerr={best_row['best_err']:.4f}", fontsize=8.5)
                axes2[idx].axis("off")
            fig2.suptitle(f"E2: Visual Progression Across Triangle Count N ({img_name})", fontsize=11, y=1.05)
            fig2.tight_layout()
            p_n = fig_dir / f"e2_n_progression_{img_name}.png"
            fig2.savefig(p_n, bbox_inches="tight")
            plt.close(fig2)
            generated.append(p_n)

    return generated


def plot_e3(results_root: Path) -> list[Path]:
    exp_dir = results_root / "E3"
    hist_csv = exp_dir / "history.csv"
    runs_csv = exp_dir / "runs.csv"
    if not hist_csv.exists() or not runs_csv.exists():
        return []
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    hist_df = pd.read_csv(hist_csv)
    runs_df = pd.read_csv(runs_csv)

    for img_name, ihist in hist_df.groupby("image", sort=False):
        fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
        grid, curves = _interp_curves_by_evals(ihist, group_col="method", y_col="best_err")
        for label, (mean_y, std_y) in curves.items():
            ax.plot(grid, mean_y, label=label, linewidth=2.0)
            ax.fill_between(grid, mean_y - std_y, mean_y + std_y, alpha=0.18)
        ax.set_title(f"E3: Crossover & Greedy Baseline Comparison ({img_name})")
        ax.set_xlabel("Evaluated Individuals (Budget)")
        ax.set_ylabel("Best Error")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        p_conv = fig_dir / f"e3_convergence_{img_name}.png"
        fig.savefig(p_conv, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_conv)

        iruns = runs_df[runs_df["image"] == img_name]
        methods = list(dict.fromkeys(iruns["method"].tolist()))
        fig2, axes2 = plt.subplots(1, len(methods) + 1, figsize=(2.4 * (len(methods) + 1), 2.8), dpi=160)
        tgt = _load_rgb(exp_dir / "images" / f"target_{img_name}.png")
        if tgt is not None:
            axes2[0].imshow(tgt)
        axes2[0].set_title("Target", fontsize=9, fontweight="bold")
        axes2[0].axis("off")
        for idx, m in enumerate(methods, start=1):
            brow = iruns[iruns["method"] == m].sort_values("best_err").iloc[0]
            im = _load_rgb(exp_dir / str(brow["image_path"]))
            if im is not None:
                axes2[idx].imshow(im)
            axes2[idx].set_title(f"{m}\nerr={brow['best_err']:.4f}", fontsize=8.5)
            axes2[idx].axis("off")
        fig2.suptitle(f"E3: Final Rendered Comparison ({img_name})", fontsize=11, y=1.05)
        fig2.tight_layout()
        p_grid = fig_dir / f"e3_grid_{img_name}.png"
        fig2.savefig(p_grid, bbox_inches="tight")
        plt.close(fig2)
        generated.append(p_grid)

    return generated


def plot_e4(results_root: Path) -> list[Path]:
    exp_dir = results_root / "E4"
    lam_csv = exp_dir / "lambda_runs.csv"
    par_csv = exp_dir / "nsga2_pareto.csv"
    if not lam_csv.exists() and not par_csv.exists():
        return []
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    lam_df = pd.read_csv(lam_csv) if lam_csv.exists() else pd.DataFrame()
    par_df = pd.read_csv(par_csv) if par_csv.exists() else pd.DataFrame()
    images = list(
        dict.fromkeys(
            (lam_df["image"].tolist() if not lam_df.empty else [])
            + (par_df["image"].tolist() if not par_df.empty else [])
        )
    )

    for img_name in images:
        fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=160)
        if not par_df.empty:
            psub = par_df[par_df["image"] == img_name]
            for seed, sdf in psub.groupby("seed"):
                sdf_s = sdf.sort_values("n_triangles")
                ax.plot(
                    sdf_s["n_triangles"],
                    sdf_s["err"],
                    marker="o",
                    markersize=3.5,
                    linewidth=1.5,
                    alpha=0.85,
                    label=f"NSGA-II (seed {seed})",
                )
        if not lam_df.empty:
            lsub = lam_df[lam_df["image"] == img_name]
            ax.scatter(
                lsub["n_triangles"],
                lsub["err"],
                c="black",
                marker="X",
                s=55,
                zorder=5,
                label="Penalized GA (lambda sweep)",
            )
            for _, r in lsub.groupby("lambda_n")[["n_triangles", "err"]].mean().reset_index().iterrows():
                ax.annotate(
                    f"λ={r['lambda_n']:.1e}",
                    (r["n_triangles"], r["err"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7,
                )

        ax.set_title(f"E4: Error vs Triangle Count Pareto Trade-off ({img_name})")
        ax.set_xlabel("Number of Triangles N")
        ax.set_ylabel("Approximation Error")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p_pf = fig_dir / f"e4_pareto_{img_name}.png"
        fig.savefig(p_pf, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_pf)

        # Representative gallery from NSGA-II
        if not par_df.empty:
            reps = par_df[
                (par_df["image"] == img_name)
                & (par_df["image_path"].notna())
                & (par_df["image_path"].astype(str) != "")
                & (par_df["image_path"].astype(str) != "nan")
            ]
            if not reps.empty:
                seed0 = reps["seed"].iloc[0]
                reps0 = reps[reps["seed"] == seed0].sort_values("n_triangles")
                fig2, axes2 = plt.subplots(1, len(reps0) + 1, figsize=(2.4 * (len(reps0) + 1), 2.8), dpi=160)
                tgt = _load_rgb(exp_dir / "images" / f"target_{img_name}.png")
                if tgt is not None:
                    axes2[0].imshow(tgt)
                axes2[0].set_title("Target", fontsize=9, fontweight="bold")
                axes2[0].axis("off")
                for idx, (_, row) in enumerate(reps0.iterrows(), start=1):
                    im = _load_rgb(exp_dir / str(row["image_path"]))
                    if im is not None:
                        axes2[idx].imshow(im)
                    axes2[idx].set_title(f"N={int(row['n_triangles'])}\nerr={row['err']:.4f}", fontsize=8.5)
                    axes2[idx].axis("off")
                fig2.suptitle(f"E4: NSGA-II Representative Pareto Solutions ({img_name})", fontsize=11, y=1.05)
                fig2.tight_layout()
                p_gal = fig_dir / f"e4_gallery_{img_name}.png"
                fig2.savefig(p_gal, bbox_inches="tight")
                plt.close(fig2)
                generated.append(p_gal)

    return generated


def plot_e5(results_root: Path) -> list[Path]:
    exp_dir = results_root / "E5"
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    e5a_csv = exp_dir / "e5a_runs.csv"
    if e5a_csv.exists():
        df_a = pd.read_csv(e5a_csv)
        for img_name, idf in df_a.groupby("image", sort=False):
            noises = list(dict.fromkeys(idf["noise"].tolist()))
            fig, axes = plt.subplots(1, len(noises), figsize=(4.8 * len(noises), 4.0), dpi=160)
            if len(noises) == 1:
                axes = [axes]
            for ax, nspec in zip(axes, noises):
                nsub = idf[idf["noise"] == nspec]
                grp = nsub.groupby("n_triangles")[["train_err", "test_err"]].agg(["mean", "std"]).reset_index()
                ns = grp["n_triangles"].to_numpy()
                tr_m = grp[("train_err", "mean")].to_numpy()
                tr_s = grp[("train_err", "std")].fillna(0.0).to_numpy()
                te_m = grp[("test_err", "mean")].to_numpy()
                te_s = grp[("test_err", "std")].fillna(0.0).to_numpy()

                ax.plot(ns, tr_m, "o--", label="Train Err (vs Noisy)", linewidth=1.8)
                ax.fill_between(ns, tr_m - tr_s, tr_m + tr_s, alpha=0.18)
                ax.plot(ns, te_m, "s-", label="Test Err (vs Clean)", linewidth=2.0)
                ax.fill_between(ns, te_m - te_s, te_m + te_s, alpha=0.20)
                ax.set_title(f"Noise: {nspec}")
                ax.set_xlabel("Triangle Count N")
                ax.set_ylabel("Normalized Error")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            fig.suptitle(f"E5(a): Geometric Regularization Under Noise ({img_name})", fontsize=11, fontweight="bold")
            fig.tight_layout()
            p_a = fig_dir / f"e5a_train_test_{img_name}.png"
            fig.savefig(p_a, bbox_inches="tight")
            plt.close(fig)
            generated.append(p_a)

    e5b_hist_csv = exp_dir / "e5b_history.csv"
    if e5b_hist_csv.exists():
        df_bh = pd.read_csv(e5b_hist_csv)
        for img_name, idf in df_bh.groupby("image", sort=False):
            variants = list(dict.fromkeys(idf["pair_variant"].tolist()))
            fig, axes = plt.subplots(1, len(variants), figsize=(5.2 * len(variants), 4.0), dpi=160)
            if len(variants) == 1:
                axes = [axes]
            for ax, var in zip(axes, variants):
                vsub = idf[idf["pair_variant"] == var]
                grid, curves = _interp_curves_by_evals(vsub, group_col="mode", y_col="best_err")
                for label, (mean_y, std_y) in curves.items():
                    ax.plot(grid, mean_y, label=label, linewidth=2.0)
                    ax.fill_between(grid, mean_y - std_y, mean_y + std_y, alpha=0.18)
                ax.set_title(f"Pair B: {var}")
                ax.set_xlabel("Evaluations on Image B")
                ax.set_ylabel("Error on Image B")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            fig.suptitle(f"E5(b): Shape Transfer & Color Refit vs Scratch ({img_name})", fontsize=11, fontweight="bold")
            fig.tight_layout()
            p_b = fig_dir / f"e5b_transfer_{img_name}.png"
            fig.savefig(p_b, bbox_inches="tight")
            plt.close(fig)
            generated.append(p_b)

    return generated


def plot_e6(results_root: Path) -> list[Path]:
    exp_dir = results_root / "E6"
    hist_csv = exp_dir / "history.csv"
    runs_csv = exp_dir / "runs.csv"
    if not hist_csv.exists() or not runs_csv.exists():
        return []
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    hist_df = pd.read_csv(hist_csv)
    runs_df = pd.read_csv(runs_csv)

    for img_name, ihist in hist_df.groupby("image", sort=False):
        fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
        grid, curves = _interp_curves_by_evals(ihist, group_col="method", y_col="best_err")
        for label, (mean_y, std_y) in curves.items():
            ax.plot(grid, mean_y, label=label, linewidth=2.0)
            ax.fill_between(grid, mean_y - std_y, mean_y + std_y, alpha=0.18)
        ax.set_title(f"E6: Soft-Rasterize Adam & Memetic GA (Baldwin vs Lamarck) ({img_name})")
        ax.set_xlabel("Evaluations (Forward/Gradient Steps)")
        ax.set_ylabel("Hard-Rasterized Error")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        p_conv = fig_dir / f"e6_convergence_{img_name}.png"
        fig.savefig(p_conv, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_conv)

        iruns = runs_df[runs_df["image"] == img_name]
        methods = list(dict.fromkeys(iruns["method"].tolist()))
        fig2, axes2 = plt.subplots(1, len(methods) + 1, figsize=(2.4 * (len(methods) + 1), 2.8), dpi=160)
        tgt = _load_rgb(exp_dir / "images" / f"target_{img_name}.png")
        if tgt is not None:
            axes2[0].imshow(tgt)
        axes2[0].set_title("Target", fontsize=9, fontweight="bold")
        axes2[0].axis("off")
        for idx, m in enumerate(methods, start=1):
            brow = iruns[iruns["method"] == m].sort_values("best_err").iloc[0]
            im = _load_rgb(exp_dir / str(brow["image_path"]))
            if im is not None:
                axes2[idx].imshow(im)
            axes2[idx].set_title(f"{m}\nerr={brow['best_err']:.4f}", fontsize=8.5)
            axes2[idx].axis("off")
        fig2.suptitle(f"E6: Rendered Results ({img_name})", fontsize=11, y=1.05)
        fig2.tight_layout()
        p_grid = fig_dir / f"e6_grid_{img_name}.png"
        fig2.savefig(p_grid, bbox_inches="tight")
        plt.close(fig2)
        generated.append(p_grid)

    return generated


def plot_e8(results_root: Path) -> list[Path]:
    """Plot E8 checkpoint progression and final high-resolution comparisons."""
    exp_dir = results_root / "E8"
    runs_path = exp_dir / "runs.csv"
    snapshots_path = exp_dir / "snapshots.csv"
    if not runs_path.exists() or not snapshots_path.exists():
        return []
    runs = pd.read_csv(runs_path)
    snapshots = pd.read_csv(snapshots_path)
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for (image, n_triangles), group in runs.groupby(["image", "n_triangles"], sort=False):
        methods = list(dict.fromkeys(group["method"].tolist()))
        points = sorted(snapshots[
            (snapshots["image"] == image) & (snapshots["n_triangles"] == n_triangles)
        ]["requested_evals"].unique().tolist())
        if points:
            fig, axes = plt.subplots(
                len(methods), len(points) + 1,
                figsize=(2.35 * (len(points) + 1), 2.55 * len(methods)),
                dpi=160,
                squeeze=False,
            )
            target = _load_rgb(exp_dir / "images" / f"target_{image}.png")
            for row_idx, method in enumerate(methods):
                axes[row_idx, 0].imshow(target) if target is not None else None
                axes[row_idx, 0].set_title(f"{method}\nTarget", fontsize=8)
                axes[row_idx, 0].axis("off")
                best_seed = int(group[group["method"] == method].sort_values("best_err").iloc[0]["seed"])
                subset = snapshots[
                    (snapshots["image"] == image)
                    & (snapshots["n_triangles"] == n_triangles)
                    & (snapshots["method"] == method)
                    & (snapshots["seed"] == best_seed)
                ]
                for col_idx, requested in enumerate(points, start=1):
                    match = subset[subset["requested_evals"] == requested]
                    if not match.empty:
                        row = match.iloc[-1]
                        rendered = _load_rgb(exp_dir / str(row["image_path"]))
                        if rendered is not None:
                            axes[row_idx, col_idx].imshow(rendered)
                        axes[row_idx, col_idx].set_title(
                            f"{int(requested):,} evals\nerr={float(row['best_err']):.4f}", fontsize=8
                        )
                    axes[row_idx, col_idx].axis("off")
            fig.suptitle(f"E8 Evolution Progression: {image}, N={int(n_triangles)}", fontsize=11)
            fig.tight_layout()
            output = fig_dir / f"e8_progress_{image}_N{int(n_triangles)}.png"
            fig.savefig(output, bbox_inches="tight")
            plt.close(fig)
            generated.append(output)

        fig, axes = plt.subplots(1, len(methods) + 1, figsize=(3.0 * (len(methods) + 1), 3.25), dpi=160)
        target_highres = _load_rgb(exp_dir / "highres" / f"target_{image}.png")
        if target_highres is not None:
            axes[0].imshow(target_highres)
        axes[0].set_title("Target", fontsize=9, fontweight="bold")
        axes[0].axis("off")
        for idx, method in enumerate(methods, start=1):
            row = group[group["method"] == method].sort_values("best_err").iloc[0]
            final = _load_rgb(exp_dir / str(row["highres_path"]))
            if final is not None:
                axes[idx].imshow(final)
            axes[idx].set_title(f"{method}\nerr={float(row['best_err']):.4f}", fontsize=8.5)
            axes[idx].axis("off")
        fig.suptitle(f"E8 Final 512px Renders: {image}, N={int(n_triangles)}", fontsize=11)
        fig.tight_layout()
        output = fig_dir / f"e8_highres_{image}_N{int(n_triangles)}.png"
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)
        generated.append(output)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from saved Q6 experiment results")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["E1", "E2", "E3", "E4", "E5", "E6", "E8", "all"],
        help="Experiment to plot",
    )
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory")
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    exps = ["E1", "E2", "E3", "E4", "E5", "E6", "E8"] if args.exp == "all" else [args.exp]
    all_figs: list[Path] = []
    for e in exps:
        if e == "E1":
            all_figs.extend(plot_e1(rdir))
        elif e == "E2":
            all_figs.extend(plot_e2(rdir))
        elif e == "E3":
            all_figs.extend(plot_e3(rdir))
        elif e == "E4":
            all_figs.extend(plot_e4(rdir))
        elif e == "E5":
            all_figs.extend(plot_e5(rdir))
        elif e == "E6":
            all_figs.extend(plot_e6(rdir))
        elif e == "E8":
            all_figs.extend(plot_e8(rdir))

    print(f"[PLOT] Generated {len(all_figs)} figure(s):")
    for p in all_figs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
