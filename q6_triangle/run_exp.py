"""Unified CLI experiment runner for Question 6 (E1 through E8).

Saves raw results (CSV, JSON, genotypes, and rendered PNGs) to `<out_dir>/<exp>/`.
Figures are generated separately by `plot_results.py` from those saved artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from iec import iec_init, iec_step
from tri_ga.baseline_greedy import GreedyConfig, run_greedy_layer_ga
from tri_ga.fitness import CORE_METRICS, FitnessEvaluator, available_metrics
from tri_ga.ga import GAConfig, run_ga
from tri_ga.images import (
    add_noise,
    compute_mean_color,
    load_target_image,
    make_similar_pair,
    save_image_png,
)
from tri_ga.memetic import AdamConfig, run_adam_soft, run_memetic_ga
from tri_ga.nsga2 import NSGA2Config, run_nsga2
from tri_ga.rasterizer import render_individual, resolve_device


def _summarize_df(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    agg_spec: dict[str, list[str]] = {c: ["mean", "std"] for c in value_cols if c in df.columns}
    grouped = df.groupby(group_cols, sort=False).agg(agg_spec)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def run_e1(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E1: Compare fitness functions under identical seed, N, and evaluation budget + cross-evaluation."""
    exp_dir = out_root / "E1"
    img_dir = exp_dir / "images"
    geno_dir = exp_dir / "genotypes"
    img_dir.mkdir(parents=True, exist_ok=True)
    geno_dir.mkdir(parents=True, exist_ok=True)

    train_metrics = args.e1_metrics if args.e1_metrics else available_metrics(include_deep=args.include_deep)
    eval_metrics = available_metrics(include_deep=args.include_deep)

    run_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []

    for img_name in args.images:
        target_np = load_target_image(img_name, size=args.size)
        save_image_png(target_np, img_dir / f"target_{img_name}.png")
        bg_np = compute_mean_color(target_np)
        cross_eval = FitnessEvaluator(
            torch.as_tensor(target_np, dtype=torch.float32, device=dev),
            metric="l1",
            device=dev,
        )

        for m_name in train_metrics:
            for seed in args.seeds:
                cfg = GAConfig(
                    pop_size=args.pop_size,
                    max_evals=args.budget,
                    n_triangles=args.n_triangles,
                    variable_length=False,
                    crossover="spatial",
                    mut_rate=args.mut_rate,
                    mut_mode=args.mut_mode,
                    replacement=args.replacement,
                    base_sigma=args.sigma,
                    sigma_schedule="cosine",
                    ssaa=args.ssaa,
                    seed=seed,
                        compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                )
                print(f"[E1] image={img_name} metric={m_name} seed={seed} budget={args.budget}")
                res = run_ga(
                    target_img=target_np,
                    cfg=cfg,
                    metric=m_name,
                    device=dev,
                    bg_color=bg_np,
                )
                rendered_hwc = render_individual(
                    res.best_individual,
                    height=args.size,
                    width=args.size,
                    bg_color=torch.as_tensor(bg_np, dtype=torch.float32, device=dev),
                    device=dev,
                    ssaa=args.ssaa,
                )
                png_rel = f"images/{img_name}_{m_name}_seed{seed}.png"
                save_image_png(rendered_hwc, exp_dir / png_rel)
                res.best_individual.save_json(geno_dir / f"{img_name}_{m_name}_seed{seed}.json")

                scores = cross_eval.cross_evaluate_image(rendered_hwc, metrics=eval_metrics)
                row: dict[str, Any] = {
                    "image": img_name,
                    "train_metric": m_name,
                    "seed": seed,
                    "n_triangles": res.best_individual.n_triangles,
                    "total_evals": res.total_evals,
                    "elapsed_sec": res.elapsed_sec,
                    "image_path": png_rel,
                }
                row.update(scores)
                run_rows.append(row)

                for h_item in res.history:
                    hist_rows.append(
                        {
                            "image": img_name,
                            "train_metric": m_name,
                            "seed": seed,
                            **h_item,
                        }
                    )

    runs_df = pd.DataFrame(run_rows)
    hist_df = pd.DataFrame(hist_rows)
    val_cols = list(eval_metrics) + ["psnr", "elapsed_sec"]
    summary_df = _summarize_df(runs_df, ["image", "train_metric"], val_cols)

    runs_df.to_csv(exp_dir / "cross_eval_runs.csv", index=False)
    summary_df.to_csv(exp_dir / "cross_eval_summary.csv", index=False)
    hist_df.to_csv(exp_dir / "history.csv", index=False)

    meta = {
        "experiment": "E1",
        "device": str(dev),
        "size": args.size,
        "budget": args.budget,
        "pop_size": args.pop_size,
        "n_triangles": args.n_triangles,
        "seeds": args.seeds,
        "images": args.images,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "n_runs": len(run_rows),
    }
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_e2(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E2: Parameter sensitivity (population size, mutation rate/sigma/schedule, and triangle count N)."""
    exp_dir = out_root / "E2"
    img_dir = exp_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []

    mut_configs = [
        ("low_s0.03_r0.06", 0.06, 0.03, "cosine", "per_triangle", "generational"),
        ("mid_s0.10_r0.12_cos", 0.12, 0.10, "cosine", "per_triangle", "generational"),
        ("mid_s0.10_r0.12_const", 0.12, 0.10, "constant", "per_triangle", "generational"),
        ("self_adapt_r0.12", 0.12, 0.10, "self_adaptive", "per_triangle", "generational"),
        ("high_s0.25_r0.35", 0.35, 0.25, "cosine", "per_triangle", "generational"),
        ("one_triangle", args.mut_rate, args.sigma, "cosine", "one_triangle", "generational"),
        ("plus_replacement", args.mut_rate, args.sigma, "cosine", "per_triangle", "plus"),
        ("one_triangle_plus", args.mut_rate, args.sigma, "cosine", "one_triangle", "plus"),
    ]

    for img_name in args.images:
        target_np = load_target_image(img_name, size=args.size)
        save_image_png(target_np, img_dir / f"target_{img_name}.png")
        bg_np = compute_mean_color(target_np)
        eval_ref = FitnessEvaluator(
            torch.as_tensor(target_np, dtype=torch.float32, device=dev), metric="l1", device=dev
        )

        # (a) Population size sweep under identical evaluation budget
        if "pop" in args.e2_sweeps:
            for p_val in args.e2_pop_list:
                p_eff = min(p_val, args.budget)
                for seed in args.seeds:
                    cfg = GAConfig(
                        pop_size=p_eff,
                        max_evals=args.budget,
                        n_triangles=args.n_triangles,
                        elite_count=max(1, p_eff // 20),
                        crossover="spatial",
                        mut_rate=args.mut_rate,
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        sigma_schedule="cosine",
                        ssaa=args.ssaa,
                        seed=seed,
                        log_interval_gens=max(1, (args.budget // max(1, p_eff)) // 20),
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    print(f"[E2:pop] image={img_name} pop={p_eff} seed={seed}")
                    res = run_ga(target_np, cfg=cfg, metric=args.metric, device=dev, bg_color=bg_np)
                    rend = render_individual(
                        res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                    )
                    label = f"pop_{p_eff}"
                    img_rel = f"images/pop_{p_eff}_{img_name}_seed{seed}.png"
                    save_image_png(rend, exp_dir / img_rel)
                    scores = eval_ref.cross_evaluate_image(rend, metrics=("l1", "l2", "lab", "ssim"))
                    run_rows.append(
                        {
                            "sweep": "pop_size",
                            "setting": label,
                            "param_num": p_eff,
                            "image": img_name,
                            "seed": seed,
                            "best_err": res.best_individual.err,
                            "n_triangles": res.best_individual.n_triangles,
                            "total_evals": res.total_evals,
                            "elapsed_sec": res.elapsed_sec,
                            "image_path": img_rel,
                            **scores,
                        }
                    )
                    for h in res.history:
                        hist_rows.append(
                            {"sweep": "pop_size", "setting": label, "param_num": p_eff, "image": img_name, "seed": seed, **h}
                        )

        # (b) Mutation rate / sigma / schedule sweep
        if "mut" in args.e2_sweeps:
            for m_label, m_rate, m_sig, m_sched, m_mode, m_replacement in mut_configs:
                for seed in args.seeds:
                    cfg = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=args.budget,
                        n_triangles=args.n_triangles,
                        crossover="spatial",
                        mut_rate=m_rate,
                        mut_mode=m_mode,
                        replacement=m_replacement,
                        base_sigma=m_sig,
                        sigma_schedule=m_sched,
                        ssaa=args.ssaa,
                        seed=seed,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    print(f"[E2:mut] image={img_name} mut={m_label} seed={seed}")
                    res = run_ga(target_np, cfg=cfg, metric=args.metric, device=dev, bg_color=bg_np)
                    rend = render_individual(
                        res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                    )
                    img_rel = f"images/mut_{m_label}_{img_name}_seed{seed}.png"
                    save_image_png(rend, exp_dir / img_rel)
                    scores = eval_ref.cross_evaluate_image(rend, metrics=("l1", "l2", "lab", "ssim"))
                    run_rows.append(
                        {
                            "sweep": "mutation",
                            "setting": m_label,
                            "param_num": m_sig,
                            "image": img_name,
                            "seed": seed,
                            "best_err": res.best_individual.err,
                            "n_triangles": res.best_individual.n_triangles,
                            "total_evals": res.total_evals,
                            "elapsed_sec": res.elapsed_sec,
                            "image_path": img_rel,
                            **scores,
                        }
                    )
                    for h in res.history:
                        hist_rows.append(
                            {"sweep": "mutation", "setting": m_label, "param_num": m_sig, "image": img_name, "seed": seed, **h}
                        )

        # (c) Triangle count N sweep
        if "n_tri" in args.e2_sweeps:
            for n_val in args.e2_n_list:
                for seed in args.seeds:
                    cfg = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=args.budget,
                        n_triangles=n_val,
                        crossover="spatial",
                        mut_rate=max(0.06, min(0.30, 6.0 / max(1, n_val))),
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        sigma_schedule="cosine",
                        ssaa=args.ssaa,
                        seed=seed,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    print(f"[E2:N] image={img_name} N={n_val} seed={seed}")
                    res = run_ga(target_np, cfg=cfg, metric=args.metric, device=dev, bg_color=bg_np)
                    rend = render_individual(
                        res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                    )
                    label = f"N_{n_val}"
                    img_rel = f"images/N_{n_val}_{img_name}_seed{seed}.png"
                    save_image_png(rend, exp_dir / img_rel)
                    scores = eval_ref.cross_evaluate_image(rend, metrics=("l1", "l2", "lab", "ssim"))
                    run_rows.append(
                        {
                            "sweep": "n_triangles",
                            "setting": label,
                            "param_num": n_val,
                            "image": img_name,
                            "seed": seed,
                            "best_err": res.best_individual.err,
                            "n_triangles": n_val,
                            "total_evals": res.total_evals,
                            "elapsed_sec": res.elapsed_sec,
                            "image_path": img_rel,
                            **scores,
                        }
                    )
                    for h in res.history:
                        hist_rows.append(
                            {"sweep": "n_triangles", "setting": label, "param_num": n_val, "image": img_name, "seed": seed, **h}
                        )

    runs_df = pd.DataFrame(run_rows)
    hist_df = pd.DataFrame(hist_rows)
    summary_df = _summarize_df(
        runs_df, ["sweep", "setting", "image"], ["best_err", "l1", "l2", "lab", "ssim", "psnr", "elapsed_sec"]
    )
    runs_df.to_csv(exp_dir / "runs.csv", index=False)
    summary_df.to_csv(exp_dir / "summary.csv", index=False)
    hist_df.to_csv(exp_dir / "history.csv", index=False)

    meta = {"experiment": "E2", "size": args.size, "budget": args.budget, "metric": args.metric, "n_runs": len(run_rows)}
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_e3(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E3: Crossover comparison (none / uniform / spatial) + Greedy layer-by-layer baselines."""
    exp_dir = out_root / "E3"
    img_dir = exp_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    methods = ["none", "uniform", "spatial", "greedy_alpha05", "greedy_var_alpha"]
    run_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []

    for img_name in args.images:
        target_np = load_target_image(img_name, size=args.size)
        save_image_png(target_np, img_dir / f"target_{img_name}.png")
        bg_np = compute_mean_color(target_np)
        eval_ref = FitnessEvaluator(
            torch.as_tensor(target_np, dtype=torch.float32, device=dev), metric="l1", device=dev
        )

        for method in methods:
            for seed in args.seeds:
                print(f"[E3] image={img_name} method={method} seed={seed}")
                if method.startswith("greedy"):
                    fixed_a = 0.5 if method == "greedy_alpha05" else None
                    g_cfg = GreedyConfig(
                        n_triangles=args.n_triangles,
                        max_evals=args.budget,
                        layer_pop_size=max(16, min(args.pop_size, args.budget // max(1, args.n_triangles))),
                        fixed_alpha=fixed_a,
                        ssaa=args.ssaa,
                        seed=seed,
                    )
                    res = run_greedy_layer_ga(target_np, cfg=g_cfg, metric=args.metric, device=dev, bg_color=bg_np)
                else:
                    cfg = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=args.budget,
                        n_triangles=args.n_triangles,
                        crossover=method,
                        crossover_prob=0.0 if method == "none" else 0.85,
                        mut_rate=args.mut_rate,
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        sigma_schedule="cosine",
                        ssaa=args.ssaa,
                        seed=seed,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    res = run_ga(target_np, cfg=cfg, metric=args.metric, device=dev, bg_color=bg_np)

                rend = render_individual(
                    res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                )
                img_rel = f"images/{img_name}_{method}_seed{seed}.png"
                save_image_png(rend, exp_dir / img_rel)
                scores = eval_ref.cross_evaluate_image(rend, metrics=("l1", "l2", "lab", "ssim"))
                run_rows.append(
                    {
                        "image": img_name,
                        "method": method,
                        "seed": seed,
                        "best_err": res.best_individual.err,
                        "n_triangles": res.best_individual.n_triangles,
                        "total_evals": res.total_evals,
                        "elapsed_sec": res.elapsed_sec,
                        "image_path": img_rel,
                        **scores,
                    }
                )
                for h in res.history:
                    hist_rows.append({"image": img_name, "method": method, "seed": seed, **h})

    runs_df = pd.DataFrame(run_rows)
    hist_df = pd.DataFrame(hist_rows)
    summary_df = _summarize_df(
        runs_df, ["image", "method"], ["best_err", "l1", "l2", "lab", "ssim", "psnr", "elapsed_sec"]
    )
    runs_df.to_csv(exp_dir / "runs.csv", index=False)
    summary_df.to_csv(exp_dir / "summary.csv", index=False)
    hist_df.to_csv(exp_dir / "history.csv", index=False)
    meta = {"experiment": "E3", "methods": methods, "size": args.size, "budget": args.budget, "n_runs": len(run_rows)}
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_e4(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E4: Variable-length penalty lambda sweep + single-run NSGA-II Pareto front."""
    exp_dir = out_root / "E4"
    img_dir = exp_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    lambda_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    nsga_hist_rows: list[dict[str, Any]] = []

    for img_name in args.images:
        target_np = load_target_image(img_name, size=args.size)
        save_image_png(target_np, img_dir / f"target_{img_name}.png")
        bg_np = compute_mean_color(target_np)

        # (a) Penalized variable-length GA across lambda values
        for lam in args.e4_lambdas:
            for seed in args.seeds:
                cfg = GAConfig(
                    pop_size=args.pop_size,
                    max_evals=args.budget,
                    n_triangles=min(50, args.e4_n_max),
                    variable_length=True,
                    n_min=3,
                    n_max=args.e4_n_max,
                    init_n_min=5,
                    init_n_max=min(80, args.e4_n_max),
                    crossover="spatial",
                    mut_rate=args.mut_rate,
                    mut_mode=args.mut_mode,
                    replacement=args.replacement,
                    base_sigma=args.sigma,
                    add_prob=0.28,
                    del_prob=0.28,
                    ssaa=args.ssaa,
                    seed=seed,
                        compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                )
                print(f"[E4:lambda] image={img_name} lambda={lam:g} seed={seed}")
                res = run_ga(
                    target_np,
                    cfg=cfg,
                    metric=args.metric,
                    lambda_n=lam,
                    device=dev,
                    bg_color=bg_np,
                )
                rend = render_individual(
                    res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                )
                img_rel = f"images/{img_name}_lam{lam:.1e}_seed{seed}_N{res.best_individual.n_triangles}.png"
                save_image_png(rend, exp_dir / img_rel)
                lambda_rows.append(
                    {
                        "image": img_name,
                        "lambda_n": lam,
                        "seed": seed,
                        "n_triangles": res.best_individual.n_triangles,
                        "err": res.best_individual.err,
                        "fitness": res.best_individual.fitness,
                        "total_evals": res.total_evals,
                        "elapsed_sec": res.elapsed_sec,
                        "image_path": img_rel,
                    }
                )

        # (b) Multi-objective NSGA-II
        for seed in args.seeds:
            nsga_cfg = NSGA2Config(
                pop_size=max(40, args.pop_size),
                max_evals=args.budget,
                n_min=3,
                n_max=args.e4_n_max,
                crossover="spatial",
                mut_rate=args.mut_rate,
                base_sigma=args.sigma,
                ssaa=args.ssaa,
                seed=seed,
            )
            print(f"[E4:NSGA-II] image={img_name} seed={seed}")
            nsga_res = run_nsga2(target_np, cfg=nsga_cfg, metric=args.metric, device=dev, bg_color=bg_np)

            # Save up to 5 representative Pareto front images spanning [min_N .. max_N]
            front = nsga_res.pareto_front
            rep_indices = set()
            if len(front) <= 5:
                rep_indices = set(range(len(front)))
            else:
                rep_indices = {int(round(q)) for q in np.linspace(0, len(front) - 1, 5)}

            for idx, ind in enumerate(front):
                img_rel = ""
                if idx in rep_indices:
                    rend = render_individual(ind, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa)
                    img_rel = f"images/{img_name}_nsga2_seed{seed}_N{ind.n_triangles}.png"
                    save_image_png(rend, exp_dir / img_rel)
                pareto_rows.append(
                    {
                        "image": img_name,
                        "seed": seed,
                        "n_triangles": ind.n_triangles,
                        "err": ind.err,
                        "total_evals": nsga_res.total_evals,
                        "elapsed_sec": nsga_res.elapsed_sec,
                        "image_path": img_rel,
                    }
                )
            for h in nsga_res.history:
                nsga_hist_rows.append({"image": img_name, "seed": seed, **h})

    lam_df = pd.DataFrame(lambda_rows)
    par_df = pd.DataFrame(pareto_rows)
    nhist_df = pd.DataFrame(nsga_hist_rows)
    lam_df.to_csv(exp_dir / "lambda_runs.csv", index=False)
    par_df.to_csv(exp_dir / "nsga2_pareto.csv", index=False)
    nhist_df.to_csv(exp_dir / "nsga2_history.csv", index=False)

    meta = {
        "experiment": "E4",
        "lambdas": args.e4_lambdas,
        "n_max": args.e4_n_max,
        "metric": args.metric,
        "budget": args.budget,
    }
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _parse_noise_spec(spec: str) -> tuple[str, float]:
    s = spec.strip().lower()
    if s.startswith("gaussian_"):
        return "gaussian", float(s.split("_", 1)[1])
    if s in {"salt_pepper", "sp"}:
        return "salt_pepper", 0.10
    if s.startswith("salt_pepper_"):
        return "salt_pepper", float(s.split("salt_pepper_", 1)[1])
    return "gaussian", 0.10


def run_e5a(args: argparse.Namespace, dev: torch.device, exp_dir: Path) -> dict[str, Any]:
    """E5(a): Train on noisy image vs evaluate on held-out clean image across N."""
    img_dir = exp_dir / "images_e5a"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []

    for img_name in args.images:
        clean_np = load_target_image(img_name, size=args.size)
        save_image_png(clean_np, img_dir / f"clean_{img_name}.png")
        clean_eval = FitnessEvaluator(
            torch.as_tensor(clean_np, dtype=torch.float32, device=dev),
            metric=args.metric,
            device=dev,
        )

        for noise_spec in args.e5_noises:
            ntype, nparam = _parse_noise_spec(noise_spec)
            for seed in args.seeds:
                noise_rng = np.random.default_rng(seed * 7919 + 17)
                noisy_np = add_noise(
                    clean_np, noise_type=ntype, rng=noise_rng, sigma=nparam, amount=nparam
                )
                save_image_png(noisy_np, img_dir / f"noisy_{img_name}_{noise_spec}_seed{seed}.png")
                bg_np = compute_mean_color(noisy_np)

                for n_val in args.e5_n_list:
                    cfg = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=args.budget,
                        n_triangles=n_val,
                        crossover="spatial",
                        mut_rate=max(0.06, min(0.30, 5.0 / max(1, n_val))),
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        sigma_schedule="cosine",
                        ssaa=args.ssaa,
                        seed=seed,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    print(f"[E5a] image={img_name} noise={noise_spec} N={n_val} seed={seed}")
                    res = run_ga(
                        target_img=noisy_np,
                        cfg=cfg,
                        metric=args.metric,
                        device=dev,
                        bg_color=bg_np,
                        test_evaluator=clean_eval,
                    )
                    rend = render_individual(
                        res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                    )
                    test_err = float(clean_eval.compute_error(rend)[0].item())
                    test_l2 = float(clean_eval.compute_error(rend, metric="l2")[0].item())
                    img_rel = f"images_e5a/{img_name}_{noise_spec}_N{n_val}_seed{seed}.png"
                    save_image_png(rend, exp_dir / img_rel)

                    rows.append(
                        {
                            "image": img_name,
                            "noise": noise_spec,
                            "seed": seed,
                            "n_triangles": n_val,
                            "train_err": res.best_individual.err,
                            "test_err": test_err,
                            "test_psnr": 99.0 if test_l2 <= 1e-10 else float(-10.0 * np.log10(test_l2)),
                            "total_evals": res.total_evals,
                            "elapsed_sec": res.elapsed_sec,
                            "image_path": img_rel,
                        }
                    )
                    for h in res.history:
                        hist_rows.append(
                            {
                                "image": img_name,
                                "noise": noise_spec,
                                "seed": seed,
                                "n_triangles": n_val,
                                **h,
                            }
                        )

    runs_df = pd.DataFrame(rows)
    hist_df = pd.DataFrame(hist_rows)
    summary_df = _summarize_df(
        runs_df, ["image", "noise", "n_triangles"], ["train_err", "test_err", "test_psnr", "elapsed_sec"]
    )
    runs_df.to_csv(exp_dir / "e5a_runs.csv", index=False)
    summary_df.to_csv(exp_dir / "e5a_summary.csv", index=False)
    hist_df.to_csv(exp_dir / "e5a_history.csv", index=False)
    return {"e5a_runs": len(rows)}


def run_e5b(args: argparse.Namespace, dev: torch.device, exp_dir: Path) -> dict[str, Any]:
    """E5(b): Transfer from Image A -> similar Image B (shape-frozen color refit vs warm-start vs scratch)."""
    img_dir = exp_dir / "images_e5b"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []
    pair_variants = ["recolor", "shift_recolor"]

    for img_name in args.images:
        for variant in pair_variants:
            img_a, img_b = make_similar_pair(img_name, variant=variant, size=args.size)
            save_image_png(img_a, img_dir / f"sourceA_{img_name}.png")
            save_image_png(img_b, img_dir / f"targetB_{img_name}_{variant}.png")
            bg_a = compute_mean_color(img_a)
            bg_b = compute_mean_color(img_b)

            for seed in args.seeds:
                # Step 1: Evolve shapes + colors on Image A
                cfg_a = GAConfig(
                    pop_size=args.pop_size,
                    max_evals=args.budget,
                    n_triangles=args.n_triangles,
                    crossover="spatial",
                    mut_rate=args.mut_rate,
                    mut_mode=args.mut_mode,
                    replacement=args.replacement,
                    base_sigma=args.sigma,
                    ssaa=args.ssaa,
                    seed=seed,
                        compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                )
                print(f"[E5b:sourceA] image={img_name} variant={variant} seed={seed}")
                res_a = run_ga(img_a, cfg=cfg_a, metric=args.metric, device=dev, bg_color=bg_a)
                rend_a = render_individual(
                    res_a.best_individual, args.size, args.size, bg_a, device=dev, ssaa=args.ssaa
                )
                save_image_png(rend_a, img_dir / f"approxA_{img_name}_seed{seed}.png")

                # Step 2: Adapt/evolve on Image B under identical budget
                transfer_modes = [
                    ("shape_frozen_refit", res_a.best_individual, True),
                    ("warm_start_full", res_a.best_individual, False),
                    ("scratch", None, False),
                ]
                for mode_name, tmpl, freeze in transfer_modes:
                    cfg_b = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=args.budget,
                        n_triangles=args.n_triangles,
                        crossover="spatial",
                        mut_rate=0.20 if freeze else args.mut_rate,
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        freeze_shapes=freeze,
                        ssaa=args.ssaa,
                        seed=seed + 100,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    print(f"[E5b:targetB] image={img_name} variant={variant} mode={mode_name} seed={seed}")
                    res_b = run_ga(
                        img_b,
                        cfg=cfg_b,
                        metric=args.metric,
                        device=dev,
                        bg_color=bg_b,
                        template_individual=tmpl,
                    )
                    if freeze and tmpl is not None:
                        # Sanity invariant: shapes must remain identical to source A
                        assert np.allclose(res_b.best_individual.genes[:, :6], tmpl.genes[:, :6])

                    rend_b = render_individual(
                        res_b.best_individual, args.size, args.size, bg_b, device=dev, ssaa=args.ssaa
                    )
                    img_rel = f"images_e5b/{img_name}_{variant}_{mode_name}_seed{seed}.png"
                    save_image_png(rend_b, exp_dir / img_rel)
                    rows.append(
                        {
                            "image": img_name,
                            "pair_variant": variant,
                            "mode": mode_name,
                            "seed": seed,
                            "best_err": res_b.best_individual.err,
                            "source_a_err": res_a.best_individual.err,
                            "total_evals": res_b.total_evals,
                            "elapsed_sec": res_b.elapsed_sec,
                            "image_path": img_rel,
                        }
                    )
                    for h in res_b.history:
                        hist_rows.append(
                            {"image": img_name, "pair_variant": variant, "mode": mode_name, "seed": seed, **h}
                        )

    runs_df = pd.DataFrame(rows)
    hist_df = pd.DataFrame(hist_rows)
    summary_df = _summarize_df(
        runs_df, ["image", "pair_variant", "mode"], ["best_err", "elapsed_sec"]
    )
    runs_df.to_csv(exp_dir / "e5b_runs.csv", index=False)
    summary_df.to_csv(exp_dir / "e5b_summary.csv", index=False)
    hist_df.to_csv(exp_dir / "e5b_history.csv", index=False)
    return {"e5b_runs": len(rows)}


def run_e5(args: argparse.Namespace, dev: torch.device, out_root: Path, sub: str = "both") -> dict[str, Any]:
    exp_dir = out_root / "E5"
    exp_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"experiment": "E5", "size": args.size, "budget": args.budget, "metric": args.metric}
    if sub in {"both", "a"}:
        meta.update(run_e5a(args, dev=dev, exp_dir=exp_dir))
    if sub in {"both", "b"}:
        meta.update(run_e5b(args, dev=dev, exp_dir=exp_dir))
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_e6(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E6: Soft rasterize + Adam vs Darwinian GA vs Memetic GA (Baldwinian / Lamarckian)."""
    exp_dir = out_root / "E6"
    img_dir = exp_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []

    for img_name in args.images:
        target_np = load_target_image(img_name, size=args.size)
        save_image_png(target_np, img_dir / f"target_{img_name}.png")
        bg_np = compute_mean_color(target_np)
        eval_ref = FitnessEvaluator(
            torch.as_tensor(target_np, dtype=torch.float32, device=dev), metric="l1", device=dev
        )

        for method in args.e6_methods:
            for seed in args.seeds:
                print(f"[E6] image={img_name} method={method} seed={seed}")
                if method == "darwin_ga":
                    cfg = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=args.budget,
                        n_triangles=args.n_triangles,
                        crossover="spatial",
                        mut_rate=args.mut_rate,
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        ssaa=args.ssaa,
                        seed=seed,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    res = run_ga(target_np, cfg=cfg, metric=args.metric, device=dev, bg_color=bg_np)
                elif method == "adam_soft":
                    n_restarts = min(4, max(1, args.budget // 250))
                    a_cfg = AdamConfig(
                        n_triangles=args.n_triangles,
                        max_evals=args.budget,
                        n_restarts=n_restarts,
                        lr=0.05,
                        ssaa=args.ssaa,
                        seed=seed,
                        log_interval=max(1, (args.budget // n_restarts) // 20),
                    )
                    res = run_adam_soft(target_np, cfg=a_cfg, metric=args.metric, device=dev, bg_color=bg_np)
                elif method in {"lamarck_ga", "baldwin_ga"}:
                    m_mode = "lamarck" if method == "lamarck_ga" else "baldwin"
                    cfg = GAConfig(
                        pop_size=max(16, args.pop_size // 2),
                        max_evals=args.budget,
                        n_triangles=args.n_triangles,
                        crossover="spatial",
                        mut_rate=args.mut_rate,
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        ssaa=args.ssaa,
                        seed=seed,
                        log_interval_gens=2,
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    res = run_memetic_ga(
                        target_np,
                        cfg=cfg,
                        mode=m_mode,
                        local_steps=4,
                        local_top_k=min(4, max(2, cfg.pop_size // 8)),
                        local_lr=0.04,
                        metric=args.metric,
                        device=dev,
                        bg_color=bg_np,
                    )
                else:
                    raise ValueError(f"Unknown E6 method '{method}'.")

                rend = render_individual(
                    res.best_individual, args.size, args.size, bg_np, device=dev, ssaa=args.ssaa
                )
                img_rel = f"images/{img_name}_{method}_seed{seed}.png"
                save_image_png(rend, exp_dir / img_rel)
                scores = eval_ref.cross_evaluate_image(rend, metrics=("l1", "l2", "lab", "ssim"))
                run_rows.append(
                    {
                        "image": img_name,
                        "method": method,
                        "seed": seed,
                        "best_err": res.best_individual.err,
                        "best_plastic_err": res.extra.get("best_plastic_err", res.best_individual.err),
                        "total_evals": res.total_evals,
                        "elapsed_sec": res.elapsed_sec,
                        "image_path": img_rel,
                        **scores,
                    }
                )
                for h in res.history:
                    hist_rows.append({"image": img_name, "method": method, "seed": seed, **h})

    runs_df = pd.DataFrame(run_rows)
    hist_df = pd.DataFrame(hist_rows)
    summary_df = _summarize_df(
        runs_df, ["image", "method"], ["best_err", "best_plastic_err", "l1", "l2", "lab", "ssim", "psnr", "elapsed_sec"]
    )
    runs_df.to_csv(exp_dir / "runs.csv", index=False)
    summary_df.to_csv(exp_dir / "summary.csv", index=False)
    hist_df.to_csv(exp_dir / "history.csv", index=False)
    meta = {"experiment": "E6", "methods": args.e6_methods, "size": args.size, "budget": args.budget}
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_e8(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E8: large-budget standard-vs-Lamarck showcase with checkpoints and 512px renders."""
    exp_dir = out_root / "E8"
    image_dir = exp_dir / "images"
    snapshot_dir = exp_dir / "snapshots"
    genotype_dir = exp_dir / "genotypes"
    highres_dir = exp_dir / "highres"
    for directory in (image_dir, snapshot_dir, genotype_dir, highres_dir):
        directory.mkdir(parents=True, exist_ok=True)

    budget = int(args.e8_budget)
    requested_points = sorted({x for x in args.e8_snapshots if 0 < x < budget} | {budget})
    run_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []

    for img_name in args.images:
        target = load_target_image(img_name, size=args.size)
        target_highres = load_target_image(img_name, size=args.e8_highres_size)
        save_image_png(target, image_dir / f"target_{img_name}.png")
        save_image_png(target_highres, highres_dir / f"target_{img_name}.png")
        bg = compute_mean_color(target)
        evaluator = FitnessEvaluator(torch.as_tensor(target, dtype=torch.float32, device=dev), metric="l1", device=dev)

        for n_triangles in args.e8_n_list:
            for seed in args.seeds:
                for method in args.e8_methods:
                    print(f"[E8] image={img_name} N={n_triangles} method={method} seed={seed}")
                    callback_index = 0

                    def save_checkpoint(actual_evals: int, individual: Any) -> None:
                        nonlocal callback_index
                        requested = requested_points[min(callback_index, len(requested_points) - 1)]
                        callback_index += 1
                        stem = f"{img_name}_N{n_triangles}_{method}_seed{seed}_at{requested}"
                        genotype_rel = f"genotypes/{stem}.json"
                        image_rel = f"snapshots/{stem}.png"
                        individual.save_json(exp_dir / genotype_rel)
                        rendered = render_individual(individual, args.size, args.size, bg, device=dev, ssaa=args.ssaa)
                        save_image_png(rendered, exp_dir / image_rel)
                        snapshot_rows.append(
                            {
                                "image": img_name,
                                "n_triangles": n_triangles,
                                "method": method,
                                "seed": seed,
                                "requested_evals": requested,
                                "actual_evals": actual_evals,
                                "image_path": image_rel,
                                "genotype_path": genotype_rel,
                                "best_err": individual.err,
                            }
                        )

                    cfg = GAConfig(
                        pop_size=args.pop_size,
                        max_evals=budget,
                        n_triangles=n_triangles,
                        crossover=args.e8_crossover,
                        mut_rate=args.mut_rate,
                        mut_mode=args.mut_mode,
                        replacement=args.replacement,
                        base_sigma=args.sigma,
                        ssaa=args.ssaa,
                        seed=seed,
                        log_interval_gens=max(1, args.e8_log_interval),
                            compile_mode=args.compile,
                        compile_backend_mode=args.compile_mode,
                    )
                    if method == "standard_ga":
                        result = run_ga(
                            target,
                            cfg=cfg,
                            metric=args.metric,
                            device=dev,
                            bg_color=bg,
                            checkpoint_evals=requested_points,
                            checkpoint_callback=save_checkpoint,
                        )
                    elif method == "lamarck_ga":
                        result = run_memetic_ga(
                            target,
                            cfg=cfg,
                            mode="lamarck",
                            local_steps=args.e8_local_steps,
                            local_top_k=min(args.e8_local_top_k, cfg.pop_size),
                            local_lr=args.e8_local_lr,
                            metric=args.metric,
                            device=dev,
                            bg_color=bg,
                            checkpoint_evals=requested_points,
                            checkpoint_callback=save_checkpoint,
                        )
                    else:
                        raise ValueError(f"Unknown E8 method '{method}'")

                    final_stem = f"{img_name}_N{n_triangles}_{method}_seed{seed}"
                    genotype_rel = f"genotypes/{final_stem}.json"
                    highres_rel = f"highres/{final_stem}.png"
                    result.best_individual.save_json(exp_dir / genotype_rel)
                    highres = render_individual(
                        result.best_individual,
                        args.e8_highres_size,
                        args.e8_highres_size,
                        bg,
                        device=dev,
                        ssaa=args.ssaa,
                    )
                    save_image_png(highres, exp_dir / highres_rel)
                    final_small = render_individual(result.best_individual, args.size, args.size, bg, device=dev)
                    scores = evaluator.cross_evaluate_image(final_small, metrics=("l1", "l2", "lab", "ssim"))
                    run_rows.append(
                        {
                            "image": img_name,
                            "n_triangles": n_triangles,
                            "method": method,
                            "seed": seed,
                            "best_err": result.best_individual.err,
                            "total_evals": result.total_evals,
                            "elapsed_sec": result.elapsed_sec,
                            "genotype_path": genotype_rel,
                            "highres_path": highres_rel,
                            **scores,
                        }
                    )
                    for item in result.history:
                        history_rows.append(
                            {"image": img_name, "n_triangles": n_triangles, "method": method, "seed": seed, **item}
                        )

    runs = pd.DataFrame(run_rows)
    history = pd.DataFrame(history_rows)
    snapshots = pd.DataFrame(snapshot_rows)
    runs.to_csv(exp_dir / "runs.csv", index=False)
    history.to_csv(exp_dir / "history.csv", index=False)
    snapshots.to_csv(exp_dir / "snapshots.csv", index=False)
    _summarize_df(
        runs, ["image", "n_triangles", "method"], ["best_err", "l1", "l2", "lab", "ssim", "psnr", "elapsed_sec"]
    ).to_csv(exp_dir / "summary.csv", index=False)
    meta = {
        "experiment": "E8",
        "size": args.size,
        "highres_size": args.e8_highres_size,
        "budget": budget,
        "snapshot_evals": requested_points,
        "methods": args.e8_methods,
        "n_triangles": args.e8_n_list,
        "n_runs": len(run_rows),
    }
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_e7(args: argparse.Namespace, dev: torch.device, out_root: Path) -> dict[str, Any]:
    """E7: Initialize IEC HTML/candidate grid session and demonstrate 2 selection steps."""
    exp_dir = out_root / "E7"
    img_name = args.images[0]
    session_dir = exp_dir / f"session_{img_name}"

    manifest = iec_init(
        session_dir=session_dir,
        image=img_name,
        size=args.size,
        pop_size=9,
        n_triangles=args.n_triangles,
        variable_length=True,
        seed=args.seeds[0],
        device=str(dev),
    )
    # Run 2 automated mock selection steps picking the top-2 perceptual candidates
    for _ in range(2):
        metrics = manifest["candidate_metrics"]
        ranked = sorted(range(len(metrics)), key=lambda i: metrics[i].get("l1", 1.0))
        manifest = iec_step(session_dir=session_dir, selected=ranked[:2], device=str(dev))

    meta = {
        "experiment": "E7",
        "session_dir": str(session_dir),
        "html_gallery": manifest["html_gallery"],
        "final_generation": manifest["generation"],
    }
    (exp_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Question 6 Triangle Approximation Experiment Runner")
    p.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=["E1", "E2", "E3", "E4", "E5", "E5a", "E5b", "E6", "E7", "E8", "all"],
        help="Experiment ID to execute",
    )
    p.add_argument("--device", type=str, default="auto", help="Execution device: cpu | cuda | mps | auto")
    p.add_argument("--compile", choices=["auto", "on", "off"], default="auto", help="Compile hard rendering and fitness (auto: CUDA only)")
    p.add_argument("--compile-mode", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"], default="default", help="torch.compile mode when compilation is enabled")
    p.add_argument("--out-dir", type=str, default="results", help="Root output directory")
    p.add_argument("--size", type=int, default=128, help="Target square image resolution (HxW)")
    p.add_argument("--budget", type=int, default=20000, help="Candidate evaluation budget per run")
    p.add_argument("--pop-size", type=int, default=60, help="Default GA population size")
    p.add_argument("--n-triangles", type=int, default=50, help="Default fixed number of triangles N")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    p.add_argument(
        "--images",
        type=str,
        nargs="+",
        default=["astronaut", "chelsea", "geometric"],
        help="Target images (built-in names or file paths)",
    )
    p.add_argument("--metric", type=str, default="l1", help="Default fitness metric for E2..E6")
    p.add_argument("--mut-rate", type=float, default=0.12, help="Per-triangle mutation probability")
    p.add_argument(
        "--mut-mode",
        choices=["per_triangle", "one_triangle"],
        default="per_triangle",
        help="Mutate Bernoulli-selected triangles or exactly one triangle per child",
    )
    p.add_argument(
        "--replacement",
        choices=["generational", "plus"],
        default="generational",
        help="Elite generational replacement or (mu+lambda) best-survivor replacement",
    )
    p.add_argument("--sigma", type=float, default=0.10, help="Base Gaussian mutation sigma")
    p.add_argument("--ssaa", type=int, default=1, help="Supersampling anti-aliasing factor (1 or 2)")
    p.add_argument("--include-deep", action="store_true", help="Include optional LPIPS/CLIP metrics if installed")

    # Experiment-specific sweep overrides
    p.add_argument("--e1-metrics", type=str, nargs="+", default=None, help="Override metrics list for E1")
    p.add_argument("--e2-sweeps", type=str, nargs="+", default=["pop", "mut", "n_tri"], choices=["pop", "mut", "n_tri"])
    p.add_argument("--e2-pop-list", type=int, nargs="+", default=[20, 50, 100, 200])
    p.add_argument("--e2-n-list", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument(
        "--e4-lambdas",
        type=float,
        nargs="+",
        default=[0.0, 5e-5, 1.5e-4, 5e-4, 1.5e-3, 4e-3],
    )
    p.add_argument("--e4-n-max", type=int, default=120)
    p.add_argument("--e5-n-list", type=int, nargs="+", default=[5, 10, 25, 50, 100, 160])
    p.add_argument(
        "--e5-noises",
        type=str,
        nargs="+",
        default=["gaussian_0.1", "gaussian_0.2", "salt_pepper"],
    )
    p.add_argument(
        "--e6-methods",
        type=str,
        nargs="+",
        default=["darwin_ga", "adam_soft", "baldwin_ga", "lamarck_ga"],
    )
    p.add_argument("--e8-budget", type=int, default=300000, help="E8 evaluation budget per run")
    p.add_argument("--e8-n-list", type=int, nargs="+", default=[20, 50, 100])
    p.add_argument("--e8-methods", nargs="+", choices=["standard_ga", "lamarck_ga"], default=["standard_ga", "lamarck_ga"])
    p.add_argument("--e8-crossover", choices=["none", "uniform", "spatial"], default="spatial")
    p.add_argument("--e8-snapshots", type=int, nargs="+", default=[1000, 10000, 100000])
    p.add_argument("--e8-highres-size", type=int, default=512)
    p.add_argument("--e8-local-steps", type=int, default=4)
    p.add_argument("--e8-local-top-k", type=int, default=4)
    p.add_argument("--e8-local-lr", type=float, default=0.04)
    p.add_argument("--e8-log-interval", type=int, default=20)
    return p


def main() -> None:
    args = build_parser().parse_args()
    dev = resolve_device(args.device)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    exps = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"] if args.exp == "all" else [args.exp]
    for exp_name in exps:
        if exp_name == "E1":
            run_e1(args, dev=dev, out_root=out_root)
        elif exp_name == "E2":
            run_e2(args, dev=dev, out_root=out_root)
        elif exp_name == "E3":
            run_e3(args, dev=dev, out_root=out_root)
        elif exp_name == "E4":
            run_e4(args, dev=dev, out_root=out_root)
        elif exp_name == "E5":
            run_e5(args, dev=dev, out_root=out_root, sub="both")
        elif exp_name == "E5a":
            run_e5(args, dev=dev, out_root=out_root, sub="a")
        elif exp_name == "E5b":
            run_e5(args, dev=dev, out_root=out_root, sub="b")
        elif exp_name == "E6":
            run_e6(args, dev=dev, out_root=out_root)
        elif exp_name == "E7":
            run_e7(args, dev=dev, out_root=out_root)
        elif exp_name == "E8":
            run_e8(args, dev=dev, out_root=out_root)

    elapsed = time.perf_counter() - t_start
    print(f"[DONE] Completed {exps} on device={dev} in {elapsed:.2f}s -> {out_root}")


if __name__ == "__main__":
    main()
