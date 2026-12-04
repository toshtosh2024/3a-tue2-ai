"""Short throughput benchmark for the fixed-length triangle GA.

For compiled CUDA runs the first pass includes Dynamo/Inductor compilation. A
second, identical pass is reported as steady-state throughput.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from tri_ga.ga import GAConfig, run_ga
from tri_ga.images import load_target_image
from tri_ga.rasterizer import render_equivalence, resolve_device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_once(args: argparse.Namespace, tensor_ga: bool) -> tuple[object, float]:
    device = resolve_device(args.device)
    target = load_target_image(args.image, size=args.size)
    cfg = GAConfig(
        pop_size=args.pop_size,
        max_evals=args.budget,
        n_triangles=args.n_triangles,
        crossover=args.crossover,
        mut_rate=args.mut_rate,
        mut_mode=args.mut_mode,
        replacement=args.replacement,
        base_sigma=args.sigma,
        seed=args.seed,
        tensor_ga=tensor_ga,
        compile_mode=args.compile,
        compile_backend_mode=args.compile_mode,
        log_interval_gens=max(1, args.budget),
    )
    _sync(device)
    started = time.perf_counter()
    result = run_ga(target, cfg=cfg, metric=args.metric, device=device)
    _sync(device)
    return result, time.perf_counter() - started


def measure(args: argparse.Namespace, tensor_ga: bool) -> dict[str, float | int | str]:
    # The initial run is the compilation/warm-up cost. For eager runs this is
    # still useful as an explicit warm-up before the stable measurement.
    first, compile_seconds = _run_once(args, tensor_ga)
    result, steady_seconds = _run_once(args, tensor_ga)
    return {
        "engine": str(result.extra.get("engine", "unknown")),
        "device": str(resolve_device(args.device)),
        "compile": args.compile,
        "size": args.size,
        "n_triangles": args.n_triangles,
        "pop_size": args.pop_size,
        "evaluations": result.total_evals,
        "compile_seconds": compile_seconds,
        "steady_seconds": steady_seconds,
        "steady_evals_per_sec": result.total_evals / max(steady_seconds, 1e-12),
        # Kept for downstream scripts that consumed the R1 JSON schema.
        "seconds": steady_seconds,
        "evals_per_sec": result.total_evals / max(steady_seconds, 1e-12),
    }


def check_equivalence(args: argparse.Namespace) -> dict[str, float]:
    device = resolve_device(args.device)
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(args.seed)
    triangles = torch.rand((args.pop_size, args.n_triangles, 10), device=device, generator=gen)
    triangles[..., 9] = triangles[..., 9] * 0.9 + 0.05
    bg = torch.tensor([0.45, 0.50, 0.55], device=device)
    stats = render_equivalence(triangles, args.size, args.size, bg)
    stats["threshold"] = 1e-3
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark vectorized and legacy fixed-length GA throughput")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--image", default="geometric")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--n-triangles", type=int, default=30)
    parser.add_argument("--pop-size", type=int, default=32)
    parser.add_argument("--budget", type=int, default=320)
    parser.add_argument("--metric", default="l1")
    parser.add_argument("--crossover", choices=["none", "uniform", "spatial"], default="spatial")
    parser.add_argument("--mut-rate", type=float, default=0.12)
    parser.add_argument("--mut-mode", choices=["per_triangle", "one_triangle"], default="one_triangle")
    parser.add_argument("--replacement", choices=["generational", "plus"], default="plus")
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--compile-mode", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"], default="default")
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--check-equivalence", action="store_true", help="Measure eager/compiled hard-render agreement")
    parser.add_argument("--json", action="store_true", help="Emit one JSON object per measurement")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.check_equivalence:
        stats = check_equivalence(args)
        print("[EQUIVALENCE] " + json.dumps(stats, sort_keys=True))
    rows = [measure(args, tensor_ga=True)]
    if args.compare_legacy:
        rows.append(measure(args, tensor_ga=False))
    for row in rows:
        if args.json:
            print(json.dumps(row, sort_keys=True))
        else:
            print(
                f"[BENCH] engine={row['engine']} device={row['device']} compile={row['compile']} "
                f"size={row['size']} N={row['n_triangles']} pop={row['pop_size']} "
                f"compile/warmup={row['compile_seconds']:.4f}s steady={row['steady_seconds']:.4f}s "
                f"steady-evals/sec={row['steady_evals_per_sec']:.2f}"
            )


if __name__ == "__main__":
    main()
