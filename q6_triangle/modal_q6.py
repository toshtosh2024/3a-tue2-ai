"""Modal GPU runner for Question 6 (Triangle Image Approximation GA).

Executes Q6 unit/equivalence tests, throughput benchmarks, and E1-E8 experiments
on Modal GPUs (preferring NVIDIA A100 when available, falling back to NVIDIA L4),
persisting shard & merged outputs to a Modal Volume and downloading results
locally for aggregation and report comparison.

Examples:
    # 1) Small-budget smoke test across experiments (prefers A100, falls back to L4)
    modal run q6_triangle/modal_q6.py --mode smoke

    # 2) Production rerun matching Report Table 6-1 / colab_results budgets
    #    (with 3 seeds [0, 1, 2] on bug-fixed E2 & E6 for exact seed-0 + multi-seed comparison)
    modal run q6_triangle/modal_q6.py --mode production

    # 3) Run specific experiment(s) or force a specific GPU
    modal run q6_triangle/modal_q6.py --mode production --exps E2,E6 --gpu A100

    # 4) Re-download a completed run from Modal Volume to local disk
    modal run q6_triangle/modal_q6.py --download-only --run-tag <RUN_TAG> --local-out-dir q6_triangle/modal_results/production
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any

import modal

# ---------------------------------------------------------------------------
# Explicit Modal Resource, GPU Fallback, Timeout, Concurrency & Cost Constants
# ---------------------------------------------------------------------------
APP_NAME = "3a-tue2-ai-q6"
VOLUME_NAME = "3a-tue2-ai-q6-results"
VOL_MOUNT = "/vol"
REMOTE_Q6_DIR = "/root/q6_triangle"

# User preference: use A100 if available, otherwise fall back to L4.
PREFERRED_GPU = "A100"
FALLBACK_GPU = "L4"
GPU_FALLBACK_ORDER: list[str] = [PREFERRED_GPU, FALLBACK_GPU]
_ENV_GPU = os.environ.get("MODAL_Q6_GPU", "").strip()
DEFAULT_GPU_SPEC: str | list[str] = (
    [g.strip() for g in _ENV_GPU.split(",") if g.strip()]
    if "," in _ENV_GPU
    else (_ENV_GPU if _ENV_GPU else GPU_FALLBACK_ORDER)
)

CPU_CORES = 4.0  # 4 physical CPU cores per GPU worker container
MEMORY_MB = 16384  # 16 GiB RAM per GPU worker container
MAX_CONTAINERS = 8  # Explicit GPU parallelism limit (max 8 concurrent GPU containers)

SHARD_TIMEOUT_SEC = 3600  # 60 min timeout per shard execution
VERIFY_TIMEOUT_SEC = 1200  # 20 min timeout for pytest + bench verification
PLAN_MERGE_TIMEOUT_SEC = 900  # 15 min timeout for CPU shard planning / merging / plotting
STARTUP_TIMEOUT_SEC = 600  # 10 min container startup timeout

# Reference Modal on-demand pricing (modal.com/pricing, billed per second):
#   A100 (80 GB): $0.000747/s (~$2.6892/h)
#   A100 (40 GB): $0.000608/s (~$2.1888/h)
#   L4   (24 GB): $0.000206/s (~$0.7416/h)
#   CPU         : $0.0000131 / physical core / s (~$0.04716 / core-h)
#   Memory      : $0.00000222 / GiB / s (~$0.007992 / GiB-h)
MODAL_GPU_USD_PER_HOUR: dict[str, float] = {
    "A100-80GB": 0.000747 * 3600.0,  # $2.6892/h
    "A100-40GB": 0.000608 * 3600.0,  # $2.1888/h
    "L4": 0.000206 * 3600.0,  # $0.7416/h
}
MODAL_CPU_CORE_USD_PER_HOUR = 0.0000131 * 3600.0  # $0.04716 / core-h
MODAL_RAM_GIB_USD_PER_HOUR = 0.00000222 * 3600.0  # $0.007992 / GiB-h

Q6_DIR = Path(__file__).resolve().parent
REPO_ROOT = Q6_DIR.parent

app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

q6_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4",
        "numpy>=1.26",
        "scipy>=1.11",
        "matplotlib>=3.8",
        "pandas>=2.1",
        "scikit-image>=0.22",
        "opencv-python-headless>=4.8",
        "Pillow>=10.0",
        "pytest>=8.0",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_cache",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
        }
    )
    .add_local_dir(
        str(Q6_DIR),
        remote_path=REMOTE_Q6_DIR,
        ignore=[
            "colab_results",
            "results",
            "modal_results",
            ".torchinductor_cache",
            ".triton_cache",
            "__pycache__",
            ".pytest_cache",
            ".parallel",
        ],
    )
)


# ---------------------------------------------------------------------------
# Pricing & Tar archive helpers (stdlib only)
# ---------------------------------------------------------------------------
def classify_gpu_tier(gpu_name: str, total_vram_gib: float = 0.0) -> str:
    upper = gpu_name.upper()
    if "A100" in upper:
        if "80GB" in upper or total_vram_gib >= 60.0:
            return "A100-80GB"
        return "A100-40GB"
    if "L4" in upper:
        return "L4"
    return gpu_name or "UNKNOWN"


def hourly_rates_for_tier(tier: str, cpu_cores: float = CPU_CORES, memory_mb: int = MEMORY_MB) -> tuple[float, float]:
    gpu_rate = MODAL_GPU_USD_PER_HOUR.get(tier, MODAL_GPU_USD_PER_HOUR["A100-40GB"])
    cpu_ram_rate = cpu_cores * MODAL_CPU_CORE_USD_PER_HOUR + (memory_mb / 1024.0) * MODAL_RAM_GIB_USD_PER_HOUR
    return gpu_rate, gpu_rate + cpu_ram_rate


def _pack_dir_tar_gz(source_dir: Path, arcname_prefix: str = "") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for item in sorted(source_dir.rglob("*")):
            rel = item.relative_to(source_dir)
            arcname = str(Path(arcname_prefix) / rel) if arcname_prefix else str(rel)
            tf.add(str(item), arcname=arcname, recursive=False)
    return buf.getvalue()


def _unpack_tar_gz(data: bytes, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO(data)
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        try:
            tf.extractall(path=str(dest_dir), filter="data")
        except TypeError:
            tf.extractall(path=str(dest_dir))


# ---------------------------------------------------------------------------
# Experiment Configuration Presets
# ---------------------------------------------------------------------------
def build_experiment_specs(
    mode: str,
    selected_exps: list[str],
    seeds_override: list[int] | None = None,
    budget_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Construct CLI arg lists for each experiment under 'smoke', 'production', or 'production_sh'."""
    mode_key = mode.strip().lower()
    if mode_key not in {"smoke", "production", "production_sh"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from: smoke, production, production_sh")

    def scaled(val: int) -> str:
        return str(max(16, int(round(val * budget_scale))))

    specs: list[dict[str, Any]] = []

    if mode_key == "smoke":
        common = [
            "--device", "cuda",
            "--size", "64",
            "--pop-size", "16",
            "--n-triangles", "10",
            "--mut-rate", "0.12",
            "--mut-mode", "one_triangle",
            "--replacement", "plus",
            "--sigma", "0.10",
            "--ssaa", "1",
            "--compile", "on",
            "--compile-mode", "default",
        ]
        s_seeds = [str(s) for s in (seeds_override or [0])]
        table: dict[str, tuple[list[str], int]] = {
            "E1": (
                [*common, "--budget", scaled(160), "--images", "geometric", "--seeds", *s_seeds, "--e1-metrics", "l1", "lab", "saliency_l1"],
                0,
            ),
            "E2": (
                [*common, "--budget", scaled(160), "--metric", "lab", "--images", "geometric", "--seeds", *s_seeds, "--e2-pop-list", "8", "16", "--e2-n-list", "6", "10"],
                0,
            ),
            "E3": (
                [*common, "--budget", scaled(160), "--metric", "lab", "--images", "geometric", "--seeds", *s_seeds],
                0,
            ),
            "E4": (
                [
                    "--device", "cuda", "--size", "64", "--pop-size", "16", "--n-triangles", "10",
                    "--mut-rate", "0.12", "--mut-mode", "one_triangle", "--replacement", "plus",
                    "--sigma", "0.10", "--compile", "off", "--budget", scaled(160),
                    "--metric", "lab", "--e4-n-max", "20", "--e4-lambdas", "0.0", "0.001",
                    "--images", "geometric", "--seeds", *s_seeds,
                ],
                0,
            ),
            "E5": (
                [*common, "--budget", scaled(160), "--metric", "l1", "--images", "geometric", "--seeds", *s_seeds, "--e5-n-list", "6", "12", "--e5-noises", "gaussian_0.1"],
                0,
            ),
            "E6": (
                [*common, "--budget", scaled(160), "--metric", "l1", "--images", "geometric", "--seeds", *s_seeds, "--e6-methods", "darwin_ga", "adam_soft", "baldwin_ga", "lamarck_ga"],
                0,
            ),
            "E7": (
                ["--device", "cuda", "--compile", "off", "--size", "64", "--n-triangles", "10", "--images", "geometric", "--seeds", s_seeds[0]],
                0,
            ),
            "E8": (
                [
                    *common, "--budget", scaled(240), "--metric", "l1", "--images", "geometric", "--seeds", *s_seeds,
                    "--e8-budget", scaled(240), "--e8-n-list", "10", "--e8-methods", "standard_ga", "lamarck_ga",
                    "--e8-snapshots", "80", "160", "--e8-highres-size", "128",
                ],
                0,
            ),
        }
    elif mode_key == "production":
        # Matches Report Table 6-1 / colab_results budgets & settings for strict apples-to-apples comparison,
        # while running 3 seeds [0, 1, 2] on bug-fixed E2 & E6 so both seed=0 (exact baseline match)
        # and 3-seed mean+-std are obtained.
        common = [
            "--device", "cuda",
            "--size", "128",
            "--pop-size", "80",
            "--n-triangles", "50",
            "--mut-rate", "0.12",
            "--mut-mode", "one_triangle",
            "--replacement", "plus",
            "--sigma", "0.10",
            "--ssaa", "1",
            "--compile", "on",
            "--compile-mode", "default",
        ]
        s_012 = [str(s) for s in (seeds_override or [0, 1, 2])]
        s_01 = [str(s) for s in (seeds_override or [0, 1])]
        s_0 = [str(s) for s in (seeds_override or [0])]
        imgs_3 = ["astronaut", "chelsea", "geometric"]
        imgs_2 = ["astronaut", "geometric"]

        table = {
            "E1": ([*common, "--budget", scaled(60000), "--images", *imgs_3, "--seeds", *s_01], 0),
            "E2": ([*common, "--budget", scaled(40000), "--metric", "lab", "--images", *imgs_3, "--seeds", *s_012], 0),
            "E3": ([*common, "--budget", scaled(60000), "--metric", "lab", "--images", *imgs_3, "--seeds", *s_01], 0),
            "E4": (
                [
                    "--device", "cuda", "--size", "128", "--pop-size", "80", "--n-triangles", "50",
                    "--mut-rate", "0.12", "--mut-mode", "one_triangle", "--replacement", "plus",
                    "--sigma", "0.10", "--ssaa", "1", "--compile", "off",
                    "--budget", scaled(15000), "--metric", "lab", "--e4-n-max", "150",
                    "--images", *imgs_3, "--seeds", *s_0,
                ],
                0,
            ),
            "E5": (
                [
                    *common, "--budget", scaled(40000), "--metric", "l1",
                    "--images", *imgs_2, "--seeds", *s_0,
                    "--e5-n-list", "5", "10", "25", "50", "100", "160",
                    "--e5-noises", "gaussian_0.1", "gaussian_0.2", "salt_pepper",
                ],
                0,
            ),
            "E6": (
                [
                    *common, "--budget", scaled(20000), "--metric", "l1",
                    "--images", *imgs_3, "--seeds", *s_012,
                    "--e6-methods", "darwin_ga", "adam_soft", "baldwin_ga", "lamarck_ga",
                ],
                0,
            ),
            "E7": (
                ["--device", "cuda", "--compile", "off", "--size", "128", "--n-triangles", "40", "--images", "astronaut", "--seeds", s_0[0]],
                0,
            ),
            "E8": (
                [
                    *common, "--budget", scaled(250000), "--metric", "l1",
                    "--images", *imgs_3, "--seeds", *s_0,
                    "--e8-budget", scaled(250000), "--e8-n-list", "20", "50", "100",
                    "--e8-methods", "standard_ga", "lamarck_ga",
                ],
                20,  # Run standard_ga for N in {20, 50, 100} and lamarck_ga for N <= 20 (matching Report Table 6-9)
            ),
        }
    else:
        # Full aspirational budgets from experiments/production.sh
        common = [
            "--device", "cuda",
            "--size", "128",
            "--pop-size", "80",
            "--n-triangles", "50",
            "--mut-rate", "0.12",
            "--mut-mode", "one_triangle",
            "--replacement", "plus",
            "--sigma", "0.10",
            "--ssaa", "1",
            "--compile", "auto",
            "--compile-mode", "default",
        ]
        s_all = [str(s) for s in (seeds_override or [0, 1, 2])]
        imgs_4 = ["astronaut", "chelsea", "coffee", "geometric"]
        table = {
            "E1": ([*common, "--budget", scaled(120000), "--images", *imgs_4, "--seeds", *s_all], 0),
            "E2": ([*common, "--budget", scaled(100000), "--metric", "lab", "--images", *imgs_4, "--seeds", *s_all], 0),
            "E3": ([*common, "--budget", scaled(150000), "--metric", "lab", "--images", *imgs_4, "--seeds", *s_all], 0),
            "E4": ([*common, "--compile", "off", "--budget", scaled(60000), "--metric", "lab", "--e4-n-max", "150", "--images", *imgs_4, "--seeds", *s_all], 0),
            "E5": ([*common, "--budget", scaled(80000), "--metric", "l1", "--images", *imgs_4, "--seeds", *s_all], 0),
            "E6": ([*common, "--budget", scaled(40000), "--metric", "l1", "--images", *imgs_4, "--seeds", *s_all], 0),
            "E7": (["--device", "cuda", "--compile", "off", "--size", "128", "--n-triangles", "40", "--images", "astronaut", "--seeds", s_all[0]], 0),
            "E8": ([*common, "--budget", scaled(300000), "--metric", "l1", "--e8-budget", scaled(300000), "--images", *imgs_4, "--seeds", *s_all], 0),
        }

    for exp in selected_exps:
        if exp not in table:
            raise ValueError(f"Unknown experiment '{exp}'. Available: {sorted(table)}")
        cli_args, e8_lam_max = table[exp]
        specs.append({"exp": exp, "cli_args": cli_args, "e8_lamarck_max_n": e8_lam_max})
    return specs


# ---------------------------------------------------------------------------
# Remote Modal Functions & GPU Worker Class (A100 preferred, L4 fallback)
# ---------------------------------------------------------------------------
@app.function(
    image=q6_image,
    gpu=DEFAULT_GPU_SPEC,
    cpu=CPU_CORES,
    memory=MEMORY_MB,
    timeout=VERIFY_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    volumes={VOL_MOUNT: results_volume},
)
def verify_gpu_environment(
    run_tag: str,
    run_pytest: bool = True,
    compare_legacy: bool = True,
    bench_budget: int = 20000,
    bench_size: int = 128,
    bench_n_triangles: int = 50,
    bench_pop_size: int = 80,
) -> dict[str, Any]:
    """Run pytest (including CUDA & compile tests) and GPU throughput/equivalence benchmark."""
    import subprocess
    import torch

    t0 = time.perf_counter()
    os.chdir(REMOTE_Q6_DIR)

    cuda_ok = torch.cuda.is_available()
    if not cuda_ok:
        raise RuntimeError("CUDA is not available inside the Modal GPU container!")

    props = torch.cuda.get_device_properties(0)
    gpu_name = str(torch.cuda.get_device_name(0))
    vram_gib = float(round(props.total_memory / (1024**3), 2))
    env_info: dict[str, Any] = {
        "gpu_name": gpu_name,
        "gpu_tier": classify_gpu_tier(gpu_name, vram_gib),
        "total_vram_gib": vram_gib,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "torch_version": str(torch.__version__),
        "python_version": str(sys.version.split()[0]),
    }

    if run_pytest:
        pt_t0 = time.perf_counter()
        pt_env = os.environ.copy()
        pt_env["RUN_COMPILE_TESTS"] = "1"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=REMOTE_Q6_DIR,
            env=pt_env,
            text=True,
            capture_output=True,
            check=False,
        )
        env_info["pytest"] = {
            "returncode": proc.returncode,
            "elapsed_sec": round(time.perf_counter() - pt_t0, 2),
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
        }
        if proc.returncode != 0:
            raise RuntimeError(f"pytest failed on Modal ({gpu_name}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    bench_t0 = time.perf_counter()
    bench_cmd = [
        sys.executable,
        "bench.py",
        "--device",
        "cuda",
        "--size",
        str(bench_size),
        "--n-triangles",
        str(bench_n_triangles),
        "--pop-size",
        str(bench_pop_size),
        "--budget",
        str(bench_budget),
        "--compile",
        "on",
        "--compile-mode",
        "default",
        "--check-equivalence",
        *(["--compare-legacy"] if compare_legacy else []),
        "--json",
    ]
    b_proc = subprocess.run(bench_cmd, cwd=REMOTE_Q6_DIR, text=True, capture_output=True, check=False)
    if b_proc.returncode != 0:
        raise RuntimeError(f"bench.py failed on Modal ({gpu_name}):\nSTDOUT:\n{b_proc.stdout}\nSTDERR:\n{b_proc.stderr}")

    equivalence: dict[str, Any] = {}
    measurements: list[dict[str, Any]] = []
    for line in b_proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("[EQUIVALENCE]"):
            equivalence = json.loads(s[len("[EQUIVALENCE]") :].strip())
        elif s.startswith("{") and s.endswith("}"):
            measurements.append(json.loads(s))

    env_info["bench"] = {
        "elapsed_sec": round(time.perf_counter() - bench_t0, 2),
        "equivalence": equivalence,
        "measurements": measurements,
    }
    env_info["gpu_elapsed_sec"] = round(time.perf_counter() - t0, 2)

    vol_dir = Path(VOL_MOUNT) / "runs" / run_tag
    vol_dir.mkdir(parents=True, exist_ok=True)
    env_json = json.dumps(env_info, indent=2)
    (vol_dir / "verify_env.json").write_text(env_json, encoding="utf-8")
    results_volume.commit()
    # Ensure return payload contains strictly stdlib primitives (no TorchVersion subclasses)
    return json.loads(env_json)


@app.function(
    image=q6_image,
    cpu=2.0,
    memory=4096,
    timeout=PLAN_MERGE_TIMEOUT_SEC,
)
def plan_shards_remote(
    exp: str,
    cli_args: list[str],
    e8_lamarck_max_n: int = 0,
) -> list[dict[str, Any]]:
    """Plan isolated shard invocations using run_parallel.py's exact planner."""
    sys.path.insert(0, REMOTE_Q6_DIR)
    os.chdir(REMOTE_Q6_DIR)
    import run_parallel

    if exp == "E7":
        return [
            {
                "index": 0,
                "label": "E7:iec_session",
                "child_exp": "E7",
                "final_exp": "E7",
                "image": "astronaut",
                "seed": 0,
                "condition": "iec-init-and-step",
                "run_exp_args": ["--exp", "E7", *cli_args],
            }
        ]

    parser = run_parallel.build_parser()
    parsed = parser.parse_args(["--exp", exp, "--out-dir", "/tmp/plan_dummy", *cli_args])
    raw_tasks = run_parallel.plan_tasks(parsed)

    planned: list[dict[str, Any]] = []
    for task in raw_tasks:
        if exp == "E8" and e8_lamarck_max_n > 0:
            t_methods = task.overrides.get("e8_methods", [])
            t_ns = task.overrides.get("e8_n_list", [])
            if t_methods == ["lamarck_ga"] and t_ns and int(t_ns[0]) > e8_lamarck_max_n:
                continue

        cmd = run_parallel.build_command(parsed, parser, task, Path("/tmp/shard_placeholder"))
        assert cmd[4] == "--out-dir", f"Unexpected build_command layout: {cmd[:8]}"
        new_idx = len(planned)
        run_exp_args = [cmd[2], cmd[3], *cmd[6:]]
        planned.append(
            {
                "index": new_idx,
                "label": task.label,
                "child_exp": task.child_exp,
                "final_exp": task.final_exp,
                "image": task.image,
                "seed": task.seed,
                "condition": task.condition,
                "run_exp_args": run_exp_args,
            }
        )
    return planned


@app.cls(
    image=q6_image,
    gpu=DEFAULT_GPU_SPEC,
    cpu=CPU_CORES,
    memory=MEMORY_MB,
    max_containers=MAX_CONTAINERS,
    timeout=SHARD_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    volumes={VOL_MOUNT: results_volume},
)
class Q6GpuWorker:
    """Warm GPU worker (A100 preferred, L4 fallback) keeping TorchInductor / Dynamo kernels cached across shards."""

    @modal.enter()
    def setup(self) -> None:
        sys.path.insert(0, REMOTE_Q6_DIR)
        os.chdir(REMOTE_Q6_DIR)
        import torch
        import torch._dynamo
        import run_exp
        from tri_ga.rasterizer import resolve_device

        torch._dynamo.config.cache_size_limit = 128
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = 512

        self.torch = torch
        self.run_exp = run_exp
        self.resolve_device = resolve_device
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            self.gpu_name = torch.cuda.get_device_name(0)
            self.vram_gib = round(props.total_memory / (1024**3), 2)
        else:
            self.gpu_name = "cpu"
            self.vram_gib = 0.0
        self.gpu_tier = classify_gpu_tier(self.gpu_name, self.vram_gib)

    @modal.method()
    def execute_shard(self, payload: dict[str, Any]) -> dict[str, Any]:
        import pandas as pd

        t0 = time.perf_counter()
        run_tag: str = payload["run_tag"]
        idx: int = int(payload["index"])
        label: str = payload["label"]
        child_exp: str = payload["child_exp"]
        final_exp: str = payload["final_exp"]
        run_exp_args: list[str] = payload["run_exp_args"]
        resume: bool = bool(payload.get("resume", False))

        vol_shard_root = Path(VOL_MOUNT) / "runs" / run_tag / "shards" / final_exp / f"{idx:05d}"
        done_file = vol_shard_root / "_DONE.json"
        if resume:
            results_volume.reload()
            if done_file.exists() and (vol_shard_root / final_exp).is_dir():
                cached_meta = json.loads(done_file.read_text(encoding="utf-8"))
                tar_bytes = _pack_dir_tar_gz(vol_shard_root, arcname_prefix="")
                return {
                    **cached_meta,
                    "container_elapsed_sec": 0.0,
                    "resumed_from_volume": True,
                    "status": "RESUMED",
                    "tar_gz": tar_bytes,
                }

        tmp_root = Path(tempfile.mkdtemp(prefix=f"q6_{final_exp}_{idx:05d}_"))
        try:
            args = self.run_exp.build_parser().parse_args([*run_exp_args, "--out-dir", str(tmp_root)])
            dev = self.resolve_device(args.device)

            if child_exp == "E1":
                self.run_exp.run_e1(args, dev=dev, out_root=tmp_root)
            elif child_exp == "E2":
                self.run_exp.run_e2(args, dev=dev, out_root=tmp_root)
            elif child_exp == "E3":
                self.run_exp.run_e3(args, dev=dev, out_root=tmp_root)
            elif child_exp == "E4":
                self.run_exp.run_e4(args, dev=dev, out_root=tmp_root)
            elif child_exp == "E5":
                self.run_exp.run_e5(args, dev=dev, out_root=tmp_root, sub="both")
            elif child_exp == "E5a":
                self.run_exp.run_e5(args, dev=dev, out_root=tmp_root, sub="a")
            elif child_exp == "E5b":
                self.run_exp.run_e5(args, dev=dev, out_root=tmp_root, sub="b")
            elif child_exp == "E6":
                self.run_exp.run_e6(args, dev=dev, out_root=tmp_root)
            elif child_exp == "E7":
                self.run_exp.run_e7(args, dev=dev, out_root=tmp_root)
            elif child_exp == "E8":
                self.run_exp.run_e8(args, dev=dev, out_root=tmp_root)
            else:
                raise ValueError(f"Unsupported child_exp '{child_exp}'")

            if dev.type == "cuda":
                self.torch.cuda.synchronize(dev)

            shard_exp_dir = tmp_root / final_exp
            if not shard_exp_dir.is_dir():
                raise RuntimeError(f"Expected shard directory {shard_exp_dir} was not created.")

            # Extract brief preview metrics from raw CSV if available
            preview = ""
            for csv_name in ("runs.csv", "cross_eval_runs.csv", "lambda_runs.csv", "e5a_runs.csv", "e5b_runs.csv"):
                csv_path = shard_exp_dir / csv_name
                if csv_path.exists():
                    df = pd.read_csv(csv_path)
                    if not df.empty:
                        cols = [c for c in ("best_err", "best_plastic_err", "l1", "lab", "err", "test_err", "psnr") if c in df.columns]
                        if cols:
                            means = {c: round(float(df[c].mean()), 5) for c in cols}
                            preview = f"rows={len(df)} " + " ".join(f"{k}={v:.4f}" for k, v in means.items())
                    break

            # Persist shard to Modal Volume
            if vol_shard_root.exists():
                shutil.rmtree(vol_shard_root)
            vol_shard_root.mkdir(parents=True, exist_ok=True)
            shutil.copytree(shard_exp_dir, vol_shard_root / final_exp)

            elapsed_sec = time.perf_counter() - t0
            done_meta = {
                "index": idx,
                "label": label,
                "final_exp": final_exp,
                "child_exp": child_exp,
                "gpu_name": self.gpu_name,
                "gpu_tier": self.gpu_tier,
                "container_elapsed_sec": round(elapsed_sec, 3),
                "preview": preview,
            }
            done_json = json.dumps(done_meta, indent=2)
            done_file.write_text(done_json, encoding="utf-8")
            results_volume.commit()

            tar_bytes = _pack_dir_tar_gz(tmp_root)
            return {
                **json.loads(done_json),
                "resumed_from_volume": False,
                "status": "OK",
                "tar_gz": tar_bytes,
            }
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


@app.function(
    image=q6_image,
    cpu=4.0,
    memory=8192,
    timeout=PLAN_MERGE_TIMEOUT_SEC,
    volumes={VOL_MOUNT: results_volume},
)
def merge_and_plot_remote(
    run_tag: str,
    exp: str,
    cli_args: list[str],
    n_shards: int,
    run_plots: bool = True,
) -> dict[str, Any]:
    """Merge completed shards on the Modal Volume, run plot_results.py, and return tar.gz."""
    import subprocess

    t0 = time.perf_counter()
    sys.path.insert(0, REMOTE_Q6_DIR)
    os.chdir(REMOTE_Q6_DIR)
    import run_parallel

    shards_base = Path(VOL_MOUNT) / "runs" / run_tag / "shards" / exp
    shard_roots = [shards_base / f"{i:05d}" for i in range(n_shards)]

    for attempt in range(6):
        results_volume.reload()
        missing = [str(r / exp) for r in shard_roots if not (r / exp).is_dir()]
        if not missing:
            break
        if attempt == 5:
            raise RuntimeError(f"Missing shard directories on Volume for {exp}: {missing[:5]}")
        time.sleep(1.5)

    merged_root = Path(VOL_MOUNT) / "runs" / run_tag / "merged"
    merged_exp_dir = merged_root / exp
    if merged_exp_dir.exists():
        shutil.rmtree(merged_exp_dir)
    merged_root.mkdir(parents=True, exist_ok=True)

    if exp == "E7":
        shutil.copytree(shard_roots[0] / "E7", merged_exp_dir)
    else:
        parser = run_parallel.build_parser()
        parsed = parser.parse_args(["--exp", exp, "--out-dir", str(merged_root), *cli_args])
        tmp_stage = Path(tempfile.mkdtemp(prefix=f"merge_{exp}_")) / exp
        try:
            run_parallel.merge_shards(exp, parsed, shard_roots, tmp_stage)
            shutil.copytree(tmp_stage, merged_exp_dir)
        finally:
            shutil.rmtree(tmp_stage.parent, ignore_errors=True)

    plot_stdout = ""
    if run_plots and exp != "E7":
        p_proc = subprocess.run(
            [sys.executable, "plot_results.py", "--exp", exp, "--results-dir", str(merged_root)],
            cwd=REMOTE_Q6_DIR,
            text=True,
            capture_output=True,
            check=False,
        )
        if p_proc.returncode != 0:
            raise RuntimeError(f"plot_results.py failed for {exp}:\nSTDOUT:\n{p_proc.stdout}\nSTDERR:\n{p_proc.stderr}")
        plot_stdout = p_proc.stdout.strip()

    results_volume.commit()
    tar_bytes = _pack_dir_tar_gz(merged_exp_dir, arcname_prefix=exp)
    return {
        "exp": exp,
        "merged_vol_path": str(merged_exp_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "plot_stdout": plot_stdout,
        "tar_gz": tar_bytes,
    }


@app.function(
    image=q6_image,
    cpu=2.0,
    memory=4096,
    timeout=PLAN_MERGE_TIMEOUT_SEC,
    volumes={VOL_MOUNT: results_volume},
)
def save_manifest_remote(run_tag: str, manifest: dict[str, Any]) -> str:
    results_volume.reload()
    out_path = Path(VOL_MOUNT) / "runs" / run_tag / "run_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results_volume.commit()
    return str(out_path)


@app.function(
    image=q6_image,
    cpu=2.0,
    memory=4096,
    timeout=PLAN_MERGE_TIMEOUT_SEC,
    volumes={VOL_MOUNT: results_volume},
)
def download_run_remote(run_tag: str) -> dict[str, Any]:
    """Pack merged results + manifest + verify_env.json from Modal Volume for local download."""
    results_volume.reload()
    run_dir = Path(VOL_MOUNT) / "runs" / run_tag
    if not run_dir.is_dir():
        available = sorted(p.name for p in (Path(VOL_MOUNT) / "runs").glob("*") if p.is_dir()) if (Path(VOL_MOUNT) / "runs").exists() else []
        raise FileNotFoundError(f"Run tag '{run_tag}' not found on Volume '{VOLUME_NAME}'. Available: {available}")

    merged_dir = run_dir / "merged"
    tar_bytes = _pack_dir_tar_gz(merged_dir) if merged_dir.is_dir() else b""
    verify_json = (run_dir / "verify_env.json").read_text(encoding="utf-8") if (run_dir / "verify_env.json").exists() else "{}"
    manifest_json = (run_dir / "run_manifest.json").read_text(encoding="utf-8") if (run_dir / "run_manifest.json").exists() else "{}"
    return {
        "run_tag": run_tag,
        "merged_tar_gz": tar_bytes,
        "verify_env": json.loads(verify_json),
        "manifest": json.loads(manifest_json),
    }


# ---------------------------------------------------------------------------
# Local Orchestrator Entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    mode: str = "smoke",
    exps: str = "all",
    gpu: str = "auto",
    max_containers: int = MAX_CONTAINERS,
    shard_timeout_sec: int = SHARD_TIMEOUT_SEC,
    local_out_dir: str = "",
    run_tag: str = "",
    run_verify: bool = True,
    run_plots: bool = True,
    seeds_override: str = "",
    budget_scale: float = 1.0,
    resume: bool = False,
    download_only: bool = False,
) -> None:
    """Orchestrate Q6 experiments on Modal GPUs (A100 preferred, L4 fallback) with live progress logging."""
    ts_str = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S")
    tag = run_tag.strip() or f"{mode.strip().lower()}-{ts_str}"

    if local_out_dir.strip():
        out_root = Path(local_out_dir.strip()).expanduser().resolve()
    else:
        out_root = (Q6_DIR / "modal_results" / mode.strip().lower()).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    logs_dir = REPO_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"modal_q6_{tag}.log"

    def log(msg: str) -> None:
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    if download_only:
        if not run_tag.strip():
            raise ValueError("--download-only requires --run-tag <TAG>")
        log(f"Downloading run '{tag}' from Modal Volume '{VOLUME_NAME}' -> {out_root}")
        bundle = download_run_remote.remote(tag)
        if bundle["merged_tar_gz"]:
            _unpack_tar_gz(bundle["merged_tar_gz"], out_root)
        if bundle["verify_env"]:
            (out_root / "verify_env.json").write_text(json.dumps(bundle["verify_env"], indent=2), encoding="utf-8")
        if bundle["manifest"]:
            (out_root / "run_manifest.json").write_text(json.dumps(bundle["manifest"], indent=2), encoding="utf-8")
        log(f"Download complete -> {out_root}")
        return

    all_default_exps = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
    if exps.strip().lower() == "all":
        selected_exps = all_default_exps
    else:
        selected_exps = [x.strip().upper() for x in exps.split(",") if x.strip()]

    parsed_seeds: list[int] | None = None
    if seeds_override.strip():
        parsed_seeds = [int(x) for x in seeds_override.replace(",", " ").split() if x.strip()]

    specs = build_experiment_specs(
        mode=mode,
        selected_exps=selected_exps,
        seeds_override=parsed_seeds,
        budget_scale=budget_scale,
    )

    gpu_req = gpu.strip()
    gpu_policy_desc = (
        f"auto ({PREFERRED_GPU} preferred -> {FALLBACK_GPU} fallback)"
        if gpu_req.lower() == "auto"
        else gpu_req
    )

    log(
        f"Starting Modal Q6 run: tag={tag} mode={mode} gpu_policy='{gpu_policy_desc}' "
        f"max_containers={max_containers} shard_timeout={shard_timeout_sec}s "
        f"verify_timeout={VERIFY_TIMEOUT_SEC}s merge_timeout={PLAN_MERGE_TIMEOUT_SEC}s "
        f"exps={selected_exps} resume={resume} out_root={out_root}"
    )
    log(f"Progress log file: {log_path}")

    wall_t0 = time.perf_counter()
    gpu_seconds_by_tier: dict[str, float] = {}
    verify_result: dict[str, Any] = {}
    pinned_gpu_override: str | None = None if gpu_req.lower() == "auto" else gpu_req

    def record_gpu_sec(tier: str, sec: float) -> None:
        if sec > 0:
            gpu_seconds_by_tier[tier] = gpu_seconds_by_tier.get(tier, 0.0) + sec

    if run_verify:
        is_smoke = mode.strip().lower() == "smoke"
        bench_budget = 1600 if is_smoke else 20000
        compare_legacy = not is_smoke
        if pinned_gpu_override is not None:
            log(f"[VERIFY] Running pytest (CUDA + compile) and bench.py (budget={bench_budget}) on {pinned_gpu_override}...")
            verify_fn = verify_gpu_environment.with_options(
                gpu=pinned_gpu_override,
                timeout=VERIFY_TIMEOUT_SEC,
                volumes={VOL_MOUNT: results_volume},
            )
            verify_result = verify_fn.remote(
                run_tag=tag,
                run_pytest=True,
                compare_legacy=compare_legacy,
                bench_budget=bench_budget,
            )
        else:
            log(
                f"[VERIFY] Probing preferred GPU '{PREFERRED_GPU}' with pytest (CUDA + compile) "
                f"and bench.py (budget={bench_budget})..."
            )
            try:
                verify_a100 = verify_gpu_environment.with_options(
                    gpu=PREFERRED_GPU,
                    timeout=VERIFY_TIMEOUT_SEC,
                    volumes={VOL_MOUNT: results_volume},
                )
                verify_result = verify_a100.remote(
                    run_tag=tag,
                    run_pytest=True,
                    compare_legacy=compare_legacy,
                    bench_budget=bench_budget,
                )
                pinned_gpu_override = PREFERRED_GPU
                log(f"[GPU] Preferred GPU '{PREFERRED_GPU}' succeeded; pinning worker pool to '{PREFERRED_GPU}'.")
            except (modal.exception.InvalidError, modal.exception.NotFoundError, modal.exception.PermissionDeniedError, TimeoutError) as exc:
                log(f"[VERIFY] {PREFERRED_GPU} unavailable ({type(exc).__name__}: {exc}); falling back to {FALLBACK_GPU}...")
                pinned_gpu_override = FALLBACK_GPU
                verify_fn = verify_gpu_environment.with_options(
                    gpu=FALLBACK_GPU,
                    timeout=VERIFY_TIMEOUT_SEC,
                    volumes={VOL_MOUNT: results_volume},
                )
                verify_result = verify_fn.remote(
                    run_tag=tag,
                    run_pytest=True,
                    compare_legacy=compare_legacy,
                    bench_budget=bench_budget,
                )

        v_gpu_sec = float(verify_result.get("gpu_elapsed_sec", 0.0))
        v_tier = str(verify_result.get("gpu_tier", classify_gpu_tier(str(verify_result.get("gpu_name", "")))))
        record_gpu_sec(v_tier, v_gpu_sec)
        (out_root / "verify_env.json").write_text(json.dumps(verify_result, indent=2), encoding="utf-8")
        eq = verify_result.get("bench", {}).get("equivalence", {})
        meas = verify_result.get("bench", {}).get("measurements", [])
        steady_str = ", ".join(f"{m.get('engine')}:{m.get('steady_evals_per_sec', 0):.0f} evals/s" for m in meas)
        log(
            f"[VERIFY] OK gpu='{verify_result.get('gpu_name')}' (tier={v_tier}, vram={verify_result.get('total_vram_gib')} GiB) "
            f"torch={verify_result.get('torch_version')} mean_abs_diff={eq.get('mean_abs_diff', -1):.2e} "
            f"({steady_str}) in {v_gpu_sec:.1f}s"
        )

    if pinned_gpu_override is not None or max_containers != MAX_CONTAINERS or shard_timeout_sec != SHARD_TIMEOUT_SEC:
        worker_cls = Q6GpuWorker.with_options(
            gpu=pinned_gpu_override,
            max_containers=max_containers,
            timeout=shard_timeout_sec,
            volumes={VOL_MOUNT: results_volume},
        )
        worker = worker_cls()
    else:
        worker = Q6GpuWorker()

    exp_summaries: list[dict[str, Any]] = []
    local_shards_cache = out_root / ".shards"

    for spec in specs:
        exp = spec["exp"]
        cli_args = spec["cli_args"]
        e8_lam_max = spec["e8_lamarck_max_n"]

        exp_wall_t0 = time.perf_counter()
        planned = plan_shards_remote.remote(exp=exp, cli_args=cli_args, e8_lamarck_max_n=e8_lam_max)
        n_shards = len(planned)
        log(f"[{exp}] Planned {n_shards} shard(s) (max_containers={min(max_containers, n_shards)}, policy='{gpu_policy_desc}')")

        payloads = [{**item, "run_tag": tag, "resume": resume} for item in planned]
        exp_gpu_sec = 0.0
        exp_gpu_by_tier: dict[str, float] = {}
        completed = 0

        for res in worker.execute_shard.map(payloads, order_outputs=False):
            completed += 1
            s_idx = int(res["index"])
            s_sec = float(res["container_elapsed_sec"])
            s_tier = str(res.get("gpu_tier") or classify_gpu_tier(str(res.get("gpu_name", ""))))
            exp_gpu_sec += s_sec
            exp_gpu_by_tier[s_tier] = exp_gpu_by_tier.get(s_tier, 0.0) + s_sec
            record_gpu_sec(s_tier, s_sec)

            # Stream shard output directly to local backup directory immediately
            local_shard_dir = local_shards_cache / exp / f"{s_idx:05d}"
            if local_shard_dir.exists():
                shutil.rmtree(local_shard_dir)
            _unpack_tar_gz(res["tar_gz"], local_shard_dir)

            preview = f" | {res['preview']}" if res.get("preview") else ""
            status_str = res.get("status", "OK")
            log(f"[{exp} {completed:03d}/{n_shards:03d}] {status_str} {res['label']} ({s_sec:.1f}s on {res['gpu_name']}){preview}")

        log(f"[{exp}] All {n_shards} shard(s) finished (sum_gpu_sec={exp_gpu_sec:.1f}s). Merging & plotting on Volume...")
        merged_res = merge_and_plot_remote.remote(
            run_tag=tag,
            exp=exp,
            cli_args=cli_args,
            n_shards=n_shards,
            run_plots=run_plots,
        )

        dest_exp_dir = out_root / exp
        if dest_exp_dir.exists():
            shutil.rmtree(dest_exp_dir)
        _unpack_tar_gz(merged_res["tar_gz"], out_root)

        exp_wall_sec = time.perf_counter() - exp_wall_t0
        log(
            f"[{exp}] Published -> {dest_exp_dir} & Volume:{merged_res['merged_vol_path']} "
            f"(wall={exp_wall_sec:.1f}s, gpu_sum={exp_gpu_sec:.1f}s)"
        )
        exp_summaries.append(
            {
                "experiment": exp,
                "n_shards": n_shards,
                "wall_elapsed_sec": round(exp_wall_sec, 2),
                "gpu_container_sec": round(exp_gpu_sec, 2),
                "gpu_seconds_by_tier": {k: round(v, 2) for k, v in exp_gpu_by_tier.items()},
                "cli_args": cli_args,
                "e8_lamarck_max_n": e8_lam_max,
            }
        )

    # Clean up temporary local shard staging once all requested experiments merged
    shutil.rmtree(local_shards_cache, ignore_errors=True)

    total_wall_sec = time.perf_counter() - wall_t0
    total_gpu_seconds = sum(gpu_seconds_by_tier.values())
    total_gpu_hours = total_gpu_seconds / 3600.0

    est_gpu_only_usd = 0.0
    est_full_container_usd = 0.0
    tier_breakdown: dict[str, dict[str, float]] = {}
    for tier, sec in sorted(gpu_seconds_by_tier.items()):
        hrs = sec / 3600.0
        g_rate, c_rate = hourly_rates_for_tier(tier)
        g_cost = hrs * g_rate
        c_cost = hrs * c_rate
        est_gpu_only_usd += g_cost
        est_full_container_usd += c_cost
        tier_breakdown[tier] = {
            "gpu_seconds": round(sec, 2),
            "gpu_hours": round(hrs, 4),
            "gpu_usd_per_hour": round(g_rate, 4),
            "full_container_usd_per_hour": round(c_rate, 4),
            "estimated_gpu_only_usd": round(g_cost, 4),
            "estimated_full_container_usd": round(c_cost, 4),
        }

    manifest: dict[str, Any] = {
        "run_tag": tag,
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
        "gpu_policy": gpu_policy_desc,
        "gpu_fallback_order": GPU_FALLBACK_ORDER,
        "gpu_hardware_verify": verify_result.get("gpu_name", "not_verified"),
        "cpu_cores_per_container": CPU_CORES,
        "memory_mb_per_container": MEMORY_MB,
        "max_containers": max_containers,
        "shard_timeout_sec": shard_timeout_sec,
        "verify_timeout_sec": VERIFY_TIMEOUT_SEC,
        "plan_merge_timeout_sec": PLAN_MERGE_TIMEOUT_SEC,
        "startup_timeout_sec": STARTUP_TIMEOUT_SEC,
        "volume_name": VOLUME_NAME,
        "local_out_dir": str(out_root),
        "total_wall_elapsed_sec": round(total_wall_sec, 2),
        "total_gpu_container_sec": round(total_gpu_seconds, 2),
        "total_gpu_hours": round(total_gpu_hours, 4),
        "gpu_tier_breakdown": tier_breakdown,
        "estimated_cost_usd": {
            "gpu_only_usd": round(est_gpu_only_usd, 4),
            "full_container_usd": round(est_full_container_usd, 4),
        },
        "experiments": exp_summaries,
    }
    (out_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    vol_manifest_path = save_manifest_remote.remote(tag, manifest)

    tiers_log = ", ".join(f"{t}={d['gpu_seconds']:.1f}s (${d['estimated_full_container_usd']:.3f})" for t, d in tier_breakdown.items())
    log(
        f"[COMPLETE] tag={tag} wall={total_wall_sec:.1f}s "
        f"total_gpu_sec={total_gpu_seconds:.1f}s ({total_gpu_hours:.3f} GPU-h; {tiers_log}) "
        f"est_cost=${est_gpu_only_usd:.3f} (GPU) / ${est_full_container_usd:.3f} (GPU+CPU+RAM) "
        f"-> local:{out_root} & Volume:{vol_manifest_path}"
    )
