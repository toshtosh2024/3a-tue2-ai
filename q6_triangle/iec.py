"""Interactive Evolutionary Computation (IEC) CLI and VLM-compatible file interface (E7).

Supports both:
1. Non-interactive step-by-step file I/F (ideal for human browser inspection or VLM judge):
   - Initialize session (9 candidates + HTML grid + state.json):
     `python iec.py init --session-dir results/E7/demo --image astronaut --size 128`
   - Advance one generation from chosen candidate indices (e.g. "2,5" or JSON file):
     `python iec.py step --session-dir results/E7/demo --selected 2,5`
2. Live interactive terminal loop:
   `python iec.py interactive --session-dir results/E7/live --image chelsea --size 128`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from tri_ga.fitness import FitnessEvaluator
from tri_ga.images import compute_mean_color, load_target_image, save_image_png
from tri_ga.operators import apply_crossover, mutate_individual
from tri_ga.rasterizer import render_batch, resolve_device
from tri_ga.representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    Individual,
    pack_population,
    random_individual,
)


def _write_grid_png(cand_imgs: np.ndarray, out_path: Path, cols: int = 3, pad: int = 6) -> None:
    """Save an M-candidate (M, H, W, 3) grid image with index labels for quick viewing / VLM input."""
    m, h, w, _ = cand_imgs.shape
    rows = (m + cols - 1) // cols
    canvas = np.ones((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), dtype=np.uint8) * 32
    for idx in range(m):
        r = idx // cols
        c = idx % cols
        y0 = pad + r * (h + pad)
        x0 = pad + c * (w + pad)
        tile = np.clip(np.round(cand_imgs[idx] * 255.0), 0, 255).astype(np.uint8)
        canvas[y0 : y0 + h, x0 : x0 + w] = tile
        cv2.rectangle(canvas, (x0, y0), (x0 + 22, y0 + 18), (0, 0, 0), thickness=-1)
        cv2.putText(
            canvas,
            str(idx),
            (x0 + 4, y0 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def _write_html_gallery(
    session_dir: Path,
    gen: int,
    pop_size: int,
    metrics_list: list[dict[str, float]],
    has_target: bool,
    show_metrics: bool = False,
) -> Path:
    gen_sub = f"gen_{gen:03d}"
    cards_html = []
    for idx in range(pop_size):
        # Do not give the judge the objective scores before the visual choice.
        meta = ""
        if show_metrics:
            item = metrics_list[idx]
            label = f"N={int(item['n_triangles'])}"
            if "l1" in item:
                label += f" &middot; L1={item['l1']:.4f}"
            meta = f'<div class="meta">{label}</div>'
        cards_html.append(
            f"""
            <label class="card">
              <input type="checkbox" name="cand" value="{idx}" onchange="updateCmd()">
              <div class="badge">#{idx}</div>
              <img src="{gen_sub}/cand_{idx}.png" alt="Candidate {idx}">
              {meta}
            </label>
            """
        )

    target_block = (
        '<div class="target-box"><h3>Target Reference</h3><img src="target.png" alt="Target"></div>'
        if has_target
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>IEC Triangle Approximation - Generation {gen}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #16181d; color: #eceff4; margin: 24px; }}
  .header {{ display: flex; align-items: center; gap: 32px; margin-bottom: 20px; flex-wrap: wrap; }}
  .target-box img {{ width: 160px; height: 160px; image-rendering: pixelated; border: 2px solid #88c0d0; border-radius: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, minmax(160px, 220px)); gap: 16px; }}
  .card {{ position: relative; background: #242933; border: 2px solid #3b4252; border-radius: 10px; padding: 10px; cursor: pointer; text-align: center; transition: border-color 0.15s; }}
  .card:has(input:checked) {{ border-color: #a3be8c; background: #2b3339; }}
  .card input {{ position: absolute; top: 10px; right: 10px; transform: scale(1.3); }}
  .card img {{ width: 100%; aspect-ratio: 1/1; image-rendering: pixelated; border-radius: 6px; }}
  .badge {{ font-weight: 700; margin-bottom: 6px; color: #88c0d0; text-align: left; }}
  .meta {{ font-size: 12px; color: #d8dee9; margin-top: 6px; }}
  .cmd-box {{ margin-top: 22px; padding: 14px; background: #2e3440; border-radius: 8px; font-family: monospace; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Interactive Evolutionary Computation (Gen {gen})</h1>
      <p>Click 1 or more favorite candidates below to compose the next generation CLI command (or enter their indices in interactive mode).</p>
    </div>
    {target_block}
  </div>
  <div class="grid">
    {''.join(cards_html)}
  </div>
  <div class="cmd-box" id="cmd">
    python iec.py step --session-dir {session_dir} --selected 0
  </div>
<script>
function updateCmd() {{
  const checked = Array.from(document.querySelectorAll('input[name="cand"]:checked')).map(el => el.value);
  const sel = checked.length > 0 ? checked.join(',') : '0';
  document.getElementById('cmd').textContent = `python iec.py step --session-dir {session_dir} --selected ${{sel}}`;
}}
</script>
</body>
</html>
"""
    html_path = session_dir / "index.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


@torch.no_grad()
def _render_and_save_generation(
    session_dir: Path,
    gen: int,
    candidates: list[Individual],
    height: int,
    width: int,
    bg_color: np.ndarray,
    target_np: np.ndarray | None,
    device: torch.device,
    config_meta: dict[str, Any],
    selection_history: list[dict[str, Any]],
) -> dict[str, Any]:
    gen_dir = session_dir / f"gen_{gen:03d}"
    gen_dir.mkdir(parents=True, exist_ok=True)

    genes_t, mask_t, _ = pack_population(candidates, device=device)
    bg_t = torch.as_tensor(bg_color, dtype=torch.float32, device=device)
    rendered_t = render_batch(
        triangles=genes_t,
        height=height,
        width=width,
        bg_color=bg_t,
        valid_mask=mask_t,
        ssaa=1,
        soft=False,
        compile_mode=config_meta.get("compile", "auto"),
    )
    rendered_np = rendered_t.cpu().numpy()

    evaluator = (
        FitnessEvaluator(torch.as_tensor(target_np, dtype=torch.float32, device=device), metric="l1", device=device)
        if target_np is not None
        else None
    )

    cand_metrics: list[dict[str, float]] = []
    cand_paths: list[str] = []
    for idx, ind in enumerate(candidates):
        img_path = gen_dir / f"cand_{idx}.png"
        save_image_png(rendered_np[idx], img_path)
        cand_paths.append(str(img_path))
        m_dict: dict[str, float] = {"n_triangles": float(ind.n_triangles)}
        if evaluator is not None:
            l1_val = float(evaluator.compute_error(rendered_t[idx : idx + 1], metric="l1")[0].item())
            m_dict["l1"] = l1_val
            ind.err = l1_val
            ind.fitness = l1_val
        cand_metrics.append(m_dict)

    grid_path = gen_dir / "grid.png"
    _write_grid_png(rendered_np, grid_path, cols=min(3, len(candidates)))
    html_path = _write_html_gallery(
        session_dir=session_dir,
        gen=gen,
        pop_size=len(candidates),
        metrics_list=cand_metrics,
        has_target=target_np is not None,
        show_metrics=config_meta.get("show_metrics", False),
    )

    # Save machine-readable manifest for VLM / external judge scripts
    manifest = {
        "generation": gen,
        "height": height,
        "width": width,
        "bg_color": bg_color.tolist(),
        "config": config_meta,
        "grid_image": str(grid_path),
        "html_gallery": str(html_path),
        "target_image": str(session_dir / "target.png") if target_np is not None else None,
        "candidate_images": cand_paths,
        "candidate_metrics": cand_metrics,
        "candidates": [ind.to_dict() for ind in candidates],
        "selection_history": selection_history,
    }
    (session_dir / "state.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (gen_dir / "candidates.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def iec_init(
    session_dir: str | Path,
    image: str | None = "astronaut",
    size: int = 128,
    pop_size: int = 9,
    n_triangles: int = 40,
    variable_length: bool = True,
    crossover: str = "spatial",
    mut_rate: float = 0.18,
    sigma: float = 0.10,
    seed: int = 42,
    device: str = "cpu",
    init_from: str | Path | None = None,
    init_mutation_strength: float | None = None,
    compile_mode: str = "auto",
    show_metrics: bool = False,
) -> dict[str, Any]:
    """Initialize a new IEC session and write generation 0 candidates + HTML + state.json."""
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    rng = np.random.default_rng(seed)

    target_np: np.ndarray | None = None
    if image and image.lower() != "none":
        target_np = load_target_image(image, size=size)
        save_image_png(target_np, sdir / "target.png")
        # The gallery PNG is quantized. Retain the same float target for every
        # generation so carrying an elite forward cannot change its error.
        np.save(sdir / "target.npy", target_np, allow_pickle=False)
        bg_np = compute_mean_color(target_np)
    else:
        bg_np = np.array([0.5, 0.5, 0.5], dtype=np.float32)

    if init_from is not None:
        base = Individual.load_json(init_from)
        base.clamp_(alpha_min=ALPHA_MIN_DEFAULT, alpha_max=ALPHA_MAX_DEFAULT)
        candidates = [base.copy(reset_eval=True)]
        mutation_strength = float(sigma if init_mutation_strength is None else init_mutation_strength)
        for _ in range(1, pop_size):
            candidate = base.copy(reset_eval=True)
            mutate_individual(
                candidate, rng=rng, progress=0.0, mut_rate=max(0.15, mut_rate),
                base_sigma=mutation_strength, sigma_schedule="constant",
                variable_length=variable_length, n_min=3,
                n_max=max(80, base.n_triangles * 2),
            )
            candidates.append(candidate)
        n_triangles = base.n_triangles
    else:
        candidates = [
            random_individual(
                n_triangles=n_triangles, rng=rng, alpha_min=ALPHA_MIN_DEFAULT,
                alpha_max=ALPHA_MAX_DEFAULT, init_mode="multiscale",
            ) for _ in range(pop_size)
        ]

    config_meta = {
        "image": image,
        "size": size,
        "pop_size": pop_size,
        "n_triangles": n_triangles,
        "variable_length": variable_length,
        "crossover": crossover,
        "mut_rate": mut_rate,
        "sigma": sigma,
        "seed": seed,
        "compile": compile_mode,
        "show_metrics": show_metrics,
        "float_target": target_np is not None,
        "init_from": str(init_from) if init_from is not None else None,
        "init_mutation_strength": init_mutation_strength,
    }
    (sdir / "history.json").write_text("[]\n", encoding="utf-8")
    return _render_and_save_generation(
        session_dir=sdir,
        gen=0,
        candidates=candidates,
        height=size,
        width=size,
        bg_color=bg_np,
        target_np=target_np,
        device=dev,
        config_meta=config_meta,
        selection_history=[],
    )


def parse_selected_indices(selected: str | Sequence[int] | None, selected_file: str | Path | None, pop_size: int) -> list[int]:
    if selected_file is not None:
        raw = json.loads(Path(selected_file).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            vals = raw.get("selected", [])
        else:
            vals = raw
        idxs = [int(x) for x in vals]
    elif isinstance(selected, str):
        parts = selected.replace(",", " ").split()
        idxs = [int(p) for p in parts]
    elif selected is not None:
        idxs = [int(x) for x in selected]
    else:
        raise ValueError("Provide either `selected` indices or `selected_file`.")

    valid = [i for i in idxs if 0 <= i < pop_size]
    if not valid:
        raise ValueError(f"No valid candidate indices in [0, {pop_size - 1}] found from {idxs}.")
    # Preserve order while deduplicating
    return list(dict.fromkeys(valid))


def iec_step(
    session_dir: str | Path,
    selected: str | Sequence[int] | None = None,
    selected_file: str | Path | None = None,
    device: str = "cpu",
    compile_mode: str | None = None,
) -> dict[str, Any]:
    """Breed the next IEC generation from user- or VLM-selected candidate indices."""
    sdir = Path(session_dir)
    state_path = sdir / "state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"IEC session state not found at {state_path}. Run `iec.py init` first.")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    gen = int(state["generation"])
    height = int(state["height"])
    width = int(state["width"])
    bg_np = np.asarray(state["bg_color"], dtype=np.float32)
    cfg = state["config"]
    if compile_mode is not None:
        cfg["compile"] = compile_mode
    pop_size = int(cfg["pop_size"])

    sel_indices = parse_selected_indices(selected, selected_file, pop_size=pop_size)
    current_pop = [Individual.from_dict(d) for d in state["candidates"]]
    parents = [current_pop[i] for i in sel_indices]

    rng = np.random.default_rng(int(cfg["seed"]) + (gen + 1) * 1009)
    next_pop: list[Individual] = []

    # Preserve top 1-2 selected parents unchanged as elites so good solutions are never lost
    n_elites = min(len(parents), max(1, pop_size // 4))
    for i in range(n_elites):
        next_pop.append(parents[i].copy(reset_eval=True))

    while len(next_pop) < pop_size:
        pa = parents[int(rng.integers(0, len(parents)))]
        pb = parents[int(rng.integers(0, len(parents)))]
        child = apply_crossover(
            parent_a=pa,
            parent_b=pb,
            method=str(cfg.get("crossover", "spatial")),
            rng=rng,
            crossover_prob=0.85 if len(parents) > 1 else 0.0,
            fixed_length=not bool(cfg.get("variable_length", True)),
            n_min=3,
            n_max=max(80, int(cfg.get("n_triangles", 40)) * 2),
        )
        mutate_individual(
            child,
            rng=rng,
            progress=min(0.8, gen / 30.0),
            mut_rate=float(cfg.get("mut_rate", 0.18)),
            base_sigma=float(cfg.get("sigma", 0.10)),
            sigma_schedule="cosine",
            variable_length=bool(cfg.get("variable_length", True)),
            n_min=3,
            n_max=max(80, int(cfg.get("n_triangles", 40)) * 2),
        )
        next_pop.append(child)

    target_np: np.ndarray | None = None
    target_path = sdir / "target.png"
    if cfg.get("float_target"):
        target_np = np.load(sdir / "target.npy", allow_pickle=False)
    elif state.get("target_image") and target_path.exists():
        # Legacy sessions only stored the preview.
        target_np = load_target_image(str(target_path), size=(height, width))

    history = list(state.get("selection_history", []))
    candidate_l1 = [float(item.get("l1", float("nan"))) for item in state.get("candidate_metrics", [])]
    event = {"generation": gen, "selected": sel_indices, "candidate_l1": candidate_l1}
    history.append(event)
    history_path = sdir / "history.json"
    persisted = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    persisted.append(event)
    history_path.write_text(json.dumps(persisted, indent=2) + "\n", encoding="utf-8")

    dev = resolve_device(device)
    return _render_and_save_generation(
        session_dir=sdir,
        gen=gen + 1,
        candidates=next_pop,
        height=height,
        width=width,
        bg_color=bg_np,
        target_np=target_np,
        device=dev,
        config_meta=cfg,
        selection_history=history,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Evolutionary Computation (IEC) for Triangle Art")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for sub_name in ("init", "interactive"):
        p_init = sub.add_parser(sub_name)
        p_init.add_argument("--session-dir", type=str, required=True)
        p_init.add_argument("--image", type=str, default="astronaut")
        p_init.add_argument("--size", type=int, default=128)
        p_init.add_argument("--pop-size", type=int, default=9)
        p_init.add_argument("--n-triangles", type=int, default=40)
        p_init.add_argument("--fixed-length", action="store_true")
        p_init.add_argument("--show-metrics", action="store_true",
                            help="Reveal triangle counts and L1 scores in the HTML gallery")
        p_init.add_argument("--crossover", type=str, default="spatial", choices=["none", "uniform", "spatial"])
        p_init.add_argument("--mut-rate", type=float, default=0.18)
        p_init.add_argument("--sigma", type=float, default=0.10)
        p_init.add_argument("--init-from", type=str, default=None, help="Seed Gen 0 from a saved Individual JSON")
        p_init.add_argument("--init-mutation-strength", type=float, default=None, help="Gaussian sigma for --init-from variants")
        p_init.add_argument("--compile", choices=["auto", "on", "off"], default="auto")
        p_init.add_argument("--seed", type=int, default=42)
        p_init.add_argument("--device", type=str, default="auto")

    p_step = sub.add_parser("step")
    p_step.add_argument("--session-dir", type=str, required=True)
    p_step.add_argument("--selected", type=str, default=None, help="Comma/space-separated indices, e.g. '1,4'")
    p_step.add_argument("--selected-file", type=str, default=None, help="JSON file with selected indices")
    p_step.add_argument("--device", type=str, default="auto")
    p_step.add_argument("--compile", choices=["auto", "on", "off"], default=None, help="Override session compile policy")

    args = parser.parse_args()

    if args.cmd == "init":
        manifest = iec_init(
            session_dir=args.session_dir,
            image=args.image,
            size=args.size,
            pop_size=args.pop_size,
            n_triangles=args.n_triangles,
            variable_length=not args.fixed_length,
            crossover=args.crossover,
            mut_rate=args.mut_rate,
            sigma=args.sigma,
            seed=args.seed,
            device=args.device,
            init_from=args.init_from,
            init_mutation_strength=args.init_mutation_strength,
            compile_mode=args.compile,
            show_metrics=args.show_metrics,
        )
        print(f"[IEC] Initialized Gen 0 at {manifest['html_gallery']} (grid: {manifest['grid_image']})")
    elif args.cmd == "step":
        manifest = iec_step(
            session_dir=args.session_dir,
            selected=args.selected,
            selected_file=args.selected_file,
            device=args.device,
            compile_mode=args.compile,
        )
        print(f"[IEC] Advanced to Gen {manifest['generation']} -> {manifest['html_gallery']}")
    elif args.cmd == "interactive":
        manifest = iec_init(
            session_dir=args.session_dir,
            image=args.image,
            size=args.size,
            pop_size=args.pop_size,
            n_triangles=args.n_triangles,
            variable_length=not args.fixed_length,
            crossover=args.crossover,
            mut_rate=args.mut_rate,
            sigma=args.sigma,
            seed=args.seed,
            device=args.device,
            init_from=args.init_from,
            init_mutation_strength=args.init_mutation_strength,
            compile_mode=args.compile,
            show_metrics=args.show_metrics,
        )
        print(f"[IEC] Open {manifest['html_gallery']} in a browser to view candidates.")
        while True:
            raw = input(
                f"[Gen {manifest['generation']}] Enter favorite candidate indices (0..{args.pop_size - 1}, or 'q' to quit): "
            ).strip()
            if raw.lower() in {"q", "quit", "exit"}:
                break
            try:
                manifest = iec_step(session_dir=args.session_dir, selected=raw, device=args.device)
                print(f" -> Generated Gen {manifest['generation']} ({manifest['html_gallery']})")
            except ValueError as err:
                print(f"Invalid selection: {err}")


if __name__ == "__main__":
    main()
