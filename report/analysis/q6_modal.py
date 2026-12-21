"""Rebuild the A100 tables in chapter 6 from the checked-in production logs."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "q6_triangle/modal_results/production"


def read(name, keys, count, budget, seeds=(0,)):
    frame = pd.read_csv(DATA / (name + ".csv"))
    if (len(frame) != count or not frame.total_evals.eq(budget).all()
            or set(frame.seed) != set(seeds) or frame.duplicated(keys + ["seed"]).any()):
        raise ValueError(f"Unexpected experiment coverage: {name}")
    return frame


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def tables():
    a = read("E5/e5a_runs", ["image", "noise", "n_triangles"], 36, 40000)
    out = [row("ノイズ", "枚数", "astronaut 訓練", "元画像", "geometric 訓練", "元画像"),
           "|---|---:|---:|---:|---:|---:|"]
    for noise, label in zip(("gaussian_0.1", "gaussian_0.2", "salt_pepper"),
                            ("ガウス σ=0.1", "ガウス σ=0.2", "塩胡椒 10%")):
        for n in (5, 10, 25, 50, 100, 160):
            cells = [label if n == 5 else "", n]
            for image in ("astronaut", "geometric"):
                g = a[(a.image == image) & (a.noise == noise)].set_index("n_triangles")
                test = f"{g.loc[n, 'test_err']:.4f}"
                cells.extend([f"{g.loc[n, 'train_err']:.4f}", f"**{test}**" if n == g.test_err.idxmin() else test])
            out.append(row(*cells))
    yield "6-4", out

    b = read("E5/e5b_runs", ["image", "pair_variant", "mode"], 12, 40000)
    out = [row("画像", "変更", "新規探索", "頂点固定", "全遺伝子"), "|---|---|---:|---:|---:|"]
    for (image, variant), g in b.groupby(["image", "pair_variant"]):
        vals = g.set_index("mode").best_err
        out.append(row(image, "色調" if variant == "recolor" else "色調＋移動",
                       *(f"{vals[m]:.4f}" for m in ("scratch", "shape_frozen_refit", "warm_start_full"))))
    yield "6-5", out

    c = read("E6/runs", ["image", "method"], 36, 20000, (0, 1, 2))
    out = [row("画像", "標準 GA", "ボールドウィン型（生得／学習後）", "ラマルク型", "Adam 単独"),
           "|---|---:|---:|---:|---:|"]
    for image, g in c.groupby("image"):
        v = g.groupby("method").mean(numeric_only=True)
        err = v.best_err
        out.append(row(image, f"{err.darwin_ga:.4f}", f"{err.baldwin_ga:.4f} ／ {v.best_plastic_err.baldwin_ga:.4f}",
                       f"{err.lamarck_ga:.4f}", f"{err.adam_soft:.4f}"))
    yield "6-7", out

    d = read("E2/runs", ["image", "sweep", "setting"], 153, 40000, (0, 1, 2))
    vals = d.groupby("setting").best_err.mean()
    out = [row("変更点", "設定（左から順）", "平均 ΔE（同順）"), "|---|---|---|"]
    for name, label, keys in [
        ("集団サイズ", "20 ／ 50 ／ 100 ／ 200", "pop_20 pop_50 pop_100 pop_200"),
        ("三角形数", "10 ／ 25 ／ 50 ／ 100 ／ 200", "N_10 N_25 N_50 N_100 N_200"),
        ("初期 σ と変異率", "0.03・6% ／ 0.10・12% ／ 0.25・35%", "low_s0.03_r0.06 mid_s0.10_r0.12_cos high_s0.25_r0.35"),
        ("変異率 12%", "コサイン減衰 ／ 一定 ／ 自己適応", "mid_s0.10_r0.12_cos mid_s0.10_r0.12_const self_adapt_r0.12"),
        ("変異対象と親の残し方", "1 枚のみ ／ 親子選抜のみ ／ 両方", "one_triangle plus_replacement one_triangle_plus"),
    ]:
        out.append(row(name, label, " ／ ".join(f"{vals[k]:.4f}" for k in keys.split())))
    yield "6-9", out

    e = read("E8/runs", ["image", "method", "n_triangles"], 12, 250000)
    out = [row("画像", "20 枚", "50 枚", "100 枚", "20 枚・ラマルク型"), "|---|---:|---:|---:|---:|"]
    for image, g in e.groupby("image"):
        v = g.set_index(["method", "n_triangles"])
        cells = []
        for key in [("standard_ga", n) for n in (20, 50, 100)] + [("lamarck_ga", 20)]:
            r = v.loc[key]
            cells.append(f"{r.l1:.4f}（{r.elapsed_sec:.0f}）")
        out.append(row(image, *cells))
    yield "6-10", out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update chapter 6 in place")
    path = ROOT / "report/sections/50_q6.md"
    text = path.read_text()
    for number, rows in tables():
        end = text.index("\n\n表 " + number + ":")
        start = text.rindex("\n\n|", 0, end) + 2
        text = text[:start] + "\n".join(rows) + text[end:]
    if parser.parse_args().write:
        path.write_text(text)
    elif text != path.read_text():
        raise SystemExit("A100 tables differ. Run with --write to refresh.")
