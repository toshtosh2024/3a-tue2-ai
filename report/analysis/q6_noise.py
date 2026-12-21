"""Re-score all saved E5a outputs and two non-GA baselines on identical 8-bit pixels."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SHARDS = ROOT / "q6_triangle/colab_results/e5_shards"
OUT = ROOT / "report/figs/q6/q6_noise.svg"


def read_rgb(file):
    img = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(file)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def score_saved():
    rows = []
    for file in sorted(SHARDS.glob("*/E5/e5a_runs.csv")):
        for r in pd.read_csv(file).to_dict("records"):
            dest = file.parent / r["image_path"]
            key = f"{r['image']}_{r['noise']}_seed{r['seed']}"
            clean = read_rgb(dest.parent / f"clean_{r['image']}.png")
            noisy = read_rgb(dest.parent / f"noisy_{key}.png")
            # Each method and the common clean reference use exactly the same
            # scale and precision; no original float targets are needed.
            for method, img in (("input", noisy), ("median", cv2.medianBlur(noisy, 3)),
                                ("triangles", read_rgb(dest))):
                r[method] = float(cv2.absdiff(img, clean).mean() / 255)
            rows.append(r)
    d = pd.DataFrame(rows)
    keys = ["image", "noise", "seed", "n_triangles"]
    if len(d) != 28 or d.duplicated(keys).any() or not d.total_evals.eq(40000).all():
        raise ValueError("Expected the 28 distinct completed Colab E5a runs")
    # Rounding both RGB images to bytes changes any single error by at most 1/255.
    if np.abs(d.test_err - d.triangles).max() > 1/255 + 1e-6:
        raise ValueError("A saved approximation does not match the logged test L1")
    return d.sort_values(keys)


def plot(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "svg.fonttype": "none", "svg.hashsalt": "q6-e5a"})
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 3.45), sharex=True, sharey=True)
    conditions = [("gaussian_0.1", "Gaussian (0.1)"), ("gaussian_0.2", "Gaussian (0.2)"),
                  ("salt_pepper", "Salt & pepper (10%)")]
    for i, image in enumerate(("astronaut", "geometric")):
        for j, (noise, name) in enumerate(conditions):
            ax = axes[i, j]
            f = d[(d.image == image) & (d.noise == noise)]
            if f.input.nunique() != 1 or f["median"].nunique() != 1:
                raise ValueError("Inconsistent noise across triangle counts")
            ax.axhline(f.input.iloc[0], ls="--", lw=1.2, color="#8b522b", label="Noisy input")
            ax.axhline(f["median"].iloc[0], ls=":", lw=1.7, color="#187451", label="3 x 3 median")
            ax.plot(f.n_triangles, f.triangles, "o-", lw=1.6, markersize=4, color="#284c98",
                    label="GA triangles")
            ax.set_xscale("log")
            ax.set(ylim=(-0.005, 0.16), xlim=(4, 115))
            ax.set_xticks([5, 10, 25, 50, 100], ["5", "10", "25", "50", "100"])
            ax.minorticks_off()
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", lw=.4, color="#dfdfdf")
            if j == 0:
                ax.set_ylabel(f"{image}\nClean L1")
            if i == 0:
                ax.set_title(name, fontsize=9, weight="bold")
    fig.subplots_adjust(left=.105, right=.985, top=.90, bottom=.20, hspace=.20, wspace=.12)
    fig.text(.54, .104, "Number of triangles", ha="center")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"Date": None})
    plt.close(fig)
    # Matplotlib pads SVG path commands with spaces before newlines.
    svg = OUT.read_text(encoding="utf-8").splitlines()
    OUT.write_text("\n".join(line.rstrip() for line in svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    data = score_saved()
    print(data[["image", "noise", "n_triangles", "input", "median", "triangles"]].to_string(index=False))
    print("GA beats input, median:", *(int((data.triangles < data[m]).sum()) for m in ("input", "median")))
    print("Largest |PNG L1 - logged L1|:", abs(data.triangles - data.test_err).max())
    plot(data)
