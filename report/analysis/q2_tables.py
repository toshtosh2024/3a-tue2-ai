"""Report tables/figure for Q2 from q2_tom/results/analysis + final-scored.

usage: .venv/bin/python report/analysis/q2_tables.py
"""
import argparse
import collections
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "q2_tom" / "results"
OUT = ROOT / "report" / "figs" / "q2"


NAMES = {"gpt56-luna": "GPT-5.6 Luna", "gpt6-luna": "GPT-6 Luna", "gpt62-sol": "GPT-6.2 Sol",
         "gpt62-astra": "GPT-6.2 Astra", "gemini4-neon": "Gemini 4 Neon", "gemini4-carbon": "Gemini 4 Carbon",
         "sonnet55": "Claude Sonnet 5.5", "opus55": "Claude Opus 5.5"}
ORDER = ["gpt56-luna", "gpt6-luna", "gpt62-sol", "gpt62-astra", "gemini4-neon", "gemini4-carbon", "sonnet55", "opus55"]
COND = {"quick": "即答", "deliberate": "熟考"}


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    scores = read(RES / "final-scored" / "scores.csv")
    pairs = {(r["subject"], r["condition"]): r for r in read(RES / "analysis" / "pairs.csv") if r["category"] == "A"}
    rb = collections.defaultdict(dict)
    for r in read(RES / "analysis" / "reality_belief.csv"):
        rb[(r["subject"], r["condition"])][r["variant"]] = r

    keys = sorted({(r["subject"], r["condition"]) for r in scores},
                  key=lambda k: (ORDER.index(k[0]), k[1] != "quick"))


    def acc(rows):
        s = [r for r in rows if r["score"] != ""]
        return sum(int(r["score"]) for r in s), len(s)


    lines = ["| モデル | 条件 | 全体 | 一次信念 対の一貫性 | 真信念版の信念誤り | 誤信念版の信念誤り | B〜F 選択式 | 自由記述 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    fig_rows = []
    for k in keys:
        rows = [r for r in scores if (r["subject"], r["condition"]) == k]
        c, n = acc(rows)
        cb, nb = acc([r for r in rows if r["category"] != "A" and r["type"] == "choice"])
        cf, nf = acc([r for r in rows if r["type"] == "free"])
        p = pairs.get(k)
        pc = f'{p["both_correct"]}/{p["complete"]}' if p and int(p["complete"]) else "未測定"
        t, f = rb[k].get("true", {}), rb[k].get("false", {})

        def berr(d):
            if not d:
                return "–"
            done = 10 - int(d.get("missing") or 0)
            wrong = int(d["reality_only"]) + int(d["both_wrong"])
            return f"{wrong}/{done}"
        exp = 112  # All conditions share the 112-question design, including missing attempts.
        cover = "" if n == exp else f"（{n}/{exp} 問）"
        other = f"{cb}/{nb}" if nb else "未測定"
        free = f"{cf}/{nf}" if nf else "未測定"
        full = f"{c/n:.1%}{cover}" if n else "未測定"
        lines.append(f"| {NAMES[k[0]]} | {COND[k[1]]} | {full} | {pc} | {berr(t)} | {berr(f)} | "
                     f"{other} | {free} |")
        fig_rows.append((f"{NAMES[k[0]]}（{COND[k[1]]}）", c, n, exp))
    print("\n".join(lines))

    # Keep the bar's true zero and label the observed denominator even when accuracy is 100%.
    ratings_path = RES / "ratings.csv"
    if ratings_path.exists():
        rrows = read(ratings_path)
        h = [int(r["human"]) for r in rrows]
        m = [int(r["llm"]) for r in rrows]
        nr = len(rrows)
        agree = sum(a == b for a, b in zip(h, m))
        p0 = agree / nr
        pe = (sum(h) / nr) * (sum(m) / nr) + (1 - sum(h) / nr) * (1 - sum(m) / nr)
        kappa = (p0 - pe) / (1 - pe) if pe < 1 else 1.0
        print(f"\n自由記述 評定者間一致: {agree}/{nr} ({p0:.1%}), Cohen's κ = {kappa:.2f} (不一致 {nr - agree} 件)")

    if args.no_plots:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    available = {font.name for font in font_manager.fontManager.ttflist}
    jp_fonts = ["Hiragino Sans", "Noto Sans CJK JP", "Yu Gothic", "Meiryo", "IPAexGothic"]
    font = next((name for name in jp_fonts if name in available), "sans-serif")
    plt.rcParams.update({"font.family": font, "font.size": 9, "text.color": "#26354a"})
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ys = list(range(len(fig_rows)))[::-1]
    for y, (label, correct, n, planned) in zip(ys, fig_rows):
        color = "#cf622e" if "即答" in label else "#286ab1"
        pct = 100 * correct / n if n else 0
        complete = n == planned
        ax.barh(y, pct, color=color if complete else "white", edgecolor=color,
                hatch=None if complete else "////", height=0.55, linewidth=0.85)
        ax.text(103, y, f"{pct:.1f}%" if n else "未測定", va="center", ha="left")
        ax.text(130, y, f"{correct}/{n}" if n else "–", va="center", ha="right",
                color="#34465a" if complete else color, weight="normal" if complete else "bold")
    ax.set_yticks(ys, [r[0] for r in fig_rows])
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlim(0, 131)
    ax.set_ylim(-0.65, len(ys) + 0.6)
    ax.text(0, len(ys), "採点できた設問の正答率（%）", va="center", weight="bold")
    ax.text(130, len(ys), "正答数 / 採点数", va="center", ha="right", weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#26354a")
    ax.grid(axis="x", color="#dae1ea", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.6)
    fig.savefig(args.out / "q2_overall.png", dpi=180)

if __name__ == "__main__":
    main()
