"""Report tables/figure for Q2 from q2_tom/results/analysis + final-scored.

usage: .venv/bin/python report/analysis/q2_tables.py [--out DIR] [--no-plots]
"""
import argparse
import collections
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "q2_tom" / "results"
DEFAULT_OUT = ROOT / "report" / "figs" / "q2"
JP_FONTS = ["Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "VL Gothic", "TakaoPGothic", "DejaVu Sans", "sans-serif"]

NAMES = {"gpt56-luna": "GPT-5.6 Luna", "gpt6-luna": "GPT-6 Luna", "gpt62-sol": "GPT-6.2 Sol",
         "gpt62-astra": "GPT-6.2 Astra", "gemini4-neon": "Gemini 4 Neon", "gemini4-carbon": "Gemini 4 Carbon",
         "sonnet55": "Claude Sonnet 5.5", "opus55": "Claude Opus 5.5"}
ORDER = ["gpt56-luna", "gpt6-luna", "gpt62-sol", "gpt62-astra", "gemini4-neon", "gemini4-carbon", "sonnet55", "opus55"]
COND = {"quick": "即答", "deliberate": "熟考"}


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    scores = read(RES / "final-scored" / "scores.csv")
    pairs = {(r["subject"], r["condition"]): r for r in read(RES / "analysis" / "pairs.csv") if r["category"] == "A"}
    rb = collections.defaultdict(dict)
    for r in read(RES / "analysis" / "reality_belief.csv"):
        rb[(r["subject"], r["condition"])][r["variant"]] = r

    keys = sorted({(r["subject"], r["condition"]) for r in scores},
                  key=lambda k: (ORDER.index(k[0]), k[1] != "quick"))

    def acc(rows):
        s = [r for r in rows if r["status"] == "scored"]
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
        pc = f'{p["both_correct"]}/{p["complete"]}' if p else "–"
        t, f = rb[k].get("true", {}), rb[k].get("false", {})

        def berr(d):
            if not d:
                return "–"
            done = 10 - int(d.get("missing") or 0)
            wrong = int(d["reality_only"]) + int(d["both_wrong"])
            return f"{wrong}/{done}"
        exp = len(rows)
        cover = "" if n == exp else f"（{n}/{exp} 問）"
        lines.append(f"| {NAMES[k[0]]} | {COND[k[1]]} | {c/n:.1%}{cover} | {pc} | {berr(t)} | {berr(f)} | "
                     f"{cb}/{nb} | {cf}/{nf} |")
        fig_rows.append((f"{NAMES[k[0]]}（{COND[k[1]]}）", c / n if n else 0, n == exp))
    print("\n".join(lines))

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
    # figure: overall accuracy per condition (horizontal bars), quick vs deliberate colored
    plt.rcParams.update({"font.family": JP_FONTS})
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ys = list(range(len(fig_rows)))[::-1]
    for y, (lab, a, full) in zip(ys, fig_rows):
        col = "#f47230" if "即答" in lab else "#257de0"
        ax.barh(y, a * 100, color=col if full else "white", edgecolor=col, hatch=None if full else "//", height=0.62)
        ax.text(a * 100 + 0.3, y, f"{a*100:.1f}", va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in fig_rows], fontsize=8)
    ax.set_xlim(80, 101.5)
    ax.set_xlabel("全 112 設問の正答率（%）")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(args.out / "q2_overall.png", dpi=200)


if __name__ == "__main__":
    main()
