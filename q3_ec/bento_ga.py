#!/usr/bin/env python3
"""
bento_ga.py — 第3問「お弁当コンテスト」ミニ遺伝的アルゴリズム (GA) シミュレータ & 図表生成スクリプト

実行方法:
    python q3_ec/bento_ga.py [--tables-only]

出力:
    - 標準出力および tables_output.md : 第0〜第3世代の全個体・全遺伝操作の検証済み数値表（Markdown形式）
    - figs/fig1_ga_flow.{png,svg}               : 図1 全体の流れ（ループ＋ルーレット/トーナメント選択）
    - figs/fig2_crossover_mutation.{png,svg}    : 図2 交叉と突然変異（成功例・両親より低い子の例・突然変異例）
    - figs/fig3_landscape_generations.{png,svg} : 図3 2峰性「おいしさ地形」と世代ごとの集団散布
    - figs/fig4_fitness_history.{png,svg}       : 図4 世代ごとの最高点・平均点の推移と比較実験
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. フォント設定（macOS Hiragino / Linux Noto・IPA・VL / Windows Yu Gothic・Meiryo 優先）
# =============================================================================
JP_FONT_CANDIDATES = [
    "Hiragino Sans",
    "Hiragino Maru Gothic Pro",
    "Hiragino Kaku Gothic ProN",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAexGothic",
    "IPAGothic",
    "VL Gothic",
    "TakaoPGothic",
    "Yu Gothic",
    "Meiryo",
]


def configure_japanese_font() -> bool:
    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in JP_FONT_CANDIDATES:
        if candidate in available:
            plt.rcParams["font.family"] = candidate
            plt.rcParams["axes.unicode_minus"] = False
            # SVG でもテキストが文字化けしにくいようフォント名を保持
            plt.rcParams["svg.fonttype"] = "none"
            return True
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return False


HAS_JP_FONT = configure_japanese_font()


# =============================================================================
# 2. お弁当コンテストのメニュー表・採点規則（読者が手計算で100%検算できる定義）
# =============================================================================
@dataclass(frozen=True)
class Dish:
    code: str
    name: str
    taste: int      # 食材基本味点（整数）
    color: str      # 色カテゴリ（白・緑・黄・茶・赤）
    cost: int       # 原価（円、10円刻み）


STAPLES: List[Dish] = [
    Dish("S0", "白ごはん",     11, "白",  70),
    Dish("S1", "わかめご飯",   15, "緑", 100),
    Dish("S2", "チャーハン",   16, "黄", 140),
    Dish("S3", "そぼろご飯",   15, "茶", 110),
]

MAINS: List[Dish] = [
    Dish("M0", "鶏の唐揚げ",     20, "茶", 150),
    Dish("M1", "焼き鮭",         20, "赤", 160),
    Dish("M2", "ハンバーグ",     21, "茶", 210),
    Dish("M3", "ちくわ磯辺揚げ", 11, "緑",  90),
]

SIDES: List[Dish] = [
    Dish("V0", "厚焼き玉子",     12, "黄", 70),
    Dish("V1", "ブロッコリー",   11, "緑", 70),
    Dish("V2", "きんぴらごぼう", 11, "茶", 60),
    Dish("V3", "ポテトサラダ",   10, "白", 80),
]

COLOR_SCORE_MAP = {3: 15, 2: 7, 1: 0}
BUDGET_CEILING = 450  # 価格点 = (450 - 合計原価) ÷ 10

Individual = Tuple[int, int, int, float, float]  # (主食idx, 主菜idx, 副菜idx, 塩味x, 辛さy)


@dataclass(frozen=True)
class ScoreBreakdown:
    total: float
    dish_taste: int
    color_count: int
    color_pts: int
    cost_yen: int
    cost_pts: int
    f1_raw: float
    f2_raw: float
    seasoning_pts: float
    colors_str: str


def seasoning_landscape_continuous(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    """連続値の2峰性おいしさ地形（等高線描画用）"""
    f1 = 16.0 - 0.5 * ((x - 2.0) ** 2 + (y - 2.0) ** 2)
    f2 = 25.0 - 0.5 * ((x - 8.0) ** 2 + (y - 8.0) ** 2)
    return np.maximum(0.0, np.maximum(f1, f2))


def seasoning_score_exact(x: float, y: float) -> Tuple[float, float, float]:
    """
    手計算と完全に一致する味付け点 S(x, y) の計算（小学校の四捨五入・整数演算で厳密評価）
      f1(x, y) = 16 - 0.5 * ((x - 2)^2 + (y - 2)^2)  [局所解: 無難な定番味 (2,2) で 16.0点]
      f2(x, y) = 25 - 0.5 * ((x - 8)^2 + (y - 8)^2)  [大域解: 絶品・旨辛黄金比 (8,8) で 25.0点]
      S(x, y)  = max(0, f1, f2) を小数第2位で四捨五入し小数第1位までとする
    """
    ix = int(round(x * 10))
    iy = int(round(y * 10))
    # 200倍した整数で厳密計算: 16*200 = 3200, 25*200 = 5000
    f1_num = 3200 - ((ix - 20) ** 2 + (iy - 20) ** 2)
    f2_num = 5000 - ((ix - 80) ** 2 + (iy - 80) ** 2)
    best_num = max(0, f1_num, f2_num)
    # best_num / 200.0 を小数第1位に四捨五入 <=> (best_num + 10) // 20 を 10 で割る
    s_pts = ((best_num + 10) // 20) / 10.0
    return f1_num / 200.0, f2_num / 200.0, s_pts


def evaluate_bento(ind: Individual) -> ScoreBreakdown:
    s_idx, m_idx, v_idx, x, y = ind
    st, ma, si = STAPLES[s_idx], MAINS[m_idx], SIDES[v_idx]
    dish_taste = st.taste + ma.taste + si.taste
    colors_list = [st.color, ma.color, si.color]
    color_count = len(set(colors_list))
    color_pts = COLOR_SCORE_MAP[color_count]
    cost_yen = st.cost + ma.cost + si.cost
    assert (BUDGET_CEILING - cost_yen) % 10 == 0
    cost_pts = (BUDGET_CEILING - cost_yen) // 10
    f1_raw, f2_raw, seas_pts = seasoning_score_exact(x, y)
    total = round(dish_taste + color_pts + cost_pts + seas_pts, 1)
    return ScoreBreakdown(
        total=total,
        dish_taste=dish_taste,
        color_count=color_count,
        color_pts=color_pts,
        cost_yen=cost_yen,
        cost_pts=cost_pts,
        f1_raw=f1_raw,
        f2_raw=f2_raw,
        seasoning_pts=seas_pts,
        colors_str=f"{st.color}・{ma.color}・{si.color}",
    )


# =============================================================================
# 3. ミニ GA 本体（6個体・ルーレット選択・1点交叉・突然変異・エリート保存）
# =============================================================================
@dataclass
class ChildRecord:
    slot_in_next_gen: int
    is_elite: bool
    parent1_rank: int
    parent2_rank: int
    parent1: Individual
    parent2: Individual
    parent1_score: float
    parent2_score: float
    pre_mutation: Individual
    mutated_dish_info: str
    mutated_xy_info: str
    child: Individual
    child_breakdown: ScoreBreakdown


@dataclass
class GenerationRecord:
    gen: int
    ranked: List[Tuple[Individual, ScoreBreakdown]]  # スコア降順
    selection_probs: List[float]
    transitions_to_next: List[ChildRecord]

    @property
    def max_score(self) -> float:
        return self.ranked[0][1].total

    @property
    def avg_score(self) -> float:
        return sum(b.total for _, b in self.ranked) / len(self.ranked)


def draw_bento(rng: random.Random) -> Individual:
    """初期集団とランダム探索で同じくじを使う。"""
    return (
        rng.randrange(len(STAPLES)),
        rng.randrange(len(MAINS)),
        rng.randrange(len(SIDES)),
        round(rng.uniform(0.5, 9.0), 1),
        round(rng.uniform(0.5, 9.0), 1),
    )


def crossover(a: Individual, b: Individual) -> Individual:
    """固定した2ブロック（主食・塩味｜主菜・副菜・辛さ）を継ぐ。"""
    return (a[0], b[1], b[2], a[3], b[4])


def run_bento_ga(
    seed: int = 39328, pop_size: int = 6, max_gen: int = 12,
    *, mutation: bool = True, recombine: bool = True,
) -> List[GenerationRecord]:
    rng = random.Random(seed)
    pop = [draw_bento(rng) for _ in range(pop_size)]
    evaluated = [(ind, evaluate_bento(ind)) for ind in pop]

    records: List[GenerationRecord] = []
    for gen in range(max_gen + 1):
        evaluated.sort(key=lambda z: z[1].total, reverse=True)

        # スケーリング付きルーレット選択重み w_i = max(1.0, 総合点 - 45.0)
        weights = [max(1.0, br.total - 45.0) for _, br in evaluated]
        w_sum = sum(weights)
        probs = [w / w_sum for w in weights]

        transitions: List[ChildRecord] = []
        if gen < max_gen:
            # 1) エリート保存: 第1位個体をそのまま次世代に残す
            elite_ind, elite_br = evaluated[0]
            transitions.append(
                ChildRecord(
                    slot_in_next_gen=1,
                    is_elite=True,
                    parent1_rank=1,
                    parent2_rank=1,
                    parent1=elite_ind,
                    parent2=elite_ind,
                    parent1_score=elite_br.total,
                    parent2_score=elite_br.total,
                    pre_mutation=elite_ind,
                    mutated_dish_info="なし（エリート保存）",
                    mutated_xy_info="なし",
                    child=elite_ind,
                    child_breakdown=elite_br,
                )
            )

            # 2) 残り5個体を 選択 → 交叉 → 突然変異 で生成
            slot_names = ["主食", "主菜", "副菜"]
            slot_lists = [STAPLES, MAINS, SIDES]
            for c_idx in range(2, pop_size + 1):
                i1 = rng.choices(range(pop_size), weights=weights, k=1)[0]
                i2 = rng.choices(range(pop_size), weights=weights, k=1)[0]
                p1, br1 = evaluated[i1]
                p2, br2 = evaluated[i2]

                # 交叉なしの場合も親を2回抽選し、親Aのコピーだけを使う。
                pre_mut = crossover(p1, p2) if recombine else p1
                child_list = list(pre_mut)

                dish_mut_str = "なし"
                if mutation and rng.random() < 0.35:
                    slot = rng.choices([0, 1, 2], weights=[1, 1, 3], k=1)[0]
                    old_v = int(child_list[slot])
                    new_v = rng.randrange(4)
                    child_list[slot] = new_v
                    dish_mut_str = (
                        f"{slot_names[slot]}: {slot_lists[slot][old_v].name}→{slot_lists[slot][new_v].name}"
                    )

                xy_mut_str = "なし"
                if mutation and rng.random() < 0.55:
                    old_x, old_y = float(child_list[3]), float(child_list[4])
                    dx = rng.gauss(0, 1.0)
                    dy = rng.gauss(0, 1.0)
                    new_x = round(min(10.0, max(0.0, old_x + dx)), 1)
                    new_y = round(min(10.0, max(0.0, old_y + dy)), 1)
                    child_list[3], child_list[4] = new_x, new_y
                    xy_mut_str = f"({old_x:.1f},{old_y:.1f})→({new_x:.1f},{new_y:.1f})"

                child_ind: Individual = (
                    int(child_list[0]),
                    int(child_list[1]),
                    int(child_list[2]),
                    float(child_list[3]),
                    float(child_list[4]),
                )
                child_br = evaluate_bento(child_ind)
                transitions.append(
                    ChildRecord(
                        slot_in_next_gen=c_idx,
                        is_elite=False,
                        parent1_rank=i1 + 1,
                        parent2_rank=i2 + 1,
                        parent1=p1,
                        parent2=p2,
                        parent1_score=br1.total,
                        parent2_score=br2.total,
                        pre_mutation=pre_mut,
                        mutated_dish_info=dish_mut_str,
                        mutated_xy_info=xy_mut_str,
                        child=child_ind,
                        child_breakdown=child_br,
                    )
                )

        records.append(
            GenerationRecord(
                gen=gen,
                ranked=evaluated,
                selection_probs=probs,
                transitions_to_next=transitions,
            )
        )
        # 記録済みの点を使い、子の二重採点とエリートの再採点を避ける。
        evaluated = [(tr.child, tr.child_breakdown) for tr in transitions]
    return records


def run_hill_climbing_baseline(
    start_ind: Individual, max_gen: int = 12, seed: int = 7, *, start_score: float | None = None,
) -> Tuple[List[float], List[Tuple[float, float]]]:
    """
    比較実験1: 1個体・山登り法（微小変更のみを行い、改悪は棄却する局所探索）
    第0世代1位個体からスタートすると、味付けが局所解 (2.0, 2.0) に吸い寄せられて谷を越えられない様子を確認する。
    """
    rng = random.Random(seed)
    cur = start_ind
    cur_sc = evaluate_bento(cur).total if start_score is None else start_score
    scores = [cur_sc]
    xy_path = [(cur[3], cur[4])]
    for _ in range(max_gen):
        # 1世代あたりGAと同じ評価予算（5回近傍を試す）ただし味付けは±0.5以内の微小変更のみ、献立も1枠ずつ試行
        best_cand = cur
        best_cand_sc = cur_sc
        for _ in range(5):
            cand = list(cur)
            if rng.random() < 0.35:
                slot = rng.randrange(3)
                cand[slot] = rng.randrange(4)
            cand[3] = round(min(10.0, max(0.0, cand[3] + rng.uniform(-0.5, 0.5))), 1)
            cand[4] = round(min(10.0, max(0.0, cand[4] + rng.uniform(-0.5, 0.5))), 1)
            cand_t: Individual = (int(cand[0]), int(cand[1]), int(cand[2]), float(cand[3]), float(cand[4]))
            sc = evaluate_bento(cand_t).total
            if sc > best_cand_sc:
                best_cand, best_cand_sc = cand_t, sc
        cur, cur_sc = best_cand, best_cand_sc
        scores.append(cur_sc)
        xy_path.append((cur[3], cur[4]))
    return scores, xy_path


def exact_optimum() -> Tuple[float, int]:
    """加法分離できるので献立64通り、味付け101²通りを別々に全探索する。"""
    menu_scores = []
    for s, m, v in product(range(len(STAPLES)), range(len(MAINS)), range(len(SIDES))):
        score = evaluate_bento((s, m, v, 0.0, 0.0))
        menu_scores.append(score.dish_taste + score.color_pts + score.cost_pts)
    seasoning_scores = [
        seasoning_score_exact(ix / 10, iy / 10)[2] for ix, iy in product(range(101), repeat=2)
    ]
    best_menu, best_seasoning = max(menu_scores), max(seasoning_scores)
    count = menu_scores.count(best_menu) * seasoning_scores.count(best_seasoning)
    return best_menu + best_seasoning, count


def crossover_bound(initial: List[Individual]) -> Tuple[int, float]:
    """変異なしなら何世代後でも初期の2ブロックの直積内に限られる。"""
    reachable = {crossover(a, b) for a, b in product(initial, repeat=2)}
    return len(reachable), max(evaluate_bento(ind).total for ind in reachable)


def paired_trial(seed: int) -> Tuple[str, dict[str, float]]:
    """初期6食を揃え、各手法に追加60食を与えたときの最高点。"""
    ga = run_bento_ga(seed)
    start, score = ga[0].ranked[0]
    # 初期集団を作った乱数列の先頭を山登りに再利用しない。
    hc, _ = run_hill_climbing_baseline(start, seed=10_000 + seed, start_score=score.total)
    rng = random.Random(seed)
    initial = [draw_bento(rng) for _ in range(6)]
    assert sorted(initial) == sorted(ind for ind, _ in ga[0].ranked)
    random_best = max(score.total, max(evaluate_bento(draw_bento(rng)).total for _ in range(60)))
    basin = "定番の山" if score.f1_raw >= score.f2_raw else "旨辛の山"
    return basin, {
        "GA": ga[-1].max_score,
        "交叉なし": run_bento_ga(seed, recombine=False)[-1].max_score,
        "突然変異なし": run_bento_ga(seed, mutation=False)[-1].max_score,
        "山登り": hc[-1],
        "ランダム": random_best,
    }


def comparison_table(trials: int = 200) -> str:
    pairs = [paired_trial(seed) for seed in range(trials)]
    runs = [run for _, run in pairs]
    lines = [
        f"初期6食＋追加60食。seed 0〜{trials - 1} の各試行の最高点を集計。勝敗は同じ初期集団のGAから見た数。", "",
        "| 手法 | 平均 | 中央値 | 99点以上の回数 | GAの勝／分／負 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in runs[0]:
        values = [run[method] for run in runs]
        wins = sum(run["GA"] > run[method] for run in runs)
        draws = sum(run["GA"] == run[method] for run in runs)
        record = "―" if method == "GA" else f"{wins}／{draws}／{trials - wins - draws}"
        lines.append(
            f"| {method} | {statistics.mean(values):.2f} | {statistics.median(values):.2f} "
            f"| {sum(v >= 99 for v in values)} | {record} |"
        )
    lines += ["", "| 初期1位の味付け | 回数 | GA平均 | 山登り平均 | ランダム平均 |", "|---|---:|---:|---:|---:|"]
    for basin in ("定番の山", "旨辛の山"):
        group = [run for label, run in pairs if label == basin]
        if group:
            means = [statistics.mean(row[k] for row in group) for k in ("GA", "山登り", "ランダム")]
            lines.append(f"| {basin} | {len(group)} | {means[0]:.2f} | {means[1]:.2f} | {means[2]:.2f} |")
    return "\n".join(lines)


# =============================================================================
# 4. 検証アサーション & 手計算追跡用 Markdown 表の出力
# =============================================================================
def verify_and_format_tables(records: List[GenerationRecord], check_default_story: bool = True) -> str:
    # 理論満点個体 (わかめご飯 + 鶏の唐揚げ + 厚焼き玉子, x=8.0, y=8.0) = 100.0点の検算
    opt_br = evaluate_bento((1, 0, 0, 8.0, 8.0))
    assert opt_br.total == 100.0, f"Expected 100.0, got {opt_br.total}"

    # エリート保存により最高点は任意のシードで単調非減少
    max_seq = [r.max_score for r in records]
    assert all(max_seq[i] <= max_seq[i + 1] for i in range(len(max_seq) - 1))

    if check_default_story:
        # 必須条件1: 第0世代には右上領域 (x>5, y>5) の個体が1つもない
        assert all(not (ind[3] > 5.0 and ind[4] > 5.0) for ind, _ in records[0].ranked)

        # 必須条件2: 第0→第1世代で交叉により谷を越えて大域解の山 (x>6, y>6) に跳躍する子が存在
        g0_jumps = [
            tr for tr in records[0].transitions_to_next
            if not tr.is_elite and tr.child[3] > 6.0 and tr.child[4] > 6.0
            and tr.child_breakdown.total > max(tr.parent1_score, tr.parent2_score) + 10.0
        ]
        assert len(g0_jumps) >= 1, "Crossover valley jump not found!"

        # 必須条件3: 両親のどちらよりも点数が低い子が第1→第2世代に存在（選択・淘汰が数世代かけて効く理由）
        worse_children = [
            tr for tr in records[1].transitions_to_next
            if not tr.is_elite and tr.parent1_rank != tr.parent2_rank
            and tr.child_breakdown.total < min(tr.parent1_score, tr.parent2_score) - 3.0
        ]
        assert len(worse_children) >= 2, "Lower-than-both-parents child not found!"

        # 必須条件4: 第3世代で96点以上、第12世代で99.9点に達する
        assert records[3].max_score == 96.6 and records[-1].max_score == 99.9

    lines: List[str] = []
    lines.append("# お弁当コンテスト ミニGA 実行・検算データ（`bento_ga.py` 自動生成）\n")
    lines.append("## 1. メニュー選択肢と基本データ\n")
    lines.append("| 枠 | コード | メニュー名 | 基本味点 | 色 | 原価 |")
    lines.append("|---|---|---|---:|---|---:|")
    for slot_label, items in [("主食", STAPLES), ("主菜", MAINS), ("副菜", SIDES)]:
        for d in items:
            lines.append(f"| {slot_label} | {d.code} | {d.name} | {d.taste}点 | {d.color} | {d.cost}円 |")

    lines.append(f"\n## 2. 第0世代〜第{min(3, len(records)-1)}世代の全個体スコア内訳表\n")
    for gen, rec in enumerate(records[:4]):
        lines.append(
            f"### 第{gen}世代（最高点: **{rec.max_score:.1f}点** / {len(rec.ranked)}個体平均: **{rec.avg_score:.1f}点**）\n"
        )
        lines.append(
            "| 順位 | 主食 | 主菜 | 副菜 | 色構成 | 塩味 $x$ | 辛さ $y$ | 食材味 | 彩り | 原価(価格点) | 味付け点 $S$ | **総合点** | ルーレット選択確率 |"
        )
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rank, ((ind, br), prob) in enumerate(zip(rec.ranked, rec.selection_probs), 1):
            s, m, v, x, y = ind
            lines.append(
                f"| #{rank} | {STAPLES[s].name} | {MAINS[m].name} | {SIDES[v].name} | {br.colors_str} "
                f"| {x:.1f} | {y:.1f} | {br.dish_taste} | {br.color_pts} | {br.cost_yen}円({br.cost_pts}) "
                f"| {br.seasoning_pts:.1f} | **{br.total:.1f}** | {prob * 100:.1f}% |"
            )
        lines.append("")

        if gen < 3:
            lines.append(f"#### 第{gen}世代 → 第{gen + 1}世代の遺伝的操作ログ\n")
            lines.append("| 生成枠 | 操作種別・選ばれた親 | 交叉直後の構成 | 突然変異（献立 / 味付け） | 完成した子（次世代での総合点） |")
            lines.append("|---|---|---|---|---|")
            for tr in rec.transitions_to_next:
                c = tr.child
                cbr = tr.child_breakdown
                c_desc = f"{STAPLES[c[0]].name}・{MAINS[c[1]].name}・{SIDES[c[2]].name} $(x={c[3]:.1f}, y={c[4]:.1f})$ → **{cbr.total:.1f}点**"
                if tr.is_elite:
                    lines.append(f"| 子1 | **エリート保存**: #{tr.parent1_rank} ({tr.parent1_score:.1f}点) | そのまま保持 | なし | {c_desc} |")
                else:
                    pm = tr.pre_mutation
                    pm_desc = f"{STAPLES[pm[0]].name}・{MAINS[pm[1]].name}・{SIDES[pm[2]].name} $({pm[3]:.1f},{pm[4]:.1f})$"
                    mut_desc = f"献立: {tr.mutated_dish_info} / 味: {tr.mutated_xy_info}"
                    note = ""
                    if cbr.total < min(tr.parent1_score, tr.parent2_score):
                        note = " ★両親より低下"
                    elif cbr.total > max(tr.parent1_score, tr.parent2_score) + 10.0:
                        note = " ★谷越え大躍進"
                    lines.append(
                        f"| 子{tr.slot_in_next_gen} | 親A=#{tr.parent1_rank}({tr.parent1_score:.1f}) × 親B=#{tr.parent2_rank}({tr.parent2_score:.1f}) "
                        f"| {pm_desc} | {mut_desc} | {c_desc}{note} |"
                    )
            lines.append("")

    lines.append(f"## 3. 第0世代〜第{len(records)-1}世代の推移サマリ\n")
    lines.append("| 世代 | 最高点 | 平均点 | 最低点 | 最良個体の献立 | 最良個体の $(x, y)$ |")
    lines.append("|---:|---:|---:|---:|---|---|")
    for r in records:
        best_ind, best_br = r.ranked[0]
        worst_br = r.ranked[-1][1]
        menu_s = f"{STAPLES[best_ind[0]].name}・{MAINS[best_ind[1]].name}・{SIDES[best_ind[2]].name}"
        lines.append(
            f"| 第{r.gen}世代 | **{best_br.total:.1f}** | {r.avg_score:.1f} | {worst_br.total:.1f} | {menu_s} | $({best_ind[3]:.1f}, {best_ind[4]:.1f})$ |"
        )
    if not check_default_story:
        return "\n".join(lines) + "\n"
    initial = [ind for ind, _ in records[0].ranked]
    opt, count = exact_optimum()
    size, ceiling = crossover_bound(initial)
    fifth = records[4].transitions_to_next[4]
    lines.extend([
        "\n## 4. 図の実行例（seed 39328）の検算と別の初期集団での比較\n",
        f"- 全探索での最高点：{opt:.1f} 点（丸め後の満点は {count} 通り）。",
        f"- 固定交叉で初期集団から作れる {size} 通りの最高点：{ceiling:.1f} 点。",
        f"- 第4→5世代の子5：{fifth.mutated_dish_info}、味付け {fifth.child[3:]}、"
        f"合計 {fifth.child_breakdown.total:.1f} 点。\n",
        comparison_table(),
    ])
    return "\n".join(lines) + "\n"


# =============================================================================
# 5. 図形による「お弁当アイコン」描画ヘルパ（絵文字を使わず幾何図形のみで描画）
# =============================================================================
BENTO_PALETTE = {
    "白": "#FAF8F2",
    "緑": "#68B65B",
    "黄": "#F5CB42",
    "茶": "#B86B35",
    "赤": "#E85D4A",
}


def draw_bento_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    ind_colors: Tuple[str, str, str],
    label_top: str = "",
    score_badge: str = "",
    highlight_slot: int | None = None,
) -> None:
    """
    3仕切りのお弁当箱を純粋な幾何図形（角丸四角形・円・楕円・線）で描画する。
    左半分 = 主食、右上 = 主菜、右下 = 副菜。
    """
    x0, y0 = cx - w / 2, cy - h / 2
    # 外枠（黒塗りの弁当箱＋朱色の内縁）
    outer = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#2B2D38", edgecolor="#181920", linewidth=1.6, zorder=3
    )
    ax.add_patch(outer)
    pad = w * 0.055
    inner = FancyBboxPatch(
        (x0 + pad, y0 + pad), w - 2 * pad, h - 2 * pad,
        boxstyle="round,pad=0.01,rounding_size=0.08",
        facecolor="#C94A38", edgecolor="none", zorder=3.1
    )
    ax.add_patch(inner)

    # 3つの仕切り座標
    ip = w * 0.085
    ix0, iy0 = x0 + ip, y0 + ip
    iw, ih = w - 2 * ip, h - 2 * ip
    gap = w * 0.035
    left_w = iw * 0.48
    right_w = iw - left_w - gap
    half_h = (ih - gap) / 2.0

    rects = [
        (ix0, iy0, left_w, ih),                         # 0: 主食（左）
        (ix0 + left_w + gap, iy0 + half_h + gap, right_w, half_h),  # 1: 主菜（右上）
        (ix0 + left_w + gap, iy0, right_w, half_h),                 # 2: 副菜（右下）
    ]

    for idx, ((rx, ry, rw, rh), col_key) in enumerate(zip(rects, ind_colors)):
        ec = "#FF2E63" if highlight_slot == idx else "#3A2618"
        lw = 2.4 if highlight_slot == idx else 0.9
        comp = FancyBboxPatch(
            (rx, ry), rw, rh,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=BENTO_PALETTE.get(col_key, "#E0E0E0"),
            edgecolor=ec, linewidth=lw, zorder=3.3
        )
        ax.add_patch(comp)

        # 食材らしい幾何学ディテールを追加
        mx, my = rx + rw / 2, ry + rh / 2
        if idx == 0:
            if col_key == "白":
                # 日の丸梅干し
                ax.add_patch(Circle((mx, my), min(rw, rh) * 0.16, facecolor="#D9383A", edgecolor="none", zorder=3.5))
            else:
                # 具材の粒（わかめ・玉子・そぼろ）
                dot_c = "#2B6E3F" if col_key == "緑" else ("#E08E26" if col_key == "黄" else "#783F1D")
                for dx, dy in [(-0.22, 0.22), (0.20, 0.15), (-0.15, -0.20), (0.18, -0.22), (0.0, 0.0)]:
                    ax.add_patch(Circle((mx + rw * dx, my + rh * dy), min(rw, rh) * 0.07, facecolor=dot_c, zorder=3.5))
        elif idx == 1:
            # 主菜の丸み（唐揚げ3個 / 切り身）
            c_dark = "#8E4B1E" if col_key == "茶" else ("#C43C2B" if col_key == "赤" else "#3D7E33")
            for dx, dy in [(-0.22, -0.06), (0.02, 0.12), (0.24, -0.08)]:
                ax.add_patch(Circle((mx + rw * dx, my + rh * dy), min(rw, rh) * 0.25, facecolor=c_dark, alpha=0.85, zorder=3.5))
        else:
            # 副菜のディテール（玉子焼きの切れ目やブロッコリーの房）
            c_acc = "#D99B16" if col_key == "黄" else ("#2F7A24" if col_key == "緑" else ("#854920" if col_key == "茶" else "#D5D2C8"))
            for dx in [-0.22, 0.0, 0.22]:
                ax.add_patch(
                    FancyBboxPatch(
                        (mx + rw * dx - rw * 0.08, my - rh * 0.25), rw * 0.16, rh * 0.50,
                        boxstyle="round,pad=0.0,rounding_size=0.03",
                        facecolor=c_acc, edgecolor="none", alpha=0.85, zorder=3.5
                    )
                )

    if label_top:
        ax.text(cx, y0 + h + h * 0.16, label_top, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1F2937", zorder=5)
    if score_badge:
        ax.text(
            cx, y0 - h * 0.16, score_badge,
            ha="center", va="top", fontsize=9, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
            zorder=5,
        )


def save_both_formats(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 6. 図1: 進化計算の全体ループ ＋ ルーレット選択・トーナメント選択の仕組み
# =============================================================================
def plot_fig1_ga_flow(out_dir: Path, records: List[GenerationRecord]) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 9.2))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    ax.text(
        7.25, 8.85,
        "図1  進化計算（遺伝的アルゴリズム）の全体ループ ―「お弁当コンテスト」で理解する6ステップ",
        ha="center", va="center", fontsize=14.5, fontweight="bold", color="#111827"
    )
    ax.text(
        7.25, 8.43,
        "遺伝子型 ＝ 献立表（主食・主菜・副菜 ＋ 塩味x・辛さy） ／ 表現型 ＝ 実際に作ったお弁当 ／ 適合度 ＝ 試食審査の総合点",
        ha="center", va="center", fontsize=10.2, color="#4B5563"
    )

    def step_card(x: float, y: float, w: float, h: float, title: str, bg: str, border: str) -> None:
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor=bg, edgecolor=border, linewidth=2.0, zorder=1
        )
        ax.add_patch(card)
        header = FancyBboxPatch(
            (x + 0.08, y + h - 0.52), w - 0.16, 0.44,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=border, edgecolor="none", zorder=2
        )
        ax.add_patch(header)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=3)

    # --- ① 集団初期化 (左上) ---
    step_card(0.4, 4.9, 4.1, 3.1, "① 集団初期化（くじ引きで6献立）", "#F8FAFC", "#3B82F6")
    g0_colors = [
        ("緑", "緑", "茶"), ("茶", "緑", "茶"), ("緑", "茶", "白"),
        ("黄", "茶", "茶"), ("黄", "緑", "緑"), ("茶", "緑", "茶"),
    ]
    for idx, cols in enumerate(g0_colors):
        r, c = divmod(idx, 3)
        bx = 1.22 + c * 1.22
        by = 6.72 - r * 1.02
        draw_bento_box(ax, bx, by, 0.92, 0.66, cols)
    ax.text(2.45, 5.08, "最初は当たり外れが混在（多様性の確保）", ha="center", va="center", fontsize=9.2, color="#1E3A8A", fontweight="bold")

    # --- ② 適合度計算 (中央上) ---
    step_card(5.2, 4.9, 4.1, 3.1, "② 適合度計算（試食審査・採点）", "#FFFBEB", "#D97706")
    g0_scores = [b.total for _, b in records[0].ranked]
    for idx, sc in enumerate(g0_scores):
        yy = 7.12 - idx * 0.33
        ax.text(5.48, yy, f"#{idx+1}", ha="left", va="center", fontsize=8.8, fontweight="bold", color="#78350F")
        bar_w = (sc / 100.0) * 2.45
        bar_c = "#F59E0B" if idx < 4 else "#D1D5DB"
        ax.add_patch(Rectangle((5.92, yy - 0.10), bar_w, 0.20, facecolor=bar_c, edgecolor="#92400E", lw=0.6, zorder=2.5))
        ax.text(5.98 + bar_w, yy, f"{sc:.1f}点", ha="left", va="center", fontsize=8.6, fontweight="bold", color="#78350F")
    ax.text(7.25, 5.10, "味(47)＋彩り(15)＋価格(13)＋味付け(25)＝100点満点", ha="center", va="center", fontsize=8.1, color="#92400E", fontweight="bold")

    # --- ③ 選択・淘汰 (右上: ルーレット & トーナメント図解つき) ---
    step_card(10.0, 4.9, 4.1, 3.1, "③ 選択・淘汰（親候補の選出）", "#FDF2F8", "#DB2777")
    # 左ミニ図: ルーレット選択
    probs = records[0].selection_probs
    pie_cols = ["#EC4899", "#F472B6", "#FB7185", "#FBBF24", "#93C5FD", "#CBD5E1"]
    ang = 90.0
    cx_w, cy_w, rad = 11.08, 6.42, 0.68
    for idx, (p, pc) in enumerate(zip(probs, pie_cols)):
        dang = p * 360.0
        ax.add_patch(Wedge((cx_w, cy_w), rad, ang - dang, ang, facecolor=pc, edgecolor="white", lw=1.0, zorder=3))
        mid_rad = math.radians(ang - dang / 2.0)
        if p >= 0.12:
            ax.text(cx_w + rad * 0.62 * math.cos(mid_rad), cy_w + rad * 0.62 * math.sin(mid_rad), f"#{idx+1}", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1F2937", zorder=4)
        ang -= dang
    # ルーレットの針
    ax.add_patch(Polygon([(cx_w, cy_w + rad + 0.02), (cx_w - 0.10, cy_w + rad + 0.22), (cx_w + 0.10, cy_w + rad + 0.22)], facecolor="#BE185D", zorder=5))
    ax.text(cx_w, 5.50, "ルーレット選択\n(面積＝得点に応じた確率)", ha="center", va="center", fontsize=8.0, color="#831843")

    # 右ミニ図: トーナメント選択
    tx0 = 12.28
    for k, (rk, sc_txt, win) in enumerate([("#2", "79.0", True), ("#4", "73.9", False), ("#6", "66.8", False)]):
        ty = 6.95 - k * 0.44
        fc = "#FCE7F3" if win else "#F3F4F6"
        ec = "#DB2777" if win else "#9CA3AF"
        ax.add_patch(FancyBboxPatch((tx0, ty - 0.14), 0.92, 0.28, boxstyle="round,pad=0.01,rounding_size=0.05", facecolor=fc, edgecolor=ec, lw=1.2, zorder=3))
        ax.text(tx0 + 0.46, ty, f"{rk}:{sc_txt}", ha="center", va="center", fontsize=7.7, fontweight="bold" if win else "normal", color="#1F2937", zorder=4)
        ax.plot([tx0 + 0.94, tx0 + 1.15], [ty, 6.51], color="#9D174D", lw=1.1, zorder=3)
    ax.add_patch(FancyBboxPatch((tx0 + 1.16, 6.34), 0.56, 0.34, boxstyle="round,pad=0.01,rounding_size=0.06", facecolor="#DB2777", edgecolor="none", zorder=4))
    ax.text(tx0 + 1.44, 6.51, "#2勝", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
    ax.text(13.05, 5.50, "トーナメント選択\n(数個抜き出し最高点採用)", ha="center", va="center", fontsize=8.0, color="#831843")
    ax.text(12.05, 5.05, "高得点ほど親に選ばれやすい（低得点にも小チャンス）", ha="center", va="center", fontsize=8.3, color="#9D174D", fontweight="bold")

    # --- ④ 交叉 (右下) ---
    step_card(10.0, 0.7, 4.1, 3.2, "④ 交叉（2つの親の良い所を合体）", "#ECFDF5", "#059669")
    draw_bento_box(ax, 10.95, 2.58, 1.10, 0.78, ("緑", "茶", "白"), label_top="親A (#3: 75.9)")
    ax.text(12.05, 2.58, "×", ha="center", va="center", fontsize=15, fontweight="bold", color="#065F46")
    draw_bento_box(ax, 13.15, 2.58, 1.10, 0.78, ("黄", "茶", "茶"), label_top="親B (#4: 73.9)")
    ax.annotate("", xy=(12.05, 1.88), xytext=(11.15, 2.14), arrowprops=dict(arrowstyle="->", lw=1.6, color="#059669"))
    ax.annotate("", xy=(12.05, 1.88), xytext=(12.95, 2.14), arrowprops=dict(arrowstyle="->", lw=1.6, color="#059669"))
    draw_bento_box(ax, 12.05, 1.42, 1.22, 0.80, ("緑", "茶", "茶"), score_badge="子: 91.6点へ跳躍！")
    ax.text(10.62, 1.38, "親Aの主食・塩味\n＋親Bの主菜・辛さ", ha="center", va="center", fontsize=7.9, color="#065F46")

    # --- ⑤ 突然変異 (中央下) ---
    step_card(5.2, 0.7, 4.1, 3.2, "⑤ 突然変異（偶然の新アイデア注入）", "#F5F3FF", "#7C3AED")
    draw_bento_box(ax, 6.22, 2.25, 1.28, 0.90, ("緑", "茶", "茶"), label_top="変異前 (茶かぶり)")
    ax.annotate(
        "", xy=(7.68, 2.25), xytext=(6.95, 2.25),
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.25", lw=2.2, color="#7C3AED")
    )
    ax.text(7.31, 2.58, "低確率で\n1枠変更!", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#6D28D9")
    draw_bento_box(ax, 8.35, 2.25, 1.28, 0.90, ("緑", "茶", "黄"), label_top="変異後 (3色彩り!)", highlight_slot=2)
    ax.text(7.25, 1.05, "副菜を厚焼き玉子へ交換 ／ 塩味・辛さを微調整\n→ 親に無かった食材の発見・局所解からの脱出！", ha="center", va="center", fontsize=8.5, color="#5B21B6", fontweight="bold")

    # --- ⑥ 世代交代 (左下) ---
    step_card(0.4, 0.7, 4.1, 3.2, "⑥ 世代交代（エリート保存＋子集団）", "#FEF2F2", "#DC2626")
    # 王冠マーク（幾何学ポリゴン）＋エリート弁当
    crown_x, crown_y = 1.15, 3.16
    crown = Polygon(
        [(crown_x - 0.24, crown_y - 0.10), (crown_x - 0.24, crown_y + 0.12), (crown_x - 0.10, crown_y - 0.01),
         (crown_x, crown_y + 0.15), (crown_x + 0.10, crown_y - 0.01), (crown_x + 0.24, crown_y + 0.12), (crown_x + 0.24, crown_y - 0.10)],
        facecolor="#FBBF24", edgecolor="#B45309", lw=1.0, zorder=5
    )
    ax.add_patch(crown)
    draw_bento_box(ax, 1.15, 2.58, 0.95, 0.68, ("緑", "緑", "茶"))
    ax.text(1.15, 2.08, "エリート1個\n(前世代1位温存)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#991B1B")

    g1_child_cols = [("緑", "茶", "茶"), ("緑", "茶", "白"), ("茶", "緑", "緑"), ("黄", "緑", "茶"), ("茶", "緑", "茶")]
    for idx, cols in enumerate(g1_child_cols):
        r, c = divmod(idx, 3)
        bx = 2.38 + c * 0.88
        by = 2.68 - r * 0.88
        draw_bento_box(ax, bx, by, 0.76, 0.54, cols)
    ax.text(3.15, 1.25, "＋ 新しい子 5個", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991B1B")
    ax.text(2.45, 0.92, "最高記録を守りつつ次世代6個へ総入れ替え", ha="center", va="center", fontsize=8.5, color="#991B1B", fontweight="bold")

    # --- ステップ間を結ぶ太矢印 ---
    arrow_kw = dict(arrowstyle="Simple,tail_width=3.5,head_width=10,head_length=9", color="#374151", zorder=6)
    ax.add_patch(FancyArrowPatch((4.55, 6.45), (5.15, 6.45), **arrow_kw))
    ax.add_patch(FancyArrowPatch((9.35, 6.45), (9.95, 6.45), **arrow_kw))
    ax.add_patch(FancyArrowPatch((12.05, 4.85), (12.05, 3.98), **arrow_kw))
    ax.add_patch(FancyArrowPatch((9.95, 2.30), (9.35, 2.30), **arrow_kw))
    ax.add_patch(FancyArrowPatch((5.15, 2.30), (4.55, 2.30), **arrow_kw))

    # ⑥ → ② への世代ループ矢印（第1世代以降は初期化をスキップして②へ戻る！）
    loop_arrow = FancyArrowPatch(
        (3.55, 3.92), (6.15, 4.88),
        connectionstyle="arc3,rad=-0.16",
        arrowstyle="Simple,tail_width=3.6,head_width=10,head_length=9",
        color="#DC2626", zorder=7
    )
    ax.add_patch(loop_arrow)
    ax.text(
        5.00, 4.42,
        "次世代（第 t+1 世代）として ② 試食審査へ戻るループを繰り返す",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.3),
        zorder=8
    )

    save_both_formats(fig, out_dir, "fig1_ga_flow")


# =============================================================================
# 7. 図2: 交叉と突然変異の遺伝子操作図（成功例・両親より低い失敗子の例・突然変異例）
# =============================================================================
def draw_genotype_strip(
    ax: plt.Axes,
    x: float,
    y: float,
    ind: Individual,
    title: str,
    score_txt: str,
    source_tags: Tuple[str, str, str, str, str] | None = None,
    mut_mask: Tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False),
) -> None:
    """献立表（遺伝子型5枠: 主食・主菜・副菜・塩味x・辛さy）を横並びカードで描画"""
    s, m, v, sx, sy = ind
    cells = [
        ("主食", STAPLES[s].name, STAPLES[s].color),
        ("主菜", MAINS[m].name, MAINS[m].color),
        ("副菜", SIDES[v].name, SIDES[v].color),
        ("塩味 x", f"{sx:.1f}", "param"),
        ("辛さ y", f"{sy:.1f}", "param"),
    ]
    widths = [1.16, 1.26, 1.26, 0.74, 0.74]
    h = 0.62
    ax.text(x, y + h + 0.06, f"{title}  [{score_txt}]", ha="left", va="bottom", fontsize=9.1, fontweight="bold", color="#111827")

    cur_x = x
    for idx, ((slot_lbl, val_lbl, col_key), cw, is_mut) in enumerate(zip(cells, widths, mut_mask)):
        if source_tags is not None:
            src = source_tags[idx]
            fc = "#DBEAFE" if src == "A" else "#FCE7F3"
            ec = "#2563EB" if src == "A" else "#DB2777"
        else:
            fc = "#F3F4F6" if col_key == "param" else BENTO_PALETTE[col_key]
            ec = "#4B5563"
        if is_mut:
            fc = "#FEF08A"
            ec = "#DC2626"

        lw = 2.2 if is_mut else 1.2
        box = FancyBboxPatch(
            (cur_x, y), cw - 0.05, h,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(box)
        ax.text(cur_x + (cw - 0.05) / 2, y + h * 0.72, slot_lbl, ha="center", va="center", fontsize=7.4, color="#374151", zorder=4)
        ax.text(cur_x + (cw - 0.05) / 2, y + h * 0.30, val_lbl, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111827", zorder=4)
        cur_x += cw


def plot_fig2_crossover_mutation(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 9.8))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    ax.text(
        7.25, 9.48,
        "図2  献立表（遺伝子型）の「交叉」と「突然変異」― 成功例・失敗例（淘汰の役割）・改善例",
        ha="center", va="center", fontsize=14.0, fontweight="bold", color="#111827"
    )

    # ---- セクション (a): 交叉による谷越え成功例（第0→第1世代 子2） ----
    ax.add_patch(FancyBboxPatch((0.35, 6.25), 13.8, 2.88, boxstyle="round,pad=0.03,rounding_size=0.14", facecolor="#F0FDF4", edgecolor="#16A34A", lw=1.6))
    ax.text(0.55, 8.90, "(a) 1点交叉で山を跳ぶ成功例（第0世代 → 第1世代・子2）: 塩味が良い親Aと辛さが良い親Bが合体！", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#14532D")

    pA = (1, 2, 3, 7.1, 2.4)  # 75.9
    pB = (2, 0, 2, 2.5, 7.8)  # 73.9
    c2 = (1, 0, 2, 7.1, 7.8)  # 91.6

    draw_genotype_strip(ax, 0.55, 7.72, pA, "親A（第0世代 #3）", "75.9点", source_tags=("A", "A", "A", "A", "A"))
    draw_genotype_strip(ax, 0.55, 6.58, pB, "親B（第0世代 #4）", "73.9点", source_tags=("B", "B", "B", "B", "B"))

    # 交叉点（切断線）を描画 (x=0.55+1.16-0.025=1.685, x=0.55+1.16+1.26+1.26+0.74-0.025=4.945)
    for cut_x in [1.685, 4.945]:
        ax.plot([cut_x, cut_x], [6.50, 8.42], color="#DC2626", ls="--", lw=1.9, zorder=6)
        ax.text(cut_x, 6.46, "▲交叉点", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#DC2626")

    ax.add_patch(FancyArrowPatch((5.85, 7.50), (6.65, 7.50), arrowstyle="Simple,tail_width=3.2,head_width=9.5,head_length=8.5", color="#16A34A", zorder=5))
    draw_genotype_strip(ax, 6.80, 7.55, c2, "誕生した子2（第1世代 #1）", "91.6点 (+15.7点UP!)", source_tags=("A", "B", "B", "A", "B"))
    draw_bento_box(ax, 13.15, 7.62, 1.05, 0.74, ("緑", "茶", "茶"), label_top="完成弁当")
    ax.text(
        9.40, 6.76,
        "青枠＝親A由来（わかめご飯・塩味7.1）＋ 桃枠＝親B由来（唐揚げ・きんぴら・辛さ7.8）\n"
        "※一様交叉の場合は、切断線ではなく各枠ごとにコイン投げで親A/Bを独立に選ぶ",
        ha="center", va="center", fontsize=8.2, color="#166534",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#86EFAC", lw=1.0)
    )

    # ---- セクション (b): 両親より点の低い子が生まれる交叉例（第1→第2世代 子3） ----
    ax.add_patch(FancyBboxPatch((0.35, 3.25), 13.8, 2.75, boxstyle="round,pad=0.03,rounding_size=0.14", facecolor="#FFF7ED", edgecolor="#EA580C", lw=1.6))
    ax.text(0.55, 5.76, "(b) 両親より点の低い子が生まれる例（第1世代 → 第2世代・子3）: なぜ数世代かけた「選択・淘汰」が必要か？", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#7C2D12")

    p1_b = (1, 0, 3, 3.3, 7.8)  # 85.9
    p2_b = (2, 3, 2, 2.3, 3.9)  # 83.2
    c3_b = (1, 3, 2, 3.3, 3.9)  # 77.4 (両親の85.9, 83.2より低い！)

    draw_genotype_strip(ax, 0.55, 4.64, p1_b, "親A（第1世代 #2）", "85.9点", source_tags=("A", "A", "A", "A", "A"))
    draw_genotype_strip(ax, 0.55, 3.48, p2_b, "親B（第1世代 #4）", "83.2点", source_tags=("B", "B", "B", "B", "B"))
    ax.add_patch(FancyArrowPatch((5.85, 4.42), (6.65, 4.42), arrowstyle="Simple,tail_width=3.2,head_width=9.5,head_length=8.5", color="#EA580C", zorder=5))
    draw_genotype_strip(ax, 6.80, 4.48, c3_b, "誕生した子3（第2世代 #5）", "77.4点（両親より低下!）", source_tags=("A", "B", "B", "A", "B"))
    draw_bento_box(ax, 13.15, 4.55, 1.05, 0.74, ("緑", "緑", "茶"), label_top="緑色かぶり")

    ax.text(
        9.60, 3.68,
        "原因: 緑色の主食(親A)と緑色の主菜(親B)がかぶり彩り減点＋味付けも谷間(3.3, 3.9)に着地。\n"
        "しかし1位は「エリート保存」で守られ、低得点の失敗子は次世代以降の「選択」で自然に淘汰される！",
        ha="center", va="center", fontsize=8.1, color="#9A3412", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#FDBA74", lw=1.0)
    )

    # ---- セクション (c): 突然変異による献立1枠交換 & 味付け微調整 ----
    ax.add_patch(FancyBboxPatch((0.35, 0.25), 13.8, 2.75, boxstyle="round,pad=0.03,rounding_size=0.14", facecolor="#F5F3FF", edgecolor="#7C3AED", lw=1.6))
    ax.text(0.55, 2.76, "(c) 突然変異の役割: 集団に無かった「厚焼き玉子」の発見と味付けの微調整（第2→第3世代〜第12世代）", ha="left", va="center", fontsize=10.6, fontweight="bold", color="#4C1D95")

    pre_m = (1, 0, 2, 3.3, 7.8)   # 交叉直後 (きんぴら=茶かぶり)
    post_m = (1, 0, 0, 8.2, 7.5)  # 副菜→厚焼き玉子 & 味付け黄金比到達 (99.9点)

    draw_genotype_strip(ax, 0.55, 1.52, pre_m, "変異前の遺伝子型（茶色かぶり・彩り7点）", "献立小計 67点")
    draw_bento_box(ax, 5.15, 0.72, 0.94, 0.64, ("緑", "茶", "茶"))
    ax.text(2.55, 0.72, "緑・茶・茶（2色のみ → 彩り7点）", ha="center", va="center", fontsize=8.5, color="#4C1D95")

    ax.add_patch(FancyArrowPatch((5.85, 1.80), (6.65, 1.80), arrowstyle="Simple,tail_width=3.2,head_width=9.5,head_length=8.5", color="#7C3AED", zorder=5))
    ax.text(6.25, 2.18, "突然変異!", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#DC2626")

    draw_genotype_strip(
        ax, 6.80, 1.52, post_m,
        "突然変異で進化した最良個体（第12世代 #1）", "99.9点 / 100点!",
        mut_mask=(False, False, True, True, True)
    )
    draw_bento_box(ax, 13.15, 1.58, 1.05, 0.74, ("緑", "茶", "黄"), label_top="3色彩り満点!", highlight_slot=2)
    ax.text(
        9.55, 0.72,
        "赤枠(黄背景)が突然変異箇所: ①副菜がきんぴら→厚焼き玉子に変わり3色彩り15点満点獲得！\n"
        "②塩味・辛さも少しずつ変化し、大域最適解 (8.0, 8.0) 直近の (8.2, 7.5) へ到達！",
        ha="center", va="center", fontsize=8.1, color="#5B21B6", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#C4B5FD", lw=1.0)
    )

    save_both_formats(fig, out_dir, "fig2_crossover_mutation")


# =============================================================================
# 8. 図3: 2峰性「おいしさ地形」等高線 ＋ 世代ごとの集団散布（実測結果）
# =============================================================================
def plot_fig3_landscape_generations(
    out_dir: Path,
    records: List[GenerationRecord],
    hc_xy_path: List[Tuple[float, float]],
) -> None:
    grid_n = 250
    gx = np.linspace(0.0, 10.0, grid_n)
    gy = np.linspace(0.0, 10.0, grid_n)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = seasoning_landscape_continuous(XX, YY)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 11.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.89, bottom=0.07, top=0.90, wspace=0.14, hspace=0.18)

    fig.suptitle(
        "図3  「塩味 × 辛さ」2峰性のおいしさ地形 S(x, y) と世代ごとの集団分布（ミニGA実測結果）",
        fontsize=14.2, fontweight="bold", y=0.965, color="#111827"
    )
    fig.text(
        0.48, 0.932,
        "左下 (2, 2) は無難な定番味の局所解（16.0点）、右上 (8, 8) は絶品・旨辛黄金比の大域解（25.0点）。間の鞍部（約10.9点）は味が崩れる谷間。",
        ha="center", va="center", fontsize=10.0, color="#374151"
    )

    target_gens = [0, 1, 3, 12]
    panel_titles = [
        "(a) 第0世代（初期化：右上には1個体も無し）",
        "(b) 第1世代（交叉で谷を越えて大域解の山へ跳躍！）",
        "(c) 第3世代（失敗子の淘汰と絶品の山への集結）",
        "(d) 第12世代（大域解への収束 vs 山登り法の局所解停滞）",
    ]

    levels_fill = np.linspace(0, 25, 26)
    levels_line = [4, 8, 12, 15, 18, 21, 24]
    cf_ref = None

    # 重なり防止用オフセット辞書: (gen, rank) -> (dx, dy)
    manual_offsets = {
        (0, 1): (0.35, -0.55),
        (0, 2): (-1.15, 0.45),
        (0, 3): (-1.15, 0.55),
        (0, 4): (0.40, 0.45),
        (0, 5): (0.40, -0.45),
        (0, 6): (0.35, -0.55),
        (1, 1): (0.40, 0.55),
        (1, 2): (0.40, 0.45),
        (1, 3): (0.40, -0.55),
        (1, 4): (0.35, 0.40),
        (1, 5): (0.35, -0.55),
        (1, 6): (-1.20, 0.55),
        (3, 1): (-1.60, 0.65),
        (3, 2): (-1.65, -0.45),
        (3, 3): (0.38, -0.78),
        (3, 4): (-1.60, 0.52),
        (3, 5): (0.40, 0.45),
        (3, 6): (0.38, -0.50),
        (12, 1): (-1.45, -0.88),
        (12, 2): (0.35, -0.55),
        (12, 3): (-1.60, 0.62),
        (12, 4): (-0.45, -0.82),
        (12, 5): (-0.15, 0.55),
        (12, 6): (-1.75, -0.35),
    }

    for ax, gen, ptitle in zip(axes.flat, target_gens, panel_titles):
        cf_ref = ax.contourf(XX, YY, ZZ, levels=levels_fill, cmap="YlOrBr", alpha=0.82)
        cs = ax.contour(XX, YY, ZZ, levels=levels_line, colors="#78350F", linewidths=0.65, alpha=0.55)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d点")

        # 局所解と大域解の山頂マーカー
        ax.scatter([2.0], [2.0], marker="^", s=130, facecolor="#2563EB", edgecolor="white", lw=1.3, zorder=5)
        ax.text(2.0, 0.92, "局所解 (2,2)\n無難な味 16点", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.82, edgecolor="#93C5FD", lw=0.8), zorder=5)

        ax.scatter([8.0], [8.0], marker="*", s=240, facecolor="#DC2626", edgecolor="white", lw=1.2, zorder=5)
        ax.text(8.0, 9.52, "大域解 (8,8) 絶品 25点", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.86, edgecolor="#FCA5A5", lw=0.8), zorder=5)

        rec = records[gen]
        for rank, (ind, br) in enumerate(rec.ranked, 1):
            x, y = ind[3], ind[4]
            is_top = (rank == 1)
            ax.scatter(
                [x], [y],
                s=135 if is_top else 88,
                facecolor="#10B981" if is_top else "#FFFFFF",
                edgecolor="#064E3B" if is_top else "#1F2937",
                linewidth=2.0 if is_top else 1.5,
                zorder=8 if is_top else 7,
            )
            dx, dy = manual_offsets.get((gen, rank), (0.35, 0.35))
            tx, ty = np.clip(x + dx, 0.55, 9.45), np.clip(y + dy, 0.45, 9.35)
            ax.annotate(
                f"#{rank}({br.total:.1f})",
                xy=(x, y), xytext=(tx, ty),
                fontsize=8.0, fontweight="bold" if is_top else "normal",
                color="#064E3B" if is_top else "#111827",
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor="#D1FAE5" if is_top else "white",
                    edgecolor="#059669" if is_top else "#9CA3AF",
                    alpha=0.92, lw=0.9
                ),
                arrowprops=dict(arrowstyle="-", lw=0.8, color="#4B5563"),
                zorder=9,
            )

        # パネル別の解説矢印
        if gen == 1:
            # 親A (7.1, 2.4) と 親B (2.5, 7.8) から 子2=(7.1, 7.8) への交叉ジャンプ矢印
            ax.scatter([7.1, 2.5], [2.4, 7.8], s=65, facecolor="none", edgecolor="#7C3AED", lw=1.8, ls="--", zorder=6)
            ax.annotate("", xy=(7.1, 7.8), xytext=(7.1, 2.4),
                        arrowprops=dict(arrowstyle="->,head_width=0.28", lw=2.0, ls="--", color="#7C3AED"), zorder=6)
            ax.annotate("", xy=(7.1, 7.8), xytext=(2.5, 7.8),
                        arrowprops=dict(arrowstyle="->,head_width=0.28", lw=2.0, ls="--", color="#7C3AED"), zorder=6)
            ax.text(5.15, 5.15, "親Aの塩味(7.1) × 親Bの辛さ(7.8)\n→ 交叉で一気に山を跳ぶ！",
                    ha="center", va="center", fontsize=8.3, fontweight="bold", color="#5B21B6",
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="#F5F3FF", edgecolor="#A78BFA", lw=1.1), zorder=10)

        elif gen == 3:
            # 第2世代で生まれて淘汰された低得点子 (3.3, 3.9)=77.4点 と (2.2, 7.5)=68.1点
            ax.scatter([3.3, 2.2], [3.9, 7.5], marker="x", s=95, color="#DC2626", lw=2.2, zorder=7)
            ax.text(3.45, 4.55, "前世代の失敗子\n(77.4点・68.1点)\n→ 選択で淘汰!", ha="left", va="center", fontsize=7.9, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.9), zorder=10)

        elif gen == 12:
            # 山登り法の軌跡（局所解 (2,2) へ吸い込まれて停止）＋ 突然変異による脱出矢印
            hx = [p[0] for p in hc_xy_path]
            hy = [p[1] for p in hc_xy_path]
            ax.plot(hx, hy, color="#2563EB", lw=2.0, ls="-.", marker="s", markersize=4, zorder=6)
            ax.text(3.85, 2.55, "山登り法(微小変更のみ)\nは局所解(2,2)で停止", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1D4ED8",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9), zorder=10)
            # 突然変異で局所解の裾野から抜け出す概念矢印
            ax.annotate(
                "突然変異の大きな変化でも\n谷を越えて脱出可能",
                xy=(6.3, 6.3), xytext=(2.4, 4.3),
                fontsize=7.9, fontweight="bold", color="#7C3AED", ha="center",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.9),
                arrowprops=dict(arrowstyle="->,head_width=0.25", connectionstyle="arc3,rad=-0.22", lw=1.8, ls=":", color="#7C3AED"),
                zorder=10,
            )

        ax.set_title(ptitle, fontsize=10.8, fontweight="bold", pad=7, color="#111827")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.grid(True, linestyle=":", alpha=0.35, color="#4B5563")

    for ax in axes[1, :]:
        ax.set_xlabel("塩味パラメータ x （0: 薄味 〜 10: 強塩味）", fontsize=10.2, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("辛さパラメータ y （0: 甘口 〜 10: 激辛）", fontsize=10.2, fontweight="bold")

    cbar_ax = fig.add_axes([0.91, 0.14, 0.022, 0.70])
    cbar = fig.colorbar(cf_ref, cax=cbar_ax)
    cbar.set_label("味付け点 S(x, y)  [満点 25.0点]", fontsize=10.2, fontweight="bold")

    save_both_formats(fig, out_dir, "fig3_landscape_generations")


# =============================================================================
# 9. 図4: 世代ごとの最高点・平均点の推移 ＋ 全個体分布 & アブレーション比較
# =============================================================================
def plot_fig4_fitness_history(
    out_dir: Path,
    records: List[GenerationRecord],
    hc_scores: List[float],
    no_mut_scores: List[float],
) -> None:
    gens = [r.gen for r in records]
    max_pts = [r.max_score for r in records]
    avg_pts = [r.avg_score for r in records]

    fig, ax = plt.subplots(figsize=(12.8, 6.9))

    # 本文で手計算追跡する第0〜第3世代区間をハイライト
    ax.axvspan(-0.3, 3.3, color="#FEF3C7", alpha=0.42, zorder=0, label="本文の表で手計算追跡する区間（第0〜第3世代）")

    # 理論満点 100点 & 局所解の理論上限 91点 (献立満点75 + 局所解山頂16)
    ax.axhline(100.0, color="#DC2626", ls=":", lw=1.5, zorder=1, label="大域最適解（理論満点: 100.0点）")
    ax.axhline(91.0, color="#6B7280", ls="--", lw=1.2, alpha=0.75, zorder=1, label="局所解の山の上限（献立満点75＋定番味16＝91.0点）")

    # 各世代の全6個体を半透明ドットでプロット
    for r in records:
        ys = [br.total for _, br in r.ranked]
        xs = [r.gen + (i - 2.5) * 0.035 for i in range(len(ys))]
        ax.scatter(xs, ys, s=36, facecolor="#FCA5A5", edgecolor="#991B1B", alpha=0.65, lw=0.7, zorder=3)
    ax.scatter([], [], s=36, facecolor="#FCA5A5", edgecolor="#991B1B", alpha=0.75, label="GA 各世代の全6個体の得点")

    # 比較線1: 突然変異なし GA
    ax.plot(gens, no_mut_scores, color="#7C3AED", ls="--", lw=2.0, marker="^", markersize=5.5, alpha=0.85, zorder=4,
            label=f"比較: 突然変異なし GA 最高点（{no_mut_scores[-1]:.1f}点で頭打ち）")

    # 比較線2: 1個体・山登り法
    ax.plot(gens, hc_scores, color="#0284C7", ls="-.", lw=2.0, marker="d", markersize=5.5, alpha=0.90, zorder=4,
            label=f"比較: 1個体・山登り法（局所解に捕まり {hc_scores[-1]:.1f}点で停滞）")

    # 本実験 GA 平均点 & 最高点
    ax.plot(gens, avg_pts, color="#1D4ED8", ls="-", lw=2.5, marker="s", markersize=6.5, zorder=5,
            label="本実験 GA 集団平均点（6個体平均）")
    ax.plot(gens, max_pts, color="#DC2626", ls="-", lw=3.0, marker="o", markersize=7.5, zorder=6,
            label="本実験 GA 最高点（エリート保存あり）")

    # 主要ポイントの数値ラベル
    for g in [0, 1, 2, 3, 5, 12]:
        ax.text(g, max_pts[g] + 1.05, f"{max_pts[g]:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#991B1B", zorder=7)

    # ストーリー注釈吹き出し
    ax.annotate(
        "第1世代: 交叉で谷を越え\n最高点 79.1 → 91.6点へ跳躍!",
        xy=(1, 91.6), xytext=(-0.25, 97.4),
        fontsize=8.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.0),
        arrowprops=dict(arrowstyle="->", lw=1.3, color="#DC2626"), zorder=8
    )

    ax.annotate(
        "第2世代: 両親より低い子(68.1点・77.4点)\nが生じ平均は 83.9→81.2点へ一時低下\n(最高点はエリート保存で上昇維持!)",
        xy=(2, 81.2), xytext=(2.55, 71.8),
        fontsize=8.4, fontweight="bold", color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.0),
        arrowprops=dict(arrowstyle="->", lw=1.3, color="#1D4ED8"), zorder=8
    )

    ax.annotate(
        "第3世代: 低得点個体が淘汰され\n平均点 91.1点へ急回復!",
        xy=(3, 91.1), xytext=(3.85, 84.2),
        fontsize=8.4, fontweight="bold", color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.0),
        arrowprops=dict(arrowstyle="->", lw=1.3, color="#1D4ED8"), zorder=8
    )

    ax.annotate(
        "突然変異で「厚焼き玉子」獲得\n＋味付け微調整 → 第12世代 99.9点!",
        xy=(12, 99.9), xytext=(8.35, 96.4),
        fontsize=8.6, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#F87171", lw=1.1),
        arrowprops=dict(arrowstyle="->", lw=1.3, color="#DC2626"), zorder=8
    )

    ax.set_title("図4  世代ごとの適合度（お弁当総合点）の推移と比較実験", fontsize=13.8, fontweight="bold", pad=12, color="#111827")
    ax.set_xlabel("世代数 (Generation)", fontsize=11.0, fontweight="bold")
    ax.set_ylabel("適合度 ＝ 試食審査の総合点（100点満点）", fontsize=11.0, fontweight="bold")
    ax.set_xticks(gens)
    ax.set_xlim(-0.4, 12.5)
    ax.set_ylim(63.0, 104.5)
    ax.grid(True, linestyle=":", alpha=0.45, color="#6B7280")
    ax.legend(loc="lower right", fontsize=8.7, framealpha=0.94, edgecolor="#D1D5DB")

    save_both_formats(fig, out_dir, "fig4_fitness_history")


# =============================================================================
# 10. エントリポイント
# =============================================================================
def main() -> None:

    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="お弁当コンテスト ミニGA シミュレータ & 図表生成")
    parser.add_argument("--seed", type=int, default=39328, help="乱数シード（既定: 39328）")
    parser.add_argument("--pop-size", type=int, default=6, help="集団サイズ（既定: 6）")
    parser.add_argument("--generations", type=int, default=12, help="最大世代数（既定: 12）")
    parser.add_argument("--hc-seed", type=int, default=7, help="比較用山登り法の乱数シード（既定: 7）")
    parser.add_argument("--out-dir", type=Path, default=base_dir / "figs", help="図の出力ディレクトリ")
    parser.add_argument("--tables-out", type=Path, default=base_dir / "tables_output.md", help="数値表の出力パス")
    parser.add_argument("--no-plots", "--tables-only", action="store_true", help="図の生成をスキップし数値計算・検算のみ実行")
    args = parser.parse_args()

    is_default = (args.seed == 39328 and args.pop_size == 6 and args.generations == 12)
    records = run_bento_ga(seed=args.seed, pop_size=args.pop_size, max_gen=args.generations)
    hc_scores, hc_xy_path = run_hill_climbing_baseline(records[0].ranked[0][0], max_gen=args.generations, seed=args.hc_seed, start_score=records[0].ranked[0][1].total)
    no_mut_scores = [r.max_score for r in run_bento_ga(args.seed, args.pop_size, args.generations, mutation=False)]

    md_tables = verify_and_format_tables(records, check_default_story=is_default)
    tables_path = args.tables_out
    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables_path.write_text(md_tables, encoding="utf-8")
    print(md_tables)

    if not args.no_plots:
        figs_dir = args.out_dir
        figs_dir.mkdir(parents=True, exist_ok=True)
        if is_default:
            plot_fig1_ga_flow(figs_dir, records)
            plot_fig2_crossover_mutation(figs_dir)
            plot_fig3_landscape_generations(figs_dir, records, hc_xy_path)
        plot_fig4_fitness_history(figs_dir, records, hc_scores, no_mut_scores)
        print(f"[OK] 日本語フォント適用: {HAS_JP_FONT} ({plt.rcParams['font.family']})")
        print(f"[OK] 図出力先: {figs_dir}")
    print(f"[OK] 数値表出力先: {tables_path}")


if __name__ == "__main__":
    main()
