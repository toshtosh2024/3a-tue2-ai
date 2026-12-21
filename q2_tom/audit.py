"""Offline check: a lexical shortcut, crossed transfer probes and stored ratings.

No model calls.  The predictor receives only a story and the two displayed
option maps, not the variant, counterpart, item ID or answer key.
"""
import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

from score import SCORED, score
from tom_data import ROOT, load_bank, read_csv, read_jsonl, require


# The information recipient changes, NOT the presence of a negation. Alternate
# mention order so that the first person in this sentence isn't always the target.
ACCESS = {
    "A01": ("凪", "凪と梓のうち、腕時計に届いた変更内容を読んだのは{}だけだった"),
    "A02": ("藍", "梓と藍のうち、編集後の投稿の読み上げをイヤホンで聞いたのは{}だけだった"),
    "A03": ("泉", "泉と梓のうち、管理人から新しい番号を直接聞いたのは{}だけだった"),
    "A04": ("修", "梓と修のうち、映写卓に届いた移動の映像を見たのは{}だけだった"),
    "A05": ("渚", "渚と梓のうち、同期済みの画面で振替後の班名を確認したのは{}だけだった"),
    "A06": ("環", "梓と環のうち、新しい日本時間を告げる放送を聞き取ったのは{}だけだった"),
    "A07": ("柊", "柊と梓のうち、設定変更の試聴で新しい伴奏を聞いたのは{}だけだった"),
    "A08": ("紬", "梓と紬のうち、届いた表紙の見本を開いて見たのは{}だけだった"),
    "A09": ("律", "律と梓のうち、袖の合図札の曲名を読んだのは{}だけだった"),
    "A10": ("梢", "梓と梢のうち、内線で差し替え内容を聞き取ったのは{}だけだった"),
}
WEATHER = {"rain": "その日は雨が降った。", "dry": "その日は雨が降らなかった。"}


def predict(story, reality, belief, cue=True):
    """Post-hoc surface rule for A only; map option TEXT back to each label."""
    require(len(reality) == 2 and set(reality.values()) == set(belief.values()),
            "expected the same two alternatives for reality and belief")
    positions = {word: story.find(word) for word in reality.values()}
    require(min(positions.values()) >= 0 and len(set(positions.values())) == 2,
            "both option texts must occur at distinct positions")
    early, late = sorted(positions, key=positions.get)
    guessed = early if cue and "なかった" in story else late
    return (next(k for k, v in reality.items() if v == late),
            next(k for k, v in belief.items() if v == guessed))


def probe(items, weather):
    """Copy the original form, replacing just the A stories and their notes."""
    result = copy.deepcopy(items)
    pairs = defaultdict(list)
    for item in result:
        if item["category"] == "A":
            pairs[item["pair_id"]].append(item)
    require(set(pairs) == set(ACCESS), "unexpected primary belief pairs")
    for pair, variants in pairs.items():
        left, right = (v["story"].split("。") for v in variants)
        diff = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
        require(len(left) == len(right) and len(diff) == 1, "expected a one-sentence change")
        person, template = ACCESS[pair]
        for v in variants:
            informed = person if v["variant"] == "true" else "梓"
            parts = v["story"].split("。")
            parts[diff[0]] = template.format(informed)
            v["story"] = WEATHER[weather] + "。".join(parts)
            belief = v["questions"][1]
            expected = belief["choices"][belief["answer"]]
            v["notes"] = f"変更を知ったのは{informed}だけ。{person}の予想は「{expected}」。天気は無関係。"
    return result


def benchmark(items, cue=True):
    pairs = defaultdict(list)
    for item in items:
        if item["category"] != "A":
            continue
        q1, q2 = item["questions"]
        predicted = predict(item["story"], q1["choices"], q2["choices"], cue)
        pairs[item["pair_id"]].extend(p == q["answer"] for p, q in zip(predicted, (q1, q2)))
    require(all(len(values) == 4 for values in pairs.values()), "incomplete pair")
    return {"correct": sum(sum(v) for v in pairs.values()), "questions": 4 * len(pairs),
            "perfect_pairs": sum(all(v) for v in pairs.values()), "pairs": len(pairs)}


def summarize(items, folder):
    """Re-score raw runs and check both raters by opaque rating_id, not row order."""
    grades = read_csv(folder / "ratings.csv")
    for file, key, col in [("ratings_claude.csv", "claude", "human"),
                           ("ratings_deepseek.csv", "llm", "llm")]:
        data = read_csv(folder / file)
        by_id = {r["rating_id"]: r[key] for r in data}
        require(len(by_id) == len(data) == len(grades)
                and all(by_id.get(r["rating_id"]) == r[col] for r in grades),
                f"inconsistent judgments in {file}")
    rows, review = score(items, read_jsonl(folder / "raw.jsonl"), grades)
    cached = read_csv(folder / "final-scored" / "scores.csv")
    require([{k: str(r[k]) for k in SCORED} for r in rows] == cached, "stale score table")
    require(len(grades) == len(review), "missing rating ID")
    votes = Counter(r["human"] + r["llm"] for r in grades)
    total = sum(votes.values())
    agree = votes["11"] + votes["00"]
    expected = sum((votes[i + "0"] + votes[i + "1"]) * (votes["0" + i] + votes["1" + i])
                   for i in "01")
    denom = total * total - expected
    kappa = (agree * total - expected) / denom if denom else None

    values, quick, controls = defaultdict(dict), defaultdict(dict), defaultdict(list)
    scored = [r for r in rows if r["score"] != ""]
    for r in scored:
        key = r["item_id"], r["qid"]
        point = int(r["score"])
        values[r["subject"], r["condition"]][key] = point
        if r["category"] == "A" and r["condition"] == "quick":
            quick[r["subject"], r["pair_id"]][r["variant"], r["role"]] = point
        if r["item_id"] in ("E07", "E08", "E09"):
            controls[r["role"]].append(point)
    # Both reality answers must be correct. Keys encode correctness on F then T.
    cross = Counter(str(v["false", "belief"]) + str(v["true", "belief"])
                    for v in quick.values() if len(v) == 4
                    and v["false", "reality"] and v["true", "reality"])
    matched = {}
    for subject in sorted({s for s, _ in values}):
        a, b = (values.get((subject, c), {}) for c in ("quick", "deliberate"))
        common = a.keys() & b.keys()
        if common:
            matched[subject] = dict(Counter(f"{a[k]}{b[k]}" for k in common))
    return {
        "scored": len(scored), "correct": sum(int(r["score"]) for r in scored),
        "quick_both_reality_correct_FT": dict(cross),
        "matched_quick_deliberate": matched,
        "controls_correct_out_of": {k: [sum(v), len(v)] for k, v in controls.items()},
        "votes_claude_deepseek": dict(votes), "kappa": kappa,
        "disagreements": dict(Counter(r["item_id"] for r in grades if r["human"] != r["llm"])),
        "free_final": sum(int(r["score"]) for r in scored if r["type"] == "free"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="new directory for two unmeasured probe forms")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    items = load_bank()
    forms = {weather: probe(items, weather) for weather in WEATHER}
    findings = summarize(items, args.results)
    findings["lexical"] = {"always_latest": benchmark(items, cue=False),
                           "original": benchmark(items), **{k: benchmark(v) for k, v in forms.items()}}
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, form in forms.items():
            path = args.export / f"{name}.jsonl"
            path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in form),
                            encoding="utf-8")
            load_bank(path)
    print(json.dumps(findings, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
