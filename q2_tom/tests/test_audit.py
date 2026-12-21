import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from audit import WEATHER, benchmark, predict, probe
from counterbalance import reversed_form
from tom_data import ROOT, load_bank


class ShortcutTests(unittest.TestCase):
    def test_uses_option_text_not_position_or_metadata(self):
        items = load_bank()
        for form in [items, reversed_form(items)]:
            self.assertEqual(benchmark(form), dict(correct=40, questions=40,
                                                    perfect_pairs=10, pairs=10))
            self.assertEqual(benchmark(form, cue=False)["correct"], 30)
        with self.assertRaises(ValueError):
            predict("火曜。", {"A": "火曜", "B": "水曜"}, {"A": "水曜", "B": "火曜"})

    def test_cue_crossed_with_recipient_and_original_preserved(self):
        items = load_bank()
        initial = copy.deepcopy(items)
        rain, dry = [probe(items, weather) for weather in ("rain", "dry")]
        self.assertEqual(items, initial)
        for old, wet, clear in zip(items, rain, dry):
            if old["category"] != "A":
                self.assertEqual(old, wet)
                self.assertEqual(old, clear)
                continue
            self.assertEqual(old["questions"], wet["questions"])
            self.assertEqual(old["questions"], clear["questions"])
            self.assertNotIn("なかった", wet["story"])
            self.assertEqual(clear["story"].count("なかった"), 1)
            self.assertEqual(wet["story"].removeprefix(WEATHER["rain"]),
                             clear["story"].removeprefix(WEATHER["dry"]))
            recipient = "梓" if old["variant"] == "false" else old["questions"][1]["text"][0]
            self.assertIn(f"のは{recipient}だけだった", wet["story"])
        for form in [rain, dry]:
            self.assertEqual(benchmark(form), dict(correct=30, questions=40,
                                                    perfect_pairs=0, pairs=10))
            for i in range(0, 20, 2):
                a, b = (item["story"].split("。") for item in form[i:i+2])
                self.assertEqual(len(a), len(b))
                self.assertEqual(sum(x != y for x, y in zip(a, b)), 1)

    def test_stored_results_and_export_through_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            forms = Path(tmp) / "probes"
            output = subprocess.check_output([sys.executable, "-B", str(ROOT / "audit.py"),
                                              "--export", str(forms)], text=True)
            stats = json.loads(output)
            self.assertEqual((stats["correct"], stats["scored"]), (1308, 1344))
            self.assertEqual(stats["votes_claude_deepseek"], {"00": 12, "01": 9, "10": 1, "11": 182})
            self.assertAlmostEqual(stats["kappa"], 0.6807511737)
            self.assertEqual(stats["free_final"], 191)
            self.assertEqual(stats["quick_both_reality_correct_FT"], {"00": 1, "01": 2, "10": 9, "11": 47})
            self.assertEqual(stats["controls_correct_out_of"]["explanation"], [30, 36])
            self.assertEqual(stats["matched_quick_deliberate"]["gpt62-astra"], {"11": 110, "10": 2})
            for weather in WEATHER:
                path = forms / f"{weather}.jsonl"
                self.assertEqual(len(load_bank(path)), 51)
                preview = subprocess.check_output(
                    [sys.executable, "-B", str(ROOT / "run_tom.py"), "--items", str(path),
                     "--results", str(forms / f"{weather}-raw.jsonl"), "--subject", "gpt6-luna",
                     "--condition", "quick", "--limit", "20", "--dry-run"], text=True)
                self.assertEqual(preview.count(WEATHER[weather]), 20)
                self.assertFalse((forms / f"{weather}-raw.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
