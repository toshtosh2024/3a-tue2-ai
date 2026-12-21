"""第3問の数値と比較条件を再検算する。リポジトリ直下で python -m unittest q3_ec.test_bento_ga"""

import unittest
from pathlib import Path
from unittest.mock import patch

from q3_ec import bento_ga as ga


class BentoTest(unittest.TestCase):
    def test_short_run_table(self):
        records = ga.run_bento_ga(seed=42, pop_size=4, max_gen=2)
        table = ga.verify_and_format_tables(records, check_default_story=False)
        self.assertIn("第0世代〜第2世代", table)
        self.assertIn("4個体平均", table)
        self.assertNotIn("seed 39328", table)

    def test_exact_maximum_and_rounding(self):
        self.assertEqual(ga.exact_optimum(), (100.0, 37))
        self.assertEqual(ga.evaluate_bento((1, 0, 0, 8.0, 8.0)).total, 100.0)
        # 24.95は四捨五入で満点、そこから0.1だけ外に出ると満点でない。
        self.assertEqual(ga.seasoning_score_exact(8.3, 8.1)[2], 25.0)
        self.assertEqual(ga.seasoning_score_exact(8.4, 8.1)[2], 24.9)

    def test_illustrated_lineage(self):
        records = ga.run_bento_ga()
        jump = records[0].transitions_to_next[1]
        self.assertEqual((jump.parent1_rank, jump.parent2_rank), (3, 4))
        self.assertEqual(jump.child, jump.pre_mutation)
        self.assertEqual(jump.child_breakdown.total, 91.6)
        loser = records[1].transitions_to_next[2]
        self.assertLess(loser.child_breakdown.total, min(loser.parent1_score, loser.parent2_score))
        parents = [
            parent for t in records[2].transitions_to_next if not t.is_elite
            for parent in (t.parent1, t.parent2)
        ]
        self.assertEqual(parents.count(loser.child), 2)
        fifth = records[4].transitions_to_next[4]
        self.assertEqual((fifth.pre_mutation[2], fifth.child[2], fifth.child_breakdown.total), (3, 0, 99.4))

    def test_without_mutation_remains_in_initial_cartesian_product(self):
        records = ga.run_bento_ga(mutation=False)
        initial = [x for x, _ in records[0].ranked]
        self.assertEqual(ga.crossover_bound(initial), (36, 91.6))
        self.assertEqual(records[-1].max_score, 91.6)
        for record in records:
            for s, m, v, x, y in (ind for ind, _ in record.ranked):
                self.assertIn((s, x), {(i[0], i[3]) for i in initial})
                self.assertIn((m, v, y), {(i[1], i[2], i[4]) for i in initial})

    def test_evaluation_budget(self):
        for options in ({}, {"mutation": False}, {"recombine": False}):
            with self.subTest(options=options), patch.object(ga, "evaluate_bento", wraps=ga.evaluate_bento) as score:
                records = ga.run_bento_ga(2, **options)
                self.assertEqual(score.call_count, 6 + 12 * 5)
                self.assertTrue(all(a.max_score <= b.max_score for a, b in zip(records, records[1:])))
        with patch.object(ga, "evaluate_bento", wraps=ga.evaluate_bento) as score:
            ga.paired_trial(2)
            # 3 GA runs include initialization. Hill climbing and random reuse the first 6 scores.
            self.assertEqual(score.call_count, 3 * 66 + 2 * 60)

    def test_comparison_reproduces_report_tables(self):
        here = Path(__file__).resolve().parent
        report = here.parent / "report" / "sections" / "20_q3.md"
        results = ga.comparison_table().split("\n\n")
        for path in (here / "tables_output.md", here / "analogy.md", report):
            with self.subTest(path=path):
                text = path.read_text(encoding="utf-8")
                for table in results[1:]:
                    self.assertIn(table, text)


if __name__ == "__main__":
    unittest.main()
