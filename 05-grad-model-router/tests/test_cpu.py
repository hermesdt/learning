"""CPU tests for the data generator and the baselines. Standard library only:

    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import baselines  # noqa: E402
import make_data  # noqa: E402


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.records = make_data.generate(400, seed=7)

    def test_shape_matches_router_recipe(self):
        self.assertEqual(len(self.records), 800)
        for rec in self.records:
            self.assertEqual([m["role"] for m in rec["messages"]], ["system", "user", "assistant"])
            self.assertIn(rec["metadata"]["model"], make_data.PRICES)
            self.assertIn(rec["scores"]["resolved"], (0.0, 1.0))
            self.assertEqual(rec["metrics"]["cost_usd"], make_data.PRICES[rec["metadata"]["model"]])

    def test_prompts_unique_and_paired(self):
        groups, _ = baselines.group_records(self.records)
        self.assertEqual(len(groups), 400)
        self.assertTrue(all(set(g["scores"]) == set(make_data.PRICES) for g in groups))
        self.assertEqual(len({r["id"] for r in self.records}), 800)

    def test_deterministic(self):
        self.assertEqual(self.records, make_data.generate(400, seed=7))
        self.assertNotEqual(self.records, make_data.generate(400, seed=8))

    def test_difficulty_not_in_prompt_text(self):
        for rec in self.records:
            text = json.dumps(baselines.prompt_messages(rec)).lower()
            for word in ("easy", "medium", "hard", "difficulty"):
                self.assertNotIn(word, text)

    def test_success_rates_follow_rule(self):
        groups, _ = baselines.group_records(self.records)
        for level, probs in make_data.SUCCESS.items():
            sub = [g for g in groups if g["difficulty"] == level]
            self.assertGreater(len(sub), 50)
            for model, p in probs.items():
                rate = sum(g["scores"][model] for g in sub) / len(sub)
                self.assertAlmostEqual(rate, p, delta=0.12, msg=f"{level}/{model}")


class BaselineTests(unittest.TestCase):
    def rec(self, user, model, score, cost, difficulty=None, **extra):
        meta = {"model": model}
        if difficulty:
            meta["difficulty"] = difficulty
        return {
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": "x"}],
            "metadata": meta, "scores": {"resolved": score}, "metrics": {"cost_usd": cost}, **extra,
        }

    def test_hand_computed_baselines(self):
        recs = [
            self.rec("a", "cheap", 1.0, 1.0), self.rec("a", "strong", 1.0, 4.0),
            self.rec("b", "cheap", 0.0, 1.0), self.rec("b", "strong", 1.0, 4.0),
        ]
        groups, costs = baselines.group_records(recs)
        self.assertEqual(costs, {"cheap": 1.0, "strong": 4.0})
        rows = {name: (q, c) for name, q, c in baselines.baseline_rows(groups, costs, "strong")}
        self.assertEqual(rows["always cheap"], (0.5, 1.0))
        self.assertEqual(rows["always strong"], (1.0, 4.0))
        self.assertEqual(rows["oracle (upper bound)"], (1.0, 2.5))  # a->cheap, b->strong

    def test_group_id_and_bad_records(self):
        recs = [
            self.rec("p1", "cheap", 1.0, 1.0, group_id="g"), self.rec("p2 reworded", "strong", 0.0, 2.0, group_id="g"),
            self.rec("c", "cheap", 7.0, 1.0),  # out of [0, 1]: skipped
            self.rec("d", "cheap", "1", 1.0),  # string score: skipped
            self.rec("e", "cheap", True, 1.0),  # boolean counts as 1
            {"messages": [{"role": "assistant", "content": "no prompt"}], "metadata": {"model": "cheap"}, "scores": {"resolved": 1}},
            {"messages": [{"role": "user", "content": "no model"}], "scores": {"resolved": 1}},
            {"messages": [{"role": "user", "content": "<script>alert(1)</script>'; DROP TABLE x;--"}],
             "metadata": {"model": "cheap"}, "scores": {"resolved": 0}},
        ]
        groups, _ = baselines.group_records(recs)
        by_ids = sorted(len(g["scores"]) for g in groups)
        self.assertEqual(by_ids, [1, 1, 2])  # group g has both models; "e" and the script prompt alone

    def test_hidden_rule_on_generated_data(self):
        groups, costs = baselines.group_records(make_data.generate(400, seed=1))
        rows = {name: (q, c) for name, q, c in baselines.baseline_rows(groups, costs, make_data.STRONG)}
        cheap_q, cheap_c = rows[f"always {make_data.CHEAP}"]
        strong_q, strong_c = rows[f"always {make_data.STRONG}"]
        rule_q, rule_c = rows["hidden rule (hard->strong)"]
        self.assertLess(cheap_q, rule_q)
        self.assertLess(rule_c, 0.5 * strong_c)  # the rule saves well over 30%
        self.assertLessEqual(rows["oracle (upper bound)"][1], strong_c)

    def test_compare_on_fake_examples(self):
        data = make_data.generate(120, seed=3)
        groups, _ = baselines.group_records(data)
        examples = []
        for g in groups:  # a perfect router: follow the hidden rule
            pick = make_data.STRONG if g["difficulty"] == "hard" else make_data.CHEAP
            examples.append({"fold": "report", "record_id": g["ids"][0],
                             "router": {"scores": g["scores"], "pick": pick}})
        with tempfile.TemporaryDirectory() as tmp:
            d, e = Path(tmp, "d.jsonl"), Path(tmp, "e.json")
            d.write_text("\n".join(json.dumps(r) for r in data), encoding="utf-8")
            e.write_text(json.dumps(examples + [{"fold": "selection", "router": {}}]), encoding="utf-8")
            args = SimpleNamespace(examples=e, data=d, rubric="resolved", fallback=None,
                                   max_quality_drop=0.2, min_savings=0.30)
            buf = io.StringIO()
            with redirect_stdout(buf):
                baselines.cmd_compare(args)
        out = buf.getvalue()
        self.assertIn("report fold: 120 prompts", out)
        self.assertIn("trained router", out)
        self.assertIn("[x] beats always-cheap on quality", out)
        self.assertIn("[x] cost savings vs fallback >= 30%", out)

    def test_fold_size_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "d.jsonl")
            p.write_text("\n".join(json.dumps(r) for r in make_data.generate(48, seed=0)), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                baselines.cmd_data(SimpleNamespace(path=p, rubric="resolved", fallback=None, eval_fraction=0.15))
        self.assertIn("WARNING", buf.getvalue())
        self.assertIn(">= 400 prompts", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
