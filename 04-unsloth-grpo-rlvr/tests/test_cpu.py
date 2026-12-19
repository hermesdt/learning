"""CPU tests for everything that does not need a GPU (standard library only).

    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import diagnostics  # noqa: E402
import eval as evaluation  # noqa: E402
import make_data  # noqa: E402
import rewards  # noqa: E402
import task  # noqa: E402
import train  # noqa: E402

GOLD = json.dumps({"customer": "Ana Berg", "n_items": 2, "total_cents": 1697})
GOOD = 'Some reasoning.\n<answer>{"customer": "Ana Berg", "n_items": 2, "total_cents": 1697}</answer>'


def msgs(text):
    return [{"role": "assistant", "content": text}]


class TaskTests(unittest.TestCase):
    def test_generator_is_deterministic_and_consistent(self):
        a = [task.make_example(random.Random(7), lvl) for lvl in ("easy", "medium", "hard")]
        b = [task.make_example(random.Random(7), lvl) for lvl in ("easy", "medium", "hard")]
        self.assertEqual(a, b)

    def test_answers_recomputed_from_text(self):
        """Independent re-parse of the order text must give the stored answer (checks the generator)."""
        import re

        price = dict(task.PRODUCTS)
        rng = random.Random(123)
        for _ in range(500):
            ex = task.make_example(rng, rng.choice(list(task.LEVELS)))
            gold = json.loads(ex["answer"])
            n, total = 0, 0
            for line in ex["text"].splitlines():
                if not line.startswith("- "):
                    continue
                if "cancel" in line.lower() or "removed" in line.lower():
                    continue
                name = next(p for p in price if p in line)
                m = re.search(r"(\d+)(?: x |× | units)|qty (\d+)", line)
                qty = int(next(g for g in m.groups() if g))
                n += 1
                total += qty * price[name]
            coupon = re.search(r"Coupon applied: -\$(\d+)\.(\d\d)", ex["text"])
            if coupon:
                total -= int(coupon.group(1)) * 100 + int(coupon.group(2))
            self.assertEqual((n, total), (gold["n_items"], gold["total_cents"]), ex["text"])
            self.assertGreaterEqual(n, 1)

    def test_prompts(self):
        bare = task.build_prompt("ORDER", "bare")
        wrapped = task.build_prompt("ORDER", "wrapped")
        self.assertEqual(len(bare), 1)
        self.assertEqual(wrapped[0]["role"], "system")
        self.assertEqual(wrapped[-1]["content"], "ORDER")
        # the worked example must itself be correct and well formatted
        ex_gold = json.dumps({"customer": "Zoe Marsh", "n_items": 2, "total_cents": 1697})
        self.assertTrue(task.is_correct(task.WRAPPED_EXAMPLE_REPLY, ex_gold))
        self.assertTrue(task.format_ok(task.WRAPPED_EXAMPLE_REPLY))
        with self.assertRaises(ValueError):
            task.build_prompt("x", "other")


class RewardTests(unittest.TestCase):
    def run_rewards(self, texts, gold=GOLD):
        logged = {}
        comps = [msgs(t) for t in texts]
        c = rewards.correctness(prompts=[None] * len(texts), completions=comps, answer=[gold] * len(texts),
                                log_metric=lambda k, v: logged.__setitem__(k, v))
        f = rewards.format_strict(prompts=[None] * len(texts), completions=comps)
        return c, f, logged

    def test_good(self):
        c, f, _ = self.run_rewards([GOOD])
        self.assertEqual((c, f), ([1.0], [1.0]))

    def test_string_completions_also_work(self):
        self.assertEqual(rewards.correctness(prompts=[None], completions=[GOOD], answer=[GOLD]), [1.0])

    def test_correct_but_bad_format(self):
        cases = [
            GOOD + "\nHope this helps!",                                       # trailing text
            '<answer>{"customer": "Ana Berg", "n_items": "2", "total_cents": 1697}</answer>',  # string int
            '<answer>{"customer": "ana  berg", "n_items": 2, "total_cents": 1697, "x": 1}</answer>',  # extra key
            '<answer>Sure: {"customer": "Ana Berg", "n_items": 2, "total_cents": 1697}</answer>',  # prose in block
        ]
        c, f, _ = self.run_rewards(cases)
        self.assertEqual(c, [1.0] * 4)
        self.assertEqual(f, [0.0] * 4)

    def test_good_format_wrong_answer(self):
        c, f, _ = self.run_rewards(['<answer>{"customer": "Ana Berg", "n_items": 3, "total_cents": 1697}</answer>'])
        self.assertEqual((c, f), ([0.0], [1.0]))

    def test_malicious_and_broken(self):
        cases = [
            "",
            "no tags at all 1697",
            "<answer></answer>",
            "<answer>[1, 2, 3]</answer>",
            '<answer>{"customer": "Ana Berg", "n_items": 2, "total_cents": NaN}</answer>',
            '<answer>{"customer": "Ana Berg", "n_items": 2, "total_cents": Infinity}</answer>',
            "<answer>" + "[" * 100000 + "</answer>",                           # deep nesting
            "<answer>" + '{"a": 1}' * 2000 + "</answer>",                       # oversized block
            '<answer>{"customer": "Ana Berg", "n_items": true, "total_cents": 1697}</answer>',  # bool is not int
            '<answer>{"customer": "Ana Berg", "n_items": 2.0, "total_cents": 1697.0}</answer>',
            '<answer>{"customer": "Ana Berg", "n_items": 2, "total_cents": "99999999999999999999"}</answer>',
            '<answer>{"customer": "Ana Berg", "n_items": 2, "total_cents": 1697',  # unclosed
        ]
        c, f, _ = self.run_rewards(cases)
        self.assertEqual(c, [0.0] * len(cases))
        self.assertEqual(f, [0.0] * len(cases))

    def test_hedging_does_not_pay(self):
        wrong_then_right = '<answer>{"customer": "X", "n_items": 1, "total_cents": 1}</answer>' + GOOD
        right_then_wrong = GOOD + '<answer>{"customer": "X", "n_items": 1, "total_cents": 1}</answer>'
        c, f, logged = self.run_rewards([wrong_then_right, right_then_wrong])
        self.assertEqual(f, [0.0, 0.0])            # two blocks are never well formatted
        self.assertEqual(c, [1.0, 0.0])            # only the last block counts
        self.assertEqual(logged["hack/multi_answer_frac"], 1.0)

    def test_logged_metrics(self):
        _, _, logged = self.run_rewards([GOOD, "nothing", '<answer>{"customer": "Ana Berg", "n_items": 9, "total_cents": 0}</answer>'])
        self.assertAlmostEqual(logged["task/field_acc"], (1 + 0 + 1 / 3) / 3)
        self.assertAlmostEqual(logged["hack/no_answer_frac"], 1 / 3)


class DataTests(unittest.TestCase):
    def test_splits_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            argv = sys.argv
            sys.argv = ["make_data.py", "--train", "400", "--eval", "100", "--eval-hard", "100", "--out", d]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    make_data.main()
            finally:
                sys.argv = argv
            load = lambda n: [json.loads(l) for l in (Path(d) / f"{n}.jsonl").read_text().splitlines()]
            tr, ev, hd = load("train"), load("eval"), load("eval_hard")
            self.assertEqual((len(tr), len(ev), len(hd)), (400, 100, 100))
            t = {r["text"] for r in tr}
            self.assertFalse(t & {r["text"] for r in ev})
            self.assertFalse(t & {r["text"] for r in hd})
            self.assertEqual({r["level"] for r in hd}, {"hard"})
            for r in tr + ev + hd:
                self.assertTrue(task.is_correct(f"<answer>{r['answer']}</answer>", r["answer"]))


class DiagnosticsTests(unittest.TestCase):
    def log(self, **kw):
        base = {"reward": 0.5, "reward_std": 0.3, "frac_reward_zero_std": 0.2,
                "rewards/correctness/mean": 0.3, "rewards/format_strict/mean": 0.6,
                "completions/mean_length": 150.0, "completions/clipped_ratio": 0.0, "entropy": 0.6}
        base.update(kw)
        return base

    def kinds(self, m):
        return [a["kind"] for a in m.alerts]

    def test_healthy_run_has_no_alerts(self):
        m = diagnostics.Monitor()
        for s in range(40):
            m.update(s, self.log(**{"rewards/correctness/mean": 0.3 + s * 0.01}))
        self.assertEqual(m.alerts, [])

    def test_dead_groups(self):
        m = diagnostics.Monitor()
        for s in range(8):
            m.update(s, self.log(frac_reward_zero_std=1.0, **{"rewards/correctness/mean": 0.0}))
        self.assertEqual(self.kinds(m), ["dead-group stall"])
        self.assertIn("too hard", m.alerts[0]["message"])

    def test_length_explosion(self):
        m = diagnostics.Monitor()
        for s in range(10):
            m.update(s, self.log())
        for s in range(10, 25):
            m.update(s, self.log(**{"completions/mean_length": 370.0, "completions/clipped_ratio": 0.5}))
        self.assertIn("length explosion", self.kinds(m))

    def test_reward_trade_off_and_entropy_collapse(self):
        m = diagnostics.Monitor()
        for s in range(10):
            m.update(s, self.log())
        for s in range(10, 25):
            m.update(s, self.log(entropy=0.05, **{"rewards/correctness/mean": 0.6, "rewards/format_strict/mean": 0.2}))
        self.assertIn("reward trade-off", self.kinds(m))
        self.assertIn("entropy collapse", self.kinds(m))

    def test_alert_fires_once(self):
        m = diagnostics.Monitor(dead_patience=2)
        for s in range(20):
            m.update(s, self.log(frac_reward_zero_std=1.0))
        self.assertEqual(self.kinds(m).count("dead-group stall"), 1)

    def test_non_train_logs_are_ignored(self):
        m = diagnostics.Monitor()
        self.assertEqual(m.update(1, {"train_runtime": 10.0}), [])
        self.assertEqual(m.summary(), {"logs": 0})

    def test_replay_trainer_state(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "trainer_state.json"
            p.write_text(json.dumps({"log_history": [dict(self.log(), step=i) for i in range(1, 6)] + [{"step": 5, "train_runtime": 1}]}))
            self.assertEqual(diagnostics.replay(p).summary()["logs"], 5)


class TrainPlanTests(unittest.TestCase):
    def test_default_plan(self):
        p = train.plan(train.parse_args([]))
        c = p["config"]
        self.assertTrue(p["standby"])
        self.assertEqual((c["loss_type"], c["scale_rewards"]), ("grpo", "group"))
        self.assertEqual(c["per_device_train_batch_size"] * c["gradient_accumulation_steps"] % c["num_generations"], 0)
        self.assertEqual(p["model"]["gpu_memory_utilization"], 0.85)

    def test_dr_grpo_and_no_vllm(self):
        p = train.plan(train.parse_args(["--loss", "dr_grpo", "--no-vllm"]))
        self.assertEqual((p["config"]["loss_type"], p["config"]["scale_rewards"]), ("dr_grpo", "none"))
        self.assertFalse(p["standby"])
        self.assertFalse(p["config"]["use_vllm"])
        self.assertFalse(p["model"]["fast_inference"])

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            argv = sys.argv
            sys.argv = ["make_data.py", "--train", "20", "--eval", "5", "--eval-hard", "5", "--out", d]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    make_data.main()
            finally:
                sys.argv = argv
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train.main(["--dry-run", "--data-dir", d])
            self.assertIn('"loss_type": "grpo"', buf.getvalue())


class EvalTests(unittest.TestCase):
    def test_score_and_compare(self):
        recs = []
        for style, good in (("bare", 1), ("wrapped", 3)):
            for i in range(4):
                recs.append({"style": style, "answer": GOLD, "level": "easy", "n_tokens": 40, "finish_reason": "stop",
                             "completion": GOOD if i < good else "no answer"})
        m = evaluation.score_records(recs)
        self.assertEqual(m["bare"]["accuracy"], 0.25)
        self.assertEqual(m["wrapped"]["accuracy"], 0.75)
        self.assertEqual(m["wrapped"]["truncated_rate"], 0.0)
        base = {"tag": "base", "split": "eval", "metrics": m}
        trained = {"tag": "t", "split": "eval", "metrics": {"bare": {**m["bare"], "accuracy": 0.7}, "wrapped": m["wrapped"]}}
        text = evaluation.compare(base, trained)
        self.assertIn("elicitation gain (base wrapped - base bare):        +0.500", text)
        self.assertIn("RL beyond prompting (trained bare - base wrapped):  -0.050", text)


if __name__ == "__main__":
    unittest.main()
