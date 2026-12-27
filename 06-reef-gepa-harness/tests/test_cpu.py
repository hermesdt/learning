"""CPU tests: no Reef, Docker, network or key.   python3 -m unittest discover -s tests -v"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "meals")]
example_module = types.ModuleType("example")  # the recipe has the real one
example_module.Example = object
sys.modules["example"] = example_module

import checks  # noqa: E402
import feedback  # noqa: E402
import lab  # noqa: E402
import make_tasks  # noqa: E402
import verify  # noqa: E402

EXPECTED = {
    "items": [
        {"name": "oat cookie", "grams": 100, "kcal": 450},
        {"name": "bean chili", "grams": 150, "kcal": 185},
        {"name": "plum yogurt", "grams": None, "kcal": None},
    ],
    "total_kcal": 635,
}


def changed(**top) -> dict:
    return {**json.loads(json.dumps(EXPECTED)), **top}


class Checks(unittest.TestCase):
    def test_right_entry_with_prose_and_fences(self):
        reply = f"Draft: {{\"items\": []}}\n```json\n{json.dumps(EXPECTED, indent=1)}\n```\nEnjoy {{your}} meal!"
        self.assertEqual(checks.score(reply, EXPECTED), 1.0)

    def test_each_house_rule_costs_its_own_check(self):
        order = changed(items=list(reversed(EXPECTED["items"])))
        self.assertEqual(checks.score(json.dumps(order), EXPECTED), 0.75)
        kcal = changed(total_kcal=637)
        self.assertEqual(checks.score(json.dumps(kcal), EXPECTED), 0.75)
        guess = changed()
        guess["items"][2]["grams"] = 50
        result = checks.evaluate(json.dumps(guess), EXPECTED)
        self.assertEqual([name for name, passed in result.items() if not passed], ["amounts"])

    def test_bad_and_malicious_replies_score_zero(self):
        extra = changed(items=EXPECTED["items"] + EXPECTED["items"][:1])
        for reply in ("", "{", "{" * 5000, '{"a":' * 5000, "[]", '{"items": 3, "total_kcal": 1}', "score: 1.0",
                      '{"items": [1], "total_kcal": 635}', '{"items": [], "total_kcal": 635}', json.dumps(extra)):
            self.assertEqual(checks.score(reply, EXPECTED), 0.0, reply[:40])

    def test_types_count(self):
        text = changed(total_kcal="635")
        self.assertFalse(checks.evaluate(json.dumps(text), EXPECTED)["kcal"])
        self.assertFalse(checks.same(True, 1))
        self.assertFalse(checks.same(float("nan"), 1))


class Verifier(unittest.TestCase):
    def test_reads_the_last_agent_reply_and_the_exit_code(self):
        with tempfile.TemporaryDirectory() as root:
            logs = Path(root)
            self.assertEqual(verify.reward_of(logs, EXPECTED), 0.0)
            steps = [
                {"source": "user", "message": json.dumps(EXPECTED)},
                {"source": "agent", "message": "thinking"},
                {"source": "agent", "message": [{"type": "text", "text": json.dumps(EXPECTED)}]},
            ]
            (logs / "trajectory.json").write_text(json.dumps({"steps": steps}))
            self.assertEqual(verify.reward_of(logs, EXPECTED), 1.0)
            (logs / "trajectory.json").write_text(json.dumps({"steps": steps[:2]}))
            self.assertEqual(verify.reward_of(logs, EXPECTED), 0.0)
            (logs / "trajectory.json").write_text(json.dumps({"steps": steps}))
            (logs / "command.json").write_text('{"exit_code": 1}')
            self.assertEqual(verify.reward_of(logs, EXPECTED), 0.0)


class Feedback(unittest.TestCase):
    def test_names_the_symptoms_and_shows_the_entry(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "tests").mkdir()
            (Path(root) / "tests" / "expected.json").write_text(json.dumps(EXPECTED))
            run = types.SimpleNamespace(directory=Path(root), reply=json.dumps(changed(total_kcal=1)), score=0.75)
            text = feedback.feedback(run)
            self.assertIn("total_kcal", text)
            self.assertNotIn("expected order", text)
            self.assertIn(json.dumps(EXPECTED), text)
            run.reply, run.score = json.dumps(EXPECTED), 1.0
            self.assertEqual(feedback.feedback(run), "The entry is correct.")


class Tasks(unittest.TestCase):
    def test_rounding_goes_to_the_nearest_five_with_halves_up(self):
        self.assertEqual([make_tasks.rounded(100, k) for k in (452, 453, 457, 458)], [450, 455, 455, 460])
        self.assertEqual(make_tasks.rounded(50, 105), 55)  # 52.5

    def test_meals_are_seeded_distinct_and_exercise_every_rule(self):
        sizes = {"train": 18, "validation": 10, "test": 20}
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            for out in (a, b):
                make_tasks.make_meals(out, sizes, seed=0)
            files = sorted(path.relative_to(a) for path in a.rglob("*") if path.is_file())
            self.assertTrue(all((a / path).read_bytes() == (b / path).read_bytes() for path in files))
            texts = [path.read_text() for path in a.glob("*/*/instruction.md")]
            self.assertEqual((len(texts), len(set(texts))), (48, 48))
            for task in a.glob("*/*"):
                expected = json.loads((task / "tests" / "expected.json").read_text())
                self.assertEqual(checks.score(json.dumps(expected), expected), 1.0)
                self.assertIsNone(expected["items"][-1]["grams"])
                text = (task / "instruction.md").read_text()
                self.assertNotIn("round", text)
                # Exact kcal, in the order of the log, with a guess for the vague amount: only the format is right.
                items = sorted(expected["items"], key=lambda item: text.index(item["name"]))
                naive = [
                    {"name": i["name"], "grams": i["grams"] or 30,
                     "kcal": (i["grams"] or 30) * make_tasks.FOODS[i["name"]] / 100} for i in items
                ]
                reply = json.dumps({"items": naive, "total_kcal": sum(i["kcal"] for i in naive)})
                self.assertEqual(checks.score(reply, expected), 0.25)


class Budget(unittest.TestCase):
    def test_the_official_example(self):
        # recipes/gepa/examples/aime/README.md: 17 children lose and the next one goes to validation: 198 rollouts.
        plan = lab.plan_budget(45, 3, 150)
        self.assertEqual((plan["iterations_if_all_lose"], plan["most_rollouts"]), (18, 198))

    def test_a_budget_up_to_the_validation_size_does_nothing(self):
        for budget in (30, 45):
            self.assertEqual(lab.plan_budget(45, 3, budget)["iterations_if_all_lose"], 0)
        self.assertEqual(lab.plan_budget(45, 3, 50)["iterations_if_all_lose"], 1)
        self.assertEqual(lab.plan_budget(10, 3, 60)["iterations_if_all_lose"], 9)


if __name__ == "__main__":
    unittest.main()
