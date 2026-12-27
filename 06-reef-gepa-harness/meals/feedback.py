"""What GEPA's reflection model reads about one run: which checks failed, and the expected entry.

lab.py copies this over src/feedback.py in a copy of the recipe. It names the symptom and never states the house rule:
finding the rule is GEPA's job. Try a weaker or a stronger version of this text: it is the whole learning signal.
"""

import json

from checks import evaluate
from example import Example

SYMPTOMS = {
    "format": "The reply has no JSON object with `items` and `total_kcal` that lists exactly the foods of the log.",
    "amounts": "At least one `grams` value is not the expected one.",
    "kcal": "At least one `kcal` value, or `total_kcal`, is not the expected one.",
    "order": "The items are not in the expected order.",
}


def feedback(example: Example) -> str:
    expected = json.loads((example.directory / "tests" / "expected.json").read_text(encoding="utf-8"))
    failed = [name for name, passed in evaluate(example.reply, expected).items() if not passed]
    if not failed:
        return "The entry is correct."
    problems = " ".join(SYMPTOMS[name] for name in failed)
    return f"The entry scored {example.score:.2f} of 1. {problems} The expected entry is:\n{json.dumps(expected)}"
