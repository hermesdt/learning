"""Reward functions in TRL's GRPOTrainer interface (standard library only).

TRL calls each function as f(prompts=..., completions=..., completion_ids=..., **dataset_columns,
trainer_state=..., log_extra=..., log_metric=...) and expects one float per completion.
Each function is logged separately as rewards/<function name>/mean and /std, so keep them separate:
that is how you see the model trade format for correctness (or the other way around).

- correctness:   1.0 when customer, n_items and total_cents are all right (lenient parser), else 0.0.
- format_strict: 1.0 for exactly one <answer> block at the end with exactly the three keys and types.

correctness also logs extra scalars through log_metric (TRL >= 1.x):
- task/field_acc          mean fraction of the 3 fields that are right (finer signal than the 0/1 reward)
- hack/no_answer_frac     completions without any <answer> block
- hack/multi_answer_frac  completions with more than one <answer> block (hedging)
- hack/trailing_text_frac completions with text after the last </answer>
"""

from __future__ import annotations

from task import answer_blocks, completion_text, field_scores, format_ok


def correctness(prompts, completions, answer, log_metric=None, **kwargs) -> list[float]:
    texts = [completion_text(c) for c in completions]
    rewards, field_acc = [], []
    for text, gold in zip(texts, answer):
        fields = field_scores(text, gold)
        field_acc.append(sum(fields.values()) / len(fields))
        rewards.append(1.0 if all(fields.values()) else 0.0)
    if log_metric is not None and texts:
        n = len(texts)
        blocks = [answer_blocks(t) for t in texts]
        log_metric("task/field_acc", sum(field_acc) / n)
        log_metric("hack/no_answer_frac", sum(not b for b in blocks) / n)
        log_metric("hack/multi_answer_frac", sum(len(b) > 1 for b in blocks) / n)
        log_metric(
            "hack/trailing_text_frac",
            sum(bool(b) and t.rstrip()[-len("</answer>"):] != "</answer>" for t, b in zip(texts, blocks)) / n,
        )
    return rewards


def format_strict(prompts, completions, **kwargs) -> list[float]:
    return [1.0 if format_ok(completion_text(c)) else 0.0 for c in completions]


REWARD_FUNCS = [correctness, format_strict]
