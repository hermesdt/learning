"""Training diagnostics for GRPO runs: alerts for the classic failure modes.

The core (Monitor) is standard library only, so you can test it on CPU or replay a finished run:

    python diagnostics.py runs/grpo-bare/diag.jsonl            # summary of a run logged by train.py
    python diagnostics.py runs/grpo-bare/checkpoint-300/trainer_state.json   # or TRL's own log history

During training, train.py adds make_callback(), a transformers TrainerCallback that feeds every train
log to the Monitor, writes one JSON line per log to diag.jsonl and prints alerts.

Metric names are the ones TRL 1.20.0 GRPOTrainer logs: reward, reward_std, frac_reward_zero_std,
completions/mean_length, completions/clipped_ratio, entropy, kl (only when beta != 0) and
rewards/<function>/mean, plus the task/* and hack/* scalars from rewards.py.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import deque
from pathlib import Path

WATCHED = (
    "reward", "reward_std", "frac_reward_zero_std",
    "rewards/correctness/mean", "rewards/format_strict/mean",
    "completions/mean_length", "completions/clipped_ratio", "completions/mean_terminated_length",
    "entropy", "kl", "learning_rate", "grad_norm",
    "task/field_acc", "hack/no_answer_frac", "hack/multi_answer_frac", "hack/trailing_text_frac",
)


class Monitor:
    """Turns a stream of train logs into alerts. All thresholds are heuristics: tune them for your run."""

    def __init__(
        self,
        dead_frac: float = 0.8,        # frac_reward_zero_std at or above this counts as a dead-group log
        dead_patience: int = 5,        # consecutive dead logs before the stall alert
        window: int = 10,              # logs per comparison window
        length_growth: float = 1.5,    # mean length vs the first window
        clipped_alert: float = 0.2,    # share of completions cut at max_completion_length
        divergence: float = 0.1,       # correctness and format moving in opposite directions by this much
        entropy_floor: float = 0.25,   # entropy below this share of its first-window value
        kl_alert: float = 0.5,         # only when kl is logged (beta != 0)
    ):
        self.dead_frac, self.dead_patience, self.window = dead_frac, dead_patience, window
        self.length_growth, self.clipped_alert, self.divergence = length_growth, clipped_alert, divergence
        self.entropy_floor, self.kl_alert = entropy_floor, kl_alert
        self.history: list[dict] = []
        self.alerts: list[dict] = []
        self._dead_streak = 0
        self._fired: set[str] = set()   # each kind fires once until it clears, so the log stays readable
        self._recent: deque = deque(maxlen=window)

    # -- helpers
    def _first(self, key: str) -> float | None:
        vals = [h[key] for h in self.history[: self.window] if h.get(key) is not None]
        return statistics.median(vals) if vals else None

    def _recent_mean(self, key: str) -> float | None:
        vals = [h[key] for h in self._recent if h.get(key) is not None]
        return statistics.fmean(vals) if vals else None

    def _alert(self, step: int, kind: str, active: bool, message: str) -> list[str]:
        if not active:
            self._fired.discard(kind)
            return []
        if kind in self._fired:
            return []
        self._fired.add(kind)
        self.alerts.append({"step": step, "kind": kind, "message": message})
        return [f"[step {step}] {kind}: {message}"]

    # -- main entry
    def update(self, step: int, logs: dict) -> list[str]:
        row = {"step": step, **{k: float(logs[k]) for k in WATCHED if isinstance(logs.get(k), (int, float))}}
        if "reward" not in row:
            return []  # not a GRPO train log (for example the final train summary)
        self.history.append(row)
        self._recent.append(row)
        out: list[str] = []
        have_baseline = len(self.history) > self.window

        # 1. Dead groups: all completions of a prompt got the same reward -> zero advantage, no gradient.
        dead = row.get("frac_reward_zero_std", 0.0) >= self.dead_frac
        self._dead_streak = self._dead_streak + 1 if dead else 0
        mean_r = row.get("rewards/correctness/mean", row["reward"])
        cause = "too hard: almost nothing is right" if mean_r < 0.5 else "saturated: almost everything is right"
        out += self._alert(
            step, "dead-group stall", self._dead_streak >= self.dead_patience,
            f"frac_reward_zero_std >= {self.dead_frac} for {self._dead_streak} logs ({cause}; "
            f"correctness mean {mean_r:.2f}). Change the task mix, the prompt or num_generations.",
        )

        # 2. Length explosion: completions grow and hit the cap.
        L0, L = self._first("completions/mean_length"), self._recent_mean("completions/mean_length")
        clipped = self._recent_mean("completions/clipped_ratio") or 0.0
        out += self._alert(
            step, "length explosion",
            have_baseline and L0 and L and L > self.length_growth * L0 and clipped >= self.clipped_alert,
            f"mean length {L0 and round(L0)} -> {L and round(L)} tokens and {clipped:.0%} of completions are "
            "truncated. Try loss dr_grpo, --mask-truncated, a lower learning rate or a shorter cap.",
        )

        # 3. Reward hacking / trade-off: correctness and format move in opposite directions.
        if have_baseline:
            c0, c = self._first("rewards/correctness/mean"), self._recent_mean("rewards/correctness/mean")
            f0, f = self._first("rewards/format_strict/mean"), self._recent_mean("rewards/format_strict/mean")
            if None not in (c0, c, f0, f):
                dc, df = c - c0, f - f0
                out += self._alert(
                    step, "reward trade-off",
                    (dc >= self.divergence and df <= -self.divergence) or (df >= self.divergence and dc <= -self.divergence),
                    f"correctness {c0:.2f} -> {c:.2f}, format {f0:.2f} -> {f:.2f}. Read completions: is the model "
                    "gaming one reward at the cost of the other?",
                )
        hedge = self._recent_mean("hack/multi_answer_frac") or 0.0
        out += self._alert(
            step, "answer hedging", hedge >= 0.1,
            f"{hedge:.0%} of recent completions have several <answer> blocks.",
        )

        # 4. Entropy collapse: the policy became (almost) deterministic, so groups stop varying.
        e0, e = self._first("entropy"), self._recent_mean("entropy")
        out += self._alert(
            step, "entropy collapse", have_baseline and e0 and e is not None and e < self.entropy_floor * e0,
            f"entropy {e0 and round(e0, 3)} -> {e and round(e, 3)}. Expect more dead groups; consider a higher "
            "temperature or stopping here.",
        )

        # 5. KL drift (only logged with beta != 0).
        kl = row.get("kl")
        out += self._alert(
            step, "kl drift", kl is not None and kl >= self.kl_alert,
            f"kl = {kl}. The policy is far from the reference model.",
        )
        return out

    def summary(self) -> dict:
        if not self.history:
            return {"logs": 0}
        first, last = self.history[: self.window], self.history[-self.window:]

        def avg(rows, key):
            vals = [r[key] for r in rows if key in r]
            return round(statistics.fmean(vals), 4) if vals else None

        keys = [k for k in WATCHED if any(k in r for r in self.history)]
        return {
            "logs": len(self.history),
            "steps": [self.history[0]["step"], self.history[-1]["step"]],
            "first_window": {k: avg(first, k) for k in keys},
            "last_window": {k: avg(last, k) for k in keys},
            "alerts": self.alerts,
        }


def make_callback(monitor: Monitor, out_path: str | Path):
    """transformers.TrainerCallback that feeds train logs to the monitor (imports transformers lazily)."""
    from transformers import TrainerCallback

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    class DiagnosticsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or not state.is_world_process_zero:
                return
            alerts = monitor.update(state.global_step, logs)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, "logs": logs, "alerts": alerts}) + "\n")
            for a in alerts:
                print("DIAGNOSTICS " + a, flush=True)

        def on_train_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                (out_path.parent / "diag_summary.json").write_text(json.dumps(monitor.summary(), indent=2))

    return DiagnosticsCallback()


def replay(path: Path, monitor: Monitor | None = None) -> Monitor:
    """Feed a diag.jsonl (from train.py) or a trainer_state.json (TRL log_history) to a fresh Monitor."""
    monitor = monitor or Monitor()
    if path.suffix == ".json":
        for entry in json.loads(path.read_text())["log_history"]:
            monitor.update(int(entry.get("step", 0)), entry)
    else:
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                monitor.update(rec["step"], rec["logs"])
    return monitor


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    m = replay(Path(sys.argv[1]))
    s = m.summary()
    print(f"{s['logs']} train logs, steps {s.get('steps')}")
    print(f"{'metric':34s} {'first window':>13s} {'last window':>12s}")
    for k in s.get("first_window", {}):
        a, b = s["first_window"][k], s["last_window"][k]
        print(f"{k:34s} {str(a):>13s} {str(b):>12s}")
    print("\nAlerts:" if s.get("alerts") else "\nNo alerts.")
    for a in s.get("alerts", []):
        print(f"  step {a['step']:>5}: {a['kind']}: {a['message']}")


if __name__ == "__main__":
    main()
