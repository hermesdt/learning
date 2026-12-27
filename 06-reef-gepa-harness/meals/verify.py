"""The verifier of one meal task: scores the agent's last reply and writes the reward for Harbor.

``last_reply`` and the rule for a failed command follow Reef's AIME example (recipes/gepa/examples/aime/task/tests/
verify.py, Apache-2.0): Reef leaves the agent's ATIF trajectory and its exit code in /logs/agent.
"""

import json
from pathlib import Path

from checks import score


def last_reply(logs: Path) -> str:
    path, replies = logs / "trajectory.json", []
    while path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
        for step in document["steps"]:
            message = step.get("message") or ""
            if isinstance(message, list):
                message = "\n".join(part["text"] for part in message if part.get("type") == "text")
            if step.get("source") == "agent" and message.strip():
                replies.append(message)
        following = document.get("continued_trajectory_ref")
        if not following:
            break
        path = logs / following
    return replies[-1] if replies else ""


def reward_of(logs: Path, expected: dict) -> float:
    command = logs / "command.json"
    if command.is_file() and json.loads(command.read_text(encoding="utf-8"))["exit_code"] != 0:
        return 0.0
    return score(last_reply(logs), expected)


if __name__ == "__main__":
    expected = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
    reward = reward_of(Path("/logs/agent"), expected)
    Path("/logs/verifier/reward.txt").write_text(f"{reward}\n", encoding="utf-8")
