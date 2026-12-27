"""Drive the experiment against a running Reef (./serve.sh). Standard library only.

    python3 lab.py receipts [--model NAME]   Level 1: one call, one report, and the check that they are linked
    python3 lab.py budget DATASET            what a GEPA run costs in rollouts, before you start it
    python3 lab.py upload DATASET            create the scenario and give it the three benchmarks
    python3 lab.py start DATASET             copy the recipe with this dataset's feedback, and start the run
    python3 lab.py status DATASET            the runs of the scenario: state, reason, rounds
    python3 lab.py rules DATASET             save the first and the serving rules.md to results/ and show the diff
    python3 lab.py heldout DATASET --run     score both versions on the test split, which GEPA never saw
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REEF = HERE / "vendor" / "reef"
DATASETS = ("aime", "meals")
#: aime's is that of the official example. The meal rules say nothing about the house rules.
BASE_RULES = {
    "aime": "You are a helpful assistant. Answer the question. Put your final answer in the format '### <answer>'",
    "meals": "You are a helpful assistant. Answer with the JSON entry.",
}


def setting(name: str, default: str = "") -> str:
    """``name`` from the environment, else from .env."""
    if name in os.environ:
        return os.environ[name]
    path = HERE / ".env"
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        key, separator, value = line.strip().partition("=")
        if separator and key == name:
            return value.strip().strip("'\"")
    return default


class Reef:
    def __init__(self) -> None:
        self.url = setting("REEF_URL", "http://127.0.0.1:8900").rstrip("/")
        path = HERE / "data" / "reef-token"
        self.token = setting("REEF_TOKEN") or (path.read_text(encoding="utf-8").strip() if path.is_file() else "")
        if not self.token:
            raise SystemExit("no token: start Reef with ./serve.sh first")

    def call(self, method: str, path: str, body: object = None, headers: dict | None = None, ok: tuple = ()):
        """(JSON or text, response headers). A status in ``ok`` is no error and gives (None, headers)."""
        data, sent = None, {"Authorization": f"Bearer {self.token}", **(headers or {})}
        if isinstance(body, bytes):
            data = body
        elif body is not None:
            data = json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
        request = urllib.request.Request(self.url + path, data=data, headers=sent, method=method)
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                raw = response.read().decode()
                is_json = "json" in (response.headers.get("Content-Type") or "")
                return (json.loads(raw) if is_json else raw), response.headers
        except urllib.error.HTTPError as error:
            if error.code in ok:
                return None, error.headers
            raise SystemExit(f"Reef answered {error.code} to {method} {path}: {error.read().decode()[:600]}") from None
        except urllib.error.URLError as error:
            raise SystemExit(f"cannot reach Reef at {self.url}: {error.reason}. Is ./serve.sh running?") from None

    def create_scenario(self, name: str, model: str) -> None:
        self.call("POST", "/reef/scenarios", {"name": name, "model": model}, ok=(409,))


def receipts(args: argparse.Namespace) -> None:
    reef, name = Reef(), args.scenario
    reef.create_scenario(name, args.model or setting("GEPA_MODEL") or "fake-model")
    for _ in range(60):
        status, _headers = reef.call("GET", f"/reef/scenarios/{name}/inference/status")
        if status["state"] == "ready":
            break
        if status["state"] == "failed":
            raise SystemExit(f"the scenario does not serve: {status.get('error')}")
        time.sleep(1)
    else:
        raise SystemExit("the scenario is not ready after 60 seconds")
    scenario = {"x-reef-scenario": name}
    message = {"role": "user", "content": "Say: reef is ready"}
    answer, headers = reef.call("POST", "/v1/chat/completions", {"model": "active", "messages": [message]}, scenario)
    receipt = headers["x-reef-agent-record-id"]
    print(f"reply:   {answer['choices'][0]['message']['content']}\nreceipt: {receipt}")
    report, _ = reef.call("POST", "/reef/report", {"score": 1.0, "references": [receipt]}, scenario)
    print(f"report:  {report['agent_record_id']}")
    records = reef.call("GET", f"/reef/scenarios/{name}/records")[0]["records"]
    by_id = {record["agent_record_id"]: record for record in records}
    linked = receipt in by_id and receipt in (by_id.get(report["agent_record_id"], {}).get("references") or [])
    print(f"records: {len(records)} in the scenario\n[{'x' if linked else ' '}] the report references the call's receipt")
    if not linked:
        raise SystemExit(1)


def plan_budget(validation: int, minibatch: int, budget: int) -> dict:
    """GEPA's accounting (``plan``, ``reflect``, ``compare`` and ``validate`` of recipes/gepa/recipe/src/run.py).

    The validation pass of the first harness counts before the first iteration, and the budget is checked only before
    an iteration. An iteration costs one minibatch when it makes no child, two when the child loses, and a validation
    pass on top when the child wins.
    """
    left = budget - validation
    lost, won = 2 * minibatch, 2 * minibatch + validation
    reachable = {validation} if left > 0 else set()  # what can be spent when an iteration starts
    for spent in range(validation, budget):
        if spent in reachable:
            reachable.update(spent + cost for cost in (minibatch, lost, won) if spent + cost < budget)
    return {
        "iterations_if_all_lose": max(0, -(-left // lost)),
        "iterations_if_all_win": max(0, -(-left // won)),
        "most_rollouts": max(reachable) + won if reachable else 0,
    }


def dataset_size(dataset: str, split: str) -> int:
    directory = HERE / "data" / dataset / split
    if not directory.is_dir():
        raise SystemExit(f"no tasks in {directory}: run python3 make_tasks.py {dataset}")
    return sum(1 for path in directory.iterdir() if path.is_dir())


def read_config(args: argparse.Namespace) -> dict:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    if args.budget is not None:
        config["max_metric_calls"] = args.budget
    return {
        "train_benchmark": f"{args.dataset}-train",
        "validation_benchmark": f"{args.dataset}-validation",
        "base_rules": BASE_RULES[args.dataset],
        **config,
    }


def budget(args: argparse.Namespace) -> dict:
    config, validation = read_config(args), dataset_size(args.dataset, "validation")
    spent, minibatch = config["max_metric_calls"], config["minibatch_size"]
    if spent < 1:
        raise SystemExit("max_metric_calls must be at least 1 here: 0 means no limit")
    plan = plan_budget(validation, minibatch, spent)
    print(f"budget {spent}, {validation} validation tasks, minibatches of {minibatch}")
    print(f"  counted before the first iteration: {validation}")
    print(f"  iterations: {plan['iterations_if_all_win']} if every child wins, {plan['iterations_if_all_lose']} if none does")
    print(f"  most rollouts: {plan['most_rollouts']} (each is a pi agent run: one or more model calls), plus one")
    print("  reflection call per iteration")
    if not plan["iterations_if_all_lose"]:
        raise SystemExit(f"  this run would end before its first iteration: use a budget well above {validation}")
    return config


def upload(args: argparse.Namespace) -> None:
    reef, name = Reef(), args.dataset
    model = setting("GEPA_MODEL")
    if not model:
        raise SystemExit("set GEPA_MODEL in .env")
    for split in ("train", "validation", "test"):
        dataset_size(name, split)
    reef.create_scenario(name, model)
    for split in ("train", "validation", "test"):
        benchmark = f"{name}-{split}"
        query = urllib.parse.urlencode({"metadata": json.dumps({"benchmarks": [benchmark]})})
        archive = (HERE / "data" / name / f"{split}.tar.gz").read_bytes()
        stored, _ = reef.call(
            "POST", f"/reef/namespaces/{name}/data/tasks?{query}", archive, {"Content-Type": "application/gzip"}
        )
        # GEPA may read only tasks of the split `train`, so its validation tasks are there too. Reef keeps `eval`
        # tasks from the recipe's script: that is what makes the test split held out.
        use = "eval" if split == "test" else "train"
        reef.call("PUT", f"/reef/namespaces/{name}/scenarios/{name}/benchmarks/{benchmark}", {"split": use})
        print(f"{benchmark}: {len(stored['items'])} tasks, used in `{use}`")


def reef_cli(*arguments: str) -> None:
    reef = Reef()
    environment = {**os.environ, "REEF_TOKEN": reef.token, "REEF_URL": reef.url}
    done = subprocess.run([REEF / ".venv" / "bin" / "reef", "recipe", *arguments], env=environment)
    if done.returncode:
        raise SystemExit(done.returncode)


def copy_recipe(dataset: str) -> Path:
    """The vendored GEPA recipe with the feedback of ``dataset``, in runs/."""
    recipe = HERE / "runs" / f"recipe-{dataset}"
    shutil.rmtree(recipe, ignore_errors=True)
    shutil.copytree(REEF / "recipes" / "gepa" / "recipe", recipe, ignore=shutil.ignore_patterns("__pycache__"))
    if dataset == "aime":
        shutil.copy(REEF / "recipes" / "gepa" / "examples" / "aime" / "feedback.py", recipe / "src")
    else:
        for name in ("feedback.py", "checks.py"):
            shutil.copy(HERE / "meals" / name, recipe / "src")
    return recipe


def start(args: argparse.Namespace) -> None:
    config = budget(args)
    recipe = copy_recipe(args.dataset)
    reef_cli("run", args.dataset, str(recipe), "--config", json.dumps(config))


def status(args: argparse.Namespace) -> None:
    reef_cli("status", args.dataset, *([args.run_id] if args.run_id else []))


def versions(reef: Reef, name: str) -> tuple[str, str]:
    """The first harness that holds the base rules, and the one that serves now."""
    rows = reef.call("GET", f"/reef/scenarios/{name}/artifacts")[0]["artifacts"]  # newest first
    rows = [row for row in rows if row["component"] == "harness"]
    first = [row for row in rows if ":base-rules-" in str((row["source"] or {}).get("uri"))]
    active = [row for row in rows if row["active"]]
    if not first or not active:
        raise SystemExit("no version with the base rules yet: start a run and wait for its first round")
    return first[-1]["artifact_id"], active[0]["artifact_id"]


def rules_of(reef: Reef, name: str, artifact: str) -> str:
    query = urllib.parse.urlencode({"form": "source", "artifact_id": artifact})
    return reef.call("GET", f"/reef/harness?{query}", headers={"x-reef-scenario": name})[0]["files"]["rules.md"]


def rules(args: argparse.Namespace) -> None:
    reef, name = Reef(), args.dataset
    first, serving = versions(reef, name)
    texts = [rules_of(reef, name, artifact) for artifact in (first, serving)]
    out = HERE / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    for label, text in zip(("first", "serving"), texts):
        (out / f"rules-{label}.md").write_text(text, encoding="utf-8")
    if first == serving:
        print("the first rules still serve: no child had a higher validation mean")
    print("\n".join(difflib.unified_diff(*(text.splitlines() for text in texts), "first", "serving", lineterm="")))
    print(f"saved to {out}")


def heldout(args: argparse.Namespace) -> None:
    tasks = dataset_size(args.dataset, "test")
    print(f"2 versions x {tasks} test tasks x {args.rollouts} rollouts = {2 * tasks * args.rollouts} agent runs")
    if not args.run:
        print("nothing started: add --run")
        return
    reef, name = Reef(), args.dataset
    first, serving = versions(reef, name)
    if first == serving:
        raise SystemExit("the first rules still serve, so there is nothing to compare")
    started = {}
    for label, artifact in (("first", first), ("serving", serving)):
        body = {
            "artifact_id": artifact,
            "component": "harness",
            "model": "active",
            "benchmark": f"{name}-test",
            "rollouts_per_task": args.rollouts,
            # The same version and settings give the same evaluation: a second call reads it and pays nothing.
            "start_id": f"heldout-{artifact}-{args.rollouts}",
        }
        started[label] = reef.call("POST", f"/reef/scenarios/{name}/evaluations", body)[0]["evaluation_id"]
    found = {}
    for label, evaluation in started.items():
        while True:
            result, _ = reef.call("GET", f"/reef/scenarios/{name}/evaluations/{evaluation}")
            if result["state"] in ("finished", "failed"):
                break
            time.sleep(10)
        progress = result.get("progress") or {}
        found[label] = {
            "state": result["state"],
            "mean_score": result["mean_score"],
            "failed_rollouts": progress.get("failed"),
            "error": result["error"],
        }
        print(label, json.dumps(found[label]))
    out = HERE / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout.json").write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    means = [found[label]["mean_score"] for label in ("first", "serving")]
    if None in means or any(row["state"] != "finished" for row in found.values()):
        raise SystemExit("no comparison: an evaluation failed or has no score")
    print(f"[{'x' if means[1] > means[0] else ' '}] held-out mean {means[0]:.3f} -> {means[1]:.3f}")
    if any(row["failed_rollouts"] for row in found.values()):
        print("some rollouts failed, and the means leave them out: read the errors before you trust the difference")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    level1 = commands.add_parser("receipts")
    level1.add_argument("--scenario", default="hello")
    level1.add_argument("--model")
    level1.set_defaults(run_command=receipts)
    for name, function in {
        "budget": budget, "upload": upload, "start": start, "status": status, "rules": rules, "heldout": heldout,
    }.items():
        command = commands.add_parser(name)
        command.add_argument("dataset", choices=DATASETS)
        command.set_defaults(run_command=function)
        if name in ("budget", "start"):
            command.add_argument("--budget", type=int, help="in place of max_metric_calls of config.json")
        if name == "status":
            command.add_argument("run_id", nargs="?")
        if name == "heldout":
            command.add_argument("--rollouts", type=int, default=2)
            command.add_argument("--run", action="store_true", help="start the evaluations: they cost tokens")
    args = parser.parse_args()
    args.run_command(args)


if __name__ == "__main__":
    main()
