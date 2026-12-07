"""Shared helpers: data splits, vision-model call, kcal parsing, per-dish metric and a disk cache."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS_FILE = DATA / "splits.json"
CACHE_DIR = ROOT / ".cache" / "predictions"
RESULTS = ROOT / "results"

# Error (kcal) given to an answer without valid JSON. It is also the cap of the absolute error,
# so one wild answer cannot dominate the mean.
PENALTY_KCAL = 1000.0


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def task_model() -> str:
    return os.environ.get("TASK_MODEL", "openai/gpt-4o-mini")


def reflection_model() -> str:
    return os.environ.get("REFLECTION_LM", "openai/gpt-5.1")


def load_split(name: str) -> list[dict]:
    if not SPLITS_FILE.exists():
        raise SystemExit("No data yet. Run: python download_data.py")
    return json.loads(SPLITS_FILE.read_text())[name]


def parse_kcal(text: str | None) -> float | None:
    """Return the kcal number from a reply like {"kcal": 512}, or None when it is not valid."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    candidates = [cleaned] + re.findall(r"\{[^{}]*\}", cleaned)
    for chunk in candidates:
        try:
            data = json.loads(chunk)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        value = data.get("kcal")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value) and value >= 0:
            return float(value)
    return None


def _cache_path(model: str, prompt: str, dish_id: str) -> Path:
    key = hashlib.sha256(f"{model}\n{prompt}\n{dish_id}".encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


def predict(prompt: str, dish: dict, model: str) -> str:
    """Ask the vision model about one dish photo. Cached on disk by (model, prompt, dish)."""
    cache = _cache_path(model, prompt, dish["dish_id"])
    if cache.exists():
        return json.loads(cache.read_text())["raw"]

    import litellm  # imported lazily so the data scripts work before `pip install`

    image_b64 = base64.b64encode((ROOT / dish["image"]).read_bytes()).decode()
    response = litellm.completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ],
            }
        ],
        temperature=0,
        drop_params=True,  # some models do not accept temperature; litellm drops it
        num_retries=3,
    )
    raw = response.choices[0].message.content or ""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model": model, "dish_id": dish["dish_id"], "raw": raw}))
    return raw


def score_dish(prompt: str, dish: dict, model: str) -> dict:
    raw = predict(prompt, dish, model)
    pred = parse_kcal(raw)
    valid = pred is not None
    abs_err = min(abs(pred - dish["kcal"]), PENALTY_KCAL) if valid else PENALTY_KCAL
    return {
        "dish_id": dish["dish_id"],
        "kcal": dish["kcal"],
        "pred": pred,
        "abs_err": abs_err,
        "valid": valid,
        "raw": raw,
    }


def evaluate_prompt(prompt: str, dishes: list[dict], model: str, workers: int = 8) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda d: score_dish(prompt, d, model), dishes))


def mae(rows: list[dict]) -> float:
    return sum(r["abs_err"] for r in rows) / len(rows)
