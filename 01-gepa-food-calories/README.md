# 01 · GEPA with food photos

**Goal:** optimize the prompt of a calorie estimator that works from photos, using
[GEPA `optimize_anything`](https://github.com/gepa-ai/gepa), and check that the gain holds on a test set
that GEPA never sees.

**Time:** 2–4 h. **You need:** Python 3.10–3.14 and an API key for a provider with a vision model
(OpenAI, Gemini, Anthropic… anything [LiteLLM](https://docs.litellm.ai/docs/providers) supports).

**Success criterion:** the error drops on **test**, not only on validation. GEPA picks the best prompt by its
validation score, so part of that gain can be selection noise (the "winner's curse").

## How it works

```mermaid
flowchart LR
    D[download_data.py<br/>~150 dishes] --> S[train 50 · val 50 · test 50]
    S -->|train: feedback<br/>val: selection| O[optimize.py<br/>GEPA optimize_anything]
    O --> P[prompts/optimized_prompt.txt]
    P --> C[compare.py<br/>seed vs optimized on val and test]
    S -->|test: only here| C
```

| File | What it does |
|---|---|
| `download_data.py` | Downloads only `realsense_overhead/<dish>/rgb.png` and `metadata/dish_metadata_cafe1.csv` from the public Nutrition5k bucket over HTTPS, and splits the dishes into train/val/test. Standard library only. |
| `prompts/seed_prompt.txt` | Seed prompt: asks for `{"kcal": number}`. |
| `common.py` | Vision-model call (LiteLLM), JSON parsing, per-dish metric and a disk cache. |
| `evaluate.py` | Scores one prompt on one split: mean absolute error (MAE) and invalid-JSON count. |
| `optimize.py` | Runs `optimize_anything` with train as feedback and val as selection. |
| `compare.py` | Seed vs optimized on val and test, with a bootstrap interval and the prompt diff. |

**Metric:** per dish, `score = -|predicted_kcal - real_kcal|`, capped at 1000. Invalid JSON scores -1000.
Each error is logged with `oa.log(...)`, and the model that proposes changes also sees the real ingredients,
mass and photo of each training dish (drop the photo with `--no-images`).

## Steps

```bash
cd 01-gepa-food-calories

# 1. Data (not committed: data/ is in .gitignore). ~150 images, about 60 MB.
python3 download_data.py

# 2. Environment
uv sync                      # or: python3 -m venv .venv && .venv/bin/pip install "gepa[full]==0.1.4" python-dotenv
cp .env.example .env         # add your API key and models
source .venv/bin/activate

# 3. Baseline
python evaluate.py --split val

# 4. Optimize (~100 metric calls)
python optimize.py --budget 100

# 5. Compare on test and read what changed
python compare.py            # also saved to results/compare.md
```

## Mind the budget

In GEPA, `max_metric_calls` counts **every dish evaluated**, not every prompt. With 50 validation dishes:

- Scoring the seed prompt on val already uses 50 calls.
- Each iteration tries the candidate on a train minibatch (3 dishes by default) and, if it improves, scores it
  on the whole validation set (another 50).

With `--budget 100` there is room for only one or two accepted candidates. For a real optimization, try
`--budget 300`–`500`, or shrink validation to ~30 dishes with `python download_data.py --n 90` (30/30/30).
Predictions are cached in `.cache/`, so re-scoring the same prompt costs nothing.

## What to look at

- Does the test MAE drop, and does the interval of the change stay below 0?
- Is the val gain much larger than the test gain? That gap is what selection noise took.
- Read the diff: did the prompt learn general rules (portion size, oil and sauces, food density) or memorize
  specific dishes?
- `runs/<date>/` keeps every candidate GEPA tried.

## References

- [GEPA](https://github.com/gepa-ai/gepa): README and `gepa/optimize_anything.py` (v0.1.4).
- [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k): the dataset, in `gs://nutrition5k_dataset`.
  With gsutil instead: `gsutil cp gs://nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/<dish>/rgb.png .`
