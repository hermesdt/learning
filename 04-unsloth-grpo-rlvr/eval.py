"""Held-out evaluation: bare vs wrapped prompt, before and after training.

The point: separate prompt elicitation (a better prompt alone) from what RL really added.

    # GPU: generate greedy completions and score them (writes results/<tag>.json and results/<tag>.completions.jsonl)
    python eval.py generate --tag base
    python eval.py generate --tag grpo-bare --adapter runs/grpo-bare/lora

    # CPU: score saved completions again, or compare two result files
    python eval.py score results/base.completions.jsonl
    python eval.py compare results/base.json results/grpo-bare.json

compare prints a 2x2 table (model x prompt style) and the decomposition:
  elicitation gain = base/wrapped - base/bare     (what a better prompt gives for free)
  RL gain (bare)   = trained/bare - base/bare     (what training gave with the prompt it trained on)
  RL beyond prompt = trained/bare - base/wrapped  (> 0 only if RL beats just writing a better prompt)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from task import answer_blocks, build_prompt, field_scores, format_ok

STYLES = ("bare", "wrapped")


# ---------------------------------------------------------------- scoring (CPU, standard library)

def score_records(records: list[dict]) -> dict:
    """records: {"style", "answer", "completion", optional "n_tokens", "finish_reason"} -> metrics per style."""
    out = {}
    for style in sorted({r["style"] for r in records}):
        rs = [r for r in records if r["style"] == style]
        fields = [field_scores(r["completion"], r["answer"]) for r in rs]
        m = {
            "n": len(rs),
            "accuracy": statistics.fmean(all(f.values()) for f in fields),
            "field_acc": statistics.fmean(sum(f.values()) / 3 for f in fields),
            "format_rate": statistics.fmean(format_ok(r["completion"]) for r in rs),
            "no_answer_rate": statistics.fmean(not answer_blocks(r["completion"]) for r in rs),
            "mean_chars": statistics.fmean(len(r["completion"]) for r in rs),
        }
        if all("n_tokens" in r for r in rs):
            m["mean_tokens"] = statistics.fmean(r["n_tokens"] for r in rs)
        if all("finish_reason" in r for r in rs):
            m["truncated_rate"] = statistics.fmean(r["finish_reason"] == "length" for r in rs)
        levels = sorted({r.get("level") for r in rs if r.get("level")})
        m["accuracy_by_level"] = {
            lvl: statistics.fmean(all(f.values()) for f, r in zip(fields, rs) if r.get("level") == lvl) for lvl in levels
        }
        out[style] = {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
    return out


def compare(base: dict, trained: dict, metric: str = "accuracy") -> str:
    def g(res, style):
        return res["metrics"].get(style, {}).get(metric)

    lines = [f"{metric} on {base.get('split', '?')} (n={base['metrics'].get('bare', {}).get('n', '?')})", ""]
    lines.append(f"{'':24s} {'bare':>8s} {'wrapped':>8s}")
    for name, res in (("base: " + base["tag"], base), ("trained: " + trained["tag"], trained)):
        row = [g(res, s) for s in STYLES]
        lines.append(f"{name[:24]:24s} " + " ".join(f"{v:8.3f}" if v is not None else f"{'-':>8s}" for v in row))
    bb, bw, tb, tw = g(base, "bare"), g(base, "wrapped"), g(trained, "bare"), g(trained, "wrapped")
    lines.append("")
    if None not in (bb, bw):
        lines.append(f"elicitation gain (base wrapped - base bare):        {bw - bb:+.3f}")
    if None not in (bb, tb):
        lines.append(f"RL gain on bare prompt (trained bare - base bare):  {tb - bb:+.3f}")
    if None not in (bw, tb):
        lines.append(f"RL beyond prompting (trained bare - base wrapped):  {tb - bw:+.3f}")
    if None not in (bw, tw):
        lines.append(f"RL gain on wrapped prompt (trained - base):         {tw - bw:+.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- generation (GPU)

def generate(args) -> None:
    from unsloth import FastLanguageModel
    from vllm import SamplingParams

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit] if args.limit else rows
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq_length, load_in_4bit=args.load_in_4bit,
        fast_inference=True, max_lora_rank=args.lora_rank, gpu_memory_utilization=args.gpu_mem,
    )
    lora_request = None
    if args.adapter:
        cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
        model = FastLanguageModel.get_peft_model(
            model, r=cfg["r"], lora_alpha=cfg["lora_alpha"], target_modules=sorted(cfg["target_modules"]),
        )
        lora_request = model.load_lora(args.adapter)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    records = []
    for style in args.styles.split(","):
        texts = [
            tokenizer.apply_chat_template(build_prompt(r["text"], style), tokenize=False, add_generation_prompt=True)
            for r in rows
        ]
        outputs = model.fast_generate(texts, sampling_params=params, lora_request=lora_request)
        for r, o in zip(rows, outputs):
            c = o.outputs[0]
            records.append({
                "id": r["id"], "level": r["level"], "style": style, "answer": r["answer"],
                "completion": c.text, "n_tokens": len(c.token_ids), "finish_reason": c.finish_reason,
            })
    write_results(args.tag, args.data, args.model, args.adapter, records, Path(args.out_dir))


def write_results(tag, data, model, adapter, records, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{tag}.completions.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = {"tag": tag, "split": Path(data).stem, "model": model, "adapter": adapter, "metrics": score_records(records)}
    path = out_dir / f"{tag}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["metrics"], indent=2))
    print(f"-> {path}")
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="GPU: generate with vLLM via Unsloth and score")
    g.add_argument("--tag", required=True)
    g.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct")
    g.add_argument("--adapter", default=None, help="LoRA folder saved by train.py (runs/<name>/lora)")
    g.add_argument("--data", default="data/eval.jsonl", help="or data/eval_hard.jsonl")
    g.add_argument("--styles", default="bare,wrapped")
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--max-tokens", type=int, default=512)
    g.add_argument("--max-seq-length", type=int, default=2048)
    g.add_argument("--lora-rank", type=int, default=16, help="must be >= the adapter's rank")
    g.add_argument("--load-in-4bit", action="store_true")
    g.add_argument("--gpu-mem", type=float, default=0.6)
    g.add_argument("--out-dir", default="results")

    s = sub.add_parser("score", help="CPU: score a completions JSONL")
    s.add_argument("completions")

    c = sub.add_parser("compare", help="CPU: compare two result JSON files")
    c.add_argument("base")
    c.add_argument("trained")
    c.add_argument("--metric", default="accuracy", choices=["accuracy", "field_acc", "format_rate", "mean_tokens"])

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        generate(args)
    elif args.cmd == "score":
        recs = [json.loads(l) for l in Path(args.completions).read_text(encoding="utf-8").splitlines() if l.strip()]
        print(json.dumps(score_records(recs), indent=2))
    else:
        base, trained = (json.loads(Path(p).read_text()) for p in (args.base, args.trained))
        if base.get("split") != trained.get("split"):
            sys.exit(f"different splits: {base.get('split')} vs {trained.get('split')}")
        print(compare(base, trained, args.metric))


if __name__ == "__main__":
    main()
