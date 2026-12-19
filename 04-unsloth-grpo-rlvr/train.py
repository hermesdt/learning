"""GRPO / Dr. GRPO training on the synthetic order task with Unsloth + TRL (one GPU, LoRA).

    python train.py --dry-run                         # CPU: check data, prompts and config, load nothing
    python train.py --run-name grpo-bare              # default: GRPO, bare prompt, 300 steps
    python train.py --loss dr_grpo --run-name drgrpo-bare
    python train.py --prompt-style wrapped --run-name grpo-wrapped

Pinned for: unsloth 2026.12.13, unsloth_zoo 2026.12.10, trl 1.20.0, vllm 0.33.0 (see pyproject.toml).
Every GRPOConfig / FastLanguageModel argument below was checked against those versions' source.

Memory: with vLLM on (default), UNSLOTH_VLLM_STANDBY=1 lets vLLM and training share the same weights
and puts vLLM to sleep while the trainer runs, so --gpu-mem can be high. The variable must be set
before `import unsloth`, which is why it is set at the top of main() before the imports.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from task import build_prompt

LOSSES = {
    # name: GRPOConfig kwargs (TRL 1.20.0). TRL's own default is loss_type="dapo".
    "grpo": {"loss_type": "grpo", "scale_rewards": "group"},
    # Dr. GRPO (arXiv 2503.20783): constant-length normalization and no std scaling of rewards.
    "dr_grpo": {"loss_type": "dr_grpo", "scale_rewards": "none"},
    "dapo": {"loss_type": "dapo", "scale_rewards": "group"},
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        sys.exit(f"{path} not found. Run: python make_data.py")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def build_dataset_rows(rows: list[dict], style: str) -> list[dict]:
    # Extra columns (answer, level, id) reach the reward functions as keyword arguments.
    return [{"prompt": build_prompt(r["text"], style), "answer": r["answer"], "level": r["level"], "id": r["id"]} for r in rows]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct", help="also try unsloth/Qwen2.5-3B-Instruct")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--prompt-style", choices=["bare", "wrapped"], default="bare")
    ap.add_argument("--loss", choices=sorted(LOSSES), default="grpo")
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient; kl is only logged when != 0 (try 0.04)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--num-generations", type=int, default=8, help="completions per prompt (group size)")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--max-completion-length", type=int, default=384)
    ap.add_argument("--mask-truncated", action="store_true", help="exclude truncated completions from the loss (DAPO)")
    ap.add_argument("--load-in-4bit", action="store_true", help="QLoRA; default is 16-bit LoRA")
    ap.add_argument("--no-vllm", action="store_true", help="generate with Unsloth/transformers instead of vLLM (slower)")
    ap.add_argument("--no-standby", action="store_true", help="do not set UNSLOTH_VLLM_STANDBY=1")
    ap.add_argument("--gpu-mem", type=float, default=None, help="vLLM gpu_memory_utilization (default 0.85 standby, 0.5 without)")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--report-to", default="none", help="e.g. wandb or trackio")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def plan(args) -> dict:
    """Everything train.py would pass to Unsloth and TRL, as plain data (used by --dry-run and tests)."""
    use_vllm = not args.no_vllm
    standby = use_vllm and not args.no_standby
    gpu_mem = args.gpu_mem if args.gpu_mem is not None else (0.85 if standby else 0.5)
    run_name = args.run_name or f"{args.loss}-{args.prompt_style}"
    out = Path("runs") / run_name
    model_kwargs = dict(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        fast_inference=use_vllm,
        max_lora_rank=args.lora_rank,
        gpu_memory_utilization=gpu_mem,
    )
    peft_kwargs = dict(
        r=args.lora_rank,
        target_modules=LORA_TARGETS,
        lora_alpha=args.lora_rank * 2,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    config_kwargs = dict(
        output_dir=str(out),
        run_name=run_name,
        learning_rate=args.lr,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        logging_steps=1,
        # one optimizer step = prompts_per_step prompts x num_generations completions
        per_device_train_batch_size=args.num_generations,
        gradient_accumulation_steps=args.prompts_per_step,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        mask_truncated_completions=args.mask_truncated,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        use_vllm=use_vllm,
        log_completions=True,
        num_completions_to_print=2,
        report_to=args.report_to,
        seed=args.seed,
        **LOSSES[args.loss],
    )
    gen_batch = config_kwargs["per_device_train_batch_size"] * config_kwargs["gradient_accumulation_steps"]
    if gen_batch % args.num_generations:
        raise ValueError("generation batch must be a multiple of num_generations")
    return {"standby": standby, "out": str(out), "model": model_kwargs, "peft": peft_kwargs, "config": config_kwargs}


def main(argv=None) -> None:
    args = parse_args(argv)
    p = plan(args)
    rows = build_dataset_rows(load_rows(Path(args.data_dir) / "train.jsonl", args.train_limit), args.prompt_style)

    if args.dry_run:
        print(json.dumps({k: v for k, v in p.items()}, indent=2))
        print(f"\n{len(rows)} train rows. First prompt ({args.prompt_style}):")
        print(json.dumps(rows[0]["prompt"], indent=2, ensure_ascii=False))
        print("Gold:", rows[0]["answer"])
        steps_per_epoch = len(rows) / args.prompts_per_step
        print(f"\n{args.max_steps} steps = {args.max_steps * args.prompts_per_step} prompts "
              f"({args.max_steps / steps_per_epoch:.2f} epochs), "
              f"{args.max_steps * args.prompts_per_step * args.num_generations} completions.")
        return

    if p["standby"]:
        os.environ["UNSLOTH_VLLM_STANDBY"] = "1"  # must happen before `import unsloth`

    from unsloth import FastLanguageModel  # noqa: E402  (import order matters: Unsloth patches TRL)
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from diagnostics import Monitor, make_callback
    from rewards import REWARD_FUNCS

    model, tokenizer = FastLanguageModel.from_pretrained(**p["model"])
    model = FastLanguageModel.get_peft_model(model, **p["peft"])

    out = Path(p["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(p, indent=2))

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCS,
        args=GRPOConfig(**p["config"]),
        train_dataset=Dataset.from_list(rows),
        callbacks=[make_callback(Monitor(), out / "diag.jsonl")],
    )
    trainer.train()
    model.save_pretrained(str(out / "lora"))
    tokenizer.save_pretrained(str(out / "lora"))
    print(f"Saved LoRA adapter to {out / 'lora'}. Diagnostics: python diagnostics.py {out / 'diag.jsonl'}")


if __name__ == "__main__":
    main()
