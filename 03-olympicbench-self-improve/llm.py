"""One function to call the LLM that writes controllers: LiteLLM for API keys, or the local `claude` CLI.

LLM_MODEL in .env picks it:
  anthropic/claude-sonnet-5-5, openai/gpt-5.1, gemini/...   -> LiteLLM, needs that provider's API key
  claude-cli/sonnet, claude-cli/opus                        -> `claude -p`, uses your Claude plan
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def load_env() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")


def model_name() -> str:
    name = os.environ.get("LLM_MODEL", "").strip()
    if not name:
        raise SystemExit("Set LLM_MODEL in .env (see .env.example).")
    return name


def _as_text(prompt: str | list[dict[str, Any]]) -> str:
    """GEPA may pass chat messages; this project sends text only, so flatten them."""
    if isinstance(prompt, str):
        return prompt
    parts = []
    for msg in prompt:
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(c.get("text", "") for c in content if c.get("type") == "text")
    return "\n\n".join(parts)


def complete(prompt: str | list[dict[str, Any]], model: str | None = None, timeout_s: int = 900) -> str:
    model = model or model_name()
    text = _as_text(prompt)
    if model.startswith("claude-cli/"):
        cmd = ["claude", "-p", text, "--model", model.split("/", 1)[1], "--output-format", "text"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout_s)
        return out.stdout
    import litellm

    resp = litellm.completion(model=model, messages=[{"role": "user", "content": text}],
                              num_retries=3, drop_params=True, timeout=timeout_s)
    return resp.choices[0].message.content or ""
