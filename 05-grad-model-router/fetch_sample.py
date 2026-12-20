"""Download Grad's synthetic support traces (examples/support_traces.jsonl) at the pinned v0.7.0 commit.

96 records = 48 prompts x 2 models (qwen/qwen3-8b, qwen/qwen3-32b), each with a `resolved` score and
`metrics.cost_usd`. The file is synthetic (fictional "Example Co"). The checksum is verified. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "981d4c5b42d63e5cb48606da7bb4f3af9dfb9aad"  # tag v0.7.0
URL = f"https://raw.githubusercontent.com/Gradiated/grad/{COMMIT}/examples/support_traces.jsonl"
SHA256 = "fd46b325f5352dd77dd919939a1585b6f1dc7b89d65cc7ede68cfe8dd3aa7caf"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/support_traces.jsonl"))
    args = ap.parse_args()
    with urllib.request.urlopen(URL, timeout=30) as resp:
        body = resp.read()
    digest = hashlib.sha256(body).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch: expected {SHA256}, got {digest}; not saving")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)
    print(f"saved {len(body.splitlines())} records to {args.out} (sha256 ok)")


if __name__ == "__main__":
    main()
