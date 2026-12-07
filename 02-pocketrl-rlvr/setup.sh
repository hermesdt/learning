#!/usr/bin/env bash
# Clone PocketRL at a pinned commit into vendor/ (not committed) and install it into .venv.
#
#   ./setup.sh cpu    # any machine: level 0 (toy run on CPU)
#   ./setup.sh mac    # Apple Silicon (native backend, device mps)
#   ./setup.sh cuda   # NVIDIA GPU: PyTorch for CUDA 12.8 (needed on RTX 5090) + vLLM
set -euo pipefail

TARGET="${1:-cpu}"
POCKETRL_REPO="https://github.com/dualverse-ai/pocketrl.git"
POCKETRL_COMMIT="ab1aa2da0af22f4ac75e579440e7b3b205a6e38d"  # main on 2026-12-04, the version this project was written against
cd "$(dirname "$0")"

if [[ ! -d vendor/pocketrl/.git ]]; then
  git clone "$POCKETRL_REPO" vendor/pocketrl
fi
git -C vendor/pocketrl fetch --quiet origin
git -C vendor/pocketrl checkout --quiet "$POCKETRL_COMMIT"

python3 -m venv .venv
.venv/bin/pip install --upgrade pip

case "$TARGET" in
  cpu|mac)
    .venv/bin/pip install -e "vendor/pocketrl[math]"
    ;;
  cuda)
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
    .venv/bin/pip install -e "vendor/pocketrl[math,vllm]"
    ;;
  *)
    echo "Usage: $0 [cpu|mac|cuda]" >&2
    exit 2
    ;;
esac

.venv/bin/pocketrl --help >/dev/null && echo "PocketRL installed. Activate with: source .venv/bin/activate"
