#!/usr/bin/env bash
# Clone Reef at the commit that this project was checked against, into vendor/, with its own Python 3.12 environment.
set -euo pipefail
cd "$(dirname "$0")"

REEF_COMMIT=45944bf8aafd0ef7f2881fc9a96d12233bb58226  # main on 2026-12-27; `reef-infra` on PyPI has no examples

command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
git lfs version >/dev/null 2>&1 || {
  echo "Install git-lfs first (apt install git-lfs / brew install git-lfs): Reef stores artifacts with it." >&2
  exit 1
}

if [ ! -d vendor/reef/.git ]; then
  git init -q vendor/reef
  git -C vendor/reef remote add origin https://github.com/Human-Agent-Society/reef.git
fi
git -C vendor/reef fetch -q --depth 1 origin "$REEF_COMMIT"
git -C vendor/reef checkout -q --detach "$REEF_COMMIT"

cd vendor/reef
[ -d .venv ] || uv venv -q --python 3.12
# `datasets` is only for the AIME tasks.
uv pip install -q -e . datasets
.venv/bin/reef --version
