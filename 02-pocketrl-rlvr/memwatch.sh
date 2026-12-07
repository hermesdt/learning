#!/usr/bin/env bash
# Record GPU memory once per second while a command runs, then print the peak.
# PocketRL's metrics.jsonl has no memory field, so this is how to compare actgra vs dense.
#
#   ./memwatch.sh runs/mem-actgra.csv -- pocketrl train paper-1.5b --gpus 1 --updates 5 --output runs/mem-actgra
set -euo pipefail

OUT="$1"; shift
[[ "${1:-}" == "--" ]] && shift
mkdir -p "$(dirname "$OUT")"

nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -l 1 > "$OUT" &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT

status=0
"$@" || status=$?

kill $WATCH 2>/dev/null || true
peak=$(awk -F', ' '{ if ($3 > max) max = $3 } END { print max + 0 }' "$OUT")
echo "Peak GPU memory: ${peak} MiB ($(awk -v m="$peak" 'BEGIN { printf "%.1f", m / 1024 }') GiB). Samples in $OUT"
exit $status
