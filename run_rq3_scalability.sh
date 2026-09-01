#!/usr/bin/env bash
# RQ3: graph-size scalability on nested DBLP subgraphs (citation path + tailed-square only).
# TOTAL 11 jobs will be launched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-RQ3_efficiency_scalability}"
NUM_SAMPLES="${NUM_SAMPLES:-30}"
SEED="${SEED:-2026}"
MAX_PARALLEL="${MAX_PARALLEL:-8}"

EXTRA_ARGS=()
if [[ "${EXTRACT_IF_MISSING:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--extract-if-missing)
fi
if [[ "${SKIP_COMPLETED:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-completed)
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--dry-run)
fi

exec "$PYTHON" run_scalability_graph_size.py \
  --output_root "$OUTPUT_ROOT" \
  --num_samples "$NUM_SAMPLES" \
  --seed "$SEED" \
  --max_parallel "$MAX_PARALLEL" \
  "${EXTRA_ARGS[@]}"
