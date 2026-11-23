#!/usr/bin/env bash
# RQ1: key samplers on every hypothesis in test_hypotheses.json, up to 5% node budget.
# TOTAL 15 jobs will be launched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

command -v jq >/dev/null 2>&1 || {
  echo "jq is required to read test_hypotheses.json" >&2
  exit 1
}

export MAX_BUDGET_RATIO="${MAX_BUDGET_RATIO:-0.05}"
PYTHON="${PYTHON:-python3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-RQ1_key_samplers}"
NUM_SAMPLES="${NUM_SAMPLES:-30}"
SEED="${SEED:-2026}"
DRY_RUN="${DRY_RUN:-0}"
HYPOTHESES_JSON="${HYPOTHESES_JSON:-test_hypotheses.json}"

KEY_METHODS=(ANTS) # FrontierS RW_Starter SBS ShortestPathS
PATH_EXTRA=(PHASE_OPT_ST)

job_count=0
while IFS= read -r hypo; do
  dataset=$(jq -r --arg h "$hypo" '.hypotheses[$h].dataset' "$HYPOTHESES_JSON")
  pattern=$(jq -c --arg h "$hypo" '.hypotheses[$h].pattern' "$HYPOTHESES_JSON")
  ptype=$(jq -r --arg h "$hypo" '.hypotheses[$h].pattern | to_entries[0].value.type' "$HYPOTHESES_JSON")

  methods=("${KEY_METHODS[@]}")
  if [[ "$ptype" == "path" ]]; then
    methods+=("${PATH_EXTRA[@]}")
  fi

  for method in "${methods[@]}"; do
    job_count=$((job_count + 1))
    out="${OUTPUT_ROOT}/results_${method}"
    label="${hypo}/${method}"

    if [[ "$DRY_RUN" == "1" ]]; then
      echo "DRY_RUN ${label}"
      continue
    fi

    echo "[run] ${label}"
    "$PYTHON" main.py \
      --dataset "$dataset" \
      --sampling_methods "$method" \
      --hypothesis_pattern "$pattern" \
      --output_folder "$out" \
      --num_samples "$NUM_SAMPLES" \
      --seed "$SEED"
  done
done < <(jq -r '.hypotheses | keys[]' "$HYPOTHESES_JSON" | sort)

echo "RQ1 key samplers: ${job_count} jobs, MAX_BUDGET_RATIO=${MAX_BUDGET_RATIO}"
