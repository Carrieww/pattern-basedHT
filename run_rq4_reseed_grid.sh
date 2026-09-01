#!/usr/bin/env bash
# RQ4: ANTS reseed-probability sensitivity on all hypotheses, up to 5% node budget.
# TOTAL 12 jobs will be launched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

command -v jq >/dev/null 2>&1 || {
  echo "jq is required to read test_hypotheses.json" >&2
  exit 1
}

export MAX_BUDGET_RATIO="${MAX_BUDGET_RATIO:-0.05}"
PYTHON="${PYTHON:-python3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-RQ4_reseeding/sensitivity_reseeding}"
NUM_SAMPLES="${NUM_SAMPLES:-30}"
SEED="${SEED:-2026}"
DRY_RUN="${DRY_RUN:-0}"
HYPOTHESES_JSON="${HYPOTHESES_JSON:-test_hypotheses.json}"

# token reseed_probability
RESEED_TOKENS=(0) # 0p25 0p5 0p75 1)
RESEED_PROBS=(0.0) # 0.25 0.5 0.75 1.0)

job_count=0
while IFS= read -r hypo; do
  dataset=$(jq -r --arg h "$hypo" '.hypotheses[$h].dataset' "$HYPOTHESES_JSON")
  pattern=$(jq -c --arg h "$hypo" '.hypotheses[$h].pattern' "$HYPOTHESES_JSON")

  for i in "${!RESEED_TOKENS[@]}"; do
    token="${RESEED_TOKENS[$i]}"
    prob="${RESEED_PROBS[$i]}"
    job_count=$((job_count + 1))
    out="${OUTPUT_ROOT}/reseed_${token}"
    label="reseed_${token}/${hypo}"

    if [[ "$DRY_RUN" == "1" ]]; then
      echo "DRY_RUN ${label}"
      continue
    fi

    echo "[run] ${label}"
    "$PYTHON" main.py \
      --dataset "$dataset" \
      --sampling_methods ANTS \
      --hypothesis_pattern "$pattern" \
      --output_folder "$out" \
      --num_samples "$NUM_SAMPLES" \
      --seed "$SEED" \
      --sis_reseed_probability "$prob"
  done
done < <(jq -r '.hypotheses | keys[]' "$HYPOTHESES_JSON" | sort)

echo "RQ4 reseed grid: ${job_count} jobs, MAX_BUDGET_RATIO=${MAX_BUDGET_RATIO}"
