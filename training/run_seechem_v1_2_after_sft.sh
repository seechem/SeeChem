#!/usr/bin/env bash

set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${TRAIN_RUN:?Set TRAIN_RUN to the finalized SFT checkpoint directory}"
: "${TRAIN_LOG:?Set TRAIN_LOG to the SFT training log}"
: "${EVAL_ROOT:?Set EVAL_ROOT to the evaluation output directory}"
: "${PAYLOAD:?Set PAYLOAD to the evaluation JSONL}"
: "${SCORING:?Set SCORING to the scoring metadata JSON}"
: "${BASE_MODEL:?Set BASE_MODEL to the local base checkpoint directory}"
PY="${PY:-python3}"
RUNNER="$CODE_ROOT/evaluation/inference/run_vlm_seechem_eval.py"
SCORER="$CODE_ROOT/evaluation/scoring/score_mixed_outputs.py"
SFT_MODEL="$TRAIN_RUN"
STATUS="$EVAL_ROOT/reports/orchestrator_status.json"
TMPDIR="${TMPDIR:-$EVAL_ROOT/tmp}"

mkdir -p "$EVAL_ROOT/runs" "$EVAL_ROOT/reports" "$EVAL_ROOT/logs"
mkdir -p "$TMPDIR"
export TMPDIR
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

write_status() {
  local state="$1"
  local detail="$2"
  local temporary="$STATUS.tmp"
  jq -n \
    --arg state "$state" \
    --arg detail "$detail" \
    --arg updated_at "$(date --iso-8601=seconds)" \
    --arg benchmark "SeeChem-v1.2-final" \
    --arg payload "$PAYLOAD" \
    --arg payload_sha256 "$(sha256sum "$PAYLOAD" | awk '{print $1}')" \
    --arg runner_sha256 "$(sha256sum "$RUNNER" | awk '{print $1}')" \
    --arg scorer_sha256 "$(sha256sum "$SCORER" | awk '{print $1}')" \
    '{state:$state,detail:$detail,updated_at:$updated_at,benchmark:$benchmark,payload:$payload,payload_sha256:$payload_sha256,runner_sha256:$runner_sha256,scorer_sha256:$scorer_sha256,protocol:{seed:20260716,temperature:0.0,top_p:1.0,do_sample:false,max_new_tokens:512,visual_control:"normal",thinking_mode:"processor_default",demonstrations:false,cot_prompting:false,chemical_tools:false}}' \
    > "$temporary"
  mv "$temporary" "$STATUS"
}

audit_predictions() {
  local predictions="$1"
  local rows unique errors
  rows=$(wc -l < "$predictions")
  unique=$(jq -r '.sample_id // empty' "$predictions" | sort -u | wc -l)
  errors=$(jq -c 'select(.inference_error != null)' "$predictions" | wc -l)
  test "$rows" -eq 5421
  test "$unique" -eq 5421
  test "$errors" -eq 0
}

run_model() {
  local key="$1"
  local model="$2"
  local run_dir="$EVAL_ROOT/runs/$key"
  local predictions="$run_dir/predictions.jsonl"
  local state="$run_dir/state.json"
  local log="$EVAL_ROOT/logs/$key.log"
  local score_dir="$run_dir/scoring"

  mkdir -p "$run_dir" "$score_dir"
  if [[ -s "$predictions" && -s "$score_dir/metrics_summary.json" ]]; then
    audit_predictions "$predictions"
    return 0
  fi
  write_status "running_$key" "Running complete 5,421-item normal-image inference."
  if ! "$PY" "$RUNNER" \
    --payload "$PAYLOAD" \
    --output "$predictions" \
    --state "$state" \
    --model "$model" \
    --mode full \
    --visual-control normal \
    --max-new-tokens 512 \
    --device-map single \
    --seed 20260716 \
    >> "$log" 2>&1; then
    write_status "failed_$key" "Inference process exited non-zero; inspect the model log."
    exit 30
  fi
  audit_predictions "$predictions"
  if ! "$PY" "$SCORER" \
    --outputs "$predictions" \
    --scoring "$SCORING" \
    --out-dir "$score_dir" \
    >> "$log" 2>&1; then
    write_status "failed_scoring_$key" "Deterministic scorer exited non-zero."
    exit 31
  fi
  test -s "$score_dir/metrics_summary.json"
}

write_status "waiting_for_training_finalize" "Waiting for the SFT process tree and final model save; internal validation is not the benchmark result."
if [[ -n "${TRAIN_PROCESS_PATTERN:-}" ]]; then
  while pgrep -f -- "$TRAIN_PROCESS_PATTERN" >/dev/null; do
    sleep 30
  done
fi

required_training_files=(
  "$TRAIN_RUN/model.safetensors"
  "$TRAIN_RUN/config.json"
  "$TRAIN_RUN/processor_config.json"
  "$TRAIN_RUN/tokenizer.json"
  "$TRAIN_RUN/train_results.json"
  "$TRAIN_RUN/eval_results.json"
)
for path in "${required_training_files[@]}"; do
  if [[ ! -s "$path" ]]; then
    write_status "blocked_training_finalize_incomplete" "Missing final training artifact: $path"
    exit 20
  fi
done
if tail -n 20000 "$TRAIN_LOG" | grep -Eq 'Traceback|CUDA out of memory|NCCL.*(error|failed)|Killed|No space left on device'; then
  write_status "blocked_training_error_detected" "A fatal signature was found in the training log."
  exit 21
fi

write_status "training_finalized" "Final SFT artifacts passed the pre-evaluation gate."
run_model "base_qwen3vl4b_mt512_seed20260716" "$BASE_MODEL"
run_model "sft_scale100k_qwen3vl4b_mt512_seed20260716" "$SFT_MODEL"
write_status "complete" "Base and SFT models both completed 5,421/5,421 with zero inference errors and deterministic scoring artifacts."
