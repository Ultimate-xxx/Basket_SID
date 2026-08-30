#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/xsh/TIGER-main}"
PYTHON_BIN="${PYTHON_BIN:-/data/xsh/conda_envs/TIGER/bin/python}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/Beauty}"
RUN_ROOT="${RUN_ROOT:-/data/xsh/tiger_runs/semantic_basket_v1}"
CODE_PATH="${CODE_PATH:-${DATA_DIR}/Beauty_t5_rqvae.npy}"
DEVICE="${DEVICE:-cuda:0}"

mkdir -p \
  "${RUN_ROOT}/unique" \
  "${RUN_ROOT}/d2_zero" \
  "${RUN_ROOT}/d2_finetune" \
  "${RUN_ROOT}/reports/offline" \
  "${RUN_ROOT}/reports/final"

check_gate() {
  local report_path="$1"
  local dotted_key="$2"
  "${PYTHON_BIN}" - "${report_path}" "${dotted_key}" <<'PY'
import json
import sys

path, dotted = sys.argv[1:]
with open(path, "r", encoding="utf-8") as handle:
    value = json.load(handle)
for key in dotted.split("."):
    value = value[key]
if value is not True:
    raise SystemExit(f"Gate failed: {path}:{dotted}={value!r}")
print(f"Gate passed: {path}:{dotted}")
PY
}

cd "${PROJECT_DIR}/model"

# Offline granularity lower bound (d1) and the formal d2 structural gate.
for depth in 1 2; do
  if [[ ! -f "${RUN_ROOT}/reports/offline/d${depth}/stats.json" ]]; then
    "${PYTHON_BIN}" semantic_basket.py \
      --code_path "${CODE_PATH}" \
      --item_embedding_path "${DATA_DIR}/item_emb.parquet" \
      --metadata_path "${DATA_DIR}/Beauty_metadata.json" \
      --item_mapping_path "${DATA_DIR}/item_mapping.npy" \
      --dataset_path "${DATA_DIR}" \
      --output_dir "${RUN_ROOT}/reports/offline/d${depth}" \
      --sid_depth "${depth}" \
      --random_seeds $(seq 0 99)
  fi
done
check_gate "${RUN_ROOT}/reports/offline/d2/stats.json" \
  "eligible_for_generator_experiments"

run_seed() {
  local seed="$1"
  local unique_dir="${RUN_ROOT}/unique/seed_${seed}"
  local zero_dir="${RUN_ROOT}/d2_zero/seed_${seed}"
  local finetune_dir="${RUN_ROOT}/d2_finetune/seed_${seed}"
  mkdir -p "${unique_dir}" "${zero_dir}" "${finetune_dir}"

  if [[ ! -f "${unique_dir}/valid_report.json" ]]; then
    "${PYTHON_BIN}" basket_v1.py \
    --mode train_unique \
    --dataset_path "${DATA_DIR}" \
    --code_path "${CODE_PATH}" \
    --output_dir "${unique_dir}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    --seed "${seed}" \
      --device "${DEVICE}"
  fi
  check_gate "${unique_dir}/valid_report.json" "baseline_gate.passed"

  if [[ ! -f "${zero_dir}/valid_report.json" ]]; then
    "${PYTHON_BIN}" basket_v1.py \
    --mode zero_shot \
    --dataset_path "${DATA_DIR}" \
    --code_path "${CODE_PATH}" \
    --checkpoint_path "${unique_dir}/best_model.pth" \
    --offline_stats "${RUN_ROOT}/reports/offline/d2/stats.json" \
    --unique_budget_predictions "${unique_dir}/valid_budget_predictions.npz" \
    --output_dir "${zero_dir}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    --split valid \
    --seed "${seed}" \
      --device "${DEVICE}"
  fi
  check_gate "${zero_dir}/valid_report.json" "admission_gate.passed"

  if [[ ! -f "${finetune_dir}/valid_report.json" ]]; then
    "${PYTHON_BIN}" basket_v1.py \
    --mode finetune \
    --dataset_path "${DATA_DIR}" \
    --code_path "${CODE_PATH}" \
    --checkpoint_path "${unique_dir}/best_model.pth" \
    --unique_budget_predictions "${unique_dir}/valid_budget_predictions.npz" \
    --zero_shot_report "${zero_dir}/valid_report.json" \
    --zero_shot_per_sample "${zero_dir}/valid_per_sample.npz" \
    --output_dir "${finetune_dir}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    --seed "${seed}" \
      --device "${DEVICE}"
  fi
  check_gate "${finetune_dir}/valid_report.json" "validation_gate.checks.passed"

  # Locked test evaluation starts only after all validation gates pass.
  if [[ ! -f "${unique_dir}/test_report.json" ]]; then
    "${PYTHON_BIN}" basket_v1.py \
    --mode evaluate_unique \
    --dataset_path "${DATA_DIR}" \
    --code_path "${CODE_PATH}" \
    --checkpoint_path "${unique_dir}/best_model.pth" \
    --output_dir "${unique_dir}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    --split test \
    --seed "${seed}" \
      --device "${DEVICE}"
  fi

  if [[ ! -f "${zero_dir}/test_report.json" ]]; then
    "${PYTHON_BIN}" basket_v1.py \
    --mode zero_shot \
    --dataset_path "${DATA_DIR}" \
    --code_path "${CODE_PATH}" \
    --checkpoint_path "${unique_dir}/best_model.pth" \
    --offline_stats "${RUN_ROOT}/reports/offline/d2/stats.json" \
    --unique_budget_predictions "${unique_dir}/test_budget_predictions.npz" \
    --output_dir "${zero_dir}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    --split test \
    --seed "${seed}" \
      --device "${DEVICE}"
  fi

  if [[ ! -f "${finetune_dir}/test_report.json" ]]; then
    "${PYTHON_BIN}" basket_v1.py \
    --mode evaluate_finetune \
    --dataset_path "${DATA_DIR}" \
    --code_path "${CODE_PATH}" \
    --checkpoint_path "${finetune_dir}/best_model.pth" \
    --unique_budget_predictions "${unique_dir}/test_budget_predictions.npz" \
    --zero_shot_per_sample "${zero_dir}/test_per_sample.npz" \
    --output_dir "${finetune_dir}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    --split test \
    --seed "${seed}" \
      --device "${DEVICE}"
  fi
  check_gate "${finetune_dir}/test_report.json" "test_gate.checks.passed"
}

# Seed 2025 is the preregistered Go/No-Go run. Later seeds run only after it passes.
run_seed 2025
run_seed 2026
run_seed 2027

"${PYTHON_BIN}" summarize_v1.py \
  --run_root "${RUN_ROOT}" \
  --output "${RUN_ROOT}/reports/final/multiseed_summary.json"

echo "Semantic Basket v1 completed: ${RUN_ROOT}/reports/final/multiseed_summary.json"
