#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/xsh/TIGER-main}"
PYTHON_BIN="${PYTHON_BIN:-/data/xsh/conda_envs/TIGER/bin/python}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/Beauty}"
V1_ROOT="${V1_ROOT:-/data/xsh/tiger_runs/semantic_basket_v1}"
RUN_ROOT="${RUN_ROOT:-/data/xsh/tiger_runs/d2_cost_aware_v1.1}"
DEVICE="${DEVICE:-cuda:0}"
PREREG="${PROJECT_DIR}/configs/d2_cost_aware_v1_1.json"

mkdir -p "${RUN_ROOT}/zero_sweep/seed_2025" \
  "${RUN_ROOT}/finetune/seed_2025" \
  "${RUN_ROOT}/reports"

cd "${PROJECT_DIR}/model"

if [[ ! -f "${RUN_ROOT}/zero_sweep/seed_2025/zero_sweep_decision.json" ]]; then
  "${PYTHON_BIN}" basket_cost_aware_v1_1.py \
    --mode zero_sweep \
    --dataset_path "${DATA_DIR}" \
    --code_path "${DATA_DIR}/Beauty_t5_rqvae.npy" \
    --checkpoint_path "${V1_ROOT}/unique/seed_2025/best_model.pth" \
    --unique_budget_predictions \
      "${V1_ROOT}/unique/seed_2025/valid_budget_predictions.npz" \
    --preregistration "${PREREG}" \
    --output_dir "${RUN_ROOT}/zero_sweep/seed_2025" \
    --seed 2025 \
    --device "${DEVICE}" \
    --infer_size 96 \
    --candidate_infer_size 32
fi

decision="${RUN_ROOT}/zero_sweep/seed_2025/zero_sweep_decision.json"
if ! "${PYTHON_BIN}" -c \
  'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1], encoding="utf-8"))["passed"] else 1)' \
  "${decision}"; then
  echo "No lambda passed. Stop before fine-tuning and test evaluation."
  echo "Next preregistered branch: adaptive_d2_d3_prefix_v1."
  exit 0
fi

if [[ ! -f "${RUN_ROOT}/finetune/seed_2025/valid_report.json" ]]; then
  "${PYTHON_BIN}" basket_cost_aware_v1_1.py \
    --mode finetune \
    --dataset_path "${DATA_DIR}" \
    --code_path "${DATA_DIR}/Beauty_t5_rqvae.npy" \
    --checkpoint_path "${V1_ROOT}/unique/seed_2025/best_model.pth" \
    --unique_budget_predictions \
      "${V1_ROOT}/unique/seed_2025/valid_budget_predictions.npz" \
    --preregistration "${PREREG}" \
    --zero_decision "${decision}" \
    --output_dir "${RUN_ROOT}/finetune/seed_2025" \
    --seed 2025 \
    --device "${DEVICE}" \
    --infer_size 96 \
    --candidate_infer_size 32
fi

echo "Validation-only v1.1 sequence completed. The test split remains locked."
