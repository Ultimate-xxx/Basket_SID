#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/data/xsh/TIGER-main"
PYTHON_BIN="/data/xsh/conda_envs/TIGER/bin/python"
DATA_DIR="${PROJECT_DIR}/data/Beauty"
V1_ROOT="/data/xsh/tiger_runs/semantic_basket_v1"
RUN_ROOT="/data/xsh/tiger_runs/d2_cost_aware_v1.1"
ZERO_DIR="${RUN_ROOT}/zero_sweep/seed_2025"
DECISION="${ZERO_DIR}/zero_sweep_decision.json"

for report in \
  "${ZERO_DIR}/lambda_0_75/valid_report.json" \
  "${ZERO_DIR}/lambda_1_00/valid_report.json"; do
  while [[ ! -f "${report}" ]]; do
    sleep 10
  done
done

cd "${PROJECT_DIR}/model"
"${PYTHON_BIN}" basket_cost_aware_v1_1.py \
  --mode finalize_sweep \
  --dataset_path "${DATA_DIR}" \
  --code_path "${DATA_DIR}/Beauty_t5_rqvae.npy" \
  --checkpoint_path "${V1_ROOT}/unique/seed_2025/best_model.pth" \
  --unique_budget_predictions \
    "${V1_ROOT}/unique/seed_2025/valid_budget_predictions.npz" \
  --preregistration "${PROJECT_DIR}/configs/d2_cost_aware_v1_1.json" \
  --output_dir "${ZERO_DIR}" \
  --seed 2025 \
  --device cuda:0

if ! "${PYTHON_BIN}" -c \
  'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1], encoding="utf-8"))["passed"] else 1)' \
  "${DECISION}"; then
  echo "No lambda passed; fine-tuning and test evaluation remain blocked."
  echo "Next branch: adaptive_d2_d3_prefix_v1."
  exit 0
fi

"${PYTHON_BIN}" basket_cost_aware_v1_1.py \
  --mode finetune \
  --dataset_path "${DATA_DIR}" \
  --code_path "${DATA_DIR}/Beauty_t5_rqvae.npy" \
  --checkpoint_path "${V1_ROOT}/unique/seed_2025/best_model.pth" \
  --unique_budget_predictions \
    "${V1_ROOT}/unique/seed_2025/valid_budget_predictions.npz" \
  --preregistration "${PROJECT_DIR}/configs/d2_cost_aware_v1_1.json" \
  --zero_decision "${DECISION}" \
  --output_dir "${RUN_ROOT}/finetune/seed_2025" \
  --seed 2025 \
  --device cuda:0 \
  --infer_size 96 \
  --candidate_infer_size 32

echo "Parallel sweep finalized; validation-only branch completed."
