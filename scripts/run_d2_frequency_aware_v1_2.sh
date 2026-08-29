#!/usr/bin/env bash
set -euo pipefail

project=/data/xsh/TIGER-main
python=/data/xsh/conda_envs/TIGER/bin/python
run_root=/data/xsh/tiger_runs/d2_frequency_aware_v1.2
output_root=${run_root}/zero_sweep/seed_2025
checkpoint=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_2025/best_model.pth
unique_predictions=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_2025/valid_budget_predictions.npz
prereg=${project}/configs/d2_frequency_aware_v1_2.json

mkdir -p "${output_root}" "${run_root}/logs"
cp "${prereg}" "${run_root}/preregistration.frozen.json"

run_one() {
  local lambda_f=$1
  local device=$2
  local tag=${lambda_f/./_}
  "${python}" "${project}/model/basket_frequency_aware_v1_2.py" \
    --mode single_lambda \
    --frequency_lambda "${lambda_f}" \
    --dataset_path "${project}/data/Beauty" \
    --code_path "${project}/data/Beauty/Beauty_t5_rqvae.npy" \
    --checkpoint_path "${checkpoint}" \
    --unique_budget_predictions "${unique_predictions}" \
    --preregistration "${prereg}" \
    --output_dir "${output_root}" \
    --seed 2025 \
    --device "${device}" \
    --infer_size 96 \
    --candidate_infer_size 32 \
    > "${run_root}/logs/lambda_f_${tag}.log" 2>&1
}

run_one 0.1 cuda:0 &
pid_01=$!
run_one 0.25 cuda:1 &
pid_025=$!
wait "${pid_01}"
wait "${pid_025}"

run_one 0.5 cuda:0 &
pid_05=$!
run_one 0.75 cuda:1 &
pid_075=$!
wait "${pid_05}"
wait "${pid_075}"

"${python}" "${project}/model/basket_frequency_aware_v1_2.py" \
  --mode finalize_sweep \
  --dataset_path "${project}/data/Beauty" \
  --code_path "${project}/data/Beauty/Beauty_t5_rqvae.npy" \
  --checkpoint_path "${checkpoint}" \
  --unique_budget_predictions "${unique_predictions}" \
  --preregistration "${prereg}" \
  --output_dir "${output_root}" \
  --seed 2025 \
  > "${run_root}/logs/finalize.log" 2>&1
