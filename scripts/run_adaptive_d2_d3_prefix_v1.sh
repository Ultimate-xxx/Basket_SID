#!/usr/bin/env bash
set -euo pipefail

project=/data/xsh/TIGER-main
python=/data/xsh/conda_envs/TIGER/bin/python
run_root=/data/xsh/tiger_runs/adaptive_d2_d3_prefix_v1
output=${run_root}/zero_shot/seed_2025
prereg=${project}/configs/adaptive_d2_d3_prefix_v1.json
checkpoint=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_2025/best_model.pth
unique=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_2025/valid_budget_predictions.npz

mkdir -p "${output}" "${run_root}/logs"
cp "${prereg}" "${run_root}/preregistration.frozen.json"

common=(
  --dataset_path "${project}/data/Beauty"
  --code_path "${project}/data/Beauty/Beauty_t5_rqvae.npy"
  --checkpoint_path "${checkpoint}"
  --unique_budget_predictions "${unique}"
  --preregistration "${prereg}"
  --output_dir "${output}"
  --seed 2025
)

"${python}" "${project}/model/adaptive_d2_d3_v1.py" \
  --mode score_shard --shard_id 0 --num_shards 2 --device cuda:0 "${common[@]}" \
  > "${run_root}/logs/shard_0.log" 2>&1 &
shard_0_pid=$!

"${python}" "${project}/model/adaptive_d2_d3_v1.py" \
  --mode score_shard --shard_id 1 --num_shards 2 --device cuda:1 "${common[@]}" \
  > "${run_root}/logs/shard_1.log" 2>&1 &
shard_1_pid=$!

wait "${shard_0_pid}"
wait "${shard_1_pid}"

"${python}" "${project}/model/adaptive_d2_d3_v1.py" \
  --mode finalize --num_shards 2 --device cpu "${common[@]}" \
  > "${run_root}/logs/finalize.log" 2>&1
