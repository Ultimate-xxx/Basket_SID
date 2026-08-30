#!/usr/bin/env bash
set -euo pipefail

project=/data/xsh/TIGER-main
python=/data/xsh/conda_envs/TIGER/bin/python
torchrun=/data/xsh/conda_envs/TIGER/bin/torchrun
run_root=/data/xsh/tiger_runs/d2_local_kmeans_v1.3
mapping=${run_root}/mapping
seed=2025
seed_dir=${run_root}/finetune/seed_${seed}
prereg=${project}/configs/d2_local_kmeans_v1_3.json
residual=${mapping}/residual_rq2.npy
local_codes=${mapping}/uid_to_local_sid.npy
unique_root=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_${seed}

mkdir -p "${mapping}" "${seed_dir}" "${run_root}/logs"
cp "${prereg}" "${run_root}/preregistration.frozen.json"

"${python}" "${project}/model/local_kmeans_v1_3.py" \
  --mode export_residual \
  --preregistration "${prereg}" \
  --residual_path "${residual}" \
  --output_dir "${mapping}" \
  --device cuda:0 \
  > "${run_root}/logs/export_residual.log" 2>&1

"${python}" "${project}/model/local_kmeans_v1_3.py" \
  --mode build_mapping \
  --preregistration "${prereg}" \
  --residual_path "${residual}" \
  --output_dir "${mapping}" \
  --device cpu \
  > "${run_root}/logs/build_mapping.log" 2>&1

"${python}" -c "import json; p=json.load(open('${mapping}/mapping_report.json')); assert p['offline_gate']['passed'], p['offline_gate']"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-0,1}" "${torchrun}" --standalone --nproc_per_node=2 \
  "${project}/model/local_kmeans_train_v1_3.py" \
  --mode train \
  --preregistration "${prereg}" \
  --mapping_dir "${mapping}" \
  --dataset_path "${project}/data/Beauty" \
  --code_path "${local_codes}" \
  --unique_code_path "${project}/data/Beauty/Beauty_t5_rqvae.npy" \
  --initial_checkpoint "${unique_root}/best_model.pth" \
  --unique_budget_predictions "${unique_root}/valid_budget_predictions.npz" \
  --output_dir "${seed_dir}" \
  --seed "${seed}" \
  > "${run_root}/logs/train_seed_${seed}.log" 2>&1
