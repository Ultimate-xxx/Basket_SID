#!/usr/bin/env bash
set -euo pipefail

project=/data/xsh/TIGER-main
python=/data/xsh/conda_envs/TIGER/bin/python
torchrun=/data/xsh/conda_envs/TIGER/bin/torchrun
run_root=/data/xsh/tiger_runs/dual_component_v1.4
prereg=${project}/configs/dual_component_v1_4.json
mapping=${run_root}/collaborative_mapping
lightgcn=${run_root}/lightgcn
collab_seed=${run_root}/collaborative_generator/seed_2025
semantic_decode=${run_root}/semantic_generator/seed_2025
dual_seed=${run_root}/dual_fusion/seed_2025
frozen=${run_root}/frozen_inputs

semantic_mapping=/data/xsh/tiger_runs/d2_local_kmeans_v1.3/mapping/uid_to_local_sid.npy
semantic_mapping_report=/data/xsh/tiger_runs/d2_local_kmeans_v1.3/mapping/mapping_report.json
semantic_checkpoint=/data/xsh/tiger_runs/d2_local_kmeans_v1.3/finetune/seed_2025/best_model.pth
unique_checkpoint=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_2025/best_model.pth
unique_predictions=/data/xsh/tiger_runs/semantic_basket_v1/unique/seed_2025/valid_budget_predictions.npz
unique_codes=${project}/data/Beauty/Beauty_t5_rqvae.npy
collab_codes=${mapping}/uid_to_collaborative_sid.npy

mkdir -p "${mapping}" "${lightgcn}" "${collab_seed}" "${semantic_decode}" \
  "${dual_seed}" "${frozen}/semantic" "${run_root}/logs"
cp "${prereg}" "${run_root}/preregistration.frozen.json"
cp "${project}/configs/d2_local_kmeans_v1_3.json" "${frozen}/semantic/"
cp "${semantic_mapping}" "${frozen}/semantic/"
cp "${semantic_mapping_report}" "${frozen}/semantic/"
sha256sum "${run_root}/preregistration.frozen.json" "${frozen}/semantic/"* \
  > "${frozen}/SHA256SUMS"

CUDA_VISIBLE_DEVICES=0 "${python}" "${project}/model/collaborative_basket_v1_4.py" \
  --mode train_lightgcn \
  --preregistration "${prereg}" \
  --output_dir "${lightgcn}" \
  --device cuda:0 \
  > "${run_root}/logs/lightgcn_seed_2025.log" 2>&1

"${python}" "${project}/model/collaborative_basket_v1_4.py" \
  --mode build_mapping \
  --preregistration "${prereg}" \
  --embedding_path "${lightgcn}/lightgcn_item_embeddings.npy" \
  --output_dir "${mapping}" \
  --device cpu \
  > "${run_root}/logs/collaborative_mapping.log" 2>&1

"${python}" -c "import json; p=json.load(open('${mapping}/mapping_report.json')); assert p['offline_gate']['passed'], p['offline_gate']"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-0,1}" "${torchrun}" --standalone --nproc_per_node=2 \
  "${project}/model/collaborative_train_v1_4.py" \
  --mode smoke \
  --preregistration "${prereg}" \
  --mapping_dir "${mapping}" \
  --dataset_path "${project}/data/Beauty" \
  --code_path "${collab_codes}" \
  --unique_code_path "${unique_codes}" \
  --initial_checkpoint "${unique_checkpoint}" \
  --unique_budget_predictions "${unique_predictions}" \
  --output_dir "${run_root}/smoke" \
  --seed 2025 \
  > "${run_root}/logs/collaborative_smoke.log" 2>&1

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-0,1}" "${torchrun}" --standalone --nproc_per_node=2 \
  "${project}/model/collaborative_train_v1_4.py" \
  --mode train \
  --preregistration "${prereg}" \
  --mapping_dir "${mapping}" \
  --dataset_path "${project}/data/Beauty" \
  --code_path "${collab_codes}" \
  --unique_code_path "${unique_codes}" \
  --initial_checkpoint "${unique_checkpoint}" \
  --unique_budget_predictions "${unique_predictions}" \
  --output_dir "${collab_seed}" \
  --seed 2025 \
  > "${run_root}/logs/collaborative_train_seed_2025.log" 2>&1

CUDA_VISIBLE_DEVICES=0 "${python}" "${project}/model/component_decode_v1_4.py" \
  --dataset_path "${project}/data/Beauty" \
  --code_path "${semantic_mapping}" \
  --checkpoint_path "${semantic_checkpoint}" \
  --expected_code_sha256 f11c17bddfac0bae5ecbda816acc89a32e813fba10d53ccc69cd3a4a11862960 \
  --expected_checkpoint_sha256 009e3b04e0e8da39bb159960217470488ad90e63dba1a60cb18d9bd47b4b175d \
  --output_dir "${semantic_decode}" \
  --split valid \
  --device cuda:0 \
  > "${run_root}/logs/semantic_decode_seed_2025.log" 2>&1

"${python}" "${project}/model/dual_fusion_v1_4.py" \
  --preregistration "${prereg}" \
  --semantic_code_path "${semantic_mapping}" \
  --collaborative_code_path "${collab_codes}" \
  --unique_code_path "${unique_codes}" \
  --semantic_predictions "${semantic_decode}/valid_budget_predictions.npz" \
  --collaborative_predictions "${collab_seed}/valid_budget_predictions.npz" \
  --unique_predictions "${unique_predictions}" \
  --output_dir "${dual_seed}" \
  --split valid \
  > "${run_root}/logs/dual_fusion_seed_2025.log" 2>&1

"${python}" -c "import json; p=json.load(open('${dual_seed}/valid_dual_report.json')); print(json.dumps(p['validation_gate'], indent=2))"

mkdir -p /data/xsh/tiger_runs/archives
tar -czf /data/xsh/tiger_runs/archives/dual_component_v1.4_seed2025_validation.tar.gz \
  -C /data/xsh/tiger_runs dual_component_v1.4
sha256sum /data/xsh/tiger_runs/archives/dual_component_v1.4_seed2025_validation.tar.gz \
  > "${dual_seed}/archive.sha256"
