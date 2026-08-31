#!/usr/bin/env bash
set -euo pipefail

phase=${1:-seed2025}
project=${PROJECT_DIR:-/data/xsh/TIGER-main}
run_root=${RUN_ROOT:-/data/xsh/tiger_runs/tiger4_collab_softcap_v1.6}
python_bin=${PYTHON_BIN:-/data/xsh/conda_envs/TIGER/bin/python}
torchrun_bin=${TORCHRUN_BIN:-/data/xsh/conda_envs/TIGER/bin/torchrun}
config=${project}/configs/tiger4_collab_softcap_v1_6.json
dataset=${project}/data/Beauty
unique_codes=${dataset}/Beauty_t5_rqvae.npy
mapping_dir=${run_root}/mappings

mkdir -p "${mapping_dir}" "${run_root}/reports"

gate_passed() {
  "${python_bin}" -c 'import json,sys; value=json.load(open(sys.argv[1],encoding="utf-8")); raise SystemExit(0 if value["validation_gate"]["passed"] else 1)' "$1"
}

build_mapping() {
  if [[ -f "${mapping_dir}/mapping_report.json" ]]; then
    return
  fi
  CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${project}/model/collaborative_softcap_v1_6.py" \
    --mode train_lightgcn --preregistration "${config}" \
    --output_dir "${mapping_dir}" --device cuda:0
  CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${project}/model/collaborative_softcap_v1_6.py" \
    --mode build_mapping --preregistration "${config}" \
    --output_dir "${mapping_dir}" \
    --embedding_path "${mapping_dir}/lightgcn_item_embeddings.npy" --device cuda:0
}

decode_split() {
  local seed=$1
  local split=$2
  local unlock=${3:-}
  local seed_dir=${run_root}/seed_${seed}
  if [[ ! -s "${seed_dir}/decode/${split}_semantic_beam260.npz" || \
        ! -s "${seed_dir}/decode/${split}_semantic_decode.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${project}/model/tiger4_collab_decode_v1_6.py" \
      --component semantic --dataset_path "${dataset}" --code_path "${unique_codes}" \
      --checkpoint_path "${seed_dir}/semantic/best_model.pth" \
      --output_dir "${seed_dir}/decode" --split "${split}" --beam 260 \
      --infer_size 8 --num_workers 0 --device cuda:0 ${unlock}
  fi
  if [[ ! -s "${seed_dir}/decode/${split}_collaborative_beam20.npz" || \
        ! -s "${seed_dir}/decode/${split}_collaborative_decode.json" ]]; then
    CUDA_VISIBLE_DEVICES=1 "${python_bin}" "${project}/model/tiger4_collab_decode_v1_6.py" \
      --component collaborative --dataset_path "${dataset}" \
      --code_path "${mapping_dir}/uid_to_collaborative_sid.npy" \
      --checkpoint_path "${seed_dir}/collaborative/best_model.pth" \
      --output_dir "${seed_dir}/decode" --split "${split}" --beam 20 \
      --infer_size 64 --num_workers 0 --device cuda:0 ${unlock}
  fi
}

prepare_and_evaluate() {
  local seed=$1
  local split=$2
  local unlock=${3:-}
  local seed_dir=${run_root}/seed_${seed}
  if [[ ! -s "${seed_dir}/fusion/${split}_fusion_features.npz" ]]; then
    CUDA_VISIBLE_DEVICES=0,1 "${python_bin}" "${project}/model/tiger4_collab_fusion_v1_6.py" \
      --mode prepare --preregistration "${config}" --dataset_path "${dataset}" \
      --semantic_code_path "${unique_codes}" \
      --collaborative_code_path "${mapping_dir}/uid_to_collaborative_sid.npy" \
      --semantic_checkpoint "${seed_dir}/semantic/best_model.pth" \
      --collaborative_checkpoint "${seed_dir}/collaborative/best_model.pth" \
      --semantic_predictions "${seed_dir}/decode/${split}_semantic_beam260.npz" \
      --collaborative_predictions "${seed_dir}/decode/${split}_collaborative_beam20.npz" \
      --output_dir "${seed_dir}/fusion" --split "${split}" \
      --semantic_device cuda:0 --collaborative_device cuda:1 ${unlock}
  fi
  if [[ "${split}" == train ]]; then
    if [[ ! -s "${seed_dir}/fusion/linear_fusion.json" ]]; then
      "${python_bin}" "${project}/model/tiger4_collab_fusion_v1_6.py" \
        --mode train --preregistration "${config}" \
        --feature_path "${seed_dir}/fusion/train_fusion_features.npz" \
        --semantic_checkpoint "${seed_dir}/semantic/best_model.pth" \
        --collaborative_checkpoint "${seed_dir}/collaborative/best_model.pth" \
        --output_dir "${seed_dir}/fusion" --seed "${seed}"
    fi
  else
    if [[ ! -s "${seed_dir}/fusion/${split}_fusion_report.json" ]]; then
      "${python_bin}" "${project}/model/tiger4_collab_fusion_v1_6.py" \
        --mode evaluate --preregistration "${config}" \
        --feature_path "${seed_dir}/fusion/${split}_fusion_features.npz" \
        --fusion_model "${seed_dir}/fusion/linear_fusion.json" \
        --semantic_code_path "${unique_codes}" \
        --collaborative_code_path "${mapping_dir}/uid_to_collaborative_sid.npy" \
        --semantic_decode_report "${seed_dir}/decode/${split}_semantic_decode.json" \
        --collaborative_decode_report "${seed_dir}/decode/${split}_collaborative_decode.json" \
        --output_dir "${seed_dir}/fusion" --split "${split}" ${unlock}
    fi
  fi
}

run_seed_validation() {
  local seed=$1
  local seed_dir=${run_root}/seed_${seed}
  mkdir -p "${seed_dir}/semantic" "${seed_dir}/collaborative" \
    "${seed_dir}/decode" "${seed_dir}/fusion"
  if [[ ! -s "${seed_dir}/semantic/best_model.pth" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${project}/model/tiger4_train_v1_6.py" \
      --mode train --dataset_path "${dataset}" --code_path "${unique_codes}" \
      --output_dir "${seed_dir}/semantic" --seed "${seed}" --num_workers 0 \
      --device cuda:0
  fi
  if [[ ! -s "${seed_dir}/semantic/valid_report.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${project}/model/tiger4_train_v1_6.py" \
      --mode evaluate --dataset_path "${dataset}" --code_path "${unique_codes}" \
      --checkpoint_path "${seed_dir}/semantic/best_model.pth" \
      --output_dir "${seed_dir}/semantic" --split valid --seed "${seed}" \
      --num_workers 0 --device cuda:0
  fi
  if [[ ! -s "${seed_dir}/collaborative/best_model.pth" ]]; then
    CUDA_VISIBLE_DEVICES=0,1 "${torchrun_bin}" --standalone --nproc_per_node=2 \
      "${project}/model/collaborative_train_v1_6.py" --mode train \
      --preregistration "${config}" --mapping_dir "${mapping_dir}" \
      --dataset_path "${dataset}" --code_path "${mapping_dir}/uid_to_collaborative_sid.npy" \
      --initial_checkpoint "${seed_dir}/semantic/best_model.pth" \
      --output_dir "${seed_dir}/collaborative" --seed "${seed}" --num_workers 0
  fi
  if [[ ! -s "${seed_dir}/collaborative/valid_report.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${project}/model/collaborative_train_v1_6.py" \
      --mode evaluate --preregistration "${config}" --mapping_dir "${mapping_dir}" \
      --dataset_path "${dataset}" --code_path "${mapping_dir}/uid_to_collaborative_sid.npy" \
      --checkpoint_path "${seed_dir}/collaborative/best_model.pth" \
      --output_dir "${seed_dir}/collaborative" --split valid --seed "${seed}" \
      --num_workers 0
  fi
  decode_split "${seed}" train
  decode_split "${seed}" valid
  prepare_and_evaluate "${seed}" train
  prepare_and_evaluate "${seed}" valid
}

case "${phase}" in
  mapping)
    build_mapping
    ;;
  smoke)
    build_mapping
    CUDA_VISIBLE_DEVICES=0,1 "${torchrun_bin}" --standalone --nproc_per_node=2 \
      "${project}/model/collaborative_train_v1_6.py" --mode smoke \
      --preregistration "${config}" --mapping_dir "${mapping_dir}" \
      --dataset_path "${dataset}" --code_path "${mapping_dir}/uid_to_collaborative_sid.npy" \
      --initial_checkpoint "${run_root}/seed_2025/semantic/best_model.pth" \
      --output_dir "${run_root}/smoke" --seed 2025 --num_workers 0
    ;;
  seed2025)
    build_mapping
    run_seed_validation 2025
    ;;
  replicate)
    gate_passed "${run_root}/seed_2025/fusion/valid_fusion_report.json"
    run_seed_validation 2026
    run_seed_validation 2027
    "${python_bin}" "${project}/model/summarize_tiger4_collab_v1_6.py" \
      --run_root "${run_root}" --output_dir "${run_root}/reports" --split valid
    ;;
  test)
    "${python_bin}" -c 'import json,sys; value=json.load(open(sys.argv[1],encoding="utf-8")); raise SystemExit(0 if value["multiseed_validation_gate"]["passed"] else 1)' \
      "${run_root}/reports/valid_multiseed_summary.json"
    for seed in 2025 2026 2027; do
      if [[ -e "${run_root}/seed_${seed}/fusion/test_fusion_report.json" ]]; then
        echo "Locked test was already evaluated for seed ${seed}; refusing a second run." >&2
        exit 1
      fi
    done
    for seed in 2025 2026 2027; do
      decode_split "${seed}" test --allow_test
      prepare_and_evaluate "${seed}" test --allow_test
    done
    "${python_bin}" "${project}/model/summarize_tiger4_collab_v1_6.py" \
      --run_root "${run_root}" --output_dir "${run_root}/reports" \
      --split test --allow_test
    ;;
  *)
    echo "usage: $0 {mapping|smoke|seed2025|replicate|test}" >&2
    exit 2
    ;;
esac
