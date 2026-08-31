#!/usr/bin/env bash
set -euo pipefail

phase=${1:-seed2025}
project=${PROJECT_DIR:-/data/xsh/TIGER-main}
old_root=${OLD_RUN_ROOT:-/data/xsh/tiger_runs/tiger4_collab_softcap_v1.6}
run_root=${RUN_ROOT:-/data/xsh/tiger_runs/tiger4_collab_softunion_v1.7}
python_bin=${PYTHON_BIN:-/data/xsh/conda_envs/TIGER/bin/python}
config=${project}/configs/tiger4_collab_softunion_v1_7.json
module=${project}/model/tiger4_collab_softunion_v1_7.py
frozen_dir=${run_root}/frozen
seed_dir=${run_root}/seed_2025
feature_dir=${seed_dir}/features
fusion_dir=${seed_dir}/fusion
resolved=${frozen_dir}/resolved_preregistration.json

mkdir -p "${frozen_dir}" "${feature_dir}" "${fusion_dir}" "${run_root}/logs"

export_lightgcn() {
  if [[ ! -s "${resolved}" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${module}" \
      --mode export_lightgcn --preregistration "${config}" \
      --output_dir "${frozen_dir}" --device cuda:0
  fi
}

prepare_split() {
  local split=$1
  local unlock=${2:-}
  local legacy=${old_root}/seed_2025/fusion/${split}_fusion_features.npz
  if [[ ! -s "${feature_dir}/${split}_softunion_features.npz" ]]; then
    "${python_bin}" "${module}" --mode prepare \
      --legacy_feature_path "${legacy}" \
      --user_embeddings_path "${frozen_dir}/lightgcn_user_embeddings.npy" \
      --user_ids_path "${frozen_dir}/lightgcn_user_ids.npy" \
      --item_embeddings_path "${frozen_dir}/lightgcn_item_embeddings_verified.npy" \
      --reliability_path "${frozen_dir}/item_reliability.npy" \
      --output_dir "${feature_dir}" --split "${split}" ${unlock}
  fi
}

train_ranker() {
  if [[ ! -s "${fusion_dir}/softunion_calibrator.pth" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${module}" --mode train \
      --preregistration "${resolved}" \
      --feature_path "${feature_dir}/train_softunion_features.npz" \
      --output_dir "${fusion_dir}" --seed 2025 --device cuda:0
  fi
}

evaluate_valid() {
  if [[ ! -s "${fusion_dir}/valid_softunion_report.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${module}" --mode evaluate \
      --preregistration "${resolved}" \
      --feature_path "${feature_dir}/valid_softunion_features.npz" \
      --checkpoint_path "${fusion_dir}/softunion_calibrator.pth" \
      --old_per_sample_path "${old_root}/seed_2025/fusion/valid_fusion_per_sample.npz" \
      --semantic_decode_report "${old_root}/seed_2025/decode/valid_semantic_decode.json" \
      --collaborative_decode_report "${old_root}/seed_2025/decode/valid_collaborative_decode.json" \
      --output_dir "${fusion_dir}" --split valid --device cuda:0
  fi
}

case "${phase}" in
  export)
    export_lightgcn
    ;;
  prepare)
    export_lightgcn
    prepare_split train
    prepare_split valid
    ;;
  train)
    export_lightgcn
    prepare_split train
    train_ranker
    ;;
  smoke)
    export_lightgcn
    prepare_split train
    CUDA_VISIBLE_DEVICES=0 "${python_bin}" "${module}" --mode smoke \
      --preregistration "${resolved}" \
      --feature_path "${feature_dir}/train_softunion_features.npz" \
      --output_dir "${run_root}/smoke" --seed 2025 --device cuda:0
    ;;
  evaluate)
    export_lightgcn
    prepare_split valid
    evaluate_valid
    ;;
  seed2025)
    export_lightgcn
    prepare_split train
    prepare_split valid
    train_ranker
    evaluate_valid
    ;;
  test)
    echo "Test remains locked in v1.7 until seed 2025 and multiseed validation pass." >&2
    exit 1
    ;;
  *)
    echo "usage: $0 {export|prepare|smoke|train|evaluate|seed2025|test}" >&2
    exit 2
    ;;
esac
