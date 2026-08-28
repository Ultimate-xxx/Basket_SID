#!/usr/bin/env bash
set -euo pipefail

# Required external input: the original full-SID TIGER generator checkpoint.
: "${GENERATOR_CKPT:?Set GENERATOR_CKPT to the original TIGER checkpoint path}"

PROJECT_DIR="${PROJECT_DIR:-/data/xsh/TIGER-main}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/Beauty}"
RESULT_DIR="${RESULT_DIR:-/data/xsh/semantic_basket_d2}"
RQ_CHECKPOINT="${RQ_CHECKPOINT:-${PROJECT_DIR}/rqvae/ckpt/Beauty/Jun-17-2025_15-21-52/best_collision_model.pth}"
ITEM_EMBEDDINGS="${ITEM_EMBEDDINGS:-${DATA_DIR}/item_emb.parquet}"
SID_CODES="${SID_CODES:-${DATA_DIR}/Beauty_t5_rqvae.npy}"
METADATA_PATH="${METADATA_PATH:-${DATA_DIR}/Beauty_metadata.json}"
ITEM_MAPPING="${ITEM_MAPPING:-${DATA_DIR}/item_mapping.npy}"

for required_file in \
  "${RQ_CHECKPOINT}" \
  "${ITEM_EMBEDDINGS}" \
  "${DATA_DIR}/train.parquet" \
  "${DATA_DIR}/valid.parquet" \
  "${DATA_DIR}/test.parquet" \
  "${METADATA_PATH}" \
  "${ITEM_MAPPING}" \
  "${GENERATOR_CKPT}"
do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing required file: ${required_file}" >&2
    exit 2
  fi
done

mkdir -p "${RESULT_DIR}/offline" "${RESULT_DIR}/generator"

if [[ ! -f "${SID_CODES}" ]]; then
  cd "${PROJECT_DIR}/rqvae"
  python generate_code.py \
    --checkpoint_path "${RQ_CHECKPOINT}" \
    --data_path "${ITEM_EMBEDDINGS}" \
    --output_file "${SID_CODES}" \
    --device cuda:0
fi

cd "${PROJECT_DIR}/model"

# 1. Offline d2 basket construction, distribution, semantic purity, and gates.
python semantic_basket.py \
  --code_path "${SID_CODES}" \
  --item_embedding_path "${ITEM_EMBEDDINGS}" \
  --metadata_path "${METADATA_PATH}" \
  --item_mapping_path "${ITEM_MAPPING}" \
  --output_dir "${RESULT_DIR}/offline" \
  --sid_depth 2

# 2. Existing unique full-SID generator at matched UID budgets.
python basket_experiment.py \
  --mode unique_baseline \
  --dataset_path "${DATA_DIR}" \
  --code_path "${SID_CODES}" \
  --checkpoint_path "${GENERATOR_CKPT}" \
  --output_dir "${RESULT_DIR}/generator" \
  --history_sid_depth 4 \
  --target_sid_depth 2 \
  --candidate_infer_size 1

# 3. Privileged full-history -> d2 prefix diagnostic.
python basket_experiment.py \
  --mode zero_shot \
  --dataset_path "${DATA_DIR}" \
  --code_path "${SID_CODES}" \
  --checkpoint_path "${GENERATOR_CKPT}" \
  --offline_stats "${RESULT_DIR}/offline/stats.json" \
  --output_dir "${RESULT_DIR}/generator" \
  --history_sid_depth 4 \
  --target_sid_depth 2 \
  --candidate_infer_size 1

# 4. True d2-history fine-tuning. Admission gates are checked before training.
python basket_experiment.py \
  --mode finetune \
  --dataset_path "${DATA_DIR}" \
  --code_path "${SID_CODES}" \
  --checkpoint_path "${GENERATOR_CKPT}" \
  --offline_stats "${RESULT_DIR}/offline/stats.json" \
  --zero_shot_report "${RESULT_DIR}/generator/zero_shot_test.json" \
  --output_dir "${RESULT_DIR}/generator" \
  --target_sid_depth 2 \
  --candidate_infer_size 1 \
  --device cuda:0

# 5. One compact report. The comparison uses equal UID candidate budgets.
python summarize_basket_results.py \
  --offline_stats "${RESULT_DIR}/offline/stats.json" \
  --unique_baseline "${RESULT_DIR}/generator/unique_sid_baseline_test.json" \
  --zero_shot "${RESULT_DIR}/generator/zero_shot_test.json" \
  --finetune "${RESULT_DIR}/generator/finetune_test.json" \
  --output_file "${RESULT_DIR}/summary.json"

echo "Finished. Summary: ${RESULT_DIR}/summary.json"
