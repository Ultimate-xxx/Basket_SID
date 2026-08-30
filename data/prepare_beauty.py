"""Prepare Amazon Beauty 2014 sequences, metadata, and Sentence-T5 embeddings."""

import argparse
import ast
import gzip
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd


def iter_loose_json_gzip(path):
    """Read the original Amazon files without executing their contents."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = ast.literal_eval(line)
            except (SyntaxError, ValueError) as error:
                raise ValueError(
                    f"Invalid record at {path}:{line_number}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected a dict at {path}:{line_number}.")
            yield value


def build_interactions(reviews_path):
    user_mapping = {}
    item_mapping = {}
    interactions = defaultdict(list)

    for review in iter_loose_json_gzip(reviews_path):
        raw_user = review["reviewerID"]
        raw_item = review["asin"]
        user_id = user_mapping.setdefault(raw_user, len(user_mapping) + 1)
        item_id = item_mapping.setdefault(raw_item, len(item_mapping) + 1)
        interactions[user_id].append((item_id, int(review["unixReviewTime"])))

    sequences = {}
    for user_id, values in interactions.items():
        # Python's sort is stable, preserving source order for equal timestamps.
        values.sort(key=lambda value: value[1])
        sequences[user_id] = [item_id for item_id, _ in values]
        if len(sequences[user_id]) < 5:
            raise ValueError("The Beauty 5-core file contains a user with <5 items.")
    return user_mapping, item_mapping, sequences


def split_frame(sequences, split):
    rows = []
    for user_id, full_sequence in sequences.items():
        if split == "train":
            sequence = full_sequence[:-2]
        elif split == "valid":
            sequence = full_sequence[:-1]
        elif split == "test":
            sequence = full_sequence
        else:
            raise ValueError(split)
        rows.append({
            "user": user_id,
            "history": sequence[:-1],
            "target": sequence[-1],
        })
    return pd.DataFrame(rows)


def load_relevant_metadata(metadata_path, item_mapping):
    item_info = {}
    for metadata in iter_loose_json_gzip(metadata_path):
        item_id = item_mapping.get(metadata.get("asin"))
        if item_id is None:
            continue
        item_info[item_id] = {
            "title": metadata.get("title") or None,
            "price": metadata.get("price") or None,
            "salesRank": metadata.get("salesRank") or None,
            "brand": metadata.get("brand") or None,
            "categories": metadata.get("categories") or None,
        }
    missing = sorted(set(range(1, len(item_mapping) + 1)) - set(item_info))
    if missing:
        raise ValueError(
            f"Metadata is missing for {len(missing)} mapped items; first IDs: {missing[:10]}"
        )
    return item_info


def semantic_text(info):
    return (
        f"'title':{info.get('title', '')}\n "
        f"'price':{info.get('price', '')}\n "
        f"'salesRank':{info.get('salesRank', '')}\n "
        f"'brand':{info.get('brand', '')}\n "
        f"'categories':{info.get('categories', '')}"
    )


def assert_existing_mapping(path, expected):
    if not os.path.exists(path):
        return
    observed = np.load(path, allow_pickle=True).item()
    if observed != expected:
        raise ValueError(
            f"Existing mapping {path} differs from the mapping reconstructed "
            "from the raw 5-core review file."
        )


def prepare(args):
    os.makedirs(args.output_dir, exist_ok=True)
    user_mapping, item_mapping, sequences = build_interactions(args.reviews_gz)
    if len(user_mapping) != 22363 or len(item_mapping) != 12101:
        raise ValueError(
            "Unexpected Beauty 5-core cardinality: "
            f"users={len(user_mapping)}, items={len(item_mapping)}; "
            "expected 22363 users and 12101 items."
        )

    user_mapping_path = os.path.join(args.output_dir, "user_mapping.npy")
    item_mapping_path = os.path.join(args.output_dir, "item_mapping.npy")
    assert_existing_mapping(user_mapping_path, user_mapping)
    assert_existing_mapping(item_mapping_path, item_mapping)
    np.save(user_mapping_path, user_mapping)
    np.save(item_mapping_path, item_mapping)

    for split in ("train", "valid", "test"):
        split_frame(sequences, split).to_parquet(
            os.path.join(args.output_dir, f"{split}.parquet"), index=False
        )

    item_info = load_relevant_metadata(args.metadata_gz, item_mapping)
    reverse_item_mapping = {value: key for key, value in item_mapping.items()}
    metadata_output = os.path.join(args.output_dir, "Beauty_metadata.json")
    with open(metadata_output, "w", encoding="utf-8") as handle:
        for item_id in range(1, len(item_mapping) + 1):
            raw_item = reverse_item_mapping[item_id]
            record = {"asin": raw_item, **item_info[item_id]}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if args.skip_embeddings:
        return
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.sentence_model_path, device=args.device)
    texts = [
        semantic_text(item_info[item_id])
        for item_id in range(1, len(item_mapping) + 1)
    ]
    embeddings = model.encode(
        texts,
        batch_size=args.embedding_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    item_ids = np.arange(1, len(item_mapping) + 1, dtype=np.int64)
    frame = pd.DataFrame({
        "ItemID": item_ids,
        "embedding": [row.tolist() for row in embeddings],
    })
    if not np.array_equal(frame["ItemID"].to_numpy(), item_ids):
        raise AssertionError("Embedding rows lost ItemID order.")
    frame.to_parquet(os.path.join(args.output_dir, "item_emb.parquet"), index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Beauty 2014 for TIGER.")
    parser.add_argument("--reviews_gz", required=True)
    parser.add_argument("--metadata_gz", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sentence_model_path")
    parser.add_argument("--embedding_batch_size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip_embeddings", action="store_true")
    args = parser.parse_args()
    if not args.skip_embeddings and not args.sentence_model_path:
        parser.error("--sentence_model_path is required unless --skip_embeddings is set.")
    return args


if __name__ == "__main__":
    prepare(parse_args())
