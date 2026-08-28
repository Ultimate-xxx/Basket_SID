import collections
import argparse
import json
import logging

import numpy as np
import torch
from time import time
from torch import optim
from tqdm import tqdm

from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae import RQVAE

import os

def check_collision(all_indices_str):
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item==tot_indice

def get_indices_count(all_indices_str):
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count

def get_collision_item(all_indices_str):
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)

    collision_item_groups = []

    for index in index2id:
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups

def parse_args():
    parser = argparse.ArgumentParser(description="Generate RQ SID codes.")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument(
        "--data_path",
        help="Override the embedding path saved inside the checkpoint.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--max_reassign_rounds", type=int, default=30)
    parser.add_argument("--codebook_size", type=int, default=256)
    return parser.parse_args()


def generate_codes(cli_args):
    device = torch.device(cli_args.device)
    try:
        # This repository's trusted checkpoints include an argparse Namespace,
        # so PyTorch 2.6's weights-only default cannot deserialize them.
        ckpt = torch.load(
            cli_args.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        # Compatibility with PyTorch versions before weights_only was added.
        ckpt = torch.load(cli_args.checkpoint_path, map_location="cpu")
    model_args = ckpt["args"]
    state_dict = ckpt["state_dict"]
    data_path = cli_args.data_path or model_args.data_path
    data = EmbDataset(data_path)

    model = RQVAE(
        in_dim=data.dim,
        num_emb_list=model_args.num_emb_list,
        e_dim=model_args.e_dim,
        layers=model_args.layers,
        dropout_prob=model_args.dropout_prob,
        bn=model_args.bn,
        loss_type=model_args.loss_type,
        quant_loss_weight=model_args.quant_loss_weight,
        beta=getattr(model_args, "beta", 0.25),
        kmeans_init=model_args.kmeans_init,
        kmeans_iters=model_args.kmeans_iters,
        sk_epsilons=model_args.sk_epsilons,
        sk_iters=model_args.sk_iters,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    num_workers = (
        model_args.num_workers
        if cli_args.num_workers is None
        else cli_args.num_workers
    )
    data_loader = DataLoader(
        data,
        num_workers=num_workers,
        batch_size=cli_args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    all_indices = []
    all_indices_str = []
    with torch.no_grad():
        for batch in tqdm(data_loader):
            indices = model.get_indices(batch.to(device), use_sk=False)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            all_indices.extend(indices.tolist())
            all_indices_str.extend([str(tuple(row)) for row in indices.tolist()])

    all_indices = np.asarray(all_indices, dtype=np.int64)
    all_indices_str = np.asarray(all_indices_str)
    if all_indices.shape[1] != 3:
        raise ValueError(
            "This first-version experiment expects exactly three RQ layers; "
            f"checkpoint produced {all_indices.shape[1]}."
        )

    for vq in model.rq.vq_layers[:-1]:
        vq.sk_epsilon = 0.0

    round_index = 0
    while round_index < cli_args.max_reassign_rounds and not check_collision(all_indices_str):
        collision_item_groups = get_collision_item(all_indices_str)
        logging.info(
            "Collision reassignment round %d: %d groups",
            round_index + 1,
            len(collision_item_groups),
        )
        for collision_items in collision_item_groups:
            with torch.no_grad():
                indices = model.get_indices(
                    data[collision_items].to(device), use_sk=True
                )
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            for item, index in zip(collision_items, indices):
                all_indices[item] = index
                all_indices_str[item] = str(tuple(index.tolist()))
        round_index += 1

    codes_array = np.hstack(
        (all_indices, np.zeros((all_indices.shape[0], 1), dtype=np.int64))
    )
    _, inverse = np.unique(all_indices, axis=0, return_inverse=True)
    collision_counters = collections.defaultdict(int)
    for row_index, group_id in enumerate(inverse):
        codes_array[row_index, -1] = collision_counters[int(group_id)]
        collision_counters[int(group_id)] += 1

    if codes_array[:, -1].max() >= cli_args.codebook_size:
        raise ValueError(
            "Collision token exceeds its 256-token vocabulary range; "
            "the generator vocabulary must be redesigned."
        )
    if np.unique(codes_array, axis=0).shape[0] != codes_array.shape[0]:
        raise AssertionError("Full RQ+collision SIDs are not unique.")

    output_dir = os.path.dirname(os.path.abspath(cli_args.output_file))
    os.makedirs(output_dir, exist_ok=True)
    np.save(cli_args.output_file, codes_array)
    print("All indices number:", len(codes_array))
    print("Max collision token:", int(codes_array[:, -1].max()))
    print("First 5 codes:", codes_array[:5])
    print("Saved codes to", cli_args.output_file)
    return codes_array


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_codes(parse_args())
