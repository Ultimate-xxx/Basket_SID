# d2 Semantic Basket v1

This experiment keeps the trained RQ-VAE fixed and compares the original
unique item SID `[RQ1,RQ2,RQ3,collision]` with the semantic basket prefix
`[RQ1,RQ2]`.  d1 is an offline granularity reference only; d3 is not used.

The formal runner is `model/basket_v1.py`.  It separates constrained decoding
into beam 20 for Top-K metrics, beam 200 for d2 candidate budgets, and beam 260
for the matched unique-SID baseline.  Candidate budgets are 50, 100, and 200.
Whole baskets are added in prediction order until the UID union first reaches
or exceeds the budget; a basket is never split.

All checkpoints are selected by validation constrained NDCG@10.  The locked
test split is evaluated only after validation gates pass.  Paired user
bootstrap uses 2,000 resamples and seed 2025.  Random basket and offline
size-matched random partitions use fixed seeds 0 through 99.

Remote artifacts are isolated under:

```text
/data/xsh/tiger_runs/semantic_basket_v1/
├── unique/seed_{2025,2026,2027}/
├── d2_zero/seed_{2025,2026,2027}/
├── d2_finetune/seed_{2025,2026,2027}/
└── reports/{offline,final}/
```

Run the complete gated sequence on the GPU server with:

```bash
bash /data/xsh/TIGER-main/scripts/run_semantic_basket_v1.sh
```

The script first requires the d2 offline gate, then runs seed 2025.  Seeds 2026
and 2027 start only after seed 2025 passes the unique baseline, zero-shot, and
fine-tuning validation gates.  Test evaluation likewise starts only after all
validation gates for that seed pass.

Useful direct checks:

```bash
cd /data/xsh/TIGER-main
/data/xsh/conda_envs/TIGER/bin/python -m unittest \
  model.tests.test_semantic_basket -v

cd /data/xsh/TIGER-main/model
/data/xsh/conda_envs/TIGER/bin/python smoke_basket_v1.py \
  --dataset_path /data/xsh/TIGER-main/data/Beauty \
  --code_path /data/xsh/TIGER-main/data/Beauty/Beauty_t5_rqvae.npy \
  --output /data/xsh/tiger_runs/semantic_basket_v1/reports/cuda_smoke.json
```

`Full-history prefix zero-shot` is a privileged-history diagnostic: its input
history retains all four original SID tokens while its target is d2.  Formal
basket-generator conclusions come from the d2-history/d2-target fine-tuned
model.
