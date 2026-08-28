# First-version d2 semantic SID basket experiment

This experiment keeps the existing three-layer RQ-VAE and defines one basket
as the two-token prefix `[RQ1, RQ2]`. The original four-token unique item SID is
`[RQ1, RQ2, RQ3, collision]`; d3 is deliberately not a formal experiment in
this first version.

## What is measured

- Offline: basket-size distribution, singleton/giant-basket rates, code usage,
  cosine cohesion, category purity, nearest-neighbor retention, and size-matched
  random controls.
- Privileged diagnostic: full four-token histories predict a two-token target.
  This is named `full-history prefix zero-shot` and is not the final basket model.
- Final model: histories and targets both use d2, initialized from the original
  TIGER generator and fine-tuned only after the admission gates pass.
- Fair baseline: the original unique SID model and the d2 basket model are
  compared at the same expanded UID budgets (100, 200, and 500).

Trie-constrained invalid rate is expected to be zero by construction. The
unconstrained invalid rate is reported separately as a property of the model.
For a hard UID-to-basket partition, BasketHit@K must equal whether the expanded
Top-K baskets contain the target UID; the evaluator asserts this invariant.

## Ordered execution

Run the tests first:

```bash
cd /data/xsh/TIGER-main
python -m unittest discover -s model/tests -v
```

Then provide the existing full-SID generator checkpoint and run the ordered
pipeline:

```bash
export GENERATOR_CKPT=/data/xsh/path/to/original_tiger.pth
bash scripts/run_d2_basket.sh
```

All generated checkpoints and experiment reports default to
`/data/xsh/semantic_basket_d2`, keeping model artifacts under `/data/xsh`.
