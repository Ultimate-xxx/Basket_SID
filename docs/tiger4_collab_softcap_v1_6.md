# TIGER4 + Collaborative Soft-Cap v1.6

该实验保留原始四 token TIGER，并训练独立的两 token Collaborative generator。UID 只用于把两路 SID 映射到同一物品以及构造最终候选，不进入模型输入、特征或辅助损失。

## 固定阶段

```bash
cd /data/xsh/TIGER-main

# 只读取 train.parquet，训练 LightGCN 并冻结 Collaborative SID
bash scripts/run_tiger4_collab_softcap_v1_6.sh mapping

# seed 2025 的双路训练、融合训练和 validation Go/No-Go
bash scripts/run_tiger4_collab_softcap_v1_6.sh seed2025

# 仅在 seed 2025 validation Go 后运行
bash scripts/run_tiger4_collab_softcap_v1_6.sh replicate

# 仅在三种子汇总 validation Go 后运行；每个 seed 拒绝二次测试
bash scripts/run_tiger4_collab_softcap_v1_6.sh test
```

`smoke` 阶段要求 seed 2025 的四 token checkpoint 已存在：

```bash
bash scripts/run_tiger4_collab_softcap_v1_6.sh smoke
```

## Soft-cap 约束

- 最终篮子 `size <= 16` 是硬约束。
- 不设置最小篮子大小，单例通过 `beta=0.25` 软惩罚。
- 容量项固定为 `0.1 * sum_c(n_c - n/k)^2 / 16`。
- 粗层最多使用 raw code `0..254`；空码不补簇。
- raw code `255` 专用于训练零度物品，每个冷物品形成独立单例。
- 所有有效 SID 是固定两 token；PAD 0 永远不是有效 code token。

## 测试锁

默认入口不会读取测试集。只有三种子 validation 汇总报告中的 `multiseed_validation_gate.passed=true` 后，运行脚本才会向解码、特征构建、融合评估和汇总入口传递 `--allow_test`。

主要输出位于：

```text
/data/xsh/tiger_runs/tiger4_collab_softcap_v1.6/
├── mappings/
├── seed_2025/
├── seed_2026/
├── seed_2027/
└── reports/
```
