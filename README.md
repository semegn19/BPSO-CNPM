# BPSO-CNPM: Combinatorial Negative Pair Mining

AAU SITE | ST-AI-2026 | Assignment 2 Part 2 (Group 03).

## Repository Layout

- `cnpm/engine/` — From-scratch batched PyTorch BPSO-CNPM engine (`bpso_cnpm.py`, `operators.py`, `fitness.py`)
- `cnpm/baselines/` — Level A baseline discrete optimizers & exact CP-SAT reference (`optimizers.py`, `exact_ref.py`)
- `cnpm/ssl/` — Level B ResNet-18 SimCLR model, losses, training loop, linear probe & kNN (`simclr.py`, `losses.py`, `train.py`, `linear_probe.py`)
- `cnpm/data/` — CIFAR-100 & STL-10 data loaders and SimCLR augmentations (`loaders.py`)
- `experiments/` — CLI entrypoints (`level_a.py`, `level_b.py`, `ablation.py`, `scaling.py`)
- `analysis/` — Statistics and vector figure scripts (`stats.py`, `plots.py`)
- `configs/` — YAML experiment configurations
- `tests/` — Unit and pipeline verification tests

## Quick Start (Level B Training)

For the full 4-account Kaggle split, notebook setup, resume workflow, and post-run checks, see `KAGGLE_RUNBOOK.md`.

Run unit tests locally:
```bash
pytest -q
```

### Day 0 Critical Path: Baseline SimCLR + Snapshot Export
```bash
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method simclr --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method simclr --seed 0 --auto-resume
```

### All Level B Methods (3 seeds: `0, 1, 2`)
Methods: `simclr`, `random_k`, `topk`, `dcl`, `hcl`, `bpso_cnpm`

```bash
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method <METHOD> --seed <SEED> --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method <METHOD> --seed <SEED> --auto-resume
```

Logs are written per run to `logs/level_b/<dataset>_<method>_seed<seed>.jsonl`, checkpoints to `checkpoints/<dataset>_<method>_seed<seed>/`, and Level A snapshots (epochs 10, 50, 100) to `snapshots/`.
