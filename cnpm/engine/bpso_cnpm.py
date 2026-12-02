"""BPSO-CNPM engine interface contract (implemented by Natnael & Welela).

This module defines the batched PyTorch interface between the from-scratch
BPSO-CNPM optimizer engine and the Level B SSL training loss in
``cnpm/ssl/losses.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass(frozen=True)
class BPSOConfig:
    pool_size: int = 128          # P: strided candidate pool size per anchor
    num_negatives: int = 32       # K: selected negatives per anchor
    swarm_size: int = 20          # M: particles per anchor
    num_iters: int = 15           # T: online BPSO iterations in Level B
    w_max: float = 0.9
    w_min: float = 0.4
    c1: float = 2.0
    c2: float = 2.0
    v_max: float = 4.0
    stagnation_q: int = 5
    lambda_div: float = 0.5
    lambda_fn: float = 1.0
    lambda_cur: float = 1.0
    knn_k: int = 10
    delta: float = 0.5
    delta_sim: float = 0.95


def select_negatives(
    z: torch.Tensor,
    epoch: int,
    total_epochs: int,
    cfg: BPSOConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Select K negative indices per anchor from detached batch embeddings.

    Args:
        z: Detached l2-normalized embeddings of shape (2B, d) in float32.
        epoch: Current 1-based training epoch.
        total_epochs: Total pre-training epochs for curriculum scheduling.
        cfg: BPSOConfig hyperparameters.

    Returns:
        selected_idx: LongTensor of shape (2B, K) with indices in [0, 2B),
            excluding self (i) and positive counterpart ((i + B) % 2B).
        stats: Dict of scalar diagnostics (e.g., mean_fitness, mean_collision).
    """
    raise NotImplementedError(
        "BPSO-CNPM engine is owned by Natnael/Welela (Day 1-2). "
        "Run baseline methods (simclr, random_k, topk, hcl, dcl) first, "
        "or pass a custom selector callable in tests."
    )
