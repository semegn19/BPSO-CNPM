"""Contrastive training losses for Level B: SimCLR, Random-K, Top-K, DCL, HCL, CNPM."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives as default_bpso_selector

SelectorFn = Callable[
    [torch.Tensor, int, int, BPSOConfig],
    Tuple[torch.Tensor, Dict[str, float]],
]

SUPPORTED_METHODS = ("simclr", "random_k", "topk", "dcl", "hcl", "bpso_cnpm")


def _build_candidate_indices(two_b: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (pos_idx [2B], neg_candidates [2B, 2B-2]) excluding self and positive."""
    b = two_b // 2
    idx = torch.arange(two_b, device=device)
    pos_idx = (idx + b) % two_b

    # Exclude self (i) and positive (pos_idx[i]) from each row
    valid_mask = torch.ones((two_b, two_b), dtype=torch.bool, device=device)
    valid_mask[idx, idx] = False
    valid_mask[idx, pos_idx] = False
    neg_candidates = idx.unsqueeze(0).expand(two_b, two_b)[valid_mask].view(two_b, two_b - 2)
    return pos_idx, neg_candidates


@torch.no_grad()
def _compute_selection_metrics(
    sim_detached: torch.Tensor,
    selected_idx: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[float]]:
    """Measure mean cosine hardness and false-negative rate on selected negatives."""
    mean_hardness = float(sim_detached.gather(1, selected_idx).mean().item())
    fnr: Optional[float] = None
    if labels is not None and labels.numel() > 0 and bool((labels >= 0).all()):
        labels_2b = torch.cat([labels, labels], dim=0).to(selected_idx.device)
        anchor_labels = labels_2b.unsqueeze(1)
        neg_labels = labels_2b[selected_idx]
        fnr = float((neg_labels == anchor_labels).float().mean().item())
    return {"mean_hardness": mean_hardness, "fnr_selected": fnr}


class ContrastiveLoss(nn.Module):
    """Unified contrastive loss supporting full-batch, debiased, and subset-mining methods."""

    def __init__(
        self,
        method: str,
        tau: float = 0.2,
        num_negatives: int = 32,
        tau_plus: float = 0.01,
        hcl_beta: float = 1.0,
        bpso_cfg: Optional[BPSOConfig] = None,
        bpso_selector: Optional[SelectorFn] = None,
    ) -> None:
        super().__init__()
        self.method = method.lower()
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method '{method}'. Expected one of {SUPPORTED_METHODS}.")
        self.tau = float(tau)
        self.num_negatives = int(num_negatives)
        self.tau_plus = float(tau_plus)
        self.hcl_beta = float(hcl_beta)
        self.bpso_cfg = bpso_cfg or BPSOConfig(num_negatives=self.num_negatives)
        self.bpso_selector = bpso_selector or default_bpso_selector

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        epoch: int = 1,
        total_epochs: int = 100,
    ) -> Tuple[torch.Tensor, Dict[str, Optional[float]]]:
        """Compute loss in float32 and return (loss, diagnostics)."""
        if z1.shape != z2.shape:
            raise ValueError(f"Shape mismatch: z1={z1.shape} vs z2={z2.shape}")

        # Always compute similarity/exponentials in float32 for AMP numerical stability
        z = torch.cat([z1, z2], dim=0).float()
        two_b = z.shape[0]
        pos_idx, neg_candidates = _build_candidate_indices(two_b, z.device)

        with torch.no_grad():
            z_det = z.detach()
            sim_det = torch.matmul(z_det, z_det.T)

        if self.method == "simclr":
            logits = torch.matmul(z, z.T) / self.tau
            logits.fill_diagonal_(-1e9)
            loss = F.cross_entropy(logits, pos_idx)
            metrics = _compute_selection_metrics(sim_det, neg_candidates, labels)
            return loss, metrics

        if self.method in ("dcl", "hcl"):
            n_neg = neg_candidates.shape[1]
            sim = torch.matmul(z, z.T)
            pos_sim = sim.gather(1, pos_idx.unsqueeze(1)).squeeze(1)  # (2B,)
            neg_sim = sim.gather(1, neg_candidates)  # (2B, N)

            pos_exp = torch.exp(pos_sim / self.tau)
            neg_exp = torch.exp(neg_sim / self.tau)

            if self.method == "hcl":
                imp = torch.exp(self.hcl_beta * (neg_sim / self.tau))
                reweight_neg = (imp * neg_exp).sum(dim=-1) / imp.mean(dim=-1)
            else:
                reweight_neg = neg_exp.sum(dim=-1)

            ng = (-self.tau_plus * n_neg * pos_exp + reweight_neg) / (1.0 - self.tau_plus)
            ng = torch.clamp(ng, min=n_neg * math.exp(-1.0 / self.tau))
            loss = (-torch.log(pos_exp / (pos_exp + ng))).mean()

            metrics = _compute_selection_metrics(sim_det, neg_candidates, labels)
            return loss, metrics

        # Subset-mining methods: random_k, topk, bpso_cnpm
        k = min(self.num_negatives, neg_candidates.shape[1])
        extra_stats: Dict[str, float] = {}

        with torch.no_grad():
            if self.method == "random_k":
                scores = torch.rand((two_b, two_b), device=z.device)
                idx = torch.arange(two_b, device=z.device)
                scores[idx, idx] = -1.0
                scores[idx, pos_idx] = -1.0
                selected_idx = scores.topk(k, dim=1).indices
            elif self.method == "topk":
                scores = sim_det.clone()
                idx = torch.arange(two_b, device=z.device)
                scores[idx, idx] = -1e9
                scores[idx, pos_idx] = -1e9
                selected_idx = scores.topk(k, dim=1).indices
            else:  # bpso_cnpm
                selected_idx, extra_stats = self.bpso_selector(
                    z_det, epoch, total_epochs, self.bpso_cfg
                )
                # Guard against invalid shapes or self/positive leakage from engine
                if selected_idx.shape != (two_b, k):
                    raise ValueError(
                        f"BPSO selector returned shape {selected_idx.shape}, expected {(two_b, k)}"
                    )

        # Subset InfoNCE loss (gradients flow through z on positive + selected K negatives)
        pos_logit = ((z * z[pos_idx]).sum(dim=-1, keepdim=True)) / self.tau  # (2B, 1)
        neg_logits = ((z.unsqueeze(1) * z[selected_idx]).sum(dim=-1)) / self.tau  # (2B, K)
        logits = torch.cat([pos_logit, neg_logits], dim=1)
        targets = torch.zeros(two_b, dtype=torch.long, device=z.device)
        loss = F.cross_entropy(logits, targets)

        metrics = _compute_selection_metrics(sim_det, selected_idx, labels)
        metrics.update(extra_stats)
        return loss, metrics
