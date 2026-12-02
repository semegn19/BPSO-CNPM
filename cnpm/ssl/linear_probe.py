"""Frozen feature extraction, linear probe evaluation, and kNN evaluation."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen 512-d backbone features h = f(x) and labels."""
    was_training = model.training
    model.eval()
    feats = []
    labels = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        h = model.encode(images).float().cpu()
        feats.append(h)
        labels.append(targets.cpu())
    if was_training:
        model.train()
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def _accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1, 5)) -> Dict[int, float]:
    maxk = min(max(topk), logits.shape[1])
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    out: Dict[int, float] = {}
    for k in topk:
        kk = min(k, logits.shape[1])
        correct_k = correct[:kk].reshape(-1).float().sum(0)
        out[k] = float((correct_k * (100.0 / targets.size(0))).item())
    return out


@torch.no_grad()
def evaluate_knn(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    k: int = 200,
    tau: float = 0.1,
    chunk_size: int = 512,
    device: torch.device | None = None,
) -> Dict[str, float]:
    """Weighted cosine kNN classifier on frozen backbone features."""
    eval_device = device or torch.device("cpu")
    tr_f = F.normalize(train_features.to(eval_device), dim=-1)
    tr_y = train_labels.to(eval_device)
    te_f = F.normalize(test_features.to(eval_device), dim=-1)
    te_y = test_labels.to(eval_device)

    k_eff = min(k, tr_f.shape[0])
    top1_correct = 0
    top5_correct = 0
    total = te_f.shape[0]

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        sim = torch.matmul(te_f[start:end], tr_f.T)  # (C, N_train)
        top_sim, top_idx = sim.topk(k_eff, dim=1, largest=True, sorted=True)
        top_labels = tr_y[top_idx]  # (C, k_eff)

        weights = torch.exp(top_sim / tau)
        scores = torch.zeros((end - start, num_classes), device=eval_device, dtype=weights.dtype)
        scores.scatter_add_(1, top_labels, weights)

        _, preds = scores.topk(min(5, num_classes), dim=1, largest=True, sorted=True)
        targets = te_y[start:end].unsqueeze(1)
        top1_correct += int((preds[:, :1] == targets).any(dim=1).sum().item())
        top5_correct += int((preds == targets).any(dim=1).sum().item())

    return {
        "knn_top1": 100.0 * top1_correct / max(1, total),
        "knn_top5": 100.0 * top5_correct / max(1, total),
    }


def evaluate_linear_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 0.1,
    device: torch.device | None = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Train a linear classifier for 100 epochs on frozen features and evaluate Top-1/Top-5."""
    eval_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_dim = train_features.shape[1]

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_ds = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    classifier = nn.Linear(feat_dim, num_classes).to(eval_device)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=lr, momentum=0.9, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()

    classifier.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx = bx.to(eval_device, non_blocking=True)
            by = by.to(eval_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classifier(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    classifier.eval()
    with torch.no_grad():
        logits = classifier(test_features.to(eval_device))
        acc = _accuracy_topk(logits, test_labels.to(eval_device), topk=(1, 5))

    return {
        "linear_probe_top1": acc[1],
        "linear_probe_top5": acc[5],
    }


def run_frozen_evaluation(
    model: nn.Module,
    frozen_train_loader: DataLoader,
    eval_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    probe_epochs: int = 100,
    probe_lr: float = 0.1,
    knn_k: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    """Extract frozen features once and compute both kNN and Linear Probe metrics."""
    tr_f, tr_y = extract_features(model, frozen_train_loader, device)
    te_f, te_y = extract_features(model, eval_loader, device)

    knn_metrics = evaluate_knn(
        tr_f, tr_y, te_f, te_y, num_classes=num_classes, k=knn_k, device=device
    )
    probe_metrics = evaluate_linear_probe(
        tr_f,
        tr_y,
        te_f,
        te_y,
        num_classes=num_classes,
        epochs=probe_epochs,
        lr=probe_lr,
        device=device,
        seed=seed,
    )
    return {**probe_metrics, **knn_metrics}
