"""Unit and integration tests for the Level B SSL training and evaluation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch

from PIL import Image
import numpy as np

from cnpm.data.loaders import (
    DATASET_SPECS,
    _stratified_split_indices,
    build_eval_transform,
    build_simclr_transform,
)
from cnpm.engine.bpso_cnpm import BPSOConfig
from cnpm.ssl.linear_probe import evaluate_knn, evaluate_linear_probe
from cnpm.ssl.losses import ContrastiveLoss
from cnpm.ssl.simclr import SimCLRResNet18
from cnpm.ssl.train import _load_checkpoint, _save_checkpoint, set_seed
from experiments.level_b import load_config


def _mock_bpso_selector(
    z: torch.Tensor, epoch: int, total_epochs: int, cfg: BPSOConfig
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Deterministic valid mock selector respecting exclusion of self and positive."""
    two_b = z.shape[0]
    b = two_b // 2
    idx = torch.arange(two_b, device=z.device)
    pos_idx = (idx + b) % two_b
    scores = torch.matmul(z, z.T)
    scores[idx, idx] = -1e9
    scores[idx, pos_idx] = -1e9
    selected = scores.topk(cfg.num_negatives, dim=1).indices
    return selected, {"mock_epoch": float(epoch)}


def test_simclr_model_shapes_and_normalization() -> None:
    model = SimCLRResNet18(proj_dim=128)
    x32 = torch.randn(8, 3, 32, 32)
    h32, z32 = model(x32, return_features=True)
    assert h32.shape == (8, 512)
    assert z32.shape == (8, 128)
    norms = z32.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Also verify STL-10 64x64 compatibility
    x64 = torch.randn(4, 3, 64, 64)
    h64, z64 = model(x64, return_features=True)
    assert h64.shape == (4, 512)
    assert z64.shape == (4, 128)


def test_hcl_dcl_reduce_to_simclr_when_unbiased() -> None:
    torch.manual_seed(0)
    z1 = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1)
    z2 = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1)

    l_simclr, _ = ContrastiveLoss("simclr", tau=0.2)(z1, z2)
    l_dcl_0, _ = ContrastiveLoss("dcl", tau=0.2, tau_plus=0.0)(z1, z2)
    l_hcl_0, _ = ContrastiveLoss("hcl", tau=0.2, tau_plus=0.0, hcl_beta=0.0)(z1, z2)

    assert torch.allclose(l_simclr, l_dcl_0, atol=1e-5)
    assert torch.allclose(l_simclr, l_hcl_0, atol=1e-5)


def test_all_losses_backward_and_metrics() -> None:
    torch.manual_seed(42)
    labels = torch.randint(0, 10, (16,))

    for method in ("simclr", "random_k", "topk", "dcl", "hcl", "bpso_cnpm"):
        z1 = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1).requires_grad_(True)
        z2 = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1).requires_grad_(True)
        selector = _mock_bpso_selector if method == "bpso_cnpm" else None

        criterion = ContrastiveLoss(
            method=method,
            tau=0.2,
            num_negatives=8,
            tau_plus=0.1,
            hcl_beta=1.0,
            bpso_selector=selector,
        )
        loss, metrics = criterion(z1, z2, labels=labels, epoch=1, total_epochs=10)
        assert torch.isfinite(loss)
        assert metrics["fnr_selected"] is not None
        assert 0.0 <= float(metrics["fnr_selected"]) <= 1.0  # type: ignore[arg-type]
        assert -1.0 <= float(metrics["mean_hardness"]) <= 1.0  # type: ignore[arg-type]

        loss.backward()
        assert z1.grad is not None and torch.isfinite(z1.grad).all()
        assert z2.grad is not None and torch.isfinite(z2.grad).all()

    # Unlabeled batch (-1) should produce fnr_selected = None without crashing
    z1 = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1)
    z2 = torch.nn.functional.normalize(torch.randn(16, 128), dim=-1)
    unlabeled = torch.full((16,), -1, dtype=torch.long)
    _, metrics = ContrastiveLoss("simclr", tau=0.2)(z1, z2, labels=unlabeled)
    assert metrics["fnr_selected"] is None


def test_linear_probe_and_knn_on_separable_features() -> None:
    torch.manual_seed(7)
    num_classes = 5
    dim = 64
    centers = torch.eye(num_classes, dim) * 5.0
    train_y = torch.arange(num_classes).repeat_interleave(40)
    test_y = torch.arange(num_classes).repeat_interleave(10)
    train_f = centers[train_y] + 0.1 * torch.randn(len(train_y), dim)
    test_f = centers[test_y] + 0.1 * torch.randn(len(test_y), dim)

    knn_res = evaluate_knn(train_f, train_y, test_f, test_y, num_classes=num_classes, k=10)
    probe_res = evaluate_linear_probe(
        train_f, train_y, test_f, test_y, num_classes=num_classes, epochs=20, lr=0.1, seed=0
    )
    assert knn_res["knn_top1"] > 95.0
    assert probe_res["linear_probe_top1"] > 95.0


def test_checkpoint_save_and_resume_equivalence(tmp_path: Path) -> None:
    device = torch.device("cpu")
    set_seed(123, deterministic=True)
    m1 = SimCLRResNet18(proj_dim=128)
    o1 = torch.optim.SGD(m1.parameters(), lr=0.06, momentum=0.9)
    s1 = torch.optim.lr_scheduler.CosineAnnealingLR(o1, T_max=4)
    sc1 = torch.amp.GradScaler("cuda", enabled=False)
    crit = ContrastiveLoss("simclr", tau=0.2)

    losses_straight = []
    ckpt_path = tmp_path / "ckpt.pt"
    for ep in range(1, 5):
        x1 = torch.randn(8, 3, 32, 32)
        x2 = torch.randn(8, 3, 32, 32)
        o1.zero_grad(set_to_none=True)
        loss, _ = crit(m1(x1), m1(x2))
        loss.backward()
        o1.step()
        s1.step()
        losses_straight.append(float(loss.item()))
        if ep == 2:
            _save_checkpoint(ckpt_path, ep, m1, o1, s1, sc1)

    m2 = SimCLRResNet18(proj_dim=128)
    o2 = torch.optim.SGD(m2.parameters(), lr=0.06, momentum=0.9)
    s2 = torch.optim.lr_scheduler.CosineAnnealingLR(o2, T_max=4)
    sc2 = torch.amp.GradScaler("cuda", enabled=False)
    loaded_ep = _load_checkpoint(ckpt_path, m2, o2, s2, sc2, device)
    assert loaded_ep == 2

    losses_resumed = []
    for _ in range(3, 5):
        x1 = torch.randn(8, 3, 32, 32)
        x2 = torch.randn(8, 3, 32, 32)
        o2.zero_grad(set_to_none=True)
        loss, _ = crit(m2(x1), m2(x2))
        loss.backward()
        o2.step()
        s2.step()
        losses_resumed.append(float(loss.item()))

    assert abs(losses_straight[2] - losses_resumed[0]) < 1e-6
    assert abs(losses_straight[3] - losses_resumed[1]) < 1e-6


def test_transforms_splits_and_configs() -> None:
    # Verify CIFAR-100 (32x32) and STL-10 (96->64) transforms
    for name, src_size, expected_size in (("cifar100", 32, 32), ("stl10", 96, 64)):
        spec = DATASET_SPECS[name]
        img = Image.fromarray(
            np.random.randint(0, 255, (src_size, src_size, 3), dtype=np.uint8)
        )
        v1, v2 = build_simclr_transform(spec)(img)
        ev = build_eval_transform(spec)(img)
        assert v1.shape == (3, expected_size, expected_size)
        assert v2.shape == (3, expected_size, expected_size)
        assert ev.shape == (3, expected_size, expected_size)

    # Verify stratified split has no overlap and preserves all classes
    targets = np.repeat(np.arange(10), 20)
    tr_idx, val_idx = _stratified_split_indices(targets, val_fraction=0.1, split_seed=0)
    assert len(tr_idx) == 180 and len(val_idx) == 20
    assert len(set(tr_idx.tolist()) & set(val_idx.tolist())) == 0

    # Verify YAML configs load cleanly
    c100 = load_config("configs/level_b_cifar100.yaml")
    stl = load_config("configs/level_b_stl10.yaml")
    assert c100["dataset"] == "cifar100" and c100["epochs"] == 100
    assert stl["dataset"] == "stl10" and stl["epochs"] == 50
