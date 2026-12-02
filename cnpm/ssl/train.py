"""Level B SSL training loop with checkpointing, snapshot export, and JSONL logging."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from cnpm.data.loaders import (
    DATASET_SPECS,
    get_labeled_ssl_loader,
    get_probe_loaders,
    get_ssl_loader,
)
from cnpm.engine.bpso_cnpm import BPSOConfig
from cnpm.ssl.linear_probe import run_frozen_evaluation
from cnpm.ssl.losses import ContrastiveLoss, SelectorFn
from cnpm.ssl.simclr import SimCLRResNet18


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Fix seeds across python random, numpy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_commit() -> str:
    """Return short git commit hash if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def get_hardware_info(device: torch.device) -> Dict[str, Any]:
    """Capture hardware and software versions for Section 4 reproducibility."""
    info: Dict[str, Any] = {
        "device_type": device.type,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
        "gpu_count": 0,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_count"] = torch.cuda.device_count()
    return info


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, Any] = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["rng_cuda"] = torch.cuda.get_rng_state_all()
    tmp_path = path.with_suffix(".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def _load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> int:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    random.setstate(ckpt["rng_python"])
    np.random.set_state(ckpt["rng_numpy"])
    torch.set_rng_state(ckpt["rng_torch"].cpu())
    if torch.cuda.is_available() and "rng_cuda" in ckpt:
        torch.cuda.set_rng_state_all([t.cpu() for t in ckpt["rng_cuda"]])
    return int(ckpt["epoch"])


@torch.no_grad()
def export_snapshot(
    model: SimCLRResNet18,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
    dataset: str,
    epoch: int,
    seed: int,
    commit_hash: str,
) -> None:
    """Export frozen two-view projection embeddings (z1, z2) and labels for Level A."""
    was_training = model.training
    model.eval()
    z1_list, z2_list, y_list = [], [], []
    for (v1, v2), labels in loader:
        v1 = v1.to(device, non_blocking=True)
        v2 = v2.to(device, non_blocking=True)
        z1_list.append(model(v1).float().cpu())
        z2_list.append(model(v2).float().cpu())
        y_list.append(labels.cpu())
    if was_training:
        model.train()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "z1": torch.cat(z1_list, dim=0),
            "z2": torch.cat(z2_list, dim=0),
            "labels": torch.cat(y_list, dim=0),
            "dataset": dataset,
            "epoch": epoch,
            "seed": seed,
            "git_commit": commit_hash,
        },
        out_path,
    )


@torch.no_grad()
def evaluate_labeled_fnr(
    model: SimCLRResNet18,
    criterion: ContrastiveLoss,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    max_batches: int = 4,
) -> Dict[str, Optional[float]]:
    """Measure FNR and hardness on labeled batches (useful when SSL split is unlabeled)."""
    was_training = model.training
    model.eval()
    fnrs: List[float] = []
    hardnesses: List[float] = []
    for b_idx, ((v1, v2), labels) in enumerate(loader):
        if b_idx >= max_batches:
            break
        v1 = v1.to(device, non_blocking=True)
        v2 = v2.to(device, non_blocking=True)
        z1 = model(v1)
        z2 = model(v2)
        _, metrics = criterion(z1, z2, labels=labels, epoch=epoch, total_epochs=total_epochs)
        if metrics.get("fnr_selected") is not None:
            fnrs.append(float(metrics["fnr_selected"]))  # type: ignore[arg-type]
        if metrics.get("mean_hardness") is not None:
            hardnesses.append(float(metrics["mean_hardness"]))  # type: ignore[arg-type]
    if was_training:
        model.train()
    return {
        "fnr_selected": float(np.mean(fnrs)) if fnrs else None,
        "mean_hardness": float(np.mean(hardnesses)) if hardnesses else None,
    }


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def train_level_b(
    config: Dict[str, Any],
    method: str,
    seed: int,
    resume_path: Optional[str] = None,
    bpso_selector: Optional[SelectorFn] = None,
) -> List[Dict[str, Any]]:
    """Run full Level B pre-training, periodic snapshots, and linear probe/kNN evaluation."""
    set_seed(seed, deterministic=bool(config.get("deterministic", False)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("amp", True)) and device.type == "cuda"

    dataset = config["dataset"].lower()
    spec = DATASET_SPECS[dataset]
    data_dir = config.get("data_dir", "./data")
    batch_size = int(config.get("batch_size", 256))
    epochs = int(config.get("epochs", 100 if dataset == "cifar100" else 50))
    warmup_epochs = int(config.get("warmup_epochs", 10))
    num_workers = int(config.get("num_workers", 2))
    val_split = bool(config.get("val_split", False))

    base_lr = float(config.get("base_lr", 0.06)) * (batch_size / 256.0)
    momentum = float(config.get("momentum", 0.9))
    weight_decay = float(config.get("weight_decay", 5e-4))
    tau = float(config.get("tau", 0.2))
    num_negatives = int(config.get("num_negatives", 32))
    tau_plus = float(config.get("tau_plus", spec.class_prior))
    hcl_beta = float(config.get("hcl_beta", 1.0))

    probe_epochs = int(config.get("probe_epochs", 100))
    probe_lr = float(config.get("probe_lr", 0.1))
    knn_k = int(config.get("knn_k", 200))
    eval_every = int(config.get("eval_every", 10))
    ckpt_every = int(config.get("ckpt_every", 10))
    save_last_every = int(config.get("save_last_every", 5))
    snapshot_epochs = set(int(e) for e in config.get("snapshot_epochs", []))

    run_name = f"{dataset}_{method}_seed{seed}"
    log_path = Path(config.get("log_dir", "logs/level_b")) / f"{run_name}.jsonl"
    ckpt_dir = Path(config.get("ckpt_dir", "checkpoints")) / run_name
    snap_dir = Path(config.get("snapshot_dir", "snapshots"))
    commit_hash = get_git_commit()
    hardware_info = get_hardware_info(device)

    ssl_loader = get_ssl_loader(
        dataset=dataset,
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        val_split=val_split,
    )
    _, frozen_train_loader, eval_loader, num_classes = get_probe_loaders(
        dataset=dataset,
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        val_split=val_split,
    )
    labeled_ssl_loader = None
    if snapshot_epochs or dataset == "stl10":
        labeled_ssl_loader = get_labeled_ssl_loader(
            dataset=dataset,
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            max_samples=int(config.get("snapshot_samples", 5000)),
            seed=seed,
        )

    model = SimCLRResNet18(proj_dim=int(config.get("proj_dim", 128))).to(device)
    bpso_cfg = BPSOConfig(
        pool_size=int(config.get("pool_size", 128)),
        num_negatives=num_negatives,
        swarm_size=int(config.get("swarm_size", 20)),
        num_iters=int(config.get("swarm_iters", 15)),
        w_max=float(config.get("w_max", 0.9)),
        w_min=float(config.get("w_min", 0.4)),
        c1=float(config.get("c1", 2.0)),
        c2=float(config.get("c2", 2.0)),
        v_max=float(config.get("v_max", 4.0)),
        stagnation_q=int(config.get("stagnation_q", 5)),
        lambda_div=float(config.get("lambda_div", 0.5)),
        lambda_fn=float(config.get("lambda_fn", 1.0)),
        lambda_cur=float(config.get("lambda_cur", 1.0)),
        knn_k=int(config.get("collision_knn_k", 10)),
        delta=float(config.get("collision_delta", 0.5)),
    )
    criterion = ContrastiveLoss(
        method=method,
        tau=tau,
        num_negatives=num_negatives,
        tau_plus=tau_plus,
        hcl_beta=hcl_beta,
        bpso_cfg=bpso_cfg,
        bpso_selector=bpso_selector,
    )

    optimizer = torch.optim.SGD(
        model.parameters(), lr=base_lr, momentum=momentum, weight_decay=weight_decay
    )

    def lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(1e-4, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    if resume_path is not None:
        last_epoch = _load_checkpoint(Path(resume_path), model, optimizer, scheduler, scaler, device)
        start_epoch = last_epoch + 1
        if log_path.exists():
            kept_lines = []
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if int(row.get("epoch", 0)) < start_epoch:
                        kept_lines.append(line)
            with open(log_path, "w", encoding="utf-8") as f:
                f.writelines(kept_lines)
    elif log_path.exists():
        # Fresh run starting from epoch 1: overwrite stale log file if present
        log_path.unlink()

    records: List[Dict[str, Any]] = []
    max_batches_limit = config.get("max_batches_per_epoch")
    run_start_time = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        total_loss = 0.0
        n_batches = 0
        extra_metric_lists: Dict[str, List[float]] = {}

        for b_idx, ((v1, v2), labels) in enumerate(ssl_loader):
            if max_batches_limit is not None and b_idx >= int(max_batches_limit):
                break
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                z1 = model(v1)
                z2 = model(v2)

            loss, metrics = criterion(
                z1, z2, labels=labels, epoch=epoch, total_epochs=epochs
            )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            n_batches += 1
            for k, v in metrics.items():
                if v is not None:
                    extra_metric_lists.setdefault(k, []).append(float(v))

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        sec_per_epoch = time.perf_counter() - t0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else 0.0
        )

        record: Dict[str, Any] = {
            "level": "B",
            "git_commit": commit_hash,
            "hardware": hardware_info,
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "epoch": epoch,
            "total_epochs": epochs,
            "lr": current_lr,
            "train_loss": total_loss / max(1, n_batches),
            "sec_per_epoch": round(sec_per_epoch, 3),
            "elapsed_sec": round(time.perf_counter() - run_start_time, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "fnr_selected": None,
            "mean_hardness": None,
            "config": {
                "batch_size": batch_size,
                "tau": tau,
                "num_negatives": num_negatives,
                "pool_size": bpso_cfg.pool_size,
                "swarm_size": bpso_cfg.swarm_size,
                "swarm_iters": bpso_cfg.num_iters,
                "val_split": val_split,
            },
        }
        for k, vals in extra_metric_lists.items():
            if vals:
                record[k] = float(np.mean(vals))

        is_eval_epoch = (eval_every > 0 and epoch % eval_every == 0) or (epoch == epochs)
        if is_eval_epoch:
            if record["fnr_selected"] is None and labeled_ssl_loader is not None:
                labeled_metrics = evaluate_labeled_fnr(
                    model, criterion, labeled_ssl_loader, device, epoch, epochs
                )
                if labeled_metrics.get("fnr_selected") is not None:
                    record["fnr_selected"] = labeled_metrics["fnr_selected"]
                if record["mean_hardness"] is None and labeled_metrics.get("mean_hardness") is not None:
                    record["mean_hardness"] = labeled_metrics["mean_hardness"]

            eval_metrics = run_frozen_evaluation(
                model=model,
                frozen_train_loader=frozen_train_loader,
                eval_loader=eval_loader,
                num_classes=num_classes,
                device=device,
                probe_epochs=probe_epochs,
                probe_lr=probe_lr,
                knn_k=knn_k,
                seed=seed,
            )
            record.update(eval_metrics)

        if epoch in snapshot_epochs and labeled_ssl_loader is not None:
            snap_path = snap_dir / f"{run_name}_ep{epoch:03d}.pt"
            export_snapshot(
                model=model,
                loader=labeled_ssl_loader,
                device=device,
                out_path=snap_path,
                dataset=dataset,
                epoch=epoch,
                seed=seed,
                commit_hash=commit_hash,
            )

        if (ckpt_every > 0 and epoch % ckpt_every == 0) or (epoch == epochs):
            _save_checkpoint(
                ckpt_dir / f"ckpt_ep{epoch:03d}.pt",
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
            )
        if (save_last_every > 0 and epoch % save_last_every == 0) or (epoch == epochs):
            _save_checkpoint(
                ckpt_dir / "last.pt", epoch, model, optimizer, scheduler, scaler
            )

        _append_jsonl(log_path, record)
        records.append(record)

        msg = (
            f"[{run_name}] ep {epoch:03d}/{epochs:03d} | "
            f"loss={record['train_loss']:.4f} | {record['sec_per_epoch']:.1f}s"
        )
        if "linear_probe_top1" in record:
            msg += (
                f" | LP@1={record['linear_probe_top1']:.2f}%"
                f" | LP@5={record['linear_probe_top5']:.2f}%"
                f" | kNN@1={record['knn_top1']:.2f}%"
            )
        print(msg, flush=True)

    return records
