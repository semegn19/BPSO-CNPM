"""Data loaders and augmentation pipelines for CIFAR-100 and STL-10."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    image_size: int
    num_classes: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    use_blur: bool
    class_prior: float  # tau+ used by DCL and HCL


DATASET_SPECS = {
    "cifar100": DatasetSpec(
        name="cifar100",
        image_size=32,
        num_classes=100,
        mean=(0.5071, 0.4867, 0.4408),
        std=(0.2675, 0.2565, 0.2761),
        use_blur=False,
        class_prior=0.01,
    ),
    "stl10": DatasetSpec(
        name="stl10",
        image_size=64,
        num_classes=10,
        mean=(0.4467, 0.4398, 0.4066),
        std=(0.2603, 0.2566, 0.2713),
        use_blur=True,
        class_prior=0.10,
    ),
}


class TwoCropsTransform:
    """Apply stochastic SimCLR augmentations twice to produce two correlated views."""

    def __init__(self, base_transform: transforms.Compose) -> None:
        self.base_transform = base_transform

    def __call__(self, x):
        return self.base_transform(x), self.base_transform(x)


def build_simclr_transform(spec: DatasetSpec) -> TwoCropsTransform:
    """Build standard SimCLR augmentation pipeline for a given dataset spec."""
    ops = [
        transforms.RandomResizedCrop(spec.image_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)],
            p=0.8,
        ),
        transforms.RandomGrayscale(p=0.2),
    ]
    if spec.use_blur:
        ops.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
                p=0.5,
            )
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)])
    return TwoCropsTransform(transforms.Compose(ops))


def build_probe_train_transform(spec: DatasetSpec) -> transforms.Compose:
    """Build weak spatial augmentation transform for linear probe training."""
    padding = max(4, spec.image_size // 8)
    ops = []
    if spec.name == "stl10":
        ops.append(transforms.Resize((spec.image_size, spec.image_size)))
    ops.extend(
        [
            transforms.RandomCrop(spec.image_size, padding=padding),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )
    return transforms.Compose(ops)


def build_eval_transform(spec: DatasetSpec) -> transforms.Compose:
    """Build deterministic evaluation transform."""
    ops = []
    if spec.name == "stl10":
        ops.append(transforms.Resize((spec.image_size, spec.image_size)))
    ops.extend([transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)])
    return transforms.Compose(ops)


def _stratified_split_indices(
    targets: np.ndarray, val_fraction: float, split_seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically split dataset indices into stratified train and val subsets."""
    rng = np.random.default_rng(split_seed)
    train_idx = []
    val_idx = []
    for cls in np.unique(targets):
        cls_idx = np.where(targets == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_fraction)))
        val_idx.append(cls_idx[:n_val])
        train_idx.append(cls_idx[n_val:])
    train_arr = np.concatenate(train_idx)
    val_arr = np.concatenate(val_idx)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    return train_arr, val_arr


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def get_ssl_loader(
    dataset: str,
    data_dir: str,
    batch_size: int = 256,
    num_workers: int = 2,
    seed: int = 0,
    val_split: bool = False,
    val_fraction: float = 0.1,
    split_seed: int = 0,
) -> DataLoader:
    """Create the self-supervised pre-training DataLoader (drop_last=True)."""
    key = dataset.lower()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {list(DATASET_SPECS)}.")
    spec = DATASET_SPECS[key]
    transform = build_simclr_transform(spec)

    if key == "cifar100":
        ds = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform)
        if val_split:
            train_idx, _ = _stratified_split_indices(
                np.asarray(ds.targets), val_fraction=val_fraction, split_seed=split_seed
            )
            ds = Subset(ds, train_idx.tolist())
    else:
        ds = datasets.STL10(root=data_dir, split="train+unlabeled", download=True, transform=transform)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def get_probe_loaders(
    dataset: str,
    data_dir: str,
    batch_size: int = 256,
    num_workers: int = 2,
    val_split: bool = False,
    val_fraction: float = 0.1,
    split_seed: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Create (aug_train_loader, frozen_train_loader, eval_loader, num_classes) for linear probe and kNN."""
    key = dataset.lower()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {list(DATASET_SPECS)}.")
    spec = DATASET_SPECS[key]
    train_aug_tf = build_probe_train_transform(spec)
    eval_tf = build_eval_transform(spec)

    if key == "cifar100":
        aug_ds = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_aug_tf)
        clean_ds = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=eval_tf)
        if val_split:
            train_idx, val_idx = _stratified_split_indices(
                np.asarray(clean_ds.targets), val_fraction=val_fraction, split_seed=split_seed
            )
            aug_train_ds = Subset(aug_ds, train_idx.tolist())
            frozen_train_ds = Subset(clean_ds, train_idx.tolist())
            eval_ds = Subset(clean_ds, val_idx.tolist())
        else:
            aug_train_ds = aug_ds
            frozen_train_ds = clean_ds
            eval_ds = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=eval_tf)
    else:
        aug_train_ds = datasets.STL10(root=data_dir, split="train", download=True, transform=train_aug_tf)
        frozen_train_ds = datasets.STL10(root=data_dir, split="train", download=True, transform=eval_tf)
        if val_split:
            train_idx, val_idx = _stratified_split_indices(
                np.asarray(frozen_train_ds.labels), val_fraction=val_fraction, split_seed=split_seed
            )
            aug_train_ds = Subset(aug_train_ds, train_idx.tolist())
            eval_ds = Subset(frozen_train_ds, val_idx.tolist())
            frozen_train_ds = Subset(frozen_train_ds, train_idx.tolist())
        else:
            eval_ds = datasets.STL10(root=data_dir, split="test", download=True, transform=eval_tf)

    pin = torch.cuda.is_available()
    aug_train_loader = DataLoader(
        aug_train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin
    )
    frozen_train_loader = DataLoader(
        frozen_train_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    return aug_train_loader, frozen_train_loader, eval_loader, spec.num_classes


def get_labeled_ssl_loader(
    dataset: str,
    data_dir: str,
    batch_size: int = 256,
    num_workers: int = 2,
    max_samples: int = 5000,
    seed: int = 0,
) -> DataLoader:
    """Create a labeled two-view DataLoader for snapshot exports and FNR evaluation."""
    key = dataset.lower()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {list(DATASET_SPECS)}.")
    spec = DATASET_SPECS[key]
    transform = build_simclr_transform(spec)

    if key == "cifar100":
        ds = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform)
    else:
        # Use labeled 'train' split (5,000 images) so test split remains untouched
        # and Level A receives real class labels for false-negative rate measurement.
        ds = datasets.STL10(root=data_dir, split="train", download=True, transform=transform)

    if max_samples is not None and len(ds) > max_samples:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(ds), size=max_samples, replace=False)
        ds = Subset(ds, indices.tolist())

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
