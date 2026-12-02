"""CLI entrypoint for Level B end-to-end contrastive training and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from cnpm.ssl.losses import SUPPORTED_METHODS
from cnpm.ssl.train import train_level_b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Level B SSL training and linear probe.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=SUPPORTED_METHODS,
        help="Contrastive training method.",
    )
    parser.add_argument("--seed", type=int, required=True, help="Random seed.")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume from.",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from checkpoints/<run_name>/last.pt if it exists.",
    )
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    resume_path = args.resume
    if resume_path is None and args.auto_resume:
        dataset = cfg["dataset"].lower()
        ckpt_dir = Path(cfg.get("ckpt_dir", "checkpoints")) / f"{dataset}_{args.method}_seed{args.seed}"
        candidate = ckpt_dir / "last.pt"
        if candidate.exists():
            resume_path = str(candidate)
            print(f"Auto-resuming from {resume_path}", flush=True)

    train_level_b(config=cfg, method=args.method, seed=args.seed, resume_path=resume_path)


if __name__ == "__main__":
    main()
