"""Stage 1 RealESRNet and Stage 2 RealESRGAN training example with Orbax checkpoint resume.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/train_realesrgan.py \\
        --stage realesrnet --data-dir datasets/DF2K --checkpoint-dir checkpoints/stage1 --steps 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

from realesrgan_jax.data import DatasetConfig, build_realesrgan_dataset
from realesrgan_jax.training import (
    CheckpointConfig,
    RealESRGANTrainConfig,
    RealESRNetTrainConfig,
    TrainingCheckpointer,
    load_train_config,
    train_realesrgan,
    train_realesrnet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Real-ESRNet / Real-ESRGAN with JAX.")
    parser.add_argument("--stage", choices=("realesrnet", "realesrgan"), default="realesrnet")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML recipe path.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of GT images.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Orbax checkpoint root.")
    parser.add_argument("--steps", type=int, default=50, help="Maximum training iterations.")
    parser.add_argument("--batch-size", type=int, default=2, help="Training batch size.")
    parser.add_argument("--crop-size", type=int, default=256, help="GT crop patch size.")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from the latest Orbax checkpoint if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.config is not None:
        config = load_train_config(args.config, checkpoint_dir=args.checkpoint_dir)
    elif args.stage == "realesrnet":
        config = RealESRNetTrainConfig(total_iter=args.steps)
    else:
        config = RealESRGANTrainConfig(total_iter=args.steps)

    dataset = build_realesrgan_dataset(
        DatasetConfig(
            gt_root=args.data_dir,
            crop_size=args.crop_size,
            batch_size=args.batch_size,
            seed=config.seed,
        )
    )
    data_iter = iter(dataset)

    ckpt_cfg = CheckpointConfig(
        directory=args.checkpoint_dir,
        save_interval_steps=max(1, min(args.steps, 25)),
        max_to_keep=3,
    )
    with TrainingCheckpointer(ckpt_cfg) as checkpointer:
        if isinstance(config, RealESRNetTrainConfig):
            result = train_realesrnet(
                config,
                data_iter,
                checkpointer=checkpointer,
                max_steps=args.steps,
                resume=args.resume,
            )
        else:
            result = train_realesrgan(
                config,
                data_iter,
                checkpointer=checkpointer,
                max_steps=args.steps,
                resume=args.resume,
            )

    print(f"Finished at step {result.state.step}; logged {len(result.history)} entries.")


if __name__ == "__main__":
    main()
