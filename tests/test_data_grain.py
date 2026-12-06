"""Behavioral and deterministic checkpoint/resume tests for ``realesrgan_jax.data``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import grain
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest
from PIL import Image

from realesrgan_jax.data import (
    DatasetConfig,
    ImageDirectorySource,
    PairedDatasetConfig,
    PairedImageSource,
    build_paired_dataset,
    build_realesrgan_dataset,
)
from realesrgan_jax.degradation import DegradationConfig, KernelConfig, second_order_degrade

if TYPE_CHECKING:
    from pathlib import Path


def _write_synthetic_images(
    root: Path,
    count: int,
    sizes: list[tuple[int, int]],
    *,
    prefix: str = "img",
) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    paths: list[Path] = []
    for i in range(count):
        h, w = sizes[i % len(sizes)]
        arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        path = root / f"{prefix}_{i:03d}.png"
        Image.fromarray(arr, mode="RGB").save(path)
        paths.append(path)
    return paths


def test_image_directory_source_scan_and_meta_info(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    paths = _write_synthetic_images(gt_dir, count=5, sizes=[(40, 48), (64, 64)])

    src = ImageDirectorySource(gt_dir)
    assert isinstance(src, grain.sources.RandomAccessDataSource)
    assert len(src) == 5
    rec0 = src[0]
    gt0 = rec0["gt"]
    assert isinstance(gt0, np.ndarray)
    assert gt0.shape == (40, 48, 3)
    assert gt0.dtype == np.float32
    assert float(gt0.min()) >= 0.0
    assert float(gt0.max()) <= 1.0
    assert rec0["gt_path"] == str(paths[0])

    # Meta-info subset with trailing metadata tokens (Real-ESRGAN format)
    meta_file = tmp_path / "meta_info.txt"
    meta_file.write_text(
        f"{paths[2].name} (40, 48, 3)\n{paths[0].name} (40, 48, 3)\n",
        encoding="utf-8",
    )
    src_meta = ImageDirectorySource(gt_dir, meta_info=meta_file)
    assert len(src_meta) == 2
    assert src_meta[0]["gt_path"] == str(paths[2])
    assert src_meta[1]["gt_path"] == str(paths[0])


def test_realesrgan_dataset_shapes_determinism_and_orbax_checkpoint_resume(tmp_path: Path) -> None:
    gt_dir = tmp_path / "hr_images"
    # Mix images smaller than crop_size (reflect-padded) and larger than crop_size (random-cropped)
    _write_synthetic_images(gt_dir, count=12, sizes=[(32, 32), (80, 96), (64, 48)])

    cfg = DatasetConfig(
        gt_root=gt_dir,
        crop_size=64,
        use_hflip=True,
        use_rot=True,
        batch_size=3,
        drop_remainder=True,
        shuffle=True,
        seed=42,
        num_epochs=3,
        kernel_config=KernelConfig(kernel_size=21),
    )

    # Same seed produces identical batches
    iter_a = iter(build_realesrgan_dataset(cfg))
    iter_b = iter(build_realesrgan_dataset(cfg))
    batch_a0 = next(iter_a)
    batch_b0 = next(iter_b)

    assert batch_a0["gt"].shape == (3, 64, 64, 3)
    assert batch_a0["gt"].dtype == np.float32
    assert batch_a0["kernel1"].shape == (3, 21, 21)
    assert batch_a0["kernel2"].shape == (3, 21, 21)
    assert batch_a0["sinc_kernel"].shape == (3, 21, 21)
    for k in ("gt", "kernel1", "kernel2", "sinc_kernel"):
        np.testing.assert_array_equal(batch_a0[k], batch_b0[k])

    # Every generated kernel is normalized to sum ~ 1
    for kname in ("kernel1", "kernel2", "sinc_kernel"):
        np.testing.assert_allclose(batch_a0[kname].sum(axis=(1, 2)), 1.0, atol=1e-5)

    # Advance a few steps, checkpoint with Orbax + grain.checkpoint, resume and verify exact parity
    for _ in range(3):
        next(iter_a)

    ckpt_dir = tmp_path / "grain_ckpt"
    with ocp.CheckpointManager(ckpt_dir) as mngr:
        mngr.save(
            step=4,
            args=ocp.args.Composite(data_iter=grain.checkpoint.CheckpointSave(iter_a)),
            force=True,
        )
        mngr.wait_until_finished()

    resumed_iter = iter(build_realesrgan_dataset(cfg))
    with ocp.CheckpointManager(ckpt_dir) as mngr:
        mngr.restore(
            step=4,
            args=ocp.args.Composite(data_iter=grain.checkpoint.CheckpointRestore(resumed_iter)),
        )

    for _ in range(4):
        expected_batch = next(iter_a)
        actual_batch = next(resumed_iter)
        for k in ("gt", "kernel1", "kernel2", "sinc_kernel"):
            np.testing.assert_array_equal(actual_batch[k], expected_batch[k])

    # End-to-end integration into pure-JAX second_order_degrade on GPU
    lq, _, gt_usm = jax.jit(second_order_degrade, static_argnames=("config",))(
        jax.random.key(0),
        jnp.asarray(batch_a0["gt"]),
        jnp.asarray(batch_a0["kernel1"]),
        jnp.asarray(batch_a0["kernel2"]),
        jnp.asarray(batch_a0["sinc_kernel"]),
        config=DegradationConfig(scale=4, resize_scales=(0.5, 1.0), resize_scales2=(0.5, 1.0)),
    )
    assert lq.shape == (3, 16, 16, 3)
    assert gt_usm.shape == (3, 64, 64, 3)
    assert bool(jnp.all(jnp.isfinite(lq)))


def test_paired_image_source_and_synchronized_crop_augmentation(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    lq_dir = tmp_path / "lq"
    gt_dir.mkdir()
    lq_dir.mkdir()

    # Construct 2x-aligned images where each 2x2 GT block equals the corresponding LQ pixel
    scale = 2
    for i in range(6):
        h_lq, w_lq = 24, 24
        yy, xx = np.meshgrid(
            np.linspace(0, 200, h_lq, dtype=np.uint8),
            np.linspace(0, 200, w_lq, dtype=np.uint8),
            indexing="ij",
        )
        lq_arr = np.stack([yy, xx, np.full_like(xx, i * 30)], axis=-1)
        gt_arr = np.repeat(np.repeat(lq_arr, scale, axis=0), scale, axis=1)
        Image.fromarray(gt_arr, mode="RGB").save(gt_dir / f"sample_{i:02d}.png")
        Image.fromarray(lq_arr, mode="RGB").save(lq_dir / f"sample_{i:02d}x2.png")

    src = PairedImageSource(gt_dir, lq_dir, lq_suffix="x2")
    assert isinstance(src, grain.sources.RandomAccessDataSource)
    assert len(src) == 6

    cfg = PairedDatasetConfig(
        gt_root=gt_dir,
        lq_root=lq_dir,
        scale=2,
        lq_suffix="x2",
        gt_size=32,
        use_hflip=True,
        use_rot=True,
        batch_size=2,
        drop_remainder=True,
        shuffle=True,
        seed=7,
        num_epochs=2,
    )
    ds_iter = iter(build_paired_dataset(cfg))
    batch = next(ds_iter)
    gt_b = batch["gt"]
    lq_b = batch["lq"]
    assert gt_b.shape == (2, 32, 32, 3)
    assert lq_b.shape == (2, 16, 16, 3)

    # Verify crop + flip + rot90 were applied identically to GT and LQ:
    # every 2x2 block of GT must still exactly equal the corresponding LQ pixel!
    gt_down = gt_b.reshape(2, 16, 2, 16, 2, 3).mean(axis=(2, 4))
    np.testing.assert_allclose(gt_down, lq_b, atol=1e-6)


def test_dataset_disjoint_sharding_and_mp_prefetch(tmp_path: Path) -> None:
    gt_dir = tmp_path / "nested_gt"
    paths = _write_synthetic_images(gt_dir / "sub", count=6, sizes=[(24, 24)])

    with pytest.raises(ValueError, match="shard_index"):
        DatasetConfig(gt_root=gt_dir, shard_index=0)
    with pytest.raises(ValueError, match="shard_count"):
        DatasetConfig(gt_root=gt_dir, shard_index=2, shard_count=2)

    shard0 = list(
        build_realesrgan_dataset(
            DatasetConfig(
                gt_root=gt_dir,
                crop_size=16,
                batch_size=1,
                shuffle=False,
                num_epochs=1,
                shard_index=0,
                shard_count=2,
                include_paths=True,
            )
        )
    )
    shard1 = list(
        build_realesrgan_dataset(
            DatasetConfig(
                gt_root=gt_dir,
                crop_size=16,
                batch_size=1,
                shuffle=False,
                num_epochs=1,
                shard_index=1,
                shard_count=2,
                include_paths=True,
            )
        )
    )
    seen0 = {str(b["gt_path"][0]) for b in shard0}
    seen1 = {str(b["gt_path"][0]) for b in shard1}
    assert len(shard0) == len(shard1) == 3
    assert seen0.isdisjoint(seen1)
    assert seen0 | seen1 == {str(p) for p in paths}

    mp_batches = list(
        build_realesrgan_dataset(
            DatasetConfig(
                gt_root=gt_dir,
                crop_size=16,
                batch_size=2,
                num_epochs=1,
                worker_count=2,
                worker_buffer_size=2,
            )
        )
    )
    assert len(mp_batches) == 3
    for batch in mp_batches:
        assert batch["gt"].shape == (2, 16, 16, 3)
        assert bool(np.all(np.isfinite(batch["gt"])))
