"""Checkpointable Grain 0.2 data pipelines for Real-ESRGAN and paired SR training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import grain
import numpy as np

from realesrgan_jax.data._source import (
    DEFAULT_IMAGE_EXTENSIONS,
    ImageDirectorySource,
    PairedImageSource,
)
from realesrgan_jax.degradation import KernelConfig, generate_degradation_kernels

if TYPE_CHECKING:
    from etils import epath
    from numpy.typing import NDArray

    from realesrgan_jax.types import ScaleFactor


def _validate_sharding_and_workers(
    *,
    worker_count: int,
    worker_buffer_size: int,
    shard_index: int | None,
    shard_count: int | None,
) -> None:
    if worker_count < 0:
        raise ValueError(f"worker_count must be >= 0, got {worker_count}.")
    if worker_buffer_size <= 0:
        raise ValueError(f"worker_buffer_size must be positive, got {worker_buffer_size}.")
    if (shard_index is None) != (shard_count is None):
        raise ValueError("shard_index and shard_count must both be set or both be None.")
    if shard_count is not None:
        assert shard_index is not None
        if shard_count < 1:
            raise ValueError(f"shard_count must be >= 1, got {shard_count}.")
        if not 0 <= shard_index < shard_count:
            raise ValueError(
                f"shard_index ({shard_index}) must be in [0, shard_count={shard_count})."
            )


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for the Real-ESRGAN synthetic-degradation Grain dataset pipeline.

    Attributes:
        gt_root: Directory containing high-resolution ground-truth images.
        meta_info: Optional meta-info file listing relative GT image paths.
        extensions: Allowed image file extensions when scanning ``gt_root``.
        crop_size: Output square GT patch size; smaller images are reflect-padded,
            larger images are randomly cropped.
        use_hflip: Enable random horizontal flips.
        use_rot: Enable random vertical flips and 90-degree transposes.
        batch_size: Number of samples per batch.
        drop_remainder: Drop the trailing partial batch when finite.
        shuffle: Enable deterministic per-epoch shuffling.
        seed: Global deterministic RNG seed for shuffling and random transforms.
        num_epochs: Number of epochs to iterate; ``None`` repeats indefinitely.
        kernel_config: Blur and sinc kernel generation parameters.
        num_threads: Number of background read threads (``0`` uses Grain's default).
        prefetch_buffer_size: Prefetch queue size when ``num_threads > 0``.
        worker_count: Number of Grain multiprocessing worker processes (``0`` disables).
        worker_buffer_size: Per-worker prefetch buffer size when ``worker_count > 0``.
        shard_index: Optional process/host shard index in ``[0, shard_count)``.
        shard_count: Optional total shard count for multi-host sharding.
        include_paths: Whether to keep ``"gt_path"`` strings in yielded batches.
    """

    gt_root: epath.PathLike
    meta_info: epath.PathLike | None = None
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS
    crop_size: int = 400
    use_hflip: bool = True
    use_rot: bool = False
    batch_size: int = 12
    drop_remainder: bool = True
    shuffle: bool = True
    seed: int = 0
    num_epochs: int | None = None
    kernel_config: KernelConfig = field(default_factory=KernelConfig)
    num_threads: int = 0
    prefetch_buffer_size: int = 16
    worker_count: int = 0
    worker_buffer_size: int = 2
    shard_index: int | None = None
    shard_count: int | None = None
    include_paths: bool = False

    def __post_init__(self) -> None:
        if self.crop_size <= 0:
            raise ValueError(f"crop_size must be positive, got {self.crop_size}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.num_epochs is not None and self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be None or positive, got {self.num_epochs}.")
        _validate_sharding_and_workers(
            worker_count=self.worker_count,
            worker_buffer_size=self.worker_buffer_size,
            shard_index=self.shard_index,
            shard_count=self.shard_count,
        )


@dataclass(frozen=True)
class PairedDatasetConfig:
    """Configuration for paired LR/HR fine-tuning or validation Grain pipelines.

    Attributes:
        gt_root: Directory containing ground-truth images.
        lq_root: Directory containing paired low-quality images.
        scale: Super-resolution scale factor relating GT and LQ dimensions.
        meta_info: Optional meta-info file listing ``<gt_rel> <lq_rel>`` pairs.
        lq_suffix: Optional filename stem suffix for automatic LQ matching (e.g. ``"x4"``).
        extensions: Allowed image file extensions when scanning directories.
        gt_size: Optional square GT crop size (must be divisible by ``scale``);
            when ``None``, yields full images without cropping.
        use_hflip: Enable synchronized random horizontal flips.
        use_rot: Enable synchronized random vertical flips and 90-degree transposes.
        batch_size: Number of samples per batch.
        drop_remainder: Drop the trailing partial batch when finite.
        shuffle: Enable deterministic per-epoch shuffling.
        seed: Global deterministic RNG seed.
        num_epochs: Number of epochs to iterate; ``None`` repeats indefinitely.
        num_threads: Number of background read threads (``0`` uses Grain's default).
        prefetch_buffer_size: Prefetch queue size when ``num_threads > 0``.
        worker_count: Number of Grain multiprocessing worker processes (``0`` disables).
        worker_buffer_size: Per-worker prefetch buffer size when ``worker_count > 0``.
        shard_index: Optional process/host shard index in ``[0, shard_count)``.
        shard_count: Optional total shard count for multi-host sharding.
        include_paths: Whether to keep ``"gt_path"`` and ``"lq_path"`` strings in batches.
    """

    gt_root: epath.PathLike
    lq_root: epath.PathLike
    scale: ScaleFactor = 4
    meta_info: epath.PathLike | None = None
    lq_suffix: str = ""
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS
    gt_size: int | None = 256
    use_hflip: bool = True
    use_rot: bool = True
    batch_size: int = 12
    drop_remainder: bool = True
    shuffle: bool = True
    seed: int = 0
    num_epochs: int | None = None
    num_threads: int = 0
    prefetch_buffer_size: int = 16
    worker_count: int = 0
    worker_buffer_size: int = 2
    shard_index: int | None = None
    shard_count: int | None = None
    include_paths: bool = False

    def __post_init__(self) -> None:
        if self.gt_size is not None and (self.gt_size <= 0 or self.gt_size % self.scale != 0):
            raise ValueError(
                f"gt_size ({self.gt_size}) must be positive and divisible by scale ({self.scale})."
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.num_epochs is not None and self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be None or positive, got {self.num_epochs}.")
        _validate_sharding_and_workers(
            worker_count=self.worker_count,
            worker_buffer_size=self.worker_buffer_size,
            shard_index=self.shard_index,
            shard_count=self.shard_count,
        )


def _augment_hwc(
    img: NDArray[np.float32],
    *,
    do_hflip: bool,
    do_vflip: bool,
    do_rot90: bool,
) -> NDArray[np.float32]:
    out = img
    if do_hflip:
        out = out[:, ::-1, :]
    if do_vflip:
        out = out[::-1, :, :]
    if do_rot90:
        out = np.transpose(out, (1, 0, 2))
    return np.ascontiguousarray(out, dtype=np.float32)


def _pad_or_crop_hwc(
    img: NDArray[np.float32],
    crop_size: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    h, w = img.shape[0], img.shape[1]
    if h < crop_size or w < crop_size:
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        h, w = img.shape[0], img.shape[1]
    if h > crop_size or w > crop_size:
        top = int(rng.integers(0, h - crop_size + 1))
        left = int(rng.integers(0, w - crop_size + 1))
        img = img[top : top + crop_size, left : left + crop_size, :]
    return np.ascontiguousarray(img, dtype=np.float32)


class _RealESRGANRandomTransform(grain.transforms.RandomMap):
    """Per-sample deterministic augmentation, crop/pad, and degradation kernel synthesis."""

    def __init__(self, config: DatasetConfig) -> None:
        self._crop_size = config.crop_size
        self._use_hflip = config.use_hflip
        self._use_rot = config.use_rot
        self._kernel_config = config.kernel_config
        self._include_paths = config.include_paths

    def random_map(  # type: ignore[override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        img_gt: NDArray[np.float32] = element["gt"]
        do_hflip = self._use_hflip and bool(rng.uniform() < 0.5)
        do_vflip = self._use_rot and bool(rng.uniform() < 0.5)
        do_rot90 = self._use_rot and bool(rng.uniform() < 0.5)

        img_gt = _augment_hwc(img_gt, do_hflip=do_hflip, do_vflip=do_vflip, do_rot90=do_rot90)
        img_gt = _pad_or_crop_hwc(img_gt, self._crop_size, rng)

        kernel1, kernel2, sinc_kernel = generate_degradation_kernels(self._kernel_config, rng=rng)
        out: dict[str, Any] = {
            "gt": img_gt,
            "kernel1": kernel1,
            "kernel2": kernel2,
            "sinc_kernel": sinc_kernel,
        }
        if self._include_paths:
            out["gt_path"] = element["gt_path"]
        return out


class _PairedRandomTransform(grain.transforms.RandomMap):
    """Synchronized paired random crop and geometric augmentation for LR/HR pairs."""

    def __init__(self, config: PairedDatasetConfig) -> None:
        self._gt_size = config.gt_size
        self._scale = config.scale
        self._use_hflip = config.use_hflip
        self._use_rot = config.use_rot
        self._include_paths = config.include_paths

    def random_map(  # type: ignore[override]
        self,
        element: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        img_gt: NDArray[np.float32] = element["gt"]
        img_lq: NDArray[np.float32] = element["lq"]

        do_hflip = self._use_hflip and bool(rng.uniform() < 0.5)
        do_vflip = self._use_rot and bool(rng.uniform() < 0.5)
        do_rot90 = self._use_rot and bool(rng.uniform() < 0.5)

        img_gt = _augment_hwc(img_gt, do_hflip=do_hflip, do_vflip=do_vflip, do_rot90=do_rot90)
        img_lq = _augment_hwc(img_lq, do_hflip=do_hflip, do_vflip=do_vflip, do_rot90=do_rot90)

        if self._gt_size is not None:
            lq_size = self._gt_size // self._scale
            h_lq, w_lq = img_lq.shape[0], img_lq.shape[1]
            h_gt, w_gt = img_gt.shape[0], img_gt.shape[1]
            if h_gt != h_lq * self._scale or w_gt != w_lq * self._scale:
                raise ValueError(
                    f"Scale mismatch: GT ({h_gt}, {w_gt}) is not {self._scale}x of "
                    f"LQ ({h_lq}, {w_lq})."
                )
            if h_lq < lq_size or w_lq < lq_size:
                pad_h_lq = max(0, lq_size - h_lq)
                pad_w_lq = max(0, lq_size - w_lq)
                img_lq = np.pad(img_lq, ((0, pad_h_lq), (0, pad_w_lq), (0, 0)), mode="reflect")
                img_gt = np.pad(
                    img_gt,
                    ((0, pad_h_lq * self._scale), (0, pad_w_lq * self._scale), (0, 0)),
                    mode="reflect",
                )
                h_lq, w_lq = img_lq.shape[0], img_lq.shape[1]
            top_lq = int(rng.integers(0, h_lq - lq_size + 1))
            left_lq = int(rng.integers(0, w_lq - lq_size + 1))
            top_gt = top_lq * self._scale
            left_gt = left_lq * self._scale
            img_lq = np.ascontiguousarray(
                img_lq[top_lq : top_lq + lq_size, left_lq : left_lq + lq_size, :],
                dtype=np.float32,
            )
            img_gt = np.ascontiguousarray(
                img_gt[top_gt : top_gt + self._gt_size, left_gt : left_gt + self._gt_size, :],
                dtype=np.float32,
            )

        out: dict[str, Any] = {
            "gt": img_gt,
            "lq": img_lq,
        }
        if self._include_paths:
            out["gt_path"] = element["gt_path"]
            out["lq_path"] = element["lq_path"]
        return out


def build_realesrgan_dataset(config: DatasetConfig) -> grain.IterDataset:
    """Build a checkpointable Grain 0.2 ``IterDataset`` for Real-ESRGAN training.

    Pipeline: ``ImageDirectorySource`` -> ``.seed()`` -> optional ``.shuffle()`` ->
    optional ``.repeat()`` -> deterministic crop/flip/rot90 & degradation kernel
    generation -> ``.batch(drop_remainder=...)`` -> ``.to_iter_dataset()``.

    The returned ``IterDataset`` supports deterministic checkpointing and exact
    resumption via ``grain.checkpoint.CheckpointSave`` and
    ``grain.checkpoint.CheckpointRestore``.

    Args:
        config: Dataset configuration dataclass.

    Returns:
        Batched ``grain.IterDataset`` yielding dicts with keys ``"gt"``,
        ``"kernel1"``, ``"kernel2"``, and ``"sinc_kernel"``.
    """
    source = ImageDirectorySource(
        config.gt_root,
        meta_info=config.meta_info,
        extensions=config.extensions,
    )
    ds: grain.MapDataset[Any] = grain.MapDataset.source(source).seed(seed=config.seed)
    if config.shuffle:
        ds = ds.shuffle()
    if config.num_epochs != 1:
        ds = ds.repeat(num_epochs=config.num_epochs)
    if config.shard_index is not None and config.shard_count is not None:
        ds = ds.slice(slice(config.shard_index, None, config.shard_count))
    ds = ds.random_map(_RealESRGANRandomTransform(config))
    ds = ds.batch(batch_size=config.batch_size, drop_remainder=config.drop_remainder)

    read_options = (
        grain.ReadOptions(
            num_threads=config.num_threads,
            prefetch_buffer_size=config.prefetch_buffer_size,
        )
        if config.num_threads > 0
        else None
    )
    iter_ds = ds.to_iter_dataset(read_options=read_options)
    if config.worker_count > 0:
        iter_ds = iter_ds.mp_prefetch(
            grain.MultiprocessingOptions(
                num_workers=config.worker_count,
                per_worker_buffer_size=config.worker_buffer_size,
            )
        )
    return iter_ds


def build_paired_dataset(config: PairedDatasetConfig) -> grain.IterDataset:
    """Build a checkpointable Grain 0.2 ``IterDataset`` for paired LR/HR images.

    Args:
        config: Paired dataset configuration dataclass.

    Returns:
        Batched ``grain.IterDataset`` yielding dicts with keys ``"gt"`` and ``"lq"``.
    """
    source = PairedImageSource(
        config.gt_root,
        config.lq_root,
        meta_info=config.meta_info,
        lq_suffix=config.lq_suffix,
        extensions=config.extensions,
    )
    ds: grain.MapDataset[Any] = grain.MapDataset.source(source).seed(seed=config.seed)
    if config.shuffle:
        ds = ds.shuffle()
    if config.num_epochs != 1:
        ds = ds.repeat(num_epochs=config.num_epochs)
    if config.shard_index is not None and config.shard_count is not None:
        ds = ds.slice(slice(config.shard_index, None, config.shard_count))
    ds = ds.random_map(_PairedRandomTransform(config))
    ds = ds.batch(batch_size=config.batch_size, drop_remainder=config.drop_remainder)

    read_options = (
        grain.ReadOptions(
            num_threads=config.num_threads,
            prefetch_buffer_size=config.prefetch_buffer_size,
        )
        if config.num_threads > 0
        else None
    )
    iter_ds = ds.to_iter_dataset(read_options=read_options)
    if config.worker_count > 0:
        iter_ds = iter_ds.mp_prefetch(
            grain.MultiprocessingOptions(
                num_workers=config.worker_count,
                per_worker_buffer_size=config.worker_buffer_size,
            )
        )
    return iter_ds
