"""Pure-JAX two-stage Real-ESRGAN degradation pipeline with static XLA shapes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from realesrgan_jax.degradation._diffjpeg import diff_jpeg
from realesrgan_jax.degradation._filter import filter2d
from realesrgan_jax.degradation._noise import random_add_gaussian_noise, random_add_poisson_noise
from realesrgan_jax.degradation._resize import (
    ResizeMode,
    apply_resize_matrices,
    interpolation_matrices,
)
from realesrgan_jax.degradation._usm import usm_sharpen

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from realesrgan_jax.types import ImageHWC, ImageNHWC, PRNGKey, ScaleFactor


class DegradationOutput(NamedTuple):
    """Result of ``second_order_degrade``.

    All three images share the same crop window when ``DegradationConfig.gt_size``
    is set.

    Attributes:
        lq: Degraded low-quality image, quantized to the 8-bit grid in ``[0, 1]``.
        gt: Ground-truth image (not sharpened).
        gt_usm: USM-sharpened ground-truth image.
    """

    lq: jax.Array
    gt: jax.Array
    gt_usm: jax.Array


@dataclass(frozen=True)
class DegradationConfig:
    """Configuration for the two-order Real-ESRGAN synthetic degradation pipeline.

    Defaults match the official Real-ESRGAN x4plus training configuration.

    XLA requires static tensor shapes, so the continuous random resize factors of
    both stages are drawn from static scale grids (``resize_scales`` /
    ``resize_scales2``, derived from ``resize_range`` / ``resize_range2`` with
    ``num_down_bins`` / ``num_up_bins`` bins when ``None``). Sampling a grid bin
    follows the up/down/keep probabilities of ``resize_prob`` / ``resize_prob2``.
    Every bin runs noise, JPEG, and filtering at its true intermediate
    resolution. Resizing uses PyTorch-compatible interpolation matrices (area,
    bilinear, bicubic), selected by a traced mode index.
    """

    scale: ScaleFactor = 4
    gt_size: int | None = None
    # USM sharpening
    usm_weight: float = 0.5
    usm_radius: int = 50
    usm_threshold: float = 10.0
    # First degradation stage
    resize_prob: tuple[float, float, float] = (0.2, 0.7, 0.1)
    resize_range: tuple[float, float] = (0.15, 1.5)
    resize_scales: tuple[float, ...] | None = None
    gaussian_noise_prob: float = 0.5
    noise_range: tuple[float, float] = (1.0, 30.0)
    poisson_scale_range: tuple[float, float] = (0.05, 3.0)
    gray_noise_prob: float = 0.4
    jpeg_range: tuple[float, float] = (30.0, 95.0)
    # Second degradation stage
    second_blur_prob: float = 0.8
    resize_prob2: tuple[float, float, float] = (0.3, 0.4, 0.3)
    resize_range2: tuple[float, float] = (0.3, 1.2)
    resize_scales2: tuple[float, ...] | None = None
    gaussian_noise_prob2: float = 0.5
    noise_range2: tuple[float, float] = (1.0, 25.0)
    poisson_scale_range2: tuple[float, float] = (0.05, 2.5)
    gray_noise_prob2: float = 0.4
    jpeg_range2: tuple[float, float] = (30.0, 95.0)
    # Static scale grid controls
    num_down_bins: int = 2
    num_up_bins: int = 1
    min_intermediate_size: int = 8
    diff_jpeg_differentiable: bool = False


def _build_scale_grid_and_probs(
    resize_range: tuple[float, float],
    resize_prob: tuple[float, float, float],
    explicit_scales: tuple[float, ...] | None,
    num_down_bins: int,
    num_up_bins: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Build static resize scale candidates and their normalized sampling probabilities."""
    p_up, p_down, p_keep = resize_prob

    if explicit_scales is not None:
        scales = tuple(float(s) for s in explicit_scales)
        groups = (
            ([i for i, s in enumerate(scales) if s < 1.0], p_down),
            ([i for i, s in enumerate(scales) if s == 1.0], p_keep),
            ([i for i, s in enumerate(scales) if s > 1.0], p_up),
        )
        weights = [0.0] * len(scales)
        for indices, prob in groups:
            for i in indices:
                weights[i] = prob / len(indices)
        total = sum(weights)
        if total <= 0.0:
            return scales, tuple(1.0 / len(scales) for _ in scales)
        return scales, tuple(w / total for w in weights)

    r_min, r_max = resize_range
    scales_list: list[float] = []
    weights_list: list[float] = []
    if r_min < 1.0 and num_down_bins > 0:
        step = (1.0 - r_min) / num_down_bins
        for i in range(num_down_bins):
            scales_list.append(r_min + step * (i + 0.5))
            weights_list.append(p_down / num_down_bins)
    scales_list.append(1.0)
    weights_list.append(p_keep)
    if r_max > 1.0 and num_up_bins > 0:
        step = (r_max - 1.0) / num_up_bins
        for i in range(num_up_bins):
            scales_list.append(1.0 + step * (i + 0.5))
            weights_list.append(p_up / num_up_bins)

    total = sum(weights_list)
    return tuple(scales_list), tuple(w / total for w in weights_list)


def _sample_discrete_index(key: PRNGKey, probs: Sequence[float]) -> jax.Array:
    cdf = jnp.cumsum(jnp.asarray(probs, dtype=jnp.float32))
    cdf = cdf.at[-1].set(1.0)
    u = jax.random.uniform(key, shape=(), dtype=jnp.float32)
    idx = jnp.searchsorted(cdf, u, side="right")
    return jnp.minimum(idx, len(probs) - 1).astype(jnp.int32)


def _apply_random_noise(
    key: PRNGKey,
    img: ImageNHWC,
    *,
    gaussian_prob: float,
    noise_range: tuple[float, float],
    poisson_scale_range: tuple[float, float],
    gray_noise_prob: float,
) -> ImageNHWC:
    key_choice, key_noise = jax.random.split(key)
    use_gaussian = jax.random.uniform(key_choice, dtype=jnp.float32) < gaussian_prob

    def _gauss(x: ImageNHWC) -> ImageNHWC:
        return random_add_gaussian_noise(
            key_noise, x, sigma_range=noise_range, gray_prob=gray_noise_prob, clip=True
        )

    def _poisson(x: ImageNHWC) -> ImageNHWC:
        return random_add_poisson_noise(
            key_noise, x, scale_range=poisson_scale_range, gray_prob=gray_noise_prob, clip=True
        )

    return jax.lax.cond(use_gaussian, _gauss, _poisson, img)


def paired_random_crop(
    key: PRNGKey,
    gts: tuple[ImageNHWC, ...],
    lq: ImageNHWC,
    gt_patch_size: int,
    scale: int,
) -> tuple[tuple[ImageNHWC, ...], ImageNHWC]:
    """Randomly crop aligned GT images and an LQ batch with static output shapes.

    Args:
        key: JAX PRNG key.
        gts: Ground-truth batches, each of shape ``(B, H_gt, W_gt, C)``.
        lq: Low-quality batch of shape ``(B, H_lq, W_lq, C)`` with ``H_gt == H_lq * scale``.
        gt_patch_size: Square crop size in GT coordinates (must be divisible by ``scale``).
        scale: Super-resolution scale factor.

    Returns:
        ``(gt_crops, lq_crop)`` where every GT crop has shape
        ``(B, gt_patch_size, gt_patch_size, C)`` and the LQ crop has shape
        ``(B, gt_patch_size // scale, gt_patch_size // scale, C)``.
    """
    if not gts:
        raise ValueError("gts must contain at least one ground-truth batch.")
    if gt_patch_size % scale != 0:
        raise ValueError(f"gt_patch_size ({gt_patch_size}) must be divisible by scale ({scale}).")
    lq_patch_size = gt_patch_size // scale
    batch, h_lq, w_lq, channels = lq.shape
    for gt in gts:
        if gt.shape[1] != h_lq * scale or gt.shape[2] != w_lq * scale:
            raise ValueError(
                f"Scale mismatch: GT {gt.shape[1:3]} is not {scale}x of LQ ({h_lq}, {w_lq})."
            )
    if h_lq < lq_patch_size or w_lq < lq_patch_size:
        raise ValueError(
            f"LQ spatial size ({h_lq}, {w_lq}) is smaller than patch size "
            f"({lq_patch_size}, {lq_patch_size})."
        )

    key_h, key_w = jax.random.split(key)
    top = jax.random.randint(key_h, shape=(), minval=0, maxval=h_lq - lq_patch_size + 1)
    left = jax.random.randint(key_w, shape=(), minval=0, maxval=w_lq - lq_patch_size + 1)

    lq_crop = jax.lax.dynamic_slice(
        lq, (0, top, left, 0), (batch, lq_patch_size, lq_patch_size, channels)
    )
    gt_crops = tuple(
        jax.lax.dynamic_slice(
            gt,
            (0, top * scale, left * scale, 0),
            (gt.shape[0], gt_patch_size, gt_patch_size, gt.shape[3]),
        )
        for gt in gts
    )
    return gt_crops, lq_crop


def _stage1_size(size: int, s: float, min_size: int) -> int:
    # PyTorch F.interpolate(scale_factor=s) output size: floor(size * s).
    return max(min_size, math.floor(size * s))


def _stage2_size(size: int, scale: int, s: float, min_size: int) -> int:
    # Upstream: int(ori / scale * s).
    return max(min_size, int(size / scale * s))


def second_order_degrade(
    key: PRNGKey,
    gt: ImageNHWC | ImageHWC,
    kernel1: jax.Array,
    kernel2: jax.Array,
    sinc_kernel: jax.Array,
    config: DegradationConfig | None = None,
) -> DegradationOutput:
    """Synthesize low-quality images via the two-order Real-ESRGAN degradation model.

    Executes, matching ``RealESRGANModel.feed_data``:

    1. USM sharpening of ``gt`` -> ``gt_usm``.
    2. Stage 1: ``filter2d(kernel1)`` on ``gt_usm`` -> random resize
       (area/bilinear/bicubic) -> random Gaussian/Poisson noise (color/gray) ->
       DiffJPEG.
    3. Stage 2: optional ``filter2d(kernel2)`` -> random resize -> random noise ->
       random order of ``[resize to (H // scale, W // scale) + filter2d(sinc_kernel)]``
       and DiffJPEG.
    4. Clamp and round to the 8-bit grid, then an optional shared random crop of
       ``(lq, gt, gt_usm)`` when ``config.gt_size`` is set.

    Supports batched NHWC ``(B, H, W, C)`` inputs (one set of random degradation
    choices per batch, like upstream) and unbatched HWC ``(H, W, C)`` inputs, so
    ``jax.vmap`` over samples gives per-sample degradation choices.

    Args:
        key: JAX PRNG key.
        gt: Ground-truth RGB image(s) in ``[0, 1]`` with shape ``(B, H, W, C)`` or ``(H, W, C)``.
        kernel1: First-stage blur kernel(s) of shape ``(B, K, K)``, ``(1, K, K)``, or ``(K, K)``.
        kernel2: Second-stage blur kernel(s) of shape ``(B, K, K)``, ``(1, K, K)``, or ``(K, K)``.
        sinc_kernel: Final sinc kernel(s) of shape ``(B, K, K)``, ``(1, K, K)``, or ``(K, K)``.
        config: Degradation configuration; defaults to Real-ESRGAN x4plus settings.

    Returns:
        ``DegradationOutput(lq, gt, gt_usm)`` in NHWC (or HWC when ``gt`` is 3D).
    """
    cfg = DegradationConfig() if config is None else config
    squeeze = gt.ndim == 3
    gt_4d = gt[None, ...] if squeeze else gt
    if gt_4d.ndim != 4:
        raise ValueError(f"Expected 3D (HWC) or 4D (NHWC) gt image, got shape {gt.shape}.")

    batch, ori_h, ori_w, _ = gt_4d.shape
    if ori_h % cfg.scale != 0 or ori_w % cfg.scale != 0:
        raise ValueError(
            f"GT spatial dimensions ({ori_h}, {ori_w}) must be divisible by scale={cfg.scale}."
        )
    out_h = ori_h // cfg.scale
    out_w = ori_w // cfg.scale

    k1 = kernel1[None, ...] if (squeeze and kernel1.ndim == 2) else kernel1
    k2 = kernel2[None, ...] if (squeeze and kernel2.ndim == 2) else kernel2
    ksinc = sinc_kernel[None, ...] if (squeeze and sinc_kernel.ndim == 2) else sinc_kernel

    (
        key_s1,
        key_m1,
        key_n1,
        key_j1,
        key_b2,
        key_s2,
        key_m2,
        key_n2,
        key_ord,
        key_m3,
        key_j2,
        key_crop,
    ) = jax.random.split(key, 12)

    gt_usm = usm_sharpen(
        gt_4d, weight=cfg.usm_weight, radius=cfg.usm_radius, threshold=cfg.usm_threshold
    )

    # ------------------------- Stage 1 degradation ------------------------- #
    out = filter2d(gt_usm, k1)

    scales1, probs1 = _build_scale_grid_and_probs(
        cfg.resize_range, cfg.resize_prob, cfg.resize_scales, cfg.num_down_bins, cfg.num_up_bins
    )
    sizes1 = tuple(
        (
            _stage1_size(ori_h, s, cfg.min_intermediate_size),
            _stage1_size(ori_w, s, cfg.min_intermediate_size),
        )
        for s in scales1
    )
    max_h1 = max(h for h, _ in sizes1)
    max_w1 = max(w for _, w in sizes1)

    scale1_idx = _sample_discrete_index(key_s1, probs1)
    mode1_idx = jax.random.randint(key_m1, shape=(), minval=0, maxval=len(ResizeMode))
    mode2_idx = jax.random.randint(key_m2, shape=(), minval=0, maxval=len(ResizeMode))
    mode3_idx = jax.random.randint(key_m3, shape=(), minval=0, maxval=len(ResizeMode))
    jpeg_q1 = jax.random.uniform(
        key_j1, (batch,), dtype=gt_4d.dtype, minval=cfg.jpeg_range[0], maxval=cfg.jpeg_range[1]
    )
    jpeg_q2 = jax.random.uniform(
        key_j2, (batch,), dtype=gt_4d.dtype, minval=cfg.jpeg_range2[0], maxval=cfg.jpeg_range2[1]
    )
    apply_blur2 = jax.random.uniform(key_b2, dtype=jnp.float32) < cfg.second_blur_prob
    resize_sinc_first = jax.random.uniform(key_ord, dtype=jnp.float32) < 0.5

    def _jpeg(img: ImageNHWC, quality: jax.Array) -> ImageNHWC:
        return diff_jpeg(
            jnp.clip(img, 0.0, 1.0), quality, differentiable=cfg.diff_jpeg_differentiable
        )

    def _make_stage1_branch(s1: float, h1: int, w1: int) -> Callable[[ImageNHWC], ImageNHWC]:
        mats_h = jnp.asarray(interpolation_matrices(ori_h, h1, scale_factor=s1))
        mats_w = jnp.asarray(interpolation_matrices(ori_w, w1, scale_factor=s1))

        def _branch(x: ImageNHWC) -> ImageNHWC:
            y = apply_resize_matrices(x, mats_h[mode1_idx], mats_w[mode1_idx])
            y = _apply_random_noise(
                key_n1,
                y,
                gaussian_prob=cfg.gaussian_noise_prob,
                noise_range=cfg.noise_range,
                poisson_scale_range=cfg.poisson_scale_range,
                gray_noise_prob=cfg.gray_noise_prob,
            )
            y = _jpeg(y, jpeg_q1)
            # Stage-2 blur runs at the stage-1 resolution before zero-padding.
            y = jax.lax.cond(apply_blur2, lambda z: filter2d(z, k2), lambda z: z, y)
            return jnp.pad(y, ((0, 0), (0, max_h1 - h1), (0, max_w1 - w1), (0, 0)))

        return _branch

    stage1_branches = tuple(
        _make_stage1_branch(s, h, w) for s, (h, w) in zip(scales1, sizes1, strict=True)
    )
    out = jax.lax.switch(scale1_idx, stage1_branches, out)

    # ------------------------- Stage 2 degradation ------------------------- #
    scales2, probs2 = _build_scale_grid_and_probs(
        cfg.resize_range2,
        cfg.resize_prob2,
        cfg.resize_scales2,
        cfg.num_down_bins,
        cfg.num_up_bins,
    )
    scale2_idx = _sample_discrete_index(key_s2, probs2)

    def _make_stage2_branch(s2: float) -> Callable[[ImageNHWC], ImageNHWC]:
        h2 = _stage2_size(ori_h, cfg.scale, s2, cfg.min_intermediate_size)
        w2 = _stage2_size(ori_w, cfg.scale, s2, cfg.min_intermediate_size)
        # Resize matrices from every (zero-padded) stage-1 size to this stage-2 size.
        table_h = jnp.asarray(
            np.stack([interpolation_matrices(h1, h2, pad_to=max_h1) for h1, _ in sizes1])
        )
        table_w = jnp.asarray(
            np.stack([interpolation_matrices(w1, w2, pad_to=max_w1) for _, w1 in sizes1])
        )
        final_h = jnp.asarray(interpolation_matrices(h2, out_h))
        final_w = jnp.asarray(interpolation_matrices(w2, out_w))

        def _branch(x: ImageNHWC) -> ImageNHWC:
            y = apply_resize_matrices(
                x, table_h[scale1_idx, mode2_idx], table_w[scale1_idx, mode2_idx]
            )
            y = _apply_random_noise(
                key_n2,
                y,
                gaussian_prob=cfg.gaussian_noise_prob2,
                noise_range=cfg.noise_range2,
                poisson_scale_range=cfg.poisson_scale_range2,
                gray_noise_prob=cfg.gray_noise_prob2,
            )
            # Order "JPEG -> [resize + sinc]": JPEG runs at the stage-2 resolution.
            y = jax.lax.cond(resize_sinc_first, lambda z: z, lambda z: _jpeg(z, jpeg_q2), y)
            return apply_resize_matrices(y, final_h[mode3_idx], final_w[mode3_idx])

        return _branch

    stage2_branches = tuple(_make_stage2_branch(s) for s in scales2)
    out = jax.lax.switch(scale2_idx, stage2_branches, out)

    out = filter2d(out, ksinc)
    # Order "[resize + sinc] -> JPEG": JPEG runs at the output resolution.
    out = jax.lax.cond(resize_sinc_first, lambda z: _jpeg(z, jpeg_q2), lambda z: z, out)

    lq = jnp.clip(jnp.round(out * 255.0), 0.0, 255.0) / 255.0
    gt_out = gt_4d

    if cfg.gt_size is not None:
        (gt_out, gt_usm), lq = paired_random_crop(
            key_crop, (gt_out, gt_usm), lq, cfg.gt_size, cfg.scale
        )

    if squeeze:
        return DegradationOutput(lq=lq[0], gt=gt_out[0], gt_usm=gt_usm[0])
    return DegradationOutput(lq=lq, gt=gt_out, gt_usm=gt_usm)
