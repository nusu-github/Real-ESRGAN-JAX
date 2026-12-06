"""Pre-padding, modulo-padding, and static-shape tiled inference utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from realesrgan_jax.types import ImageNHWC, ScaleFactor


@dataclass(frozen=True, slots=True)
class PadInfo:
    """Padding amounts applied prior to super-resolution inference."""

    pre_pad: int
    mod_pad_h: int
    mod_pad_w: int


def _mod_scale_for(scale: ScaleFactor) -> int:
    if scale == 2:
        return 2
    if scale == 1:
        return 4
    return 1


def _pad_bottom_right(img: ImageNHWC, pad_h: int, pad_w: int) -> ImageNHWC:
    if pad_h == 0 and pad_w == 0:
        return img
    _, h, w, _ = img.shape
    mode = "edge" if (h <= 1 or w <= 1) else "reflect"
    return jnp.pad(img, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode=mode)


def pad_for_inference(
    img: ImageNHWC,
    *,
    scale: ScaleFactor,
    pre_pad: int = 10,
) -> tuple[ImageNHWC, PadInfo]:
    """Apply Real-ESRGAN pre-padding and modulo border padding to an NHWC tensor.

    Args:
        img: Input NHWC image batch of shape ``(B, H, W, C)``.
        scale: Model upscaling factor (1, 2, or 4).
        pre_pad: Border reflection padding applied to the bottom and right edges.

    Returns:
        Tuple of ``(padded_img, pad_info)`` where ``pad_info`` records the
        exact padding needed to crop the output via :func:`unpad_output`.
    """
    if pre_pad < 0:
        raise ValueError(f"pre_pad must be >= 0, got {pre_pad}")

    padded = _pad_bottom_right(img, pre_pad, pre_pad) if pre_pad > 0 else img
    mod_scale = _mod_scale_for(scale)
    mod_pad_h = 0
    mod_pad_w = 0
    if mod_scale > 1:
        _, h, w, _ = padded.shape
        mod_pad_h = (mod_scale - h % mod_scale) % mod_scale
        mod_pad_w = (mod_scale - w % mod_scale) % mod_scale
        if mod_pad_h > 0 or mod_pad_w > 0:
            padded = _pad_bottom_right(padded, mod_pad_h, mod_pad_w)

    return padded, PadInfo(pre_pad=pre_pad, mod_pad_h=mod_pad_h, mod_pad_w=mod_pad_w)


def _unpad_bounds(
    height: int,
    width: int,
    *,
    scale: ScaleFactor,
    pad_info: PadInfo,
) -> tuple[int, int]:
    crop_h = (pad_info.mod_pad_h + pad_info.pre_pad) * scale
    crop_w = (pad_info.mod_pad_w + pad_info.pre_pad) * scale
    end_h = height - crop_h if crop_h > 0 else height
    end_w = width - crop_w if crop_w > 0 else width
    return end_h, end_w


def _unpad_numpy(
    output: np.ndarray,
    *,
    scale: ScaleFactor,
    pad_info: PadInfo,
) -> np.ndarray:
    """Remove scaled pre-padding and modulo-padding from a NumPy NHWC array."""
    _, h, w, _ = output.shape
    end_h, end_w = _unpad_bounds(h, w, scale=scale, pad_info=pad_info)
    return output[:, :end_h, :end_w, :]


def unpad_output(
    output: ImageNHWC,
    *,
    scale: ScaleFactor,
    pad_info: PadInfo,
) -> ImageNHWC:
    """Remove scaled pre-padding and modulo-padding from an upscaled NHWC tensor."""
    _, h, w, _ = output.shape
    end_h, end_w = _unpad_bounds(h, w, scale=scale, pad_info=pad_info)
    return output[:, :end_h, :end_w, :]


@dataclass(frozen=True, slots=True)
class _TileRegion:
    in_y0_pad: int
    in_y1_pad: int
    in_x0_pad: int
    in_x1_pad: int
    out_y0: int
    out_y1: int
    out_x0: int
    out_x1: int
    crop_y0: int
    crop_y1: int
    crop_x0: int
    crop_x1: int


def _build_tile_batch(
    img: ImageNHWC,
    chunk: list[_TileRegion],
    *,
    static_h: int,
    static_w: int,
    tile_batch_size: int,
) -> ImageNHWC:
    tiles: list[ImageNHWC] = []
    for region in chunk:
        tile = img[
            :,
            region.in_y0_pad : region.in_y1_pad,
            region.in_x0_pad : region.in_x1_pad,
            :,
        ]
        pad_b = static_h - tile.shape[1]
        pad_r = static_w - tile.shape[2]
        if pad_b > 0 or pad_r > 0:
            tile = jnp.pad(
                tile,
                ((0, 0), (0, pad_b), (0, pad_r), (0, 0)),
                mode="edge",
            )
        tiles.append(tile)

    if tile_batch_size == 1:
        return tiles[0]
    if len(tiles) < tile_batch_size:
        tiles.extend([tiles[-1]] * (tile_batch_size - len(tiles)))
    return jnp.concatenate(tiles, axis=0)


def _stitch_tile_batch(
    output_np: np.ndarray,
    out_batch: np.ndarray,
    chunk: list[_TileRegion],
    batch: int,
) -> None:
    for idx, region in enumerate(chunk):
        out_tile = out_batch[idx * batch : (idx + 1) * batch]
        output_np[:, region.out_y0 : region.out_y1, region.out_x0 : region.out_x1, :] = out_tile[
            :,
            region.crop_y0 : region.crop_y1,
            region.crop_x0 : region.crop_x1,
            :,
        ]


def _run_tiled_numpy(
    forward_fn: Callable[[ImageNHWC], ImageNHWC],
    img: ImageNHWC,
    *,
    scale: ScaleFactor,
    tile_size: int,
    tile_pad: int = 10,
    tile_batch_size: int = 1,
) -> np.ndarray:
    """Run batched static-shape tiled inference and return the stitched NumPy array."""
    if tile_size <= 0:
        raise ValueError(f"tile_size must be > 0, got {tile_size}")
    if tile_pad < 0:
        raise ValueError(f"tile_pad must be >= 0, got {tile_pad}")
    if tile_batch_size < 1:
        raise ValueError(f"tile_batch_size must be >= 1, got {tile_batch_size}")

    batch, height, width, _ = img.shape
    mod_scale = _mod_scale_for(scale)

    max_tile_h = min(height, tile_size + 2 * tile_pad)
    max_tile_w = min(width, tile_size + 2 * tile_pad)
    static_h = ((max_tile_h + mod_scale - 1) // mod_scale) * mod_scale
    static_w = ((max_tile_w + mod_scale - 1) // mod_scale) * mod_scale

    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)

    regions: list[_TileRegion] = []
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            in_y0 = ty * tile_size
            in_y1 = min(in_y0 + tile_size, height)
            in_x0 = tx * tile_size
            in_x1 = min(in_x0 + tile_size, width)

            in_y0_pad = max(in_y0 - tile_pad, 0)
            in_y1_pad = min(in_y1 + tile_pad, height)
            in_x0_pad = max(in_x0 - tile_pad, 0)
            in_x1_pad = min(in_x1 + tile_pad, width)

            tile_h = in_y1 - in_y0
            tile_w = in_x1 - in_x0

            crop_y0 = (in_y0 - in_y0_pad) * scale
            crop_x0 = (in_x0 - in_x0_pad) * scale
            regions.append(
                _TileRegion(
                    in_y0_pad=in_y0_pad,
                    in_y1_pad=in_y1_pad,
                    in_x0_pad=in_x0_pad,
                    in_x1_pad=in_x1_pad,
                    out_y0=in_y0 * scale,
                    out_y1=in_y1 * scale,
                    out_x0=in_x0 * scale,
                    out_x1=in_x1 * scale,
                    crop_y0=crop_y0,
                    crop_y1=crop_y0 + tile_h * scale,
                    crop_x0=crop_x0,
                    crop_x1=crop_x0 + tile_w * scale,
                )
            )

    output_np: np.ndarray | None = None
    pending: tuple[list[_TileRegion], ImageNHWC] | None = None

    def _flush_pending(
        item: tuple[list[_TileRegion], ImageNHWC],
        buf: np.ndarray | None,
    ) -> np.ndarray:
        prev_chunk, prev_dev_out = item
        out_batch = np.asarray(prev_dev_out)
        if buf is None:
            out_c = out_batch.shape[-1]
            buf = np.empty(
                (batch, height * scale, width * scale, out_c),
                dtype=out_batch.dtype,
            )
        _stitch_tile_batch(buf, out_batch, prev_chunk, batch)
        return buf

    # Overlap device execution for chunk i with host copy/stitching for chunk i - 1.
    for start in range(0, len(regions), tile_batch_size):
        chunk = regions[start : start + tile_batch_size]
        batch_in = _build_tile_batch(
            img,
            chunk,
            static_h=static_h,
            static_w=static_w,
            tile_batch_size=tile_batch_size,
        )
        next_dev_out = forward_fn(batch_in)
        if pending is not None:
            output_np = _flush_pending(pending, output_np)
        pending = (chunk, next_dev_out)

    if pending is not None:
        output_np = _flush_pending(pending, output_np)

    assert output_np is not None
    return output_np


def run_tiled(
    forward_fn: Callable[[ImageNHWC], ImageNHWC],
    img: ImageNHWC,
    *,
    scale: ScaleFactor,
    tile_size: int,
    tile_pad: int = 10,
    tile_batch_size: int = 1,
) -> ImageNHWC:
    """Run super-resolution over overlapping tiles using a single static tile shape.

    Each tile is padded on its bottom/right edges to a fixed static shape
    divisible by the scale's modulo requirement, and tiles are dispatched in
    fixed-size batches of ``tile_batch_size`` (padding the final partial batch)
    so XLA compiles ``forward_fn`` only once across all interior, edge, and
    corner tiles.

    Args:
        forward_fn: Callable mapping an NHWC tensor ``(B * tile_batch_size, Th, Tw, C)``
            to ``(B * tile_batch_size, Th * scale, Tw * scale, C_out)``.
        img: Pre-padded NHWC input batch of shape ``(B, H, W, C)``.
        scale: Model upscaling factor (1, 2, or 4).
        tile_size: Non-overlapping tile size in input pixels (must be > 0).
        tile_pad: Overlap context in input pixels added around each tile.
        tile_batch_size: Number of spatial tiles batched per ``forward_fn`` call
            (must be >= 1).

    Returns:
        Stitched NHWC output batch of shape ``(B, H * scale, W * scale, C_out)``.
    """
    output_np = _run_tiled_numpy(
        forward_fn,
        img,
        scale=scale,
        tile_size=tile_size,
        tile_pad=tile_pad,
        tile_batch_size=tile_batch_size,
    )
    return jnp.asarray(output_np)
