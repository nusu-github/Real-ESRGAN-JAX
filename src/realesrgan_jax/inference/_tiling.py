"""Pre-padding, modulo-padding, and static-shape tiled inference utilities."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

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


def unpad_output(
    output: ImageNHWC,
    *,
    scale: ScaleFactor,
    pad_info: PadInfo,
) -> ImageNHWC:
    """Remove scaled pre-padding and modulo-padding from an upscaled NHWC tensor."""
    _, h, w, _ = output.shape
    crop_h = (pad_info.mod_pad_h + pad_info.pre_pad) * scale
    crop_w = (pad_info.mod_pad_w + pad_info.pre_pad) * scale
    end_h = h - crop_h if crop_h > 0 else h
    end_w = w - crop_w if crop_w > 0 else w
    return output[:, :end_h, :end_w, :]


def run_tiled(
    forward_fn: Callable[[ImageNHWC], ImageNHWC],
    img: ImageNHWC,
    *,
    scale: ScaleFactor,
    tile_size: int,
    tile_pad: int = 10,
) -> ImageNHWC:
    """Run super-resolution over overlapping tiles using a single static tile shape.

    Each tile is padded on its bottom/right edges to a fixed static shape
    divisible by the scale's modulo requirement so XLA compiles ``forward_fn``
    only once across all interior, edge, and corner tiles.

    Args:
        forward_fn: Callable mapping an NHWC tensor ``(B, Th, Tw, C)`` to
            ``(B, Th * scale, Tw * scale, C_out)``.
        img: Pre-padded NHWC input batch of shape ``(B, H, W, C)``.
        scale: Model upscaling factor (1, 2, or 4).
        tile_size: Non-overlapping tile size in input pixels (must be > 0).
        tile_pad: Overlap context in input pixels added around each tile.

    Returns:
        Stitched NHWC output batch of shape ``(B, H * scale, W * scale, C_out)``.
    """
    if tile_size <= 0:
        raise ValueError(f"tile_size must be > 0, got {tile_size}")
    if tile_pad < 0:
        raise ValueError(f"tile_pad must be >= 0, got {tile_pad}")

    batch, height, width, _ = img.shape
    mod_scale = _mod_scale_for(scale)

    max_tile_h = min(height, tile_size + 2 * tile_pad)
    max_tile_w = min(width, tile_size + 2 * tile_pad)
    static_h = ((max_tile_h + mod_scale - 1) // mod_scale) * mod_scale
    static_w = ((max_tile_w + mod_scale - 1) // mod_scale) * mod_scale

    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)

    output_np: np.ndarray | None = None
    out_dtype = img.dtype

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

            tile = img[:, in_y0_pad:in_y1_pad, in_x0_pad:in_x1_pad, :]
            pad_b = static_h - tile.shape[1]
            pad_r = static_w - tile.shape[2]
            if pad_b > 0 or pad_r > 0:
                tile = jnp.pad(
                    tile,
                    ((0, 0), (0, pad_b), (0, pad_r), (0, 0)),
                    mode="edge",
                )

            out_tile = np.asarray(forward_fn(tile))
            if output_np is None:
                out_c = out_tile.shape[-1]
                out_dtype = jnp.dtype(out_tile.dtype)
                output_np = np.empty(
                    (batch, height * scale, width * scale, out_c),
                    dtype=out_tile.dtype,
                )

            tile_h = in_y1 - in_y0
            tile_w = in_x1 - in_x0

            out_y0 = in_y0 * scale
            out_y1 = in_y1 * scale
            out_x0 = in_x0 * scale
            out_x1 = in_x1 * scale

            crop_y0 = (in_y0 - in_y0_pad) * scale
            crop_y1 = crop_y0 + tile_h * scale
            crop_x0 = (in_x0 - in_x0_pad) * scale
            crop_x1 = crop_x0 + tile_w * scale

            output_np[:, out_y0:out_y1, out_x0:out_x1, :] = out_tile[
                :, crop_y0:crop_y1, crop_x0:crop_x1, :
            ]

    assert output_np is not None
    return jnp.asarray(output_np, dtype=out_dtype)
