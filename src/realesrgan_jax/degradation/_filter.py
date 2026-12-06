"""Pure-JAX 2D spatial filtering with reflect padding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from realesrgan_jax.types import ImageHWC, ImageNHWC, Kernel2D


def _filter2d_single(img: ImageHWC, kernel: Kernel2D) -> ImageHWC:
    """Apply a 2D kernel ``(K, K)`` depthwise to a single HWC image ``(H, W, C)``."""
    kh, kw = kernel.shape
    if kh != kw or kh % 2 == 0:
        raise ValueError(f"Kernel must be square with odd dimensions, got {kernel.shape}.")

    pad = kh // 2
    padded = jnp.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    channels = img.shape[-1]

    # HWIO layout for depthwise convolution: (kh, kw, 1, C)
    rhs = jnp.broadcast_to(kernel.astype(img.dtype)[:, :, None, None], (kh, kw, 1, channels))
    out = jax.lax.conv_general_dilated(
        padded[None, ...],
        rhs,
        window_strides=(1, 1),
        padding="VALID",
        feature_group_count=channels,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return out[0]


def filter2d(img: ImageNHWC | ImageHWC, kernel: jax.Array) -> jax.Array:
    """Apply a 2D spatial filter depthwise across channels with reflect padding.

    Matches BasicSR's ``filter2D`` semantics (non-repeating reflect padding and
    cross-correlation via ``conv_general_dilated``) in NHWC layout.

    Args:
        img: Input image tensor of shape ``(B, H, W, C)`` or ``(H, W, C)``.
        kernel: 2D filter kernel with odd square spatial size. Accepted shapes:
            - ``(K, K)``: shared across all batch elements (or for 3D ``(H, W, C)`` input).
            - ``(1, K, K)``: shared across all batch elements for 4D ``(B, H, W, C)`` input.
            - ``(B, K, K)``: per-sample kernel for 4D ``(B, H, W, C)`` input.

    Returns:
        Filtered image tensor with the same shape and dtype as ``img``.
    """
    if img.ndim == 3:
        if kernel.ndim == 3 and kernel.shape[0] == 1:
            kernel = kernel[0]
        if kernel.ndim != 2:
            raise ValueError(
                f"Expected 2D kernel for 3D image input, got kernel shape {kernel.shape}."
            )
        return _filter2d_single(img, kernel)

    if img.ndim != 4:
        raise ValueError(f"Expected 3D (HWC) or 4D (NHWC) image, got shape {img.shape}.")

    batch_size = img.shape[0]
    if kernel.ndim == 2:
        kh, kw = kernel.shape
        if kh != kw or kh % 2 == 0:
            raise ValueError(f"Kernel must be square with odd dimensions, got {kernel.shape}.")
        pad = kh // 2
        padded = jnp.pad(img, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="reflect")
        channels = img.shape[-1]
        rhs = jnp.broadcast_to(kernel.astype(img.dtype)[:, :, None, None], (kh, kw, 1, channels))
        return jax.lax.conv_general_dilated(
            padded,
            rhs,
            window_strides=(1, 1),
            padding="VALID",
            feature_group_count=channels,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )

    if kernel.ndim == 3:
        if kernel.shape[0] == 1:
            return filter2d(img, kernel[0])
        if kernel.shape[0] != batch_size:
            raise ValueError(
                f"Kernel batch size ({kernel.shape[0]}) does not match image "
                f"batch size ({batch_size})."
            )
        return jax.vmap(_filter2d_single, in_axes=(0, 0))(img, kernel)

    raise ValueError(f"Expected 2D or 3D kernel, got shape {kernel.shape}.")


def filter2d_separable(img: ImageNHWC | ImageHWC, kernel_1d: jax.Array) -> jax.Array:
    """Apply a separable 2D filter ``outer(kernel_1d, kernel_1d)`` with reflect padding.

    Algebraically identical to ``filter2d(img, jnp.outer(kernel_1d, kernel_1d))`` while
    reducing compute from ``O(K^2)`` to ``O(2K)`` per pixel.

    Args:
        img: Input image tensor of shape ``(B, H, W, C)`` or ``(H, W, C)``.
        kernel_1d: 1D odd-length filter kernel of shape ``(K,)``.

    Returns:
        Filtered image tensor with the same shape and dtype as ``img``.
    """
    if kernel_1d.ndim != 1 or kernel_1d.shape[0] % 2 == 0:
        raise ValueError(f"kernel_1d must be 1D with odd length, got shape {kernel_1d.shape}.")

    squeeze = img.ndim == 3
    x = img[None, ...] if squeeze else img
    if x.ndim != 4:
        raise ValueError(f"Expected 3D (HWC) or 4D (NHWC) image, got shape {img.shape}.")

    k = kernel_1d.shape[0]
    pad = k // 2
    channels = x.shape[-1]
    k_cast = kernel_1d.astype(x.dtype)

    # Horizontal pass: (1, K, 1, C)
    x_h = jnp.pad(x, ((0, 0), (0, 0), (pad, pad), (0, 0)), mode="reflect")
    rhs_h = jnp.broadcast_to(k_cast[None, :, None, None], (1, k, 1, channels))
    x_h = jax.lax.conv_general_dilated(
        x_h,
        rhs_h,
        window_strides=(1, 1),
        padding="VALID",
        feature_group_count=channels,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )

    # Vertical pass: (K, 1, 1, C)
    x_v = jnp.pad(x_h, ((0, 0), (pad, pad), (0, 0), (0, 0)), mode="reflect")
    rhs_v = jnp.broadcast_to(k_cast[:, None, None, None], (k, 1, 1, channels))
    out = jax.lax.conv_general_dilated(
        x_v,
        rhs_v,
        window_strides=(1, 1),
        padding="VALID",
        feature_group_count=channels,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return out[0] if squeeze else out
