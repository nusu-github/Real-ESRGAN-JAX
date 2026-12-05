"""Pure-JAX unsharp masking (USM) matching BasicSR's ``USMSharp``."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from realesrgan_jax.degradation._filter import filter2d_separable
from realesrgan_jax.degradation._kernels import gaussian_kernel_1d


def usm_sharpen(
    img: jax.Array,
    *,
    weight: float = 0.5,
    radius: int = 50,
    threshold: float = 10.0,
    sigma: float = 0.0,
) -> jax.Array:
    """Apply unsharp masking to sharpen ground-truth images before degradation.

    Matches BasicSR's ``USMSharp`` formulation:
    1. Blur ``img`` with an odd-sized Gaussian kernel (``radius + 1`` when even).
    2. Compute ``residual = img - blur`` and binary edge mask ``|residual| * 255 > threshold``.
    3. Smooth the mask with the same Gaussian kernel to obtain ``soft_mask``.
    4. Blend ``clip(img + weight * residual, 0, 1)`` with ``img`` using ``soft_mask``.

    Uses separable 1D depthwise convolutions with reflect padding, which is
    algebraically identical to 2D ``filter2d`` with the outer-product kernel.

    Args:
        img: Input image in ``[0, 1]`` with shape ``(B, H, W, C)`` or ``(H, W, C)``.
        weight: Sharpening strength multiplier.
        radius: Gaussian kernel diameter; incremented by 1 if even (default ``50 -> 51``).
        threshold: Minimum absolute residual (in ``[0, 255]`` scale) to sharpen.
        sigma: Gaussian standard deviation; ``<= 0`` uses OpenCV's automatic formula.

    Returns:
        Sharpened image tensor with the same shape and dtype as ``img``.
    """
    kernel_size = radius + 1 if radius % 2 == 0 else radius
    kernel_1d = gaussian_kernel_1d(kernel_size, sigma=sigma).astype(img.dtype)

    blur = filter2d_separable(img, kernel_1d)
    residual = img - blur
    mask = (jnp.abs(residual) * 255.0 > threshold).astype(img.dtype)
    soft_mask = filter2d_separable(mask, kernel_1d)
    sharp = jnp.clip(img + weight * residual, 0.0, 1.0)
    return soft_mask * sharp + (1.0 - soft_mask) * img
