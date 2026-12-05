"""Pure-JAX PSNR and SSIM image quality metrics matching BasicSR."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from realesrgan_jax.degradation import gaussian_kernel_2d

# ITU-R BT.601 RGB -> YCbCr coefficients matching BasicSR / MATLAB rgb2ycbcr.
_BT601_Y_WEIGHTS = (65.481, 128.553, 24.966)
_BT601_YCBCR_MATRIX = (
    (65.481, -37.797, 112.0),
    (128.553, -74.203, -93.786),
    (24.966, 112.0, -18.214),
)
_BT601_YCBCR_BIAS = (16.0, 128.0, 128.0)


def _to_unit_float(img: jax.Array) -> jax.Array:
    arr = jnp.asarray(img)
    if jnp.issubdtype(arr.dtype, jnp.integer):
        return arr.astype(jnp.float32) / 255.0
    if arr.dtype in (jnp.float16, jnp.bfloat16):
        return arr.astype(jnp.float32)
    return arr


def _prepare_pair(
    img: jax.Array,
    img2: jax.Array,
    crop_border: int,
    test_y_channel: bool,
) -> tuple[jax.Array, jax.Array, bool]:
    x1 = _to_unit_float(img)
    x2 = _to_unit_float(img2)
    if x1.shape != x2.shape:
        raise ValueError(f"Image shapes must match, got {x1.shape} and {x2.shape}.")
    if x1.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (HWC) or 4D (NHWC) images, got shape {x1.shape}.")

    squeeze = x1.ndim == 3
    if squeeze:
        x1 = x1[None, ...]
        x2 = x2[None, ...]

    if crop_border < 0:
        raise ValueError(f"crop_border must be non-negative, got {crop_border}.")
    if crop_border > 0:
        h, w = x1.shape[1], x1.shape[2]
        if 2 * crop_border >= h or 2 * crop_border >= w:
            raise ValueError(
                f"crop_border ({crop_border}) is too large for image spatial size ({h}, {w})."
            )
        x1 = x1[:, crop_border:-crop_border, crop_border:-crop_border, :]
        x2 = x2[:, crop_border:-crop_border, crop_border:-crop_border, :]

    if test_y_channel and x1.shape[-1] == 3:
        x1 = rgb_to_ycbcr_bt601(x1, y_only=True)
        x2 = rgb_to_ycbcr_bt601(x2, y_only=True)

    return x1, x2, squeeze


def rgb_to_ycbcr_bt601(img: jax.Array, *, y_only: bool = False) -> jax.Array:
    """Convert RGB images in ``[0, 1]`` (or ``uint8``) to ITU-R BT.601 YCbCr in ``[0, 1]``.

    Matches BasicSR's ``rgb2ycbcr_pt`` and MATLAB's ``rgb2ycbcr`` studio-swing
    conversion (distinct from full-range JPEG YCbCr).

    Args:
        img: RGB tensor of shape ``(..., H, W, 3)``.
        y_only: When ``True``, returns only the luma channel with shape ``(..., H, W, 1)``.

    Returns:
        Floating-point YCbCr (or Y-only) tensor normalized to ``[0, 1]``.
    """
    x = _to_unit_float(img)
    if x.shape[-1] != 3:
        raise ValueError(f"Expected 3 RGB channels on last axis, got shape {x.shape}.")

    if y_only:
        w = jnp.asarray(_BT601_Y_WEIGHTS, dtype=x.dtype)[:, None]
        out = jnp.matmul(x, w) + 16.0
    else:
        w = jnp.asarray(_BT601_YCBCR_MATRIX, dtype=x.dtype)
        b = jnp.asarray(_BT601_YCBCR_BIAS, dtype=x.dtype)
        out = jnp.matmul(x, w) + b
    return out / 255.0


def calculate_psnr(
    img: jax.Array,
    img2: jax.Array,
    crop_border: int = 0,
    test_y_channel: bool = False,
) -> jax.Array:
    """Calculate Peak Signal-to-Noise Ratio (PSNR) in decibels.

    Accepts NHWC ``(B, H, W, C)`` or HWC ``(H, W, C)`` images in float ``[0, 1]``
    or ``uint8`` ``[0, 255]``. Identical images return ``+inf``.

    Args:
        img: Predicted image tensor.
        img2: Reference image tensor with the same shape as ``img``.
        crop_border: Number of border pixels to exclude from each spatial edge.
        test_y_channel: When ``True``, evaluates PSNR on the BT.601 Y channel.

    Returns:
        Per-image PSNR array of shape ``(B,)`` for 4D inputs, or scalar ``()`` for 3D inputs.
    """
    x1, x2, squeeze = _prepare_pair(img, img2, crop_border, test_y_channel)
    mse = jnp.mean(jnp.square(x1 - x2), axis=(1, 2, 3))
    is_zero = mse == 0.0
    safe_mse = jnp.where(is_zero, jnp.ones_like(mse), mse)
    psnr = jnp.where(is_zero, jnp.inf, 10.0 * jnp.log10(1.0 / safe_mse))
    return psnr[0] if squeeze else psnr


def calculate_ssim(
    img: jax.Array,
    img2: jax.Array,
    crop_border: int = 0,
    test_y_channel: bool = False,
) -> jax.Array:
    """Calculate Structural Similarity Index Measure (SSIM) matching BasicSR / MATLAB.

    Uses an 11x11 Gaussian window (``sigma=1.5``) with valid-mode convolution
    and stability constants ``C1 = (0.01 * 255)^2``, ``C2 = (0.03 * 255)^2`` on
    ``[0, 255]``-scaled inputs. Multi-channel SSIM is averaged across channels.

    Args:
        img: Predicted image tensor in float ``[0, 1]`` or ``uint8`` ``[0, 255]``.
        img2: Reference image tensor with the same shape as ``img``.
        crop_border: Number of border pixels to exclude from each spatial edge.
        test_y_channel: When ``True``, evaluates SSIM on the BT.601 Y channel.

    Returns:
        Per-image SSIM array of shape ``(B,)`` for 4D inputs, or scalar ``()`` for 3D inputs.
    """
    x1, x2, squeeze = _prepare_pair(img, img2, crop_border, test_y_channel)
    if x1.shape[1] < 11 or x1.shape[2] < 11:
        raise ValueError(
            f"Cropped image spatial size ({x1.shape[1]}, {x1.shape[2]}) must be "
            f"at least (11, 11) for SSIM."
        )

    img1 = x1 * 255.0
    img2_scaled = x2 * 255.0
    channels = img1.shape[-1]

    window_2d = gaussian_kernel_2d(11, sigma=1.5).astype(img1.dtype)
    rhs = jnp.broadcast_to(window_2d[:, :, None, None], (11, 11, 1, channels))

    def _conv_valid(x: jax.Array) -> jax.Array:
        return jax.lax.conv_general_dilated(
            x,
            rhs,
            window_strides=(1, 1),
            padding="VALID",
            feature_group_count=channels,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = _conv_valid(img1)
    mu2 = _conv_valid(img2_scaled)
    mu1_sq = jnp.square(mu1)
    mu2_sq = jnp.square(mu2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _conv_valid(jnp.square(img1)) - mu1_sq
    sigma2_sq = _conv_valid(jnp.square(img2_scaled)) - mu2_sq
    sigma12 = _conv_valid(img1 * img2_scaled) - mu1_mu2

    cs_map = (2.0 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2.0 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
    ssim = jnp.mean(ssim_map, axis=(1, 2, 3))
    return ssim[0] if squeeze else ssim
