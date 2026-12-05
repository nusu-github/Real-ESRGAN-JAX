"""Pure-JAX differentiable JPEG compression (DiffJPEG) matching BasicSR."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

# Quantization tables matching BasicSR's basicsr/utils/diffjpeg.py (note transpose).
_Y_TABLE_NP = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
).T

_C_TABLE_NP = np.full((8, 8), 99.0, dtype=np.float32)
_C_TABLE_NP[:4, :4] = np.array(
    [
        [17, 18, 24, 47],
        [18, 21, 26, 66],
        [24, 26, 56, 99],
        [47, 66, 99, 99],
    ],
    dtype=np.float32,
).T

# Full-range JPEG RGB <-> YCbCr matrices (matching BasicSR DiffJPEG).
_RGB2YCBCR_MATRIX_NP = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float32,
).T
_RGB2YCBCR_SHIFT_NP = np.array([0.0, 128.0, 128.0], dtype=np.float32)

_YCBCR2RGB_MATRIX_NP = np.array(
    [
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0],
    ],
    dtype=np.float32,
).T
_YCBCR2RGB_SHIFT_NP = np.array([0.0, -128.0, -128.0], dtype=np.float32)

# Separable 1D DCT-II basis matrix C[x, u] = cos((2x + 1) * u * pi / 16).
_X_IDX = np.arange(8, dtype=np.float64)[:, None]
_U_IDX = np.arange(8, dtype=np.float64)[None, :]
_DCT_BASIS_NP = np.cos((2.0 * _X_IDX + 1.0) * _U_IDX * np.pi / 16.0).astype(np.float32)
_ALPHA_1D_NP = np.array([1.0 / np.sqrt(2.0)] + [1.0] * 7, dtype=np.float32)
_ALPHA_2D_NP = np.outer(_ALPHA_1D_NP, _ALPHA_1D_NP).astype(np.float32)


def quality_to_factor(quality: float | jax.Array) -> jax.Array:
    """Convert JPEG quality in ``(0, 100]`` to the quantization scaling factor."""
    q = jnp.asarray(quality, dtype=jnp.float32)
    safe_q = jnp.maximum(q, 1e-6)
    factor = jnp.where(q < 50.0, 5000.0 / safe_q, 200.0 - q * 2.0)
    return factor / 100.0


def _ste_round(x: jax.Array) -> jax.Array:
    """Round to nearest integer in the forward pass with identity gradient (STE)."""
    return x + jax.lax.stop_gradient(jnp.round(x) - x)


def _rgb_to_ycbcr_jpeg(img_255: jax.Array) -> jax.Array:
    matrix = jnp.asarray(_RGB2YCBCR_MATRIX_NP, dtype=img_255.dtype)
    shift = jnp.asarray(_RGB2YCBCR_SHIFT_NP, dtype=img_255.dtype)
    return jnp.einsum("...c,cd->...d", img_255, matrix) + shift


def _ycbcr_to_rgb_jpeg(ycbcr: jax.Array) -> jax.Array:
    matrix = jnp.asarray(_YCBCR2RGB_MATRIX_NP, dtype=ycbcr.dtype)
    shift = jnp.asarray(_YCBCR2RGB_SHIFT_NP, dtype=ycbcr.dtype)
    return jnp.einsum("...c,cd->...d", ycbcr + shift, matrix)


def _chroma_subsample_420(ycbcr: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    batch, height, width, _ = ycbcr.shape
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1].reshape(batch, height // 2, 2, width // 2, 2).mean(axis=(2, 4))
    cr = ycbcr[..., 2].reshape(batch, height // 2, 2, width // 2, 2).mean(axis=(2, 4))
    return y, cb, cr


def _chroma_upsample_420(y: jax.Array, cb: jax.Array, cr: jax.Array) -> jax.Array:
    cb_up = jnp.repeat(jnp.repeat(cb, 2, axis=1), 2, axis=2)
    cr_up = jnp.repeat(jnp.repeat(cr, 2, axis=1), 2, axis=2)
    return jnp.stack((y, cb_up, cr_up), axis=-1)


def _split_blocks_8x8(plane: jax.Array) -> jax.Array:
    batch, height, width = plane.shape
    return (
        plane.reshape(batch, height // 8, 8, width // 8, 8)
        .transpose(0, 1, 3, 2, 4)
        .reshape(batch, -1, 8, 8)
    )


def _merge_blocks_8x8(blocks: jax.Array, height: int, width: int) -> jax.Array:
    batch = blocks.shape[0]
    return (
        blocks.reshape(batch, height // 8, width // 8, 8, 8)
        .transpose(0, 1, 3, 2, 4)
        .reshape(batch, height, width)
    )


def _dct_8x8(blocks: jax.Array) -> jax.Array:
    basis = jnp.asarray(_DCT_BASIS_NP, dtype=blocks.dtype)
    scale = jnp.asarray(_ALPHA_2D_NP * 0.25, dtype=blocks.dtype)
    centered = blocks - 128.0
    # Separable 2D DCT: scale[u, v] * sum_{x, y} centered[..., x, y] * C[x, u] * C[y, v]
    tmp = jnp.einsum("...xy,xu->...uy", centered, basis)
    dct = jnp.einsum("...uy,yv->...uv", tmp, basis)
    return scale * dct


def _idct_8x8(blocks: jax.Array) -> jax.Array:
    basis = jnp.asarray(_DCT_BASIS_NP, dtype=blocks.dtype)
    alpha = jnp.asarray(_ALPHA_2D_NP, dtype=blocks.dtype)
    weighted = blocks * alpha
    # Separable 2D IDCT: 0.25 * sum_{x, y} weighted[..., x, y] * C[u, x] * C[v, y] + 128
    tmp = jnp.einsum("...xy,ux->...uy", weighted, basis)
    spatial = jnp.einsum("...uy,vy->...uv", tmp, basis)
    return 0.25 * spatial + 128.0


def _process_plane(
    plane: jax.Array,
    table: jax.Array,
    factor: jax.Array,
    *,
    differentiable: bool,
) -> jax.Array:
    height, width = plane.shape[1], plane.shape[2]
    blocks = _split_blocks_8x8(plane)
    dct = _dct_8x8(blocks)
    q_step = jnp.maximum(table[None, None, :, :] * factor, 1e-6)
    quantized = dct / q_step
    quantized = _ste_round(quantized) if differentiable else jnp.round(quantized)
    dequantized = quantized * q_step
    reconstructed = _idct_8x8(dequantized)
    return _merge_blocks_8x8(reconstructed, height, width)


def diff_jpeg(
    img: jax.Array,
    quality: float | jax.Array,
    *,
    differentiable: bool = True,
) -> jax.Array:
    """Apply differentiable JPEG compression and decompression in pure JAX.

    Implements full-range JPEG RGB->YCbCr conversion, 4:2:0 chroma subsampling,
    8x8 DCT-II, luma/chroma quantization tables with quality scaling, rounding
    (STE via ``jax.lax.stop_gradient`` when ``differentiable=True``), 8x8 IDCT,
    and YCbCr->RGB reconstruction. Non-multiple-of-16 spatial dimensions are
    zero-padded on the bottom/right edges and cropped back after decompression.

    Args:
        img: RGB image tensor in ``[0, 1]`` with shape ``(B, H, W, 3)`` or ``(H, W, 3)``.
        quality: JPEG quality in ``(0, 100]`` as a scalar or per-batch array ``(B,)``.
        differentiable: When ``True``, uses straight-through estimator (STE)
            rounding so gradients flow through quantization.

    Returns:
        Compressed and reconstructed RGB image tensor in ``[0, 1]`` with the
        same shape and dtype as ``img``.
    """
    squeeze = img.ndim == 3
    x = img[None, ...] if squeeze else img
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"Expected RGB image of shape (B, H, W, 3) or (H, W, 3), got {img.shape}.")

    batch, height, width, _ = x.shape
    factor = quality_to_factor(quality).astype(x.dtype)
    if factor.ndim == 0:
        factor = jnp.broadcast_to(factor, (batch,))
    elif factor.ndim != 1 or factor.shape[0] != batch:
        raise ValueError(
            f"quality must be scalar or have shape ({batch},), got shape {factor.shape}."
        )
    factor_4d = factor[:, None, None, None]

    h_pad = (16 - height % 16) % 16
    w_pad = (16 - width % 16) % 16
    if h_pad > 0 or w_pad > 0:
        x_padded = jnp.pad(
            x,
            ((0, 0), (0, h_pad), (0, w_pad), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        x_padded = x

    ycbcr = _rgb_to_ycbcr_jpeg(x_padded * 255.0)
    y, cb, cr = _chroma_subsample_420(ycbcr)

    y_table = jnp.asarray(_Y_TABLE_NP, dtype=x.dtype)
    c_table = jnp.asarray(_C_TABLE_NP, dtype=x.dtype)

    y_rec = _process_plane(y, y_table, factor_4d, differentiable=differentiable)
    cb_rec = _process_plane(cb, c_table, factor_4d, differentiable=differentiable)
    cr_rec = _process_plane(cr, c_table, factor_4d, differentiable=differentiable)

    ycbcr_rec = _chroma_upsample_420(y_rec, cb_rec, cr_rec)
    rgb_rec = _ycbcr_to_rgb_jpeg(ycbcr_rec)
    rgb_rec = jnp.clip(rgb_rec, 0.0, 255.0) / 255.0
    rgb_rec = rgb_rec[:, :height, :width, :]

    return rgb_rec[0] if squeeze else rgb_rec
