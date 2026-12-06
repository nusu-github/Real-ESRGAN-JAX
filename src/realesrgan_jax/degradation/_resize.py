"""PyTorch-compatible separable image resizing via static interpolation matrices.

Resizing is expressed as two dense 1D interpolation matrices built with NumPy at
trace time and applied with ``einsum``. The matrices reproduce
``torch.nn.functional.interpolate`` with ``align_corners=False`` and
``antialias=False`` for the ``bilinear`` and ``bicubic`` (Keys ``a = -0.75``,
border-clamped taps) modes, and ``adaptive_avg_pool2d`` for the ``area`` mode.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_CUBIC_A = -0.75


class ResizeMode(IntEnum):
    """Interpolation modes used by the Real-ESRGAN degradation pipeline.

    Integer values are stable indices so a mode can be sampled as a traced
    ``int32`` inside ``jax.jit`` and used to select a precomputed matrix.
    """

    AREA = 0
    BILINEAR = 1
    BICUBIC = 2


def _source_scale(in_size: int, out_size: int, scale_factor: float | None) -> float:
    if scale_factor is not None and scale_factor > 0.0:
        return 1.0 / scale_factor
    return in_size / out_size


def _area_matrix(in_size: int, out_size: int) -> NDArray[np.float64]:
    mat = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        start = math.floor(i * in_size / out_size)
        end = math.ceil((i + 1) * in_size / out_size)
        mat[i, start:end] = 1.0 / (end - start)
    return mat


def _bilinear_matrix(in_size: int, out_size: int, scale: float) -> NDArray[np.float64]:
    mat = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        src = max(scale * (i + 0.5) - 0.5, 0.0)
        i0 = min(int(src), in_size - 1)
        i1 = i0 + 1 if i0 < in_size - 1 else i0
        lam = src - i0
        mat[i, i0] += 1.0 - lam
        mat[i, i1] += lam
    return mat


def _cubic_conv1(x: float) -> float:
    return ((_CUBIC_A + 2.0) * x - (_CUBIC_A + 3.0)) * x * x + 1.0


def _cubic_conv2(x: float) -> float:
    return ((_CUBIC_A * x - 5.0 * _CUBIC_A) * x + 8.0 * _CUBIC_A) * x - 4.0 * _CUBIC_A


def _bicubic_matrix(in_size: int, out_size: int, scale: float) -> NDArray[np.float64]:
    mat = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        src = scale * (i + 0.5) - 0.5
        base = math.floor(src)
        t = src - base
        weights = (
            _cubic_conv2(t + 1.0),
            _cubic_conv1(t),
            _cubic_conv1(1.0 - t),
            _cubic_conv2(2.0 - t),
        )
        for k, w in enumerate(weights):
            idx = min(max(base - 1 + k, 0), in_size - 1)
            mat[i, idx] += w
    return mat


def interpolation_matrix(
    in_size: int,
    out_size: int,
    mode: ResizeMode,
    *,
    scale_factor: float | None = None,
) -> NDArray[np.float32]:
    """Build the ``(out_size, in_size)`` 1D interpolation matrix for one spatial axis.

    Args:
        in_size: Input length along the axis.
        out_size: Output length along the axis.
        mode: Interpolation mode.
        scale_factor: Optional explicit scale factor. When given, the source
            coordinate mapping uses ``1 / scale_factor`` (PyTorch semantics for
            ``F.interpolate(..., scale_factor=s)``); otherwise ``in_size / out_size``.
            Ignored for ``ResizeMode.AREA``.

    Returns:
        ``float32`` matrix ``M`` such that ``M @ x`` resizes a length-``in_size`` signal.
    """
    if in_size <= 0 or out_size <= 0:
        raise ValueError(f"Sizes must be positive, got in={in_size}, out={out_size}.")
    if mode == ResizeMode.AREA:
        mat = _area_matrix(in_size, out_size)
    elif mode == ResizeMode.BILINEAR:
        mat = _bilinear_matrix(in_size, out_size, _source_scale(in_size, out_size, scale_factor))
    elif mode == ResizeMode.BICUBIC:
        mat = _bicubic_matrix(in_size, out_size, _source_scale(in_size, out_size, scale_factor))
    else:
        raise ValueError(f"Unsupported resize mode: {mode!r}.")
    return mat.astype(np.float32)


def interpolation_matrices(
    in_size: int,
    out_size: int,
    *,
    scale_factor: float | None = None,
    pad_to: int | None = None,
) -> NDArray[np.float32]:
    """Stack the matrices of all ``ResizeMode`` values into shape ``(3, out_size, in_cols)``.

    Args:
        in_size: Valid input length along the axis.
        out_size: Output length along the axis.
        scale_factor: Optional explicit scale factor (see ``interpolation_matrix``).
        pad_to: Optional total input length ``>= in_size``; extra columns are zero so
            the matrices can be applied to inputs zero-padded at the end.

    Returns:
        ``float32`` array indexed by ``int(ResizeMode)`` on the first axis.
    """
    cols = in_size if pad_to is None else pad_to
    if cols < in_size:
        raise ValueError(f"pad_to ({pad_to}) must be >= in_size ({in_size}).")
    stacked = np.zeros((len(ResizeMode), out_size, cols), dtype=np.float32)
    for mode in ResizeMode:
        stacked[int(mode), :, :in_size] = interpolation_matrix(
            in_size, out_size, mode, scale_factor=scale_factor
        )
    return stacked


def apply_resize_matrices(img: jax.Array, mat_h: jax.Array, mat_w: jax.Array) -> jax.Array:
    """Apply separable row/column interpolation matrices to an NHWC or HWC image.

    Args:
        img: Image of shape ``(B, H, W, C)`` or ``(H, W, C)``.
        mat_h: Row interpolation matrix of shape ``(H_out, H)``.
        mat_w: Column interpolation matrix of shape ``(W_out, W)``.

    Returns:
        Resized image of shape ``(B, H_out, W_out, C)`` or ``(H_out, W_out, C)``.
    """
    mh = mat_h.astype(img.dtype)
    mw = mat_w.astype(img.dtype)
    if img.ndim == 3:
        out = jnp.einsum("oh,hwc->owc", mh, img, precision=jax.lax.Precision.HIGHEST)
        return jnp.einsum("pw,owc->opc", mw, out, precision=jax.lax.Precision.HIGHEST)
    if img.ndim == 4:
        out = jnp.einsum("oh,bhwc->bowc", mh, img, precision=jax.lax.Precision.HIGHEST)
        return jnp.einsum("pw,bowc->bopc", mw, out, precision=jax.lax.Precision.HIGHEST)
    raise ValueError(f"Expected 3D (HWC) or 4D (NHWC) image, got shape {img.shape}.")


def resize_image(
    img: jax.Array,
    size: tuple[int, int],
    mode: ResizeMode | jax.Array,
    *,
    scale_factor: float | None = None,
) -> jax.Array:
    """Resize an NHWC or HWC image with PyTorch ``F.interpolate`` semantics.

    Args:
        img: Image of shape ``(B, H, W, C)`` or ``(H, W, C)``.
        size: Static output spatial size ``(H_out, W_out)``.
        mode: Interpolation mode, either a static ``ResizeMode`` or a traced
            ``int32`` scalar holding a ``ResizeMode`` value.
        scale_factor: Optional explicit scale factor used for the source coordinate
            mapping of ``bilinear``/``bicubic`` (see ``interpolation_matrix``).

    Returns:
        Resized image with spatial size ``size`` and the same dtype as ``img``.
    """
    in_h, in_w = (img.shape[0], img.shape[1]) if img.ndim == 3 else (img.shape[1], img.shape[2])
    out_h, out_w = size
    mats_h = jnp.asarray(interpolation_matrices(in_h, out_h, scale_factor=scale_factor))
    mats_w = jnp.asarray(interpolation_matrices(in_w, out_w, scale_factor=scale_factor))
    idx = jnp.asarray(mode, dtype=jnp.int32)
    return apply_resize_matrices(img, mats_h[idx], mats_w[idx])
