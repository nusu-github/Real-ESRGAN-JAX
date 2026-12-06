"""Pure-JAX Gaussian and Poisson (shot) noise degradation functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from realesrgan_jax.types import PRNGKey

_RGB_TO_GRAY_WEIGHTS = (0.2989, 0.5870, 0.1140)


def _postprocess_noisy(out: jax.Array, *, clip: bool, rounds: bool) -> jax.Array:
    if clip and rounds:
        return jnp.clip(jnp.round(out * 255.0), 0.0, 255.0) / 255.0
    if clip:
        return jnp.clip(out, 0.0, 1.0)
    if rounds:
        return jnp.round(out * 255.0) / 255.0
    return out


def _broadcast_param(param: float | bool | jax.Array, img: jax.Array) -> jax.Array:
    arr = jnp.asarray(param, dtype=img.dtype)
    if arr.ndim == 0:
        return arr
    if img.ndim == 4 and arr.ndim == 1 and arr.shape[0] == img.shape[0]:
        return arr[:, None, None, None]
    if arr.ndim == img.ndim:
        return arr
    raise ValueError(
        f"Parameter shape {arr.shape} is not broadcastable to image shape {img.shape}."
    )


def generate_gaussian_noise(
    key: PRNGKey,
    img: jax.Array,
    sigma: float | jax.Array = 10.0,
    gray_noise: bool | float | jax.Array = False,
) -> jax.Array:
    """Generate color or grayscale Gaussian noise matching BasicSR scaling.

    Args:
        key: JAX PRNG key.
        img: Input image in ``[0, 1]`` with shape ``(B, H, W, C)`` or ``(H, W, C)``.
        sigma: Noise standard deviation in ``[0, 255]`` units (scalar or shape ``(B,)``).
        gray_noise: Whether to generate identical noise across channels
            (bool, float in ``{0, 1}``, or per-sample array of shape ``(B,)``).

    Returns:
        Noise tensor with the same shape and dtype as ``img``.
    """
    key_color, key_gray = jax.random.split(key)
    sigma_b = _broadcast_param(sigma, img) / 255.0
    gray_mask = _broadcast_param(gray_noise, img)

    noise_color = jax.random.normal(key_color, img.shape, dtype=img.dtype) * sigma_b
    noise_gray = jax.random.normal(key_gray, (*img.shape[:-1], 1), dtype=img.dtype) * sigma_b
    return noise_color * (1.0 - gray_mask) + noise_gray * gray_mask


def add_gaussian_noise(
    key: PRNGKey,
    img: jax.Array,
    sigma: float | jax.Array = 10.0,
    gray_noise: bool | float | jax.Array = False,
    *,
    clip: bool = True,
    rounds: bool = False,
) -> jax.Array:
    """Add color or grayscale Gaussian noise to an NHWC or HWC image in ``[0, 1]``."""
    noise = generate_gaussian_noise(key, img, sigma=sigma, gray_noise=gray_noise)
    return _postprocess_noisy(img + noise, clip=clip, rounds=rounds)


def random_add_gaussian_noise(
    key: PRNGKey,
    img: jax.Array,
    sigma_range: tuple[float, float] = (0.0, 10.0),
    gray_prob: float = 0.0,
    *,
    clip: bool = True,
    rounds: bool = False,
) -> jax.Array:
    """Sample per-image ``sigma`` and grayscale flag, then add Gaussian noise."""
    key_sigma, key_gray, key_noise = jax.random.split(key, 3)
    batch_shape = (img.shape[0],) if img.ndim == 4 else ()
    sigma = jax.random.uniform(
        key_sigma,
        shape=batch_shape,
        dtype=img.dtype,
        minval=sigma_range[0],
        maxval=sigma_range[1],
    )
    gray_mask = (
        jax.random.uniform(key_gray, shape=batch_shape, dtype=img.dtype) < gray_prob
    ).astype(img.dtype)
    return add_gaussian_noise(
        key_noise, img, sigma=sigma, gray_noise=gray_mask, clip=clip, rounds=rounds
    )


def _rgb_to_grayscale(img: jax.Array) -> jax.Array:
    """Convert RGB NHWC/HWC image to 1-channel grayscale matching torchvision luma."""
    if img.shape[-1] == 1:
        return img
    weights = jnp.asarray(_RGB_TO_GRAY_WEIGHTS, dtype=img.dtype)
    return jnp.sum(img * weights, axis=-1, keepdims=True)


def _poisson_unique_vals_single(img_q_single: jax.Array) -> jax.Array:
    """Compute next power of 2 >= number of unique 8-bit levels with static XLA shape."""
    idx = jnp.clip(jnp.round(img_q_single * 255.0), 0.0, 255.0).astype(jnp.int32)
    counts = jnp.bincount(idx.reshape(-1), length=256)
    n_unique = jnp.maximum(jnp.sum(counts > 0).astype(jnp.float32), 1.0)
    return jnp.power(2.0, jnp.ceil(jnp.log2(n_unique)))


def _sample_poisson_residual(key: PRNGKey, img: jax.Array) -> jax.Array:
    img_q = jnp.clip(jnp.round(img * 255.0), 0.0, 255.0) / 255.0
    if img_q.ndim == 4:
        vals = jax.vmap(_poisson_unique_vals_single)(img_q)[:, None, None, None].astype(img.dtype)
    else:
        vals = _poisson_unique_vals_single(img_q).astype(img.dtype)
    lam = jnp.maximum(img_q * vals, 0.0)
    sampled = jax.random.poisson(key, lam).astype(img.dtype) / vals
    return sampled - img_q


def generate_poisson_noise(
    key: PRNGKey,
    img: jax.Array,
    scale: float | jax.Array = 1.0,
    gray_noise: bool | float | jax.Array = False,
) -> jax.Array:
    """Generate color or grayscale Poisson (shot) noise matching BasicSR.

    Uses a static-shape 256-bin histogram to count distinct quantized intensity
    levels per image, making the computation fully ``jax.jit`` and ``jax.vmap``
    compatible.

    Args:
        key: JAX PRNG key.
        img: Input image in ``[0, 1]`` with shape ``(B, H, W, C)`` or ``(H, W, C)``.
        scale: Noise scale multiplier (scalar or shape ``(B,)``).
        gray_noise: Whether to generate grayscale shot noise broadcast across channels.

    Returns:
        Poisson noise tensor with the same shape and dtype as ``img``.
    """
    key_color, key_gray = jax.random.split(key)
    scale_b = _broadcast_param(scale, img)
    gray_mask = _broadcast_param(gray_noise, img)

    noise_color = _sample_poisson_residual(key_color, img)
    img_gray = _rgb_to_grayscale(img)
    noise_gray = _sample_poisson_residual(key_gray, img_gray)
    noise_gray = jnp.broadcast_to(noise_gray, img.shape)

    noise = noise_color * (1.0 - gray_mask) + noise_gray * gray_mask
    return noise * scale_b


def add_poisson_noise(
    key: PRNGKey,
    img: jax.Array,
    scale: float | jax.Array = 1.0,
    gray_noise: bool | float | jax.Array = False,
    *,
    clip: bool = True,
    rounds: bool = False,
) -> jax.Array:
    """Add color or grayscale Poisson (shot) noise to an NHWC or HWC image in ``[0, 1]``."""
    noise = generate_poisson_noise(key, img, scale=scale, gray_noise=gray_noise)
    return _postprocess_noisy(img + noise, clip=clip, rounds=rounds)


def random_add_poisson_noise(
    key: PRNGKey,
    img: jax.Array,
    scale_range: tuple[float, float] = (0.0, 1.0),
    gray_prob: float = 0.0,
    *,
    clip: bool = True,
    rounds: bool = False,
) -> jax.Array:
    """Sample per-image Poisson ``scale`` and grayscale flag, then add shot noise."""
    key_scale, key_gray, key_noise = jax.random.split(key, 3)
    batch_shape = (img.shape[0],) if img.ndim == 4 else ()
    scale = jax.random.uniform(
        key_scale,
        shape=batch_shape,
        dtype=img.dtype,
        minval=scale_range[0],
        maxval=scale_range[1],
    )
    gray_mask = (
        jax.random.uniform(key_gray, shape=batch_shape, dtype=img.dtype) < gray_prob
    ).astype(img.dtype)
    return add_poisson_noise(
        key_noise, img, scale=scale, gray_noise=gray_mask, clip=clip, rounds=rounds
    )
