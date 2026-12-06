"""Blur and circular sinc kernel generators for Real-ESRGAN degradation.

This module provides NumPy/SciPy blur kernel generators intended for CPU data
workers (e.g. Grain transforms) alongside pure-JAX Gaussian kernel helpers.
Generated kernels are padded to a fixed odd square size (default 21x21) for
static-shape XLA execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class KernelType(StrEnum):
    """Supported blur kernel families for Real-ESRGAN degradation."""

    ISO = "iso"
    ANISO = "aniso"
    GENERALIZED_ISO = "generalized_iso"
    GENERALIZED_ANISO = "generalized_aniso"
    PLATEAU_ISO = "plateau_iso"
    PLATEAU_ANISO = "plateau_aniso"


DEFAULT_KERNEL_LIST: tuple[KernelType, ...] = (
    KernelType.ISO,
    KernelType.ANISO,
    KernelType.GENERALIZED_ISO,
    KernelType.GENERALIZED_ANISO,
    KernelType.PLATEAU_ISO,
    KernelType.PLATEAU_ANISO,
)
DEFAULT_KERNEL_PROB: tuple[float, ...] = (0.45, 0.25, 0.12, 0.03, 0.12, 0.03)
DEFAULT_KERNEL_RANGE: tuple[int, ...] = (7, 9, 11, 13, 15, 17, 19, 21)


@dataclass(frozen=True)
class KernelConfig:
    """Configuration for sampling first-order, second-order, and final sinc kernels.

    Defaults match the official Real-ESRGAN x4plus training configuration.

    Attributes:
        kernel_size: Target padded square size (must be odd and >= max(kernel_range)).
        kernel_range: Candidate odd kernel sizes sampled uniformly before padding.
        kernel_list: Blur kernel families for the first degradation stage.
        kernel_prob: Sampling probabilities corresponding to ``kernel_list``.
        blur_sigma: ``(min, max)`` standard deviation range for the first stage.
        betag_range: ``(min, max)`` shape parameter range for generalized Gaussian (stage 1).
        betap_range: ``(min, max)`` shape parameter range for plateau kernels (stage 1).
        sinc_prob: Probability of using a circular sinc kernel in the first stage.
        kernel_list2: Blur kernel families for the second degradation stage.
        kernel_prob2: Sampling probabilities corresponding to ``kernel_list2``.
        blur_sigma2: ``(min, max)`` standard deviation range for the second stage.
        betag_range2: ``(min, max)`` shape parameter range for generalized Gaussian (stage 2).
        betap_range2: ``(min, max)`` shape parameter range for plateau kernels (stage 2).
        sinc_prob2: Probability of using a circular sinc kernel in the second stage.
        final_sinc_prob: Probability of applying a non-identity final sinc kernel.
    """

    kernel_size: int = 21
    kernel_range: tuple[int, ...] = DEFAULT_KERNEL_RANGE
    kernel_list: tuple[KernelType | str, ...] = DEFAULT_KERNEL_LIST
    kernel_prob: tuple[float, ...] = DEFAULT_KERNEL_PROB
    blur_sigma: tuple[float, float] = (0.2, 3.0)
    betag_range: tuple[float, float] = (0.5, 4.0)
    betap_range: tuple[float, float] = (1.0, 2.0)
    sinc_prob: float = 0.1
    kernel_list2: tuple[KernelType | str, ...] = DEFAULT_KERNEL_LIST
    kernel_prob2: tuple[float, ...] = DEFAULT_KERNEL_PROB
    blur_sigma2: tuple[float, float] = (0.2, 1.5)
    betag_range2: tuple[float, float] = (0.5, 4.0)
    betap_range2: tuple[float, float] = (1.0, 2.0)
    sinc_prob2: float = 0.1
    final_sinc_prob: float = 0.8

    def __post_init__(self) -> None:
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {self.kernel_size}.")
        if not self.kernel_range:
            raise ValueError("kernel_range must not be empty.")
        for k in self.kernel_range:
            if k <= 0 or k % 2 == 0 or k > self.kernel_size:
                raise ValueError(
                    f"Every size in kernel_range must be odd and <= {self.kernel_size}, got {k}."
                )
        if len(self.kernel_list) != len(self.kernel_prob):
            raise ValueError("kernel_list and kernel_prob must have the same length.")
        if len(self.kernel_list2) != len(self.kernel_prob2):
            raise ValueError("kernel_list2 and kernel_prob2 must have the same length.")


def _validate_odd_kernel_size(kernel_size: int) -> None:
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")


def _resolve_rng(rng: np.random.Generator | None) -> np.random.Generator:
    return np.random.default_rng() if rng is None else rng


def sigma_matrix2(sig_x: float, sig_y: float, theta: float) -> NDArray[np.float64]:
    """Compute a 2x2 rotated covariance matrix ``U @ diag(sig_x^2, sig_y^2) @ U.T``."""
    d_matrix = np.array([[sig_x**2, 0.0], [0.0, sig_y**2]], dtype=np.float64)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    u_matrix = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    return u_matrix @ d_matrix @ u_matrix.T


def mesh_grid(
    kernel_size: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Generate a zero-centered 2D coordinate grid of shape ``(kernel_size, kernel_size)``."""
    _validate_odd_kernel_size(kernel_size)
    ax = np.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    xy = np.stack((xx, yy), axis=-1)
    return xy, xx, yy


def bivariate_gaussian(
    kernel_size: int,
    sig_x: float,
    sig_y: float,
    theta: float,
    *,
    grid: NDArray[np.float64] | None = None,
    isotropic: bool = True,
) -> NDArray[np.float32]:
    """Generate a normalized 2D isotropic or anisotropic Gaussian blur kernel."""
    _validate_odd_kernel_size(kernel_size)
    if grid is None:
        grid, _, _ = mesh_grid(kernel_size)
    if isotropic:
        sigma_mat = np.array([[sig_x**2, 0.0], [0.0, sig_x**2]], dtype=np.float64)
    else:
        sigma_mat = sigma_matrix2(sig_x, sig_y, theta)
    inv_sigma = np.linalg.inv(sigma_mat)
    quad = np.sum(np.dot(grid, inv_sigma) * grid, axis=2)
    kernel = np.exp(-0.5 * quad)
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def bivariate_generalized_gaussian(
    kernel_size: int,
    sig_x: float,
    sig_y: float,
    theta: float,
    beta: float,
    *,
    grid: NDArray[np.float64] | None = None,
    isotropic: bool = True,
) -> NDArray[np.float32]:
    """Generate a normalized 2D generalized Gaussian blur kernel."""
    _validate_odd_kernel_size(kernel_size)
    if grid is None:
        grid, _, _ = mesh_grid(kernel_size)
    if isotropic:
        sigma_mat = np.array([[sig_x**2, 0.0], [0.0, sig_x**2]], dtype=np.float64)
    else:
        sigma_mat = sigma_matrix2(sig_x, sig_y, theta)
    inv_sigma = np.linalg.inv(sigma_mat)
    quad = np.sum(np.dot(grid, inv_sigma) * grid, axis=2)
    kernel = np.exp(-0.5 * np.power(quad, beta))
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def bivariate_plateau(
    kernel_size: int,
    sig_x: float,
    sig_y: float,
    theta: float,
    beta: float,
    *,
    grid: NDArray[np.float64] | None = None,
    isotropic: bool = True,
) -> NDArray[np.float32]:
    """Generate a normalized 2D plateau-shaped blur kernel ``1 / (1 + d^beta)``."""
    _validate_odd_kernel_size(kernel_size)
    if grid is None:
        grid, _, _ = mesh_grid(kernel_size)
    if isotropic:
        sigma_mat = np.array([[sig_x**2, 0.0], [0.0, sig_x**2]], dtype=np.float64)
    else:
        sigma_mat = sigma_matrix2(sig_x, sig_y, theta)
    inv_sigma = np.linalg.inv(sigma_mat)
    quad = np.sum(np.dot(grid, inv_sigma) * grid, axis=2)
    kernel = np.reciprocal(np.power(quad, beta) + 1.0)
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def _sample_sigma_rotation(
    sigma_x_range: tuple[float, float],
    sigma_y_range: tuple[float, float],
    rotation_range: tuple[float, float],
    isotropic: bool,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    if sigma_x_range[0] >= sigma_x_range[1]:
        raise ValueError(f"sigma_x_range must satisfy low < high, got {sigma_x_range}.")
    sigma_x = float(rng.uniform(sigma_x_range[0], sigma_x_range[1]))
    if isotropic:
        return sigma_x, sigma_x, 0.0
    if sigma_y_range[0] >= sigma_y_range[1]:
        raise ValueError(f"sigma_y_range must satisfy low < high, got {sigma_y_range}.")
    if rotation_range[0] >= rotation_range[1]:
        raise ValueError(f"rotation_range must satisfy low < high, got {rotation_range}.")
    sigma_y = float(rng.uniform(sigma_y_range[0], sigma_y_range[1]))
    rotation = float(rng.uniform(rotation_range[0], rotation_range[1]))
    return sigma_x, sigma_y, rotation


def _apply_multiplicative_noise(
    kernel: NDArray[np.float32],
    noise_range: tuple[float, float] | None,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    if noise_range is None:
        return kernel
    if noise_range[0] >= noise_range[1]:
        raise ValueError(f"noise_range must satisfy low < high, got {noise_range}.")
    noise = rng.uniform(noise_range[0], noise_range[1], size=kernel.shape)
    out = kernel.astype(np.float64) * noise
    out = out / np.sum(out)
    return out.astype(np.float32)


def _sample_beta(beta_range: tuple[float, float], rng: np.random.Generator) -> float:
    if rng.uniform() < 0.5:
        return float(rng.uniform(beta_range[0], 1.0))
    return float(rng.uniform(1.0, beta_range[1]))


def random_mixed_kernels(
    kernel_list: Sequence[KernelType | str],
    kernel_prob: Sequence[float],
    kernel_size: int = 21,
    sigma_x_range: tuple[float, float] = (0.6, 5.0),
    sigma_y_range: tuple[float, float] = (0.6, 5.0),
    rotation_range: tuple[float, float] = (-math.pi, math.pi),
    betag_range: tuple[float, float] = (0.5, 8.0),
    betap_range: tuple[float, float] = (0.5, 8.0),
    noise_range: tuple[float, float] | None = None,
    *,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float32]:
    """Randomly sample a normalized 2D blur kernel from a mixture of families.

    Args:
        kernel_list: Sequence of kernel family identifiers (``KernelType`` or matching strings).
        kernel_prob: Sampling weights corresponding to ``kernel_list``.
        kernel_size: Odd square kernel size.
        sigma_x_range: ``(low, high)`` range for x-axis sigma.
        sigma_y_range: ``(low, high)`` range for y-axis sigma (anisotropic kernels only).
        rotation_range: ``(low, high)`` rotation range in radians (anisotropic kernels only).
        betag_range: ``(low, high)`` shape range for generalized Gaussian kernels.
        betap_range: ``(low, high)`` shape range for plateau kernels.
        noise_range: Optional multiplicative noise range applied to Gaussian/generalized kernels.
        rng: Optional NumPy random generator for deterministic sampling.

    Returns:
        Normalized ``float32`` kernel of shape ``(kernel_size, kernel_size)``.
    """
    _validate_odd_kernel_size(kernel_size)
    gen = _resolve_rng(rng)

    probs = np.asarray(kernel_prob, dtype=np.float64)
    probs = probs / np.sum(probs)
    idx = int(gen.choice(len(kernel_list), p=probs))
    kernel_type = KernelType(kernel_list[idx])

    if kernel_type in (KernelType.ISO, KernelType.ANISO):
        isotropic = kernel_type == KernelType.ISO
        sig_x, sig_y, theta = _sample_sigma_rotation(
            sigma_x_range, sigma_y_range, rotation_range, isotropic, gen
        )
        kernel = bivariate_gaussian(kernel_size, sig_x, sig_y, theta, isotropic=isotropic)
        return _apply_multiplicative_noise(kernel, noise_range, gen)

    if kernel_type in (KernelType.GENERALIZED_ISO, KernelType.GENERALIZED_ANISO):
        isotropic = kernel_type == KernelType.GENERALIZED_ISO
        sig_x, sig_y, theta = _sample_sigma_rotation(
            sigma_x_range, sigma_y_range, rotation_range, isotropic, gen
        )
        beta = _sample_beta(betag_range, gen)
        kernel = bivariate_generalized_gaussian(
            kernel_size, sig_x, sig_y, theta, beta, isotropic=isotropic
        )
        return _apply_multiplicative_noise(kernel, noise_range, gen)

    if kernel_type in (KernelType.PLATEAU_ISO, KernelType.PLATEAU_ANISO):
        isotropic = kernel_type == KernelType.PLATEAU_ISO
        sig_x, sig_y, theta = _sample_sigma_rotation(
            sigma_x_range, sigma_y_range, rotation_range, isotropic, gen
        )
        beta = _sample_beta(betap_range, gen)
        return bivariate_plateau(kernel_size, sig_x, sig_y, theta, beta, isotropic=isotropic)

    raise ValueError(f"Unsupported kernel type: {kernel_type!r}.")


def circular_lowpass_kernel(
    cutoff: float,
    kernel_size: int,
    pad_to: int = 0,
) -> NDArray[np.float32]:
    """Generate a normalized 2D circularly symmetric sinc low-pass filter.

    Args:
        cutoff: Cutoff frequency in radians (in ``(0, pi]``).
        kernel_size: Odd square kernel size.
        pad_to: Optional odd target size to zero-pad symmetrically (``0`` disables padding).

    Returns:
        Normalized ``float32`` kernel of shape ``(size, size)`` where ``size`` is
        ``max(kernel_size, pad_to)``.
    """
    _validate_odd_kernel_size(kernel_size)
    if pad_to != 0:
        _validate_odd_kernel_size(pad_to)
        if pad_to < kernel_size:
            raise ValueError(f"pad_to ({pad_to}) must be 0 or >= kernel_size ({kernel_size}).")

    center = (kernel_size - 1) / 2.0
    x, y = np.indices((kernel_size, kernel_size), dtype=np.float64)
    radius = np.sqrt((x - center) ** 2 + (y - center) ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = cutoff * special.j1(cutoff * radius) / (2.0 * np.pi * radius)
    half = (kernel_size - 1) // 2
    kernel[half, half] = (cutoff**2) / (4.0 * np.pi)
    kernel = kernel / np.sum(kernel)

    if pad_to > kernel_size:
        pad_size = (pad_to - kernel_size) // 2
        kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))

    return kernel.astype(np.float32)


def pulse_kernel(kernel_size: int = 21) -> NDArray[np.float32]:
    """Create a 2D Dirac delta (identity) kernel of shape ``(kernel_size, kernel_size)``."""
    _validate_odd_kernel_size(kernel_size)
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    kernel[center, center] = 1.0
    return kernel


def _pad_kernel(kernel: NDArray[np.float32], target_size: int) -> NDArray[np.float32]:
    k = kernel.shape[0]
    if k == target_size:
        return kernel
    pad_size = (target_size - k) // 2
    return np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size))).astype(np.float32)


def _sample_stage_kernel(
    kernel_range: Sequence[int],
    kernel_size: int,
    kernel_list: Sequence[KernelType | str],
    kernel_prob: Sequence[float],
    blur_sigma: tuple[float, float],
    betag_range: tuple[float, float],
    betap_range: tuple[float, float],
    sinc_prob: float,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    k_size = int(kernel_range[int(rng.integers(0, len(kernel_range)))])
    if rng.uniform() < sinc_prob:
        omega_c = float(
            rng.uniform(np.pi / 3.0, np.pi) if k_size < 13 else rng.uniform(np.pi / 5.0, np.pi)
        )
        kernel = circular_lowpass_kernel(omega_c, k_size, pad_to=0)
    else:
        kernel = random_mixed_kernels(
            kernel_list=kernel_list,
            kernel_prob=kernel_prob,
            kernel_size=k_size,
            sigma_x_range=blur_sigma,
            sigma_y_range=blur_sigma,
            rotation_range=(-math.pi, math.pi),
            betag_range=betag_range,
            betap_range=betap_range,
            noise_range=None,
            rng=rng,
        )
    return _pad_kernel(kernel, kernel_size)


def generate_degradation_kernels(
    config: KernelConfig | None = None,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Sample padded ``(kernel1, kernel2, sinc_kernel)`` for two-order Real-ESRGAN degradation.

    Each returned array has fixed shape ``(config.kernel_size, config.kernel_size)``
    and dtype ``float32`` so batches have static shapes for XLA compilation.

    Args:
        config: Kernel sampling configuration; uses Real-ESRGAN x4plus defaults when ``None``.
        rng: Optional NumPy random generator for deterministic sampling.

    Returns:
        Tuple ``(kernel1, kernel2, sinc_kernel)`` of ``float32`` 2D arrays.
    """
    cfg = KernelConfig() if config is None else config
    gen = _resolve_rng(rng)

    kernel1 = _sample_stage_kernel(
        cfg.kernel_range,
        cfg.kernel_size,
        cfg.kernel_list,
        cfg.kernel_prob,
        cfg.blur_sigma,
        cfg.betag_range,
        cfg.betap_range,
        cfg.sinc_prob,
        gen,
    )
    kernel2 = _sample_stage_kernel(
        cfg.kernel_range,
        cfg.kernel_size,
        cfg.kernel_list2,
        cfg.kernel_prob2,
        cfg.blur_sigma2,
        cfg.betag_range2,
        cfg.betap_range2,
        cfg.sinc_prob2,
        gen,
    )

    if gen.uniform() < cfg.final_sinc_prob:
        k_size = int(cfg.kernel_range[int(gen.integers(0, len(cfg.kernel_range)))])
        omega_c = float(gen.uniform(np.pi / 3.0, np.pi))
        sinc_kernel = circular_lowpass_kernel(omega_c, k_size, pad_to=cfg.kernel_size)
    else:
        sinc_kernel = pulse_kernel(cfg.kernel_size)

    return kernel1, kernel2, sinc_kernel


def gaussian_kernel_1d(kernel_size: int, sigma: float = 0.0) -> jax.Array:
    """Create a normalized 1D Gaussian kernel in JAX matching ``cv2.getGaussianKernel``.

    When ``sigma <= 0``, uses OpenCV's automatic sigma formula
    ``0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8``.
    """
    _validate_odd_kernel_size(kernel_size)
    effective_sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8 if sigma <= 0.0 else float(sigma)
    ax = jnp.arange(kernel_size, dtype=jnp.float32) - (kernel_size - 1) * 0.5
    kernel = jnp.exp(-0.5 * jnp.square(ax / effective_sigma))
    return kernel / jnp.sum(kernel)


def gaussian_kernel_2d(kernel_size: int, sigma: float = 0.0) -> jax.Array:
    """Create a normalized 2D isotropic Gaussian kernel in JAX."""
    g1d = gaussian_kernel_1d(kernel_size, sigma=sigma)
    return jnp.outer(g1d, g1d)
