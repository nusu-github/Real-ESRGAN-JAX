"""Pure-JAX Real-ESRGAN degradation primitives, kernels, pipeline, and pair pool.

Canonical import path: ``realesrgan_jax.degradation``.
"""

from realesrgan_jax.degradation._diffjpeg import diff_jpeg, quality_to_factor
from realesrgan_jax.degradation._filter import filter2d, filter2d_separable
from realesrgan_jax.degradation._kernels import (
    KernelConfig,
    KernelType,
    bivariate_gaussian,
    bivariate_generalized_gaussian,
    bivariate_plateau,
    circular_lowpass_kernel,
    gaussian_kernel_1d,
    gaussian_kernel_2d,
    generate_degradation_kernels,
    mesh_grid,
    pulse_kernel,
    random_mixed_kernels,
    sigma_matrix2,
)
from realesrgan_jax.degradation._noise import (
    add_gaussian_noise,
    add_poisson_noise,
    generate_gaussian_noise,
    generate_poisson_noise,
    random_add_gaussian_noise,
    random_add_poisson_noise,
)
from realesrgan_jax.degradation._pipeline import (
    DegradationConfig,
    DegradationOutput,
    paired_random_crop,
    second_order_degrade,
)
from realesrgan_jax.degradation._pool import (
    DegradationPool,
    PoolState,
    init_pool,
    update_pool,
)
from realesrgan_jax.degradation._resize import (
    ResizeMode,
    interpolation_matrix,
    resize_image,
)
from realesrgan_jax.degradation._usm import usm_sharpen

__all__ = [
    "DegradationConfig",
    "DegradationOutput",
    "DegradationPool",
    "KernelConfig",
    "KernelType",
    "PoolState",
    "ResizeMode",
    "add_gaussian_noise",
    "add_poisson_noise",
    "bivariate_gaussian",
    "bivariate_generalized_gaussian",
    "bivariate_plateau",
    "circular_lowpass_kernel",
    "diff_jpeg",
    "filter2d",
    "filter2d_separable",
    "gaussian_kernel_1d",
    "gaussian_kernel_2d",
    "generate_degradation_kernels",
    "generate_gaussian_noise",
    "generate_poisson_noise",
    "init_pool",
    "interpolation_matrix",
    "mesh_grid",
    "paired_random_crop",
    "pulse_kernel",
    "quality_to_factor",
    "random_add_gaussian_noise",
    "random_add_poisson_noise",
    "random_mixed_kernels",
    "resize_image",
    "second_order_degrade",
    "sigma_matrix2",
    "update_pool",
    "usm_sharpen",
]
