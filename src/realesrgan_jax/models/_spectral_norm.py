"""Spectral normalization 2D convolution layer for Flax NNX."""

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jaxtyping import Float

from realesrgan_jax.types import ImageNHWC

_DEFAULT_DTYPE = jnp.dtype(jnp.float32)


def _l2_normalize(vec: Array, eps: float) -> Array:
    """Normalize a 1D vector by its L2 norm with an epsilon floor."""
    norm = jnp.linalg.norm(vec)
    return vec / jnp.maximum(norm, jnp.asarray(eps, dtype=vec.dtype))


class SpectralNormConv(nnx.Module):
    """2D convolution with spectral normalization on the kernel weights.

    Power-iteration singular vectors ``u`` and ``v`` are stored explicitly in
    ``nnx.BatchStat`` containers. Setting ``update_stats=False`` skips in-place
    power-iteration updates so inference and evaluation run without mutating state.

    The kernel is stored in NHWC-compatible ``(kH, kW, in_ch, out_ch)`` layout
    and reshaped as ``(out_ch, in_ch * kH * kW)`` in ``(O, I, kH, kW)`` order
    for singular-value estimation, matching PyTorch's ``spectral_norm`` convention.

    Attributes:
        kernel: Unnormalized convolution kernel of shape ``(kH, kW, in_ch, out_ch)``.
        bias: Optional bias vector of shape ``(out_ch,)``.
        u: Left singular vector estimate of shape ``(out_ch,)``.
        v: Right singular vector estimate of shape ``(in_ch * kH * kW,)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kernel_size: tuple[int, int] = (3, 3),
        strides: tuple[int, int] = (1, 1),
        padding: tuple[tuple[int, int], tuple[int, int]] = ((1, 1), (1, 1)),
        *,
        use_bias: bool = True,
        n_power_iterations: int = 1,
        eps: float = 1e-12,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        if n_power_iterations < 1:
            raise ValueError(f"n_power_iterations must be >= 1, got {n_power_iterations}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self.in_features = in_features
        self.out_features = out_features
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.use_bias = use_bias
        self.n_power_iterations = n_power_iterations
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype

        kh, kw = kernel_size
        kernel_init = jax.nn.initializers.lecun_normal()
        kernel = kernel_init(rngs.params(), (kh, kw, in_features, out_features), param_dtype)
        self.kernel = nnx.Param(kernel)
        self.bias: nnx.Param[Array] | None = (
            nnx.Param(jnp.zeros((out_features,), dtype=param_dtype)) if use_bias else None
        )

        # Initialize u and v aligned with the initial kernel via one power iteration.
        weight_mat = jnp.transpose(kernel, (3, 2, 0, 1)).reshape(out_features, -1)
        weight_mat_f32 = weight_mat.astype(jnp.float32)
        u_init = _l2_normalize(
            jax.random.normal(rngs.params(), (out_features,), dtype=jnp.float32),
            eps,
        )
        v_init = _l2_normalize(weight_mat_f32.T @ u_init, eps)
        u_init = _l2_normalize(weight_mat_f32 @ v_init, eps)

        self.u = nnx.BatchStat(u_init)
        self.v = nnx.BatchStat(v_init)

    def normalized_kernel(self, *, update_stats: bool = True) -> Float[Array, "kh kw in_ch out_ch"]:
        """Compute the spectrally normalized convolution kernel.

        Args:
            update_stats: When ``True``, runs power iteration and updates ``self.u``
                and ``self.v`` in place. When ``False``, reuses the stored singular
                vectors without mutating module state.

        Returns:
            Spectrally normalized kernel cast to ``self.dtype``.
        """
        kernel = self.kernel[...]
        weight_mat = (
            jnp.transpose(kernel, (3, 2, 0, 1))
            .reshape(self.out_features, -1)
            .astype(jnp.float32)
        )
        u = jax.lax.stop_gradient(self.u[...].astype(jnp.float32))
        v = jax.lax.stop_gradient(self.v[...].astype(jnp.float32))

        if update_stats:
            w_sg = jax.lax.stop_gradient(weight_mat)
            for _ in range(self.n_power_iterations):
                v = _l2_normalize(w_sg.T @ u, self.eps)
                u = _l2_normalize(w_sg @ v, self.eps)
            self.u[...] = u.astype(self.u[...].dtype)
            self.v[...] = v.astype(self.v[...].dtype)

        sigma = jnp.dot(u, weight_mat @ v)
        denom = jnp.maximum(sigma, jnp.asarray(self.eps, dtype=jnp.float32))
        w_sn = kernel.astype(jnp.float32) / denom
        return w_sn.astype(self.dtype)

    def __call__(self, x: ImageNHWC, *, update_stats: bool = True) -> ImageNHWC:
        """Apply spectrally normalized 2D convolution to an NHWC tensor.

        Args:
            x: Input feature map of shape ``(B, H, W, in_features)``.
            update_stats: Whether to update power-iteration statistics ``u`` and ``v``.

        Returns:
            Output feature map of shape ``(B, H_out, W_out, out_features)``.
        """
        x_cast = jnp.asarray(x, dtype=self.dtype)
        w_sn = self.normalized_kernel(update_stats=update_stats)
        out = jax.lax.conv_general_dilated(
            x_cast,
            w_sn,
            window_strides=self.strides,
            padding=self.padding,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        if self.bias is not None:
            out = out + self.bias[...].astype(self.dtype)
        return out
