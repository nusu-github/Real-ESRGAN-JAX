"""Clean StyleGAN2 generator components implemented with pure Flax NNX and JAX ops.

Uses NHWC tensor layout throughout and standard JAX bilinear resizing and
grouped/vmapped convolutions without custom CUDA extensions.
"""

import math
from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jaxtyping import Float

from realesrgan_jax.types import ImageNHWC, Precision, PRNGKey

_SQRT2: float = math.sqrt(2.0)
_FLOAT32: jnp.dtype = jnp.dtype(jnp.float32)


class _NoiseBuffer(nnx.Variable[Array]):
    """Non-trainable StyleGAN2 noise buffer tracked in ``nnx.state``."""


def _stylegan_channel_map(channel_multiplier: int, narrow: float) -> dict[int, int]:
    """Compute per-resolution channel widths for StyleGAN2GeneratorClean."""
    return {
        4: int(512 * narrow),
        8: int(512 * narrow),
        16: int(512 * narrow),
        32: int(512 * narrow),
        64: int(256 * channel_multiplier * narrow),
        128: int(128 * channel_multiplier * narrow),
        256: int(64 * channel_multiplier * narrow),
        512: int(32 * channel_multiplier * narrow),
        1024: int(16 * channel_multiplier * narrow),
    }


def _bilinear_resize_nhwc(x: Array, scale_factor: float) -> Array:
    """Bilinearly resize an NHWC tensor matching PyTorch ``align_corners=False``.

    Uses exact fast paths for ``scale_factor == 0.5`` (even spatial dims) and
    ``scale_factor == 2.0`` (separable 2-tap ``0.75 / 0.25`` edge-padded linear
    interpolation), falling back to :func:`jax.image.resize` otherwise.
    """
    b, h, w, c = x.shape
    if scale_factor == 0.5 and h >= 2 and w >= 2 and h % 2 == 0 and w % 2 == 0:
        return jnp.mean(x.reshape(b, h // 2, 2, w // 2, 2, c), axis=(2, 4))

    if scale_factor == 2.0 and h >= 1 and w >= 1:
        w_near = jnp.asarray(0.75, dtype=x.dtype)
        w_far = jnp.asarray(0.25, dtype=x.dtype)

        x_pad_h = jnp.pad(x, ((0, 0), (1, 1), (0, 0), (0, 0)), mode="edge")
        x_near_h = w_near * x
        even_h = x_near_h + w_far * x_pad_h[:, :-2, :, :]
        odd_h = x_near_h + w_far * x_pad_h[:, 2:, :, :]
        y = jnp.stack((even_h, odd_h), axis=2).reshape(b, h * 2, w, c)

        y_pad_w = jnp.pad(y, ((0, 0), (0, 0), (1, 1), (0, 0)), mode="edge")
        y_near_w = w_near * y
        even_w = y_near_w + w_far * y_pad_w[:, :, :-2, :]
        odd_w = y_near_w + w_far * y_pad_w[:, :, 2:, :]
        return jnp.stack((even_w, odd_w), axis=3).reshape(b, h * 2, w * 2, c)

    new_h = round(h * scale_factor)
    new_w = round(w * scale_factor)
    return jax.image.resize(x, (b, new_h, new_w, c), method="bilinear", antialias=False)


class NormStyleCode(nnx.Module):
    """Pixel-norm style code normalization along the channel axis."""

    def __call__(self, x: Float[Array, "batch channels"]) -> Float[Array, "batch channels"]:
        return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-8)


class EqualLinear(nnx.Module):
    """StyleGAN2 equalized learning-rate linear layer.

    Applies runtime He-scaling ``(1 / sqrt(in_channels)) * lr_mul`` to weights and
    ``lr_mul`` to biases, with optional fused LeakyReLU activation (slope 0.2, gain sqrt(2)).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_bias: bool = True,
        bias_init_val: float = 0.0,
        lr_mul: float = 1.0,
        activation: Literal["fused_lrelu"] | None = None,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        if activation not in ("fused_lrelu", None):
            raise ValueError(
                f"Unsupported EqualLinear activation: {activation!r}. "
                "Expected 'fused_lrelu' or None."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lr_mul = lr_mul
        self.activation = activation
        self.scale = (1.0 / math.sqrt(in_channels)) * lr_mul
        self.dtype = dtype

        self.weight = nnx.Param(
            jax.random.normal(rngs.params(), (in_channels, out_channels), dtype=jnp.float32)
            / lr_mul
        )
        if use_bias:
            self.bias: nnx.Param[Array] | None = nnx.Param(
                jnp.full((out_channels,), bias_init_val, dtype=jnp.float32)
            )
        else:
            self.bias = None

    def __call__(self, x: Array) -> Array:
        w = (self.weight[...] * self.scale).astype(self.dtype)
        out = jnp.matmul(x.astype(self.dtype), w)
        if self.bias is not None:
            out = out + (self.bias[...] * self.lr_mul).astype(self.dtype)
        if self.activation == "fused_lrelu":
            out = jax.nn.leaky_relu(out, negative_slope=0.2) * _SQRT2
        return out


class ModulatedConv2d(nnx.Module):
    """StyleGAN2 weight-modulated and demodulated 2D convolution in NHWC layout.

    Matches ``stylegan2_clean_arch.ModulatedConv2d`` (no runtime equalized weight
    scaling; plain linear modulation with bias initialized to 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_style_feat: int,
        *,
        demodulate: bool = True,
        sample_mode: Literal["upsample", "downsample"] | None = None,
        eps: float = 1e-8,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        if sample_mode not in ("upsample", "downsample", None):
            raise ValueError(
                f"Unsupported sample_mode: {sample_mode!r}. "
                "Expected 'upsample', 'downsample', or None."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.sample_mode = sample_mode
        self.eps = eps
        self.padding = kernel_size // 2
        self.dtype = dtype

        self.modulation = nnx.Linear(
            num_style_feat,
            in_channels,
            use_bias=True,
            bias_init=nnx.initializers.ones,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        init_scale = 1.0 / math.sqrt(in_channels * kernel_size * kernel_size)
        self.weight = nnx.Param(
            jax.random.normal(
                rngs.params(),
                (kernel_size, kernel_size, in_channels, out_channels),
                dtype=jnp.float32,
            )
            * init_scale
        )

    def __call__(
        self,
        x: ImageNHWC,
        style: Float[Array, "batch style"],
    ) -> ImageNHWC:
        """Apply style modulation, optional demodulation, optional resize, and 2D conv."""
        x_in = x.astype(self.dtype)
        mod = self.modulation(style.astype(self.dtype))  # (B, C_in)
        base_w = self.weight[...].astype(self.dtype)  # (K, K, C_in, C_out)
        weight = base_w[None, ...] * mod[:, None, None, :, None]  # (B, K, K, C_in, C_out)

        if self.demodulate:
            denom = jnp.sum(weight * weight, axis=(1, 2, 3), keepdims=True) + self.eps
            demod = jax.lax.rsqrt(denom)
            weight = weight * demod

        if self.sample_mode == "upsample":
            x_in = _bilinear_resize_nhwc(x_in, 2.0)
        elif self.sample_mode == "downsample":
            x_in = _bilinear_resize_nhwc(x_in, 0.5)

        pad = self.padding

        def _conv_single(xi: Array, wi: Array) -> Array:
            return jax.lax.conv_general_dilated(
                xi[None, ...],
                wi,
                window_strides=(1, 1),
                padding=((pad, pad), (pad, pad)),
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )[0]

        return jax.vmap(_conv_single)(x_in, weight)


class StyledConv(nnx.Module):
    """StyleGAN2 styled convolution block: modulated conv * sqrt(2) + noise + bias + LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_style_feat: int,
        *,
        demodulate: bool = True,
        sample_mode: Literal["upsample", "downsample"] | None = None,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.dtype = dtype
        self.modulated_conv = ModulatedConv2d(
            in_channels,
            out_channels,
            kernel_size,
            num_style_feat,
            demodulate=demodulate,
            sample_mode=sample_mode,
            dtype=dtype,
            rngs=rngs,
        )
        self.weight = nnx.Param(jnp.zeros((1,), dtype=jnp.float32))
        self.bias = nnx.Param(jnp.zeros((1, 1, 1, out_channels), dtype=jnp.float32))

    def __call__(
        self,
        x: ImageNHWC,
        style: Float[Array, "batch style"],
        *,
        noise: Array | None = None,
        key: PRNGKey | None = None,
    ) -> ImageNHWC:
        """Apply modulated conv, noise injection, bias, and LeakyReLU(0.2)."""
        out = self.modulated_conv(x, style) * _SQRT2
        if noise is None:
            if key is not None:
                noise = jax.random.normal(
                    key,
                    (out.shape[0], out.shape[1], out.shape[2], 1),
                    dtype=out.dtype,
                )
            else:
                noise = jnp.zeros(
                    (out.shape[0], out.shape[1], out.shape[2], 1),
                    dtype=out.dtype,
                )
        out = out + self.weight[...].astype(out.dtype) * noise.astype(out.dtype)
        out = out + self.bias[...].astype(out.dtype)
        return jax.nn.leaky_relu(out, negative_slope=0.2)


class ToRGB(nnx.Module):
    """Project StyleGAN2 feature maps to 3-channel RGB and accumulate upsampled skip."""

    def __init__(
        self,
        in_channels: int,
        num_style_feat: int,
        *,
        upsample: bool = True,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.upsample = upsample
        self.dtype = dtype
        self.modulated_conv = ModulatedConv2d(
            in_channels,
            3,
            kernel_size=1,
            num_style_feat=num_style_feat,
            demodulate=False,
            sample_mode=None,
            dtype=dtype,
            rngs=rngs,
        )
        self.bias = nnx.Param(jnp.zeros((1, 1, 1, 3), dtype=jnp.float32))

    def __call__(
        self,
        x: ImageNHWC,
        style: Float[Array, "batch style"],
        skip: ImageNHWC | None = None,
    ) -> ImageNHWC:
        out = self.modulated_conv(x, style) + self.bias[...].astype(self.dtype)
        if skip is not None:
            if self.upsample:
                skip = _bilinear_resize_nhwc(skip, 2.0)
            out = out + skip.astype(out.dtype)
        return out


class ConstantInput(nnx.Module):
    """Learned constant ``(1, size, size, channels)`` tensor broadcast across the batch."""

    def __init__(
        self,
        num_channel: int,
        size: int = 4,
        *,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.dtype = dtype
        self.weight = nnx.Param(
            jax.random.normal(rngs.params(), (1, size, size, num_channel), dtype=jnp.float32)
        )

    def __call__(self, batch_size: int) -> ImageNHWC:
        return jnp.repeat(self.weight[...].astype(self.dtype), batch_size, axis=0)


class StyleGAN2GeneratorClean(nnx.Module):
    """Clean StyleGAN2 generator in NHWC layout using standard JAX primitives.

    Supports deterministic inference using stored noise buffers (``randomize_noise=False``)
    or stochastic noise injection via an explicit JAX ``PRNGKey`` (``randomize_noise=True``).
    """

    def __init__(
        self,
        out_size: int = 512,
        *,
        num_style_feat: int = 512,
        num_mlp: int = 8,
        channel_multiplier: int = 2,
        narrow: float = 1.0,
        precision: Precision = Precision.FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        if out_size < 8 or (out_size & (out_size - 1)) != 0 or out_size > 1024:
            raise ValueError(f"out_size must be a power of two between 8 and 1024, got {out_size}.")
        self.out_size = out_size
        self.num_style_feat = num_style_feat
        self.num_mlp = num_mlp
        self.channel_multiplier = channel_multiplier
        self.narrow = narrow
        self.dtype = precision.to_dtype()

        self.norm_style = NormStyleCode()
        self.style_mlp = nnx.List(
            [
                nnx.Linear(
                    num_style_feat,
                    num_style_feat,
                    use_bias=True,
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    rngs=rngs,
                )
                for _ in range(num_mlp)
            ]
        )

        self.channels = _stylegan_channel_map(channel_multiplier, narrow)
        self.log_size = int(math.log2(out_size))
        self.num_layers = (self.log_size - 2) * 2 + 1
        self.num_latent = self.log_size * 2 - 2

        c4 = self.channels[4]
        self.constant_input = ConstantInput(c4, size=4, dtype=self.dtype, rngs=rngs)
        self.style_conv1 = StyledConv(
            c4,
            c4,
            kernel_size=3,
            num_style_feat=num_style_feat,
            demodulate=True,
            sample_mode=None,
            dtype=self.dtype,
            rngs=rngs,
        )
        self.to_rgb1 = ToRGB(c4, num_style_feat, upsample=False, dtype=self.dtype, rngs=rngs)

        noises: list[_NoiseBuffer] = []
        for layer_idx in range(self.num_layers):
            resolution = 2 ** ((layer_idx + 5) // 2)
            noises.append(
                _NoiseBuffer(
                    jax.random.normal(
                        rngs.params(),
                        (1, resolution, resolution, 1),
                        dtype=jnp.float32,
                    )
                )
            )
        self.noises = nnx.List(noises)

        style_convs: list[StyledConv] = []
        to_rgbs: list[ToRGB] = []
        in_channels = c4
        for exp in range(3, self.log_size + 1):
            out_channels = self.channels[2**exp]
            style_convs.append(
                StyledConv(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    num_style_feat=num_style_feat,
                    demodulate=True,
                    sample_mode="upsample",
                    dtype=self.dtype,
                    rngs=rngs,
                )
            )
            style_convs.append(
                StyledConv(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    num_style_feat=num_style_feat,
                    demodulate=True,
                    sample_mode=None,
                    dtype=self.dtype,
                    rngs=rngs,
                )
            )
            to_rgbs.append(
                ToRGB(
                    out_channels,
                    num_style_feat,
                    upsample=True,
                    dtype=self.dtype,
                    rngs=rngs,
                )
            )
            in_channels = out_channels

        self.style_convs = nnx.List(style_convs)
        self.to_rgbs = nnx.List(to_rgbs)

    def get_latent(self, x: Float[Array, "batch style"]) -> Float[Array, "batch style"]:
        """Map Gaussian style codes ``z`` through the style MLP to ``w``."""
        h = self.norm_style(x.astype(self.dtype))
        for linear in self.style_mlp:
            h = jax.nn.leaky_relu(linear(h), negative_slope=0.2)
        return h

    def _prepare_latents_and_noises(
        self,
        styles: Sequence[Array],
        *,
        input_is_latent: bool,
        noise: Sequence[Array | None] | None,
        randomize_noise: bool,
        key: PRNGKey | None,
        truncation: float,
        truncation_latent: Array | None,
        inject_index: int | None,
    ) -> tuple[Array, list[Array | None], list[PRNGKey | None]]:
        if len(styles) not in (1, 2):
            raise ValueError(f"Expected 1 or 2 style tensors, got {len(styles)}.")

        mapped_styles = list(styles) if input_is_latent else [self.get_latent(s) for s in styles]

        if truncation < 1.0:
            if truncation_latent is None:
                raise ValueError("truncation_latent must be provided when truncation < 1.0.")
            mapped_styles = [
                truncation_latent + truncation * (s - truncation_latent) for s in mapped_styles
            ]

        if len(mapped_styles) == 1:
            s0 = mapped_styles[0]
            latent = jnp.repeat(s0[:, None, :], self.num_latent, axis=1) if s0.ndim < 3 else s0
        else:
            if inject_index is None:
                if key is not None:
                    key, mix_key = jax.random.split(key)
                    inject_idx = int(jax.random.randint(mix_key, (), 1, self.num_latent))
                else:
                    inject_idx = self.num_latent // 2
            else:
                inject_idx = inject_index
            latent1 = jnp.repeat(mapped_styles[0][:, None, :], inject_idx, axis=1)
            latent2 = jnp.repeat(mapped_styles[1][:, None, :], self.num_latent - inject_idx, axis=1)
            latent = jnp.concatenate([latent1, latent2], axis=1)

        noise_keys: list[PRNGKey | None] = [None] * self.num_layers
        if noise is not None:
            if len(noise) != self.num_layers:
                raise ValueError(f"Expected {self.num_layers} noise tensors, got {len(noise)}.")
            noise_list: list[Array | None] = list(noise)
        elif randomize_noise:
            if key is None:
                raise ValueError(
                    "An explicit PRNGKey must be passed when randomize_noise=True and noise=None."
                )
            split_keys = jax.random.split(key, self.num_layers)
            noise_list = [None] * self.num_layers
            noise_keys = [split_keys[idx] for idx in range(self.num_layers)]
        else:
            noise_list = [buf[...].astype(self.dtype) for buf in self.noises]

        return latent, noise_list, noise_keys

    def __call__(
        self,
        styles: Sequence[Array],
        *,
        input_is_latent: bool = False,
        noise: Sequence[Array | None] | None = None,
        randomize_noise: bool = False,
        key: PRNGKey | None = None,
        truncation: float = 1.0,
        truncation_latent: Array | None = None,
        inject_index: int | None = None,
        return_latents: bool = False,
    ) -> tuple[ImageNHWC, Array | None]:
        """Generate NHWC RGB images in ``[-1, 1]`` from style codes or ``w+`` latents."""
        latent, noise_list, noise_keys = self._prepare_latents_and_noises(
            styles,
            input_is_latent=input_is_latent,
            noise=noise,
            randomize_noise=randomize_noise,
            key=key,
            truncation=truncation,
            truncation_latent=truncation_latent,
            inject_index=inject_index,
        )

        out = self.constant_input(latent.shape[0])
        out = self.style_conv1(out, latent[:, 0], noise=noise_list[0], key=noise_keys[0])
        skip = self.to_rgb1(out, latent[:, 1])

        i = 1
        for conv1, conv2, n1, n2, k1, k2, to_rgb in zip(
            self.style_convs[0::2],
            self.style_convs[1::2],
            noise_list[1::2],
            noise_list[2::2],
            noise_keys[1::2],
            noise_keys[2::2],
            self.to_rgbs,
            strict=True,
        ):
            out = conv1(out, latent[:, i], noise=n1, key=k1)
            out = conv2(out, latent[:, i + 1], noise=n2, key=k2)
            skip = to_rgb(out, latent[:, i + 2], skip)
            i += 2

        if return_latents:
            return skip, latent
        return skip, None
