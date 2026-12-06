"""SRVGGNetCompact compact super-resolution network in Flax NNX."""

from dataclasses import dataclass
from enum import StrEnum

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike

from realesrgan_jax.types import ImageNHWC, Precision, ScaleFactor

_PAD_1 = ((1, 1), (1, 1))
_SRVGG_LRELU_SLOPE = 0.1
_PRELU_DEFAULT_INIT = 0.25
_DEFAULT_DTYPE = jnp.dtype(jnp.float32)


class ActivationType(StrEnum):
    """Supported activation types for :class:`SRVGGNetCompact`."""

    PRELU = "prelu"
    RELU = "relu"
    LEAKY_RELU = "leakyrelu"


def pixel_shuffle(x: ImageNHWC, upscale_factor: int) -> ImageNHWC:
    """Rearrange depth into spatial blocks in NHWC layout with ``(C, r_h, r_w)`` ordering.

    Matches PyTorch's ``nn.PixelShuffle`` channel layout so pretrained weights
    from PyTorch transfer without channel permutation.

    Args:
        x: Input tensor of shape ``(B, H, W, C_out * r**2)``.
        upscale_factor: Spatial upscaling factor ``r`` (positive integer).

    Returns:
        Upsampled tensor of shape ``(B, H * r, W * r, C_out)``.
    """
    if upscale_factor < 1:
        raise ValueError(f"upscale_factor must be >= 1, got {upscale_factor}")
    if upscale_factor == 1:
        return x
    b, h, w, c_in = x.shape
    r2 = upscale_factor * upscale_factor
    if c_in % r2 != 0:
        raise ValueError(f"Channel count ({c_in}) must be divisible by upscale_factor**2 ({r2})")
    c_out = c_in // r2
    # (B, H, W, C_out, r_h, r_w) -> (B, H, r_h, W, r_w, C_out) -> (B, H*r, W*r, C_out)
    # Merge one spatial axis per reshape so explicit SPMD shardings propagate cleanly.
    x_view = x.reshape(b, h, w, c_out, upscale_factor, upscale_factor)
    return (
        jnp.transpose(x_view, (0, 1, 4, 2, 5, 3))
        .reshape(b, h * upscale_factor, w, upscale_factor, c_out)
        .reshape(b, h * upscale_factor, w * upscale_factor, c_out)
    )


class PReLU(nnx.Module):
    """Per-channel Parametric ReLU activation for NHWC tensors."""

    def __init__(
        self,
        num_parameters: int,
        *,
        init: float = _PRELU_DEFAULT_INIT,
        dtype: DTypeLike = _DEFAULT_DTYPE,
        param_dtype: DTypeLike = _DEFAULT_DTYPE,
    ) -> None:
        if num_parameters < 1:
            raise ValueError(f"num_parameters must be >= 1, got {num_parameters}")
        self.dtype = jnp.dtype(dtype)
        self.weight = nnx.Param(jnp.full((num_parameters,), init, dtype=jnp.dtype(param_dtype)))

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        """Apply channel-wise parametric ReLU."""
        x_cast = jnp.asarray(x, dtype=self.dtype)
        slope = self.weight[...].astype(self.dtype)
        zero = jnp.zeros((), dtype=self.dtype)
        return jnp.maximum(x_cast, zero) + jnp.minimum(x_cast, zero) * slope


@dataclass(frozen=True, slots=True)
class SRVGGConfig:
    """Configuration for :class:`SRVGGNetCompact`.

    Attributes:
        num_in_ch: Number of input image channels.
        num_out_ch: Number of output image channels.
        num_feat: Number of intermediate feature channels.
        num_conv: Number of intermediate body convolution layers (excluding
            the first feature conv and the final sub-pixel conv).
        upscale: Super-resolution upscaling factor (1, 2, or 4).
        act_type: Activation function after each body convolution.
        dtype: Computation floating-point precision.
        param_dtype: Parameter storage floating-point precision.
    """

    num_in_ch: int = 3
    num_out_ch: int = 3
    num_feat: int = 64
    num_conv: int = 16
    upscale: ScaleFactor = 4
    act_type: ActivationType = ActivationType.PRELU
    dtype: Precision = Precision.FLOAT32
    param_dtype: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.upscale not in (1, 2, 4):
            raise ValueError(f"upscale must be 1, 2, or 4, got {self.upscale}")
        if self.num_in_ch < 1 or self.num_out_ch < 1:
            raise ValueError("num_in_ch and num_out_ch must be >= 1")
        if self.num_feat < 1:
            raise ValueError("num_feat must be >= 1")
        if self.num_conv < 0:
            raise ValueError("num_conv must be >= 0")


class SRVGGNetCompact(nnx.Module):
    """Compact VGG-style super-resolution network with sub-pixel upsampling.

    All convolutions operate in LR space, followed by a single sub-pixel
    :func:`pixel_shuffle` layer and a global nearest-neighbor residual skip
    connection from the input image.
    """

    def __init__(self, config: SRVGGConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.scale: ScaleFactor = config.upscale
        self.act_type = config.act_type
        dtype = config.dtype.to_dtype()
        param_dtype = config.param_dtype.to_dtype()
        self._dtype = dtype

        conv_kwargs = {
            "kernel_size": (3, 3),
            "strides": (1, 1),
            "padding": _PAD_1,
            "use_bias": True,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "rngs": rngs,
        }
        convs: list[nnx.Conv] = [nnx.Conv(config.num_in_ch, config.num_feat, **conv_kwargs)]
        convs.extend(
            nnx.Conv(config.num_feat, config.num_feat, **conv_kwargs)
            for _ in range(config.num_conv)
        )
        convs.append(
            nnx.Conv(
                config.num_feat,
                config.num_out_ch * config.upscale * config.upscale,
                **conv_kwargs,
            )
        )
        self.convs = nnx.List(convs)

        prelus: list[PReLU] = (
            [
                PReLU(
                    config.num_feat,
                    init=_PRELU_DEFAULT_INIT,
                    dtype=dtype,
                    param_dtype=param_dtype,
                )
                for _ in range(config.num_conv + 1)
            ]
            if config.act_type == ActivationType.PRELU
            else []
        )
        self.prelus = nnx.List(prelus)

    def _activate(self, x: ImageNHWC, idx: int) -> ImageNHWC:
        if self.act_type == ActivationType.PRELU:
            return self.prelus[idx](x)
        if self.act_type == ActivationType.RELU:
            return jax.nn.relu(x)
        return jax.nn.leaky_relu(x, negative_slope=_SRVGG_LRELU_SLOPE)

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        """Super-resolve an NHWC image tensor by ``self.scale``.

        Args:
            x: Input NHWC image tensor of shape ``(B, H, W, num_in_ch)``.

        Returns:
            Super-resolved NHWC image tensor of shape
            ``(B, H * upscale, W * upscale, num_out_ch)``.
        """
        x_cast = jnp.asarray(x, dtype=self._dtype)
        out = x_cast
        num_activations = len(self.convs) - 1
        for i in range(num_activations):
            out = self.convs[i](out)
            out = self._activate(out, i)
        out = self.convs[-1](out)
        out = pixel_shuffle(out, self.scale)

        b, h, w, c = x_cast.shape
        base = jax.image.resize(
            x_cast,
            (b, h * self.scale, w * self.scale, c),
            method="nearest",
        )
        return out + base
