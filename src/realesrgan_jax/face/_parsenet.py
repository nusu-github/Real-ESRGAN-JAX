"""ParseNet 19-class face semantic segmentation network implemented with Flax NNX.

Matches the facexlib ``parsing_parsenet.pth`` architecture in NHWC layout.
"""

from dataclasses import dataclass
from math import ceil
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jaxtyping import Float

from realesrgan_jax.types import ImageNHWC, Precision

_FLOAT32: jnp.dtype = jnp.dtype(jnp.float32)


@dataclass(frozen=True, slots=True)
class ParseNetConfig:
    """Configuration for :class:`ParseNet`.

    Defaults match the official ``parsing_parsenet.pth`` checkpoint.

    Attributes:
        in_size: Spatial input size (height and width).
        out_size: Spatial output size (height and width).
        min_feat_size: Bottleneck spatial resolution between encoder and decoder.
        base_ch: Base channel width of the initial convolution.
        parsing_ch: Number of semantic segmentation classes (19 for CelebAMask-HQ).
        res_depth: Number of residual blocks in the bottleneck body.
        relu_type: Activation function type used in residual blocks.
        norm_type: Normalization type used in residual blocks.
        ch_range: Inclusive ``(min_ch, max_ch)`` channel clipping range.
        precision: Compute precision for convolutions and normalizations.
    """

    in_size: int = 512
    out_size: int = 512
    min_feat_size: int = 32
    base_ch: int = 64
    parsing_ch: int = 19
    res_depth: int = 10
    relu_type: Literal["relu", "leakyrelu", "prelu", "selu", "none"] = "leakyrelu"
    norm_type: Literal["bn", "in", "gn", "pixel", "none"] = "bn"
    ch_range: tuple[int, int] = (32, 256)
    precision: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.in_size <= 0 or (self.in_size & (self.in_size - 1)) != 0:
            raise ValueError(f"in_size must be a positive power of two, got {self.in_size}.")
        if self.out_size <= 0 or (self.out_size & (self.out_size - 1)) != 0:
            raise ValueError(f"out_size must be a positive power of two, got {self.out_size}.")
        if self.min_feat_size <= 0 or (self.min_feat_size & (self.min_feat_size - 1)) != 0:
            raise ValueError(
                f"min_feat_size must be a positive power of two, got {self.min_feat_size}."
            )
        if self.ch_range[0] <= 0 or self.ch_range[0] > self.ch_range[1]:
            raise ValueError(f"Invalid ch_range: {self.ch_range!r}.")


class _ParseNormLayer(nnx.Module):
    """Configurable normalization layer matching facexlib ParseNet."""

    def __init__(
        self,
        channels: int,
        norm_type: str = "bn",
        *,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.norm_type = norm_type.lower()
        if self.norm_type == "bn":
            self.norm: nnx.BatchNorm | nnx.GroupNorm | None = nnx.BatchNorm(
                channels,
                use_running_average=True,
                momentum=0.9,
                epsilon=1e-5,
                dtype=dtype,
                param_dtype=jnp.float32,
                rngs=rngs,
            )
        elif self.norm_type == "gn":
            self.norm = nnx.GroupNorm(
                channels,
                num_groups=32,
                epsilon=1e-5,
                dtype=dtype,
                param_dtype=jnp.float32,
                rngs=rngs,
            )
        elif self.norm_type in ("in", "pixel", "none"):
            self.norm = None
        else:
            raise ValueError(f"Unsupported ParseNet norm_type: {norm_type!r}.")

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        if self.norm_type == "bn":
            assert isinstance(self.norm, nnx.BatchNorm)
            return self.norm(x, use_running_average=use_running_average)
        if self.norm_type == "gn":
            assert isinstance(self.norm, nnx.GroupNorm)
            return self.norm(x)
        if self.norm_type == "in":
            mean = jnp.mean(x, axis=(1, 2), keepdims=True)
            var = jnp.var(x, axis=(1, 2), keepdims=True)
            return (x - mean) * jax.lax.rsqrt(var + 1e-5)
        if self.norm_type == "pixel":
            norm = jnp.linalg.norm(x, ord=2, axis=-1, keepdims=True)
            return x / jnp.maximum(norm, 1e-12)
        return x


class _ParseReluLayer(nnx.Module):
    """Configurable activation layer matching facexlib ParseNet."""

    def __init__(
        self,
        channels: int,
        relu_type: str = "relu",
        *,
        dtype: jnp.dtype = _FLOAT32,
    ) -> None:
        self.relu_type = relu_type.lower()
        if self.relu_type == "prelu":
            self.weight: nnx.Param[Array] | None = nnx.Param(
                jnp.full((channels,), 0.25, dtype=jnp.float32)
            )
        elif self.relu_type in ("relu", "leakyrelu", "selu", "none"):
            self.weight = None
        else:
            raise ValueError(f"Unsupported ParseNet relu_type: {relu_type!r}.")
        self._dtype = dtype

    def __call__(self, x: Array) -> Array:
        if self.relu_type == "relu":
            return jax.nn.relu(x)
        if self.relu_type == "leakyrelu":
            return jax.nn.leaky_relu(x, negative_slope=0.2)
        if self.relu_type == "prelu":
            assert self.weight is not None
            slope = self.weight[...].astype(x.dtype)
            return jnp.where(x >= 0, x, x * slope)
        if self.relu_type == "selu":
            return jax.nn.selu(x)
        return x


class _ParseConvLayer(nnx.Module):
    """Optional 2x nearest upsample -> reflection pad -> conv -> norm -> activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        scale: Literal["none", "down", "up"] = "none",
        *,
        norm_type: str = "none",
        relu_type: str = "none",
        use_pad: bool = True,
        bias: bool = True,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.scale = scale
        self.use_pad = use_pad
        self.pad = ceil((kernel_size - 1) / 2)
        use_bias = False if norm_type.lower() == "bn" else bias
        stride = 2 if scale == "down" else 1

        self.conv2d = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding="VALID",
            use_bias=use_bias,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.norm = _ParseNormLayer(out_channels, norm_type=norm_type, dtype=dtype, rngs=rngs)
        self.relu = _ParseReluLayer(out_channels, relu_type=relu_type, dtype=dtype)

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        out = x
        if self.scale == "up":
            b, h, w, c = out.shape
            out = jax.image.resize(out, (b, h * 2, w * 2, c), method="nearest")
        if self.use_pad and self.pad > 0:
            out = jnp.pad(
                out,
                ((0, 0), (self.pad, self.pad), (self.pad, self.pad), (0, 0)),
                mode="reflect",
            )
        out = self.conv2d(out)
        out = self.norm(out, use_running_average=use_running_average)
        return self.relu(out)


class _ParseResidualBlock(nnx.Module):
    """Residual block with optional 2x downsampling or nearest upsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        relu_type: str = "leakyrelu",
        norm_type: str = "bn",
        scale: Literal["none", "down", "up"] = "none",
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        if scale == "none" and in_channels == out_channels:
            self.shortcut_func: _ParseConvLayer | None = None
        else:
            self.shortcut_func = _ParseConvLayer(
                in_channels,
                out_channels,
                kernel_size=3,
                scale=scale,
                norm_type="none",
                relu_type="none",
                use_pad=True,
                bias=True,
                dtype=dtype,
                rngs=rngs,
            )

        scale_conf: dict[
            str, tuple[Literal["none", "down", "up"], Literal["none", "down", "up"]]
        ] = {
            "down": ("none", "down"),
            "up": ("up", "none"),
            "none": ("none", "none"),
        }
        s1, s2 = scale_conf[scale]

        self.conv1 = _ParseConvLayer(
            in_channels,
            out_channels,
            kernel_size=3,
            scale=s1,
            norm_type=norm_type,
            relu_type=relu_type,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv2 = _ParseConvLayer(
            out_channels,
            out_channels,
            kernel_size=3,
            scale=s2,
            norm_type=norm_type,
            relu_type="none",
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        identity = (
            x
            if self.shortcut_func is None
            else self.shortcut_func(x, use_running_average=use_running_average)
        )
        res = self.conv1(x, use_running_average=use_running_average)
        res = self.conv2(res, use_running_average=use_running_average)
        return identity + res


class ParseNet(nnx.Module):
    """Encoder-body-decoder face semantic parsing network in NHWC layout.

    Expects RGB inputs normalized to ``[-1, 1]`` with shape ``(B, in_size, in_size, 3)``
    and returns ``(parsing_logits, reconstructed_image)`` with shapes
    ``(B, out_size, out_size, parsing_ch)`` and ``(B, out_size, out_size, 3)``.
    """

    def __init__(self, config: ParseNetConfig | None = None, *, rngs: nnx.Rngs) -> None:
        self.config = config if config is not None else ParseNetConfig()
        cfg = self.config
        dtype = cfg.precision.to_dtype()

        min_ch, max_ch = cfg.ch_range

        def ch_clip(channels: int) -> int:
            return max(min_ch, min(channels, max_ch))

        min_feat = min(cfg.in_size, cfg.min_feat_size)
        down_steps = int(cfg.in_size // min_feat).bit_length() - 1
        up_steps = int(cfg.out_size // min_feat).bit_length() - 1

        encoder_layers: list[_ParseConvLayer | _ParseResidualBlock] = [
            _ParseConvLayer(
                3,
                cfg.base_ch,
                kernel_size=3,
                scale="none",
                norm_type="none",
                relu_type="none",
                use_pad=True,
                bias=True,
                dtype=dtype,
                rngs=rngs,
            )
        ]
        head_ch = cfg.base_ch
        for _ in range(down_steps):
            cin, cout = ch_clip(head_ch), ch_clip(head_ch * 2)
            encoder_layers.append(
                _ParseResidualBlock(
                    cin,
                    cout,
                    relu_type=cfg.relu_type,
                    norm_type=cfg.norm_type,
                    scale="down",
                    dtype=dtype,
                    rngs=rngs,
                )
            )
            head_ch *= 2
        self.encoder = nnx.List(encoder_layers)

        body_ch = ch_clip(head_ch)
        self.body = nnx.List(
            [
                _ParseResidualBlock(
                    body_ch,
                    body_ch,
                    relu_type=cfg.relu_type,
                    norm_type=cfg.norm_type,
                    scale="none",
                    dtype=dtype,
                    rngs=rngs,
                )
                for _ in range(cfg.res_depth)
            ]
        )

        decoder_layers: list[_ParseResidualBlock] = []
        for _ in range(up_steps):
            cin, cout = ch_clip(head_ch), ch_clip(head_ch // 2)
            decoder_layers.append(
                _ParseResidualBlock(
                    cin,
                    cout,
                    relu_type=cfg.relu_type,
                    norm_type=cfg.norm_type,
                    scale="up",
                    dtype=dtype,
                    rngs=rngs,
                )
            )
            head_ch //= 2
        self.decoder = nnx.List(decoder_layers)

        out_ch = ch_clip(head_ch)
        self.out_img_conv = _ParseConvLayer(
            out_ch,
            3,
            kernel_size=3,
            scale="none",
            norm_type="none",
            relu_type="none",
            use_pad=True,
            bias=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.out_mask_conv = _ParseConvLayer(
            out_ch,
            cfg.parsing_ch,
            kernel_size=3,
            scale="none",
            norm_type="none",
            relu_type="none",
            use_pad=True,
            bias=True,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        x: ImageNHWC,
        *,
        use_running_average: bool = True,
    ) -> tuple[
        Float[Array, "batch height width classes"],
        Float[Array, "batch height width 3"],
    ]:
        """Predict per-pixel semantic parsing logits and auxiliary reconstructed image.

        Args:
            x: RGB NHWC tensor in ``[-1, 1]`` with shape ``(B, H, W, 3)``.
            use_running_average: Whether BatchNorm layers use stored running statistics.

        Returns:
            Tuple ``(out_mask, out_img)`` where ``out_mask`` has shape ``(B, H, W, parsing_ch)``
            and ``out_img`` has shape ``(B, H, W, 3)``.
        """
        feat = x
        for layer in self.encoder:
            feat = layer(feat, use_running_average=use_running_average)

        body_out = feat
        for block in self.body:
            body_out = block(body_out, use_running_average=use_running_average)
        h = feat + body_out

        for block in self.decoder:
            h = block(h, use_running_average=use_running_average)

        out_img = self.out_img_conv(h, use_running_average=use_running_average)
        out_mask = self.out_mask_conv(h, use_running_average=use_running_average)
        return out_mask, out_img
