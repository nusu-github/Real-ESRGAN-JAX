"""GFPGANv1Clean blind face restoration network implemented with Flax NNX.

Combines a bilinear UNet degradation-removal encoder with a Channel-Split Spatial
Feature Transform (CS-SFT) StyleGAN2 decoder in NHWC layout, matching the
official GFPGAN v1.2, v1.3, and v1.4 clean checkpoints.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from realesrgan_jax.face._stylegan2 import StyleGAN2GeneratorClean, _bilinear_resize_nhwc
from realesrgan_jax.types import ImageNHWC, Precision, PRNGKey

_FLOAT32: jnp.dtype = jnp.dtype(jnp.float32)


@dataclass(frozen=True, slots=True)
class GFPGANConfig:
    """Configuration for :class:`GFPGANv1Clean`.

    Defaults match the official GFPGAN v1.3 and v1.4 clean checkpoints.

    Attributes:
        out_size: Output spatial resolution (must be a power of two in ``[16, 1024]``).
        num_style_feat: Dimensionality of StyleGAN2 style vectors.
        channel_multiplier: Channel multiplier for StyleGAN2 decoder layers.
        num_mlp: Number of linear layers in the StyleGAN2 mapping network.
        input_is_latent: Whether UNet linear output feeds directly as ``w`` latents.
        different_w: Whether to predict a separate latent vector per StyleGAN2 layer.
        narrow: Global channel width multiplier.
        sft_half: If ``True``, apply CS-SFT modulation only to the second half of channels.
        precision: Compute precision for convolutions and linear layers.
    """

    out_size: int = 512
    num_style_feat: int = 512
    channel_multiplier: int = 2
    num_mlp: int = 8
    input_is_latent: bool = True
    different_w: bool = True
    narrow: float = 1.0
    sft_half: bool = True
    precision: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.out_size < 16 or (self.out_size & (self.out_size - 1)) != 0 or self.out_size > 1024:
            raise ValueError(
                f"out_size must be a power of two between 16 and 1024, got {self.out_size}."
            )
        if self.narrow <= 0.0:
            raise ValueError(f"narrow must be positive, got {self.narrow}.")
        if self.channel_multiplier <= 0:
            raise ValueError(
                f"channel_multiplier must be positive, got {self.channel_multiplier}."
            )


class StyleGAN2GeneratorCSFT(StyleGAN2GeneratorClean):
    """StyleGAN2 clean generator with Channel-Split Spatial Feature Transform (CS-SFT)."""

    def __init__(
        self,
        out_size: int = 512,
        *,
        num_style_feat: int = 512,
        num_mlp: int = 8,
        channel_multiplier: int = 2,
        narrow: float = 1.0,
        sft_half: bool = True,
        precision: Precision = Precision.FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        super().__init__(
            out_size,
            num_style_feat=num_style_feat,
            num_mlp=num_mlp,
            channel_multiplier=channel_multiplier,
            narrow=narrow,
            precision=precision,
            rngs=rngs,
        )
        self.sft_half = sft_half

    def __call__(
        self,
        styles: Sequence[Array],
        conditions: Sequence[Array] = (),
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
        """Generate restored face RGB tensors modulated by UNet SFT scale/shift pairs."""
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

            if i < len(conditions):
                scale = conditions[i - 1].astype(out.dtype)
                shift = conditions[i].astype(out.dtype)
                if self.sft_half:
                    half = out.shape[-1] // 2
                    out_same = out[..., :half]
                    out_sft = out[..., half:] * scale + shift
                    out = jnp.concatenate([out_same, out_sft], axis=-1)
                else:
                    out = out * scale + shift

            out = conv2(out, latent[:, i + 1], noise=n2, key=k2)
            skip = to_rgb(out, latent[:, i + 2], skip)
            i += 2

        if return_latents:
            return skip, latent
        return skip, None


class _GFPGANResBlock(nnx.Module):
    """Residual block with bilinear downsampling or upsampling for the GFPGAN UNet."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        mode: Literal["down", "up"] = "down",
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        if mode == "down":
            self.scale_factor = 0.5
        elif mode == "up":
            self.scale_factor = 2.0
        else:
            raise ValueError(f"Unsupported ResBlock mode: {mode!r}. Expected 'down' or 'up'.")

        self.conv1 = nnx.Conv(
            in_channels,
            in_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.skip = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=((0, 0), (0, 0)),
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        out = jax.nn.leaky_relu(self.conv1(x), negative_slope=0.2)
        out = _bilinear_resize_nhwc(out, self.scale_factor)
        out = jax.nn.leaky_relu(self.conv2(out), negative_slope=0.2)
        skip = self.skip(_bilinear_resize_nhwc(x, self.scale_factor))
        return out + skip


class _SFTConditionHead(nnx.Module):
    """Two-convolution head predicting SFT scale or shift feature maps."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv1 = nnx.Conv(
            in_channels,
            in_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        return self.conv2(jax.nn.leaky_relu(self.conv1(x), negative_slope=0.2))


class GFPGANv1Clean(nnx.Module):
    """GFPGANv1Clean blind face restoration model in NHWC layout.

    Expects RGB NHWC face crops normalized to ``[-1, 1]`` with spatial size
    ``config.out_size`` and outputs restored RGB NHWC tensors in ``[-1, 1]``.
    """

    def __init__(self, config: GFPGANConfig | None = None, *, rngs: nnx.Rngs) -> None:
        self.config = config if config is not None else GFPGANConfig()
        cfg = self.config
        dtype = cfg.precision.to_dtype()

        unet_narrow = cfg.narrow * 0.5
        self.unet_channels: dict[int, int] = {
            4: int(512 * unet_narrow),
            8: int(512 * unet_narrow),
            16: int(512 * unet_narrow),
            32: int(512 * unet_narrow),
            64: int(256 * cfg.channel_multiplier * unet_narrow),
            128: int(128 * cfg.channel_multiplier * unet_narrow),
            256: int(64 * cfg.channel_multiplier * unet_narrow),
            512: int(32 * cfg.channel_multiplier * unet_narrow),
            1024: int(16 * cfg.channel_multiplier * unet_narrow),
        }

        self.log_size = int(math.log2(cfg.out_size))
        first_out_size = 2**self.log_size

        self.conv_body_first = nnx.Conv(
            3,
            self.unet_channels[first_out_size],
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=((0, 0), (0, 0)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

        # UNet encoder downsampling path
        down_blocks: list[_GFPGANResBlock] = []
        in_ch = self.unet_channels[first_out_size]
        for exp in range(self.log_size, 2, -1):
            out_ch = self.unet_channels[2 ** (exp - 1)]
            down_blocks.append(_GFPGANResBlock(in_ch, out_ch, mode="down", dtype=dtype, rngs=rngs))
            in_ch = out_ch
        self.conv_body_down = nnx.List(down_blocks)

        c4 = self.unet_channels[4]
        self.final_conv = nnx.Conv(
            in_ch,
            c4,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

        # UNet decoder upsampling path, intermediate RGB heads, and SFT condition heads
        up_blocks: list[_GFPGANResBlock] = []
        to_rgb_heads: list[nnx.Conv] = []
        cond_scales: list[_SFTConditionHead] = []
        cond_shifts: list[_SFTConditionHead] = []
        in_ch = c4
        for exp in range(3, self.log_size + 1):
            out_ch = self.unet_channels[2**exp]
            up_blocks.append(_GFPGANResBlock(in_ch, out_ch, mode="up", dtype=dtype, rngs=rngs))
            to_rgb_heads.append(
                nnx.Conv(
                    out_ch,
                    3,
                    kernel_size=(1, 1),
                    strides=(1, 1),
                    padding=((0, 0), (0, 0)),
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=jnp.float32,
                    rngs=rngs,
                )
            )
            sft_out_ch = out_ch if cfg.sft_half else out_ch * 2
            cond_scales.append(_SFTConditionHead(out_ch, sft_out_ch, dtype=dtype, rngs=rngs))
            cond_shifts.append(_SFTConditionHead(out_ch, sft_out_ch, dtype=dtype, rngs=rngs))
            in_ch = out_ch

        self.conv_body_up = nnx.List(up_blocks)
        self.to_rgb = nnx.List(to_rgb_heads)
        self.condition_scale = nnx.List(cond_scales)
        self.condition_shift = nnx.List(cond_shifts)

        if cfg.different_w:
            linear_out_ch = (self.log_size * 2 - 2) * cfg.num_style_feat
        else:
            linear_out_ch = cfg.num_style_feat
        self.final_linear = nnx.Linear(
            c4 * 4 * 4,
            linear_out_ch,
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

        self.stylegan_decoder = StyleGAN2GeneratorCSFT(
            out_size=cfg.out_size,
            num_style_feat=cfg.num_style_feat,
            num_mlp=cfg.num_mlp,
            channel_multiplier=cfg.channel_multiplier,
            narrow=cfg.narrow,
            sft_half=cfg.sft_half,
            precision=cfg.precision,
            rngs=rngs,
        )

    def __call__(
        self,
        x: ImageNHWC,
        *,
        return_latents: bool = False,
        return_rgb: bool = True,
        randomize_noise: bool = False,
        key: PRNGKey | None = None,
    ) -> tuple[ImageNHWC, list[ImageNHWC]]:
        """Restore aligned NHWC face images in ``[-1, 1]``.

        Args:
            x: Input degraded face batch of shape ``(B, out_size, out_size, 3)`` in ``[-1, 1]``.
            return_latents: Passed to the StyleGAN2 decoder (kept for API parity).
            return_rgb: If ``True``, also return intermediate UNet pyramid RGB predictions.
            randomize_noise: If ``True``, sample fresh per-layer noise using ``key``;
                otherwise use the stored deterministic noise buffers.
            key: Explicit JAX ``PRNGKey`` required when ``randomize_noise=True``.

        Returns:
            Tuple ``(restored_image, out_rgbs)`` where ``restored_image`` has shape
            ``(B, out_size, out_size, 3)`` and ``out_rgbs`` contains multi-scale UNet RGB
            outputs (empty when ``return_rgb=False``).
        """
        dtype = self.config.precision.to_dtype()
        feat = jax.nn.leaky_relu(self.conv_body_first(x.astype(dtype)), negative_slope=0.2)

        unet_skips: list[ImageNHWC] = []
        for down_block in self.conv_body_down:
            feat = down_block(feat)
            unet_skips.insert(0, feat)

        feat = jax.nn.leaky_relu(self.final_conv(feat), negative_slope=0.2)

        # Flatten NHWC (B, 4, 4, C) directly; PyTorch weight loader permutes final_linear
        # columns from (C, 4, 4) to (4, 4, C) so this stays layout-native with exact parity.
        style_code = self.final_linear(feat.reshape(feat.shape[0], -1))
        if self.config.different_w:
            style_code = style_code.reshape(style_code.shape[0], -1, self.config.num_style_feat)

        conditions: list[ImageNHWC] = []
        out_rgbs: list[ImageNHWC] = []
        for idx, up_block in enumerate(self.conv_body_up):
            feat = feat + unet_skips[idx]
            feat = up_block(feat)
            conditions.append(self.condition_scale[idx](feat))
            conditions.append(self.condition_shift[idx](feat))
            if return_rgb:
                out_rgbs.append(self.to_rgb[idx](feat))

        image, _ = self.stylegan_decoder(
            [style_code],
            conditions,
            input_is_latent=self.config.input_is_latent,
            randomize_noise=randomize_noise,
            key=key,
            return_latents=return_latents,
        )
        return image, out_rgbs
