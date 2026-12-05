"""RetinaFace face and 5-point landmark detector implemented with Flax NNX.

Supports both ``"resnet50"`` and ``"mobilenet0.25"`` backbones in NHWC layout,
matching the facexlib pretrained checkpoint architectures.
"""

from dataclasses import dataclass
from math import ceil
from typing import Literal

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array
from jaxtyping import Float

from realesrgan_jax.types import ImageNHWC, Precision

_BGR_MEAN: tuple[float, float, float] = (104.0, 117.0, 123.0)
_FLOAT32: jnp.dtype = jnp.dtype(jnp.float32)


@dataclass(frozen=True, slots=True)
class RetinaFaceConfig:
    """Configuration for :class:`RetinaFace`.

    Attributes:
        backbone: Feature extractor architecture (``"resnet50"`` or ``"mobilenet0.25"``).
        min_sizes: Anchor box sizes (in pixels) for each FPN pyramid level.
        steps: Spatial downsampling strides for each FPN pyramid level.
        variance: Decoding variances ``(center_var, size_var)`` for boxes and landmarks.
        clip: Whether to clip generated prior box coordinates to ``[0, 1]``.
        phase: Forward mode; ``"test"`` applies softmax to logits, ``"train"`` returns raw logits.
        precision: Compute precision for convolutions and normalizations.
    """

    backbone: Literal["resnet50", "mobilenet0.25"] = "resnet50"
    min_sizes: tuple[tuple[int, ...], ...] = ((16, 32), (64, 128), (256, 512))
    steps: tuple[int, ...] = (8, 16, 32)
    variance: tuple[float, float] = (0.1, 0.2)
    clip: bool = False
    phase: Literal["test", "train"] = "test"
    precision: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.backbone not in ("resnet50", "mobilenet0.25"):
            raise ValueError(
                f"Unsupported RetinaFace backbone: {self.backbone!r}. "
                "Expected 'resnet50' or 'mobilenet0.25'."
            )
        if len(self.min_sizes) != len(self.steps):
            raise ValueError(
                f"min_sizes ({len(self.min_sizes)}) and steps ({len(self.steps)}) "
                "must have equal length."
            )
        anchor_counts = {len(sizes) for sizes in self.min_sizes}
        if len(anchor_counts) != 1:
            raise ValueError("All FPN pyramid levels must share the same number of anchors.")
        if self.phase not in ("test", "train"):
            raise ValueError(f"Unsupported phase: {self.phase!r}. Expected 'test' or 'train'.")

    @property
    def in_channel(self) -> int:
        """Base stage channel count for the configured backbone."""
        return 256 if self.backbone == "resnet50" else 32

    @property
    def out_channel(self) -> int:
        """FPN and SSH output channel count for the configured backbone."""
        return 256 if self.backbone == "resnet50" else 64

    @property
    def num_anchors(self) -> int:
        """Number of anchor boxes per spatial location on each pyramid level."""
        return len(self.min_sizes[0])


class _ConvBNAct(nnx.Module):
    """Convolution + BatchNorm + optional (Leaky)ReLU block with explicit symmetric padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        leaky: float = 0.0,
        use_act: bool = True,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.leaky = leaky
        self.use_act = use_act
        self.conv = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.bn = nnx.BatchNorm(
            out_channels,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        out = self.bn(self.conv(x), use_running_average=use_running_average)
        if not self.use_act:
            return out
        if self.leaky == 0.0:
            return jax.nn.relu(out)
        return jax.nn.leaky_relu(out, negative_slope=self.leaky)


class _DepthwiseSeparableConv(nnx.Module):
    """Depthwise 3x3 + pointwise 1x1 separable conv block used in MobileNet0.25."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        *,
        leaky: float = 0.1,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        self.leaky = leaky
        self.dw_conv = nnx.Conv(
            in_channels,
            in_channels,
            kernel_size=(3, 3),
            strides=(stride, stride),
            padding=((1, 1), (1, 1)),
            feature_group_count=in_channels,
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.dw_bn = nnx.BatchNorm(
            in_channels,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.pw_conv = nnx.Conv(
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
        self.pw_bn = nnx.BatchNorm(
            out_channels,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        out = self.dw_bn(self.dw_conv(x), use_running_average=use_running_average)
        out = jax.nn.leaky_relu(out, negative_slope=self.leaky)
        out = self.pw_bn(self.pw_conv(out), use_running_average=use_running_average)
        return jax.nn.leaky_relu(out, negative_slope=self.leaky)


class _MobileNetV1Backbone(nnx.Module):
    """Three-stage MobileNet0.25 backbone returning strides 8, 16, and 32 feature maps."""

    def __init__(self, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        self.stage1 = nnx.List(
            [
                _ConvBNAct(
                    3, 8, kernel_size=3, stride=2, padding=1, leaky=0.1, dtype=dtype, rngs=rngs
                ),
                _DepthwiseSeparableConv(8, 16, stride=1, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(16, 32, stride=2, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(32, 32, stride=1, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(32, 64, stride=2, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(64, 64, stride=1, dtype=dtype, rngs=rngs),
            ]
        )
        self.stage2 = nnx.List(
            [
                _DepthwiseSeparableConv(64, 128, stride=2, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(128, 128, stride=1, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(128, 128, stride=1, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(128, 128, stride=1, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(128, 128, stride=1, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(128, 128, stride=1, dtype=dtype, rngs=rngs),
            ]
        )
        self.stage3 = nnx.List(
            [
                _DepthwiseSeparableConv(128, 256, stride=2, dtype=dtype, rngs=rngs),
                _DepthwiseSeparableConv(256, 256, stride=1, dtype=dtype, rngs=rngs),
            ]
        )

    def __call__(self, x: Array, *, use_running_average: bool = True) -> tuple[Array, Array, Array]:
        h = x
        for layer in self.stage1:
            h = layer(h, use_running_average=use_running_average)
        f1 = h
        for layer in self.stage2:
            h = layer(h, use_running_average=use_running_average)
        f2 = h
        for layer in self.stage3:
            h = layer(h, use_running_average=use_running_average)
        f3 = h
        return f1, f2, f3


class _Bottleneck(nnx.Module):
    """Torchvision ResNet-50 v1.5 bottleneck block (stride on the 3x3 convolution)."""

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        *,
        has_downsample: bool = False,
        dtype: jnp.dtype = _FLOAT32,
        rngs: nnx.Rngs,
    ) -> None:
        outplanes = planes * self.expansion
        self.conv1 = nnx.Conv(
            inplanes,
            planes,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=((0, 0), (0, 0)),
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.bn1 = nnx.BatchNorm(
            planes,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            planes,
            planes,
            kernel_size=(3, 3),
            strides=(stride, stride),
            padding=((1, 1), (1, 1)),
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.bn2 = nnx.BatchNorm(
            planes,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.conv3 = nnx.Conv(
            planes,
            outplanes,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=((0, 0), (0, 0)),
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.bn3 = nnx.BatchNorm(
            outplanes,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        if has_downsample:
            self.downsample_conv: nnx.Conv | None = nnx.Conv(
                inplanes,
                outplanes,
                kernel_size=(1, 1),
                strides=(stride, stride),
                padding=((0, 0), (0, 0)),
                use_bias=False,
                dtype=dtype,
                param_dtype=jnp.float32,
                rngs=rngs,
            )
            self.downsample_bn: nnx.BatchNorm | None = nnx.BatchNorm(
                outplanes,
                use_running_average=True,
                momentum=0.9,
                epsilon=1e-5,
                dtype=dtype,
                param_dtype=jnp.float32,
                rngs=rngs,
            )
        else:
            self.downsample_conv = None
            self.downsample_bn = None

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        identity = x
        out = jax.nn.relu(self.bn1(self.conv1(x), use_running_average=use_running_average))
        out = jax.nn.relu(self.bn2(self.conv2(out), use_running_average=use_running_average))
        out = self.bn3(self.conv3(out), use_running_average=use_running_average)

        if self.downsample_conv is not None and self.downsample_bn is not None:
            identity = self.downsample_bn(
                self.downsample_conv(x), use_running_average=use_running_average
            )
        return jax.nn.relu(out + identity)


class _ResNet50Backbone(nnx.Module):
    """ResNet-50 backbone returning layer2, layer3, and layer4 feature maps (strides 8, 16, 32)."""

    def __init__(self, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        self.conv1 = nnx.Conv(
            3,
            64,
            kernel_size=(7, 7),
            strides=(2, 2),
            padding=((3, 3), (3, 3)),
            use_bias=False,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.bn1 = nnx.BatchNorm(
            64,
            use_running_average=True,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.layer1 = self._make_layer(64, 64, blocks=3, stride=1, dtype=dtype, rngs=rngs)
        self.layer2 = self._make_layer(256, 128, blocks=4, stride=2, dtype=dtype, rngs=rngs)
        self.layer3 = self._make_layer(512, 256, blocks=6, stride=2, dtype=dtype, rngs=rngs)
        self.layer4 = self._make_layer(1024, 512, blocks=3, stride=2, dtype=dtype, rngs=rngs)

    @staticmethod
    def _make_layer(
        inplanes: int,
        planes: int,
        *,
        blocks: int,
        stride: int,
        dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ) -> nnx.List[_Bottleneck]:
        outplanes = planes * _Bottleneck.expansion
        has_downsample = stride != 1 or inplanes != outplanes
        layers: list[_Bottleneck] = [
            _Bottleneck(
                inplanes,
                planes,
                stride=stride,
                has_downsample=has_downsample,
                dtype=dtype,
                rngs=rngs,
            )
        ]
        for _ in range(1, blocks):
            layers.append(
                _Bottleneck(
                    outplanes,
                    planes,
                    stride=1,
                    has_downsample=False,
                    dtype=dtype,
                    rngs=rngs,
                )
            )
        return nnx.List(layers)

    def __call__(self, x: Array, *, use_running_average: bool = True) -> tuple[Array, Array, Array]:
        h = jax.nn.relu(self.bn1(self.conv1(x), use_running_average=use_running_average))
        h = jax.lax.reduce_window(
            h,
            init_value=jnp.asarray(-jnp.inf, dtype=h.dtype),
            computation=jax.lax.max,
            window_dimensions=(1, 3, 3, 1),
            window_strides=(1, 2, 2, 1),
            padding=((0, 0), (1, 1), (1, 1), (0, 0)),
        )
        for block in self.layer1:
            h = block(h, use_running_average=use_running_average)
        for block in self.layer2:
            h = block(h, use_running_average=use_running_average)
        f2 = h
        for block in self.layer3:
            h = block(h, use_running_average=use_running_average)
        f3 = h
        for block in self.layer4:
            h = block(h, use_running_average=use_running_average)
        f4 = h
        return f2, f3, f4


class _FPN(nnx.Module):
    """Feature Pyramid Network merging three multi-scale feature maps via nearest upsampling."""

    def __init__(
        self,
        in_channels_list: tuple[int, int, int],
        out_channels: int,
        *,
        dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ) -> None:
        leaky = 0.1 if out_channels <= 64 else 0.0
        self.output1 = _ConvBNAct(
            in_channels_list[0],
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            leaky=leaky,
            dtype=dtype,
            rngs=rngs,
        )
        self.output2 = _ConvBNAct(
            in_channels_list[1],
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            leaky=leaky,
            dtype=dtype,
            rngs=rngs,
        )
        self.output3 = _ConvBNAct(
            in_channels_list[2],
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            leaky=leaky,
            dtype=dtype,
            rngs=rngs,
        )
        self.merge1 = _ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            leaky=leaky,
            dtype=dtype,
            rngs=rngs,
        )
        self.merge2 = _ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            leaky=leaky,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        inputs: tuple[Array, Array, Array],
        *,
        use_running_average: bool = True,
    ) -> tuple[Array, Array, Array]:
        out1 = self.output1(inputs[0], use_running_average=use_running_average)
        out2 = self.output2(inputs[1], use_running_average=use_running_average)
        out3 = self.output3(inputs[2], use_running_average=use_running_average)

        up3 = jax.image.resize(out3, out2.shape, method="nearest")
        out2 = self.merge2(out2 + up3, use_running_average=use_running_average)

        up2 = jax.image.resize(out2, out1.shape, method="nearest")
        out1 = self.merge1(out1 + up2, use_running_average=use_running_average)
        return out1, out2, out3


class _SSH(nnx.Module):
    """Single Stage Headless (SSH) context module combining 3x3, 5x5, and 7x7 receptive fields."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ) -> None:
        if out_channels % 4 != 0:
            raise ValueError(f"SSH out_channels must be divisible by 4, got {out_channels}.")
        leaky = 0.1 if out_channels <= 64 else 0.0
        self.conv3X3 = _ConvBNAct(
            in_channels,
            out_channels // 2,
            kernel_size=3,
            stride=1,
            padding=1,
            use_act=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv5X5_1 = _ConvBNAct(
            in_channels,
            out_channels // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            leaky=leaky,
            use_act=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv5X5_2 = _ConvBNAct(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            use_act=False,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv7X7_2 = _ConvBNAct(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            leaky=leaky,
            use_act=True,
            dtype=dtype,
            rngs=rngs,
        )
        self.conv7x7_3 = _ConvBNAct(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            use_act=False,
            dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, x: Array, *, use_running_average: bool = True) -> Array:
        c3 = self.conv3X3(x, use_running_average=use_running_average)
        c5_1 = self.conv5X5_1(x, use_running_average=use_running_average)
        c5 = self.conv5X5_2(c5_1, use_running_average=use_running_average)
        c7_2 = self.conv7X7_2(c5_1, use_running_average=use_running_average)
        c7 = self.conv7x7_3(c7_2, use_running_average=use_running_average)
        return jax.nn.relu(jnp.concatenate([c3, c5, c7], axis=-1))


class _DetectionHead(nnx.Module):
    """1x1 convolution head predicting per-anchor outputs in flattened ``(B, N, D)`` order."""

    def __init__(
        self,
        in_channels: int,
        num_anchors: int,
        out_dim: int,
        *,
        dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ) -> None:
        self.out_dim = out_dim
        self.conv1x1 = nnx.Conv(
            in_channels,
            num_anchors * out_dim,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=((0, 0), (0, 0)),
            use_bias=True,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def __call__(self, x: Array) -> Array:
        out = self.conv1x1(x)
        return out.reshape(out.shape[0], -1, self.out_dim)


class RetinaFace(nnx.Module):
    """RetinaFace face and 5-point facial landmark detector in NHWC layout.

    Expects NHWC float inputs preprocessed in BGR channel order with the dataset
    mean ``(104.0, 117.0, 123.0)`` subtracted (matching the facexlib checkpoints).
    Use :func:`detect_faces` for end-to-end detection from RGB uint8 images.
    """

    def __init__(self, config: RetinaFaceConfig | None = None, *, rngs: nnx.Rngs) -> None:
        self.config = config if config is not None else RetinaFaceConfig()
        dtype = self.config.precision.to_dtype()

        if self.config.backbone == "mobilenet0.25":
            self.body: _MobileNetV1Backbone | _ResNet50Backbone = _MobileNetV1Backbone(
                dtype=dtype, rngs=rngs
            )
        else:
            self.body = _ResNet50Backbone(dtype=dtype, rngs=rngs)

        in_ch = self.config.in_channel
        in_channels_list = (in_ch * 2, in_ch * 4, in_ch * 8)
        out_ch = self.config.out_channel
        num_anchors = self.config.num_anchors

        self.fpn = _FPN(in_channels_list, out_ch, dtype=dtype, rngs=rngs)
        self.ssh1 = _SSH(out_ch, out_ch, dtype=dtype, rngs=rngs)
        self.ssh2 = _SSH(out_ch, out_ch, dtype=dtype, rngs=rngs)
        self.ssh3 = _SSH(out_ch, out_ch, dtype=dtype, rngs=rngs)

        self.class_head = nnx.List(
            [_DetectionHead(out_ch, num_anchors, 2, dtype=dtype, rngs=rngs) for _ in range(3)]
        )
        self.bbox_head = nnx.List(
            [_DetectionHead(out_ch, num_anchors, 4, dtype=dtype, rngs=rngs) for _ in range(3)]
        )
        self.landmark_head = nnx.List(
            [_DetectionHead(out_ch, num_anchors, 10, dtype=dtype, rngs=rngs) for _ in range(3)]
        )

    def __call__(
        self,
        x: ImageNHWC,
        *,
        use_running_average: bool = True,
    ) -> tuple[
        Float[Array, "batch priors 4"],
        Float[Array, "batch priors 2"],
        Float[Array, "batch priors 10"],
    ]:
        """Run forward detection pass.

        Args:
            x: Preprocessed BGR NHWC input batch with shape ``(B, H, W, 3)``.
            use_running_average: Whether BatchNorm layers use stored running statistics.

        Returns:
            Tuple ``(bbox_regressions, classifications, landmark_regressions)``.
            When ``config.phase == "test"``, ``classifications`` are softmax probabilities.
        """
        backbone_feats = self.body(x, use_running_average=use_running_average)
        fpn_feats = self.fpn(backbone_feats, use_running_average=use_running_average)

        features = (
            self.ssh1(fpn_feats[0], use_running_average=use_running_average),
            self.ssh2(fpn_feats[1], use_running_average=use_running_average),
            self.ssh3(fpn_feats[2], use_running_average=use_running_average),
        )

        bbox_regressions = jnp.concatenate(
            [head(feat) for head, feat in zip(self.bbox_head, features, strict=True)], axis=1
        )
        classifications = jnp.concatenate(
            [head(feat) for head, feat in zip(self.class_head, features, strict=True)], axis=1
        )
        landmark_regressions = jnp.concatenate(
            [head(feat) for head, feat in zip(self.landmark_head, features, strict=True)], axis=1
        )

        if self.config.phase == "test":
            classifications = jax.nn.softmax(classifications, axis=-1)
        return bbox_regressions, classifications, landmark_regressions


class PriorBox:
    """Anchor prior generator matching RetinaFace's multi-scale pyramid layout."""

    def __init__(
        self,
        config: RetinaFaceConfig,
        image_size: tuple[int, int],
    ) -> None:
        self.min_sizes = config.min_sizes
        self.steps = config.steps
        self.clip = config.clip
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.feature_maps = [
            (ceil(self.image_size[0] / step), ceil(self.image_size[1] / step))
            for step in self.steps
        ]

    def generate(self) -> np.ndarray:
        """Generate normalized prior boxes ``[cx, cy, w, h]`` of shape ``(N, 4)``."""
        img_h, img_w = self.image_size
        level_anchors: list[np.ndarray] = []
        for step, min_sizes, (fh, fw) in zip(
            self.steps, self.min_sizes, self.feature_maps, strict=True
        ):
            ii, jj = np.meshgrid(
                np.arange(fh, dtype=np.float32),
                np.arange(fw, dtype=np.float32),
                indexing="ij",
            )
            cx = (jj + 0.5) * step / img_w
            cy = (ii + 0.5) * step / img_h

            per_anchor = []
            for min_size in min_sizes:
                s_kx = np.full((fh, fw), min_size / img_w, dtype=np.float32)
                s_ky = np.full((fh, fw), min_size / img_h, dtype=np.float32)
                per_anchor.append(np.stack([cx, cy, s_kx, s_ky], axis=-1))
            # (fh, fw, num_anchors, 4) -> (fh * fw * num_anchors, 4)
            level = np.stack(per_anchor, axis=2).reshape(-1, 4)
            level_anchors.append(level)

        priors = np.concatenate(level_anchors, axis=0).astype(np.float32, copy=False)
        if self.clip:
            np.clip(priors, 0.0, 1.0, out=priors)
        return priors


def decode_boxes(
    loc: np.ndarray,
    priors: np.ndarray,
    variances: tuple[float, float] = (0.1, 0.2),
) -> np.ndarray:
    """Decode normalized ``[x1, y1, x2, y2]`` bounding boxes from regression offsets."""
    cxcy = priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:]
    wh = priors[:, 2:] * np.exp(loc[:, 2:] * variances[1])
    x1y1 = cxcy - wh * 0.5
    x2y2 = x1y1 + wh
    return np.concatenate([x1y1, x2y2], axis=1).astype(np.float32, copy=False)


def decode_landmarks(
    landm: np.ndarray,
    priors: np.ndarray,
    variances: tuple[float, float] = (0.1, 0.2),
) -> np.ndarray:
    """Decode normalized 5-point facial landmarks ``(N, 10)`` from regression offsets."""
    priors_xy = priors[:, None, :2]
    priors_wh = priors[:, None, 2:]
    offsets = landm.reshape(-1, 5, 2)
    decoded = priors_xy + offsets * variances[0] * priors_wh
    return decoded.reshape(-1, 10).astype(np.float32, copy=False)


def nms_boxes(dets: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Apply greedy Non-Maximum Suppression to ``(N, 5)`` boxes ``[x1, y1, x2, y2, score]``.

    Args:
        dets: Array of shape ``(N, 5)`` containing corner coordinates and confidence scores.
        iou_threshold: Boxes with IoU strictly greater than this threshold are suppressed.

    Returns:
        1D int64 array of kept indices into ``dets`` ordered by descending confidence.
    """
    if dets.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def detect_faces(
    model: RetinaFace,
    image: np.ndarray,
    *,
    conf_threshold: float = 0.8,
    nms_threshold: float = 0.4,
    use_origin_size: bool = True,
    target_size: int = 1600,
    max_size: int = 2150,
    input_format: Literal["rgb", "bgr"] = "rgb",
) -> np.ndarray:
    """Detect faces and 5-point landmarks in a single image.

    Args:
        model: Initialized :class:`RetinaFace` module.
        image: Input HWC image array in ``[0, 255]`` (uint8 or float32).
        conf_threshold: Minimum face confidence score to retain.
        nms_threshold: IoU threshold for non-maximum suppression.
        use_origin_size: If ``True``, run detection at the original image resolution.
        target_size: Target shorter edge when ``use_origin_size=False``.
        max_size: Maximum longer edge when ``use_origin_size=False``.
        input_format: Channel order of ``image`` (``"rgb"`` by default, or ``"bgr"``).

    Returns:
        Float32 array of shape ``(N, 15)`` where each row is
        ``[x1, y1, x2, y2, score, l0x, l0y, l1x, l1y, l2x, l2y, l3x, l3y, l4x, l4y]``
        in the original image's pixel coordinate system.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HWC 3-channel image, got shape {image.shape}.")

    img = image.astype(np.float32, copy=False)
    if input_format == "rgb":
        img = img[..., ::-1]
    elif input_format != "bgr":
        raise ValueError(f"Unsupported input_format: {input_format!r}. Expected 'rgb' or 'bgr'.")

    if use_origin_size:
        resize = 1.0
    else:
        im_min = float(min(img.shape[0], img.shape[1]))
        im_max = float(max(img.shape[0], img.shape[1]))
        resize = float(target_size) / im_min
        if round(resize * im_max) > max_size:
            resize = float(max_size) / im_max
        if resize != 1.0:
            img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)

    height, width = img.shape[0], img.shape[1]
    img_centered = img - np.asarray(_BGR_MEAN, dtype=np.float32)
    batch = jnp.asarray(img_centered[None, ...], dtype=model.config.precision.to_dtype())

    loc_j, conf_j, landm_j = model(batch, use_running_average=True)
    loc = np.asarray(loc_j[0], dtype=np.float32)
    conf = np.asarray(conf_j[0], dtype=np.float32)
    landm = np.asarray(landm_j[0], dtype=np.float32)

    if model.config.phase == "train":
        shifted = conf - np.max(conf, axis=-1, keepdims=True)
        exp_c = np.exp(shifted)
        conf = exp_c / np.sum(exp_c, axis=-1, keepdims=True)

    priors = PriorBox(model.config, image_size=(height, width)).generate()
    scale_box = np.array([width, height, width, height], dtype=np.float32) / resize
    scale_landm = np.array([width, height] * 5, dtype=np.float32) / resize

    boxes = decode_boxes(loc, priors, model.config.variance) * scale_box
    landmarks = decode_landmarks(landm, priors, model.config.variance) * scale_landm
    scores = conf[:, 1]

    inds = np.where(scores > conf_threshold)[0]
    if inds.size == 0:
        return np.zeros((0, 15), dtype=np.float32)

    boxes = boxes[inds]
    landmarks = landmarks[inds]
    scores = scores[inds]

    order = scores.argsort()[::-1]
    boxes = boxes[order]
    landmarks = landmarks[order]
    scores = scores[order]

    dets = np.concatenate([boxes, scores[:, None]], axis=1).astype(np.float32, copy=False)
    keep = nms_boxes(dets, nms_threshold)
    return np.concatenate([dets[keep], landmarks[keep]], axis=1).astype(np.float32, copy=False)
