"""VGG19 feature extractor for perceptual loss in Flax NNX."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from realesrgan_jax.types import ImageNHWC, Precision

_PAD_1 = ((1, 1), (1, 1))
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Ordered VGG19 feature layer names matching torchvision.models.vgg19().features indices.
VGG19_LAYER_NAMES: tuple[str, ...] = (
    "conv1_1",
    "relu1_1",
    "conv1_2",
    "relu1_2",
    "pool1",
    "conv2_1",
    "relu2_1",
    "conv2_2",
    "relu2_2",
    "pool2",
    "conv3_1",
    "relu3_1",
    "conv3_2",
    "relu3_2",
    "conv3_3",
    "relu3_3",
    "conv3_4",
    "relu3_4",
    "pool3",
    "conv4_1",
    "relu4_1",
    "conv4_2",
    "relu4_2",
    "conv4_3",
    "relu4_3",
    "conv4_4",
    "relu4_4",
    "pool4",
    "conv5_1",
    "relu5_1",
    "conv5_2",
    "relu5_2",
    "conv5_3",
    "relu5_3",
    "conv5_4",
    "relu5_4",
    "pool5",
)

# Output channels for each VGG19 convolution layer.
_VGG19_CONV_CHANNELS: dict[str, int] = {
    "conv1_1": 64,
    "conv1_2": 64,
    "conv2_1": 128,
    "conv2_2": 128,
    "conv3_1": 256,
    "conv3_2": 256,
    "conv3_3": 256,
    "conv3_4": 256,
    "conv4_1": 512,
    "conv4_2": 512,
    "conv4_3": 512,
    "conv4_4": 512,
    "conv5_1": 512,
    "conv5_2": 512,
    "conv5_3": 512,
    "conv5_4": 512,
}


@dataclass(frozen=True, slots=True)
class VGG19Config:
    """Configuration for :class:`VGG19FeatureExtractor`.

    Attributes:
        layer_names: Layer names whose activations are returned by ``__call__``.
            Defaults to Real-ESRGAN's five pre-activation perceptual layers.
        use_input_norm: Normalize ``[0, 1]`` RGB inputs with ImageNet mean and std.
        range_norm: Map inputs from ``[-1, 1]`` to ``[0, 1]`` before normalization.
        remove_pooling: If ``True``, skip all max-pooling layers.
        pooling_stride: Stride for 2x2 max-pooling layers.
        dtype: Computation floating-point precision.
        param_dtype: Parameter storage floating-point precision.
    """

    layer_names: tuple[str, ...] = (
        "conv1_2",
        "conv2_2",
        "conv3_4",
        "conv4_4",
        "conv5_4",
    )
    use_input_norm: bool = True
    range_norm: bool = False
    remove_pooling: bool = False
    pooling_stride: int = 2
    dtype: Precision = Precision.FLOAT32
    param_dtype: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if not self.layer_names:
            raise ValueError("layer_names must not be empty")
        valid = set(VGG19_LAYER_NAMES)
        invalid = [name for name in self.layer_names if name not in valid]
        if invalid:
            raise ValueError(
                f"Unknown VGG19 layer names: {invalid}. "
                f"Valid names: {VGG19_LAYER_NAMES}"
            )
        if self.pooling_stride < 1:
            raise ValueError(f"pooling_stride must be >= 1, got {self.pooling_stride}")


class VGG19FeatureExtractor(nnx.Module):
    """Truncated VGG19 backbone extracting multi-scale NHWC features for perceptual loss.

    Only layers up to the deepest requested layer in ``config.layer_names`` are
    instantiated and executed.
    """

    def __init__(self, config: VGG19Config, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.layer_names = config.layer_names
        self._layer_set = frozenset(config.layer_names)
        self.use_input_norm = config.use_input_norm
        self.range_norm = config.range_norm
        self.remove_pooling = config.remove_pooling
        self.pooling_stride = config.pooling_stride

        dtype = config.dtype.to_dtype()
        param_dtype = config.param_dtype.to_dtype()
        self._dtype = dtype

        self.max_layer_idx = max(VGG19_LAYER_NAMES.index(name) for name in config.layer_names)
        self.active_layers: tuple[str, ...] = VGG19_LAYER_NAMES[: self.max_layer_idx + 1]

        convs: dict[str, nnx.Conv] = {}
        in_ch = 3
        for name in self.active_layers:
            if name.startswith("conv"):
                out_ch = _VGG19_CONV_CHANNELS[name]
                convs[name] = nnx.Conv(
                    in_ch,
                    out_ch,
                    kernel_size=(3, 3),
                    strides=(1, 1),
                    padding=_PAD_1,
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                in_ch = out_ch
        self.convs = nnx.Dict(convs)

    def __call__(self, x: ImageNHWC) -> dict[str, Array]:
        """Extract intermediate VGG19 features from an RGB NHWC image batch.

        Args:
            x: Input RGB image batch of shape ``(B, H, W, 3)`` in ``[0, 1]``
                (or ``[-1, 1]`` when ``config.range_norm=True``).

        Returns:
            Dictionary mapping each requested layer name in ``config.layer_names``
            to its NHWC feature activation tensor.
        """
        h = jnp.asarray(x, dtype=self._dtype)
        if self.range_norm:
            h = (h + jnp.asarray(1.0, dtype=self._dtype)) * jnp.asarray(0.5, dtype=self._dtype)
        if self.use_input_norm:
            mean = jnp.asarray(_IMAGENET_MEAN, dtype=self._dtype).reshape(1, 1, 1, 3)
            std = jnp.asarray(_IMAGENET_STD, dtype=self._dtype).reshape(1, 1, 1, 3)
            h = (h - mean) / std

        outputs: dict[str, Array] = {}
        for name in self.active_layers:
            if name.startswith("conv"):
                h = self.convs[name](h)
            elif name.startswith("relu"):
                h = jax.nn.relu(h)
            elif name.startswith("pool") and not self.remove_pooling:
                h = nnx.max_pool(
                    h,
                    window_shape=(2, 2),
                    strides=(self.pooling_stride, self.pooling_stride),
                    padding="VALID",
                )
            if name in self._layer_set:
                outputs[name] = h
        return outputs
