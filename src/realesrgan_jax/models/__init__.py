"""Flax NNX neural network architectures for super-resolution and perceptual training.

Canonical import path: ``realesrgan_jax.models``.
"""

from realesrgan_jax.models._discriminator import (
    UNetDiscriminatorSN,
    UNetDiscriminatorSNConfig,
)
from realesrgan_jax.models._rrdb import (
    RRDB,
    ResidualDenseBlock,
    RRDBNet,
    RRDBNetConfig,
    pixel_unshuffle,
)
from realesrgan_jax.models._spectral_norm import SpectralNormConv
from realesrgan_jax.models._srvgg import (
    ActivationType,
    PReLU,
    SRVGGConfig,
    SRVGGNetCompact,
    pixel_shuffle,
)
from realesrgan_jax.models._vgg import (
    VGG19_LAYER_NAMES,
    VGG19Config,
    VGG19FeatureExtractor,
)

__all__ = [
    "ActivationType",
    "PReLU",
    "RRDB",
    "RRDBNet",
    "RRDBNetConfig",
    "ResidualDenseBlock",
    "SRVGGConfig",
    "SRVGGNetCompact",
    "SpectralNormConv",
    "UNetDiscriminatorSN",
    "UNetDiscriminatorSNConfig",
    "VGG19Config",
    "VGG19FeatureExtractor",
    "VGG19_LAYER_NAMES",
    "pixel_shuffle",
    "pixel_unshuffle",
]
