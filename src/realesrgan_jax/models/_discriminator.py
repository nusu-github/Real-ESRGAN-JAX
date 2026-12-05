"""U-Net discriminator with spectral normalization in Flax NNX."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jaxtyping import Float

from realesrgan_jax.models._spectral_norm import SpectralNormConv
from realesrgan_jax.types import ImageNHWC, Precision

_LRELU_SLOPE = 0.2
_PAD_1 = ((1, 1), (1, 1))


@dataclass(frozen=True, slots=True)
class UNetDiscriminatorSNConfig:
    """Configuration for :class:`UNetDiscriminatorSN`.

    Attributes:
        num_in_ch: Number of input image channels.
        num_feat: Base channel count for the encoder and decoder stages.
        skip_connection: Whether to add U-Net skip connections across matching scales.
        n_power_iterations: Power iterations per step for spectral normalization.
        eps: Numerical stability epsilon for spectral normalization.
        dtype: Computation floating-point precision.
        param_dtype: Parameter storage floating-point precision.
    """

    num_in_ch: int = 3
    num_feat: int = 64
    skip_connection: bool = True
    n_power_iterations: int = 1
    eps: float = 1e-12
    dtype: Precision = Precision.FLOAT32
    param_dtype: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.num_in_ch < 1:
            raise ValueError(f"num_in_ch must be >= 1, got {self.num_in_ch}")
        if self.num_feat < 1:
            raise ValueError(f"num_feat must be >= 1, got {self.num_feat}")
        if self.n_power_iterations < 1:
            raise ValueError(
                f"n_power_iterations must be >= 1, got {self.n_power_iterations}"
            )
        if self.eps <= 0:
            raise ValueError(f"eps must be > 0, got {self.eps}")


class UNetDiscriminatorSN(nnx.Module):
    """Per-pixel U-Net discriminator with spectral normalization.

    Matches Real-ESRGAN's ``UNetDiscriminatorSN``: ``conv0`` and ``conv9`` are
    standard convolutions with bias, while ``conv1`` through ``conv8`` use
    :class:`SpectralNormConv` without bias. Bilinear 2x upsampling uses
    half-pixel alignment (``antialias=False``), matching PyTorch's
    ``F.interpolate(..., mode='bilinear', align_corners=False)``.
    """

    def __init__(self, config: UNetDiscriminatorSNConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.skip_connection = config.skip_connection
        dtype = config.dtype.to_dtype()
        param_dtype = config.param_dtype.to_dtype()
        self._dtype = dtype

        nf = config.num_feat
        sn_kwargs = {
            "padding": _PAD_1,
            "use_bias": False,
            "n_power_iterations": config.n_power_iterations,
            "eps": config.eps,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "rngs": rngs,
        }

        self.conv0 = nnx.Conv(
            config.num_in_ch,
            nf,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=_PAD_1,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        # Downsample encoder
        self.conv1 = SpectralNormConv(nf, nf * 2, kernel_size=(4, 4), strides=(2, 2), **sn_kwargs)
        self.conv2 = SpectralNormConv(
            nf * 2, nf * 4, kernel_size=(4, 4), strides=(2, 2), **sn_kwargs
        )
        self.conv3 = SpectralNormConv(
            nf * 4, nf * 8, kernel_size=(4, 4), strides=(2, 2), **sn_kwargs
        )
        # Upsample decoder
        self.conv4 = SpectralNormConv(
            nf * 8, nf * 4, kernel_size=(3, 3), strides=(1, 1), **sn_kwargs
        )
        self.conv5 = SpectralNormConv(
            nf * 4, nf * 2, kernel_size=(3, 3), strides=(1, 1), **sn_kwargs
        )
        self.conv6 = SpectralNormConv(nf * 2, nf, kernel_size=(3, 3), strides=(1, 1), **sn_kwargs)
        # Extra refinement layers
        self.conv7 = SpectralNormConv(nf, nf, kernel_size=(3, 3), strides=(1, 1), **sn_kwargs)
        self.conv8 = SpectralNormConv(nf, nf, kernel_size=(3, 3), strides=(1, 1), **sn_kwargs)
        self.conv9 = nnx.Conv(
            nf,
            1,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=_PAD_1,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    @staticmethod
    def _upsample_2x(x: ImageNHWC) -> ImageNHWC:
        b, h, w, c = x.shape
        return jax.image.resize(x, (b, h * 2, w * 2, c), method="bilinear", antialias=False)

    def __call__(
        self,
        x: ImageNHWC,
        *,
        update_stats: bool = True,
    ) -> Float[Array, "batch height width 1"]:
        """Compute per-pixel real/fake discriminator logits.

        Args:
            x: Input NHWC image tensor of shape ``(B, H, W, num_in_ch)``.
                ``H`` and ``W`` must be divisible by 8.
            update_stats: Whether to update spectral-norm power-iteration vectors
                during the forward pass. Pass ``False`` during evaluation or
                generator loss computation.

        Returns:
            Per-pixel logits of shape ``(B, H, W, 1)``.
        """
        x_cast = jnp.asarray(x, dtype=self._dtype)

        # Downsample
        x0 = jax.nn.leaky_relu(self.conv0(x_cast), negative_slope=_LRELU_SLOPE)
        x1 = jax.nn.leaky_relu(
            self.conv1(x0, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        x2 = jax.nn.leaky_relu(
            self.conv2(x1, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        x3 = jax.nn.leaky_relu(
            self.conv3(x2, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )

        # Upsample
        x3_up = self._upsample_2x(x3)
        x4 = jax.nn.leaky_relu(
            self.conv4(x3_up, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        if self.skip_connection:
            x4 = x4 + x2

        x4_up = self._upsample_2x(x4)
        x5 = jax.nn.leaky_relu(
            self.conv5(x4_up, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        if self.skip_connection:
            x5 = x5 + x1

        x5_up = self._upsample_2x(x5)
        x6 = jax.nn.leaky_relu(
            self.conv6(x5_up, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        if self.skip_connection:
            x6 = x6 + x0

        # Extra convolutions
        out = jax.nn.leaky_relu(
            self.conv7(x6, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        out = jax.nn.leaky_relu(
            self.conv8(out, update_stats=update_stats), negative_slope=_LRELU_SLOPE
        )
        return self.conv9(out)
