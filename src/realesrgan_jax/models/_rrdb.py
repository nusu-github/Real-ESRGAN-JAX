"""RRDBNet (Residual-in-Residual Dense Block Network) in Flax NNX."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx

from realesrgan_jax.types import ImageNHWC, Precision, ScaleFactor

_RESIDUAL_SCALE = 0.2
_LRELU_SLOPE = 0.2
_PAD_1 = ((1, 1), (1, 1))
_DEFAULT_DTYPE = jnp.dtype(jnp.float32)


def _scaled_kaiming_init(scale: float = 0.1) -> jax.nn.initializers.Initializer:
    """Kaiming normal initializer scaled by ``scale``, matching BasicSR."""
    return jax.nn.initializers.variance_scaling(
        scale=2.0 * (scale**2),
        mode="fan_in",
        distribution="normal",
    )


def pixel_unshuffle(x: ImageNHWC, scale: int) -> ImageNHWC:
    """Inverse of pixel shuffle in NHWC layout with ``(C, s_h, s_w)`` channel ordering.

    Matches BasicSR's ``pixel_unshuffle`` channel ordering so pretrained PyTorch
    ``conv_first`` kernels map directly after NCHW-to-NHWC axis transposition.

    Args:
        x: Input tensor of shape ``(B, H, W, C)`` where ``H`` and ``W`` are
            divisible by ``scale``.
        scale: Spatial downsampling factor (positive integer).

    Returns:
        Unshuffled tensor of shape ``(B, H // scale, W // scale, C * scale**2)``.
    """
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    if scale == 1:
        return x
    b, hh, hw, c = x.shape
    if hh % scale != 0 or hw % scale != 0:
        raise ValueError(f"Spatial dimensions ({hh}, {hw}) must be divisible by scale={scale}")
    h = hh // scale
    w = hw // scale
    # (B, H * s_h, W * s_w, C) -> (B, H, s_h, W, s_w, C) -> (B, H, W, C * s_h * s_w)
    # Split one spatial axis per reshape so explicit SPMD shardings propagate cleanly.
    x_view = x.reshape(b, h, scale, hw, c).reshape(b, h, scale, w, scale, c)
    return jnp.transpose(x_view, (0, 1, 3, 5, 2, 4)).reshape(b, h, w, c * scale * scale)


@dataclass(frozen=True, slots=True)
class RRDBNetConfig:
    """Configuration for :class:`RRDBNet`.

    Attributes:
        num_in_ch: Number of input image channels.
        num_out_ch: Number of output image channels.
        scale: Super-resolution upscaling factor (1, 2, or 4).
        num_feat: Number of intermediate feature channels.
        num_block: Number of stacked :class:`RRDB` blocks in the trunk.
        num_grow_ch: Growth channels inside each :class:`ResidualDenseBlock`.
        dtype: Computation floating-point precision.
        param_dtype: Parameter storage floating-point precision.
        remat: Rematerialize each :class:`RRDB` block during backpropagation
            (``nnx.remat``), trading recomputation for lower activation memory.
            Outputs, gradients, and parameter paths are identical either way.
        scan_body: Execute the :class:`RRDB` trunk via ``nnx.scan`` over a
            stacked ``RRDB`` parameter pytree (instead of unrolling a Python list),
            sharply reducing XLA compile time and HLO size at the cost of stacking
            trunk block weights along axis 0.
    """

    num_in_ch: int = 3
    num_out_ch: int = 3
    scale: ScaleFactor = 4
    num_feat: int = 64
    num_block: int = 23
    num_grow_ch: int = 32
    dtype: Precision = Precision.FLOAT32
    param_dtype: Precision = Precision.FLOAT32
    remat: bool = False
    scan_body: bool = False

    def __post_init__(self) -> None:
        if self.scale not in (1, 2, 4):
            raise ValueError(f"scale must be 1, 2, or 4, got {self.scale}")
        if self.num_in_ch < 1 or self.num_out_ch < 1:
            raise ValueError("num_in_ch and num_out_ch must be >= 1")
        if self.num_feat < 1 or self.num_grow_ch < 1:
            raise ValueError("num_feat and num_grow_ch must be >= 1")
        if self.num_block < 1:
            raise ValueError("num_block must be >= 1")


class ResidualDenseBlock(nnx.Module):
    """5-layer Residual Dense Block with 0.2 residual scaling."""

    def __init__(
        self,
        num_feat: int = 64,
        num_grow_ch: int = 32,
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        init = _scaled_kaiming_init(0.1)
        zeros = jax.nn.initializers.zeros
        conv_kwargs = {
            "kernel_size": (3, 3),
            "strides": (1, 1),
            "padding": _PAD_1,
            "use_bias": True,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "kernel_init": init,
            "bias_init": zeros,
            "rngs": rngs,
        }
        self.conv1 = nnx.Conv(num_feat, num_grow_ch, **conv_kwargs)
        self.conv2 = nnx.Conv(num_feat + num_grow_ch, num_grow_ch, **conv_kwargs)
        self.conv3 = nnx.Conv(num_feat + 2 * num_grow_ch, num_grow_ch, **conv_kwargs)
        self.conv4 = nnx.Conv(num_feat + 3 * num_grow_ch, num_grow_ch, **conv_kwargs)
        self.conv5 = nnx.Conv(num_feat + 4 * num_grow_ch, num_feat, **conv_kwargs)

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        """Apply dense residual feature extraction."""
        x1 = jax.nn.leaky_relu(self.conv1(x), negative_slope=_LRELU_SLOPE)
        x2 = jax.nn.leaky_relu(
            self.conv2(jnp.concatenate((x, x1), axis=-1)),
            negative_slope=_LRELU_SLOPE,
        )
        x3 = jax.nn.leaky_relu(
            self.conv3(jnp.concatenate((x, x1, x2), axis=-1)),
            negative_slope=_LRELU_SLOPE,
        )
        x4 = jax.nn.leaky_relu(
            self.conv4(jnp.concatenate((x, x1, x2, x3), axis=-1)),
            negative_slope=_LRELU_SLOPE,
        )
        x5 = self.conv5(jnp.concatenate((x, x1, x2, x3, x4), axis=-1))
        return x5 * jnp.asarray(_RESIDUAL_SCALE, dtype=x5.dtype) + x


class RRDB(nnx.Module):
    """Residual-in-Residual Dense Block consisting of three chained RDBs."""

    def __init__(
        self,
        num_feat: int = 64,
        num_grow_ch: int = 32,
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.rdb1 = ResidualDenseBlock(
            num_feat, num_grow_ch, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.rdb2 = ResidualDenseBlock(
            num_feat, num_grow_ch, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.rdb3 = ResidualDenseBlock(
            num_feat, num_grow_ch, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        """Apply three RDB stages with 0.2 residual scaling."""
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * jnp.asarray(_RESIDUAL_SCALE, dtype=out.dtype) + x


@nnx.remat
def _remat_block_call(block: RRDB, x: ImageNHWC) -> ImageNHWC:
    """Apply ``block`` with activations recomputed during the backward pass."""
    return block(x)


def _create_scanned_rrdb_body(
    num_block: int,
    num_feat: int,
    num_grow_ch: int,
    *,
    dtype: jnp.dtype,
    param_dtype: jnp.dtype,
    rngs: nnx.Rngs,
) -> RRDB:
    @nnx.vmap(in_axes=0, out_axes=0)
    def _init_block(key: jax.Array) -> RRDB:
        return RRDB(
            num_feat,
            num_grow_ch,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=nnx.Rngs(params=key),
        )

    keys = jax.random.split(rngs.params(), num_block)
    return _init_block(keys)


def _scan_rrdb_body(feat: ImageNHWC, body: RRDB, *, remat: bool) -> ImageNHWC:
    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
    def _step(x: ImageNHWC, block: RRDB) -> ImageNHWC:
        return _remat_block_call(block, x) if remat else block(x)

    return _step(feat, body)


class RRDBNet(nnx.Module):
    """ESRGAN / Real-ESRGAN generator using Residual-in-Residual Dense Blocks.

    For ``scale=2`` and ``scale=1``, inputs are first space-to-depth packed via
    :func:`pixel_unshuffle` (by factors 2 and 4, respectively) before entering
    the standard 4x upsampling backbone.
    """

    def __init__(self, config: RRDBNetConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.scale: ScaleFactor = config.scale
        dtype = config.dtype.to_dtype()
        param_dtype = config.param_dtype.to_dtype()
        self._dtype = dtype

        in_ch = config.num_in_ch
        if config.scale == 2:
            in_ch *= 4
        elif config.scale == 1:
            in_ch *= 16

        conv_kwargs = {
            "kernel_size": (3, 3),
            "strides": (1, 1),
            "padding": _PAD_1,
            "use_bias": True,
            "dtype": dtype,
            "param_dtype": param_dtype,
            "rngs": rngs,
        }
        self.conv_first = nnx.Conv(in_ch, config.num_feat, **conv_kwargs)
        self.body: nnx.List[RRDB] | RRDB
        if config.scan_body:
            self.body = _create_scanned_rrdb_body(
                config.num_block,
                config.num_feat,
                config.num_grow_ch,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.body = nnx.List(
                [
                    RRDB(
                        config.num_feat,
                        config.num_grow_ch,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        rngs=rngs,
                    )
                    for _ in range(config.num_block)
                ]
            )
        self.conv_body = nnx.Conv(config.num_feat, config.num_feat, **conv_kwargs)
        self.conv_up1 = nnx.Conv(config.num_feat, config.num_feat, **conv_kwargs)
        self.conv_up2 = nnx.Conv(config.num_feat, config.num_feat, **conv_kwargs)
        self.conv_hr = nnx.Conv(config.num_feat, config.num_feat, **conv_kwargs)
        self.conv_last = nnx.Conv(config.num_feat, config.num_out_ch, **conv_kwargs)

    def __call__(self, x: ImageNHWC) -> ImageNHWC:
        """Super-resolve an NHWC image tensor by ``self.scale``.

        Args:
            x: Input NHWC image tensor of shape ``(B, H, W, num_in_ch)``.
                For ``scale=2``, ``H`` and ``W`` must be divisible by 2;
                for ``scale=1``, ``H`` and ``W`` must be divisible by 4.

        Returns:
            Super-resolved NHWC tensor of shape
            ``(B, H * scale, W * scale, num_out_ch)``.
        """
        feat = jnp.asarray(x, dtype=self._dtype)
        if self.scale == 2:
            feat = pixel_unshuffle(feat, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(feat, scale=4)

        feat = self.conv_first(feat)
        if isinstance(self.body, RRDB):
            body_out = _scan_rrdb_body(feat, self.body, remat=self.config.remat)
        else:
            body_out = feat
            for block in self.body:
                body_out = (
                    _remat_block_call(block, body_out) if self.config.remat else block(body_out)
                )
        body_feat = self.conv_body(body_out)
        feat = feat + body_feat

        b, h, w, c = feat.shape
        feat = jax.image.resize(feat, (b, h * 2, w * 2, c), method="nearest")
        feat = jax.nn.leaky_relu(self.conv_up1(feat), negative_slope=_LRELU_SLOPE)
        feat = jax.image.resize(feat, (b, h * 4, w * 4, c), method="nearest")
        feat = jax.nn.leaky_relu(self.conv_up2(feat), negative_slope=_LRELU_SLOPE)
        feat = jax.nn.leaky_relu(self.conv_hr(feat), negative_slope=_LRELU_SLOPE)
        return self.conv_last(feat)
