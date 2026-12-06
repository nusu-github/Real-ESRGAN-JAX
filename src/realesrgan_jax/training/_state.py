"""Mutable training-state containers for Real-ESRNet and Real-ESRGAN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

import jax.numpy as jnp
from flax import nnx

from realesrgan_jax.degradation import PoolState, init_pool
from realesrgan_jax.models import (
    RRDBNet,
    RRDBNetConfig,
    SRVGGNetCompact,
    UNetDiscriminatorSN,
    VGG19FeatureExtractor,
)
from realesrgan_jax.training._ema import init_ema_state

if TYPE_CHECKING:
    from collections.abc import Mapping

    from realesrgan_jax.training._config import (
        GeneratorConfig,
        RealESRGANTrainConfig,
        RealESRNetTrainConfig,
    )


def build_generator(config: GeneratorConfig, *, rngs: nnx.Rngs) -> RRDBNet | SRVGGNetCompact:
    """Instantiate the generator described by ``config``."""
    if isinstance(config, RRDBNetConfig):
        return RRDBNet(config, rngs=rngs)
    return SRVGGNetCompact(config, rngs=rngs)


def _generator_channels(config: GeneratorConfig) -> tuple[int, int]:
    return config.num_in_ch, config.num_out_ch


def _create_pool(
    config: RealESRNetTrainConfig | RealESRGANTrainConfig,
) -> PoolState | None:
    if config.pool_size is None:
        return None
    gt_size = config.degradation.gt_size
    if gt_size is None:
        raise ValueError("degradation.gt_size must be set when the training-pair pool is enabled")
    lq_size = gt_size // config.scale
    in_ch, out_ch = _generator_channels(config.net_g)
    return init_pool(config.pool_size, (lq_size, lq_size, in_ch), (gt_size, gt_size, out_ch))


def _module_to_pure(module: nnx.Pytree) -> dict[str, Any]:
    return nnx.to_pure_dict(nnx.state(module))


def _load_pure(module: nnx.Pytree, pure: Mapping[str, Any]) -> None:
    state = nnx.state(module)
    nnx.replace_by_pure_dict(state, dict(pure))
    nnx.update(module, state)


def _pool_to_pure(pool: PoolState) -> dict[str, Any]:
    return {"queue_lq": pool.queue_lq, "queue_gt": pool.queue_gt, "ptr": pool.ptr}


def _pool_from_pure(pure: Mapping[str, Any]) -> PoolState:
    return PoolState(
        queue_lq=jnp.asarray(pure["queue_lq"]),
        queue_gt=jnp.asarray(pure["queue_gt"]),
        ptr=jnp.asarray(pure["ptr"], dtype=jnp.int32),
    )


def _ema_from_pure(template: nnx.State, pure: Mapping[str, Any]) -> nnx.State:
    nnx.replace_by_pure_dict(template, dict(pure))
    return template


@dataclass(eq=False)
class RealESRNetState:
    """Complete Real-ESRNet training state.

    Attributes:
        net_g: Generator (updated in place by the training step).
        opt_g: Generator optimizer.
        ema: Generator EMA state, or ``None`` when EMA is disabled.
        pool: Training-pair pool state, or ``None`` when disabled.
        step: Number of completed training iterations.
    """

    stage: ClassVar[str] = "realesrnet"

    net_g: nnx.Module
    opt_g: nnx.Optimizer
    ema: nnx.State | None = None
    pool: PoolState | None = None
    step: int = 0

    @classmethod
    def create(
        cls,
        config: RealESRNetTrainConfig,
        *,
        rngs: nnx.Rngs,
        net_g: nnx.Module | None = None,
    ) -> Self:
        """Build a fresh training state from ``config``.

        Args:
            config: Stage 1 configuration.
            rngs: Parameter initialization RNGs (used when ``net_g`` is omitted).
            net_g: Optional pre-built (for example, pretrained) generator.

        Returns:
            The initial training state at step 0.
        """
        generator = net_g if net_g is not None else build_generator(config.net_g, rngs=rngs)
        return cls(
            net_g=generator,
            opt_g=nnx.Optimizer(generator, config.optim_g.build(), wrt=nnx.Param),
            ema=init_ema_state(generator) if config.ema.enabled else None,
            pool=_create_pool(config),
        )

    def checkpoint_items(self) -> dict[str, Any]:
        """Return the checkpointable arrays as named pure PyTrees."""
        items: dict[str, Any] = {
            "net_g": _module_to_pure(self.net_g),
            "opt_g": _module_to_pure(self.opt_g),
        }
        if self.ema is not None:
            items["ema"] = nnx.to_pure_dict(self.ema)
        if self.pool is not None:
            items["pool"] = _pool_to_pure(self.pool)
        return items

    def load_checkpoint_items(self, items: Mapping[str, Any]) -> None:
        """Restore state in place from PyTrees shaped like :meth:`checkpoint_items`."""
        _load_pure(self.net_g, items["net_g"])
        _load_pure(self.opt_g, items["opt_g"])
        if self.ema is not None:
            self.ema = _ema_from_pure(self.ema, items["ema"])
        if self.pool is not None:
            self.pool = _pool_from_pure(items["pool"])


@dataclass(eq=False)
class RealESRGANState:
    """Complete Real-ESRGAN training state.

    The frozen VGG19 feature extractor is part of the state for convenience but
    is not checkpointed; load its pretrained weights with
    :func:`realesrgan_jax.weights.load_vgg19_weights`.

    Attributes:
        net_g: Generator.
        net_d: U-Net discriminator with spectral normalization.
        vgg: Frozen VGG19 feature extractor for the perceptual loss.
        opt_g: Generator optimizer.
        opt_d: Discriminator optimizer.
        ema: Generator EMA state, or ``None`` when EMA is disabled.
        pool: Training-pair pool state, or ``None`` when disabled.
        step: Number of completed training iterations.
    """

    stage: ClassVar[str] = "realesrgan"

    net_g: nnx.Module
    net_d: UNetDiscriminatorSN
    vgg: VGG19FeatureExtractor
    opt_g: nnx.Optimizer
    opt_d: nnx.Optimizer
    ema: nnx.State | None = None
    pool: PoolState | None = None
    step: int = 0

    @classmethod
    def create(
        cls,
        config: RealESRGANTrainConfig,
        *,
        rngs: nnx.Rngs,
        net_g: nnx.Module | None = None,
        net_d: UNetDiscriminatorSN | None = None,
        vgg: VGG19FeatureExtractor | None = None,
    ) -> Self:
        """Build a fresh training state from ``config``.

        Args:
            config: Stage 2 configuration.
            rngs: Parameter initialization RNGs for omitted networks.
            net_g: Optional pre-built generator (typically the Real-ESRNet result).
            net_d: Optional pre-built discriminator.
            vgg: Optional VGG19 extractor with pretrained weights; it must
                return every layer in ``config.perceptual.layer_weights``.

        Returns:
            The initial training state at step 0.
        """
        generator = net_g if net_g is not None else build_generator(config.net_g, rngs=rngs)
        disc = net_d if net_d is not None else UNetDiscriminatorSN(config.net_d, rngs=rngs)
        extractor = (
            vgg
            if vgg is not None
            else VGG19FeatureExtractor(config.perceptual.vgg_config(), rngs=rngs)
        )
        missing = set(config.perceptual.layer_weight_map) - set(extractor.layer_names)
        if missing:
            raise ValueError(f"VGG extractor does not return perceptual layers {sorted(missing)}")
        return cls(
            net_g=generator,
            net_d=disc,
            vgg=extractor,
            opt_g=nnx.Optimizer(generator, config.optim_g.build(), wrt=nnx.Param),
            opt_d=nnx.Optimizer(disc, config.optim_d.build(), wrt=nnx.Param),
            ema=init_ema_state(generator) if config.ema.enabled else None,
            pool=_create_pool(config),
        )

    def checkpoint_items(self) -> dict[str, Any]:
        """Return the checkpointable arrays as named pure PyTrees."""
        items: dict[str, Any] = {
            "net_g": _module_to_pure(self.net_g),
            "net_d": _module_to_pure(self.net_d),
            "opt_g": _module_to_pure(self.opt_g),
            "opt_d": _module_to_pure(self.opt_d),
        }
        if self.ema is not None:
            items["ema"] = nnx.to_pure_dict(self.ema)
        if self.pool is not None:
            items["pool"] = _pool_to_pure(self.pool)
        return items

    def load_checkpoint_items(self, items: Mapping[str, Any]) -> None:
        """Restore state in place from PyTrees shaped like :meth:`checkpoint_items`."""
        _load_pure(self.net_g, items["net_g"])
        _load_pure(self.net_d, items["net_d"])
        _load_pure(self.opt_g, items["opt_g"])
        _load_pure(self.opt_d, items["opt_d"])
        if self.ema is not None:
            self.ema = _ema_from_pure(self.ema, items["ema"])
        if self.pool is not None:
            self.pool = _pool_from_pure(items["pool"])


type TrainState = RealESRNetState | RealESRGANState
