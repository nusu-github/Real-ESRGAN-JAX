"""JIT-compiled Real-ESRNet (stage 1) and Real-ESRGAN (stage 2) training steps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from realesrgan_jax.degradation import (
    DegradationConfig,
    PoolState,
    second_order_degrade,
    update_pool,
    usm_sharpen,
)
from realesrgan_jax.losses import gan_loss, l1_loss, perceptual_loss
from realesrgan_jax.training._ema import update_ema_state

if TYPE_CHECKING:
    from realesrgan_jax.models import UNetDiscriminatorSN, VGG19FeatureExtractor
    from realesrgan_jax.training._config import RealESRGANTrainConfig, RealESRNetTrainConfig
    from realesrgan_jax.types import ImageNHWC, PRNGKey

type Batch = Mapping[str, jax.Array]


class RealESRNetMetrics(NamedTuple):
    """Scalar metrics of one Real-ESRNet training step.

    Attributes:
        l_pix: Weighted L1 reconstruction loss.
    """

    l_pix: jax.Array


class RealESRGANMetrics(NamedTuple):
    """Scalar metrics of one Real-ESRGAN training step.

    Generator terms are zero on iterations where the generator is not updated.

    Attributes:
        l_g_pix: Weighted L1 reconstruction loss.
        l_g_percep: Weighted VGG19 perceptual content loss.
        l_g_style: Weighted VGG19 Gram-matrix style loss.
        l_g_gan: Weighted generator adversarial loss.
        l_d_real: Discriminator loss on real images.
        l_d_fake: Discriminator loss on generated images.
        out_d_real: Mean discriminator logit on real images.
        out_d_fake: Mean discriminator logit on generated images.
    """

    l_g_pix: jax.Array
    l_g_percep: jax.Array
    l_g_style: jax.Array
    l_g_gan: jax.Array
    l_d_real: jax.Array
    l_d_fake: jax.Array
    out_d_real: jax.Array
    out_d_fake: jax.Array


class TrainingPair(NamedTuple):
    """Aligned training images after degradation, cropping, and pooling.

    Attributes:
        lq: Low-quality network input ``(B, h, w, C)``.
        gt: Ground truth ``(B, h * scale, w * scale, C)``.
        gt_usm: USM-sharpened ground truth with the same shape as ``gt``.
    """

    lq: ImageNHWC
    gt: ImageNHWC
    gt_usm: ImageNHWC


def _sharpen(gt: ImageNHWC, cfg: DegradationConfig) -> ImageNHWC:
    return usm_sharpen(
        gt, weight=cfg.usm_weight, radius=cfg.usm_radius, threshold=cfg.usm_threshold
    )


def synthesize_training_pair(
    key: PRNGKey,
    batch: Batch,
    pool_state: PoolState | None,
    *,
    degradation: DegradationConfig,
    high_order_degradation: bool,
    pool_sharpened_gt: bool,
) -> tuple[TrainingPair, PoolState | None]:
    """Build an aligned ``(lq, gt, gt_usm)`` training pair from a data batch.

    With ``high_order_degradation``, ``batch`` must hold ``"gt"``, ``"kernel1"``,
    ``"kernel2"``, and ``"sinc_kernel"``, and the LQ input is synthesized with
    :func:`realesrgan_jax.degradation.second_order_degrade` (cropped to
    ``degradation.gt_size`` when set). Otherwise ``batch`` must hold paired
    ``"lq"`` and ``"gt"`` images.

    When ``pool_state`` is given, the pair passes through the training-pair pool.
    ``pool_sharpened_gt`` selects what the pool stores alongside ``lq``: the
    sharpened ground truth (Real-ESRNet) or the plain ground truth, which is
    re-sharpened after pooling (Real-ESRGAN).

    Args:
        key: PRNG key for degradation and pool shuffling.
        batch: Data batch (see above).
        pool_state: Optional training-pair pool state.
        degradation: Degradation and USM settings.
        high_order_degradation: Whether to synthesize LQ images on the fly.
        pool_sharpened_gt: Whether the pool stores the sharpened ground truth.

    Returns:
        The training pair and the updated pool state (``None`` without a pool).
    """
    key_deg, key_pool = jax.random.split(key)
    gt_in = jnp.asarray(batch["gt"], dtype=jnp.float32)
    if high_order_degradation:
        k1 = jnp.asarray(batch["kernel1"])
        k2 = jnp.asarray(batch["kernel2"])
        sk = jnp.asarray(batch["sinc_kernel"])
        gt_sharding = jax.typeof(gt_in).sharding
        if gt_sharding.mesh.explicit_axes:

            @jax.sharding.auto_axes(out_sharding=(gt_sharding, gt_sharding, gt_sharding))
            def _degrade(
                rng_key: PRNGKey,
                gt_arr: jax.Array,
                k1_arr: jax.Array,
                k2_arr: jax.Array,
                sk_arr: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                res = second_order_degrade(rng_key, gt_arr, k1_arr, k2_arr, sk_arr, degradation)
                return res.lq, res.gt, res.gt_usm

            lq, gt, gt_usm = _degrade(key_deg, gt_in, k1, k2, sk)
        else:
            out = second_order_degrade(key_deg, gt_in, k1, k2, sk, degradation)
            lq, gt, gt_usm = out.lq, out.gt, out.gt_usm
    else:
        lq, gt = jnp.asarray(batch["lq"], dtype=jnp.float32), gt_in
        gt_usm = _sharpen(gt, degradation)

    if pool_state is not None:
        if pool_sharpened_gt:
            pool_state, lq, gt_usm = update_pool(key_pool, pool_state, lq, gt_usm)
            gt = gt_usm
        else:
            pool_state, lq, gt = update_pool(key_pool, pool_state, lq, gt)
            gt_usm = _sharpen(gt, degradation)
    return TrainingPair(lq=lq, gt=gt, gt_usm=gt_usm), pool_state


class GeneratorLossTerms(NamedTuple):
    """Auxiliary outputs of :func:`generator_loss`.

    Attributes:
        output: Generator output ``(B, H, W, C)`` in ``float32``.
        l_pix: Weighted L1 loss.
        l_percep: Weighted perceptual content loss.
        l_style: Weighted style loss.
        l_gan: Weighted adversarial loss.
    """

    output: ImageNHWC
    l_pix: jax.Array
    l_percep: jax.Array
    l_style: jax.Array
    l_gan: jax.Array


class DiscriminatorLossTerms(NamedTuple):
    """Auxiliary outputs of :func:`discriminator_loss`.

    Attributes:
        l_real: Loss on real images.
        l_fake: Loss on generated images.
        out_real: Mean logit on real images.
        out_fake: Mean logit on generated images.
    """

    l_real: jax.Array
    l_fake: jax.Array
    out_real: jax.Array
    out_fake: jax.Array


def generator_loss(
    net_g: nnx.Module,
    net_d: UNetDiscriminatorSN,
    vgg: VGG19FeatureExtractor,
    pair: TrainingPair,
    config: RealESRGANTrainConfig,
) -> tuple[jax.Array, GeneratorLossTerms]:
    """Total Real-ESRGAN generator loss: L1 + VGG19 perceptual/style + adversarial.

    The discriminator runs with ``update_stats=False``, so evaluating (or
    differentiating) this loss never mutates its spectral-norm statistics.
    Target VGG features are detached.

    Args:
        net_g: Generator.
        net_d: Discriminator (read-only).
        vgg: Frozen VGG19 feature extractor.
        pair: Aligned training pair.
        config: Stage 2 configuration.

    Returns:
        ``(total_loss, terms)``.
    """
    gan_cfg = config.gan
    l1_gt = pair.gt_usm if config.l1_gt_usm else pair.gt
    percep_gt = pair.gt_usm if config.percep_gt_usm else pair.gt

    output = net_g(pair.lq).astype(jnp.float32)
    l_pix = l1_loss(output, l1_gt, loss_weight=config.pixel_loss_weight)
    target_feats = jax.tree.map(jax.lax.stop_gradient, vgg(percep_gt))
    l_percep, l_style = perceptual_loss(
        vgg(output),
        target_feats,
        config.perceptual.layer_weight_map,
        criterion=config.perceptual.criterion,
        perceptual_weight=config.perceptual.perceptual_weight,
        style_weight=config.perceptual.style_weight,
    )
    fake_logits = net_d(output, update_stats=False).astype(jnp.float32)
    l_gan = gan_loss(
        fake_logits,
        True,
        is_disc=False,
        loss_type=gan_cfg.gan_type,
        real_label_val=gan_cfg.real_label_val,
        fake_label_val=gan_cfg.fake_label_val,
        loss_weight=gan_cfg.loss_weight,
    )
    l_percep = l_percep.astype(jnp.float32)
    l_style = l_style.astype(jnp.float32)
    total = l_pix + l_percep + l_style + l_gan
    return total, GeneratorLossTerms(output, l_pix, l_percep, l_style, l_gan)


def discriminator_loss(
    net_d: UNetDiscriminatorSN,
    real: ImageNHWC,
    fake: ImageNHWC,
    config: RealESRGANTrainConfig,
) -> tuple[jax.Array, DiscriminatorLossTerms]:
    """Discriminator real + fake adversarial loss.

    Each of the two forward passes runs one spectral-norm power iteration
    (``update_stats=True``), as PyTorch ``spectral_norm`` does in training mode.

    Args:
        net_d: Discriminator; its spectral-norm statistics are updated.
        real: Real images.
        fake: Generated images (detach them before calling).
        config: Stage 2 configuration.

    Returns:
        ``(total_loss, terms)``.
    """
    gan_cfg = config.gan
    real_logits = net_d(real, update_stats=True).astype(jnp.float32)
    l_real = gan_loss(
        real_logits,
        True,
        is_disc=True,
        loss_type=gan_cfg.gan_type,
        real_label_val=gan_cfg.real_label_val,
        fake_label_val=gan_cfg.fake_label_val,
    )
    fake_logits = net_d(fake, update_stats=True).astype(jnp.float32)
    l_fake = gan_loss(
        fake_logits,
        False,
        is_disc=True,
        loss_type=gan_cfg.gan_type,
        real_label_val=gan_cfg.real_label_val,
        fake_label_val=gan_cfg.fake_label_val,
    )
    terms = DiscriminatorLossTerms(l_real, l_fake, jnp.mean(real_logits), jnp.mean(fake_logits))
    return l_real + l_fake, terms


def _maybe_update_ema(
    ema_state: nnx.State | None, model: nnx.Module, decay: float
) -> nnx.State | None:
    return None if ema_state is None else update_ema_state(ema_state, model, decay)


@nnx.jit(
    static_argnames=("config",),
    donate_argnames=("net_g", "opt_g", "ema_state", "pool_state"),
)
def realesrnet_train_step(
    net_g: nnx.Module,
    opt_g: nnx.Optimizer,
    ema_state: nnx.State | None,
    pool_state: PoolState | None,
    batch: Batch,
    key: PRNGKey,
    *,
    config: RealESRNetTrainConfig,
) -> tuple[nnx.State | None, PoolState | None, RealESRNetMetrics]:
    """Run one Real-ESRNet (L1-only) training iteration.

    Synthesizes the training pair, minimizes the weighted L1 loss between the
    generator output and the ground truth (USM-sharpened when
    ``config.gt_usm`` and synthesizing on the fly), applies the optimizer to
    ``net_g`` in place, and advances the EMA.

    Args:
        net_g: Generator, updated and buffer-donated in place.
        opt_g: Generator optimizer (``wrt=nnx.Param``), updated and buffer-donated in place.
        ema_state: Generator EMA state (buffer-donated), or ``None`` when EMA is disabled.
        pool_state: Training-pair pool state (buffer-donated), or ``None`` when disabled.
        batch: Data batch (see :func:`synthesize_training_pair`).
        key: PRNG key for this iteration.
        config: Static stage 1 configuration.

    Returns:
        ``(ema_state, pool_state, metrics)`` after the update. Do not reuse prior
        references to ``ema_state`` or ``pool_state`` after the step returns.
    """
    pair, pool_state = synthesize_training_pair(
        key,
        batch,
        pool_state,
        degradation=config.degradation,
        high_order_degradation=config.high_order_degradation,
        pool_sharpened_gt=config.gt_usm and config.high_order_degradation,
    )
    target = pair.gt_usm if (config.gt_usm and config.high_order_degradation) else pair.gt

    def loss_fn(model: nnx.Module) -> jax.Array:
        output = model(pair.lq).astype(jnp.float32)
        return l1_loss(output, target, loss_weight=config.pixel_loss_weight)

    l_pix, grads = nnx.value_and_grad(loss_fn)(net_g)
    opt_g.update(net_g, grads)
    ema_state = _maybe_update_ema(ema_state, net_g, config.ema.decay)
    return ema_state, pool_state, RealESRNetMetrics(l_pix=l_pix)


@nnx.jit(
    static_argnames=("config", "update_generator"),
    donate_argnames=("net_g", "net_d", "opt_g", "opt_d", "ema_state", "pool_state"),
)
def realesrgan_train_step(
    net_g: nnx.Module,
    net_d: UNetDiscriminatorSN,
    vgg: VGG19FeatureExtractor,
    opt_g: nnx.Optimizer,
    opt_d: nnx.Optimizer,
    ema_state: nnx.State | None,
    pool_state: PoolState | None,
    batch: Batch,
    key: PRNGKey,
    *,
    config: RealESRGANTrainConfig,
    update_generator: bool,
) -> tuple[nnx.State | None, PoolState | None, RealESRGANMetrics]:
    """Run one Real-ESRGAN iteration: an optional generator update, then a discriminator update.

    Generator update (when ``update_generator``): weighted L1 + VGG19
    perceptual/style + adversarial loss. The discriminator is evaluated with
    ``update_stats=False``, so its spectral-norm statistics stay fixed and
    only ``net_g`` receives gradients; VGG19 is frozen.

    Discriminator update (every iteration): real/fake adversarial losses on the
    real image (USM-sharpened when ``config.gan_gt_usm``) and on the detached
    generator output computed before the generator update, with
    ``update_stats=True``. The EMA then advances.

    Args:
        net_g: Generator, updated and buffer-donated in place.
        net_d: Discriminator, updated and buffer-donated in place.
        vgg: Frozen VGG19 feature extractor for the perceptual loss (not donated).
        opt_g: Generator optimizer (``wrt=nnx.Param``), buffer-donated in place.
        opt_d: Discriminator optimizer (``wrt=nnx.Param``), buffer-donated in place.
        ema_state: Generator EMA state (buffer-donated), or ``None`` when EMA is disabled.
        pool_state: Training-pair pool state (buffer-donated), or ``None`` when disabled.
        batch: Data batch (see :func:`synthesize_training_pair`).
        key: PRNG key for this iteration.
        config: Static stage 2 configuration.
        update_generator: Whether to optimize ``net_g`` this iteration; use
            :meth:`RealESRGANTrainConfig.updates_generator`.

    Returns:
        ``(ema_state, pool_state, metrics)`` after the update. Do not reuse prior
        references to ``ema_state`` or ``pool_state`` after the step returns.
    """
    pair, pool_state = synthesize_training_pair(
        key,
        batch,
        pool_state,
        degradation=config.degradation,
        high_order_degradation=config.high_order_degradation,
        pool_sharpened_gt=False,
    )
    zero = jnp.zeros((), dtype=jnp.float32)

    if update_generator:
        (_, g_terms), g_grads = nnx.value_and_grad(generator_loss, argnums=0, has_aux=True)(
            net_g, net_d, vgg, pair, config
        )
        opt_g.update(net_g, g_grads)
        fake = g_terms.output
        l_g_pix, l_g_percep, l_g_style, l_g_gan = (
            g_terms.l_pix,
            g_terms.l_percep,
            g_terms.l_style,
            g_terms.l_gan,
        )
    else:
        fake = net_g(pair.lq).astype(jnp.float32)
        l_g_pix = l_g_percep = l_g_style = l_g_gan = zero

    real = pair.gt_usm if config.gan_gt_usm else pair.gt
    (_, d_terms), d_grads = nnx.value_and_grad(discriminator_loss, has_aux=True)(
        net_d, real, jax.lax.stop_gradient(fake), config
    )
    opt_d.update(net_d, d_grads)

    ema_state = _maybe_update_ema(ema_state, net_g, config.ema.decay)
    metrics = RealESRGANMetrics(
        l_g_pix=l_g_pix,
        l_g_percep=l_g_percep,
        l_g_style=l_g_style,
        l_g_gan=l_g_gan,
        l_d_real=d_terms.l_real,
        l_d_fake=d_terms.l_fake,
        out_d_real=d_terms.out_real,
        out_d_fake=d_terms.out_fake,
    )
    return ema_state, pool_state, metrics
