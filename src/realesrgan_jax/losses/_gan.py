"""Adversarial (GAN) losses matching BasicSR's ``GANLoss``."""

from __future__ import annotations

from enum import StrEnum

import jax
import jax.numpy as jnp
import optax


class GANLossType(StrEnum):
    """Supported adversarial loss formulations."""

    VANILLA = "vanilla"
    LSGAN = "lsgan"
    WGAN = "wgan"
    WGAN_SOFTPLUS = "wgan_softplus"
    HINGE = "hinge"


def gan_loss(
    logits: jax.Array,
    target_is_real: bool,
    is_disc: bool = False,
    loss_type: GANLossType | str = GANLossType.VANILLA,
    *,
    real_label_val: float = 1.0,
    fake_label_val: float = 0.0,
    loss_weight: float = 1.0,
) -> jax.Array:
    """Compute adversarial loss for a generator or discriminator step.

    Follows BasicSR's ``GANLoss`` convention: ``loss_weight`` scales generator
    losses only (``is_disc=False``) and is ignored for discriminator steps
    (``is_disc=True``).

    Args:
        logits: Unnormalized discriminator predictions of any shape.
        target_is_real: Whether the target label represents real (``True``) or
            generated/fake (``False``) samples.
        is_disc: Whether computing the discriminator loss (``True``) or the
            generator loss (``False``).
        loss_type: Adversarial formulation (``vanilla``, ``lsgan``, ``wgan``,
            ``wgan_softplus``, or ``hinge``).
        real_label_val: Target value for real samples in ``vanilla`` and ``lsgan``.
        fake_label_val: Target value for fake samples in ``vanilla`` and ``lsgan``.
        loss_weight: Generator loss multiplier (ignored when ``is_disc=True``).

    Returns:
        Scalar GAN loss array.
    """
    kind = GANLossType(loss_type)

    if kind == GANLossType.VANILLA:
        target_val = real_label_val if target_is_real else fake_label_val
        labels = jnp.full_like(logits, target_val)
        loss = jnp.mean(optax.sigmoid_binary_cross_entropy(logits, labels))
    elif kind == GANLossType.LSGAN:
        target_val = real_label_val if target_is_real else fake_label_val
        loss = jnp.mean(jnp.square(logits - target_val))
    elif kind == GANLossType.WGAN:
        loss = -jnp.mean(logits) if target_is_real else jnp.mean(logits)
    elif kind == GANLossType.WGAN_SOFTPLUS:
        loss = (
            jnp.mean(jax.nn.softplus(-logits))
            if target_is_real
            else jnp.mean(jax.nn.softplus(logits))
        )
    elif kind == GANLossType.HINGE:
        if is_disc:
            signed = -logits if target_is_real else logits
            loss = jnp.mean(jax.nn.relu(1.0 + signed))
        else:
            loss = -jnp.mean(logits)
    else:
        raise ValueError(f"Unsupported GAN loss type: {loss_type!r}.")

    return loss if is_disc else loss * loss_weight
