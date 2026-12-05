"""Pixel-space reconstruction losses for super-resolution training."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

import jax
import jax.numpy as jnp


class ReductionMode(StrEnum):
    """Reduction mode applied to element-wise pixel losses."""

    NONE = "none"
    MEAN = "mean"
    SUM = "sum"


def _weight_reduce_loss(
    loss: jax.Array,
    weight: jax.Array | None = None,
    reduction: ReductionMode | Literal["none", "mean", "sum"] = ReductionMode.MEAN,
) -> jax.Array:
    """Apply optional NHWC element-wise weighting and reduce a pixel loss tensor."""
    mode = ReductionMode(reduction)
    if weight is not None:
        if weight.ndim != loss.ndim:
            raise ValueError(
                f"weight ndim ({weight.ndim}) must match loss ndim ({loss.ndim})."
            )
        if weight.shape[-1] not in (1, loss.shape[-1]):
            raise ValueError(
                f"weight channel dim ({weight.shape[-1]}) must be 1 or match "
                f"loss channels ({loss.shape[-1]})."
            )
        loss = loss * weight

    if mode == ReductionMode.NONE:
        return loss
    if mode == ReductionMode.SUM:
        return jnp.sum(loss)

    if weight is None:
        return jnp.mean(loss)

    denom = jnp.sum(weight) if weight.shape[-1] > 1 else jnp.sum(weight) * loss.shape[-1]
    safe_denom = jnp.where(denom > 0.0, denom, jnp.ones_like(denom))
    return jnp.where(denom > 0.0, jnp.sum(loss) / safe_denom, jnp.zeros_like(denom))


def l1_loss(
    pred: jax.Array,
    target: jax.Array,
    weight: jax.Array | None = None,
    *,
    reduction: ReductionMode | Literal["none", "mean", "sum"] = ReductionMode.MEAN,
    loss_weight: float = 1.0,
) -> jax.Array:
    """Compute weighted L1 (mean absolute error) loss in NHWC layout."""
    elementwise = jnp.abs(pred - target)
    return loss_weight * _weight_reduce_loss(elementwise, weight=weight, reduction=reduction)


def mse_loss(
    pred: jax.Array,
    target: jax.Array,
    weight: jax.Array | None = None,
    *,
    reduction: ReductionMode | Literal["none", "mean", "sum"] = ReductionMode.MEAN,
    loss_weight: float = 1.0,
) -> jax.Array:
    """Compute weighted mean squared error (L2) loss in NHWC layout."""
    elementwise = jnp.square(pred - target)
    return loss_weight * _weight_reduce_loss(elementwise, weight=weight, reduction=reduction)


def charbonnier_loss(
    pred: jax.Array,
    target: jax.Array,
    weight: jax.Array | None = None,
    *,
    eps: float = 1e-12,
    reduction: ReductionMode | Literal["none", "mean", "sum"] = ReductionMode.MEAN,
    loss_weight: float = 1.0,
) -> jax.Array:
    """Compute weighted Charbonnier (smooth L1) loss ``sqrt((pred - target)^2 + eps)``."""
    elementwise = jnp.sqrt(jnp.square(pred - target) + eps)
    return loss_weight * _weight_reduce_loss(elementwise, weight=weight, reduction=reduction)
