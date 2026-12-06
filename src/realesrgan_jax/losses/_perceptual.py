"""Perceptual and Gram-matrix style losses operating on NHWC feature maps."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Mapping


class PerceptualCriterion(StrEnum):
    """Distance metric used between predicted and target feature maps."""

    L1 = "l1"
    L2 = "l2"
    FRO = "fro"


def _gram_matrix(feat: jax.Array) -> jax.Array:
    """Compute normalized channel Gram matrix ``(B, C, C)`` from NHWC features ``(B, H, W, C)``."""
    if feat.ndim != 4:
        raise ValueError(f"Expected 4D NHWC feature map for Gram matrix, got shape {feat.shape}.")
    batch, height, width, channels = feat.shape
    flat = feat.reshape(batch, height * width, channels)
    denom = float(height * width * channels)
    return jnp.einsum("bpc,bpd->bcd", flat, flat) / denom


def _feature_distance(
    pred: jax.Array,
    target: jax.Array,
    criterion: PerceptualCriterion,
) -> jax.Array:
    diff = pred - target
    if criterion == PerceptualCriterion.L1:
        return jnp.mean(jnp.abs(diff))
    if criterion == PerceptualCriterion.L2:
        return jnp.mean(jnp.square(diff))
    if criterion == PerceptualCriterion.FRO:
        return jnp.linalg.norm(diff)
    raise ValueError(f"Unsupported perceptual criterion: {criterion!r}.")


def perceptual_loss(
    pred_features: Mapping[str, jax.Array],
    target_features: Mapping[str, jax.Array],
    layer_weights: Mapping[str, float],
    criterion: PerceptualCriterion | Literal["l1", "l2", "fro"] = PerceptualCriterion.L1,
    perceptual_weight: float = 1.0,
    style_weight: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute weighted multi-layer perceptual content and Gram-matrix style losses.

    Target feature maps are detached via ``jax.lax.stop_gradient`` so gradients
    only flow through ``pred_features``.

    Args:
        pred_features: Mapping from layer name to NHWC predicted feature tensor ``(B, H, W, C)``.
        target_features: Mapping from layer name to NHWC target feature tensor ``(B, H, W, C)``.
        layer_weights: Mapping from layer name to scalar layer loss weight.
        criterion: Feature distance metric (``"l1"``, ``"l2"``, or ``"fro"``).
        perceptual_weight: Global weight for perceptual content loss.
        style_weight: Global weight for Gram-matrix style loss.

    Returns:
        Tuple ``(percep_loss, style_loss)`` of scalar JAX arrays (zero when the
        corresponding global weight is ``<= 0``).
    """
    if not layer_weights:
        raise ValueError("layer_weights must contain at least one layer entry.")

    crit = PerceptualCriterion(criterion)
    first_key = next(iter(layer_weights))
    if first_key not in pred_features or first_key not in target_features:
        raise KeyError(f"Layer {first_key!r} missing from pred_features or target_features.")
    dtype = pred_features[first_key].dtype
    zero = jnp.asarray(0.0, dtype=dtype)

    for layer_name in layer_weights:
        if layer_name not in pred_features:
            raise KeyError(f"Layer {layer_name!r} missing from pred_features.")
        if layer_name not in target_features:
            raise KeyError(f"Layer {layer_name!r} missing from target_features.")

    compute_percep = not (isinstance(perceptual_weight, (int, float)) and perceptual_weight <= 0.0)
    if compute_percep:
        percep_acc = zero
        for layer_name, weight in layer_weights.items():
            pred_f = pred_features[layer_name]
            target_f = jax.lax.stop_gradient(target_features[layer_name])
            percep_acc = percep_acc + _feature_distance(pred_f, target_f, crit) * weight
        pw = jnp.asarray(perceptual_weight, dtype=dtype)
        percep_loss = jnp.where(pw > 0.0, percep_acc * pw, zero)
    else:
        percep_loss = zero

    compute_style = not (isinstance(style_weight, (int, float)) and style_weight <= 0.0)
    if compute_style:
        style_acc = zero
        for layer_name, weight in layer_weights.items():
            pred_g = _gram_matrix(pred_features[layer_name])
            target_g = _gram_matrix(jax.lax.stop_gradient(target_features[layer_name]))
            style_acc = style_acc + _feature_distance(pred_g, target_g, crit) * weight
        sw = jnp.asarray(style_weight, dtype=dtype)
        style_loss = jnp.where(sw > 0.0, style_acc * sw, zero)
    else:
        style_loss = zero

    return percep_loss, style_loss
