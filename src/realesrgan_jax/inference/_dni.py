"""Deep Network Interpolation (DNI) for Flax NNX model states."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from flax import nnx


def interpolate_params(
    state_a: nnx.State,
    state_b: nnx.State,
    alpha: float,
) -> nnx.State:
    """Linearly interpolate two Flax NNX model states via Deep Network Interpolation.

    Computes ``alpha * state_a + (1.0 - alpha) * state_b`` element-wise across all
    matching parameter leaves.

    Args:
        state_a: First NNX state (weight ``alpha``).
        state_b: Second NNX state (weight ``1.0 - alpha``).
        alpha: Interpolation coefficient in ``[0.0, 1.0]``. ``1.0`` returns
            ``state_a`` and ``0.0`` returns ``state_b``.

    Returns:
        A new :class:`flax.nnx.State` containing the interpolated arrays.

    Raises:
        ValueError: If ``alpha`` is outside ``[0.0, 1.0]``, the state tree
            structures differ, or any corresponding leaf shapes mismatch.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    leaves_a, treedef_a = jax.tree_util.tree_flatten(state_a)
    leaves_b, treedef_b = jax.tree_util.tree_flatten(state_b)
    if treedef_a != treedef_b:
        raise ValueError("Cannot interpolate states with mismatched tree structures")

    blended_leaves: list[jax.Array] = []
    for idx, (a, b) in enumerate(zip(leaves_a, leaves_b, strict=True)):
        arr_a = jnp.asarray(a)
        arr_b = jnp.asarray(b)
        if arr_a.shape != arr_b.shape:
            raise ValueError(f"Shape mismatch at leaf {idx}: {arr_a.shape} vs {arr_b.shape}")
        w_a = jnp.asarray(alpha, dtype=arr_a.dtype)
        w_b = jnp.asarray(1.0 - alpha, dtype=arr_a.dtype)
        blended_leaves.append(arr_a * w_a + arr_b.astype(arr_a.dtype) * w_b)

    return jax.tree_util.tree_unflatten(treedef_a, blended_leaves)
