"""Pure-functional exponential moving average (EMA) of Flax NNX parameters."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


def init_ema_state(model: nnx.Module) -> nnx.State:
    """Create an EMA state initialized to a copy of ``model``'s parameters.

    Only ``nnx.Param`` variables are tracked; non-trainable state (such as
    spectral-norm statistics) is not averaged.

    Args:
        model: Module whose parameters are averaged.

    Returns:
        An ``nnx.State`` holding independent copies of every ``nnx.Param``.
    """
    return jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))


def update_ema_state(
    ema_state: nnx.State, model: nnx.Module, decay: float | jax.Array
) -> nnx.State:
    """Blend the current parameters of ``model`` into ``ema_state``.

    Computes ``decay * ema + (1 - decay) * param`` per leaf in the parameter
    dtype, matching BasicSR's ``model_ema``.

    Args:
        ema_state: EMA state produced by :func:`init_ema_state`.
        model: Module with the freshly updated parameters.
        decay: EMA decay in ``[0, 1)``.

    Returns:
        The updated EMA state.

    Raises:
        ValueError: If the parameter tree of ``model`` does not match ``ema_state``.
    """
    params = nnx.state(model, nnx.Param)
    if jax.tree.structure(params) != jax.tree.structure(ema_state):
        raise ValueError("EMA state structure does not match the model parameters")

    def _blend(ema: jax.Array, param: jax.Array) -> jax.Array:
        d = jnp.asarray(decay, dtype=ema.dtype)
        return ema * d + param.astype(ema.dtype) * (1 - d)

    return jax.tree.map(_blend, ema_state, params)


def apply_ema_state(model: nnx.Module, ema_state: nnx.State) -> None:
    """Overwrite the parameters of ``model`` in place with ``ema_state``.

    Args:
        model: Module receiving the averaged parameters.
        ema_state: EMA state with the same parameter structure as ``model``.
    """
    nnx.update(model, ema_state)


def ema_model(model: nnx.Module, ema_state: nnx.State) -> nnx.Module:
    """Return a copy of ``model`` carrying the EMA parameters, for evaluation or export.

    ``model`` itself is left unchanged.

    Args:
        model: Template module (typically the training generator).
        ema_state: EMA state with the same parameter structure as ``model``.

    Returns:
        A deep copy of ``model`` with its parameters replaced by ``ema_state``.
    """
    averaged = nnx.clone(model)
    apply_ema_state(averaged, ema_state)
    return averaged
