"""Pure-functional training pair pool matching Real-ESRGAN's dequeue/enqueue queue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from realesrgan_jax.types import ImageNHWC, PRNGKey


class PoolState(NamedTuple):
    """Immutable PyTree state for the Real-ESRGAN training pair pool.

    Attributes:
        queue_lq: Buffered low-quality images of shape ``(pool_size, H_lq, W_lq, C)``.
        queue_gt: Buffered ground-truth images of shape ``(pool_size, H_gt, W_gt, C)``.
        ptr: Scalar ``int32`` fill pointer in ``[0, pool_size]``.
    """

    queue_lq: ImageNHWC
    queue_gt: ImageNHWC
    ptr: jax.Array


_DEFAULT_POOL_DTYPE = jnp.dtype(jnp.float32)


def init_pool(
    pool_size: int,
    lq_shape: tuple[int, int, int],
    gt_shape: tuple[int, int, int],
    *,
    dtype: jnp.dtype = _DEFAULT_POOL_DTYPE,
) -> PoolState:
    """Initialize an empty ``PoolState`` buffer.

    Args:
        pool_size: Total number of ``(lq, gt)`` image pairs held in the pool.
        lq_shape: Spatial and channel shape ``(H_lq, W_lq, C)`` of each LQ image.
        gt_shape: Spatial and channel shape ``(H_gt, W_gt, C)`` of each GT image.
        dtype: Element dtype for the pool arrays.

    Returns:
        Zero-initialized ``PoolState`` with ``ptr = 0``.
    """
    if pool_size <= 0:
        raise ValueError(f"pool_size must be positive, got {pool_size}.")
    return PoolState(
        queue_lq=jnp.zeros((pool_size, *lq_shape), dtype=dtype),
        queue_gt=jnp.zeros((pool_size, *gt_shape), dtype=dtype),
        ptr=jnp.asarray(0, dtype=jnp.int32),
    )


def update_pool(
    key: PRNGKey,
    state: PoolState,
    lq: ImageNHWC,
    gt: ImageNHWC,
) -> tuple[PoolState, ImageNHWC, ImageNHWC]:
    """Pure-functional dequeue-and-enqueue step for increasing batch degradation diversity.

    While the pool is filling (``ptr < pool_size``), appends the incoming batch at
    ``ptr`` and returns the incoming ``(lq, gt)`` unchanged. Once full
    (``ptr == pool_size``), samples ``B`` distinct pool slots uniformly at random,
    dequeues those pairs as the training batch, and inserts the incoming ``B``
    pairs into the sampled slots in place.

    Fully compatible with ``jax.jit`` and ``AxisType.Explicit`` SPMD sharding.

    Args:
        key: JAX PRNG key used to sample pool slots when full.
        state: Current immutable ``PoolState``.
        lq: Incoming degraded batch of shape ``(B, H_lq, W_lq, C)``.
        gt: Incoming ground-truth batch of shape ``(B, H_gt, W_gt, C)``.

    Returns:
        Tuple ``(new_state, out_lq, out_gt)``.
    """
    pool_size = state.queue_lq.shape[0]
    batch_size = lq.shape[0]
    if gt.shape[0] != batch_size:
        raise ValueError(f"Batch size mismatch between lq ({batch_size}) and gt ({gt.shape[0]}).")
    if pool_size % batch_size != 0:
        raise ValueError(f"pool_size ({pool_size}) must be divisible by batch_size ({batch_size}).")
    if lq.shape[1:] != state.queue_lq.shape[1:]:
        raise ValueError(
            f"lq sample shape {lq.shape[1:]} does not match pool shape {state.queue_lq.shape[1:]}."
        )
    if gt.shape[1:] != state.queue_gt.shape[1:]:
        raise ValueError(
            f"gt sample shape {gt.shape[1:]} does not match pool shape {state.queue_gt.shape[1:]}."
        )

    lq_cast = lq.astype(state.queue_lq.dtype)
    gt_cast = gt.astype(state.queue_gt.dtype)

    lq_sharding = jax.typeof(lq_cast).sharding
    gt_sharding = jax.typeof(gt_cast).sharding
    queue_sharding = jax.typeof(state.queue_lq).sharding
    reshard_boundary = bool(lq_sharding.mesh.explicit_axes) and (
        lq_sharding != queue_sharding or gt_sharding != queue_sharding
    )
    if reshard_boundary:
        lq_cast = jax.sharding.reshard(lq_cast, queue_sharding)
        gt_cast = jax.sharding.reshard(gt_cast, queue_sharding)

    def _dequeue_and_enqueue(
        operand: tuple[PoolState, ImageNHWC, ImageNHWC],
    ) -> tuple[PoolState, ImageNHWC, ImageNHWC]:
        st, in_lq, in_gt = operand
        idx = jax.random.permutation(key, pool_size)[:batch_size]
        out_lq = st.queue_lq[idx]
        out_gt = st.queue_gt[idx]
        new_queue_lq = st.queue_lq.at[idx].set(in_lq)
        new_queue_gt = st.queue_gt.at[idx].set(in_gt)
        return PoolState(new_queue_lq, new_queue_gt, st.ptr), out_lq, out_gt

    def _enqueue_only(
        operand: tuple[PoolState, ImageNHWC, ImageNHWC],
    ) -> tuple[PoolState, ImageNHWC, ImageNHWC]:
        st, in_lq, in_gt = operand
        new_queue_lq = jax.lax.dynamic_update_slice_in_dim(st.queue_lq, in_lq, st.ptr, axis=0)
        new_queue_gt = jax.lax.dynamic_update_slice_in_dim(st.queue_gt, in_gt, st.ptr, axis=0)
        new_ptr = st.ptr + jnp.asarray(batch_size, dtype=jnp.int32)
        return PoolState(new_queue_lq, new_queue_gt, new_ptr), in_lq, in_gt

    new_state, out_lq, out_gt = jax.lax.cond(
        state.ptr >= pool_size,
        _dequeue_and_enqueue,
        _enqueue_only,
        (state, lq_cast, gt_cast),
    )
    if reshard_boundary:
        out_lq = jax.sharding.reshard(out_lq, lq_sharding)
        out_gt = jax.sharding.reshard(out_gt, gt_sharding)
    return new_state, out_lq, out_gt


@dataclass(frozen=True)
class DegradationPool:
    """Stateless configuration wrapper for the pure-functional training pair pool.

    Attributes:
        pool_size: Total capacity of the pair pool (must be divisible by batch size).
    """

    pool_size: int = 180

    def init(
        self,
        lq_shape: tuple[int, int, int],
        gt_shape: tuple[int, int, int],
        *,
        dtype: jnp.dtype = _DEFAULT_POOL_DTYPE,
    ) -> PoolState:
        """Create an initial empty ``PoolState``."""
        return init_pool(self.pool_size, lq_shape, gt_shape, dtype=dtype)

    def update(
        self,
        key: PRNGKey,
        state: PoolState,
        lq: ImageNHWC,
        gt: ImageNHWC,
    ) -> tuple[PoolState, ImageNHWC, ImageNHWC]:
        """Execute a pure-functional pool update step."""
        return update_pool(key, state, lq, gt)
