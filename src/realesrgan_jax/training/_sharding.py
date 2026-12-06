"""SPMD batch-axis data parallelism with ``jax.sharding`` meshes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
from flax import nnx
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class DataParallelMesh:
    """One-dimensional device mesh for data-parallel training.

    Model, EMA, optimizer, and pool states are replicated on every device while
    input batches are split along their leading (batch) axis. Under ``nnx.jit``
    the XLA SPMD partitioner then inserts the gradient all-reduce automatically.

    Attributes:
        mesh: Device mesh with a single axis named ``axis_name``.
        axis_name: Name of the data-parallel mesh axis.
    """

    mesh: Mesh
    axis_name: str = "data"

    @property
    def num_devices(self) -> int:
        """Total number of devices participating in data parallelism."""
        return int(self.mesh.devices.size)

    @property
    def local_num_devices(self) -> int:
        """Number of local addressable devices on the current process."""
        return len(self.mesh.local_devices)

    @property
    def axis_type(self) -> AxisType:
        """Sharding axis mode configured for ``axis_name``."""
        return self.mesh.axis_types[0]

    @property
    def replicated(self) -> NamedSharding:
        """Sharding that places a full copy of an array on every device."""
        return NamedSharding(self.mesh, PartitionSpec())

    @property
    def batch(self) -> NamedSharding:
        """Sharding that splits the leading axis of an array across devices."""
        return NamedSharding(self.mesh, PartitionSpec(self.axis_name))

    def shard_batch(self, batch: Any) -> Any:
        """Place every array leaf of ``batch`` with its leading axis split across devices.

        On multi-process topologies (``jax.process_count() > 1``), leaves are
        interpreted as process-local batches and assembled via
        ``jax.make_array_from_process_local_data``.

        Args:
            batch: PyTree of arrays whose leading dimension is the batch size.

        Returns:
            The same PyTree with batch-sharded ``jax.Array`` leaves.

        Raises:
            ValueError: If a leaf's batch size is not divisible by the device count.
        """
        multi_host = jax.process_count() > 1
        divisor = self.local_num_devices if multi_host else self.num_devices

        def _put(x: Any) -> jax.Array:
            arr = x if isinstance(x, jax.Array) else np.asarray(x)
            if arr.ndim == 0 or arr.shape[0] % divisor != 0:
                raise ValueError(
                    f"Leading dimension of shape {arr.shape} must be divisible by {divisor} devices"
                )
            if multi_host:
                return jax.make_array_from_process_local_data(self.batch, arr)
            return jax.device_put(arr, self.batch)

        return jax.tree.map(_put, batch)

    def replicate(self, tree: Any) -> Any:
        """Replicate every array leaf of ``tree`` on all devices."""
        return jax.device_put(tree, self.replicated)

    def replicate_module(self, module: nnx.Pytree) -> None:
        """Replicate all state of an NNX module (or optimizer) on all devices in place."""
        nnx.update(module, self.replicate(nnx.state(module)))


def create_data_parallel_sharding(
    devices: Sequence[Any] | None = None,
    *,
    axis_name: str = "data",
    axis_type: AxisType = AxisType.Explicit,
) -> DataParallelMesh:
    """Create a :class:`DataParallelMesh` over ``devices``.

    Args:
        devices: Devices to use; defaults to all devices of the default backend.
        axis_name: Name of the data-parallel mesh axis.
        axis_type: JAX sharding axis mode (defaults to ``AxisType.Explicit``).

    Returns:
        The data-parallel mesh wrapper.

    Raises:
        ValueError: If ``devices`` is empty.
    """
    devs = list(jax.devices() if devices is None else devices)
    if not devs:
        raise ValueError("At least one device is required")
    mesh = jax.make_mesh(
        (len(devs),),
        (axis_name,),
        axis_types=(axis_type,),
        devices=devs,
    )
    return DataParallelMesh(mesh=mesh, axis_name=axis_name)
