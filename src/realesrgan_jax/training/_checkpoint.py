"""Atomic, asynchronous Orbax composite checkpointing of complete training state."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import jax
import orbax.checkpoint.experimental.v1 as ocp_v1

if TYPE_CHECKING:
    from types import TracebackType

    import grain

    from realesrgan_jax.training._config import CheckpointConfig
    from realesrgan_jax.training._state import TrainState

_DATA_ITER = "data_iter"


class TrainingCheckpointer:
    """Save and restore full training state with Orbax v1 ``Checkpointer``.

    Every checkpoint stores the networks, optimizer states, EMA, training-pair
    pool, and (optionally) the Grain dataset-iterator position as named Orbax v1
    checkpointables alongside step/stage ``custom_metadata``, so a restored run
    continues exactly where it stopped. Array data is written asynchronously
    using OCDBT/Zarr3 when configured; each checkpoint is committed atomically.

    Use as a context manager, or call :meth:`close` when done.

    Example:
        >>> with TrainingCheckpointer(CheckpointConfig(directory="ckpt")) as ckpt:  # doctest: +SKIP
        ...     ckpt.save(state.step, state, data_iterator=it, force=True)
    """

    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        root = Path(config.directory).absolute()
        root.mkdir(parents=True, exist_ok=True)
        context = ocp_v1.Context(
            array_options=ocp_v1.options.ArrayOptions(
                saving=ocp_v1.options.ArrayOptions.Saving(
                    use_ocdbt=config.use_ocdbt,
                    use_zarr3=config.use_zarr3,
                )
            )
        )
        save_policy = cast(
            "ocp_v1.training.save_decision_policies.SaveDecisionPolicy",
            ocp_v1.training.save_decision_policies.FixedIntervalPolicy(config.save_interval_steps),
        )
        preserve_policy = cast(
            "ocp_v1.training.preservation_policies.PreservationPolicy",
            ocp_v1.training.preservation_policies.LatestN(config.max_to_keep)
            if config.max_to_keep is not None
            else ocp_v1.training.preservation_policies.PreserveAll(),
        )
        self._checkpointer = ocp_v1.training.Checkpointer(
            str(root),
            context=context,
            save_decision_policy=save_policy,
            preservation_policy=preserve_policy,
        )

    @property
    def directory(self) -> Path:
        """Root checkpoint directory."""
        return Path(self._checkpointer.directory)

    def latest_step(self) -> int | None:
        """Most recent finalized checkpoint step, or ``None`` if there is none."""
        latest = self._checkpointer.latest
        return None if latest is None else latest.step

    def all_steps(self) -> list[int]:
        """All retained checkpoint steps in ascending order."""
        return sorted(ckpt.step for ckpt in self._checkpointer.checkpoints)

    def save(
        self,
        step: int,
        state: TrainState,
        *,
        data_iterator: grain.DatasetIterator | None = None,
        force: bool = False,
    ) -> bool:
        """Save ``state`` (and the iterator position) as checkpoint ``step``.

        Without ``force``, the save only happens when ``step`` matches
        ``config.save_interval_steps``.

        Args:
            step: Training iteration the checkpoint corresponds to.
            state: Training state to save.
            data_iterator: Optional Grain iterator whose position is saved.
            force: Save regardless of the save interval.

        Returns:
            Whether a checkpoint was started.
        """
        if not force and step % self.config.save_interval_steps != 0:
            return False
        checkpointables: dict[str, Any] = dict(state.checkpoint_items())
        if data_iterator is not None:
            checkpointables[_DATA_ITER] = data_iterator
        custom_metadata: dict[str, Any] = {"step": step, "stage": state.stage}
        if self.config.async_save:
            response = self._checkpointer.save_checkpointables_async(
                step,
                checkpointables,
                force=force,
                overwrite=True,
                custom_metadata=custom_metadata,
            )
            return response is not None
        return self._checkpointer.save_checkpointables(
            step,
            checkpointables,
            force=force,
            overwrite=True,
            custom_metadata=custom_metadata,
        )

    def restore(
        self,
        state: TrainState,
        *,
        data_iterator: grain.DatasetIterator | None = None,
        step: int | None = None,
    ) -> int:
        """Restore ``state`` (and the iterator position) in place.

        The current contents of ``state`` define the expected structure, dtypes,
        and shardings of every restored array.

        Args:
            state: Training state of the same stage and configuration.
            data_iterator: Optional Grain iterator to reposition.
            step: Checkpoint to restore; defaults to the latest.

        Returns:
            The restored training step (also stored in ``state.step``).

        Raises:
            FileNotFoundError: If no checkpoint exists.
            ValueError: If the checkpoint belongs to a different training stage.
        """
        self.wait_until_finished()
        target = self.latest_step() if step is None else step
        if target is None:
            raise FileNotFoundError(f"No checkpoint found in '{self.directory}'")
        entry = next((c for c in self._checkpointer.checkpoints if c.step == target), None)
        if entry is None:
            raise FileNotFoundError(f"Checkpoint step {target} not found in '{self.directory}'")

        templates = state.checkpoint_items()
        meta_key = next(iter(templates))
        ckpt_meta = ocp_v1.metadata(entry.path, checkpointable_name=meta_key)
        custom_meta = (
            ckpt_meta.custom_metadata if isinstance(ckpt_meta.custom_metadata, dict) else {}
        )
        saved_stage = custom_meta.get("stage")
        if saved_stage != state.stage:
            raise ValueError(
                f"Checkpoint {target} is for stage '{saved_stage}', not '{state.stage}'"
            )

        abstract_checkpointables: dict[str, Any] = {
            name: jax.tree.map(
                lambda leaf: (
                    jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding)
                    if isinstance(leaf, jax.Array)
                    else leaf
                ),
                tree,
            )
            for name, tree in templates.items()
        }
        if data_iterator is not None:
            abstract_checkpointables[_DATA_ITER] = data_iterator

        restored = self._checkpointer.load_checkpointables(
            target,
            abstract_checkpointables=abstract_checkpointables,
        )
        state.load_checkpoint_items({name: restored[name] for name in templates})
        saved_step = custom_meta.get("step")
        state.step = (
            saved_step
            if isinstance(saved_step, int) and not isinstance(saved_step, bool)
            else target
        )
        return state.step

    def wait_until_finished(self) -> None:
        """Block until all pending asynchronous saves are finalized."""
        self._checkpointer.wait()

    def close(self) -> None:
        """Finish pending saves and release resources."""
        self._checkpointer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
