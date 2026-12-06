"""Atomic, asynchronous Orbax composite checkpointing of complete training state."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import grain
import orbax.checkpoint as ocp

if TYPE_CHECKING:
    from types import TracebackType

    from realesrgan_jax.training._config import CheckpointConfig
    from realesrgan_jax.training._state import TrainState

_META = "meta"
_DATA_ITER = "data_iter"


class TrainingCheckpointer:
    """Save and restore full training state with ``orbax.checkpoint.CheckpointManager``.

    Every checkpoint is one ``ocp.args.Composite`` holding the networks,
    optimizer states, EMA, training-pair pool, step metadata, and (optionally)
    the Grain dataset-iterator position, so a restored run continues exactly
    where it stopped. Array data is written asynchronously when
    ``config.async_save`` is set; each checkpoint is finalized atomically.

    Use as a context manager, or call :meth:`close` when done.

    Example:
        >>> with TrainingCheckpointer(CheckpointConfig(directory="ckpt")) as ckpt:  # doctest: +SKIP
        ...     ckpt.save(state.step, state, data_iterator=it, force=True)
    """

    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        options = ocp.CheckpointManagerOptions(
            save_interval_steps=config.save_interval_steps,
            max_to_keep=config.max_to_keep,
            enable_async_checkpointing=config.async_save,
            create=True,
        )
        self._manager = ocp.CheckpointManager(Path(config.directory).absolute(), options=options)

    @property
    def directory(self) -> Path:
        """Root checkpoint directory."""
        return Path(self._manager.directory)

    def latest_step(self) -> int | None:
        """Most recent finalized checkpoint step, or ``None`` if there is none."""
        return self._manager.latest_step()

    def all_steps(self) -> list[int]:
        """All retained checkpoint steps in ascending order."""
        return sorted(self._manager.all_steps())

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
        args: dict[str, Any] = {
            name: ocp.args.StandardSave(tree) for name, tree in state.checkpoint_items().items()
        }
        args[_META] = ocp.args.JsonSave({"step": int(step), "stage": state.stage})
        if data_iterator is not None:
            args[_DATA_ITER] = grain.checkpoint.CheckpointSave(data_iterator)
        return self._manager.save(step, args=ocp.args.Composite(**args), force=force)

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

        meta = self._manager.restore(
            target, args=ocp.args.Composite(**{_META: ocp.args.JsonRestore()})
        )[_META]
        if meta.get("stage") != state.stage:
            raise ValueError(
                f"Checkpoint {target} is for stage '{meta.get('stage')}', not '{state.stage}'"
            )

        templates = state.checkpoint_items()
        args: dict[str, Any] = {
            name: ocp.args.StandardRestore(tree) for name, tree in templates.items()
        }
        if data_iterator is not None:
            args[_DATA_ITER] = grain.checkpoint.CheckpointRestore(data_iterator)
        restored = self._manager.restore(target, args=ocp.args.Composite(**args))
        state.load_checkpoint_items({name: restored[name] for name in templates})
        state.step = int(meta["step"])
        return state.step

    def wait_until_finished(self) -> None:
        """Block until all pending asynchronous saves are finalized."""
        self._manager.wait_until_finished()

    def close(self) -> None:
        """Finish pending saves and release resources."""
        self._manager.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
