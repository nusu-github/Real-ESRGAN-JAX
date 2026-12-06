"""High-level Real-ESRNet and Real-ESRGAN training loops with validation and resume."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import grain
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from realesrgan_jax.losses import calculate_psnr, calculate_ssim
from realesrgan_jax.training._ema import ema_model
from realesrgan_jax.training._state import RealESRGANState, RealESRNetState, TrainState
from realesrgan_jax.training._steps import realesrgan_train_step, realesrnet_train_step

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from realesrgan_jax.training._checkpoint import TrainingCheckpointer
    from realesrgan_jax.training._config import RealESRGANTrainConfig, RealESRNetTrainConfig
    from realesrgan_jax.training._sharding import DataParallelMesh

_LOGGER = logging.getLogger("realesrgan_jax.training")

_SYNTHETIC_KEYS = ("gt", "kernel1", "kernel2", "sinc_kernel")
_PAIRED_KEYS = ("lq", "gt")


@dataclass
class TrainResult[S: TrainState]:
    """Outcome of a training run.

    Attributes:
        state: Final training state (the same object that was trained in place).
        history: Logged training metrics, one ``dict`` per logged step, each
            including a ``"step"`` entry.
        validation: Validation results, one ``dict`` per evaluation, each
            including ``"step"``, ``"psnr"``, and ``"ssim"``.
    """

    state: S
    history: list[dict[str, float]] = field(default_factory=list)
    validation: list[dict[str, float]] = field(default_factory=list)


@nnx.jit
def _forward(model: nnx.Module, lq: jax.Array) -> jax.Array:
    return model(lq)


def evaluate_sr_model(
    model: nnx.Module,
    val_data: Iterable[Mapping[str, Any]],
    *,
    crop_border: int = 0,
    test_y_channel: bool = False,
) -> dict[str, float]:
    """Compute mean PSNR and SSIM of ``model`` over paired validation batches.

    Outputs are clipped to ``[0, 1]`` and quantized to 8 bits before scoring,
    matching BasicSR's ``tensor2img`` evaluation.

    Args:
        model: Super-resolution network.
        val_data: Iterable of batches with NHWC ``"lq"`` and ``"gt"`` arrays in ``[0, 1]``.
        crop_border: Border pixels excluded on each side before scoring.
        test_y_channel: Score on the BT.601 Y channel instead of RGB.

    Returns:
        ``{"psnr": mean_db, "ssim": mean_ssim}`` averaged over all images.

    Raises:
        ValueError: If ``val_data`` yields no images.
    """
    psnrs: list[np.ndarray] = []
    ssims: list[np.ndarray] = []
    for batch in val_data:
        lq = jnp.asarray(batch["lq"], dtype=jnp.float32)
        gt = jnp.asarray(batch["gt"], dtype=jnp.float32)
        out = jnp.clip(_forward(model, lq).astype(jnp.float32), 0.0, 1.0)
        out = jnp.round(out * 255.0) / 255.0
        gt = jnp.round(jnp.clip(gt, 0.0, 1.0) * 255.0) / 255.0
        psnrs.append(np.asarray(calculate_psnr(out, gt, crop_border, test_y_channel)))
        ssims.append(np.asarray(calculate_ssim(out, gt, crop_border, test_y_channel)))
    if not psnrs:
        raise ValueError("val_data yielded no batches")
    return {
        "psnr": float(np.mean(np.concatenate(psnrs))),
        "ssim": float(np.mean(np.concatenate(ssims))),
    }


def _select_batch(
    batch: Mapping[str, Any], high_order: bool, mesh: DataParallelMesh | None
) -> dict[str, jax.Array]:
    keys = _SYNTHETIC_KEYS if high_order else _PAIRED_KEYS
    missing = [k for k in keys if k not in batch]
    if missing:
        raise KeyError(f"Training batch is missing keys {missing}")
    arrays = {k: np.asarray(batch[k], dtype=np.float32) for k in keys}
    if mesh is not None:
        return mesh.shard_batch(arrays)
    return {k: jnp.asarray(v) for k, v in arrays.items()}


def _place_state(state: TrainState, mesh: DataParallelMesh | None) -> None:
    if mesh is None:
        return
    for module in (state.net_g, state.opt_g):
        mesh.replicate_module(module)
    if isinstance(state, RealESRGANState):
        for module in (state.net_d, state.opt_d, state.vgg):
            mesh.replicate_module(module)
    if state.ema is not None:
        state.ema = mesh.replicate(state.ema)
    if state.pool is not None:
        state.pool = mesh.replicate(state.pool)


def _metrics_to_floats(metrics: Any) -> dict[str, float]:
    return {name: float(value) for name, value in metrics._asdict().items()}


def _eval_model(state: TrainState) -> nnx.Module:
    return state.net_g if state.ema is None else ema_model(state.net_g, state.ema)


def _maybe_resume(
    state: TrainState,
    data: Iterator[Mapping[str, Any]],
    checkpointer: TrainingCheckpointer | None,
    resume: bool,
) -> None:
    if checkpointer is None or not resume or checkpointer.latest_step() is None:
        return
    iterator = data if isinstance(data, grain.DatasetIterator) else None
    step = checkpointer.restore(state, data_iterator=iterator)
    _LOGGER.info("Resumed %s training from step %d", state.stage, step)


def _validate_trace_steps(trace_steps: tuple[int, int] | None) -> tuple[int, int] | None:
    if trace_steps is None:
        return None
    start, stop = trace_steps
    if start < 1 or stop < start:
        raise ValueError(f"trace_steps must satisfy 1 <= start <= stop, got {trace_steps}")
    return start, stop


def _run_loop[S: TrainState](
    state: S,
    config: RealESRNetTrainConfig | RealESRGANTrainConfig,
    data: Iterator[Mapping[str, Any]],
    step_fn: Any,
    *,
    val_data: Iterable[Mapping[str, Any]] | None,
    checkpointer: TrainingCheckpointer | None,
    mesh: DataParallelMesh | None,
    max_steps: int | None,
    resume: bool,
    trace_dir: str | Path | None = None,
    trace_steps: tuple[int, int] | None = None,
) -> TrainResult[S]:
    resolved_trace_steps = _validate_trace_steps(trace_steps)
    with contextlib.ExitStack() as stack:
        if mesh is not None:
            stack.enter_context(jax.set_mesh(mesh.mesh))
        _place_state(state, mesh)
        _maybe_resume(state, data, checkpointer, resume)

        result = TrainResult(state=state)
        base_key = jax.random.key(config.seed)
        end = config.total_iter
        if max_steps is not None:
            end = min(end, state.step + max_steps)
        iterator = data if isinstance(data, grain.DatasetIterator) else None

        trace_window: tuple[int, int] | None = None
        if trace_dir is not None and end > state.step:
            if resolved_trace_steps is not None:
                trace_window = resolved_trace_steps
            elif end - state.step >= 3:
                trace_window = (state.step + 2, min(end, state.step + 5))
            else:
                trace_window = (state.step + 1, end)

        tracing_active = False
        try:
            for step in range(state.step + 1, end + 1):
                if (
                    trace_dir is not None
                    and trace_window is not None
                    and not tracing_active
                    and trace_window[0] <= step <= trace_window[1]
                ):
                    trace_path = Path(trace_dir)
                    trace_path.mkdir(parents=True, exist_ok=True)
                    jax.profiler.start_trace(str(trace_path))
                    tracing_active = True

                with jax.profiler.StepTraceAnnotation("train", step_num=step):
                    batch = _select_batch(next(data), config.high_order_degradation, mesh)
                    key = jax.random.fold_in(base_key, step)
                    metrics = step_fn(state, batch, key, step)
                state.step = step

                if tracing_active and trace_window is not None and step >= trace_window[1]:
                    jax.block_until_ready(metrics)
                    jax.profiler.stop_trace()
                    tracing_active = False

                if step % config.log_freq == 0 or step == end:
                    record = {"step": float(step), **_metrics_to_floats(metrics)}
                    result.history.append(record)
                    _LOGGER.info("[%s] %s", state.stage, record)

                if (
                    val_data is not None
                    and config.val_freq is not None
                    and step % config.val_freq == 0
                ):
                    scores = evaluate_sr_model(
                        _eval_model(state), val_data, crop_border=config.scale
                    )
                    result.validation.append({"step": float(step), **scores})
                    _LOGGER.info("[%s] validation %s", state.stage, result.validation[-1])

                if checkpointer is not None:
                    checkpointer.save(step, state, data_iterator=iterator, force=step == end)
        finally:
            if tracing_active:
                jax.profiler.stop_trace()

        if checkpointer is not None:
            checkpointer.wait_until_finished()
        return result


def train_realesrnet(
    config: RealESRNetTrainConfig,
    data: Iterator[Mapping[str, Any]],
    *,
    state: RealESRNetState | None = None,
    rngs: nnx.Rngs | None = None,
    val_data: Iterable[Mapping[str, Any]] | None = None,
    checkpointer: TrainingCheckpointer | None = None,
    mesh: DataParallelMesh | None = None,
    max_steps: int | None = None,
    resume: bool = True,
    trace_dir: str | Path | None = None,
    trace_steps: tuple[int, int] | None = None,
) -> TrainResult[RealESRNetState]:
    """Train a Real-ESRNet generator (stage 1, L1 only).

    Iteration ``t`` (1-based) uses the PRNG key ``fold_in(jax.random.key(config.seed), t)``,
    so a run resumed from a checkpoint reproduces the uninterrupted run.

    Args:
        config: Stage 1 configuration.
        data: Batch iterator, typically ``iter(build_realesrgan_dataset(...))``.
            Its position is checkpointed when it is a ``grain.DatasetIterator``.
        state: Existing training state; created from ``config`` when omitted.
        rngs: Initialization RNGs for a new state (defaults to ``nnx.Rngs(config.seed)``).
        val_data: Optional re-iterable paired validation batches (``"lq"``/``"gt"``).
        checkpointer: Optional checkpointer for periodic saves and resume.
        mesh: Optional data-parallel mesh; states are replicated and batches sharded.
        max_steps: Stop after this many iterations in this call (before
            ``config.total_iter``); the final step is always checkpointed.
        resume: Restore the latest checkpoint (state and iterator) before training.
        trace_dir: Optional directory to write an XProf trace window.
        trace_steps: Optional inclusive ``(start, stop)`` 1-based step window for tracing.

    Returns:
        The trained state with logged metrics and validation scores.
    """
    train_state = (
        state
        if state is not None
        else RealESRNetState.create(config, rngs=rngs or nnx.Rngs(config.seed))
    )

    def step_fn(s: RealESRNetState, batch: dict[str, jax.Array], key: jax.Array, step: int) -> Any:
        del step
        s.ema, s.pool, metrics = realesrnet_train_step(
            s.net_g, s.opt_g, s.ema, s.pool, batch, key, config=config
        )
        return metrics

    return _run_loop(
        train_state,
        config,
        data,
        step_fn,
        val_data=val_data,
        checkpointer=checkpointer,
        mesh=mesh,
        max_steps=max_steps,
        resume=resume,
        trace_dir=trace_dir,
        trace_steps=trace_steps,
    )


def train_realesrgan(
    config: RealESRGANTrainConfig,
    data: Iterator[Mapping[str, Any]],
    *,
    state: RealESRGANState | None = None,
    rngs: nnx.Rngs | None = None,
    val_data: Iterable[Mapping[str, Any]] | None = None,
    checkpointer: TrainingCheckpointer | None = None,
    mesh: DataParallelMesh | None = None,
    max_steps: int | None = None,
    resume: bool = True,
    trace_dir: str | Path | None = None,
    trace_steps: tuple[int, int] | None = None,
) -> TrainResult[RealESRGANState]:
    """Train a Real-ESRGAN generator and discriminator (stage 2, GAN).

    The generator is updated on iterations selected by
    :meth:`RealESRGANTrainConfig.updates_generator`; the discriminator on every
    iteration. Pass a ``state`` whose ``vgg`` carries pretrained VGG19 weights
    (and whose ``net_g`` is the Real-ESRNet result) for faithful training.

    Args:
        config: Stage 2 configuration.
        data: Batch iterator (see :func:`train_realesrnet`).
        state: Existing training state; created from ``config`` when omitted.
        rngs: Initialization RNGs for a new state (defaults to ``nnx.Rngs(config.seed)``).
        val_data: Optional re-iterable paired validation batches.
        checkpointer: Optional checkpointer for periodic saves and resume.
        mesh: Optional data-parallel mesh.
        max_steps: Stop after this many iterations in this call.
        resume: Restore the latest checkpoint before training.
        trace_dir: Optional directory to write an XProf trace window.
        trace_steps: Optional inclusive ``(start, stop)`` 1-based step window for tracing.

    Returns:
        The trained state with logged metrics and validation scores.
    """
    train_state = (
        state
        if state is not None
        else RealESRGANState.create(config, rngs=rngs or nnx.Rngs(config.seed))
    )

    def step_fn(s: RealESRGANState, batch: dict[str, jax.Array], key: jax.Array, step: int) -> Any:
        s.ema, s.pool, metrics = realesrgan_train_step(
            s.net_g,
            s.net_d,
            s.vgg,
            s.opt_g,
            s.opt_d,
            s.ema,
            s.pool,
            batch,
            key,
            config=config,
            update_generator=config.updates_generator(step),
        )
        return metrics

    return _run_loop(
        train_state,
        config,
        data,
        step_fn,
        val_data=val_data,
        checkpointer=checkpointer,
        mesh=mesh,
        max_steps=max_steps,
        resume=resume,
        trace_dir=trace_dir,
        trace_steps=trace_steps,
    )
