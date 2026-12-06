"""Latency, throughput, and memory benchmarking plus XProf tracing for SR models."""

import os
import statistics
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx
from jax.experimental.compilation_cache import compilation_cache as _compilation_cache

from realesrgan_jax.types import PRNGKey

_CACHE_DIR_ENV = "REALESRGAN_JAX_CACHE_DIR"
_DEFAULT_CACHE_SUBDIR = Path(".cache") / "realesrgan_jax" / "xla_cache"


def enable_compilation_cache(cache_dir: Path | str | None = None) -> Path:
    """Enable JAX's persistent on-disk XLA compilation cache.

    Configures ``jax_compilation_cache_dir``, sets
    ``jax_persistent_cache_min_entry_size_bytes = -1``, and sets
    ``jax_persistent_cache_min_compile_time_secs = 0`` so compiled executables
    are cached across processes.

    Cache directory resolution order:
    1. Explicit ``cache_dir`` argument.
    2. ``REALESRGAN_JAX_CACHE_DIR`` environment variable (if non-empty).
    3. ``~/.cache/realesrgan_jax/xla_cache``.

    Args:
        cache_dir: Optional directory path for cached XLA executables.

    Returns:
        The resolved cache directory path (created if missing).
    """
    if cache_dir is not None:
        resolved = Path(cache_dir).expanduser().resolve()
    else:
        env_dir = os.environ.get(_CACHE_DIR_ENV, "").strip()
        if env_dir:
            resolved = Path(env_dir).expanduser().resolve()
        else:
            resolved = (Path.home() / _DEFAULT_CACHE_SUBDIR).resolve()

    resolved.mkdir(parents=True, exist_ok=True)
    target_dir = str(resolved)
    if jax.config.jax_compilation_cache_dir != target_dir:
        _compilation_cache.reset_cache()
    _compilation_cache.set_cache_dir(target_dir)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    return resolved


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Timing and memory statistics of a compiled SR forward pass.

    Attributes:
        backend: Platform the benchmark ran on (``"cpu"``, ``"gpu"``, or ``"tpu"``).
        input_shape: NHWC input shape.
        output_shape: NHWC output shape.
        compile_seconds: Wall time to lower and compile the forward pass.
        latencies_seconds: Per-iteration wall time of the timed runs, each measured
            until the result is ready on device.
        flops: XLA cost-model floating-point operation count per forward pass, or
            ``None`` if the backend does not report it.
        compiled_peak_bytes: Peak device memory of the compiled executable (arguments,
            outputs, and temporaries) from XLA memory analysis, or ``None`` if unavailable.
    """

    backend: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    compile_seconds: float
    latencies_seconds: tuple[float, ...]
    flops: float | None
    compiled_peak_bytes: int | None

    @property
    def mean_latency_seconds(self) -> float:
        """Mean latency over the timed runs."""
        return statistics.fmean(self.latencies_seconds)

    @property
    def median_latency_seconds(self) -> float:
        """Median latency over the timed runs."""
        return statistics.median(self.latencies_seconds)

    @property
    def images_per_second(self) -> float:
        """Batch images processed per second at the median latency."""
        return self.input_shape[0] / self.median_latency_seconds

    @property
    def output_megapixels_per_second(self) -> float:
        """Output megapixels produced per second at the median latency."""
        b, h, w = self.output_shape[:3]
        return b * h * w / 1e6 / self.median_latency_seconds


def benchmark_sr_model(
    model: nnx.Module,
    input_shape: tuple[int, int, int, int] = (1, 64, 64, 3),
    *,
    warmup: int = 3,
    iterations: int = 10,
    dtype: jnp.dtype | None = None,
    key: PRNGKey | None = None,
) -> BenchmarkResult:
    """Compile and time an SR model's forward pass on the default device.

    The model is split into a static graph and a state pytree, and the forward pass
    is compiled once with ``jax.jit``. Each timed iteration blocks until the output is
    ready (``block_until_ready``), so device time is fully included.

    Args:
        model: Flax NNX model mapping ``(B, H, W, C)`` images to ``(B, sH, sW, C)``.
            Quantized models from :func:`realesrgan_jax.quantize.quantize_sr_model`
            are supported.
        input_shape: NHWC input shape.
        warmup: Untimed runs after compilation.
        iterations: Timed runs; must be positive.
        dtype: Input dtype; defaults to ``float32``.
        key: PRNG key for the uniform ``[0, 1)`` input; defaults to ``jax.random.key(0)``.

    Returns:
        A :class:`BenchmarkResult`.

    Raises:
        ValueError: If ``iterations < 1`` or ``warmup < 0``.
    """
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")

    x = jax.random.uniform(
        key if key is not None else jax.random.key(0),
        input_shape,
        dtype=dtype if dtype is not None else jnp.float32,
    )
    graphdef, state = nnx.split(model)

    def forward(state: nnx.State, images: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, state)(images)

    start = time.perf_counter()
    compiled = jax.jit(forward).lower(state, x).compile()
    compile_seconds = time.perf_counter() - start

    out = compiled(state, x)
    out.block_until_ready()
    for _ in range(warmup):
        compiled(state, x).block_until_ready()

    latencies: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        compiled(state, x).block_until_ready()
        latencies.append(time.perf_counter() - t0)

    cost = compiled.cost_analysis()
    flops = float(cost["flops"]) if cost and "flops" in cost else None
    memory = compiled.memory_analysis()
    peak = getattr(memory, "peak_memory_in_bytes", None) if memory is not None else None

    return BenchmarkResult(
        backend=next(iter(out.devices())).platform,
        input_shape=tuple(input_shape),
        output_shape=tuple(out.shape),
        compile_seconds=compile_seconds,
        latencies_seconds=tuple(latencies),
        flops=flops,
        compiled_peak_bytes=int(peak) if peak is not None else None,
    )


@contextmanager
def trace_to(logdir: str | Path) -> Generator[Path]:
    """Record a JAX profiler trace of the enclosed block into ``logdir``.

    The trace is written under ``logdir/plugins/profile/<run>/`` as ``*.xplane.pb``
    (open with XProf or TensorBoard's profile plugin) and ``*.trace.json.gz``
    (Perfetto). Block on results inside the context (for example with
    ``block_until_ready``) so device work is captured.

    Args:
        logdir: Output directory; created if missing.

    Yields:
        The resolved ``logdir`` path.

    Example:
        >>> with trace_to("/tmp/sr-trace"):  # doctest: +SKIP
        ...     model(x).block_until_ready()
    """
    path = Path(logdir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(path)):
        yield path
