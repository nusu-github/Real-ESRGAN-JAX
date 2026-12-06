"""Quantization, StableHLO/PJRT export, and profiling for super-resolution models.

Canonical import path: ``realesrgan_jax.quantize``.

* :func:`quantize_sr_model` / :func:`qat_sr_model`: non-intrusive Qwix PTQ and QAT
  driven by a typed :class:`QuantRecipe` (see the module notes on GPU int8 support).
* :func:`export_sr_model`, :func:`save_exported`, :func:`load_exported`:
  shape-polymorphic StableHLO export with ``jax.export``.
* :func:`export_pjrt_bundle`, :class:`PjrtBundleMetadata`:
  static-shape PJRT AOT executable bundles for native runtimes.
* :func:`benchmark_sr_model`, :func:`enable_compilation_cache`, and
  :func:`trace_to`: latency/throughput/memory benchmarking, persistent XLA
  compilation caching, and XProf tracing.
"""

from realesrgan_jax.quantize._export import (
    PjrtBundleMetadata,
    default_spatial_multiple,
    export_pjrt_bundle,
    export_sr_model,
    load_exported,
    save_exported,
)
from realesrgan_jax.quantize._profile import (
    BenchmarkResult,
    benchmark_sr_model,
    enable_compilation_cache,
    trace_to,
)
from realesrgan_jax.quantize._recipes import (
    W8_INT8,
    W8A8_FP8,
    W8A8_INT8,
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    input_backend,
    qat_sr_model,
    quantize_sr_model,
    quantized_param_dtypes,
)

__all__ = [
    "W8A8_FP8",
    "W8A8_INT8",
    "W8_INT8",
    "BenchmarkResult",
    "PjrtBundleMetadata",
    "QuantExecution",
    "QuantRecipe",
    "QuantScheme",
    "UnsupportedQuantizationError",
    "benchmark_sr_model",
    "default_spatial_multiple",
    "enable_compilation_cache",
    "export_pjrt_bundle",
    "export_sr_model",
    "input_backend",
    "load_exported",
    "qat_sr_model",
    "quantize_sr_model",
    "quantized_param_dtypes",
    "save_exported",
    "trace_to",
]
