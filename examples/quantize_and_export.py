"""Qwix PTQ/QAT quantization, polymorphic StableHLO export, and XProf benchmarking example.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/quantize_and_export.py \\
        --output outputs/srvgg_x4.stablehlo --trace-dir outputs/xprof_trace
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from realesrgan_jax.models import SRVGGConfig, SRVGGNetCompact
from realesrgan_jax.quantize import (
    W8_INT8,
    W8A8_FP8,
    W8A8_INT8,
    QuantRecipe,
    benchmark_sr_model,
    export_sr_model,
    load_exported,
    qat_sr_model,
    quantize_sr_model,
    save_exported,
    trace_to,
)

_RECIPES: dict[str, QuantRecipe] = {
    "w8a8_int8": W8A8_INT8,
    "w8_int8": W8_INT8,
    "w8a8_fp8": W8A8_FP8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize, export, and benchmark an SR model.")
    parser.add_argument("--recipe", choices=tuple(_RECIPES), default="w8a8_int8")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--output", "-o", type=Path, default=Path("outputs/srvgg_x4.stablehlo"))
    parser.add_argument("--trace-dir", type=Path, default=None, help="Optional XProf trace dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recipe = _RECIPES[args.recipe]

    # Build a compact SRVGGNetCompact model for self-contained demonstration
    model = SRVGGNetCompact(SRVGGConfig(num_feat=32, num_conv=8, upscale=4), rngs=nnx.Rngs(0))
    sample = jax.random.uniform(jax.random.key(0), (1, args.height, args.width, 3))

    # 1. Post-training quantization (non-intrusive)
    qmodel = quantize_sr_model(model, recipe, sample)
    ref_out = model(sample)
    q_out = qmodel(sample)
    mse = float(jnp.mean((q_out - ref_out) ** 2))
    print(f"PTQ ({recipe.scheme.value}) MSE vs FP32: {mse:.6e}")

    # 2. Quantization-aware training wrapper (straight-through gradients)
    qat_model = qat_sr_model(model, recipe, sample)
    _, grads = nnx.value_and_grad(
        lambda m: jnp.mean(m(sample) ** 2),
        argnums=nnx.DiffState(0, nnx.Param),
    )(qat_model)
    finite_grads = all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
    print(f"QAT gradients finite: {finite_grads}")

    # 3. Shape-polymorphic StableHLO export & reload round-trip
    exported = export_sr_model(model)
    saved_path = save_exported(exported, args.output)
    reloaded = load_exported(saved_path)
    out_small = reloaded.call(jax.random.uniform(jax.random.key(1), (1, 16, 16, 3)))
    out_rect = reloaded.call(jax.random.uniform(jax.random.key(2), (2, 24, 32, 3)))
    print(f"Reloaded {saved_path}: small={out_small.shape}, rect={out_rect.shape}")

    # 4. Benchmark + optional XProf trace
    shape = (1, args.height, args.width, 3)
    fp_bench = benchmark_sr_model(model, shape, warmup=2, iterations=5)
    if args.trace_dir is not None:
        with trace_to(args.trace_dir):
            q_bench = benchmark_sr_model(qmodel, shape, warmup=2, iterations=5)
    else:
        q_bench = benchmark_sr_model(qmodel, shape, warmup=2, iterations=5)

    print(
        f"FP32 median: {fp_bench.median_latency_seconds * 1e3:.2f} ms "
        f"({fp_bench.output_megapixels_per_second:.2f} MP/s) | "
        f"Quantized median: {q_bench.median_latency_seconds * 1e3:.2f} ms "
        f"({q_bench.output_megapixels_per_second:.2f} MP/s)"
    )


if __name__ == "__main__":
    main()
