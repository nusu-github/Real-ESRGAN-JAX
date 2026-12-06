"""Behavioral tests for Qwix quantization recipes, StableHLO export, and profiling."""

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from jax.experimental.compilation_cache import compilation_cache

from realesrgan_jax.models import RRDBNet, RRDBNetConfig, SRVGGConfig, SRVGGNetCompact
from realesrgan_jax.quantize import (
    W8_INT8,
    W8A8_FP8,
    W8A8_INT8,
    PjrtBundleMetadata,
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    benchmark_sr_model,
    enable_compilation_cache,
    export_pjrt_bundle,
    export_sr_model,
    load_exported,
    qat_sr_model,
    quantize_sr_model,
    quantized_param_dtypes,
    save_exported,
    trace_to,
)
from realesrgan_jax.types import Precision

_HAS_GPU = any(d.platform == "gpu" for d in jax.devices())


def _srvgg(scale: int = 4, precision: Precision = Precision.FLOAT32) -> SRVGGNetCompact:
    return SRVGGNetCompact(
        SRVGGConfig(num_feat=16, num_conv=2, upscale=scale, dtype=precision),  # type: ignore[arg-type]
        rngs=nnx.Rngs(0),
    )


def _rrdb(scale: int = 4, precision: Precision = Precision.FLOAT32) -> RRDBNet:
    return RRDBNet(
        RRDBNetConfig(num_feat=16, num_block=1, num_grow_ch=8, scale=scale, dtype=precision),  # type: ignore[arg-type]
        rngs=nnx.Rngs(0),
    )


_MODELS = {"srvgg": _srvgg, "rrdb": _rrdb}


def _psnr(test: jax.Array, ref: jax.Array) -> float:
    """PSNR of ``test`` against ``ref`` using the reference's dynamic range as peak."""
    ref_np = np.asarray(ref, dtype=np.float64)
    mse = float(np.mean((np.asarray(test, dtype=np.float64) - ref_np) ** 2))
    peak = float(ref_np.max() - ref_np.min())
    return 10.0 * np.log10(peak**2 / max(mse, 1e-20))


def _images(seed: int, shape: tuple[int, ...] = (2, 16, 16, 3)) -> jax.Array:
    return jax.random.uniform(jax.random.key(seed), shape)


# ---------------------------------------------------------------------------
# Recipe resolution
# ---------------------------------------------------------------------------


def test_recipe_resolution_follows_backend_capabilities() -> None:
    # Integer int8 conv runs on CPU/TPU but not GPU, so AUTO falls back to simulation.
    assert W8A8_INT8.resolve_execution("cpu") == QuantExecution.INTEGER
    assert W8A8_INT8.resolve_execution("tpu") == QuantExecution.INTEGER
    assert W8A8_INT8.resolve_execution("gpu") == QuantExecution.SIMULATED
    with pytest.raises(UnsupportedQuantizationError, match="GPU"):
        QuantRecipe(QuantScheme.W8A8_INT8, QuantExecution.INTEGER).resolve_execution("gpu")

    # Weight-only int8 conv is never integer in Qwix; FP8 is integer everywhere.
    for backend in ("cpu", "gpu"):
        assert W8_INT8.resolve_execution(backend) == QuantExecution.SIMULATED
        assert W8A8_FP8.resolve_execution(backend) == QuantExecution.INTEGER
    with pytest.raises(UnsupportedQuantizationError, match="act_qtype"):
        QuantRecipe(QuantScheme.W8_INT8, QuantExecution.INTEGER).resolve_execution("cpu")

    # An explicit SIMULATED request is always honoured.
    sim = QuantRecipe(QuantScheme.W8A8_FP8, QuantExecution.SIMULATED)
    assert sim.resolve_execution("cpu") == QuantExecution.SIMULATED

    with pytest.raises(ValueError, match="input_range"):
        QuantRecipe(input_range=(1.0, 0.0))


# ---------------------------------------------------------------------------
# Post-training quantization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["srvgg", "rrdb"])
@pytest.mark.parametrize(
    ("recipe", "min_psnr"),
    [(W8A8_INT8, 35.0), (W8_INT8, 45.0), (W8A8_FP8, 25.0)],
    ids=["w8a8_int8", "w8_int8", "w8a8_fp8"],
)
def test_ptq_preserves_shape_dtype_and_fidelity(
    model_name: str, recipe: QuantRecipe, min_psnr: float
) -> None:
    model = _MODELS[model_name]()
    calib = _images(1)
    x = _images(2)
    ref = model(x)

    qmodel = quantize_sr_model(model, recipe, calib, calibration_data=[_images(3)])
    out = nnx.jit(lambda m, a: m(a))(qmodel, x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert bool(jnp.all(jnp.isfinite(out)))
    # Quantization changes the output, but only by a bounded error.
    assert not np.array_equal(np.asarray(out), np.asarray(ref))
    assert _psnr(out, ref) >= min_psnr
    # The source model is left untouched.
    np.testing.assert_array_equal(np.asarray(model(x)), np.asarray(ref))
    # Repeated inference is deterministic (calibration statistics are frozen).
    out_again = nnx.jit(lambda m, a: m(a))(qmodel, x)
    np.testing.assert_array_equal(np.asarray(out_again), np.asarray(out))

    if recipe.resolve_execution("gpu" if _HAS_GPU else "cpu") == QuantExecution.INTEGER:
        expected_dtype = "float8_e4m3fn" if recipe.scheme == QuantScheme.W8A8_FP8 else "int8"
        assert expected_dtype in quantized_param_dtypes(qmodel)


def test_integer_int8_ptq_runs_with_int8_weights_on_cpu() -> None:
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        model = _srvgg()
        x = _images(2)
        ref = model(x)
        qmodel = quantize_sr_model(model, W8A8_INT8, _images(1))
        out = qmodel(x)

    assert "int8" in quantized_param_dtypes(qmodel)
    assert next(iter(out.devices())).platform == "cpu"
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert _psnr(out, ref) >= 35.0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_GPU, reason="requires a GPU backend")
def test_integer_int8_ptq_is_rejected_on_gpu() -> None:
    gpu_input = jax.device_put(_images(1), jax.devices("gpu")[0])
    recipe = QuantRecipe(QuantScheme.W8A8_INT8, QuantExecution.INTEGER)
    with pytest.raises(UnsupportedQuantizationError, match="XLA:GPU"):
        quantize_sr_model(_srvgg(), recipe, gpu_input)


# ---------------------------------------------------------------------------
# Quantization-aware training
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", [W8A8_INT8, W8_INT8, W8A8_FP8], ids=lambda r: r.scheme.value)
def test_qat_gradients_are_finite_and_training_reduces_loss(recipe: QuantRecipe) -> None:
    float_model = _rrdb()
    x = _images(4)
    target = jax.image.resize(x, (2, 64, 64, 3), method="bilinear")
    qat_model = qat_sr_model(float_model, recipe, x)
    optimizer = nnx.Optimizer(qat_model, optax.adam(1e-3), wrt=nnx.Param)

    @nnx.jit
    def train_step(m: nnx.Module, opt: nnx.Optimizer) -> tuple[jax.Array, nnx.State]:
        def loss_fn(mm: nnx.Module) -> jax.Array:
            return jnp.mean(jnp.abs(mm(x) - target))

        loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param))(m)
        opt.update(m, grads)
        return loss, grads

    first_loss, grads = train_step(qat_model, optimizer)
    leaves = jax.tree.leaves(grads)
    assert leaves
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)
    assert sum(bool(jnp.any(g != 0)) for g in leaves) == len(leaves)

    losses = [float(train_step(qat_model, optimizer)[0]) for _ in range(15)]
    assert losses[-1] < float(first_loss)

    # Trained weights keep the float model's state paths, so they transfer back for PTQ.
    nnx.update(float_model, nnx.state(qat_model, nnx.Param))
    quantized = quantize_sr_model(float_model, recipe, x)
    assert quantized(x).shape == (2, 64, 64, 3)


# ---------------------------------------------------------------------------
# StableHLO export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_name", "scale", "sizes"),
    [
        ("srvgg", 4, ((1, 16, 16), (2, 24, 32))),
        ("rrdb", 4, ((1, 16, 16), (2, 20, 12))),
        ("rrdb", 2, ((1, 16, 16), (2, 24, 32))),
    ],
)
def test_exported_model_roundtrip_matches_jit_at_multiple_sizes(
    model_name: str, scale: int, sizes: tuple[tuple[int, int, int], ...], tmp_path: Path
) -> None:
    model = _MODELS[model_name](scale)
    path = save_exported(export_sr_model(model), tmp_path / "model.stablehlo")
    restored = load_exported(path)

    graphdef, state = nnx.split(model)
    jit_forward = jax.jit(lambda s, a: nnx.merge(graphdef, s)(a))
    for batch, h, w in sizes:
        x = _images(batch + h, (batch, h, w, 3))
        expected = jit_forward(state, x)
        actual = restored.call(x)
        assert actual.shape == (batch, h * scale, w * scale, 3)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-5, rtol=1e-5)


def test_export_validates_spatial_constraints() -> None:
    rrdb_x2 = _rrdb(scale=2)
    with pytest.raises(ValueError, match="divisible"):
        export_sr_model(rrdb_x2, height=15)

    fixed = export_sr_model(_srvgg(), batch_size=1, height=8, width=8)
    assert fixed.in_avals[0].shape == (1, 8, 8, 3)
    assert fixed.out_avals[0].shape == (1, 32, 32, 3)


def test_exported_fp8_ptq_model_matches_quantized_model(tmp_path: Path) -> None:
    x = _images(5)
    qmodel = quantize_sr_model(_srvgg(), W8A8_FP8, x)
    restored = load_exported(save_exported(export_sr_model(qmodel), tmp_path / "fp8.stablehlo"))
    np.testing.assert_allclose(
        np.asarray(restored.call(x)), np.asarray(qmodel(x)), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("precision", [Precision.FLOAT32, Precision.FLOAT16])
def test_exported_srvgg_prelu_does_not_duplicate_convolutions(precision: Precision) -> None:
    num_conv = 4
    model = SRVGGNetCompact(
        SRVGGConfig(num_feat=16, num_conv=num_conv, upscale=4, dtype=precision),
        rngs=nnx.Rngs(0),
    )
    # Non-uniform per-channel PReLU slopes and non-zero biases trigger XLA's
    # AlgebraicSimplifier conv duplication if PReLU is expressed with jnp.where.
    key = jax.random.key(42)
    for prelu in model.prelus:
        key, sk = jax.random.split(key)
        prelu.weight[...] = jax.random.uniform(
            sk, prelu.weight[...].shape, minval=-0.5, maxval=0.5, dtype=jnp.float32
        )
    for conv in model.convs:
        assert conv.bias is not None
        key, sk = jax.random.split(key)
        conv.bias[...] = jax.random.normal(sk, conv.bias[...].shape, dtype=jnp.float32) * 0.1

    dtype = precision.to_dtype()
    platform = "cuda" if _HAS_GPU else "cpu"
    exported = export_sr_model(
        model,
        batch_size=1,
        height=16,
        width=16,
        dtype=dtype,
        platforms=(platform,),
    )
    in_aval = jax.ShapeDtypeStruct((1, 16, 16, 3), dtype)
    compiled = jax.jit(exported.call).lower(in_aval).compile()
    hlo_text = compiled.as_text()
    assert hlo_text is not None

    conv_ops = [
        line for line in hlo_text.splitlines() if "__cudnn$conv" in line or "convolution(" in line
    ]
    assert len(conv_ops) == num_conv + 2

    x = jax.random.uniform(jax.random.key(99), (1, 16, 16, 3), dtype=dtype)
    expected = model(x)
    actual = compiled(x)
    tol = 2e-3 if precision is Precision.FLOAT16 else 1e-5
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# PJRT AOT bundle export
# ---------------------------------------------------------------------------


def _extract_ifrt_header(serialized: bytes) -> bytes:
    header_len = 0
    shift = 0
    pos = 0
    while True:
        byte = serialized[pos]
        pos += 1
        header_len |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            break
        shift += 7
    return serialized[: pos + header_len]


@pytest.mark.parametrize(
    ("model_name", "scale", "precision"),
    [
        ("srvgg", 4, Precision.FLOAT16),
        ("rrdb", 4, Precision.FLOAT32),
        ("rrdb", 2, Precision.FLOAT16),
    ],
)
def test_pjrt_bundle_export_roundtrips_with_numerical_parity(
    model_name: str, scale: int, precision: Precision, tmp_path: Path
) -> None:
    model = _MODELS[model_name](scale, precision)
    bundle_dir = tmp_path / f"{model_name}_x{scale}_{precision.value}"
    meta = export_pjrt_bundle(
        model,
        bundle_dir,
        tile_height=16,
        tile_width=20,
        model_name=f"test_{model_name}",
    )

    assert isinstance(meta, PjrtBundleMetadata)
    assert meta.model_name == f"test_{model_name}"
    assert meta.scale == scale
    assert meta.input_shape == (1, 16, 20, 3)
    assert meta.output_shape == (1, 16 * scale, 20 * scale, 3)
    assert meta.dtype == precision.value
    assert meta.executable_filename == "executable.pjrt"

    meta_path = bundle_dir / "metadata.json"
    exec_path = bundle_dir / meta.executable_filename
    assert meta_path.is_file()
    assert exec_path.is_file()

    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_json["model_name"] == meta.model_name
    assert meta_json["scale"] == scale
    assert meta_json["tile_height"] == 16
    assert meta_json["tile_width"] == 20
    assert meta_json["channels"] == 3
    assert meta_json["dtype"] == precision.value
    assert meta_json["input_shape"] == [1, 16, 20, 3]
    assert meta_json["output_shape"] == [1, 16 * scale, 20 * scale, 3]
    assert meta_json["platform"] == meta.platform
    assert meta_json["executable_filename"] == "executable.pjrt"

    raw_pjrt = exec_path.read_bytes()
    assert len(raw_pjrt) > 0
    # Must be raw PJRT executable bytes (not a Python pickle or IFRT-framed blob).
    assert not raw_pjrt.startswith(b"\x80")
    assert b"pjrt_ifrt" not in raw_pjrt[:64]

    # Round-trip the raw PJRT bytes through JAX's PJRT client by pairing them with
    # an IFRT header from an unrelated zero-returning dummy compilation of the same
    # signature. Parity against model(x) proves executable.pjrt embeds the weights.
    dtype = precision.to_dtype()
    in_spec = jax.ShapeDtypeStruct(meta.input_shape, dtype)
    dummy_compiled: Any = (
        jax.jit(lambda _: jnp.zeros(meta.output_shape, dtype=dtype)).lower(in_spec).compile()
    )
    dummy_xla = dummy_compiled._executable.xla_executable
    ifrt_header = _extract_ifrt_header(bytes(dummy_xla.serialize()))
    loaded = dummy_xla.client.deserialize_executable(
        ifrt_header + raw_pjrt,
        executable_devices=dummy_xla.local_devices(),
    )

    x = jax.random.uniform(jax.random.key(7), meta.input_shape, dtype=dtype)
    graphdef, state = nnx.split(model)
    expected = jax.jit(lambda s, a: nnx.merge(graphdef, s)(a))(state, x)
    actual = loaded.execute([x])[0]
    assert tuple(actual.shape) == meta.output_shape
    assert actual.dtype == dtype
    tol = 2e-3 if precision is Precision.FLOAT16 else 1e-5
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=tol, rtol=tol)


def test_pjrt_bundle_export_validates_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tile_height"):
        export_pjrt_bundle(_srvgg(), tmp_path / "bad_size", tile_height=0, tile_width=16)

    with pytest.raises(ValueError, match="divisible"):
        export_pjrt_bundle(_rrdb(scale=2), tmp_path / "bad_mult", tile_height=15, tile_width=16)

    with pytest.raises(ValueError, match="Unsupported PJRT bundle dtype"):
        export_pjrt_bundle(
            _srvgg(), tmp_path / "bad_dtype", tile_height=16, tile_width=16, dtype=jnp.int8
        )


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


def test_benchmark_reports_positive_finite_metrics() -> None:
    result = benchmark_sr_model(_srvgg(), (2, 16, 16, 3), warmup=1, iterations=4)

    assert result.output_shape == (2, 64, 64, 3)
    assert len(result.latencies_seconds) == 4
    metrics = [
        result.compile_seconds,
        result.mean_latency_seconds,
        result.median_latency_seconds,
        result.images_per_second,
        result.output_megapixels_per_second,
    ]
    assert all(np.isfinite(v) and v > 0 for v in metrics)
    assert min(result.latencies_seconds) <= result.median_latency_seconds
    assert result.median_latency_seconds <= max(result.latencies_seconds)
    if result.flops is not None:
        assert result.flops > 0
    if result.compiled_peak_bytes is not None:
        # At least the input and output buffers must fit in the executable's footprint.
        assert result.compiled_peak_bytes >= (2 * 16 * 16 * 3 + 2 * 64 * 64 * 3) * 4

    with pytest.raises(ValueError, match="iterations"):
        benchmark_sr_model(_srvgg(), iterations=0)


def test_trace_to_writes_xplane_profile(tmp_path: Path) -> None:
    model = _srvgg()
    x = _images(6)
    with trace_to(tmp_path / "trace") as logdir:
        model(x).block_until_ready()
    assert logdir == (tmp_path / "trace").resolve()
    assert list(logdir.rglob("*.xplane.pb"))


def test_enable_compilation_cache_configures_jax_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_dir = jax.config.jax_compilation_cache_dir
    orig_min_bytes = jax.config.jax_persistent_cache_min_entry_size_bytes
    orig_min_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    try:
        explicit_dir = tmp_path / "explicit_xla_cache"
        resolved = enable_compilation_cache(explicit_dir)
        assert resolved == explicit_dir.resolve()
        assert resolved.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(resolved)
        assert jax.config.jax_persistent_cache_min_entry_size_bytes == -1
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0

        # Compiling a fresh jitted computation should populate cache files.
        out = jax.jit(lambda a: a * 3.0 + 2.0)(jnp.ones((4, 4), dtype=jnp.float32))
        out.block_until_ready()
        assert any(resolved.iterdir())

        env_dir = tmp_path / "env_xla_cache"
        monkeypatch.setenv("REALESRGAN_JAX_CACHE_DIR", str(env_dir))
        env_resolved = enable_compilation_cache()
        assert env_resolved == env_dir.resolve()
        assert env_resolved.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(env_resolved)
        out2 = jax.jit(lambda a: a * 5.0 - 1.0)(jnp.ones((4, 4), dtype=jnp.float32))
        out2.block_until_ready()
        assert any(env_resolved.iterdir())
    finally:
        compilation_cache.reset_cache()
        jax.config.update("jax_compilation_cache_dir", orig_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", orig_min_bytes)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", orig_min_secs)
