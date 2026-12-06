"""Full-stack behavioral smoke tests for the Real-ESRGAN-JAX environment."""

from pathlib import Path

import grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
import qwix
from flax import nnx

from realesrgan_jax.types import Precision

_HAS_GPU = any(d.platform == "gpu" for d in jax.devices())


class _TinyResidualBlock(nnx.Module):
    """Minimal NHWC residual conv block for stack verification."""

    def __init__(self, channels: int, *, rngs: nnx.Rngs) -> None:
        self.layers = nnx.List(
            [
                nnx.Conv(channels, channels, kernel_size=(3, 3), padding="SAME", rngs=rngs),
                nnx.Conv(channels, channels, kernel_size=(3, 3), padding="SAME", rngs=rngs),
            ]
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        h = nnx.relu(self.layers[0](x))
        h = self.layers[1](h)
        return x + 0.1 * h


def test_jax_execution_and_precision_types() -> None:
    devices = jax.devices()
    assert devices

    @jax.jit
    def conv_nhwc(x: jax.Array, w: jax.Array) -> jax.Array:
        return jax.lax.conv_general_dilated(
            x,
            w,
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )

    expected_dtypes = {
        Precision.FLOAT32: jnp.float32,
        Precision.FLOAT16: jnp.float16,
        Precision.BFLOAT16: jnp.bfloat16,
    }
    key_x, key_w = jax.random.split(jax.random.key(0))
    for precision, expected_dtype in expected_dtypes.items():
        dtype = precision.to_dtype()
        assert dtype == expected_dtype
        x = jax.random.normal(key_x, (2, 16, 16, 3), dtype=dtype)
        w = jax.random.normal(key_w, (3, 3, 3, 4), dtype=dtype)
        y = conv_nhwc(x, w)
        assert y.shape == (2, 16, 16, 4)
        assert y.dtype == dtype
        assert y.device.platform == devices[0].platform
        assert bool(jnp.all(jnp.isfinite(y)))


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_GPU, reason="requires a GPU backend")
def test_jax_gpu_backend_available() -> None:
    assert jax.devices()[0].platform == "gpu"


def test_flax_nnx_and_optax_training_reduces_loss() -> None:
    model = _TinyResidualBlock(channels=4, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(3e-2), wrt=nnx.Param)

    x = jax.random.normal(jax.random.key(1), (4, 16, 16, 4))
    target = x * 0.5

    @nnx.jit
    def train_step(
        model: _TinyResidualBlock,
        optimizer: nnx.Optimizer,
        batch_x: jax.Array,
        batch_y: jax.Array,
    ) -> jax.Array:
        def loss_fn(m: _TinyResidualBlock) -> jax.Array:
            preds = m(batch_x)
            return jnp.mean((preds - batch_y) ** 2)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    losses = [float(train_step(model, optimizer, x, target)) for _ in range(40)]
    assert losses[-1] < losses[0] * 0.5
    param_leaves = jax.tree.leaves(nnx.state(model, nnx.Param))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in param_leaves)


def test_grain_and_orbax_composite_checkpoint_roundtrip(tmp_path: Path) -> None:
    def make_dataset() -> grain.IterDataset:
        return grain.MapDataset.source(list(range(20))).seed(seed=42).shuffle().to_iter_dataset()

    ds_iter = iter(make_dataset())
    for _ in range(3):
        next(ds_iter)

    model = _TinyResidualBlock(channels=4, rngs=nnx.Rngs(7))
    saved_state = nnx.state(model)
    saved_arrays = [np.asarray(leaf) for leaf in jax.tree.leaves(saved_state)]

    ckpt_dir = tmp_path / "ckpt"
    with ocp.CheckpointManager(ckpt_dir) as mngr:
        mngr.save(
            step=3,
            args=ocp.args.Composite(
                model=ocp.args.StandardSave(saved_state),
                data_iter=grain.checkpoint.CheckpointSave(ds_iter),
            ),
            force=True,
        )
        mngr.wait_until_finished()

    fresh_model = _TinyResidualBlock(channels=4, rngs=nnx.Rngs(99))
    fresh_iter = iter(make_dataset())

    with ocp.CheckpointManager(ckpt_dir) as mngr:
        restored = mngr.restore(
            step=3,
            args=ocp.args.Composite(
                model=ocp.args.StandardRestore(nnx.state(fresh_model)),
                data_iter=grain.checkpoint.CheckpointRestore(fresh_iter),
            ),
        )

    nnx.update(fresh_model, restored["model"])
    restored_arrays = [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(fresh_model))]
    for expected, actual in zip(saved_arrays, restored_arrays, strict=True):
        np.testing.assert_array_equal(actual, expected)

    expected_next = [next(ds_iter) for _ in range(5)]
    actual_next = [next(fresh_iter) for _ in range(5)]
    assert actual_next == expected_next


class _TinyPointwiseMLP(nnx.Module):
    """Minimal NHWC pointwise MLP using ``nnx.Linear`` for PTQ verification."""

    def __init__(self, channels: int, *, rngs: nnx.Rngs) -> None:
        self.proj1 = nnx.Linear(channels, channels, rngs=rngs)
        self.proj2 = nnx.Linear(channels, channels, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.proj2(nnx.relu(self.proj1(x)))


def test_qwix_non_intrusive_ptq_on_nnx_module() -> None:
    model = _TinyPointwiseMLP(channels=8, rngs=nnx.Rngs(123))
    x = jax.random.normal(jax.random.key(456), (2, 16, 16, 8))
    fp_out = model(x)

    rules = [qwix.QuantizationRule(weight_qtype="int8")]
    q_model = qwix.quantize_model(model, qwix.PtqProvider(rules), x)
    q_out = q_model(x)

    assert q_out.shape == fp_out.shape
    assert bool(jnp.all(jnp.isfinite(q_out)))
    rel_mae = float(jnp.mean(jnp.abs(q_out - fp_out)) / (jnp.mean(jnp.abs(fp_out)) + 1e-6))
    assert rel_mae < 0.05
