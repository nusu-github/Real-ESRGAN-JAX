"""Behavioral tests for the Real-ESRNet / Real-ESRGAN training pipeline."""

from __future__ import annotations

import dataclasses
import itertools
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from realesrgan_jax.data import DatasetConfig, build_realesrgan_dataset
from realesrgan_jax.degradation import DegradationConfig
from realesrgan_jax.models import RRDBNet, RRDBNetConfig, UNetDiscriminatorSNConfig
from realesrgan_jax.training import (
    CheckpointConfig,
    EMAConfig,
    OptimizerConfig,
    OptimizerType,
    PerceptualLossConfig,
    RealESRGANState,
    RealESRGANTrainConfig,
    RealESRNetState,
    RealESRNetTrainConfig,
    ScheduleType,
    TrainingCheckpointer,
    TrainingPair,
    create_data_parallel_sharding,
    discriminator_loss,
    ema_model,
    evaluate_sr_model,
    generator_loss,
    init_ema_state,
    load_train_config,
    realesrgan_train_step,
    realesrnet_train_step,
    train_realesrgan,
    train_realesrnet,
    update_ema_state,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

_REPO = Path(__file__).resolve().parents[1]
_OPTIONS = _REPO / "_references" / "Real-ESRGAN" / "options"

_GT_SIZE = 32
_BATCH = 2
_DEGRADATION = DegradationConfig(
    scale=4,
    gt_size=_GT_SIZE,
    resize_scales=(0.5, 1.0),
    resize_scales2=(1.0,),
)
_NET_G = RRDBNetConfig(scale=4, num_feat=16, num_block=2, num_grow_ch=8)

_ESRNET = RealESRNetTrainConfig(
    net_g=_NET_G,
    degradation=_DEGRADATION,
    optim_g=OptimizerConfig(learning_rate=1e-3),
    ema=EMAConfig(decay=0.9),
    pool_size=4,
    total_iter=100,
    log_freq=1,
)
_ESRGAN = RealESRGANTrainConfig(
    net_g=_NET_G,
    net_d=UNetDiscriminatorSNConfig(num_feat=8),
    degradation=_DEGRADATION,
    optim_g=OptimizerConfig(learning_rate=1e-3),
    optim_d=OptimizerConfig(learning_rate=1e-3),
    ema=EMAConfig(decay=0.9),
    perceptual=PerceptualLossConfig(layer_weights=(("conv1_2", 0.1), ("conv2_2", 1.0))),
    net_d_init_iters=1,
    pool_size=4,
    total_iter=100,
    log_freq=1,
)


def _flat(tree: Any) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(tree)]


def _assert_trees_equal(a: Any, b: Any) -> None:
    leaves_a, leaves_b = _flat(a), _flat(b)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


@pytest.fixture(scope="module")
def image_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("hr")
    rng = np.random.default_rng(0)
    for i in range(6):
        coarse = rng.uniform(0, 255, size=(6, 6, 3)).astype(np.float32)
        img = cv2.resize(coarse, (40, 40), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(root / f"img_{i}.png"), np.clip(img, 0, 255).astype(np.uint8))
    return root


def _dataset_config(image_dir: Path) -> DatasetConfig:
    return DatasetConfig(gt_root=image_dir, crop_size=_GT_SIZE, batch_size=_BATCH, seed=7)


def _iterator(image_dir: Path) -> Iterator[dict[str, Any]]:
    return iter(build_realesrgan_dataset(_dataset_config(image_dir)))


class TestConfigs:
    def test_optimizer_multistep_schedule_and_l2_weight_decay(self) -> None:
        cfg = OptimizerConfig(learning_rate=1e-2, milestones=(3, 6), gamma=0.5, weight_decay=0.1)
        schedule = cfg.schedule()
        lrs = [float(jnp.asarray(schedule(i))) for i in range(8)]
        assert lrs[:3] == pytest.approx([1e-2] * 3)
        assert lrs[3:6] == pytest.approx([5e-3] * 3)
        assert lrs[6:] == pytest.approx([2.5e-3] * 2)

        # L2 weight decay moves parameters even when the loss gradient is zero.
        tx = cfg.build()
        params = {"w": jnp.ones((3,))}
        updates, _ = tx.update({"w": jnp.zeros((3,))}, tx.init(params), params)
        assert isinstance(updates, dict)
        assert isinstance(updates["w"], jax.Array)
        assert float(jnp.max(updates["w"])) < 0.0

        clipped = OptimizerConfig(learning_rate=1.0, grad_clip_norm=1e-3).build()
        upd, _ = clipped.update({"w": jnp.full((3,), 100.0)}, clipped.init(params), params)
        assert isinstance(upd, dict)
        assert isinstance(upd["w"], jax.Array)
        assert bool(jnp.all(jnp.isfinite(upd["w"])))

    def test_invalid_configs_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="scale"):
            RealESRNetTrainConfig(
                net_g=dataclasses.replace(_NET_G, scale=2), degradation=_DEGRADATION
            )
        with pytest.raises(ValueError, match="pool_size"):
            dataclasses.replace(
                _ESRNET, pool_size=3, dataset=DatasetConfig(gt_root=".", batch_size=2)
            )
        with pytest.raises(ValueError, match="net_d_iters"):
            dataclasses.replace(_ESRGAN, net_d_iters=0)

    def test_generator_update_schedule_matches_basicsr(self) -> None:
        cfg = dataclasses.replace(_ESRGAN, net_d_iters=2, net_d_init_iters=3)
        assert [t for t in range(1, 10) if cfg.updates_generator(t)] == [4, 6, 8]

    def test_load_official_yaml_recipes(self) -> None:
        if not _OPTIONS.is_dir():
            pytest.skip("upstream _references/Real-ESRGAN/options not present")

        net = load_train_config(_OPTIONS / "train_realesrnet_x4plus.yml", checkpoint_dir="ck")
        assert isinstance(net, RealESRNetTrainConfig)
        assert isinstance(net.net_g, RRDBNetConfig)
        assert (net.net_g.num_block, net.scale, net.pool_size) == (23, 4, 180)
        assert net.degradation.gt_size == 256
        assert net.optim_g.schedule()(0) == pytest.approx(2e-4)
        assert net.checkpoint is not None
        assert net.checkpoint.save_interval_steps == 5000
        assert isinstance(net.dataset, DatasetConfig)
        assert net.dataset.batch_size == 12

        gan = load_train_config(_OPTIONS / "train_realesrgan_x4plus.yml")
        assert isinstance(gan, RealESRGANTrainConfig)
        assert gan.perceptual.layer_weight_map["conv1_2"] == pytest.approx(0.1)
        assert gan.gan.loss_weight == pytest.approx(0.1)
        assert (gan.l1_gt_usm, gan.percep_gt_usm, gan.gan_gt_usm) == (True, True, False)
        assert gan.updates_generator(1)

        x2 = load_train_config(_OPTIONS / "train_realesrgan_x2plus.yml")
        assert x2.scale == 2
        assert isinstance(x2.net_g, RRDBNetConfig)
        assert x2.net_g.scale == 2

        with pytest.raises(ValueError, match="model_type"):
            load_train_config({"model_type": "SRModel"})

    def test_optimizer_adamw_cosine_warmup_and_grad_accum(self) -> None:
        # AdamW decouples weight decay cleanly (-lr * wd * w) even when gradient is zero.
        adamw_cfg = OptimizerConfig(
            learning_rate=0.1,
            weight_decay=0.2,
            optimizer_type=OptimizerType.ADAMW,
            schedule_type=ScheduleType.COSINE,
            warmup_steps=2,
            decay_steps=6,
            min_lr_ratio=0.1,
        )
        sched = adamw_cfg.schedule()
        assert float(jnp.asarray(sched(0))) == pytest.approx(0.0)
        assert float(jnp.asarray(sched(1))) == pytest.approx(0.05)
        assert float(jnp.asarray(sched(2))) == pytest.approx(0.1)
        assert float(jnp.asarray(sched(6))) == pytest.approx(0.01)

        cos_no_warmup = OptimizerConfig(
            learning_rate=0.1,
            schedule_type=ScheduleType.COSINE,
            decay_steps=4,
            min_lr_ratio=0.2,
        )
        assert float(jnp.asarray(cos_no_warmup.schedule()(0))) == pytest.approx(0.1)
        assert float(jnp.asarray(cos_no_warmup.schedule()(4))) == pytest.approx(0.02)

        ms_warmup = OptimizerConfig(
            learning_rate=1e-2,
            milestones=(4,),
            gamma=0.5,
            warmup_steps=2,
        )
        assert [float(jnp.asarray(ms_warmup.schedule()(i))) for i in range(6)] == pytest.approx(
            [0.0, 5e-3, 1e-2, 1e-2, 5e-3, 5e-3]
        )

        params = {"w": jnp.array([2.0, -4.0])}
        tx = OptimizerConfig(
            learning_rate=0.1,
            weight_decay=0.5,
            optimizer_type=OptimizerType.ADAMW,
        ).build()
        upd, _ = tx.update({"w": jnp.zeros((2,))}, tx.init(params), params)
        assert isinstance(upd, dict)
        assert isinstance(upd["w"], jax.Array)
        # -lr * (0_adam + wd * params) = -0.1 * 0.5 * [2, -4] = [-0.1, 0.2]
        np.testing.assert_allclose(np.asarray(upd["w"]), np.array([-0.1, 0.2]), rtol=1e-5)

        accum = OptimizerConfig(learning_rate=0.1, grad_accum_steps=2).build()
        st = accum.init(params)
        u0, st = accum.update({"w": jnp.ones((2,))}, st, params)
        u1, _ = accum.update({"w": jnp.ones((2,))}, st, params)
        assert isinstance(u0, dict)
        assert isinstance(u1, dict)
        assert isinstance(u1["w"], jax.Array)
        np.testing.assert_allclose(np.asarray(u0["w"]), 0.0)
        assert float(jnp.max(jnp.abs(u1["w"]))) > 0.0

        with pytest.raises(ValueError, match="decay_steps"):
            OptimizerConfig(schedule_type=ScheduleType.COSINE)
        with pytest.raises(ValueError, match="warmup_steps"):
            OptimizerConfig(milestones=(2,), warmup_steps=2)

    def test_load_train_config_inline_recipes_and_modern_options(self) -> None:
        net_cfg = load_train_config(
            {
                "model_type": "RealESRNetModel",
                "scale": 4,
                "manual_seed": 5,
                "gt_size": 64,
                "queue_size": 8,
                "network_g": {
                    "type": "RRDBNet",
                    "num_feat": 16,
                    "num_block": 4,
                    "num_grow_ch": 8,
                    "remat": True,
                    "scan_body": True,
                },
                "train": {
                    "optim_g": {
                        "type": "AdamW",
                        "lr": 1e-3,
                        "weight_decay": 1e-4,
                        "grad_accum_steps": 2,
                    },
                    "scheduler": {
                        "type": "CosineAnnealingLR",
                        "T_max": 100,
                        "eta_min": 1e-5,
                        "warmup_steps": 10,
                    },
                    "total_iter": 100,
                },
            },
            checkpoint_dir="ck_inline",
        )
        assert isinstance(net_cfg, RealESRNetTrainConfig)
        assert isinstance(net_cfg.net_g, RRDBNetConfig)
        assert net_cfg.net_g.remat is True
        assert net_cfg.net_g.scan_body is True
        assert net_cfg.optim_g.optimizer_type == OptimizerType.ADAMW
        assert net_cfg.optim_g.schedule_type == ScheduleType.COSINE
        assert net_cfg.optim_g.warmup_steps == 10
        assert net_cfg.optim_g.decay_steps == 100
        assert net_cfg.optim_g.min_lr_ratio == pytest.approx(0.01)
        assert net_cfg.optim_g.grad_accum_steps == 2
        assert net_cfg.checkpoint is not None
        assert net_cfg.checkpoint.save_interval_steps == 5000

        gan_cfg = load_train_config(
            {
                "model_type": "RealESRGANModel",
                "scale": 2,
                "gt_size": 64,
                "network_g": {"type": "RRDBNet", "num_feat": 8, "num_block": 2, "num_grow_ch": 4},
                "network_d": {"type": "UNetDiscriminatorSN", "num_feat": 8},
                "train": {
                    "optim_g": {"type": "Adam", "lr": 1e-4},
                    "optim_d": {"type": "Adam", "lr": 1e-4},
                    "scheduler": {"type": "MultiStepLR", "milestones": [50], "gamma": 0.5},
                    "total_iter": 100,
                },
            }
        )
        assert isinstance(gan_cfg, RealESRGANTrainConfig)
        assert gan_cfg.scale == 2

        with pytest.raises(ValueError, match="optimizer type"):
            load_train_config(
                {"model_type": "RealESRNetModel", "train": {"optim_g": {"type": "SGD"}}}
            )
        with pytest.raises(ValueError, match="scheduler type"):
            load_train_config(
                {"model_type": "RealESRNetModel", "train": {"scheduler": {"type": "StepLR"}}}
            )
        with pytest.raises(ValueError, match="model_type"):
            load_train_config({"model_type": "Unknown"})


class TestEMA:
    def test_ema_recurrence_convergence_and_isolated_copy(self) -> None:
        model = nnx.Linear(3, 2, rngs=nnx.Rngs(0))
        ema = init_ema_state(model)
        start = _flat(ema)
        nnx.update(model, jax.tree.map(lambda p: p + 1.0, nnx.state(model, nnx.Param)))
        target = _flat(nnx.state(model, nnx.Param))

        gaps = []
        for _ in range(5):
            prev = _flat(ema)
            ema = update_ema_state(ema, model, 0.8)
            for e, p, t in zip(_flat(ema), prev, target, strict=True):
                np.testing.assert_allclose(e, 0.8 * p + 0.2 * t, rtol=1e-6)
            gaps.append(
                sum(float(np.abs(e - t).sum()) for e, t in zip(_flat(ema), target, strict=True))
            )
        assert all(b < a for a, b in itertools.pairwise(gaps))

        averaged = ema_model(model, ema)
        _assert_trees_equal(nnx.state(averaged, nnx.Param), ema)
        assert not np.allclose(_flat(nnx.state(model, nnx.Param))[0], _flat(ema)[0])
        assert not np.allclose(start[0], _flat(ema)[0])


class TestRealESRNet:
    def test_l1_training_reduces_loss_and_ema_follows_generator(self, image_dir: Path) -> None:
        state = RealESRNetState.create(_ESRNET, rngs=nnx.Rngs(0))
        batch = {k: jnp.asarray(v) for k, v in next(_iterator(image_dir)).items()}
        key = jax.random.key(3)

        losses = []
        for _ in range(25):
            prev_ema = _flat(state.ema)
            state.ema, state.pool, metrics = realesrnet_train_step(
                state.net_g, state.opt_g, state.ema, state.pool, batch, key, config=_ESRNET
            )
            losses.append(float(metrics.l_pix))
            params = _flat(nnx.state(state.net_g, nnx.Param))
            for e, p, q in zip(_flat(state.ema), prev_ema, params, strict=True):
                np.testing.assert_allclose(e, 0.9 * p + 0.1 * q, rtol=1e-5, atol=1e-7)

        assert all(np.isfinite(losses))
        assert np.mean(losses[-5:]) < 0.7 * np.mean(losses[:5])
        assert state.pool is not None
        assert int(state.pool.ptr) == 4

    def test_validation_scores_identity_upsampler(self) -> None:
        class Nearest(nnx.Module):
            def __call__(self, x: jax.Array) -> jax.Array:
                return jnp.repeat(jnp.repeat(x, 4, axis=1), 4, axis=2)

        gt = np.random.default_rng(0).uniform(size=(2, 16, 16, 3)).astype(np.float32)
        flat_gt = np.repeat(np.repeat(gt[:, ::4, ::4], 4, axis=1), 4, axis=2)
        perfect = evaluate_sr_model(Nearest(), [{"lq": gt[:, ::4, ::4], "gt": flat_gt}])
        assert perfect["psnr"] == float("inf")
        assert perfect["ssim"] == pytest.approx(1.0)
        noisy = evaluate_sr_model(Nearest(), [{"lq": gt[:, ::4, ::4], "gt": gt}])
        assert np.isfinite(noisy["psnr"])
        assert noisy["ssim"] < 1.0


class TestRealESRGAN:
    def test_generator_loss_leaves_discriminator_stats_untouched(self) -> None:
        state = RealESRGANState.create(_ESRGAN, rngs=nnx.Rngs(0))
        rng = np.random.default_rng(1)
        gt = jnp.asarray(rng.uniform(size=(2, _GT_SIZE, _GT_SIZE, 3)), dtype=jnp.float32)
        lq = gt[:, ::4, ::4]
        pair = TrainingPair(lq=lq, gt=gt, gt_usm=gt)
        stats_before = _flat(nnx.state(state.net_d, nnx.BatchStat))

        (loss, terms), grads = nnx.value_and_grad(generator_loss, argnums=0, has_aux=True)(
            state.net_g, state.net_d, state.vgg, pair, _ESRGAN
        )
        assert np.isfinite(float(loss))
        assert float(terms.l_gan) > 0
        assert float(terms.l_percep) > 0
        g_leaves = _flat(grads)
        assert all(np.all(np.isfinite(g)) for g in g_leaves)
        assert any(np.abs(g).max() > 0 for g in g_leaves)
        for before, after in zip(
            stats_before, _flat(nnx.state(state.net_d, nnx.BatchStat)), strict=True
        ):
            np.testing.assert_array_equal(before, after)

        (_, d_terms), d_grads = nnx.value_and_grad(discriminator_loss, has_aux=True)(
            state.net_d, gt, jax.lax.stop_gradient(terms.output), _ESRGAN
        )
        assert np.isfinite(float(d_terms.l_real))
        assert np.isfinite(float(d_terms.l_fake))
        assert any(np.abs(g).max() > 0 for g in _flat(d_grads))
        stats_after = _flat(nnx.state(state.net_d, nnx.BatchStat))
        assert any(not np.array_equal(a, b) for a, b in zip(stats_before, stats_after, strict=True))

    def test_alternating_training_with_degradation_pool_and_vgg(self, image_dir: Path) -> None:
        state = RealESRGANState.create(_ESRGAN, rngs=nnx.Rngs(0))
        g_init = _flat(nnx.state(state.net_g, nnx.Param))
        d_init = _flat(nnx.state(state.net_d, nnx.Param))

        first = train_realesrgan(_ESRGAN, _iterator(image_dir), state=state, max_steps=1)
        # net_d_init_iters=1: iteration 1 only trains the discriminator.
        assert first.history[0]["l_g_gan"] == 0.0
        for a, b in zip(g_init, _flat(nnx.state(state.net_g, nnx.Param)), strict=True):
            np.testing.assert_array_equal(a, b)
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(d_init, _flat(nnx.state(state.net_d, nnx.Param)), strict=True)
        )

        result = train_realesrgan(_ESRGAN, _iterator(image_dir), state=state, max_steps=2)
        assert state.step == 3
        for record in result.history:
            assert all(np.isfinite(v) for v in record.values())
            assert record["l_g_pix"] > 0
            assert record["l_g_percep"] > 0
            assert record["l_g_gan"] > 0
            assert record["l_d_real"] > 0
            assert record["l_d_fake"] > 0
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(g_init, _flat(nnx.state(state.net_g, nnx.Param)), strict=True)
        )
        assert state.pool is not None
        assert int(state.pool.ptr) == 4

    def test_train_steps_donate_state_buffers_and_preserve_vgg(self) -> None:
        deg = DegradationConfig(scale=4, gt_size=16, resize_scales=(1.0,), resize_scales2=(1.0,))
        net_cfg = RealESRNetTrainConfig(
            net_g=RRDBNetConfig(scale=4, num_feat=8, num_block=1, num_grow_ch=4),
            degradation=deg,
            optim_g=OptimizerConfig(learning_rate=1e-3),
            ema=EMAConfig(decay=0.9),
            high_order_degradation=False,
            pool_size=4,
            total_iter=10,
        )
        net_state = RealESRNetState.create(net_cfg, rngs=nnx.Rngs(0))
        batch = {
            "lq": jax.random.uniform(jax.random.key(1), (2, 4, 4, 3), dtype=jnp.float32),
            "gt": jax.random.uniform(jax.random.key(2), (2, 16, 16, 3), dtype=jnp.float32),
        }
        key = jax.random.key(3)

        hlo_net = (
            realesrnet_train_step.lower(
                net_state.net_g,
                net_state.opt_g,
                net_state.ema,
                net_state.pool,
                batch,
                key,
                config=net_cfg,
            )
            .compile()
            .as_text()
        )
        assert hlo_net is not None
        assert "input_output_alias={" in hlo_net
        assert hlo_net.count("may-alias") + hlo_net.count("must-alias") > 0

        # Step 0 must succeed with both net_g and ema_state donated (distinct buffers).
        net_state.ema, net_state.pool, m0 = realesrnet_train_step(
            net_state.net_g,
            net_state.opt_g,
            net_state.ema,
            net_state.pool,
            batch,
            key,
            config=net_cfg,
        )
        net_state.ema, net_state.pool, m1 = realesrnet_train_step(
            net_state.net_g,
            net_state.opt_g,
            net_state.ema,
            net_state.pool,
            batch,
            key,
            config=net_cfg,
        )
        assert np.isfinite(float(m0.l_pix))
        assert np.isfinite(float(m1.l_pix))

        gan_cfg = RealESRGANTrainConfig(
            net_g=RRDBNetConfig(scale=4, num_feat=8, num_block=1, num_grow_ch=4),
            net_d=UNetDiscriminatorSNConfig(num_feat=8),
            degradation=deg,
            optim_g=OptimizerConfig(learning_rate=1e-3),
            optim_d=OptimizerConfig(learning_rate=1e-3),
            ema=EMAConfig(decay=0.9),
            perceptual=PerceptualLossConfig(layer_weights=(("conv1_2", 0.1),)),
            high_order_degradation=False,
            pool_size=4,
            total_iter=10,
        )
        gan_state = RealESRGANState.create(gan_cfg, rngs=nnx.Rngs(0))
        hlo_gan = (
            realesrgan_train_step.lower(
                gan_state.net_g,
                gan_state.net_d,
                gan_state.vgg,
                gan_state.opt_g,
                gan_state.opt_d,
                gan_state.ema,
                gan_state.pool,
                batch,
                key,
                config=gan_cfg,
                update_generator=True,
            )
            .compile()
            .as_text()
        )
        assert hlo_gan is not None
        assert "input_output_alias={" in hlo_gan
        assert hlo_gan.count("may-alias") + hlo_gan.count("must-alias") > 0

        # Both discriminator-only and joint updates succeed and keep vgg buffers live.
        gan_state.ema, gan_state.pool, mg0 = realesrgan_train_step(
            gan_state.net_g,
            gan_state.net_d,
            gan_state.vgg,
            gan_state.opt_g,
            gan_state.opt_d,
            gan_state.ema,
            gan_state.pool,
            batch,
            key,
            config=gan_cfg,
            update_generator=False,
        )
        gan_state.ema, gan_state.pool, mg1 = realesrgan_train_step(
            gan_state.net_g,
            gan_state.net_d,
            gan_state.vgg,
            gan_state.opt_g,
            gan_state.opt_d,
            gan_state.ema,
            gan_state.pool,
            batch,
            key,
            config=gan_cfg,
            update_generator=True,
        )
        assert np.isfinite(float(mg0.l_d_real))
        assert np.isfinite(float(mg1.l_g_pix))
        assert all(not leaf.is_deleted() for leaf in jax.tree.leaves(nnx.state(gan_state.vgg)))
        assert gan_state.vgg(batch["gt"])["conv1_2"].shape == (2, 16, 16, 64)


class TestCheckpointResume:
    def test_realesrnet_resume_reproduces_uninterrupted_run(
        self, image_dir: Path, tmp_path: Path
    ) -> None:
        reference = train_realesrnet(
            _ESRNET, (it_ref := _iterator(image_dir)), rngs=nnx.Rngs(0), max_steps=4
        ).state

        ckpt_cfg = CheckpointConfig(directory=tmp_path / "ckpt", save_interval_steps=2)
        with TrainingCheckpointer(ckpt_cfg) as ckpt:
            train_realesrnet(
                _ESRNET, _iterator(image_dir), rngs=nnx.Rngs(0), checkpointer=ckpt, max_steps=2
            )
            assert ckpt.latest_step() == 2

        with TrainingCheckpointer(ckpt_cfg) as ckpt:
            fresh = RealESRNetState.create(_ESRNET, rngs=nnx.Rngs(123))
            resumed_it = _iterator(image_dir)
            resumed = train_realesrnet(
                _ESRNET, resumed_it, state=fresh, checkpointer=ckpt, max_steps=2
            ).state
            assert ckpt.all_steps() == [2, 4]

        assert resumed.step == reference.step == 4
        _assert_trees_equal(nnx.state(resumed.net_g), nnx.state(reference.net_g))
        _assert_trees_equal(nnx.state(resumed.opt_g), nnx.state(reference.opt_g))
        _assert_trees_equal(resumed.ema, reference.ema)
        _assert_trees_equal(resumed.pool, reference.pool)
        next_ref, next_resumed = next(it_ref), next(resumed_it)
        for key in next_ref:
            np.testing.assert_array_equal(next_ref[key], next_resumed[key])

    def test_realesrgan_resume_and_stage_mismatch(self, image_dir: Path, tmp_path: Path) -> None:
        reference = train_realesrgan(
            _ESRGAN, _iterator(image_dir), rngs=nnx.Rngs(0), max_steps=3
        ).state

        ckpt_cfg = CheckpointConfig(directory=tmp_path / "gan", save_interval_steps=100)
        with TrainingCheckpointer(ckpt_cfg) as ckpt:
            train_realesrgan(
                _ESRGAN, _iterator(image_dir), rngs=nnx.Rngs(0), checkpointer=ckpt, max_steps=2
            )
        with TrainingCheckpointer(ckpt_cfg) as ckpt:
            resumed = train_realesrgan(
                _ESRGAN,
                _iterator(image_dir),
                state=RealESRGANState.create(_ESRGAN, rngs=nnx.Rngs(5), vgg=reference.vgg),
                checkpointer=ckpt,
                max_steps=1,
            ).state
            with pytest.raises(ValueError, match="stage"):
                ckpt.restore(RealESRNetState.create(_ESRNET, rngs=nnx.Rngs(0)))

        assert resumed.step == 3
        for name in ("net_g", "net_d", "opt_g", "opt_d"):
            _assert_trees_equal(
                nnx.state(getattr(resumed, name)), nnx.state(getattr(reference, name))
            )
        _assert_trees_equal(resumed.ema, reference.ema)
        _assert_trees_equal(resumed.pool, reference.pool)

    def test_restore_without_checkpoint_raises(self, tmp_path: Path) -> None:
        with TrainingCheckpointer(CheckpointConfig(directory=tmp_path / "empty")) as ckpt:
            assert ckpt.latest_step() is None
            with pytest.raises(FileNotFoundError):
                ckpt.restore(RealESRNetState.create(_ESRNET, rngs=nnx.Rngs(0)))

    def test_sync_checkpoint_grad_accum_and_xprof_trace(
        self, image_dir: Path, tmp_path: Path
    ) -> None:
        cfg = dataclasses.replace(
            _ESRNET,
            optim_g=OptimizerConfig(
                learning_rate=1e-3,
                optimizer_type=OptimizerType.ADAMW,
                weight_decay=1e-4,
                grad_accum_steps=2,
            ),
        )
        ref = train_realesrnet(cfg, _iterator(image_dir), rngs=nnx.Rngs(0), max_steps=4).state

        ckpt_cfg = CheckpointConfig(
            directory=tmp_path / "sync_ckpt", save_interval_steps=2, async_save=False
        )
        trace_dir = tmp_path / "xprof_trace"
        with TrainingCheckpointer(ckpt_cfg) as ckpt:
            res1 = train_realesrnet(
                cfg,
                _iterator(image_dir),
                rngs=nnx.Rngs(0),
                checkpointer=ckpt,
                max_steps=2,
                trace_dir=trace_dir,
                trace_steps=(1, 2),
            )
            assert ckpt.latest_step() == 2
        assert any(p.is_file() for p in trace_dir.rglob("*"))
        assert res1.state.step == 2

        with TrainingCheckpointer(ckpt_cfg) as ckpt:
            fresh = RealESRNetState.create(cfg, rngs=nnx.Rngs(99))
            res2 = train_realesrnet(
                cfg, _iterator(image_dir), state=fresh, checkpointer=ckpt, max_steps=2
            ).state
        assert res2.step == ref.step == 4
        _assert_trees_equal(nnx.state(res2.net_g), nnx.state(ref.net_g))
        _assert_trees_equal(nnx.state(res2.opt_g), nnx.state(ref.opt_g))

        with pytest.raises(ValueError, match="trace_steps"):
            train_realesrnet(
                cfg,
                _iterator(image_dir),
                rngs=nnx.Rngs(0),
                max_steps=1,
                trace_dir=tmp_path / "bad_trace",
                trace_steps=(3, 1),
            )


class TestDataParallel:
    def test_mesh_shards_batches_and_trains_on_local_devices(self, image_dir: Path) -> None:
        mesh = create_data_parallel_sharding()
        batch = mesh.shard_batch({"gt": np.zeros((mesh.num_devices * 2, 4, 4, 3), np.float32)})
        assert batch["gt"].sharding.is_equivalent_to(mesh.batch, 4)
        with pytest.raises(ValueError, match="divisible"):
            mesh.shard_batch({"gt": np.array(0.0, dtype=np.float32)})
        if mesh.num_devices > 1:
            with pytest.raises(ValueError, match="divisible"):
                mesh.shard_batch({"gt": np.zeros((mesh.num_devices * 2 + 1, 4), np.float32)})

        result = train_realesrnet(
            _ESRNET, _iterator(image_dir), rngs=nnx.Rngs(0), mesh=mesh, max_steps=1
        )
        assert np.isfinite(result.history[-1]["l_pix"])
        assert isinstance(result.state.net_g, RRDBNet)
        kernel = result.state.net_g.conv_first.kernel[...]
        assert kernel.sharding.is_equivalent_to(mesh.replicated, kernel.ndim)

    def test_two_device_data_parallel_step_matches_single_device(self) -> None:
        script = textwrap.dedent(
            """
            import jax, jax.numpy as jnp, numpy as np
            from flax import nnx
            from realesrgan_jax.models import RRDBNetConfig
            from realesrgan_jax.training import (
                EMAConfig, OptimizerConfig, RealESRNetState, RealESRNetTrainConfig,
                create_data_parallel_sharding, realesrnet_train_step)
            from realesrgan_jax.degradation import DegradationConfig

            assert jax.device_count() == 2, jax.devices()
            cfg = RealESRNetTrainConfig(
                net_g=RRDBNetConfig(scale=4, num_feat=8, num_block=1, num_grow_ch=4),
                degradation=DegradationConfig(scale=4, gt_size=16),
                optim_g=OptimizerConfig(learning_rate=1e-3), ema=EMAConfig(decay=0.9),
                high_order_degradation=False, pool_size=None, total_iter=10)
            rng = np.random.default_rng(0)
            batch = {"lq": rng.uniform(size=(4, 4, 4, 3)).astype(np.float32),
                     "gt": rng.uniform(size=(4, 16, 16, 3)).astype(np.float32)}
            key = jax.random.key(0)

            def run(mesh):
                s = RealESRNetState.create(cfg, rngs=nnx.Rngs(0))
                b = {k: jnp.asarray(v) for k, v in batch.items()}
                if mesh is not None:
                    mesh.replicate_module(s.net_g); mesh.replicate_module(s.opt_g)
                    s.ema = mesh.replicate(s.ema); b = mesh.shard_batch(batch)
                s.ema, _, m = realesrnet_train_step(
                    s.net_g, s.opt_g, s.ema, None, b, key, config=cfg)
                return float(m.l_pix), nnx.state(s.net_g, nnx.Param)

            mesh = create_data_parallel_sharding()
            loss_dp, params_dp = run(mesh)
            loss_1, params_1 = run(None)
            np.testing.assert_allclose(loss_dp, loss_1, rtol=1e-5)
            for a, b in zip(jax.tree.leaves(params_dp), jax.tree.leaves(params_1)):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-6)
            leaf = jax.tree.leaves(params_dp)[0]
            assert len(leaf.sharding.device_set) == 2
            print("OK")
            """
        )
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        assert proc.stdout.strip().endswith("OK")

    def test_two_device_explicit_sharding_models_training_and_resume(
        self, image_dir: Path, tmp_path: Path
    ) -> None:
        script = textwrap.dedent(
            f"""
            from pathlib import Path
            import jax, jax.numpy as jnp, numpy as np
            from flax import nnx
            from jax.sharding import AxisType
            from realesrgan_jax.data import DatasetConfig, build_realesrgan_dataset
            from realesrgan_jax.degradation import DegradationConfig
            from realesrgan_jax.models import (
                RRDBNet, RRDBNetConfig, SRVGGConfig, SRVGGNetCompact, UNetDiscriminatorSNConfig
            )
            from realesrgan_jax.training import (
                CheckpointConfig, EMAConfig, OptimizerConfig, PerceptualLossConfig,
                RealESRGANTrainConfig, RealESRNetState, RealESRNetTrainConfig,
                TrainingCheckpointer, create_data_parallel_sharding,
                train_realesrgan, train_realesrnet,
            )

            assert jax.device_count() == 2
            mesh = create_data_parallel_sharding()
            assert mesh.axis_type == AxisType.Explicit

            with jax.set_mesh(mesh.mesh):
                x_in = mesh.shard_batch({{"x": np.ones((4, 8, 8, 3), np.float32)}})["x"]
                for sc in (4, 2, 1):
                    g_cfg = RRDBNetConfig(
                        scale=sc, num_feat=8, num_block=2, num_grow_ch=4, scan_body=True
                    )
                    m = RRDBNet(g_cfg, rngs=nnx.Rngs(0))
                    mesh.replicate_module(m)
                    y = nnx.jit(lambda mod, a: mod(a))(m, x_in)
                    assert y.sharding.is_equivalent_to(mesh.batch, 4)
                for sc in (4, 2):
                    srv_cfg = SRVGGConfig(upscale=sc, num_feat=8, num_conv=2)
                    m = SRVGGNetCompact(srv_cfg, rngs=nnx.Rngs(0))
                    mesh.replicate_module(m)
                    y = nnx.jit(lambda mod, a: mod(a))(m, x_in)
                    assert y.sharding.is_equivalent_to(mesh.batch, 4)

            deg = DegradationConfig(
                scale=4, gt_size=16, resize_scales=(0.5, 1.0), resize_scales2=(1.0,)
            )
            net_cfg = RealESRNetTrainConfig(
                net_g=RRDBNetConfig(scale=4, num_feat=8, num_block=1, num_grow_ch=4),
                degradation=deg,
                optim_g=OptimizerConfig(learning_rate=1e-3),
                ema=EMAConfig(decay=0.9),
                high_order_degradation=True,
                pool_size=4,
                total_iter=10,
                log_freq=1,
            )

            def make_it():
                ds_cfg = DatasetConfig(
                    gt_root={str(image_dir)!r}, crop_size=32, batch_size=2, seed=7
                )
                return iter(build_realesrgan_dataset(ds_cfg))

            ref = train_realesrnet(
                net_cfg, make_it(), rngs=nnx.Rngs(0), mesh=mesh, max_steps=4
            ).state
            ckpt_cfg = CheckpointConfig(
                directory=Path({str(tmp_path)!r}) / "dp_ckpt", save_interval_steps=2
            )
            with TrainingCheckpointer(ckpt_cfg) as ckpt:
                train_realesrnet(
                    net_cfg,
                    make_it(),
                    rngs=nnx.Rngs(0),
                    checkpointer=ckpt,
                    mesh=mesh,
                    max_steps=2,
                )
            with TrainingCheckpointer(ckpt_cfg) as ckpt:
                fresh = RealESRNetState.create(net_cfg, rngs=nnx.Rngs(99))
                resumed = train_realesrnet(
                    net_cfg,
                    make_it(),
                    state=fresh,
                    checkpointer=ckpt,
                    mesh=mesh,
                    max_steps=2,
                ).state

            assert resumed.step == ref.step == 4
            for leaf in jax.tree.leaves(nnx.state(resumed.net_g, nnx.Param)):
                assert len(leaf.sharding.device_set) == 2
            ref_leaves = jax.tree.leaves(nnx.state(ref.net_g))
            res_leaves = jax.tree.leaves(nnx.state(resumed.net_g))
            for a, b in zip(res_leaves, ref_leaves, strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5)

            gan_cfg = RealESRGANTrainConfig(
                net_g=RRDBNetConfig(scale=4, num_feat=8, num_block=1, num_grow_ch=4),
                net_d=UNetDiscriminatorSNConfig(num_feat=8),
                degradation=deg,
                optim_g=OptimizerConfig(learning_rate=1e-3),
                optim_d=OptimizerConfig(learning_rate=1e-3),
                ema=EMAConfig(decay=0.9),
                perceptual=PerceptualLossConfig(layer_weights=(("conv1_2", 0.1),)),
                high_order_degradation=True,
                pool_size=4,
                total_iter=10,
                log_freq=1,
            )
            gan_res = train_realesrgan(gan_cfg, make_it(), rngs=nnx.Rngs(0), mesh=mesh, max_steps=2)
            assert all(np.isfinite(v) for v in gan_res.history[-1].values())
            assert len(jax.tree.leaves(nnx.state(gan_res.state.net_d))[0].sharding.device_set) == 2
            print("OK")
            """
        )
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        assert proc.stdout.strip().endswith("OK")


def test_optax_chain_matches_pytorch_adam_first_step() -> None:
    # PyTorch Adam's first update is lr * sign(g) for non-zero gradients (bias-corrected).
    tx = OptimizerConfig(learning_rate=0.1).build()
    params = {"w": jnp.zeros((3,))}
    grads = {"w": jnp.array([2.0, -0.5, 1e-3])}
    updates, _ = tx.update(grads, tx.init(params), params)
    assert isinstance(updates, dict)
    assert isinstance(updates["w"], jax.Array)
    np.testing.assert_allclose(updates["w"], -0.1 * np.sign(grads["w"]), rtol=1e-3)
    assert isinstance(tx, optax.GradientTransformation)
