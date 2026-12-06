"""Behavioral tests for super-resolution, discriminator, and VGG19 NNX models."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.models import (
    RRDB,
    ActivationType,
    PReLU,
    ResidualDenseBlock,
    RRDBNet,
    RRDBNetConfig,
    SpectralNormConv,
    SRVGGConfig,
    SRVGGNetCompact,
    UNetDiscriminatorSN,
    UNetDiscriminatorSNConfig,
    VGG19Config,
    VGG19FeatureExtractor,
    pixel_shuffle,
    pixel_unshuffle,
)
from realesrgan_jax.types import Precision


class TestPixelShuffleUnshuffle:
    @pytest.mark.parametrize("scale", [1, 2, 4])
    def test_unshuffle_channel_order_matches_basicsr(self, scale: int) -> None:
        h, w, c = 3, 4, 3
        x = jnp.arange(2 * (h * scale) * (w * scale) * c, dtype=jnp.float32).reshape(
            2, h * scale, w * scale, c
        )
        y = pixel_unshuffle(x, scale)
        assert y.shape == (2, h, w, c * scale * scale)

        # Verify BasicSR's exact (c, s_h, s_w) channel ordering.
        for ch in range(c):
            for dy in range(scale):
                for dx in range(scale):
                    out_ch = ch * scale * scale + dy * scale + dx
                    expected = x[:, dy::scale, dx::scale, ch]
                    np.testing.assert_array_equal(y[:, :, :, out_ch], expected)

        # Pixel shuffle must be the exact inverse of pixel unshuffle.
        restored = pixel_shuffle(y, scale)
        np.testing.assert_array_equal(restored, x)

    def test_invalid_divisibility_raises(self) -> None:
        x = jnp.zeros((1, 5, 6, 3), dtype=jnp.float32)
        with pytest.raises(ValueError, match="divisible"):
            pixel_unshuffle(x, 2)

        y = jnp.zeros((1, 4, 4, 5), dtype=jnp.float32)
        with pytest.raises(ValueError, match="divisible"):
            pixel_shuffle(y, 2)


class TestRRDBNet:
    @pytest.mark.parametrize("scale", [1, 2, 4])
    def test_forward_shapes_jit_and_gradients(self, scale: int) -> None:
        cfg = RRDBNetConfig(
            num_in_ch=3,
            num_out_ch=3,
            scale=scale,  # type: ignore[arg-type]
            num_feat=8,
            num_block=2,
            num_grow_ch=4,
        )
        model = RRDBNet(cfg, rngs=nnx.Rngs(0))
        x = jax.random.uniform(jax.random.key(1), (2, 8, 12, 3), dtype=jnp.float32)

        eager_out = model(x)
        assert eager_out.shape == (2, 8 * scale, 12 * scale, 3)
        assert jnp.all(jnp.isfinite(eager_out))

        @nnx.jit
        def forward_jit(m: RRDBNet, inp: jax.Array) -> jax.Array:
            return m(inp)

        jit_out = forward_jit(model, x)
        np.testing.assert_allclose(jit_out, eager_out, atol=1e-5, rtol=1e-5)

        def loss_fn(m: RRDBNet, inp: jax.Array) -> jax.Array:
            return jnp.mean(m(inp) ** 2)

        loss, grads = nnx.value_and_grad(loss_fn)(model, x)
        assert jnp.isfinite(loss)
        grad_leaves = jax.tree.leaves(grads)
        assert len(grad_leaves) > 0
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
        assert any(float(jnp.max(jnp.abs(g))) > 0.0 for g in grad_leaves)

    def test_zeroed_residual_blocks_act_as_identity(self) -> None:
        rdb = ResidualDenseBlock(num_feat=8, num_grow_ch=4, rngs=nnx.Rngs(0))
        rrdb = RRDB(num_feat=8, num_grow_ch=4, rngs=nnx.Rngs(1))

        for block in (rdb, rrdb):
            state = nnx.state(block)
            nnx.update(block, jax.tree.map(jnp.zeros_like, state))

        x = jax.random.normal(jax.random.key(42), (1, 6, 6, 8))
        # Zeroed RDB: 0 * 0.2 + x == x.
        np.testing.assert_allclose(rdb(x), x, atol=1e-6)
        # Zeroed RRDB: three identity RDBs followed by out * 0.2 + x == 1.2 * x.
        np.testing.assert_allclose(rrdb(x), 1.2 * x, atol=1e-6)

    def test_remat_matches_plain_forward_and_gradients(self) -> None:
        base = RRDBNetConfig(scale=4, num_feat=8, num_block=2, num_grow_ch=4)
        plain = RRDBNet(base, rngs=nnx.Rngs(0))
        remat = RRDBNet(dataclasses.replace(base, remat=True), rngs=nnx.Rngs(0))
        x = jax.random.uniform(jax.random.key(3), (1, 6, 6, 3))

        def loss_fn(m: RRDBNet) -> jax.Array:
            return jnp.mean(m(x) ** 2)

        @nnx.jit
        def value_and_grad(m: RRDBNet) -> tuple[jax.Array, nnx.State]:
            return nnx.value_and_grad(loss_fn)(m)

        loss_p, grads_p = value_and_grad(plain)
        loss_r, grads_r = value_and_grad(remat)
        np.testing.assert_allclose(loss_r, loss_p, rtol=1e-6)
        flat_p = dict(nnx.to_flat_state(grads_p))
        flat_r = dict(nnx.to_flat_state(grads_r))
        assert flat_p.keys() == flat_r.keys()
        for path, g in flat_p.items():
            np.testing.assert_allclose(flat_r[path], g, rtol=1e-5, atol=1e-7)

    def test_mixed_precision_compute_dtype(self) -> None:
        cfg = RRDBNetConfig(
            scale=4,
            num_feat=8,
            num_block=1,
            num_grow_ch=4,
            dtype=Precision.BFLOAT16,
            param_dtype=Precision.FLOAT32,
        )
        model = RRDBNet(cfg, rngs=nnx.Rngs(0))
        x = jnp.ones((1, 4, 4, 3), dtype=jnp.float32)
        out = model(x)
        assert out.dtype == jnp.bfloat16
        assert model.conv_first.kernel[...].dtype == jnp.float32

    @pytest.mark.parametrize("remat", [False, True])
    def test_scan_body_matches_list_forward_and_gradients(self, remat: bool) -> None:
        from realesrgan_jax.weights import load_rrdbnet_weights

        num_block = 4
        rng = np.random.default_rng(19)
        sd: dict[str, np.ndarray] = {
            "conv_first.weight": rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.1,
            "conv_first.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
            "conv_body.weight": rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.1,
            "conv_body.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
            "conv_up1.weight": rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.1,
            "conv_up1.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
            "conv_up2.weight": rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.1,
            "conv_up2.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
            "conv_hr.weight": rng.standard_normal((8, 8, 3, 3)).astype(np.float32) * 0.1,
            "conv_hr.bias": rng.standard_normal((8,)).astype(np.float32) * 0.1,
            "conv_last.weight": rng.standard_normal((3, 8, 3, 3)).astype(np.float32) * 0.1,
            "conv_last.bias": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        }
        in_ch_list = [8, 12, 16, 20, 24]
        out_ch_list = [4, 4, 4, 4, 8]
        for idx in range(num_block):
            for rdb in ("rdb1", "rdb2", "rdb3"):
                for c_idx, (ic, oc) in enumerate(
                    zip(in_ch_list, out_ch_list, strict=True), start=1
                ):
                    sd[f"body.{idx}.{rdb}.conv{c_idx}.weight"] = (
                        rng.standard_normal((oc, ic, 3, 3)).astype(np.float32) * 0.05
                    )
                    sd[f"body.{idx}.{rdb}.conv{c_idx}.bias"] = (
                        rng.standard_normal((oc,)).astype(np.float32) * 0.05
                    )

        plain = RRDBNet(
            RRDBNetConfig(scale=4, num_feat=8, num_block=num_block, num_grow_ch=4, remat=remat),
            rngs=nnx.Rngs(0),
        )
        scanned = RRDBNet(
            RRDBNetConfig(
                scale=4, num_feat=8, num_block=num_block, num_grow_ch=4, remat=remat, scan_body=True
            ),
            rngs=nnx.Rngs(1),
        )
        load_rrdbnet_weights(plain, sd)
        load_rrdbnet_weights(scanned, sd)

        x = jax.random.uniform(jax.random.key(7), (1, 8, 8, 3))
        out_plain = plain(x)
        out_scanned = scanned(x)
        np.testing.assert_allclose(out_scanned, out_plain, atol=1e-5, rtol=1e-5)

        @nnx.jit
        def value_and_grad(m: RRDBNet) -> tuple[jax.Array, nnx.State]:
            def loss_fn(net: RRDBNet) -> jax.Array:
                return jnp.mean(net(x) ** 2)

            return nnx.value_and_grad(loss_fn)(m)

        loss_p, grads_p = value_and_grad(plain)
        loss_s, grads_s = value_and_grad(scanned)
        np.testing.assert_allclose(loss_s, loss_p, rtol=1e-5, atol=1e-6)

        flat_p = dict(nnx.to_flat_state(grads_p))
        flat_s = dict(nnx.to_flat_state(grads_s))
        for path, g_arr in flat_p.items():
            if path[0] == "body":
                block_idx = path[1]
                assert isinstance(block_idx, int)
                scan_path = ("body", *path[2:])
                np.testing.assert_allclose(
                    np.asarray(flat_s[scan_path])[block_idx],
                    np.asarray(g_arr),
                    rtol=1e-4,
                    atol=1e-6,
                )
            else:
                np.testing.assert_allclose(
                    np.asarray(flat_s[path]), np.asarray(g_arr), rtol=1e-4, atol=1e-6
                )

        if not remat:

            @nnx.jit
            def jit_fwd(m: RRDBNet, inp: jax.Array) -> jax.Array:
                return m(inp)

            hlo_plain = jit_fwd.lower(plain, x).compile().as_text()
            hlo_scan = jit_fwd.lower(scanned, x).compile().as_text()
            assert hlo_plain is not None
            assert hlo_scan is not None
            convs_plain = sum("convolution(" in line for line in hlo_plain.splitlines())
            convs_scan = sum("convolution(" in line for line in hlo_scan.splitlines())
            assert convs_scan < convs_plain


class TestSRVGGNetCompact:
    @pytest.mark.parametrize(
        "act_type",
        [ActivationType.PRELU, ActivationType.RELU, ActivationType.LEAKY_RELU],
    )
    @pytest.mark.parametrize("upscale", [1, 2, 4])
    def test_forward_jit_and_grad(self, act_type: ActivationType, upscale: int) -> None:
        cfg = SRVGGConfig(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=8,
            num_conv=2,
            upscale=upscale,  # type: ignore[arg-type]
            act_type=act_type,
        )
        model = SRVGGNetCompact(cfg, rngs=nnx.Rngs(3))
        x = jax.random.uniform(jax.random.key(4), (2, 6, 8, 3))

        out = model(x)
        assert out.shape == (2, 6 * upscale, 8 * upscale, 3)
        assert jnp.all(jnp.isfinite(out))

        @nnx.jit
        def step(m: SRVGGNetCompact, inp: jax.Array) -> tuple[jax.Array, nnx.State]:
            def loss_fn(net: SRVGGNetCompact) -> jax.Array:
                return jnp.mean(net(inp) ** 2)

            return nnx.value_and_grad(loss_fn)(m)

        loss, grads = step(model, x)
        assert jnp.isfinite(loss)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))

    def test_prelu_per_channel_slopes(self) -> None:
        prelu = PReLU(num_parameters=3, init=0.25)
        prelu.weight[...] = jnp.array([0.1, 0.5, -0.2], dtype=jnp.float32)
        x = jnp.array([[[[2.0, -4.0, -5.0], [-10.0, 3.0, 0.0]]]], dtype=jnp.float32)
        expected = jnp.array([[[[2.0, -2.0, 1.0], [-1.0, 3.0, 0.0]]]], dtype=jnp.float32)
        np.testing.assert_allclose(prelu(x), expected, atol=1e-6)

        for dtype in (jnp.float32, jnp.float16, jnp.bfloat16):
            p = PReLU(num_parameters=4, dtype=dtype, param_dtype=jnp.float32)
            p.weight[...] = jnp.array([-0.3, 0.0, 0.25, 1.5], dtype=jnp.float32)
            inp = jax.random.normal(jax.random.key(11), (1, 4, 4, 4), dtype=dtype)
            out = p(inp)
            assert out.dtype == dtype
            ref = jnp.where(inp >= 0, inp, inp * p.weight[...].astype(dtype))
            np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))

    def test_zeroed_convs_match_nearest_skip_connection(self) -> None:
        cfg = SRVGGConfig(num_feat=8, num_conv=2, upscale=4)
        model = SRVGGNetCompact(cfg, rngs=nnx.Rngs(0))
        state = nnx.state(model)
        nnx.update(model, jax.tree.map(jnp.zeros_like, state))

        x = jax.random.uniform(jax.random.key(7), (1, 4, 5, 3))
        out = model(x)
        expected = jnp.repeat(jnp.repeat(x, 4, axis=1), 4, axis=2)
        np.testing.assert_allclose(out, expected, atol=1e-6)


class TestSpectralNormAndDiscriminator:
    def test_spectral_norm_converges_to_unit_spectral_norm(self) -> None:
        layer = SpectralNormConv(
            in_features=6,
            out_features=12,
            kernel_size=(3, 3),
            n_power_iterations=100,
            rngs=nnx.Rngs(0),
        )
        # Scale kernel up aggressively to confirm normalization divides by true sigma.
        layer.kernel[...] = layer.kernel[...] * 7.5
        w_sn = layer.normalized_kernel(update_stats=True)
        w_mat = np.transpose(np.asarray(w_sn), (3, 2, 0, 1)).reshape(12, -1)
        top_sv = float(np.linalg.svd(w_mat, compute_uv=False)[0])
        np.testing.assert_allclose(top_sv, 1.0, atol=1e-3)

    def test_update_stats_toggle_controls_mutation(self) -> None:
        layer = SpectralNormConv(
            in_features=4,
            out_features=8,
            kernel_size=(3, 3),
            n_power_iterations=1,
            rngs=nnx.Rngs(10),
        )
        # Perturb kernel so another power iteration changes u and v.
        layer.kernel[...] = jax.random.normal(jax.random.key(99), layer.kernel[...].shape)
        u_before = np.asarray(layer.u[...]).copy()
        v_before = np.asarray(layer.v[...]).copy()

        x = jax.random.normal(jax.random.key(1), (1, 8, 8, 4))
        _ = layer(x, update_stats=False)
        np.testing.assert_array_equal(np.asarray(layer.u[...]), u_before)
        np.testing.assert_array_equal(np.asarray(layer.v[...]), v_before)

        _ = layer(x, update_stats=True)
        assert not np.allclose(np.asarray(layer.u[...]), u_before)

    @pytest.mark.parametrize("skip_connection", [True, False])
    def test_unet_discriminator_jit_and_value_and_grad(self, skip_connection: bool) -> None:
        cfg = UNetDiscriminatorSNConfig(
            num_in_ch=3,
            num_feat=8,
            skip_connection=skip_connection,
        )
        disc = UNetDiscriminatorSN(cfg, rngs=nnx.Rngs(0))
        x = jax.random.uniform(jax.random.key(2), (2, 32, 32, 3))

        @nnx.jit
        def train_step(model: UNetDiscriminatorSN, inp: jax.Array) -> tuple[jax.Array, nnx.State]:
            def loss_fn(m: UNetDiscriminatorSN) -> jax.Array:
                logits = m(inp, update_stats=True)
                return jnp.mean(logits**2)

            return nnx.value_and_grad(loss_fn)(model)

        logits_eval = disc(x, update_stats=False)
        assert logits_eval.shape == (2, 32, 32, 1)
        assert jnp.all(jnp.isfinite(logits_eval))

        loss, grads = train_step(disc, x)
        assert jnp.isfinite(loss)
        grad_leaves = jax.tree.leaves(grads)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
        assert any(float(jnp.max(jnp.abs(g))) > 0.0 for g in grad_leaves)


class TestVGG19FeatureExtractor:
    def test_truncation_feature_shapes_and_input_grad(self) -> None:
        cfg = VGG19Config(layer_names=("conv1_2", "conv2_2", "conv3_4"))
        vgg = VGG19FeatureExtractor(cfg, rngs=nnx.Rngs(0))
        # Deeper layers beyond conv3_4 must not be instantiated.
        assert "conv3_4" in vgg.convs
        assert "conv4_1" not in vgg.convs
        assert "conv5_4" not in vgg.convs

        x = jax.random.uniform(jax.random.key(5), (1, 32, 32, 3))
        feats = vgg(x)
        assert set(feats.keys()) == {"conv1_2", "conv2_2", "conv3_4"}
        assert feats["conv1_2"].shape == (1, 32, 32, 64)
        assert feats["conv2_2"].shape == (1, 16, 16, 128)
        assert feats["conv3_4"].shape == (1, 8, 8, 256)

        # Gradients w.r.t. input image must be finite for perceptual loss optimization.
        @nnx.jit
        def input_grad(m: VGG19FeatureExtractor, inp: jax.Array) -> jax.Array:
            def loss_fn(img: jax.Array) -> jax.Array:
                return sum(jnp.mean(v**2) for v in m(img).values())  # type: ignore[return-value]

            return jax.grad(loss_fn)(inp)

        g = input_grad(vgg, x)
        assert g.shape == x.shape
        assert jnp.all(jnp.isfinite(g))

    def test_range_norm_and_remove_pooling(self) -> None:
        cfg_01 = VGG19Config(layer_names=("conv1_2", "conv2_2"), range_norm=False)
        cfg_m11 = VGG19Config(layer_names=("conv1_2", "conv2_2"), range_norm=True)
        vgg_01 = VGG19FeatureExtractor(cfg_01, rngs=nnx.Rngs(0))
        vgg_m11 = VGG19FeatureExtractor(cfg_m11, rngs=nnx.Rngs(0))

        x_01 = jax.random.uniform(jax.random.key(8), (1, 16, 16, 3))
        x_m11 = x_01 * 2.0 - 1.0
        out_01 = vgg_01(x_01)
        out_m11 = vgg_m11(x_m11)
        for k in ("conv1_2", "conv2_2"):
            np.testing.assert_allclose(out_01[k], out_m11[k], atol=1e-5)

        cfg_nopool = VGG19Config(layer_names=("conv1_2", "conv2_2"), remove_pooling=True)
        vgg_nopool = VGG19FeatureExtractor(cfg_nopool, rngs=nnx.Rngs(0))
        out_nopool = vgg_nopool(x_01)
        assert out_nopool["conv2_2"].shape == (1, 16, 16, 128)
