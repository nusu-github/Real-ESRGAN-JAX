"""Behavioral tests for DNI, tiled inference, RGBA/uint16 handling, and face hook."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.inference import (
    AlphaUpsamplerMode,
    FaceEnhancerProtocol,
    ImageMode,
    RealESRGANUpsampler,
    UpsamplerConfig,
    interpolate_params,
    load_image,
    pad_for_inference,
    run_tiled,
    save_image,
    unpad_output,
)
from realesrgan_jax.models import RRDBNet, RRDBNetConfig, SRVGGConfig, SRVGGNetCompact

if TYPE_CHECKING:
    from pathlib import Path


class _NearestScaleModel(nnx.Module):
    """Exact deterministic nearest-neighbor upscaler for verifying tiling & padding math."""

    def __init__(self, scale: int) -> None:
        self.scale = scale

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.repeat(jnp.repeat(x, self.scale, axis=1), self.scale, axis=2)


class _RecordingFaceEnhancer:
    """Test double satisfying FaceEnhancerProtocol."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...] | None, float]] = []

    def enhance(
        self,
        image_rgb_uint8: np.ndarray,
        background_rgb_uint8: np.ndarray | None = None,
        weight: float = 0.5,
    ) -> np.ndarray:
        assert image_rgb_uint8.dtype == np.uint8
        if background_rgb_uint8 is not None:
            assert background_rgb_uint8.dtype == np.uint8
        self.calls.append(
            (
                image_rgb_uint8.shape,
                None if background_rgb_uint8 is None else background_rgb_uint8.shape,
                weight,
            )
        )
        base = background_rgb_uint8 if background_rgb_uint8 is not None else image_rgb_uint8
        # Return a distinguishable modified copy to confirm upsampler uses the enhanced output.
        return np.clip(base.astype(np.int32) + 5, 0, 255).astype(np.uint8)


class TestDNI:
    def test_interpolate_params_endpoints_midpoint_and_validation(self) -> None:
        cfg = SRVGGConfig(num_feat=4, num_conv=1, upscale=2)
        model_a = SRVGGNetCompact(cfg, rngs=nnx.Rngs(1))
        model_b = SRVGGNetCompact(cfg, rngs=nnx.Rngs(2))
        state_a = nnx.state(model_a)
        state_b = nnx.state(model_b)

        s1 = interpolate_params(state_a, state_b, alpha=1.0)
        s0 = interpolate_params(state_a, state_b, alpha=0.0)
        s_mid = interpolate_params(state_a, state_b, alpha=0.5)

        for a, b, v1, v0, vm in zip(
            jax.tree.leaves(state_a),
            jax.tree.leaves(state_b),
            jax.tree.leaves(s1),
            jax.tree.leaves(s0),
            jax.tree.leaves(s_mid),
            strict=True,
        ):
            np.testing.assert_allclose(v1, a, atol=1e-6)
            np.testing.assert_allclose(v0, b, atol=1e-6)
            np.testing.assert_allclose(vm, 0.5 * (a + b), atol=1e-6)

        # Updating a model with interpolated state changes inference seamlessly.
        nnx.update(model_a, s_mid)
        x = jax.random.uniform(jax.random.PRNGKey(0), (1, 4, 4, 3))
        out = model_a(x)
        assert jnp.all(jnp.isfinite(out))

        with pytest.raises(ValueError, match="alpha"):
            interpolate_params(state_a, state_b, alpha=1.2)

        wrong_model = SRVGGNetCompact(
            SRVGGConfig(num_feat=8, num_conv=1, upscale=2), rngs=nnx.Rngs(3)
        )
        with pytest.raises(ValueError, match="Shape mismatch"):
            interpolate_params(state_a, nnx.state(wrong_model), alpha=0.5)


class TestPaddingAndTiling:
    @pytest.mark.parametrize(("scale", "expected_mod"), [(1, 4), (2, 2), (4, 1)])
    def test_pad_and_unpad_restores_exact_scaled_size(self, scale: int, expected_mod: int) -> None:
        img = jnp.arange(1 * 7 * 9 * 3, dtype=jnp.float32).reshape(1, 7, 9, 3)
        padded, info = pad_for_inference(img, scale=scale, pre_pad=5)  # type: ignore[arg-type]
        assert padded.shape[1] % expected_mod == 0
        assert padded.shape[2] % expected_mod == 0

        upscaled = jnp.repeat(jnp.repeat(padded, scale, axis=1), scale, axis=2)
        cropped = unpad_output(upscaled, scale=scale, pad_info=info)  # type: ignore[arg-type]
        expected = jnp.repeat(jnp.repeat(img, scale, axis=1), scale, axis=2)
        np.testing.assert_array_equal(cropped, expected)

    def test_run_tiled_exact_match_and_single_static_shape(self) -> None:
        seen_shapes: set[tuple[int, ...]] = set()
        scale = 2

        def recording_forward(tile: jax.Array) -> jax.Array:
            seen_shapes.add(tile.shape)
            return jnp.repeat(jnp.repeat(tile, scale, axis=1), scale, axis=2)

        # Non-divisible size (17x23) exercises interior, edge, and corner tiles.
        x = jax.random.uniform(jax.random.PRNGKey(5), (1, 17, 23, 3))
        tiled = run_tiled(recording_forward, x, scale=scale, tile_size=8, tile_pad=3)
        expected = jnp.repeat(jnp.repeat(x, scale, axis=1), scale, axis=2)
        np.testing.assert_array_equal(tiled, expected)
        # All tiles must share a single static shape to prevent XLA recompilation.
        assert len(seen_shapes) == 1

    @pytest.mark.parametrize("img_hw", [(6, 6), (17, 23), (25, 17)])
    def test_batched_tiled_inference_matches_single_tile_and_static_shape(
        self, img_hw: tuple[int, int]
    ) -> None:
        h, w = img_hw
        scale = 4
        model = SRVGGNetCompact(
            SRVGGConfig(num_feat=8, num_conv=2, upscale=scale),
            rngs=nnx.Rngs(7),
        )

        # Verify run_tiled compiles a single static batched shape and reduces call count.
        seen_shapes: list[tuple[int, ...]] = []

        @nnx.jit
        def jit_model(m: SRVGGNetCompact, inp: jax.Array) -> jax.Array:
            return m(inp)

        def recording_forward(batch_tiles: jax.Array) -> jax.Array:
            seen_shapes.append(tuple(batch_tiles.shape))
            return jit_model(model, batch_tiles)

        x = jax.random.uniform(jax.random.PRNGKey(13), (1, h, w, 3), dtype=jnp.float32)
        out_b1 = run_tiled(recording_forward, x, scale=scale, tile_size=8, tile_pad=3)
        calls_b1 = len(seen_shapes)
        seen_shapes.clear()

        out_b4 = run_tiled(
            recording_forward, x, scale=scale, tile_size=8, tile_pad=3, tile_batch_size=4
        )
        assert len(set(seen_shapes)) == 1
        assert seen_shapes[0][0] == 4
        assert len(seen_shapes) == (calls_b1 + 3) // 4
        np.testing.assert_allclose(np.asarray(out_b4), np.asarray(out_b1), atol=1e-5, rtol=1e-5)

        # Verify end-to-end RealESRGANUpsampler.enhance matches between tile_batch_size=1 and 4.
        img_u8 = np.random.default_rng(h * 100 + w).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        up_b1 = RealESRGANUpsampler(
            model,
            UpsamplerConfig(scale=scale, tile_size=8, tile_pad=3, tile_batch_size=1, pre_pad=2),
        )
        up_b4 = RealESRGANUpsampler(
            model,
            UpsamplerConfig(scale=scale, tile_size=8, tile_pad=3, tile_batch_size=4, pre_pad=2),
        )
        res_b1, mode_b1 = up_b1.enhance(img_u8)
        res_b4, mode_b4 = up_b4.enhance(img_u8)
        assert mode_b1 == mode_b4 == ImageMode.RGB
        np.testing.assert_array_equal(res_b4, res_b1)

    def test_invalid_tile_batch_size_raises(self) -> None:
        with pytest.raises(ValueError, match="tile_batch_size"):
            UpsamplerConfig(tile_batch_size=0)
        x = jnp.zeros((1, 8, 8, 3), dtype=jnp.float32)
        with pytest.raises(ValueError, match="tile_batch_size"):
            run_tiled(lambda t: t, x, scale=1, tile_size=4, tile_batch_size=0)

    @pytest.mark.parametrize("scale", [1, 2, 4])
    def test_tiled_rrdbnet_on_odd_dimensions(self, scale: int) -> None:
        cfg = RRDBNetConfig(scale=scale, num_feat=4, num_block=1, num_grow_ch=2)  # type: ignore[arg-type]
        model = RRDBNet(cfg, rngs=nnx.Rngs(0))
        upsampler = RealESRGANUpsampler(
            model,
            UpsamplerConfig(scale=scale, tile_size=8, tile_pad=4, pre_pad=3),  # type: ignore[arg-type]
        )
        img = np.random.default_rng(0).integers(0, 256, size=(13, 15, 3), dtype=np.uint8)
        out, mode = upsampler.enhance(img)
        assert mode == ImageMode.RGB
        assert out.dtype == np.uint8
        assert out.shape == (13 * scale, 15 * scale, 3)


class TestRealESRGANUpsampler:
    def test_dtypes_modes_alpha_and_outscale(self) -> None:
        model = _NearestScaleModel(scale=4)
        upsampler = RealESRGANUpsampler(
            model,
            UpsamplerConfig(scale=4, tile_size=0, pre_pad=2),
        )

        # uint8 RGB + arbitrary outscale=2.5
        rgb_u8 = np.random.default_rng(1).integers(0, 256, size=(8, 10, 3), dtype=np.uint8)
        out_u8, mode_u8 = upsampler.enhance(rgb_u8, outscale=2.5)
        assert mode_u8 == ImageMode.RGB
        assert out_u8.dtype == np.uint8
        assert out_u8.shape == (20, 25, 3)

        # uint16 RGB preserves 16-bit dynamic range.
        rgb_u16 = np.full((6, 6, 3), 50000, dtype=np.uint16)
        out_u16, _ = upsampler.enhance(rgb_u16)
        assert out_u16.dtype == np.uint16
        assert out_u16.shape == (24, 24, 3)
        np.testing.assert_allclose(out_u16, 50000, atol=2)

        # float32 grayscale (2D) preserves float32 and 2D shape.
        gray_f32 = np.linspace(0.0, 1.0, 48, dtype=np.float32).reshape(6, 8)
        out_gray, mode_gray = upsampler.enhance(gray_f32)
        assert mode_gray == ImageMode.L
        assert out_gray.dtype == np.float32
        assert out_gray.shape == (24, 32)
        assert float(out_gray.min()) >= 0.0
        assert float(out_gray.max()) <= 1.0

        # RGBA with both alpha upsampler modes.
        rgba = np.zeros((6, 8, 4), dtype=np.uint8)
        rgba[:, :, :3] = 100
        rgba[:, :, 3] = 200
        for alpha_mode in (AlphaUpsamplerMode.REALESRGAN, AlphaUpsamplerMode.BICUBIC):
            out_rgba, mode_rgba = upsampler.enhance(rgba, alpha_upsampler=alpha_mode)
            assert mode_rgba == ImageMode.RGBA
            assert out_rgba.shape == (24, 32, 4)
            assert out_rgba.dtype == np.uint8
            np.testing.assert_allclose(out_rgba[:, :, 3], 200, atol=2)

    def test_face_enhancer_protocol_integration_with_rgba(self) -> None:
        model = _NearestScaleModel(scale=2)
        face_hook = _RecordingFaceEnhancer()
        assert isinstance(face_hook, FaceEnhancerProtocol)

        upsampler = RealESRGANUpsampler(
            model,
            UpsamplerConfig(scale=2, pre_pad=0),
            face_enhancer=face_hook,
        )
        rgba = np.full((8, 10, 4), 100, dtype=np.uint8)
        rgba[:, :, 3] = 180
        out, mode = upsampler.enhance(rgba, face_weight=0.7)

        assert mode == ImageMode.RGBA
        assert out.shape == (16, 20, 4)
        assert face_hook.calls == [((8, 10, 3), (16, 20, 3), 0.7)]
        # RGB channels reflect face enhancer's +5 adjustment while alpha stays intact.
        np.testing.assert_array_equal(out[:, :, :3], 105)
        np.testing.assert_allclose(out[:, :, 3], 180, atol=2)

    def test_image_io_roundtrip_rgb_rgba_uint16(self, tmp_path: Path) -> None:
        rgb = np.array([[[255, 0, 10], [0, 128, 255]]], dtype=np.uint8)
        rgb_path = tmp_path / "nested" / "rgb.png"
        save_image(rgb, rgb_path)
        np.testing.assert_array_equal(load_image(rgb_path), rgb)

        rgba = np.array([[[10, 20, 30, 128], [40, 50, 60, 255]]], dtype=np.uint8)
        rgba_path = tmp_path / "rgba.png"
        save_image(rgba, rgba_path)
        np.testing.assert_array_equal(load_image(rgba_path), rgba)

        u16 = np.array([[[1000, 30000, 65000]]], dtype=np.uint16)
        u16_path = tmp_path / "u16.png"
        save_image(u16, u16_path)
        loaded_u16 = load_image(u16_path)
        assert loaded_u16.dtype == np.uint16
        np.testing.assert_array_equal(loaded_u16, u16)
