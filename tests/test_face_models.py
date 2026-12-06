"""Behavioral, JIT, and synthetic weight-conversion tests for JAX face models."""

import io
import math
import pickle
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.face import (
    ConstantInput,
    EqualLinear,
    GFPGANConfig,
    GFPGANv1Clean,
    ModulatedConv2d,
    ParseNet,
    ParseNetConfig,
    PriorBox,
    RetinaFace,
    RetinaFaceConfig,
    StyledConv,
    StyleGAN2GeneratorClean,
    ToRGB,
    decode_boxes,
    decode_landmarks,
    load_gfpgan_weights,
    load_parsenet_weights,
    load_retinaface_weights,
    nms_boxes,
)
from realesrgan_jax.face._stylegan2 import _bilinear_resize_nhwc
from realesrgan_jax.weights import load_pytorch_state_dict

# ---------------------------------------------------------------------------
# Helper to synthesize a PyTorch ZIP .pth checkpoint without torch
# ---------------------------------------------------------------------------


class _FakeRebuildTensorV2:
    """Picklable proxy serialized as ``torch._utils._rebuild_tensor_v2``."""

    def __init__(self, storage_key: str, storage_type: str, arr: np.ndarray) -> None:
        self.storage_key = storage_key
        self.storage_type = storage_type
        self.arr = arr


def _write_synthetic_pytorch_zip_pth(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a PyTorch ZIP-format ``.pth`` archive readable by ``load_pytorch_state_dict``."""
    dtype_to_storage = {
        np.dtype("float32"): "FloatStorage",
        np.dtype("int64"): "LongStorage",
    }

    storage_payloads: dict[str, bytes] = {}
    storage_meta: dict[str, tuple[str, int]] = {}
    payload_dict: dict[str, Any] = {}

    for idx, (name, arr) in enumerate(tensors.items()):
        key = str(idx)
        c_arr = np.ascontiguousarray(arr)
        storage_type = dtype_to_storage[c_arr.dtype]
        storage_payloads[key] = c_arr.tobytes()
        storage_meta[key] = (storage_type, int(c_arr.size))
        payload_dict[name] = _FakeRebuildTensorV2(key, storage_type, c_arr)

    class _StorageMarker:
        def __init__(self, key: str) -> None:
            self.key = key

    class _StorageClassRef:
        def __init__(self, name: str) -> None:
            self.name = name

    class _DirectTorchPickler(pickle._Pickler):  # type: ignore[attr-defined]
        write: Callable[[bytes], Any]

        def persistent_id(self, obj: Any) -> Any:
            if isinstance(obj, _StorageMarker):
                stype, numel = storage_meta[obj.key]
                return ("storage", _StorageClassRef(stype), obj.key, "cpu", numel)
            return None

        def save(self, obj: Any, save_persistent_id: bool = True) -> None:
            if isinstance(obj, _StorageClassRef):
                self.write(f"ctorch\n{obj.name}\n".encode("ascii"))
                return
            if isinstance(obj, _FakeRebuildTensorV2):
                self.write(b"ctorch._utils\n_rebuild_tensor_v2\n")
                arr = obj.arr
                elem_strides = tuple(s // arr.itemsize for s in arr.strides)
                args = (
                    _StorageMarker(obj.storage_key),
                    0,
                    tuple(arr.shape),
                    elem_strides,
                    False,
                    {},
                )
                self.save(args)
                self.write(b"R")
                return
            base: Any = super()
            base.save(obj, save_persistent_id=save_persistent_id)

    buf = io.BytesIO()
    _DirectTorchPickler(buf, protocol=2).dump(payload_dict)

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/byteorder", "little")
        zf.writestr("archive/data.pkl", buf.getvalue())
        for skey, raw in storage_payloads.items():
            zf.writestr(f"archive/data/{skey}", raw)


# ---------------------------------------------------------------------------
# RetinaFace tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backbone", ["mobilenet0.25", "resnet50"])
def test_retinaface_forward_shapes_finiteness_and_jit(backbone: str) -> None:
    cfg = RetinaFaceConfig(backbone=backbone)  # type: ignore[arg-type]
    model = RetinaFace(cfg, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.key(1), (1, 128, 160, 3), dtype=jnp.float32)
    loc, conf, landm = model(x, use_running_average=True)

    priors = PriorBox(cfg, image_size=(128, 160)).generate()
    n_priors = priors.shape[0]
    assert loc.shape == (1, n_priors, 4)
    assert conf.shape == (1, n_priors, 2)
    assert landm.shape == (1, n_priors, 10)
    assert bool(jnp.all(jnp.isfinite(loc)))
    assert bool(jnp.all(jnp.isfinite(conf)))
    assert bool(jnp.all(jnp.isfinite(landm)))

    # Softmax probabilities in test phase sum to 1 and stay within [0, 1]
    assert bool(jnp.all(conf >= 0.0))
    assert bool(jnp.all(conf <= 1.0))
    np.testing.assert_allclose(np.asarray(jnp.sum(conf, axis=-1)), 1.0, atol=1e-5)

    @nnx.jit
    def jit_forward(m: RetinaFace, inp: jax.Array):
        return m(inp, use_running_average=True)

    j_loc, j_conf, j_landm = jit_forward(model, x)
    np.testing.assert_allclose(np.asarray(j_loc), np.asarray(loc), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(j_conf), np.asarray(conf), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(j_landm), np.asarray(landm), atol=1e-4, rtol=1e-4)


def test_retinaface_non_multiple_resolution_matches_priorbox() -> None:
    cfg = RetinaFaceConfig(backbone="mobilenet0.25")
    model = RetinaFace(cfg, rngs=nnx.Rngs(2))
    x = jax.random.normal(jax.random.key(3), (1, 100, 140, 3), dtype=jnp.float32)
    loc, conf, landm = model(x)
    priors = PriorBox(cfg, image_size=(100, 140)).generate()
    assert loc.shape[1] == priors.shape[0]
    assert conf.shape[1] == priors.shape[0]
    assert landm.shape[1] == priors.shape[0]


def test_priorbox_decode_and_nms_invariants() -> None:
    cfg = RetinaFaceConfig(backbone="mobilenet0.25")
    priors = PriorBox(cfg, image_size=(128, 128)).generate()

    # Zero regression offsets must decode back to the prior box corners and prior centers
    zero_loc = np.zeros_like(priors)
    boxes = decode_boxes(zero_loc, priors, cfg.variance)
    expected_boxes = np.concatenate(
        [priors[:, :2] - priors[:, 2:] * 0.5, priors[:, :2] + priors[:, 2:] * 0.5], axis=1
    )
    np.testing.assert_allclose(boxes, expected_boxes, atol=1e-6)

    zero_landm = np.zeros((priors.shape[0], 10), dtype=np.float32)
    landmarks = decode_landmarks(zero_landm, priors, cfg.variance)
    for k in range(5):
        np.testing.assert_allclose(landmarks[:, 2 * k : 2 * k + 2], priors[:, :2], atol=1e-6)

    # NMS keeps non-overlapping boxes and suppresses lower-scoring duplicate
    dets = np.array(
        [
            [10.0, 10.0, 50.0, 50.0, 0.90],
            [12.0, 12.0, 52.0, 52.0, 0.80],  # high overlap with box 0 -> suppressed
            [100.0, 100.0, 140.0, 140.0, 0.95],  # disjoint -> kept first
        ],
        dtype=np.float32,
    )
    keep = nms_boxes(dets, iou_threshold=0.4)
    assert keep.tolist() == [2, 0]
    assert nms_boxes(np.zeros((0, 5), dtype=np.float32), 0.4).size == 0


# ---------------------------------------------------------------------------
# ParseNet tests
# ---------------------------------------------------------------------------


def test_parsenet_forward_jit_and_global_residual() -> None:
    cfg = ParseNetConfig(
        in_size=64, out_size=64, min_feat_size=16, base_ch=16, res_depth=2, ch_range=(16, 32)
    )
    model = ParseNet(cfg, rngs=nnx.Rngs(10))
    x = jax.random.normal(jax.random.key(11), (2, 64, 64, 3), dtype=jnp.float32)

    mask_logits, out_img = model(x, use_running_average=True)
    assert mask_logits.shape == (2, 64, 64, 19)
    assert out_img.shape == (2, 64, 64, 3)
    assert bool(jnp.all(jnp.isfinite(mask_logits)))
    assert bool(jnp.all(jnp.isfinite(out_img)))

    @nnx.jit
    def jit_parse(m: ParseNet, inp: jax.Array):
        return m(inp, use_running_average=True)

    j_mask, j_img = jit_parse(model, x)
    np.testing.assert_allclose(np.asarray(j_mask), np.asarray(mask_logits), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(j_img), np.asarray(out_img), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# StyleGAN2 & GFPGAN tests
# ---------------------------------------------------------------------------


def test_bilinear_resize_fast_paths_match_jax_image_resize() -> None:
    key = jax.random.key(90)

    # 0.5x downsample on even spatial dimensions: matches within float32 rounding tolerance.
    x_even = jax.random.normal(key, (2, 16, 20, 8), dtype=jnp.float32)
    ref_down = jax.image.resize(x_even, (2, 8, 10, 8), method="bilinear", antialias=False)
    fast_down = _bilinear_resize_nhwc(x_even, 0.5)
    assert fast_down.dtype == jnp.float32
    assert fast_down.shape == ref_down.shape
    np.testing.assert_allclose(np.asarray(fast_down), np.asarray(ref_down), rtol=1e-6, atol=5e-7)

    # 2.0x upsample across regular, odd, and 1x1 edge-case dimensions.
    for shape in ((2, 16, 20, 8), (1, 7, 9, 4), (1, 1, 1, 4)):
        x = jax.random.normal(key, shape, dtype=jnp.float32)
        b, h, w, c = shape
        ref_up = jax.image.resize(x, (b, h * 2, w * 2, c), method="bilinear", antialias=False)
        fast_up = _bilinear_resize_nhwc(x, 2.0)
        assert fast_up.dtype == jnp.float32
        assert fast_up.shape == ref_up.shape
        max_diff = float(jnp.max(jnp.abs(fast_up - ref_up)))
        assert max_diff <= 5e-7

    # Float16 dtype is preserved and matches within fp16 rounding tolerance.
    x_f16 = x_even.astype(jnp.float16)
    down_f16 = _bilinear_resize_nhwc(x_f16, 0.5)
    up_f16 = _bilinear_resize_nhwc(x_f16, 2.0)
    assert down_f16.dtype == jnp.float16
    assert up_f16.dtype == jnp.float16
    np.testing.assert_allclose(
        np.asarray(down_f16, dtype=np.float32),
        np.asarray(jax.image.resize(x_f16, (2, 8, 10, 8), method="bilinear", antialias=False)),
        atol=2e-3,
    )
    np.testing.assert_allclose(
        np.asarray(up_f16, dtype=np.float32),
        np.asarray(jax.image.resize(x_f16, (2, 32, 40, 8), method="bilinear", antialias=False)),
        atol=3e-3,
    )

    # Fallback paths (odd dims for 0.5x and arbitrary scale) match jax.image.resize.
    x_odd = jax.random.normal(key, (1, 7, 9, 4), dtype=jnp.float32)
    ref_odd_down = jax.image.resize(x_odd, (1, 4, 4, 4), method="bilinear", antialias=False)
    np.testing.assert_array_equal(
        np.asarray(_bilinear_resize_nhwc(x_odd, 0.5)), np.asarray(ref_odd_down)
    )
    ref_other = jax.image.resize(x_even, (2, 24, 30, 8), method="bilinear", antialias=False)
    np.testing.assert_array_equal(
        np.asarray(_bilinear_resize_nhwc(x_even, 1.5)), np.asarray(ref_other)
    )


def test_equal_linear_scaling_and_fused_lrelu() -> None:
    layer = EqualLinear(
        8,
        4,
        use_bias=True,
        bias_init_val=0.0,
        lr_mul=0.5,
        activation="fused_lrelu",
        rngs=nnx.Rngs(20),
    )
    # Set deterministic weight = ones so output signs are directly controllable
    layer.weight[...] = jnp.ones((8, 4), dtype=jnp.float32)
    pos_x = jnp.ones((1, 8), dtype=jnp.float32)
    neg_x = -pos_x

    scale = (1.0 / math.sqrt(8)) * 0.5
    expected_pos = 8.0 * scale * math.sqrt(2.0)
    expected_neg = -8.0 * scale * 0.2 * math.sqrt(2.0)
    np.testing.assert_allclose(np.asarray(layer(pos_x)), expected_pos, atol=1e-5)
    np.testing.assert_allclose(np.asarray(layer(neg_x)), expected_neg, atol=1e-5)


def test_modulated_conv2d_demodulation_scale_invariance() -> None:
    rngs = nnx.Rngs(30)
    mod_demod = ModulatedConv2d(8, 12, 3, num_style_feat=16, demodulate=True, rngs=rngs)
    mod_nodemod = ModulatedConv2d(8, 12, 3, num_style_feat=16, demodulate=False, rngs=rngs)
    # Zero modulation bias so modulation(c * style) == c * modulation(style)
    assert mod_demod.modulation.bias is not None
    assert mod_nodemod.modulation.bias is not None
    mod_demod.modulation.bias[...] = jnp.zeros_like(mod_demod.modulation.bias[...])
    mod_nodemod.modulation.bias[...] = jnp.zeros_like(mod_nodemod.modulation.bias[...])

    x = jax.random.normal(jax.random.key(31), (2, 8, 8, 8))
    style = jax.random.normal(jax.random.key(32), (2, 16))

    y1 = mod_demod(x, style)
    y2 = mod_demod(x, style * 5.0)
    np.testing.assert_allclose(np.asarray(y1), np.asarray(y2), atol=1e-4, rtol=1e-4)

    z1 = mod_nodemod(x, style)
    z2 = mod_nodemod(x, style * 5.0)
    np.testing.assert_allclose(np.asarray(z2), np.asarray(z1) * 5.0, atol=1e-4, rtol=1e-4)


def test_stylegan2_generator_clean_deterministic_stochastic_and_jit() -> None:
    gen = StyleGAN2GeneratorClean(
        out_size=32,
        num_style_feat=32,
        num_mlp=2,
        channel_multiplier=1,
        narrow=0.25,
        rngs=nnx.Rngs(40),
    )
    # Give non-zero noise weights so stochastic noise changes output measurably
    gen.style_conv1.weight[...] = jnp.array([1.0], dtype=jnp.float32)
    for conv in gen.style_convs:
        conv.weight[...] = jnp.array([1.0], dtype=jnp.float32)

    z1 = jax.random.normal(jax.random.key(41), (2, 32))
    z2 = jax.random.normal(jax.random.key(42), (2, 32))

    # Deterministic mode is repeatable
    img_a, lat_a = gen([z1], randomize_noise=False, return_latents=True)
    img_b, _ = gen([z1], randomize_noise=False)
    assert img_a.shape == (2, 32, 32, 3)
    assert lat_a is not None
    assert lat_a.shape == (2, gen.num_latent, 32)
    np.testing.assert_allclose(np.asarray(img_a), np.asarray(img_b), atol=1e-6)

    # Stochastic mode requires explicit key and varies across keys
    with pytest.raises(ValueError, match="PRNGKey"):
        gen([z1], randomize_noise=True)

    img_k1, _ = gen([z1], randomize_noise=True, key=jax.random.key(100))
    img_k2, _ = gen([z1], randomize_noise=True, key=jax.random.key(101))
    assert not np.allclose(np.asarray(img_k1), np.asarray(img_k2))

    # Style mixing + JIT
    @nnx.jit
    def jit_gen(m: StyleGAN2GeneratorClean, s1: jax.Array, s2: jax.Array) -> jax.Array:
        out, _ = m([s1, s2], inject_index=3, randomize_noise=False)
        return out

    mixed = jit_gen(gen, z1, z2)
    assert mixed.shape == (2, 32, 32, 3)
    assert bool(jnp.all(jnp.isfinite(mixed)))

    # Verify standalone ConstantInput, StyledConv, ToRGB components
    ci = ConstantInput(16, size=4, rngs=nnx.Rngs(43))
    sc = StyledConv(16, 16, 3, num_style_feat=32, rngs=nnx.Rngs(44))
    rgb = ToRGB(16, num_style_feat=32, upsample=False, rngs=nnx.Rngs(45))
    feat = sc(ci(2), z1, key=jax.random.key(46))
    rgb_out = rgb(feat, z1)
    assert rgb_out.shape == (2, 4, 4, 3)
    assert bool(jnp.all(jnp.isfinite(rgb_out)))


@pytest.mark.parametrize("sft_half", [True, False])
def test_gfpganv1clean_forward_pyramid_and_jit(sft_half: bool) -> None:
    cfg = GFPGANConfig(
        out_size=64,
        num_style_feat=32,
        channel_multiplier=1,
        num_mlp=2,
        input_is_latent=True,
        different_w=True,
        narrow=0.25,
        sft_half=sft_half,
    )
    model = GFPGANv1Clean(cfg, rngs=nnx.Rngs(50))
    x = jax.random.uniform(jax.random.key(51), (1, 64, 64, 3), minval=-1.0, maxval=1.0)

    restored, out_rgbs = model(x, return_rgb=True, randomize_noise=False)
    assert restored.shape == (1, 64, 64, 3)
    assert bool(jnp.all(jnp.isfinite(restored)))
    # Pyramid RGBs for 64x64: resolutions 8, 16, 32, 64
    assert [rgb.shape for rgb in out_rgbs] == [
        (1, 8, 8, 3),
        (1, 16, 16, 3),
        (1, 32, 32, 3),
        (1, 64, 64, 3),
    ]

    @nnx.jit
    def jit_gfpgan(m: GFPGANv1Clean, inp: jax.Array) -> jax.Array:
        img, _ = m(inp, return_rgb=False, randomize_noise=False)
        return img

    j_restored = jit_gfpgan(model, x)
    np.testing.assert_allclose(np.asarray(j_restored), np.asarray(restored), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# NCHW->NHWC weight conversion tests
# ---------------------------------------------------------------------------


def _export_nnx_conv_to_pt(
    out: dict[str, np.ndarray],
    conv: nnx.Conv,
    prefix: str,
    rng: np.random.Generator,
) -> None:
    kh, kw, in_g, out_c = conv.kernel[...].shape
    out[f"{prefix}.weight"] = rng.standard_normal((out_c, in_g, kh, kw)).astype(np.float32) * 0.05
    if conv.bias is not None:
        out[f"{prefix}.bias"] = rng.standard_normal((out_c,)).astype(np.float32) * 0.05


def _export_nnx_bn_to_pt(
    out: dict[str, np.ndarray],
    bn: nnx.BatchNorm,
    prefix: str,
    rng: np.random.Generator,
) -> None:
    assert bn.scale is not None
    c = bn.scale[...].shape[0]
    out[f"{prefix}.weight"] = rng.uniform(0.5, 1.5, size=(c,)).astype(np.float32)
    out[f"{prefix}.bias"] = rng.standard_normal((c,)).astype(np.float32) * 0.05
    out[f"{prefix}.running_mean"] = rng.standard_normal((c,)).astype(np.float32) * 0.1
    out[f"{prefix}.running_var"] = rng.uniform(0.5, 2.0, size=(c,)).astype(np.float32)
    out[f"{prefix}.num_batches_tracked"] = np.array(42, dtype=np.int64)


def _export_nnx_linear_to_pt(
    out: dict[str, np.ndarray],
    linear: nnx.Linear,
    prefix: str,
    rng: np.random.Generator,
) -> None:
    in_c, out_c = linear.kernel[...].shape
    out[f"{prefix}.weight"] = rng.standard_normal((out_c, in_c)).astype(np.float32) * 0.05
    if linear.bias is not None:
        out[f"{prefix}.bias"] = rng.standard_normal((out_c,)).astype(np.float32) * 0.05


@pytest.mark.parametrize("backbone", ["mobilenet0.25", "resnet50"])
def test_synthetic_retinaface_weight_loading_strict(backbone: str, tmp_path: Path) -> None:
    cfg = RetinaFaceConfig(backbone=backbone)  # type: ignore[arg-type]
    model = RetinaFace(cfg, rngs=nnx.Rngs(60))
    rng = np.random.default_rng(61)
    pt: dict[str, np.ndarray] = {}

    if backbone == "mobilenet0.25":
        for idx, blk in enumerate(model.body.stage1):  # type: ignore[union-attr]
            if idx == 0:
                _export_nnx_conv_to_pt(pt, blk.conv, "body.stage1.0.0", rng)
                _export_nnx_bn_to_pt(pt, blk.bn, "body.stage1.0.1", rng)
            else:
                _export_nnx_conv_to_pt(pt, blk.dw_conv, f"body.stage1.{idx}.0", rng)
                _export_nnx_bn_to_pt(pt, blk.dw_bn, f"body.stage1.{idx}.1", rng)
                _export_nnx_conv_to_pt(pt, blk.pw_conv, f"body.stage1.{idx}.3", rng)
                _export_nnx_bn_to_pt(pt, blk.pw_bn, f"body.stage1.{idx}.4", rng)
        for stage_name, stage in (
            ("stage2", model.body.stage2),  # type: ignore[union-attr]
            ("stage3", model.body.stage3),  # type: ignore[union-attr]
        ):
            for idx, blk in enumerate(stage):
                _export_nnx_conv_to_pt(pt, blk.dw_conv, f"body.{stage_name}.{idx}.0", rng)
                _export_nnx_bn_to_pt(pt, blk.dw_bn, f"body.{stage_name}.{idx}.1", rng)
                _export_nnx_conv_to_pt(pt, blk.pw_conv, f"body.{stage_name}.{idx}.3", rng)
                _export_nnx_bn_to_pt(pt, blk.pw_bn, f"body.{stage_name}.{idx}.4", rng)
    else:
        _export_nnx_conv_to_pt(pt, model.body.conv1, "body.conv1", rng)  # type: ignore[union-attr]
        _export_nnx_bn_to_pt(pt, model.body.bn1, "body.bn1", rng)  # type: ignore[union-attr]
        for l_idx, layer in enumerate(
            (
                model.body.layer1,  # type: ignore[union-attr]
                model.body.layer2,  # type: ignore[union-attr]
                model.body.layer3,  # type: ignore[union-attr]
                model.body.layer4,  # type: ignore[union-attr]
            ),
            start=1,
        ):
            for b_idx, blk in enumerate(layer):
                pfx = f"body.layer{l_idx}.{b_idx}"
                _export_nnx_conv_to_pt(pt, blk.conv1, f"{pfx}.conv1", rng)
                _export_nnx_bn_to_pt(pt, blk.bn1, f"{pfx}.bn1", rng)
                _export_nnx_conv_to_pt(pt, blk.conv2, f"{pfx}.conv2", rng)
                _export_nnx_bn_to_pt(pt, blk.bn2, f"{pfx}.bn2", rng)
                _export_nnx_conv_to_pt(pt, blk.conv3, f"{pfx}.conv3", rng)
                _export_nnx_bn_to_pt(pt, blk.bn3, f"{pfx}.bn3", rng)
                if blk.downsample_conv is not None and blk.downsample_bn is not None:
                    _export_nnx_conv_to_pt(pt, blk.downsample_conv, f"{pfx}.downsample.0", rng)
                    _export_nnx_bn_to_pt(pt, blk.downsample_bn, f"{pfx}.downsample.1", rng)

    for name in ("output1", "output2", "output3", "merge1", "merge2"):
        blk = getattr(model.fpn, name)
        _export_nnx_conv_to_pt(pt, blk.conv, f"fpn.{name}.0", rng)
        _export_nnx_bn_to_pt(pt, blk.bn, f"fpn.{name}.1", rng)

    for s_idx, ssh in enumerate((model.ssh1, model.ssh2, model.ssh3), start=1):
        for name in ("conv3X3", "conv5X5_1", "conv5X5_2", "conv7X7_2", "conv7x7_3"):
            blk = getattr(ssh, name)
            _export_nnx_conv_to_pt(pt, blk.conv, f"ssh{s_idx}.{name}.0", rng)
            _export_nnx_bn_to_pt(pt, blk.bn, f"ssh{s_idx}.{name}.1", rng)

    for pt_h, jax_h in (
        ("ClassHead", model.class_head),
        ("BboxHead", model.bbox_head),
        ("LandmarkHead", model.landmark_head),
    ):
        for idx, head in enumerate(jax_h):
            _export_nnx_conv_to_pt(pt, head.conv1x1, f"{pt_h}.{idx}.conv1x1", rng)

    # Official facexlib detector checkpoints were saved from DataParallel, so every key
    # carries a "module." prefix; round-trip through the canonical .pth reader.
    ckpt_path = tmp_path / f"retinaface_{backbone}.pth"
    _write_synthetic_pytorch_zip_pth(ckpt_path, {f"module.{k}": v for k, v in pt.items()})
    loaded = load_pytorch_state_dict(ckpt_path)
    assert all(k.startswith("module.") for k in loaded)

    load_retinaface_weights(model, loaded, strict=True)
    # Verify transposed kernel matches PyTorch weight exactly
    expected_head_w = np.transpose(pt["ClassHead.0.conv1x1.weight"], (2, 3, 1, 0))
    np.testing.assert_allclose(np.asarray(model.class_head[0].conv1x1.kernel[...]), expected_head_w)

    # Strict mode rejects missing keys
    bad = dict(loaded)
    bad.pop("module.ClassHead.0.conv1x1.bias")
    with pytest.raises(KeyError, match="Missing keys"):
        load_retinaface_weights(model, bad, strict=True)


def test_synthetic_parsenet_weight_loading_strict() -> None:
    cfg = ParseNetConfig(
        in_size=64, out_size=64, min_feat_size=16, base_ch=16, res_depth=2, ch_range=(16, 32)
    )
    model = ParseNet(cfg, rngs=nnx.Rngs(70))
    rng = np.random.default_rng(71)
    pt: dict[str, np.ndarray] = {}

    def _export_conv_layer(layer: Any, prefix: str) -> None:
        _export_nnx_conv_to_pt(pt, layer.conv2d, f"{prefix}.conv2d", rng)
        if isinstance(layer.norm.norm, nnx.BatchNorm):
            _export_nnx_bn_to_pt(pt, layer.norm.norm, f"{prefix}.norm.norm", rng)

    def _export_res_block(block: Any, prefix: str) -> None:
        if block.shortcut_func is not None:
            _export_conv_layer(block.shortcut_func, f"{prefix}.shortcut_func")
        _export_conv_layer(block.conv1, f"{prefix}.conv1")
        _export_conv_layer(block.conv2, f"{prefix}.conv2")

    for idx, layer in enumerate(model.encoder):
        if idx == 0:
            _export_conv_layer(layer, f"encoder.{idx}")
        else:
            _export_res_block(layer, f"encoder.{idx}")
    for idx, block in enumerate(model.body):
        _export_res_block(block, f"body.{idx}")
    for idx, block in enumerate(model.decoder):
        _export_res_block(block, f"decoder.{idx}")
    _export_conv_layer(model.out_img_conv, "out_img_conv")
    _export_conv_layer(model.out_mask_conv, "out_mask_conv")

    load_parsenet_weights(model, pt, strict=True)
    x = jax.random.normal(jax.random.key(72), (1, 64, 64, 3))
    mask, img = model(x)
    assert mask.shape == (1, 64, 64, 19)
    assert img.shape == (1, 64, 64, 3)
    assert bool(jnp.all(jnp.isfinite(mask)))


def test_synthetic_gfpgan_weight_loading_and_final_linear_nchw_parity() -> None:
    cfg = GFPGANConfig(
        out_size=32,
        num_style_feat=16,
        channel_multiplier=1,
        num_mlp=2,
        input_is_latent=True,
        different_w=True,
        narrow=0.25,
        sft_half=True,
    )
    model = GFPGANv1Clean(cfg, rngs=nnx.Rngs(80))
    rng = np.random.default_rng(81)
    pt: dict[str, np.ndarray] = {}

    _export_nnx_conv_to_pt(pt, model.conv_body_first, "conv_body_first", rng)
    for idx, blk in enumerate(model.conv_body_down):
        _export_nnx_conv_to_pt(pt, blk.conv1, f"conv_body_down.{idx}.conv1", rng)
        _export_nnx_conv_to_pt(pt, blk.conv2, f"conv_body_down.{idx}.conv2", rng)
        _export_nnx_conv_to_pt(pt, blk.skip, f"conv_body_down.{idx}.skip", rng)
    _export_nnx_conv_to_pt(pt, model.final_conv, "final_conv", rng)
    _export_nnx_linear_to_pt(pt, model.final_linear, "final_linear", rng)

    for idx, blk in enumerate(model.conv_body_up):
        _export_nnx_conv_to_pt(pt, blk.conv1, f"conv_body_up.{idx}.conv1", rng)
        _export_nnx_conv_to_pt(pt, blk.conv2, f"conv_body_up.{idx}.conv2", rng)
        _export_nnx_conv_to_pt(pt, blk.skip, f"conv_body_up.{idx}.skip", rng)
    for idx, head in enumerate(model.to_rgb):
        _export_nnx_conv_to_pt(pt, head, f"toRGB.{idx}", rng)
    for idx, head in enumerate(model.condition_scale):
        _export_nnx_conv_to_pt(pt, head.conv1, f"condition_scale.{idx}.0", rng)
        _export_nnx_conv_to_pt(pt, head.conv2, f"condition_scale.{idx}.2", rng)
    for idx, head in enumerate(model.condition_shift):
        _export_nnx_conv_to_pt(pt, head.conv1, f"condition_shift.{idx}.0", rng)
        _export_nnx_conv_to_pt(pt, head.conv2, f"condition_shift.{idx}.2", rng)

    dec = model.stylegan_decoder
    for idx, lin in enumerate(dec.style_mlp):
        _export_nnx_linear_to_pt(pt, lin, f"stylegan_decoder.style_mlp.{2 * idx + 1}", rng)
    c4_dec = dec.constant_input.weight[...].shape[-1]
    pt["stylegan_decoder.constant_input.weight"] = rng.standard_normal((1, c4_dec, 4, 4)).astype(
        np.float32
    )

    def _export_styled(blk: StyledConv, prefix: str) -> None:
        kh, kw, in_c, out_c = blk.modulated_conv.weight[...].shape
        pt[f"{prefix}.modulated_conv.weight"] = (
            rng.standard_normal((1, out_c, in_c, kh, kw)).astype(np.float32) * 0.05
        )
        _export_nnx_linear_to_pt(
            pt, blk.modulated_conv.modulation, f"{prefix}.modulated_conv.modulation", rng
        )
        pt[f"{prefix}.weight"] = rng.standard_normal((1,)).astype(np.float32) * 0.05
        pt[f"{prefix}.bias"] = rng.standard_normal((1, out_c, 1, 1)).astype(np.float32) * 0.05

    def _export_rgb(blk: ToRGB, prefix: str) -> None:
        kh, kw, in_c, out_c = blk.modulated_conv.weight[...].shape
        pt[f"{prefix}.modulated_conv.weight"] = (
            rng.standard_normal((1, out_c, in_c, kh, kw)).astype(np.float32) * 0.05
        )
        _export_nnx_linear_to_pt(
            pt, blk.modulated_conv.modulation, f"{prefix}.modulated_conv.modulation", rng
        )
        pt[f"{prefix}.bias"] = rng.standard_normal((1, out_c, 1, 1)).astype(np.float32) * 0.05

    _export_styled(dec.style_conv1, "stylegan_decoder.style_conv1")
    _export_rgb(dec.to_rgb1, "stylegan_decoder.to_rgb1")
    for idx, conv in enumerate(dec.style_convs):
        _export_styled(conv, f"stylegan_decoder.style_convs.{idx}")
    for idx, to_rgb in enumerate(dec.to_rgbs):
        _export_rgb(to_rgb, f"stylegan_decoder.to_rgbs.{idx}")
    for idx, nbuf in enumerate(dec.noises):
        res = nbuf[...].shape[1]
        pt[f"stylegan_decoder.noises.noise{idx}"] = rng.standard_normal((1, 1, res, res)).astype(
            np.float32
        )

    load_gfpgan_weights(model, pt, strict=True)

    # Verify final_linear NHWC flatten matches PyTorch NCHW flatten to float32 precision
    c4 = model.unet_channels[4]
    feat_nchw = rng.standard_normal((2, c4, 4, 4)).astype(np.float32)
    feat_nhwc = np.transpose(feat_nchw, (0, 2, 3, 1))
    expected = feat_nchw.reshape(2, -1) @ pt["final_linear.weight"].T + pt["final_linear.bias"]
    actual = np.asarray(model.final_linear(jnp.asarray(feat_nhwc.reshape(2, -1))))
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    # Forward pass after loading synthetic weights must be finite
    x = jax.random.uniform(jax.random.key(82), (1, 32, 32, 3), minval=-1.0, maxval=1.0)
    out, _ = model(x, return_rgb=False, randomize_noise=False)
    assert out.shape == (1, 32, 32, 3)
    assert bool(jnp.all(jnp.isfinite(out)))
