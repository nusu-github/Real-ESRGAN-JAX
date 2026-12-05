"""Numerical parity of SR architectures and weight converters against upstream PyTorch."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from realesrgan_jax.inference import RealESRGANUpsampler, UpsamplerConfig
from realesrgan_jax.losses import calculate_psnr, calculate_ssim
from realesrgan_jax.models import (
    ActivationType,
    RRDBNet,
    RRDBNetConfig,
    SRVGGConfig,
    SRVGGNetCompact,
    UNetDiscriminatorSN,
    UNetDiscriminatorSNConfig,
    VGG19Config,
    VGG19FeatureExtractor,
)
from realesrgan_jax.weights import (
    PRETRAINED_MODELS,
    download_weights,
    load_discriminator_weights,
    load_pytorch_state_dict,
    load_rrdbnet_weights,
    load_srvgg_weights,
    load_vgg19_weights,
)

from ._torch_refs import REFERENCES_DIR, REPO_ROOT, ref, torch_state_dict_numpy

WEIGHTS_DIR = REPO_ROOT / "weights"
SAMPLE_IMAGE_PATH = REFERENCES_DIR / "Real-ESRGAN" / "inputs" / "0014.jpg"

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.parity


def _nchw(x_nhwc: np.ndarray):  # noqa: ANN202
    return torch.from_numpy(np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2)))


def _nhwc(t) -> np.ndarray:  # noqa: ANN001
    return t.detach().cpu().numpy().transpose(0, 2, 3, 1)


def _randomize_(module, scale: float = 0.1) -> None:  # noqa: ANN001
    """Re-initialize every floating parameter so no default init hides a mapping bug."""
    gen = torch.Generator().manual_seed(1234)
    for p in module.parameters():
        p.copy_(torch.randn(p.shape, generator=gen) * scale)


@pytest.mark.parametrize("scale", [4, 2, 1])
def test_rrdbnet_parity(scale: int, parity) -> None:  # noqa: ANN001
    arch = ref("basicsr.archs.rrdbnet_arch")
    torch_model = arch.RRDBNet(3, 3, scale=scale, num_feat=16, num_block=2, num_grow_ch=8).eval()
    _randomize_(torch_model, 0.05)

    model = RRDBNet(
        RRDBNetConfig(scale=scale, num_feat=16, num_block=2, num_grow_ch=8), rngs=nnx.Rngs(0)
    )
    load_rrdbnet_weights(model, torch_state_dict_numpy(torch_model))

    x = np.random.default_rng(scale).uniform(0.0, 1.0, (2, 16, 20, 3)).astype(np.float32)
    expected = _nhwc(torch_model(_nchw(x)))
    actual = np.asarray(model(jnp.asarray(x)))
    parity(f"RRDBNet x{scale}", actual, expected)


@pytest.mark.parametrize(
    ("act_type", "upscale"),
    [("prelu", 4), ("prelu", 2), ("relu", 4), ("leakyrelu", 1)],
)
def test_srvgg_parity(act_type: str, upscale: int, parity) -> None:  # noqa: ANN001
    arch = ref("realesrgan.archs.srvgg_arch")
    torch_model = arch.SRVGGNetCompact(
        num_in_ch=3, num_out_ch=3, num_feat=16, num_conv=4, upscale=upscale, act_type=act_type
    ).eval()
    _randomize_(torch_model, 0.2)

    model = SRVGGNetCompact(
        SRVGGConfig(num_feat=16, num_conv=4, upscale=upscale, act_type=ActivationType(act_type)),
        rngs=nnx.Rngs(0),
    )
    load_srvgg_weights(model, torch_state_dict_numpy(torch_model))

    x = np.random.default_rng(7).uniform(0.0, 1.0, (2, 12, 18, 3)).astype(np.float32)
    expected = _nhwc(torch_model(_nchw(x)))
    actual = np.asarray(model(jnp.asarray(x)))
    parity(f"SRVGGNetCompact {act_type} x{upscale}", actual, expected)


def test_unet_discriminator_sn_parity(parity) -> None:  # noqa: ANN001
    arch = ref("realesrgan.archs.discriminator_arch")
    torch_model = arch.UNetDiscriminatorSN(3, num_feat=16, skip_connection=True)
    _randomize_(torch_model, 0.2)
    # One training-mode pass gives non-trivial power-iteration vectors u / v.
    x_warm = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(3))
    torch_model.train()(x_warm)

    model = UNetDiscriminatorSN(UNetDiscriminatorSNConfig(num_feat=16), rngs=nnx.Rngs(0))
    load_discriminator_weights(model, torch_state_dict_numpy(torch_model))

    x = np.random.default_rng(11).uniform(0.0, 1.0, (2, 32, 32, 3)).astype(np.float32)

    # Inference: stored u / v, no power iteration (torch eval mode).
    expected_eval = _nhwc(torch_model.eval()(_nchw(x)))
    actual_eval = np.asarray(model(jnp.asarray(x), update_stats=False))
    parity("UNetDiscriminatorSN eval", actual_eval, expected_eval)

    # Training: one power iteration updates u / v before normalizing (torch train mode).
    expected_train = _nhwc(torch_model.train()(_nchw(x)))
    actual_train = np.asarray(model(jnp.asarray(x), update_stats=True))
    parity("UNetDiscriminatorSN train step", actual_train, expected_train)

    # After the update, inference must agree again (u / v advanced identically).
    expected_after = _nhwc(torch_model.eval()(_nchw(x)))
    actual_after = np.asarray(model(jnp.asarray(x), update_stats=False))
    parity("UNetDiscriminatorSN eval after update", actual_after, expected_after)


def test_vgg19_feature_extractor_parity(tmp_path: Path, parity, monkeypatch) -> None:  # noqa: ANN001
    torchvision = pytest.importorskip("torchvision")
    vgg_arch = ref("basicsr.archs.vgg_arch")

    tv_vgg = torchvision.models.vgg19(weights=None)
    _randomize_(tv_vgg, 0.05)
    weights_path = tmp_path / "vgg19_random.pth"
    torch.save(tv_vgg.state_dict(), weights_path)
    # Point BasicSR at the random checkpoint instead of downloading ImageNet weights.
    monkeypatch.setattr(vgg_arch, "VGG_PRETRAIN_PATH", str(weights_path))

    layers = ("conv1_2", "conv2_2", "conv3_4", "conv4_4", "conv5_4")
    torch_model = vgg_arch.VGGFeatureExtractor(
        layer_name_list=list(layers), vgg_type="vgg19", use_input_norm=True, range_norm=False
    ).eval()

    model = VGG19FeatureExtractor(VGG19Config(layer_names=layers), rngs=nnx.Rngs(0))
    load_vgg19_weights(model, torch_state_dict_numpy(tv_vgg))

    x = np.random.default_rng(5).uniform(0.0, 1.0, (2, 32, 32, 3)).astype(np.float32)
    expected = torch_model(_nchw(x))
    actual = model(jnp.asarray(x))
    for name in layers:
        parity(f"VGG19 {name}", np.asarray(actual[name]), _nhwc(expected[name]), relative=True)


def _load_sample_rgb_float(crop: int | None = None) -> np.ndarray:
    with Image.open(SAMPLE_IMAGE_PATH) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    if crop is not None:
        arr = arr[:crop, :crop, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


def test_official_realesrgan_x4plus_parity_and_tiling(parity) -> None:  # noqa: ANN001
    ckpt_path = download_weights("RealESRGAN_x4plus", cache_dir=WEIGHTS_DIR)
    spec = PRETRAINED_MODELS["RealESRGAN_x4plus"]
    assert isinstance(spec.config, RRDBNetConfig)

    # Load into JAX RRDBNet via our pure-Python reader + converter
    jax_model = RRDBNet(spec.config, rngs=nnx.Rngs(0))
    load_rrdbnet_weights(jax_model, load_pytorch_state_dict(ckpt_path))

    # Load into upstream PyTorch RRDBNet
    arch = ref("basicsr.archs.rrdbnet_arch")
    torch_model = arch.RRDBNet(
        num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32
    ).eval()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    torch_model.load_state_dict(raw_ckpt["params_ema"], strict=True)

    # Run on a real image patch from _references/Real-ESRGAN/inputs/0014.jpg
    img = _load_sample_rgb_float(crop=64)[None, ...]
    expected = np.clip(_nhwc(torch_model(_nchw(img))), 0.0, 1.0)
    actual = np.clip(np.asarray(jax_model(jnp.asarray(img))), 0.0, 1.0)

    parity("RealESRGAN_x4plus official", actual, expected, atol=1e-3)
    psnr = float(calculate_psnr(jnp.asarray(actual), jnp.asarray(expected))[0])
    assert psnr > 50.0, f"Expected PSNR > 50 dB, got {psnr:.2f} dB"

    # RealESRGANUpsampler tiled vs non-tiled agreement on full 0014.jpg (179x179)
    full_img_u8 = np.round(_load_sample_rgb_float() * 255.0).astype(np.uint8)
    upsampler_direct = RealESRGANUpsampler(
        jax_model, UpsamplerConfig(scale=4, tile_size=0, pre_pad=10)
    )
    upsampler_tiled = RealESRGANUpsampler(
        jax_model, UpsamplerConfig(scale=4, tile_size=96, tile_pad=32, pre_pad=10)
    )
    out_direct, _ = upsampler_direct.enhance(full_img_u8)
    out_tiled, _ = upsampler_tiled.enhance(full_img_u8)
    assert out_direct.shape == out_tiled.shape == (179 * 4, 179 * 4, 3)
    psnr_tile = float(calculate_psnr(jnp.asarray(out_tiled), jnp.asarray(out_direct)))
    ssim_tile = float(calculate_ssim(jnp.asarray(out_tiled), jnp.asarray(out_direct)))
    assert psnr_tile > 35.0, f"Expected tiled vs non-tiled PSNR > 35 dB, got {psnr_tile:.2f} dB"
    assert ssim_tile > 0.98, f"Expected tiled vs non-tiled SSIM > 0.98, got {ssim_tile:.4f}"


def test_official_realesr_general_x4v3_parity_and_tiling(parity) -> None:  # noqa: ANN001
    ckpt_path = download_weights("realesr-general-x4v3", cache_dir=WEIGHTS_DIR)
    spec = PRETRAINED_MODELS["realesr-general-x4v3"]
    assert isinstance(spec.config, SRVGGConfig)

    jax_model = SRVGGNetCompact(spec.config, rngs=nnx.Rngs(0))
    load_srvgg_weights(jax_model, load_pytorch_state_dict(ckpt_path))

    arch = ref("realesrgan.archs.srvgg_arch")
    torch_model = arch.SRVGGNetCompact(
        num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"
    ).eval()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    torch_model.load_state_dict(raw_ckpt["params"], strict=True)

    img = _load_sample_rgb_float(crop=96)[None, ...]
    expected = np.clip(_nhwc(torch_model(_nchw(img))), 0.0, 1.0)
    actual = np.clip(np.asarray(jax_model(jnp.asarray(img))), 0.0, 1.0)

    parity("realesr-general-x4v3 official", actual, expected, atol=1e-3)
    psnr = float(calculate_psnr(jnp.asarray(actual), jnp.asarray(expected))[0])
    assert psnr > 50.0, f"Expected PSNR > 50 dB, got {psnr:.2f} dB"

    full_img_u8 = np.round(_load_sample_rgb_float() * 255.0).astype(np.uint8)
    out_direct, _ = RealESRGANUpsampler(
        jax_model, UpsamplerConfig(scale=4, tile_size=0, pre_pad=10)
    ).enhance(full_img_u8)
    out_tiled, _ = RealESRGANUpsampler(
        jax_model, UpsamplerConfig(scale=4, tile_size=96, tile_pad=16, pre_pad=10)
    ).enhance(full_img_u8)
    assert out_direct.shape == out_tiled.shape == (179 * 4, 179 * 4, 3)
    psnr_tile = float(calculate_psnr(jnp.asarray(out_tiled), jnp.asarray(out_direct)))
    assert psnr_tile > 45.0, f"Expected tiled vs non-tiled PSNR > 45 dB, got {psnr_tile:.2f} dB"
