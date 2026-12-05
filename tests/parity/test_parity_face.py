"""Numerical parity of GFPGAN, RetinaFace, and ParseNet against upstream PyTorch."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from realesrgan_jax.face import (
    PRETRAINED_FACE_MODELS,
    GFPGANConfig,
    GFPGANv1Clean,
    ParseNet,
    ParseNetConfig,
    RetinaFace,
    RetinaFaceConfig,
    load_gfpgan_weights,
    load_parsenet_weights,
    load_retinaface_weights,
)
from realesrgan_jax.losses import calculate_psnr
from realesrgan_jax.weights import download_weights, load_pytorch_state_dict

from ._torch_refs import REFERENCES_DIR, REPO_ROOT, ref, torch_state_dict_numpy

WEIGHTS_DIR = REPO_ROOT / "weights"
SAMPLE_IMAGE_PATH = REFERENCES_DIR / "Real-ESRGAN" / "inputs" / "0014.jpg"

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.parity


def _nchw(x_nhwc: np.ndarray):  # noqa: ANN202
    return torch.from_numpy(np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2)))


def _nhwc(t) -> np.ndarray:  # noqa: ANN001
    return t.detach().cpu().numpy().transpose(0, 2, 3, 1)


def _randomize_module_(module, scale: float = 0.05) -> None:  # noqa: ANN001
    """Randomize floating weights and BatchNorm running stats so defaults cannot mask bugs."""
    gen = torch.Generator().manual_seed(2025)
    for _, param in module.named_parameters():
        param.copy_(torch.randn(param.shape, generator=gen) * scale)
    for name, buf in module.named_buffers():
        if not buf.is_floating_point():
            continue
        if name.endswith("running_var"):
            buf.copy_(torch.rand(buf.shape, generator=gen) * 1.5 + 0.5)
        elif name.endswith("running_mean") or "noise" in name:
            buf.copy_(torch.randn(buf.shape, generator=gen) * scale)


@pytest.mark.parametrize("sft_half", [True, False])
def test_gfpgan_v1_clean_parity(sft_half: bool, parity) -> None:  # noqa: ANN001
    arch = ref("gfpgan.archs.gfpganv1_clean_arch")
    torch_model = arch.GFPGANv1Clean(
        out_size=64,
        num_style_feat=32,
        channel_multiplier=1,
        decoder_load_path=None,
        fix_decoder=False,
        num_mlp=2,
        input_is_latent=True,
        different_w=True,
        narrow=0.5,
        sft_half=sft_half,
    ).eval()
    _randomize_module_(torch_model, scale=0.05)

    cfg = GFPGANConfig(
        out_size=64,
        num_style_feat=32,
        channel_multiplier=1,
        num_mlp=2,
        input_is_latent=True,
        different_w=True,
        narrow=0.5,
        sft_half=sft_half,
    )
    model = GFPGANv1Clean(cfg, rngs=nnx.Rngs(0))
    load_gfpgan_weights(model, torch_state_dict_numpy(torch_model))

    x = np.random.default_rng(13).uniform(-1.0, 1.0, (2, 64, 64, 3)).astype(np.float32)
    exp_img, exp_rgbs = torch_model(_nchw(x), return_rgb=True, randomize_noise=False)
    act_img, act_rgbs = model(jnp.asarray(x), return_rgb=True, randomize_noise=False)

    parity(f"GFPGANv1Clean sft_half={sft_half}", np.asarray(act_img), _nhwc(exp_img), relative=True)
    assert len(act_rgbs) == len(exp_rgbs)
    for idx, (act_r, exp_r) in enumerate(zip(act_rgbs, exp_rgbs, strict=True)):
        parity(
            f"GFPGANv1Clean sft_half={sft_half} rgb[{idx}]",
            np.asarray(act_r),
            _nhwc(exp_r),
            relative=True,
        )


@pytest.mark.parametrize(
    ("backbone", "upstream_name"),
    [("mobilenet0.25", "mobile0.25"), ("resnet50", "resnet50")],
)
def test_retinaface_parity(backbone: str, upstream_name: str, parity) -> None:  # noqa: ANN001
    rf_mod = ref("facexlib.detection.retinaface")
    torch_model = rf_mod.RetinaFace(
        network_name=upstream_name, half=False, phase="test", device=torch.device("cpu")
    ).eval()
    _randomize_module_(torch_model, scale=0.05)

    model = RetinaFace(
        RetinaFaceConfig(backbone=backbone, phase="test"),  # type: ignore[arg-type]
        rngs=nnx.Rngs(0),
    )
    load_retinaface_weights(model, torch_state_dict_numpy(torch_model))

    # Mean-subtracted BGR input matching RetinaFace convention
    x = np.random.default_rng(17).uniform(-128.0, 128.0, (1, 128, 128, 3)).astype(np.float32)
    exp_loc, exp_conf, exp_landm = torch_model(_nchw(x))
    act_loc, act_conf, act_landm = model(jnp.asarray(x), use_running_average=True)

    parity(f"RetinaFace {backbone} loc", np.asarray(act_loc), exp_loc.numpy(), relative=True)
    parity(f"RetinaFace {backbone} conf", np.asarray(act_conf), exp_conf.numpy())
    parity(f"RetinaFace {backbone} landm", np.asarray(act_landm), exp_landm.numpy(), relative=True)


def test_parsenet_parity(parity) -> None:  # noqa: ANN001
    pn_mod = ref("facexlib.parsing.parsenet")
    torch_model = pn_mod.ParseNet(
        in_size=128,
        out_size=128,
        min_feat_size=32,
        base_ch=32,
        parsing_ch=19,
        res_depth=2,
        relu_type="LeakyReLU",
        norm_type="bn",
        ch_range=[16, 64],
    ).eval()
    _randomize_module_(torch_model, scale=0.05)

    cfg = ParseNetConfig(
        in_size=128,
        out_size=128,
        min_feat_size=32,
        base_ch=32,
        parsing_ch=19,
        res_depth=2,
        relu_type="leakyrelu",
        norm_type="bn",
        ch_range=(16, 64),
    )
    model = ParseNet(cfg, rngs=nnx.Rngs(0))
    load_parsenet_weights(model, torch_state_dict_numpy(torch_model))

    x = np.random.default_rng(23).uniform(-1.0, 1.0, (2, 128, 128, 3)).astype(np.float32)
    exp_mask, exp_img = torch_model(_nchw(x))
    act_mask, act_img = model(jnp.asarray(x), use_running_average=True)

    parity("ParseNet mask", np.asarray(act_mask), _nhwc(exp_mask), relative=True)
    parity("ParseNet img", np.asarray(act_img), _nhwc(exp_img), relative=True)


def _load_resized_rgb(size: int) -> np.ndarray:
    with Image.open(SAMPLE_IMAGE_PATH) as im:
        resized = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(np.asarray(resized, dtype=np.float32) / 255.0)


def test_official_parsenet_parity(parity) -> None:  # noqa: ANN001
    ckpt_path = download_weights(PRETRAINED_FACE_MODELS["parsenet"], cache_dir=WEIGHTS_DIR)

    jax_model = ParseNet(ParseNetConfig(), rngs=nnx.Rngs(0))
    load_parsenet_weights(jax_model, load_pytorch_state_dict(ckpt_path))

    pn_mod = ref("facexlib.parsing.parsenet")
    torch_model = pn_mod.ParseNet(
        in_size=512,
        out_size=512,
        min_feat_size=32,
        base_ch=64,
        parsing_ch=19,
        res_depth=10,
        relu_type="LeakyReLU",
        norm_type="bn",
        ch_range=[32, 256],
    ).eval()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    torch_model.load_state_dict(raw_ckpt, strict=True)

    x = (_load_resized_rgb(512) * 2.0 - 1.0)[None, ...]
    exp_mask, exp_img = torch_model(_nchw(x))
    act_mask, act_img = jax_model(jnp.asarray(x), use_running_average=True)

    parity(
        "ParseNet official mask", np.asarray(act_mask), _nhwc(exp_mask), atol=1e-3, relative=True
    )
    parity("ParseNet official img", np.asarray(act_img), _nhwc(exp_img), atol=1e-3, relative=True)


def test_official_retinaface_resnet50_parity(parity) -> None:  # noqa: ANN001
    ckpt_path = download_weights(
        PRETRAINED_FACE_MODELS["retinaface_resnet50"], cache_dir=WEIGHTS_DIR
    )

    jax_model = RetinaFace(RetinaFaceConfig(backbone="resnet50", phase="test"), rngs=nnx.Rngs(0))
    load_retinaface_weights(jax_model, load_pytorch_state_dict(ckpt_path))

    rf_mod = ref("facexlib.detection.retinaface")
    torch_model = rf_mod.RetinaFace(
        network_name="resnet50", half=False, phase="test", device=torch.device("cpu")
    ).eval()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_ckpt.items()}
    torch_model.load_state_dict(cleaned, strict=True)

    # Mean-subtracted BGR input
    bgr = _load_resized_rgb(256)[..., ::-1] * 255.0 - np.array([104.0, 117.0, 123.0], np.float32)
    x = bgr[None, ...].astype(np.float32)
    exp_loc, exp_conf, exp_landm = torch_model(_nchw(x))
    act_loc, act_conf, act_landm = jax_model(jnp.asarray(x), use_running_average=True)

    parity(
        "RetinaFace resnet50 official loc",
        np.asarray(act_loc),
        exp_loc.numpy(),
        atol=1e-3,
        relative=True,
    )
    parity("RetinaFace resnet50 official conf", np.asarray(act_conf), exp_conf.numpy(), atol=1e-3)
    parity(
        "RetinaFace resnet50 official landm",
        np.asarray(act_landm),
        exp_landm.numpy(),
        atol=1e-3,
        relative=True,
    )


def test_official_gfpgan_v14_parity(parity) -> None:  # noqa: ANN001
    ckpt_path = download_weights(PRETRAINED_FACE_MODELS["gfpgan_v1.4"], cache_dir=WEIGHTS_DIR)

    jax_model = GFPGANv1Clean(GFPGANConfig(), rngs=nnx.Rngs(0))
    load_gfpgan_weights(jax_model, load_pytorch_state_dict(ckpt_path))

    arch = ref("gfpgan.archs.gfpganv1_clean_arch")
    torch_model = arch.GFPGANv1Clean(
        out_size=512,
        num_style_feat=512,
        channel_multiplier=2,
        decoder_load_path=None,
        fix_decoder=False,
        num_mlp=8,
        input_is_latent=True,
        different_w=True,
        narrow=1,
        sft_half=True,
    ).eval()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    torch_model.load_state_dict(raw_ckpt["params_ema"], strict=True)

    x = (_load_resized_rgb(512) * 2.0 - 1.0)[None, ...]
    exp_img, _ = torch_model(_nchw(x), return_rgb=False, randomize_noise=False)
    act_img, _ = jax_model(jnp.asarray(x), return_rgb=False, randomize_noise=False)

    exp_01 = np.clip((_nhwc(exp_img) + 1.0) * 0.5, 0.0, 1.0)
    act_01 = np.clip((np.asarray(act_img) + 1.0) * 0.5, 0.0, 1.0)
    parity("GFPGANv1.4 official", act_01, exp_01, atol=1e-3)
    psnr = float(calculate_psnr(jnp.asarray(act_01), jnp.asarray(exp_01))[0])
    assert psnr > 50.0, f"Expected PSNR > 50 dB, got {psnr:.2f} dB"
