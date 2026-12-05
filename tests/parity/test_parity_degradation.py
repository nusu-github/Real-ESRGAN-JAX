"""Numerical parity of degradation, loss, and metric functions against upstream BasicSR."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.degradation import (
    ResizeMode,
    bivariate_gaussian,
    bivariate_generalized_gaussian,
    bivariate_plateau,
    circular_lowpass_kernel,
    diff_jpeg,
    filter2d,
    generate_poisson_noise,
    resize_image,
    usm_sharpen,
)
from realesrgan_jax.losses import (
    GANLossType,
    calculate_psnr,
    calculate_ssim,
    charbonnier_loss,
    gan_loss,
    l1_loss,
    mse_loss,
    perceptual_loss,
)
from realesrgan_jax.models import VGG19Config, VGG19FeatureExtractor
from realesrgan_jax.weights import load_vgg19_weights

from ._torch_refs import ref, torch_state_dict_numpy

torch = pytest.importorskip("torch")
F = torch.nn.functional

pytestmark = pytest.mark.parity


def _nchw(x_nhwc: np.ndarray):  # noqa: ANN202
    return torch.from_numpy(np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2)))


def _nhwc(t) -> np.ndarray:  # noqa: ANN001
    return t.detach().cpu().numpy().transpose(0, 2, 3, 1)


def _smooth_images(batch: int, height: int, width: int, seed: int) -> np.ndarray:
    """Natural-image-like smooth content plus mild texture in ``[0, 1]``."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
    imgs = []
    for _ in range(batch):
        phase = rng.uniform(0, 2 * np.pi, size=3)
        freq = rng.uniform(2, 9, size=3)
        chans = [
            0.5 + 0.35 * np.sin(freq[c] * xx + phase[c]) * np.cos(freq[(c + 1) % 3] * yy)
            for c in range(3)
        ]
        img = np.stack(chans, axis=-1) + rng.normal(0.0, 0.02, size=(height, width, 3))
        imgs.append(np.clip(img, 0.0, 1.0))
    return np.stack(imgs).astype(np.float32)


# ------------------------------------------------------------------ kernels


@pytest.mark.parametrize("isotropic", [True, False])
def test_blur_kernel_generators_parity(isotropic: bool, parity) -> None:  # noqa: ANN001
    deg = ref("basicsr.data.degradations")
    args = (15, 1.7, 3.2, 0.6)
    parity(
        f"bivariate_gaussian iso={isotropic}",
        bivariate_gaussian(*args, isotropic=isotropic),
        deg.bivariate_Gaussian(*args, isotropic=isotropic),
        atol=1e-7,
    )
    parity(
        f"bivariate_generalized_gaussian iso={isotropic}",
        bivariate_generalized_gaussian(*args, 1.6, isotropic=isotropic),
        deg.bivariate_generalized_Gaussian(*args, 1.6, isotropic=isotropic),
        atol=1e-7,
    )
    parity(
        f"bivariate_plateau iso={isotropic}",
        bivariate_plateau(*args, 1.4, isotropic=isotropic),
        deg.bivariate_plateau(*args, 1.4, isotropic=isotropic),
        atol=1e-7,
    )


@pytest.mark.parametrize(("cutoff", "size", "pad_to"), [(math.pi / 3, 7, 21), (2.1, 13, 0)])
def test_circular_lowpass_kernel_parity(cutoff: float, size: int, pad_to: int, parity) -> None:  # noqa: ANN001
    deg = ref("basicsr.data.degradations")
    parity(
        f"circular_lowpass_kernel k={size}",
        circular_lowpass_kernel(cutoff, size, pad_to=pad_to),
        deg.circular_lowpass_kernel(cutoff, size, pad_to=pad_to),
        atol=1e-7,
    )


# ------------------------------------------------------------- filtering


def test_filter2d_parity(parity) -> None:  # noqa: ANN001
    util = ref("basicsr.utils.img_process_util")
    img = _smooth_images(3, 29, 35, seed=1)
    kernels = np.stack(
        [
            bivariate_gaussian(21, 2.0, 0.8, 0.4, isotropic=False),
            circular_lowpass_kernel(1.3, 21),
            bivariate_plateau(21, 1.1, 2.4, -0.9, 1.5, isotropic=False),
        ]
    ).astype(np.float32)

    expected = _nhwc(util.filter2D(_nchw(img), torch.from_numpy(kernels)))
    parity(
        "filter2d per-sample kernels",
        np.asarray(filter2d(jnp.asarray(img), jnp.asarray(kernels))),
        expected,
    )

    shared = kernels[:1]
    expected_shared = _nhwc(util.filter2D(_nchw(img), torch.from_numpy(shared)))
    actual_shared = np.asarray(filter2d(jnp.asarray(img), jnp.asarray(shared)))
    parity("filter2d shared kernel", actual_shared, expected_shared)


def test_usm_sharpen_parity(parity) -> None:  # noqa: ANN001
    util = ref("basicsr.utils.img_process_util")
    img = _smooth_images(2, 64, 72, seed=2)
    expected = _nhwc(util.USMSharp()(_nchw(img)))
    parity("usm_sharpen", np.asarray(usm_sharpen(jnp.asarray(img))), expected)


@pytest.mark.parametrize("mode", list(ResizeMode))
def test_resize_image_parity(mode: ResizeMode, parity) -> None:  # noqa: ANN001
    img = _smooth_images(2, 37, 53, seed=3)
    name = {
        ResizeMode.AREA: "area",
        ResizeMode.BILINEAR: "bilinear",
        ResizeMode.BICUBIC: "bicubic",
    }[mode]
    for size in ((13, 19), (64, 90)):
        expected = _nhwc(F.interpolate(_nchw(img), size=size, mode=name))
        actual = np.asarray(resize_image(jnp.asarray(img), size, mode))
        parity(f"resize {name} size={size}", actual, expected, atol=1e-5)
    for factor in (0.37, 1.3):
        expected = _nhwc(F.interpolate(_nchw(img), scale_factor=factor, mode=name))
        size = expected.shape[1:3]
        actual = np.asarray(resize_image(jnp.asarray(img), size, mode, scale_factor=factor))
        parity(f"resize {name} scale_factor={factor}", actual, expected, atol=1e-5)


# ------------------------------------------------------------------- JPEG


def test_diff_jpeg_parity(parity) -> None:  # noqa: ANN001
    diffjpeg = ref("basicsr.utils.diffjpeg")
    img = _smooth_images(3, 45, 61, seed=4)  # not multiples of 16: exercises padding
    quality = np.array([25.0, 55.0, 90.0], dtype=np.float32)

    jpeger = diffjpeg.DiffJPEG(differentiable=False)
    expected = _nhwc(jpeger(_nchw(img), quality=torch.from_numpy(quality.copy())))
    actual = np.asarray(
        jax.jit(diff_jpeg, static_argnames=("differentiable",))(
            jnp.asarray(img), jnp.asarray(quality), differentiable=False
        )
    )
    # Coefficients sitting exactly on a rounding boundary may round differently
    # between float32 backends and flip one 8x8 block, so the bulk agreement is
    # checked separately from the worst pixel.
    err = np.abs(actual - expected)
    assert float(np.mean(err)) < 1e-4
    parity(
        "diff_jpeg (99.9th pct)",
        np.asarray(np.quantile(err, 0.999)),
        np.asarray(0.0),
        atol=1e-4,
    )


# ------------------------------------------------------------------ noise


@pytest.mark.parametrize("gray", [False, True])
def test_poisson_noise_variance_parity(gray: bool, parity) -> None:  # noqa: ANN001
    deg = ref("basicsr.data.degradations")
    img = _smooth_images(2, 128, 128, seed=5)
    gray_flag = torch.full((2,), 1.0 if gray else 0.0)
    torch_noise = deg.generate_poisson_noise_pt(_nchw(img), scale=1.0, gray_noise=gray_flag)
    jax_noise = generate_poisson_noise(
        jax.random.key(0), jnp.asarray(img), scale=1.0, gray_noise=jnp.asarray([float(gray)] * 2)
    )
    var_torch = np.var(_nhwc(torch_noise), axis=(1, 2, 3))
    var_jax = np.var(np.asarray(jax_noise), axis=(1, 2, 3))
    # Shot-noise variance is a deterministic function of the image (sum(img)/vals);
    # sampling error at 128x128x3 is well below 5 %.
    parity(
        f"poisson noise variance ratio gray={gray}",
        var_jax / var_torch,
        np.ones_like(var_torch),
        atol=0.05,
    )


# ----------------------------------------------------------------- losses


def test_pixel_losses_parity(parity) -> None:  # noqa: ANN001
    basic = ref("basicsr.losses.basic_loss")
    rng = np.random.default_rng(6)
    pred = rng.normal(size=(2, 8, 9, 3)).astype(np.float32)
    target = rng.normal(size=(2, 8, 9, 3)).astype(np.float32)
    weight = rng.uniform(0.0, 1.0, size=(2, 8, 9, 1)).astype(np.float32)
    pairs = (
        ("l1", basic.L1Loss, l1_loss),
        ("mse", basic.MSELoss, mse_loss),
        ("charbonnier", basic.CharbonnierLoss, charbonnier_loss),
    )
    for name, torch_cls, jax_fn in pairs:
        for reduction in ("mean", "sum"):
            expected = torch_cls(loss_weight=0.7, reduction=reduction)(
                _nchw(pred), _nchw(target), weight=_nchw(weight)
            )
            actual = jax_fn(
                jnp.asarray(pred),
                jnp.asarray(target),
                jnp.asarray(weight),
                reduction=reduction,
                loss_weight=0.7,
            )
            parity(
                f"{name} loss weighted {reduction}",
                np.asarray(actual),
                expected.numpy(),
                atol=1e-5,
                relative=(reduction == "sum"),
            )


@pytest.mark.parametrize("loss_type", list(GANLossType))
def test_gan_loss_parity(loss_type: GANLossType, parity) -> None:  # noqa: ANN001
    gan = ref("basicsr.losses.gan_loss")
    logits = np.random.default_rng(7).normal(size=(2, 16, 16, 1)).astype(np.float32)
    torch_loss = gan.GANLoss(
        str(loss_type), real_label_val=1.0, fake_label_val=0.0, loss_weight=0.1
    )
    for target_is_real in (True, False):
        for is_disc in (True, False):
            expected = torch_loss(_nchw(logits), target_is_real, is_disc=is_disc)
            actual = gan_loss(
                jnp.asarray(logits), target_is_real, is_disc, loss_type, loss_weight=0.1
            )
            parity(
                f"gan_loss {loss_type} real={target_is_real} disc={is_disc}",
                np.asarray(actual),
                expected.numpy(),
                atol=1e-5,
            )


@pytest.mark.parametrize("criterion", ["l1", "l2", "fro"])
def test_perceptual_loss_parity(criterion: str, tmp_path: Path, parity, monkeypatch) -> None:  # noqa: ANN001
    torchvision = pytest.importorskip("torchvision")
    vgg_arch = ref("basicsr.archs.vgg_arch")
    basic = ref("basicsr.losses.basic_loss")

    tv_vgg = torchvision.models.vgg19(weights=None)
    gen = torch.Generator().manual_seed(99)
    for p in tv_vgg.parameters():
        p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
    weights_path = tmp_path / "vgg19_random.pth"
    torch.save(tv_vgg.state_dict(), weights_path)
    monkeypatch.setattr(vgg_arch, "VGG_PRETRAIN_PATH", str(weights_path))

    layer_weights = {"conv1_2": 0.1, "conv2_2": 0.1, "conv3_4": 1.0, "conv4_4": 1.0, "conv5_4": 1.0}
    torch_loss = basic.PerceptualLoss(
        layer_weights, perceptual_weight=1.0, style_weight=0.5, criterion=criterion
    ).eval()

    vgg = VGG19FeatureExtractor(VGG19Config(layer_names=tuple(layer_weights)), rngs=nnx.Rngs(0))
    load_vgg19_weights(vgg, torch_state_dict_numpy(tv_vgg))

    x = _smooth_images(2, 32, 32, seed=8)
    gt = _smooth_images(2, 32, 32, seed=9)
    exp_percep, exp_style = torch_loss(_nchw(x), _nchw(gt))
    percep, style = perceptual_loss(
        vgg(jnp.asarray(x)),
        vgg(jnp.asarray(gt)),
        layer_weights,
        criterion=criterion,
        perceptual_weight=1.0,
        style_weight=0.5,
    )
    parity(f"perceptual_loss {criterion}", np.asarray(percep), exp_percep.numpy(), relative=True)
    parity(f"style_loss {criterion}", np.asarray(style), exp_style.numpy(), relative=True)


# ---------------------------------------------------------------- metrics


@pytest.mark.parametrize(("crop_border", "test_y"), [(0, False), (4, True)])
def test_psnr_ssim_parity(crop_border: int, test_y: bool, parity) -> None:  # noqa: ANN001
    metrics = ref("basicsr.metrics.psnr_ssim")
    clean = _smooth_images(2, 48, 56, seed=10)
    noisy = np.clip(clean + np.random.default_rng(11).normal(0, 0.04, clean.shape), 0, 1)
    clean_u8 = np.round(clean * 255.0).astype(np.uint8)
    noisy_u8 = np.round(noisy * 255.0).astype(np.uint8)

    psnr = np.asarray(
        calculate_psnr(jnp.asarray(clean_u8), jnp.asarray(noisy_u8), crop_border, test_y)
    )
    ssim = np.asarray(
        calculate_ssim(jnp.asarray(clean_u8), jnp.asarray(noisy_u8), crop_border, test_y)
    )
    # The NumPy reference expects BGR channel order.
    exp_psnr = np.array(
        [
            metrics.calculate_psnr(a[..., ::-1], b[..., ::-1], crop_border, test_y_channel=test_y)
            for a, b in zip(clean_u8, noisy_u8, strict=True)
        ]
    )
    exp_ssim = np.array(
        [
            metrics.calculate_ssim(a[..., ::-1], b[..., ::-1], crop_border, test_y_channel=test_y)
            for a, b in zip(clean_u8, noisy_u8, strict=True)
        ]
    )
    parity(f"calculate_psnr crop={crop_border} y={test_y}", psnr, exp_psnr, atol=1e-3)
    parity(f"calculate_ssim crop={crop_border} y={test_y}", ssim, exp_ssim, atol=1e-5)

    # PyTorch metric variants operate on RGB [0, 1] tensors.
    clean_f = clean_u8.astype(np.float32) / 255.0
    noisy_f = noisy_u8.astype(np.float32) / 255.0
    exp_psnr_pt = metrics.calculate_psnr_pt(_nchw(clean_f), _nchw(noisy_f), crop_border, test_y)
    exp_ssim_pt = metrics.calculate_ssim_pt(_nchw(clean_f), _nchw(noisy_f), crop_border, test_y)
    psnr_f = np.asarray(
        calculate_psnr(jnp.asarray(clean_f), jnp.asarray(noisy_f), crop_border, test_y)
    )
    ssim_f = np.asarray(
        calculate_ssim(jnp.asarray(clean_f), jnp.asarray(noisy_f), crop_border, test_y)
    )
    parity(
        f"calculate_psnr_pt crop={crop_border} y={test_y}", psnr_f, exp_psnr_pt.numpy(), atol=1e-3
    )
    parity(
        f"calculate_ssim_pt crop={crop_border} y={test_y}", ssim_f, exp_ssim_pt.numpy(), atol=1e-5
    )
