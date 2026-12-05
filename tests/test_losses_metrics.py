"""Behavioral and numerical-parity tests for ``realesrgan_jax.losses``."""

from __future__ import annotations

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from realesrgan_jax.losses import (
    GANLossType,
    PerceptualCriterion,
    ReductionMode,
    calculate_psnr,
    calculate_ssim,
    charbonnier_loss,
    gan_loss,
    l1_loss,
    mse_loss,
    perceptual_loss,
    rgb_to_ycbcr_bt601,
)


def test_pixel_losses_values_weighting_and_gradients() -> None:
    pred = jnp.array([[[[0.0, 2.0, 4.0]]]], dtype=jnp.float32)
    target = jnp.array([[[[1.0, 1.0, 1.0]]]], dtype=jnp.float32)
    weight_ch = jnp.array([[[[1.0, 0.0, 1.0]]]], dtype=jnp.float32)
    weight_spatial = jnp.array([[[[2.0]]]], dtype=jnp.float32)

    # Unweighted exact values: diffs = [-1, 1, 3]
    np.testing.assert_allclose(float(l1_loss(pred, target)), 5.0 / 3.0, atol=1e-6)
    np.testing.assert_allclose(float(mse_loss(pred, target)), 11.0 / 3.0, atol=1e-6)
    np.testing.assert_allclose(
        float(charbonnier_loss(pred, target, eps=1e-12)), 5.0 / 3.0, atol=1e-5
    )

    # Channel-weighted mean divides by sum(weight) = 2.0 -> (1 + 3) / 2 = 2.0
    np.testing.assert_allclose(float(l1_loss(pred, target, weight=weight_ch)), 2.0, atol=1e-6)
    # Single-channel spatial weight divides by sum(weight) * C -> unchanged mean
    np.testing.assert_allclose(
        float(l1_loss(pred, target, weight=weight_spatial)), 5.0 / 3.0, atol=1e-6
    )
    # Reduction modes
    np.testing.assert_allclose(
        float(l1_loss(pred, target, weight=weight_ch, reduction=ReductionMode.SUM)),
        4.0,
        atol=1e-6,
    )
    none_out = l1_loss(pred, target, reduction="none", loss_weight=2.0)
    np.testing.assert_allclose(np.asarray(none_out), [[[[2.0, 2.0, 6.0]]]], atol=1e-6)

    # Zero weights must not produce NaN
    zero_w = jnp.zeros_like(weight_ch)
    assert float(l1_loss(pred, target, weight=zero_w)) == 0.0

    # Charbonnier loss has smooth, finite zero gradient at exact pred == target
    grad_at_zero = jax.grad(lambda x: charbonnier_loss(x, target, eps=1e-6))(target)
    assert bool(jnp.all(jnp.isfinite(grad_at_zero)))
    np.testing.assert_allclose(np.asarray(grad_at_zero), 0.0, atol=1e-7)


@pytest.mark.parametrize("loss_type", list(GANLossType))
def test_gan_loss_monotonicity_weight_semantics_and_gradients(loss_type: GANLossType) -> None:
    low_logits = jnp.full((2, 8, 8, 1), 0.0, dtype=jnp.float32)
    high_logits = jnp.full((2, 8, 8, 1), 1.0, dtype=jnp.float32)

    jitted_gan = jax.jit(gan_loss, static_argnames=("target_is_real", "is_disc", "loss_type"))

    # Higher logits => lower real loss and higher fake loss for discriminator
    d_real_low = float(jitted_gan(low_logits, True, True, loss_type, loss_weight=0.1))
    d_real_high = float(jitted_gan(high_logits, True, True, loss_type, loss_weight=0.1))
    assert d_real_high < d_real_low

    d_fake_low = float(jitted_gan(low_logits, False, True, loss_type, loss_weight=0.1))
    d_fake_high = float(jitted_gan(high_logits, False, True, loss_type, loss_weight=0.1))
    assert d_fake_low < d_fake_high

    # BasicSR contract: loss_weight applies ONLY to generator (is_disc=False)
    d_w1 = float(gan_loss(high_logits, True, is_disc=True, loss_type=loss_type, loss_weight=1.0))
    d_w01 = float(gan_loss(high_logits, True, is_disc=True, loss_type=loss_type, loss_weight=0.1))
    np.testing.assert_allclose(d_w1, d_w01, atol=1e-6)

    g_w1 = float(gan_loss(low_logits, True, is_disc=False, loss_type=loss_type, loss_weight=1.0))
    g_w01 = float(gan_loss(low_logits, True, is_disc=False, loss_type=loss_type, loss_weight=0.1))
    np.testing.assert_allclose(g_w01, g_w1 * 0.1, atol=1e-6)

    # Finite gradients wrt logits
    mid_logits = jnp.linspace(-0.5, 0.5, 16, dtype=jnp.float32).reshape(2, 2, 2, 2)
    g_grad = jax.grad(lambda x: gan_loss(x, True, is_disc=False, loss_type=loss_type))(mid_logits)
    d_grad = jax.grad(lambda x: gan_loss(x, True, is_disc=True, loss_type=loss_type))(mid_logits)
    assert bool(jnp.all(jnp.isfinite(g_grad)))
    assert bool(jnp.all(jnp.isfinite(d_grad)))
    assert float(jnp.linalg.norm(g_grad)) > 0.0
    assert float(jnp.linalg.norm(d_grad)) > 0.0


def test_perceptual_loss_criteria_style_and_target_stop_gradient() -> None:
    key = jax.random.key(10)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    pred_feats = {
        "conv1_2": jax.random.normal(k1, (2, 16, 16, 8)),
        "conv3_4": jax.random.normal(k2, (2, 8, 8, 16)),
    }
    target_feats = {
        "conv1_2": jax.random.normal(k3, (2, 16, 16, 8)),
        "conv3_4": jax.random.normal(k4, (2, 8, 8, 16)),
    }
    weights = {"conv1_2": 0.1, "conv3_4": 1.0}

    # Exact zero when pred == target
    p_zero, s_zero = perceptual_loss(
        target_feats, target_feats, weights, criterion="l1", perceptual_weight=1.0, style_weight=1.0
    )
    assert float(p_zero) == 0.0
    assert float(s_zero) == 0.0

    # All criteria produce positive finite losses and proper zero masking
    for crit in PerceptualCriterion:
        p_loss, s_loss = jax.jit(
            perceptual_loss, static_argnames=("criterion",)
        )(
            pred_feats,
            target_feats,
            weights,
            criterion=crit,
            perceptual_weight=1.0,
            style_weight=2.0,
        )
        assert float(p_loss) > 0.0 and np.isfinite(float(p_loss))
        assert float(s_loss) > 0.0 and np.isfinite(float(s_loss))

    p_only, s_disabled = perceptual_loss(
        pred_feats, target_feats, weights, perceptual_weight=1.0, style_weight=0.0
    )
    assert float(p_only) > 0.0
    assert float(s_disabled) == 0.0

    # Gradients flow through pred_features ONLY (stop_gradient on target_features)
    def total_loss(pf: dict[str, jax.Array], tf: dict[str, jax.Array]) -> jax.Array:
        pl, sl = perceptual_loss(
            pf, tf, weights, criterion="l1", perceptual_weight=1.0, style_weight=0.5
        )
        return pl + sl

    grad_pred, grad_target = jax.grad(total_loss, argnums=(0, 1))(pred_feats, target_feats)
    for layer_name in weights:
        assert bool(jnp.all(jnp.isfinite(grad_pred[layer_name])))
        assert float(jnp.linalg.norm(grad_pred[layer_name])) > 0.0
        np.testing.assert_array_equal(
            np.asarray(grad_target[layer_name]),
            np.zeros_like(np.asarray(grad_target[layer_name])),
        )


def test_psnr_and_ssim_accuracy_border_y_channel_and_uint8_parity() -> None:
    rng = np.random.default_rng(77)
    img_u8 = rng.integers(20, 235, size=(2, 48, 48, 3), dtype=np.uint8)
    img_f32 = img_u8.astype(np.float32) / 255.0

    # Identical images: PSNR = +inf, SSIM = 1.0
    psnr_id = calculate_psnr(jnp.asarray(img_f32), jnp.asarray(img_f32))
    ssim_id = calculate_ssim(jnp.asarray(img_f32), jnp.asarray(img_f32))
    assert psnr_id.shape == (2,)
    assert ssim_id.shape == (2,)
    assert bool(jnp.all(jnp.isinf(psnr_id)))
    np.testing.assert_allclose(np.asarray(ssim_id), 1.0, atol=1e-6)

    # Known constant perturbation delta = 10/255 => PSNR = 20 * log10(255 / 10)
    delta = 10.0 / 255.0
    perturbed_f32 = np.clip(img_f32 + delta, 0.0, 1.0)
    perturbed_u8 = (img_u8.astype(np.int32) + 10).astype(np.uint8)
    expected_psnr = 20.0 * np.log10(255.0 / 10.0)

    psnr_f32 = jax.jit(calculate_psnr)(jnp.asarray(img_f32), jnp.asarray(perturbed_f32))
    psnr_u8 = calculate_psnr(jnp.asarray(img_u8), jnp.asarray(perturbed_u8))
    np.testing.assert_allclose(np.asarray(psnr_f32), expected_psnr, atol=1e-4)
    np.testing.assert_allclose(np.asarray(psnr_u8), expected_psnr, atol=1e-4)

    # uint8 and float32 give matching SSIM
    ssim_f32 = jax.jit(calculate_ssim)(jnp.asarray(img_f32), jnp.asarray(perturbed_f32))
    ssim_u8 = calculate_ssim(jnp.asarray(img_u8), jnp.asarray(perturbed_u8))
    np.testing.assert_allclose(np.asarray(ssim_f32), np.asarray(ssim_u8), atol=1e-5)

    # Border cropping excludes corrupted border pixels
    border_corrupted = img_f32.copy()
    border_corrupted[:, :4, :, :] = 0.0
    border_corrupted[:, -4:, :, :] = 1.0
    border_corrupted[:, :, :4, :] = 0.0
    border_corrupted[:, :, -4:, :] = 1.0
    corrupted_psnr = calculate_psnr(jnp.asarray(img_f32), jnp.asarray(border_corrupted))
    assert float(jnp.mean(corrupted_psnr)) < 30.0
    assert bool(
        jnp.all(
            jnp.isinf(
                calculate_psnr(
                    jnp.asarray(img_f32), jnp.asarray(border_corrupted), crop_border=4
                )
            )
        )
    )
    np.testing.assert_allclose(
        np.asarray(
            calculate_ssim(jnp.asarray(img_f32), jnp.asarray(border_corrupted), crop_border=4)
        ),
        1.0,
        atol=1e-6,
    )

    # BT.601 Y-channel parity with BasicSR / OpenCV SSIM reference
    noisy_f32 = np.clip(
        img_f32 + rng.normal(0.0, 0.05, size=img_f32.shape).astype(np.float32), 0.0, 1.0
    )
    y1 = np.asarray(rgb_to_ycbcr_bt601(jnp.asarray(img_f32), y_only=True)) * 255.0
    y2 = np.asarray(rgb_to_ycbcr_bt601(jnp.asarray(noisy_f32), y_only=True)) * 255.0

    # Verify BT.601 luma formula directly
    expected_y0 = (
        img_f32[0, ..., 0] * 65.481
        + img_f32[0, ..., 1] * 128.553
        + img_f32[0, ..., 2] * 24.966
        + 16.0
    )
    np.testing.assert_allclose(y1[0, ..., 0], expected_y0, atol=1e-4)

    # Compare Y-channel SSIM against OpenCV BasicSR reference implementation
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.T)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ref_ssims = []
    for i in range(2):
        a = y1[i, 4:-4, 4:-4, 0].astype(np.float64)
        b = y2[i, 4:-4, 4:-4, 0].astype(np.float64)
        mu1 = cv2.filter2D(a, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(b, -1, window)[5:-5, 5:-5]
        s1_sq = cv2.filter2D(a**2, -1, window)[5:-5, 5:-5] - mu1**2
        s2_sq = cv2.filter2D(b**2, -1, window)[5:-5, 5:-5] - mu2**2
        s12 = cv2.filter2D(a * b, -1, window)[5:-5, 5:-5] - mu1 * mu2
        ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / (
            (mu1**2 + mu2**2 + c1) * (s1_sq + s2_sq + c2)
        )
        ref_ssims.append(ssim_map.mean())

    jax_ssim_y = jax.jit(calculate_ssim, static_argnames=("crop_border", "test_y_channel"))(
        jnp.asarray(img_f32), jnp.asarray(noisy_f32), crop_border=4, test_y_channel=True
    )
    np.testing.assert_allclose(np.asarray(jax_ssim_y), np.asarray(ref_ssims), atol=1e-4)

    # 3D HWC input + vmap parity
    vmap_ssim = jax.jit(
        jax.vmap(lambda a, b: calculate_ssim(a, b, crop_border=4, test_y_channel=True))
    )(jnp.asarray(img_f32), jnp.asarray(noisy_f32))
    np.testing.assert_allclose(np.asarray(vmap_ssim), np.asarray(jax_ssim_y), atol=1e-6)
