"""Behavioral and numerical-parity tests for ``realesrgan_jax.degradation``."""

from __future__ import annotations

from dataclasses import replace

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from realesrgan_jax.degradation import (
    DegradationConfig,
    DegradationPool,
    KernelConfig,
    KernelType,
    ResizeMode,
    add_gaussian_noise,
    add_poisson_noise,
    bivariate_gaussian,
    bivariate_generalized_gaussian,
    bivariate_plateau,
    circular_lowpass_kernel,
    diff_jpeg,
    filter2d,
    filter2d_separable,
    gaussian_kernel_1d,
    generate_degradation_kernels,
    init_pool,
    interpolation_matrix,
    pulse_kernel,
    quality_to_factor,
    random_mixed_kernels,
    resize_image,
    second_order_degrade,
    update_pool,
    usm_sharpen,
)


def test_blur_kernels_normalization_symmetry_and_determinism() -> None:
    iso = bivariate_gaussian(15, 2.0, 2.0, 0.0, isotropic=True)
    assert iso.shape == (15, 15)
    assert iso.dtype == np.float32
    np.testing.assert_allclose(np.sum(iso), 1.0, atol=1e-6)
    np.testing.assert_allclose(iso, iso.T, atol=1e-6)
    np.testing.assert_allclose(iso, iso[::-1, :], atol=1e-6)

    aniso = bivariate_gaussian(15, 1.0, 4.0, np.pi / 4.0, isotropic=False)
    np.testing.assert_allclose(np.sum(aniso), 1.0, atol=1e-6)
    assert np.max(np.abs(aniso - aniso[::-1, :])) > 1e-3

    gen_g = bivariate_generalized_gaussian(13, 1.5, 3.0, 0.5, beta=2.5, isotropic=False)
    np.testing.assert_allclose(np.sum(gen_g), 1.0, atol=1e-6)

    plat = bivariate_plateau(13, 1.5, 2.5, 0.3, beta=1.5, isotropic=False)
    np.testing.assert_allclose(np.sum(plat), 1.0, atol=1e-6)

    sinc = circular_lowpass_kernel(cutoff=np.pi / 2.0, kernel_size=11, pad_to=21)
    assert sinc.shape == (21, 21)
    np.testing.assert_allclose(np.sum(sinc), 1.0, atol=1e-6)
    # Zero padding outside central 11x11 window
    assert np.all(sinc[:5, :] == 0.0)
    assert np.all(sinc[-5:, :] == 0.0)
    assert np.all(sinc[:, :5] == 0.0)
    assert np.all(sinc[:, -5:] == 0.0)

    for ktype in KernelType:
        k = random_mixed_kernels(
            [ktype],
            [1.0],
            kernel_size=11,
            rng=np.random.default_rng(123),
        )
        assert k.shape == (11, 11)
        np.testing.assert_allclose(np.sum(k), 1.0, atol=1e-5)

    cfg = KernelConfig()
    k1_a, k2_a, ks_a = generate_degradation_kernels(cfg, rng=np.random.default_rng(42))
    k1_b, k2_b, ks_b = generate_degradation_kernels(cfg, rng=np.random.default_rng(42))
    for arr_a, arr_b in ((k1_a, k1_b), (k2_a, k2_b), (ks_a, ks_b)):
        assert arr_a.shape == (21, 21)
        assert arr_a.dtype == np.float32
        np.testing.assert_allclose(np.sum(arr_a), 1.0, atol=1e-5)
        np.testing.assert_array_equal(arr_a, arr_b)


def test_filter2d_parity_with_opencv_and_separable_and_vmap() -> None:
    rng = np.random.default_rng(7)
    img_np = rng.uniform(0.0, 1.0, size=(2, 32, 36, 3)).astype(np.float32)
    k0 = bivariate_gaussian(9, 1.2, 2.8, 0.7, isotropic=False)
    k1 = bivariate_plateau(9, 1.5, 1.5, 0.0, beta=1.5, isotropic=True)
    kernels_np = np.stack([k0, k1], axis=0)

    # OpenCV reflect_101 reference per batch element
    ref_list = []
    for i in range(2):
        # cv2.filter2D uses correlation (same as conv_general_dilated)
        ref_i = cv2.filter2D(
            img_np[i], ddepth=-1, kernel=kernels_np[i], borderType=cv2.BORDER_REFLECT_101
        )
        ref_list.append(ref_i)
    ref = np.stack(ref_list, axis=0)

    img_jax = jnp.asarray(img_np)
    kernels_jax = jnp.asarray(kernels_np)
    out_batched = jax.jit(filter2d)(img_jax, kernels_jax)
    out_vmap = jax.jit(jax.vmap(filter2d, in_axes=(0, 0)))(img_jax, kernels_jax)

    np.testing.assert_allclose(np.asarray(out_batched), ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_batched), np.asarray(out_vmap), atol=1e-6)

    # Pulse kernel acts as identity
    pulse = jnp.asarray(pulse_kernel(11))
    np.testing.assert_allclose(np.asarray(filter2d(img_jax, pulse)), img_np, atol=1e-6)

    # Separable 1D Gaussian matches 2D filter2d and cv2.getGaussianKernel
    g1d = gaussian_kernel_1d(51, sigma=0.0)
    g1d_cv = cv2.getGaussianKernel(51, 0).ravel().astype(np.float32)
    np.testing.assert_allclose(np.asarray(g1d), g1d_cv, atol=1e-6)

    out_sep = jax.jit(filter2d_separable)(img_jax, g1d)
    out_2d = jax.jit(filter2d)(img_jax, jnp.outer(g1d, g1d))
    np.testing.assert_allclose(np.asarray(out_sep), np.asarray(out_2d), atol=1e-5)

    # Gradients flow cleanly through filter2d
    grad = jax.grad(lambda x: jnp.mean(filter2d(x, kernels_jax) ** 2))(img_jax)
    assert grad.shape == img_jax.shape
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.linalg.norm(grad)) > 0.0


def test_gaussian_and_poisson_noise_statistics_and_vmap() -> None:
    img = jnp.full((2, 64, 64, 3), 0.5, dtype=jnp.float32)

    # Zero sigma leaves image unchanged
    out_zero = add_gaussian_noise(jax.random.key(0), img, sigma=0.0, clip=True)
    np.testing.assert_allclose(np.asarray(out_zero), np.asarray(img), atol=1e-7)

    # Empirical std matches sigma / 255.0
    sigma = 25.0
    noisy = jax.jit(add_gaussian_noise, static_argnames=("clip", "rounds"))(
        jax.random.key(1), img, sigma=sigma, gray_noise=False, clip=False, rounds=False
    )
    empirical_std = float(jnp.std(noisy - img))
    assert abs(empirical_std - sigma / 255.0) < 0.01

    # Gray noise has identical perturbation across RGB channels
    noisy_gray = add_gaussian_noise(
        jax.random.key(2), img, sigma=20.0, gray_noise=True, clip=False
    )
    delta_gray = noisy_gray - img
    np.testing.assert_allclose(
        np.asarray(delta_gray[..., 0]), np.asarray(delta_gray[..., 1]), atol=1e-7
    )
    np.testing.assert_allclose(
        np.asarray(delta_gray[..., 1]), np.asarray(delta_gray[..., 2]), atol=1e-7
    )

    # Poisson shot noise variance increases with image intensity and handles zeros safely.
    # Attach a 256-level stripe so both images share identical vals=256 quantization scaling.
    ramp = jnp.linspace(0.0, 1.0, 256, dtype=jnp.float32).reshape(1, 1, 256, 1)
    ramp_rgb = jnp.broadcast_to(ramp, (1, 1, 256, 3))
    dark_rich = jnp.concatenate([jnp.full((1, 64, 256, 3), 0.1), ramp_rgb], axis=1)
    bright_rich = jnp.concatenate([jnp.full((1, 64, 256, 3), 0.8), ramp_rgb], axis=1)
    p_dark = (
        add_poisson_noise(jax.random.key(3), dark_rich, scale=1.0, clip=False)[:, :64] - 0.1
    )
    p_bright = (
        add_poisson_noise(jax.random.key(4), bright_rich, scale=1.0, clip=False)[:, :64] - 0.8
    )
    assert float(jnp.var(p_bright)) > float(jnp.var(p_dark)) * 3.0

    zeros = jnp.zeros((2, 16, 16, 3), dtype=jnp.float32)
    p_zero = jax.jit(add_poisson_noise)(jax.random.key(5), zeros, scale=1.0)
    assert bool(jnp.all(jnp.isfinite(p_zero)))
    np.testing.assert_allclose(np.asarray(p_zero), 0.0, atol=1e-7)

    # vmap compatibility
    keys = jax.random.split(jax.random.key(6), 2)
    vmapped_g = jax.jit(jax.vmap(add_gaussian_noise, in_axes=(0, 0, None)))(keys, img, 15.0)
    vmapped_p = jax.jit(jax.vmap(add_poisson_noise, in_axes=(0, 0, None)))(keys, img, 1.0)
    assert vmapped_g.shape == img.shape
    assert vmapped_p.shape == img.shape
    assert bool(jnp.all(jnp.isfinite(vmapped_g)))
    assert bool(jnp.all(jnp.isfinite(vmapped_p)))


def test_diff_jpeg_quality_padding_jit_vmap_and_ste_gradients() -> None:
    # BasicSR quality_to_factor formula checks
    np.testing.assert_allclose(float(quality_to_factor(20.0)), 2.5, atol=1e-6)
    np.testing.assert_allclose(float(quality_to_factor(50.0)), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(quality_to_factor(90.0)), 0.2, atol=1e-6)

    # Smooth structured image with non-multiple-of-16 dimensions (37x53)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 37), np.linspace(0.0, 1.0, 53), indexing="ij")
    luma = (0.5 + 0.35 * np.sin(xx * 10.0) * np.cos(yy * 8.0)).astype(np.float32)
    img_smooth = np.stack([luma, luma, luma], axis=-1)
    img = jnp.asarray(np.stack([img_smooth, 1.0 - img_smooth], axis=0))

    jitted_jpeg = jax.jit(diff_jpeg, static_argnames=("differentiable",))
    out_low = jitted_jpeg(img, 20.0, differentiable=True)
    out_high = jitted_jpeg(img, 95.0, differentiable=True)
    out_max = jitted_jpeg(img, 100.0, differentiable=True)

    assert out_low.shape == img.shape
    assert out_high.shape == img.shape
    assert bool(jnp.all(jnp.isfinite(out_max)))
    assert float(jnp.min(out_low)) >= 0.0 and float(jnp.max(out_low)) <= 1.0

    # Higher quality preserves the image significantly better than lower quality
    mse_low = float(jnp.mean((out_low - img) ** 2))
    mse_high = float(jnp.mean((out_high - img) ** 2))
    assert mse_high < mse_low * 0.1

    # Per-sample quality vector matches vmap
    qualities = jnp.array([25.0, 85.0], dtype=jnp.float32)
    out_batch_q = jitted_jpeg(img, qualities, differentiable=True)
    out_vmap_q = jax.jit(jax.vmap(diff_jpeg, in_axes=(0, 0)))(img, qualities)
    np.testing.assert_allclose(np.asarray(out_batch_q), np.asarray(out_vmap_q), atol=1e-5)

    # STE gradient is finite and non-zero
    grad_fn = jax.jit(jax.grad(lambda x: jnp.mean(diff_jpeg(x, 50.0, differentiable=True) ** 2)))
    grads = grad_fn(img)
    assert grads.shape == img.shape
    assert bool(jnp.all(jnp.isfinite(grads)))
    assert float(jnp.linalg.norm(grads)) > 0.0


def test_usm_sharpen_parity_with_opencv_reference() -> None:
    rng = np.random.default_rng(19)
    img_np = rng.uniform(0.0, 1.0, size=(2, 48, 48, 3)).astype(np.float32)

    # BasicSR / OpenCV USM reference
    ref_list = []
    for i in range(2):
        blur = cv2.GaussianBlur(img_np[i], (51, 51), 0)
        residual = img_np[i] - blur
        mask = (np.abs(residual) * 255.0 > 10.0).astype(np.float32)
        soft_mask = cv2.GaussianBlur(mask, (51, 51), 0)
        sharp = np.clip(img_np[i] + 0.5 * residual, 0.0, 1.0)
        ref_list.append(soft_mask * sharp + (1.0 - soft_mask) * img_np[i])
    ref = np.stack(ref_list, axis=0)

    img_jax = jnp.asarray(img_np)
    out = jax.jit(usm_sharpen)(img_jax)
    out_vmap = jax.jit(jax.vmap(usm_sharpen))(img_jax)

    np.testing.assert_allclose(np.asarray(out), ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out), np.asarray(out_vmap), atol=1e-6)

    # Constant image must remain unchanged
    flat = jnp.full((1, 32, 32, 3), 0.42, dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(usm_sharpen(flat)), np.asarray(flat), atol=1e-6)


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_second_order_degrade_jit_vmap_and_invariants(scale: int) -> None:
    rng = np.random.default_rng(100 + scale)
    batch_size = 2
    gt = jnp.asarray(rng.uniform(0.0, 1.0, size=(batch_size, 64, 64, 3)).astype(np.float32))
    k1s, k2s, kss = [], [], []
    for i in range(batch_size):
        k1, k2, ks = generate_degradation_kernels(rng=np.random.default_rng(200 + i))
        k1s.append(k1)
        k2s.append(k2)
        kss.append(ks)
    kernel1 = jnp.asarray(np.stack(k1s))
    kernel2 = jnp.asarray(np.stack(k2s))
    sinc_kernel = jnp.asarray(np.stack(kss))

    # Exercise full default multi-scale config for scale=4 and compact grids for scale=1,2
    if scale == 4:
        cfg = DegradationConfig(scale=4)
    else:
        cfg = DegradationConfig(
            scale=scale,  # type: ignore[arg-type]
            resize_scales=(0.5, 1.0, 1.25),
            resize_scales2=(0.5, 1.0),
        )
    jitted = jax.jit(second_order_degrade, static_argnames=("config",))

    lq_a, gt_a, gt_usm_a = jitted(
        jax.random.key(0), gt, kernel1, kernel2, sinc_kernel, config=cfg
    )
    lq_b, _, gt_usm_b = jitted(jax.random.key(0), gt, kernel1, kernel2, sinc_kernel, config=cfg)
    lq_c = jitted(jax.random.key(99), gt, kernel1, kernel2, sinc_kernel, config=cfg).lq

    assert lq_a.shape == (batch_size, 64 // scale, 64 // scale, 3)
    assert gt_usm_a.shape == (batch_size, 64, 64, 3)
    # Without cropping, the returned GT is the untouched input
    np.testing.assert_array_equal(np.asarray(gt_a), np.asarray(gt))
    assert bool(jnp.all(jnp.isfinite(lq_a)))
    assert bool(jnp.all(jnp.isfinite(gt_usm_a)))
    assert float(jnp.min(lq_a)) >= 0.0 and float(jnp.max(lq_a)) <= 1.0
    # Final LQ is rounded to 1/255 grid
    np.testing.assert_allclose(
        np.asarray(lq_a * 255.0), np.round(np.asarray(lq_a * 255.0)), atol=1e-5
    )
    # Deterministic given same PRNGKey, distinct across different PRNGKeys
    np.testing.assert_array_equal(np.asarray(lq_a), np.asarray(lq_b))
    np.testing.assert_array_equal(np.asarray(gt_usm_a), np.asarray(gt_usm_b))
    assert float(jnp.mean(jnp.abs(lq_a - lq_c))) > 1e-4

    # Verify vmap compatibility on scale=4
    if scale == 4:
        vmap_cfg = DegradationConfig(scale=4, resize_scales=(0.5, 1.0), resize_scales2=(0.5, 1.0))
        keys = jax.random.split(jax.random.key(7), batch_size)
        vmapped = jax.jit(
            jax.vmap(
                lambda k, g, a, b, s: second_order_degrade(k, g, a, b, s, config=vmap_cfg),
            )
        )
        lq_v, gt_v, gt_usm_v = vmapped(keys, gt, kernel1, kernel2, sinc_kernel)
        assert lq_v.shape == lq_a.shape
        assert gt_v.shape == gt.shape
        assert gt_usm_v.shape == gt_usm_a.shape
        assert bool(jnp.all(jnp.isfinite(lq_v)))


def test_second_order_degrade_shared_crop_window() -> None:
    # Smooth, spatially unique GT so a crop location can be identified exactly
    yy, xx = np.meshgrid(np.arange(80), np.arange(80), indexing="ij")
    base = np.stack([yy / 79.0, xx / 79.0, 0.5 * np.ones_like(xx, dtype=np.float64)], axis=-1)
    gt = jnp.asarray(np.stack([base, base[::-1]], axis=0).astype(np.float32))
    k = jnp.broadcast_to(jnp.asarray(pulse_kernel(21))[None, ...], (2, 21, 21))
    cfg = DegradationConfig(
        scale=4,
        gt_size=48,
        resize_scales=(0.5, 1.0),
        resize_scales2=(0.5, 1.0),
    )
    jitted = jax.jit(second_order_degrade, static_argnames=("config",))
    lq, gt_crop, gt_usm_crop = jitted(jax.random.key(12), gt, k, k, k, config=cfg)
    full = jitted(jax.random.key(12), gt, k, k, k, config=replace(cfg, gt_size=None))

    assert gt_crop.shape == (2, 48, 48, 3)
    assert gt_usm_crop.shape == (2, 48, 48, 3)
    assert lq.shape == (2, 12, 12, 3)

    # Locate the GT crop window inside the full GT and check that gt_usm and lq
    # were cropped with the same (scaled) window.
    top = int(round(float(gt_crop[0, 0, 0, 0]) * 79.0))
    left = int(round(float(gt_crop[0, 0, 0, 1]) * 79.0))
    assert top % 4 == 0 and left % 4 == 0
    np.testing.assert_array_equal(
        np.asarray(gt_crop), np.asarray(gt[:, top : top + 48, left : left + 48])
    )
    np.testing.assert_array_equal(
        np.asarray(gt_usm_crop), np.asarray(full.gt_usm[:, top : top + 48, left : left + 48])
    )
    t4, l4 = top // 4, left // 4
    np.testing.assert_array_equal(
        np.asarray(lq), np.asarray(full.lq[:, t4 : t4 + 12, l4 : l4 + 12])
    )


@pytest.mark.parametrize("mode", list(ResizeMode))
def test_resize_image_invariants(mode: ResizeMode) -> None:
    rng = np.random.default_rng(3)
    img = jnp.asarray(rng.uniform(0.0, 1.0, size=(2, 23, 31, 3)).astype(np.float32))

    # Same-size resize is the identity for every mode
    np.testing.assert_allclose(
        np.asarray(resize_image(img, (23, 31), mode)), np.asarray(img), atol=1e-6
    )
    # Constant images stay constant (rows of every interpolation matrix sum to 1)
    for size in ((9, 14), (40, 57)):
        mat = interpolation_matrix(23, size[0], mode)
        np.testing.assert_allclose(mat.sum(axis=1), 1.0, atol=1e-6)
        flat = jnp.full((1, 23, 31, 3), 0.37, dtype=jnp.float32)
        np.testing.assert_allclose(np.asarray(resize_image(flat, size, mode)), 0.37, atol=1e-6)
    # Traced mode index selects the same matrix as the static mode
    traced = jax.jit(lambda x, m: resize_image(x, (11, 17), m))(img, jnp.int32(int(mode)))
    np.testing.assert_allclose(
        np.asarray(traced), np.asarray(resize_image(img, (11, 17), mode)), atol=1e-6
    )
    # Area downsampling by an integer factor equals block averaging
    if mode == ResizeMode.AREA:
        even = img[:, :22, :30]
        blocks = even.reshape(2, 11, 2, 15, 2, 3).mean(axis=(2, 4))
        np.testing.assert_allclose(
            np.asarray(resize_image(even, (11, 15), mode)), np.asarray(blocks), atol=1e-6
        )


def test_degradation_pool_filling_shuffling_and_pair_correspondence() -> None:
    pool = DegradationPool(pool_size=6)
    state = pool.init(lq_shape=(8, 8, 3), gt_shape=(32, 32, 3))
    assert int(state.ptr) == 0

    jitted_update = jax.jit(update_pool)

    # Encode unique integer IDs into every (lq, gt) pair to verify exact pairing preservation
    for step in range(3):
        ids = jnp.array([step * 2 + 1, step * 2 + 2], dtype=jnp.float32)
        lq = jnp.broadcast_to(ids[:, None, None, None], (2, 8, 8, 3))
        gt = jnp.broadcast_to((ids * 10.0)[:, None, None, None], (2, 32, 32, 3))
        state, out_lq, out_gt = jitted_update(jax.random.key(step), state, lq, gt)
        # While filling, incoming batch is returned unchanged
        np.testing.assert_array_equal(np.asarray(out_lq), np.asarray(lq))
        np.testing.assert_array_equal(np.asarray(out_gt), np.asarray(gt))
        assert int(state.ptr) == (step + 1) * 2

    # Pool is now full (ptr == 6); next update shuffles and dequeues from pool
    new_ids = jnp.array([101.0, 102.0], dtype=jnp.float32)
    new_lq = jnp.broadcast_to(new_ids[:, None, None, None], (2, 8, 8, 3))
    new_gt = jnp.broadcast_to((new_ids * 10.0)[:, None, None, None], (2, 32, 32, 3))
    state2, deq_lq, deq_gt = jitted_update(jax.random.key(999), state, new_lq, new_gt)

    assert int(state2.ptr) == 6
    # Dequeued pairs came from the pool (IDs in 1..6), NOT from new_ids (101..102)
    deq_lq_ids = np.asarray(deq_lq[:, 0, 0, 0])
    deq_gt_ids = np.asarray(deq_gt[:, 0, 0, 0])
    assert set(deq_lq_ids.tolist()).issubset({1.0, 2.0, 3.0, 4.0, 5.0, 6.0})
    # Exact correspondence: gt_id == 10 * lq_id for both dequeued batch and pool entries
    np.testing.assert_allclose(deq_gt_ids, deq_lq_ids * 10.0)
    pool_lq_ids = np.asarray(state2.queue_lq[:, 0, 0, 0])
    pool_gt_ids = np.asarray(state2.queue_gt[:, 0, 0, 0])
    np.testing.assert_allclose(pool_gt_ids, pool_lq_ids * 10.0)
    # Multiset conservation: pool + dequeued == {1..6, 101, 102}
    assert sorted(pool_lq_ids.tolist() + deq_lq_ids.tolist()) == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        101.0,
        102.0,
    ]
    # Direct init_pool parity
    direct_state = init_pool(6, (8, 8, 3), (32, 32, 3))
    assert direct_state.queue_lq.shape == state.queue_lq.shape
