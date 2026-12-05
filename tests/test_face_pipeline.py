"""Behavioral tests for landmark alignment, mask blending, and end-to-end FaceRestorer."""

import math

import jax
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.face import (
    FFHQ_512_TEMPLATE,
    FaceRestorer,
    FaceRestorerConfig,
    GFPGANConfig,
    GFPGANv1Clean,
    ParseNet,
    ParseNetConfig,
    RetinaFace,
    RetinaFaceConfig,
    align_and_crop_face,
    apply_affine_points,
    build_parsing_mask,
    estimate_similarity_transform,
    get_face_template,
    invert_affine_matrix,
    paste_face_back,
)

# ---------------------------------------------------------------------------
# Landmark similarity alignment & inverse-warp round-trip tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("angle_deg", "scale", "tx", "ty"),
    [
        (0.0, 1.0, 0.0, 0.0),
        (18.5, 0.45, 85.0, 62.0),
        (-27.0, 1.35, -30.0, 120.0),
    ],
)
def test_similarity_transform_and_inverse_roundtrip_error(
    angle_deg: float,
    scale: float,
    tx: float,
    ty: float,
) -> None:
    theta = math.radians(angle_deg)
    a = scale * math.cos(theta)
    b = scale * math.sin(theta)
    true_mat = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)

    dst_pts = FFHQ_512_TEMPLATE.copy()
    # Build source landmarks by inverting true_mat onto the FFHQ template
    inv_true = invert_affine_matrix(true_mat, upscale_factor=1.0, add_half_pixel_offset=False)
    src_pts = apply_affine_points(dst_pts, inv_true)

    estimated = estimate_similarity_transform(src_pts, dst_pts, method="least_squares")
    # Similarity structure: isotropic scale & zero shear (M00 == M11, M01 == -M10, det > 0)
    np.testing.assert_allclose(estimated[0, 0], estimated[1, 1], atol=1e-10)
    np.testing.assert_allclose(estimated[0, 1], -estimated[1, 0], atol=1e-10)
    det = estimated[0, 0] * estimated[1, 1] - estimated[0, 1] * estimated[1, 0]
    assert det > 0.0
    np.testing.assert_allclose(estimated, true_mat, atol=1e-10)

    # Round-trip forward -> inverse error on landmarks
    mapped = apply_affine_points(src_pts, estimated)
    np.testing.assert_allclose(mapped, dst_pts, atol=1e-10)

    inv_est = invert_affine_matrix(estimated, upscale_factor=1.0, add_half_pixel_offset=False)
    recovered = apply_affine_points(mapped, inv_est)
    np.testing.assert_allclose(recovered, src_pts, atol=1e-10)


def test_align_crop_and_paste_back_image_roundtrip() -> None:
    # Smooth color gradient image so bilinear warp round-trip error is tightly bounded
    h, w = 256, 256
    yy, xx = np.meshgrid(np.linspace(0, 255, h), np.linspace(0, 255, w), indexing="ij")
    img = np.stack([xx, yy, 0.5 * (xx + yy)], axis=-1).astype(np.uint8)

    # Place a synthetic face centered in the image at scale 0.35 of 512x512
    template = get_face_template(face_size=128)
    landmarks = template * 1.1 + np.array([56.0, 56.0])

    cropped, affine = align_and_crop_face(img, landmarks, face_size=128)
    assert cropped.shape == (128, 128, 3)

    inv_affine = invert_affine_matrix(affine, upscale_factor=1.0, add_half_pixel_offset=False)
    interior_mask = np.zeros((128, 128), dtype=np.float32)
    interior_mask[20:108, 20:108] = 1.0

    # Paste cropped face directly back onto a black canvas and compare interior pixels to img
    black_bg = np.zeros_like(img)
    pasted = paste_face_back(cropped, black_bg, inv_affine, soft_mask=interior_mask)

    # Check pixels strictly inside the mapped interior box
    center_px = apply_affine_points(np.array([[64.0, 64.0]]), inv_affine)[0]
    cx, cy = int(round(center_px[0])), int(round(center_px[1]))
    patch_pasted = pasted[cy - 15 : cy + 15, cx - 15 : cx + 15].astype(np.float32)
    patch_orig = img[cy - 15 : cy + 15, cx - 15 : cx + 15].astype(np.float32)
    mae = float(np.mean(np.abs(patch_pasted - patch_orig)))
    assert mae < 2.0


# ---------------------------------------------------------------------------
# Soft parsing-mask & paste-back blending invariants
# ---------------------------------------------------------------------------


def test_parsing_mask_class_selection_and_border_invariants() -> None:
    # Non-face classes (0=bg, 14=neck, 16=cloth, 17=hair, 18=hat) must yield an all-zero mask
    for non_face_cls in (0, 14, 16, 17, 18):
        labels = np.full((64, 64), non_face_cls, dtype=np.int32)
        mask = build_parsing_mask(labels, blur_ksize=15, blur_sigma=3.0, border_threshold=6)
        assert mask.shape == (64, 64)
        np.testing.assert_array_equal(mask, 0.0)

    # Face class in the center must stay in [0, 1], be > 0.9 at center, and be 0.0 on the rim
    labels = np.zeros((64, 64), dtype=np.int32)
    labels[12:52, 12:52] = 1  # skin
    mask = build_parsing_mask(labels, blur_ksize=11, blur_sigma=2.0, border_threshold=6)
    assert float(mask.min()) >= 0.0
    assert float(mask.max()) <= 1.0
    assert float(mask[32, 32]) > 0.9
    np.testing.assert_array_equal(mask[:6, :], 0.0)
    np.testing.assert_array_equal(mask[-6:, :], 0.0)
    np.testing.assert_array_equal(mask[:, :6], 0.0)
    np.testing.assert_array_equal(mask[:, -6:], 0.0)


def test_paste_face_back_mask_blending_invariants() -> None:
    bg = np.full((128, 128, 3), 40, dtype=np.uint8)
    face = np.full((64, 64, 3), 220, dtype=np.uint8)
    inv_affine = np.array([[1.0, 0.0, 32.0], [0.0, 1.0, 32.0]], dtype=np.float64)

    # Zero mask must leave background completely unchanged
    zero_mask = np.zeros((64, 64), dtype=np.float32)
    out_zero = paste_face_back(face, bg, inv_affine, soft_mask=zero_mask)
    np.testing.assert_array_equal(out_zero, bg)

    # Half mask must blend halfway inside face region while keeping outside identical to bg
    half_mask = np.full((64, 64), 0.5, dtype=np.float32)
    out_half = paste_face_back(face, bg, inv_affine, soft_mask=half_mask)
    assert int(out_half[64, 64, 0]) == 130  # 0.5 * 220 + 0.5 * 40
    np.testing.assert_array_equal(out_half[:10, :10], bg[:10, :10])

    # Fallback square soft mask (soft_mask=None) blends interior and leaves distant corners intact
    out_sq = paste_face_back(face, bg, inv_affine, soft_mask=None, upscale_factor=1.0)
    assert int(out_sq[64, 64, 0]) > 200
    np.testing.assert_array_equal(out_sq[:10, :10], bg[:10, :10])

    # RGBA background preserves its alpha channel
    bg_rgba = np.concatenate([bg, np.full((128, 128, 1), 177, dtype=np.uint8)], axis=2)
    out_rgba = paste_face_back(face, bg_rgba, inv_affine, soft_mask=half_mask)
    assert out_rgba.shape == (128, 128, 4)
    np.testing.assert_array_equal(out_rgba[:, :, 3], 177)


# ---------------------------------------------------------------------------
# End-to-end FaceRestorer pipeline tests
# ---------------------------------------------------------------------------


def _build_tiny_restorer(
    *,
    use_parse: bool = True,
    upscale: float = 2.0,
    only_center_face: bool = False,
    only_keep_largest: bool = False,
) -> FaceRestorer:
    rngs = nnx.Rngs(123)
    gfpgan = GFPGANv1Clean(
        GFPGANConfig(
            out_size=32,
            num_style_feat=16,
            channel_multiplier=1,
            num_mlp=2,
            narrow=0.25,
            sft_half=True,
        ),
        rngs=rngs,
    )
    detector = RetinaFace(RetinaFaceConfig(backbone="mobilenet0.25"), rngs=rngs)
    parser = (
        ParseNet(
            ParseNetConfig(
                in_size=32,
                out_size=32,
                min_feat_size=16,
                base_ch=16,
                res_depth=1,
                ch_range=(16, 32),
            ),
            rngs=rngs,
        )
        if use_parse
        else None
    )
    cfg = FaceRestorerConfig(
        upscale=upscale,
        face_size=32,
        det_backbone="mobilenet0.25",
        use_parse=use_parse,
        only_center_face=only_center_face,
        only_keep_largest=only_keep_largest,
    )
    return FaceRestorer(gfpgan=gfpgan, detector=detector, parser=parser, config=cfg)


def test_face_restorer_weight_blending_and_aligned_mode() -> None:
    restorer = _build_tiny_restorer(use_parse=False)
    rng = np.random.default_rng(200)
    face_img = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)

    # weight=0.0 must preserve the input aligned face exactly
    out_w0 = restorer.enhance(face_img, weight=0.0, has_aligned=True)
    np.testing.assert_array_equal(out_w0, face_img)

    # weight=1.0 is pure GFPGAN output; weight=0.5 is exact midpoint
    out_w1 = restorer.enhance(face_img, weight=1.0, has_aligned=True)
    out_w05 = restorer.enhance(face_img, weight=0.5, has_aligned=True)
    expected_mid = np.clip(
        np.rint(0.5 * out_w1.astype(np.float32) + 0.5 * face_img.astype(np.float32)),
        0,
        255,
    ).astype(np.uint8)
    assert float(np.max(np.abs(out_w05.astype(np.int16) - expected_mid.astype(np.int16)))) <= 1.0

    # Stochastic key runs cleanly
    out_rand = restorer.enhance(face_img, weight=1.0, has_aligned=True, key=jax.random.key(9))
    assert out_rand.shape == (32, 32, 3)
    assert out_rand.dtype == np.uint8


def test_face_restorer_end_to_end_with_background_and_filtering() -> None:
    restorer = _build_tiny_restorer(use_parse=True, upscale=2.0)
    rng = np.random.default_rng(201)
    img = rng.integers(20, 230, size=(128, 128, 3), dtype=np.uint8)
    bg_2x = rng.integers(20, 230, size=(256, 256, 3), dtype=np.uint8)

    # 1) End-to-end call with live RetinaFace detector & callable interface
    out_live = restorer(img, bg_2x, weight=0.5)
    assert out_live.shape == (256, 256, 3)
    assert out_live.dtype == np.uint8

    # 2) Controlled detections: one large off-center face, one smaller center face, one tiny face
    tmpl = get_face_template(face_size=32)
    # Off-center large face
    lm_large = tmpl * 1.6 + np.array([4.0, 4.0])
    det_large = np.concatenate([[4.0, 4.0, 60.0, 60.0, 0.99], lm_large.reshape(-1)])
    # Center medium face
    lm_center = tmpl * 0.9 + np.array([50.0, 50.0])
    det_center = np.concatenate([[50.0, 50.0, 78.0, 78.0, 0.98], lm_center.reshape(-1)])
    # Tiny face below eye_dist_threshold=5.0
    lm_tiny = tmpl * 0.05 + np.array([100.0, 100.0])
    det_tiny = np.concatenate([[100.0, 100.0, 104.0, 104.0, 0.99], lm_tiny.reshape(-1)])
    all_dets = np.stack([det_large, det_center, det_tiny], axis=0).astype(np.float32)

    res_all = restorer.enhance_with_details(img, bg_2x, weight=0.5, detections_override=all_dets)
    assert res_all.image.shape == (256, 256, 3)
    assert len(res_all.cropped_faces) == 2  # tiny face filtered out
    assert len(res_all.restored_faces) == 2

    # only_center_face selects the center face
    res_center = restorer.enhance_with_details(
        img, bg_2x, weight=0.5, only_center_face=True, detections_override=all_dets
    )
    assert res_center.detections.shape == (1, 15)
    np.testing.assert_allclose(res_center.detections[0, :4], det_center[:4])

    # only_keep_largest selects the largest face
    restorer_largest = _build_tiny_restorer(use_parse=False, upscale=2.0, only_keep_largest=True)
    res_largest = restorer_largest.enhance_with_details(
        img, bg_2x, weight=0.5, detections_override=all_dets
    )
    assert res_largest.detections.shape == (1, 15)
    np.testing.assert_allclose(res_largest.detections[0, :4], det_large[:4])

    # Zero detections returns background unchanged
    empty_dets = np.zeros((0, 15), dtype=np.float32)
    res_empty = restorer.enhance_with_details(
        img, bg_2x, weight=0.5, detections_override=empty_dets
    )
    np.testing.assert_array_equal(res_empty.image, bg_2x)
