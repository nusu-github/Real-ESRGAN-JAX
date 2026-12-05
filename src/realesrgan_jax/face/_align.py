"""Facial landmark similarity alignment, inverse warping, and soft parsing-mask blending.

Provides 5-point similarity transform estimation, affine face alignment to 512x512,
inverse warp projection back onto upscaled backgrounds, and ParseNet soft-mask
compositing matching the facexlib restoration pipeline.
"""

from typing import Literal

import cv2
import numpy as np

# Standard 5-point FFHQ reference facial landmarks for a 512x512 aligned face crop
# Order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
FFHQ_512_TEMPLATE: np.ndarray = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float64,
)

# ParseNet 19-class foreground mask LUT: classes 1..13 and 15 are face regions;
# 0 (background), 14 (neck), 16 (cloth), 17 (hair), and 18 (hat) are excluded.
_PARSING_MASK_LUT: np.ndarray = np.array(
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0],
    dtype=np.float32,
)

_BORDER_MODES: dict[str, int] = {
    "constant": cv2.BORDER_CONSTANT,
    "reflect101": cv2.BORDER_REFLECT101,
    "reflect": cv2.BORDER_REFLECT,
    "replicate": cv2.BORDER_REPLICATE,
}


def get_face_template(
    face_size: int = 512,
    crop_ratio: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Return the 5-point reference facial landmark template for ``(face_size, crop_ratio)``.

    Args:
        face_size: Base square face crop size in pixels (default 512).
        crop_ratio: ``(height_ratio, width_ratio)`` multiplier ``>= 1.0``.

    Returns:
        Float64 array of shape ``(5, 2)`` containing ``(x, y)`` reference coordinates.
    """
    if crop_ratio[0] < 1.0 or crop_ratio[1] < 1.0:
        raise ValueError(f"crop_ratio entries must be >= 1.0, got {crop_ratio!r}.")
    template = FFHQ_512_TEMPLATE * (float(face_size) / 512.0)
    if crop_ratio[0] > 1.0:
        template[:, 1] += face_size * (crop_ratio[0] - 1.0) * 0.5
    if crop_ratio[1] > 1.0:
        template[:, 0] += face_size * (crop_ratio[1] - 1.0) * 0.5
    return template


def estimate_similarity_transform(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    method: Literal["least_squares", "lmeds"] = "least_squares",
) -> np.ndarray:
    """Estimate a 2D non-reflective similarity matrix ``M`` (2x3) from ``src_pts`` to ``dst_pts``.

    The returned matrix ``M`` satisfies ``[x', y']^T = M @ [x, y, 1]^T`` and has
    the isotropic rotation-plus-scale form ``[[a, -b, tx], [b, a, ty]]``, making it
    directly usable with ``cv2.warpAffine``.

    Args:
        src_pts: Source landmark coordinates of shape ``(N, 2)`` with ``N >= 2``.
        dst_pts: Destination landmark coordinates of shape ``(N, 2)``.
        method: ``"least_squares"`` for exact closed-form L2 similarity estimation
            (deterministic, no reflection), or ``"lmeds"`` for OpenCV LMEDS partial affine.

    Returns:
        Float64 affine transform matrix of shape ``(2, 3)``.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError(
            f"src_pts and dst_pts must have matching shape (N, 2), got {src.shape} and {dst.shape}."
        )
    n_pts = src.shape[0]
    if n_pts < 2:
        raise ValueError(f"At least 2 point pairs are required, got {n_pts}.")

    if method == "lmeds" and n_pts >= 3:
        mat, _ = cv2.estimateAffinePartial2D(
            src.astype(np.float32),
            dst.astype(np.float32),
            method=cv2.LMEDS,
        )
        if mat is not None and np.all(np.isfinite(mat)):
            return mat.astype(np.float64)
    elif method not in ("least_squares", "lmeds"):
        raise ValueError(
            f"Unsupported similarity estimation method: {method!r}. "
            "Expected 'least_squares' or 'lmeds'."
        )

    # Solve exact linear least squares for [a, b, tx, ty]:
    #   a * x - b * y + tx = x'
    #   b * x + a * y + ty = y'
    design = np.zeros((2 * n_pts, 4), dtype=np.float64)
    rhs = np.zeros((2 * n_pts,), dtype=np.float64)

    design[0::2, 0] = src[:, 0]
    design[0::2, 1] = -src[:, 1]
    design[0::2, 2] = 1.0
    rhs[0::2] = dst[:, 0]

    design[1::2, 0] = src[:, 1]
    design[1::2, 1] = src[:, 0]
    design[1::2, 3] = 1.0
    rhs[1::2] = dst[:, 1]

    params, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
    if rank < 4:
        raise ValueError("Degenerate landmark configuration: points must not all coincide.")

    a, b, tx, ty = params
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def apply_affine_points(points: np.ndarray, affine_matrix: np.ndarray) -> np.ndarray:
    """Transform ``(N, 2)`` 2D coordinates by a ``(2, 3)`` affine matrix."""
    pts = np.asarray(points, dtype=np.float64)
    mat = np.asarray(affine_matrix, dtype=np.float64)
    return pts @ mat[:, :2].T + mat[:, 2]


def invert_affine_matrix(
    affine_matrix: np.ndarray,
    *,
    upscale_factor: float = 1.0,
    add_half_pixel_offset: bool = True,
) -> np.ndarray:
    """Invert an alignment affine matrix and scale it for paste-back onto an upscaled image.

    Args:
        affine_matrix: Forward ``(2, 3)`` transform mapping input image -> aligned face crop.
        upscale_factor: Scale factor between the input image and the upscaled background.
        add_half_pixel_offset: If ``True`` and ``upscale_factor > 1``, add ``0.5 * upscale_factor``
            to the translation column to match facexlib's subpixel paste-back alignment.

    Returns:
        Float64 ``(2, 3)`` inverse affine matrix mapping aligned face crop -> upscaled background.
    """
    inv = cv2.invertAffineTransform(np.asarray(affine_matrix, dtype=np.float64))
    inv = inv * float(upscale_factor)
    if add_half_pixel_offset and upscale_factor > 1.0:
        inv[:, 2] += 0.5 * float(upscale_factor)
    return inv


def align_and_crop_face(
    image: np.ndarray,
    landmarks_5: np.ndarray,
    *,
    face_size: int = 512,
    crop_ratio: tuple[float, float] = (1.0, 1.0),
    border_mode: Literal["constant", "reflect101", "reflect", "replicate"] = "constant",
    border_value: tuple[int, int, int] = (135, 133, 132),
    method: Literal["least_squares", "lmeds"] = "least_squares",
) -> tuple[np.ndarray, np.ndarray]:
    """Align and crop a face region using 5 facial landmarks.

    Args:
        image: Source HWC image array.
        landmarks_5: Detected 5-point facial landmarks with shape ``(5, 2)``.
        face_size: Base square crop resolution (default 512).
        crop_ratio: ``(height_ratio, width_ratio)`` multiplier ``>= 1.0``.
        border_mode: OpenCV border extrapolation mode.
        border_value: Fill color used when ``border_mode="constant"``.
        method: Similarity transform estimator (``"least_squares"`` or ``"lmeds"``).

    Returns:
        Tuple ``(cropped_face, affine_matrix)`` where ``cropped_face`` has shape
        ``(out_h, out_w, C)`` and ``affine_matrix`` has shape ``(2, 3)``.
    """
    if border_mode not in _BORDER_MODES:
        raise ValueError(
            f"Unsupported border_mode: {border_mode!r}. "
            f"Expected one of {tuple(_BORDER_MODES)}."
        )
    template = get_face_template(face_size=face_size, crop_ratio=crop_ratio)
    affine_matrix = estimate_similarity_transform(landmarks_5, template, method=method)
    out_w = int(round(face_size * crop_ratio[1]))
    out_h = int(round(face_size * crop_ratio[0]))

    cropped = cv2.warpAffine(
        image,
        affine_matrix,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=_BORDER_MODES[border_mode],
        borderValue=border_value,
    )
    return cropped, affine_matrix


def build_parsing_mask(
    parsing_labels: np.ndarray,
    *,
    blur_ksize: int = 101,
    blur_sigma: float = 11.0,
    border_threshold: int = 10,
) -> np.ndarray:
    """Convert a 19-class ParseNet argmax map into a soft blending mask in ``[0, 1]``.

    Applies the facexlib foreground class selection, two passes of Gaussian blur,
    and zeroing of the outer border pixels to prevent seam artifacts.

    Args:
        parsing_labels: Integer class index map of shape ``(H, W)`` with values in ``[0, 18]``.
        blur_ksize: Odd Gaussian kernel width/height in pixels.
        blur_sigma: Gaussian standard deviation in pixels.
        border_threshold: Width of the zeroed border rim in pixels.

    Returns:
        Float32 soft mask of shape ``(H, W)`` with values in ``[0.0, 1.0]``.
    """
    labels = np.asarray(parsing_labels)
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D parsing_labels array, got shape {labels.shape}.")

    clipped = np.clip(labels.astype(np.int64, copy=False), 0, _PARSING_MASK_LUT.shape[0] - 1)
    mask = _PARSING_MASK_LUT[clipped].astype(np.float32, copy=True)

    ksize = int(blur_ksize)
    if ksize > 1:
        if ksize % 2 == 0:
            ksize += 1
        mask = cv2.GaussianBlur(mask, (ksize, ksize), blur_sigma)
        mask = cv2.GaussianBlur(mask, (ksize, ksize), blur_sigma)

    h, w = mask.shape
    thres = int(border_threshold)
    if thres > 0 and 2 * thres < min(h, w):
        mask[:thres, :] = 0.0
        mask[-thres:, :] = 0.0
        mask[:, :thres] = 0.0
        mask[:, -thres:] = 0.0

    return np.clip(mask, 0.0, 1.0).astype(np.float32, copy=False)


def build_square_soft_mask(
    face_hw: tuple[int, int],
    inverse_affine: np.ndarray,
    output_hw: tuple[int, int],
    *,
    upscale_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build eroded square soft mask in background coordinates when ParseNet is disabled.

    Returns:
        Tuple ``(inv_soft_mask, inv_mask_erosion)`` both float32 of shape ``(out_h, out_w)``.
    """
    out_h, out_w = output_hw
    mask = np.ones((face_hw[0], face_hw[1]), dtype=np.float32)
    inv_mask = cv2.warpAffine(mask, inverse_affine, (out_w, out_h))

    erode_k = max(1, int(round(2 * upscale_factor)))
    inv_mask_erosion = cv2.erode(inv_mask, np.ones((erode_k, erode_k), dtype=np.uint8))

    total_face_area = float(np.sum(inv_mask_erosion))
    w_edge = int(total_face_area**0.5) // 20
    if w_edge >= 1:
        erosion_radius = w_edge * 2
        inv_mask_center = cv2.erode(
            inv_mask_erosion, np.ones((erosion_radius, erosion_radius), dtype=np.uint8)
        )
        blur_size = w_edge * 2 + 1
        inv_soft_mask = cv2.GaussianBlur(inv_mask_center, (blur_size, blur_size), 0.0)
    else:
        inv_soft_mask = inv_mask_erosion

    return (
        np.clip(inv_soft_mask, 0.0, 1.0).astype(np.float32, copy=False),
        np.clip(inv_mask_erosion, 0.0, 1.0).astype(np.float32, copy=False),
    )


def paste_face_back(
    restored_face: np.ndarray,
    background_image: np.ndarray,
    inverse_affine: np.ndarray,
    *,
    soft_mask: np.ndarray | None = None,
    upscale_factor: float = 1.0,
) -> np.ndarray:
    """Inverse-warp a restored face and alpha-blend it onto a background image.

    Args:
        restored_face: Restored face crop of shape ``(Hf, Wf, 3)``.
        background_image: Target background image of shape ``(H, W, 3)`` or ``(H, W, 4)``.
        inverse_affine: ``(2, 3)`` matrix mapping restored face coordinates -> background pixels.
        soft_mask: Optional float mask in ``[0, 1]`` in face space ``(Hm, Wm)``. When omitted,
            an eroded feathered square mask is synthesized automatically.
        upscale_factor: Upscale factor used for square-mask erosion sizing when ``soft_mask`` is
            ``None``.

    Returns:
        Blended image with the same shape and dtype as ``background_image``.
    """
    bg_h, bg_w = background_image.shape[:2]
    inv_restored = cv2.warpAffine(
        restored_face.astype(np.float32, copy=False),
        inverse_affine,
        (bg_w, bg_h),
        flags=cv2.INTER_LINEAR,
    )

    if soft_mask is not None:
        mask_f = np.asarray(soft_mask, dtype=np.float32)
        if mask_f.shape[:2] != restored_face.shape[:2]:
            mask_f = cv2.resize(
                mask_f,
                (restored_face.shape[1], restored_face.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        inv_mask = cv2.warpAffine(mask_f, inverse_affine, (bg_w, bg_h), flags=cv2.INTER_AREA)
        inv_soft_mask = np.clip(inv_mask, 0.0, 1.0)[:, :, None]
        pasted_face = inv_restored
    else:
        inv_soft_mask_2d, inv_erosion_2d = build_square_soft_mask(
            (restored_face.shape[0], restored_face.shape[1]),
            inverse_affine,
            (bg_h, bg_w),
            upscale_factor=upscale_factor,
        )
        inv_soft_mask = inv_soft_mask_2d[:, :, None]
        pasted_face = inv_erosion_2d[:, :, None] * inv_restored

    bg_float = background_image.astype(np.float32, copy=False)
    if bg_float.ndim == 3 and bg_float.shape[2] == 4:
        alpha = bg_float[:, :, 3:4]
        blended_rgb = inv_soft_mask * pasted_face + (1.0 - inv_soft_mask) * bg_float[:, :, :3]
        blended = np.concatenate([blended_rgb, alpha], axis=2)
    else:
        blended = inv_soft_mask * pasted_face + (1.0 - inv_soft_mask) * bg_float

    if np.issubdtype(background_image.dtype, np.integer):
        info = np.iinfo(background_image.dtype)
        return np.clip(np.rint(blended), info.min, info.max).astype(background_image.dtype)
    return blended.astype(background_image.dtype)
