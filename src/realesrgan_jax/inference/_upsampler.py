"""High-level JIT-compiled Real-ESRGAN upsampler with tiling, RGBA, and face enhancement."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import jax.numpy as jnp
import numpy as np
from flax import nnx

from realesrgan_jax.inference._tiling import (
    _run_tiled_numpy,
    _unpad_numpy,
    pad_for_inference,
    unpad_output,
)
from realesrgan_jax.types import ImageNHWC, Precision, ScaleFactor


class ImageMode(StrEnum):
    """Color channel layout of an input or output image."""

    L = "L"
    RGB = "RGB"
    RGBA = "RGBA"


class AlphaUpsamplerMode(StrEnum):
    """Method used to upscale the alpha channel of RGBA images."""

    REALESRGAN = "realesrgan"
    BICUBIC = "bicubic"


@runtime_checkable
class FaceEnhancerProtocol(Protocol):
    """Structural interface for optional face restoration integration.

    Any face restorer (such as ``realesrgan_jax.face.FaceRestorer``) exposing
    this ``enhance`` method can be passed to :class:`RealESRGANUpsampler`.
    """

    def enhance(
        self,
        image_rgb_uint8: np.ndarray,
        background_rgb_uint8: np.ndarray | None = None,
        weight: float = 0.5,
    ) -> np.ndarray:
        """Restore faces in ``image_rgb_uint8`` and blend onto ``background_rgb_uint8``."""
        ...


@dataclass(frozen=True, slots=True)
class UpsamplerConfig:
    """Configuration for :class:`RealESRGANUpsampler`.

    Attributes:
        scale: Native upscaling factor of the underlying SR model (1, 2, or 4).
        tile_size: Spatial tile size in input pixels (``0`` disables tiling).
        tile_pad: Overlap context in input pixels around each tile.
        tile_batch_size: Number of spatial tiles batched per device call when tiling
            is enabled (must be >= 1).
        pre_pad: Reflection padding applied on bottom/right borders before inference.
        alpha_upsampler: Strategy for upscaling alpha channels on RGBA images.
        precision: Compute floating-point precision for model forward execution.
    """

    scale: ScaleFactor = 4
    tile_size: int = 0
    tile_pad: int = 10
    tile_batch_size: int = 1
    pre_pad: int = 10
    alpha_upsampler: AlphaUpsamplerMode = AlphaUpsamplerMode.REALESRGAN
    precision: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.scale not in (1, 2, 4):
            raise ValueError(f"scale must be 1, 2, or 4, got {self.scale}")
        if self.tile_size < 0:
            raise ValueError(f"tile_size must be >= 0, got {self.tile_size}")
        if self.tile_pad < 0:
            raise ValueError(f"tile_pad must be >= 0, got {self.tile_pad}")
        if self.tile_batch_size < 1:
            raise ValueError(f"tile_batch_size must be >= 1, got {self.tile_batch_size}")
        if self.pre_pad < 0:
            raise ValueError(f"pre_pad must be >= 0, got {self.pre_pad}")


@nnx.jit
def _jit_model_forward(model: Any, x: ImageNHWC) -> ImageNHWC:
    """JIT-compiled forward pass that keeps NNX model state dynamic."""
    return model(x)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk in RGB, RGBA, or grayscale format, preserving bit depth.

    Args:
        path: Path to an image file readable by OpenCV.

    Returns:
        NumPy array of shape ``(H, W)`` (grayscale), ``(H, W, 3)`` (RGB), or
        ``(H, W, 4)`` (RGBA) with its original ``uint8`` or ``uint16`` dtype.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If OpenCV fails to decode the image.
    """
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to decode image file: {img_path}")
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img


def save_image(image: np.ndarray, path: str | Path) -> Path:
    """Save an RGB, RGBA, or grayscale image array to disk.

    Accepts ``uint8``, ``uint16``, or floating-point arrays in ``[0, 1]``
    (which are rounded and converted to ``uint8``).

    Args:
        image: Array of shape ``(H, W)``, ``(H, W, 3)``, or ``(H, W, 4)``.
        path: Destination file path (parent directories are created).

    Returns:
        Path to the saved image file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0)
        arr = np.rint(arr * 255.0).astype(np.uint8)
    elif arr.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Unsupported image dtype for saving: {arr.dtype}")

    if arr.ndim == 3 and arr.shape[2] == 3:
        to_write = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        to_write = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    elif arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        to_write = arr
    else:
        raise ValueError(f"Unsupported image shape for saving: {arr.shape}")

    if not cv2.imwrite(str(out_path), to_write):
        raise OSError(f"Failed to write image to '{out_path}'")
    return out_path


class RealESRGANUpsampler:
    """End-to-end super-resolution inference runner for Real-ESRGAN NNX models.

    Supports JIT-compiled single-pass or static-shape tiled inference, pre-pad
    and modulo border padding, arbitrary ``outscale`` resampling, RGBA alpha
    upscaling, ``uint8`` / ``uint16`` / ``float32`` image inputs, and optional
    face restoration via :class:`FaceEnhancerProtocol`.
    """

    def __init__(
        self,
        model: nnx.Module,
        config: UpsamplerConfig | None = None,
        *,
        face_enhancer: FaceEnhancerProtocol | None = None,
    ) -> None:
        self.model = model
        self.config = config if config is not None else UpsamplerConfig()
        self.face_enhancer = face_enhancer
        self._dtype = self.config.precision.to_dtype()

    def _run_model(self, x: ImageNHWC) -> ImageNHWC:
        return _jit_model_forward(self.model, jnp.asarray(x, dtype=self._dtype))

    def _enhance_tiled_numpy(self, image_nhwc: ImageNHWC) -> np.ndarray:
        padded, pad_info = pad_for_inference(
            jnp.asarray(image_nhwc, dtype=self._dtype),
            scale=self.config.scale,
            pre_pad=self.config.pre_pad,
        )
        stitched = _run_tiled_numpy(
            self._run_model,
            padded,
            scale=self.config.scale,
            tile_size=self.config.tile_size,
            tile_pad=self.config.tile_pad,
            tile_batch_size=self.config.tile_batch_size,
        )
        cropped = _unpad_numpy(stitched, scale=self.config.scale, pad_info=pad_info)
        return np.clip(cropped.astype(np.float32, copy=False), 0.0, 1.0)

    def enhance_array(self, image_nhwc: ImageNHWC) -> ImageNHWC:
        """Upscale a float ``[0, 1]`` NHWC image batch using configured padding and tiling.

        Args:
            image_nhwc: Input NHWC array of shape ``(B, H, W, 3)`` in ``[0, 1]``.

        Returns:
            Upscaled NHWC array of shape ``(B, H * scale, W * scale, 3)``
            clipped to ``[0.0, 1.0]`` as ``float32``.
        """
        if self.config.tile_size > 0:
            return jnp.asarray(self._enhance_tiled_numpy(image_nhwc), dtype=jnp.float32)
        padded, pad_info = pad_for_inference(
            jnp.asarray(image_nhwc, dtype=self._dtype),
            scale=self.config.scale,
            pre_pad=self.config.pre_pad,
        )
        raw_out = self._run_model(padded)
        cropped = unpad_output(raw_out, scale=self.config.scale, pad_info=pad_info)
        return jnp.clip(cropped.astype(jnp.float32), 0.0, 1.0)

    def _upscale_rgb_float(self, rgb_f32: np.ndarray) -> np.ndarray:
        batch = jnp.asarray(rgb_f32[None, ...], dtype=self._dtype)
        if self.config.tile_size > 0:
            return self._enhance_tiled_numpy(batch)[0]
        out = self.enhance_array(batch)
        return np.asarray(out[0], dtype=np.float32)

    def enhance(
        self,
        image: np.ndarray,
        *,
        outscale: float | None = None,
        alpha_upsampler: AlphaUpsamplerMode | None = None,
        face_enhancer: FaceEnhancerProtocol | None = None,
        face_weight: float = 0.5,
    ) -> tuple[np.ndarray, ImageMode]:
        """Super-resolve a NumPy image in RGB, RGBA, or grayscale format.

        Preserves input bit depth: ``uint8`` inputs produce ``uint8``,
        ``uint16`` inputs produce ``uint16``, and floating-point inputs in
        ``[0, 1]`` produce ``float32``.

        Args:
            image: Input array of shape ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)``
                (RGB), or ``(H, W, 4)`` (RGBA).
            outscale: Optional final spatial scale factor (e.g. ``2.0`` or ``3.5``).
                When different from ``config.scale``, applies Lanczos4 resampling.
            alpha_upsampler: Override for RGBA alpha upscaling strategy.
            face_enhancer: Optional per-call override for face restoration.
            face_weight: Blend weight passed to ``face_enhancer.enhance``.

        Returns:
            Tuple of ``(upscaled_image, image_mode)``.

        Raises:
            ValueError: If ``image`` has an unsupported shape, channel count, or dtype,
                or if ``outscale <= 0``.
        """
        if outscale is not None and outscale <= 0:
            raise ValueError(f"outscale must be > 0, got {outscale}")

        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

        h_in, w_in = arr.shape[:2]
        orig_dtype = arr.dtype
        squeeze_gray_channel = False

        if orig_dtype == np.uint16:
            max_range: float | None = 65535.0
            img_f32 = arr.astype(np.float32) / 65535.0
        elif orig_dtype == np.uint8:
            max_range = 255.0
            img_f32 = arr.astype(np.float32) / 255.0
        elif np.issubdtype(orig_dtype, np.floating):
            max_range = None
            img_f32 = np.clip(arr.astype(np.float32), 0.0, 1.0)
        else:
            raise ValueError(
                f"Unsupported input dtype {orig_dtype}; expected uint8, uint16, or float"
            )

        alpha_f32: np.ndarray | None = None
        if img_f32.ndim == 2:
            mode = ImageMode.L
            rgb_f32 = np.repeat(img_f32[:, :, None], 3, axis=2)
        elif img_f32.shape[2] == 1:
            mode = ImageMode.L
            squeeze_gray_channel = True
            rgb_f32 = np.repeat(img_f32, 3, axis=2)
        elif img_f32.shape[2] == 3:
            mode = ImageMode.RGB
            rgb_f32 = img_f32
        elif img_f32.shape[2] == 4:
            mode = ImageMode.RGBA
            rgb_f32 = img_f32[:, :, :3]
            alpha_f32 = img_f32[:, :, 3]
        else:
            raise ValueError(f"Unsupported channel count {img_f32.shape[2]}; expected 1, 3, or 4")

        out_rgb = self._upscale_rgb_float(rgb_f32)

        out_alpha: np.ndarray | None = None
        if mode == ImageMode.RGBA and alpha_f32 is not None:
            alpha_mode = alpha_upsampler or self.config.alpha_upsampler
            if alpha_mode == AlphaUpsamplerMode.REALESRGAN:
                alpha_rgb = np.repeat(alpha_f32[:, :, None], 3, axis=2)
                alpha_sr = self._upscale_rgb_float(alpha_rgb)
                out_alpha = cv2.cvtColor(alpha_sr, cv2.COLOR_RGB2GRAY)
            else:
                out_alpha = cv2.resize(
                    alpha_f32,
                    (w_in * self.config.scale, h_in * self.config.scale),
                    interpolation=cv2.INTER_CUBIC,
                )
            out_alpha = np.clip(out_alpha, 0.0, 1.0)

        # Optional resampling to arbitrary outscale before optional face enhancement.
        target_scale = float(outscale) if outscale is not None else float(self.config.scale)
        if target_scale != float(self.config.scale):
            target_w = max(1, int(w_in * target_scale))
            target_h = max(1, int(h_in * target_scale))
            out_rgb = np.clip(
                cv2.resize(out_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4),
                0.0,
                1.0,
            )
            if out_alpha is not None:
                out_alpha = np.clip(
                    cv2.resize(out_alpha, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4),
                    0.0,
                    1.0,
                )

        # Optional face restoration hook (operates on RGB uint8).
        active_face_enhancer = face_enhancer if face_enhancer is not None else self.face_enhancer
        if active_face_enhancer is not None:
            in_rgb_u8 = np.rint(np.clip(rgb_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
            bg_rgb_u8 = np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            enhanced_rgb_u8 = active_face_enhancer.enhance(
                in_rgb_u8,
                background_rgb_uint8=bg_rgb_u8,
                weight=face_weight,
            )
            out_rgb = np.clip(enhanced_rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0)

        if mode == ImageMode.L:
            out_f32 = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY)
            if squeeze_gray_channel:
                out_f32 = out_f32[:, :, None]
        elif mode == ImageMode.RGBA and out_alpha is not None:
            out_f32 = np.concatenate((out_rgb, out_alpha[:, :, None]), axis=2)
        else:
            out_f32 = out_rgb

        out_f32 = np.clip(out_f32, 0.0, 1.0)
        if max_range == 65535.0:
            result = np.rint(out_f32 * 65535.0).astype(np.uint16)
        elif max_range == 255.0:
            result = np.rint(out_f32 * 255.0).astype(np.uint8)
        else:
            result = out_f32.astype(np.float32)

        return result, mode
