"""End-to-end face restoration pipeline combining RetinaFace, alignment, GFPGAN, and ParseNet."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from realesrgan_jax.face._align import (
    align_and_crop_face,
    build_parsing_mask,
    invert_affine_matrix,
    paste_face_back,
)
from realesrgan_jax.face._gfpgan import GFPGANConfig, GFPGANv1Clean
from realesrgan_jax.face._parsenet import ParseNet, ParseNetConfig
from realesrgan_jax.face._retinaface import RetinaFace, RetinaFaceConfig, detect_faces
from realesrgan_jax.face._weights import (
    PRETRAINED_FACE_MODELS,
    load_gfpgan_weights,
    load_parsenet_weights,
    load_retinaface_weights,
)
from realesrgan_jax.types import Precision, PRNGKey
from realesrgan_jax.weights import download_weights, load_pytorch_state_dict


@dataclass(frozen=True, slots=True)
class FaceRestorerConfig:
    """Configuration for :class:`FaceRestorer`.

    Attributes:
        upscale: Default output upscale factor when no upscaled background is provided.
        face_size: Spatial resolution of aligned face crops fed to GFPGAN (default 512).
        crop_ratio: ``(height_ratio, width_ratio)`` face crop multiplier ``>= 1.0``.
        det_backbone: RetinaFace backbone architecture (``"resnet50"`` or ``"mobilenet0.25"``).
        det_conf_threshold: Face detection confidence threshold.
        det_nms_threshold: Face detection NMS IoU threshold.
        eye_dist_threshold: Minimum inter-ocular pixel distance to keep a detection (or ``None``).
        only_center_face: If ``True``, restore only the face closest to the image center.
        only_keep_largest: If ``True``, restore only the face with the largest bounding box area.
        use_parse: If ``True`` and a :class:`ParseNet` is attached, blend faces with semantic masks.
        has_aligned: If ``True``, treat inputs as pre-aligned single face crops.
        default_weight: Default restoration blend factor in ``[0, 1]`` (``1.0`` = full GFPGAN,
            ``0.0`` = original input crop).
        precision: Compute precision for model execution.
    """

    upscale: float = 2.0
    face_size: int = 512
    crop_ratio: tuple[float, float] = (1.0, 1.0)
    det_backbone: Literal["resnet50", "mobilenet0.25"] = "resnet50"
    det_conf_threshold: float = 0.97
    det_nms_threshold: float = 0.4
    eye_dist_threshold: float | None = 5.0
    only_center_face: bool = False
    only_keep_largest: bool = False
    use_parse: bool = True
    has_aligned: bool = False
    default_weight: float = 0.5
    precision: Precision = Precision.FLOAT32

    def __post_init__(self) -> None:
        if self.upscale <= 0.0:
            raise ValueError(f"upscale must be positive, got {self.upscale}.")
        if not (0.0 <= self.default_weight <= 1.0):
            raise ValueError(
                f"default_weight must be in [0.0, 1.0], got {self.default_weight}."
            )
        if self.only_center_face and self.only_keep_largest:
            raise ValueError("only_center_face and only_keep_largest cannot both be True.")


@dataclass(frozen=True, slots=True)
class FaceRestorationResult:
    """Detailed output container returned by :meth:`FaceRestorer.enhance_with_details`."""

    image: np.ndarray
    cropped_faces: list[np.ndarray]
    restored_faces: list[np.ndarray]
    detections: np.ndarray


@nnx.jit
def _gfpgan_infer_det(model: GFPGANv1Clean, batch: Array) -> Array:
    out, _ = model(batch, return_rgb=False, randomize_noise=False)
    return out


@nnx.jit
def _gfpgan_infer_rand(model: GFPGANv1Clean, batch: Array, key: PRNGKey) -> Array:
    out, _ = model(batch, return_rgb=False, randomize_noise=True, key=key)
    return out


@nnx.jit
def _parsenet_infer(model: ParseNet, batch: Array) -> Array:
    logits, _ = model(batch, use_running_average=True)
    return jnp.argmax(logits, axis=-1)


def _select_largest_index(boxes: np.ndarray, h: int, w: int) -> int:
    x1 = np.clip(boxes[:, 0], 0.0, float(w))
    y1 = np.clip(boxes[:, 1], 0.0, float(h))
    x2 = np.clip(boxes[:, 2], 0.0, float(w))
    y2 = np.clip(boxes[:, 3], 0.0, float(h))
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    return int(np.argmax(areas))


def _select_center_index(boxes: np.ndarray, h: int, w: int) -> int:
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    dists = np.hypot(cx - w * 0.5, cy - h * 0.5)
    return int(np.argmin(dists))


def _normalize_rgb_to_unit_range(image_rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 ``[0, 255]`` to float32 ``[-1, 1]``."""
    return (image_rgb_uint8.astype(np.float32) / 255.0 - 0.5) / 0.5


def _denormalize_unit_to_rgb_float(tensor_nhwc: np.ndarray) -> np.ndarray:
    """Convert float32 ``[-1, 1]`` to float32 ``[0, 255]``."""
    clipped = np.clip(tensor_nhwc, -1.0, 1.0)
    return (clipped + 1.0) * 127.5


class FaceRestorer:
    """End-to-end JAX face restoration pipeline compatible with Real-ESRGAN upsamplers.

    Performs RetinaFace detection, 5-point similarity alignment, GFPGAN restoration with
    configurable ``weight`` blending, optional ParseNet soft-mask estimation, and inverse-warp
    paste-back onto an optional upscaled background image.
    """

    def __init__(
        self,
        gfpgan: GFPGANv1Clean,
        detector: RetinaFace | None = None,
        parser: ParseNet | None = None,
        config: FaceRestorerConfig | None = None,
    ) -> None:
        self.gfpgan = gfpgan
        self.detector = detector
        self.parser = parser
        self.config = config if config is not None else FaceRestorerConfig()

    @classmethod
    def from_pretrained(
        cls,
        gfpgan_model: str = "gfpgan_v1.4",
        *,
        config: FaceRestorerConfig | None = None,
        cache_dir: str | Path | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> "FaceRestorer":
        """Download and initialize official pretrained GFPGAN, RetinaFace, and ParseNet models.

        Args:
            gfpgan_model: GFPGAN key in :data:`PRETRAINED_FACE_MODELS`
                (``"gfpgan_v1.2"``, ``"gfpgan_v1.3"``, or ``"gfpgan_v1.4"``).
            config: Pipeline configuration; defaults to :class:`FaceRestorerConfig`.
            cache_dir: Weight cache directory passed to
                :func:`realesrgan_jax.weights.download_weights`.
            rngs: Initialization RNGs (overwritten by the loaded weights).

        Returns:
            A ready-to-use :class:`FaceRestorer`.

        Raises:
            KeyError: If ``gfpgan_model`` is not a registered GFPGAN checkpoint.
        """
        cfg = config if config is not None else FaceRestorerConfig()
        init_rngs = rngs if rngs is not None else nnx.Rngs(0)

        gfpgan = GFPGANv1Clean(
            GFPGANConfig(
                out_size=cfg.face_size,
                channel_multiplier=2,
                precision=cfg.precision,
            ),
            rngs=init_rngs,
        )
        if not gfpgan_model.startswith("gfpgan_") or gfpgan_model not in PRETRAINED_FACE_MODELS:
            raise KeyError(
                f"Unknown GFPGAN checkpoint {gfpgan_model!r}. Expected one of "
                f"{sorted(k for k in PRETRAINED_FACE_MODELS if k.startswith('gfpgan_'))}."
            )
        gfpgan_path = download_weights(PRETRAINED_FACE_MODELS[gfpgan_model], cache_dir=cache_dir)
        load_gfpgan_weights(gfpgan, load_pytorch_state_dict(gfpgan_path))

        detector: RetinaFace | None = None
        if not cfg.has_aligned:
            det_name = (
                "retinaface_resnet50"
                if cfg.det_backbone == "resnet50"
                else "retinaface_mobilenet0.25"
            )
            detector = RetinaFace(
                RetinaFaceConfig(backbone=cfg.det_backbone, precision=cfg.precision),
                rngs=init_rngs,
            )
            det_path = download_weights(PRETRAINED_FACE_MODELS[det_name], cache_dir=cache_dir)
            load_retinaface_weights(detector, load_pytorch_state_dict(det_path))

        parser: ParseNet | None = None
        if cfg.use_parse and not cfg.has_aligned:
            parser = ParseNet(ParseNetConfig(precision=cfg.precision), rngs=init_rngs)
            parse_path = download_weights(PRETRAINED_FACE_MODELS["parsenet"], cache_dir=cache_dir)
            load_parsenet_weights(parser, load_pytorch_state_dict(parse_path))

        return cls(gfpgan=gfpgan, detector=detector, parser=parser, config=cfg)

    def _restore_single_face(
        self,
        cropped_face_rgb: np.ndarray,
        *,
        weight: float,
        key: PRNGKey | None,
    ) -> np.ndarray:
        target_size = self.gfpgan.config.out_size
        if cropped_face_rgb.shape[0] != target_size or cropped_face_rgb.shape[1] != target_size:
            face_in = cv2.resize(
                cropped_face_rgb,
                (target_size, target_size),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            face_in = cropped_face_rgb

        batch = jnp.asarray(
            _normalize_rgb_to_unit_range(face_in)[None, ...],
            dtype=self.gfpgan.config.precision.to_dtype(),
        )
        if key is not None:
            out_j = _gfpgan_infer_rand(self.gfpgan, batch, key)
        else:
            out_j = _gfpgan_infer_det(self.gfpgan, batch)

        restored_f = _denormalize_unit_to_rgb_float(np.asarray(out_j[0], dtype=np.float32))
        if restored_f.shape[:2] != cropped_face_rgb.shape[:2]:
            restored_f = cv2.resize(
                restored_f,
                (cropped_face_rgb.shape[1], cropped_face_rgb.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        blended = weight * restored_f + (1.0 - weight) * cropped_face_rgb.astype(np.float32)
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    def _predict_parsing_mask(self, restored_face_rgb: np.ndarray) -> np.ndarray | None:
        if not self.config.use_parse or self.parser is None:
            return None
        parse_size = self.parser.config.in_size
        if (
            restored_face_rgb.shape[0] != parse_size
            or restored_face_rgb.shape[1] != parse_size
        ):
            parse_in = cv2.resize(
                restored_face_rgb,
                (parse_size, parse_size),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            parse_in = restored_face_rgb

        batch = jnp.asarray(
            _normalize_rgb_to_unit_range(parse_in)[None, ...],
            dtype=self.parser.config.precision.to_dtype(),
        )
        labels = np.asarray(_parsenet_infer(self.parser, batch)[0], dtype=np.int32)
        return build_parsing_mask(labels)

    def _prepare_background(
        self,
        src_rgb: np.ndarray,
        background_rgb_uint8: np.ndarray | None,
    ) -> tuple[np.ndarray, float]:
        h, w = src_rgb.shape[:2]
        h_up = int(round(h * self.config.upscale))
        w_up = int(round(w * self.config.upscale))

        if background_rgb_uint8 is None:
            upscaled = cv2.resize(src_rgb, (w_up, h_up), interpolation=cv2.INTER_LANCZOS4)
            return upscaled, self.config.upscale

        bg_h, bg_w = background_rgb_uint8.shape[:2]
        if bg_h == h_up and bg_w == w_up:
            return background_rgb_uint8.copy(), self.config.upscale

        scale_h = bg_h / float(h)
        scale_w = bg_w / float(w)
        if abs(scale_h - scale_w) <= 1e-2:
            return background_rgb_uint8.copy(), scale_h

        resized_bg = cv2.resize(
            background_rgb_uint8, (w_up, h_up), interpolation=cv2.INTER_LANCZOS4
        )
        return resized_bg, self.config.upscale

    def enhance_with_details(
        self,
        image_rgb_uint8: np.ndarray,
        background_rgb_uint8: np.ndarray | None = None,
        weight: float | None = None,
        *,
        has_aligned: bool | None = None,
        only_center_face: bool | None = None,
        detections_override: np.ndarray | None = None,
        key: PRNGKey | None = None,
    ) -> FaceRestorationResult:
        """Restore faces and return the composited image together with intermediate crops.

        Args:
            image_rgb_uint8: Input RGB uint8 image of shape ``(H, W, 3)`` (grayscale or RGBA
                inputs are also accepted).
            background_rgb_uint8: Optional upscaled background image (for example from a
                Real-ESRGAN upsampler) onto which restored faces are pasted.
            weight: Blending factor in ``[0.0, 1.0]`` between restored and original face crops.
                Defaults to ``config.default_weight`` (0.5).
            has_aligned: Override ``config.has_aligned`` for this call.
            only_center_face: Override ``config.only_center_face`` for this call.
            detections_override: Optional precomputed ``(N, 15)`` detections array bypassing
                RetinaFace inference (useful for custom detectors or deterministic tests).
            key: Optional JAX ``PRNGKey`` to enable stochastic StyleGAN2 noise injection.

        Returns:
            :class:`FaceRestorationResult` with composited uint8 RGB image, cropped faces,
            restored faces, and filtered detections.
        """
        eff_weight = self.config.default_weight if weight is None else float(weight)
        if not (0.0 <= eff_weight <= 1.0):
            raise ValueError(f"weight must be in [0.0, 1.0], got {eff_weight}.")

        eff_aligned = self.config.has_aligned if has_aligned is None else has_aligned
        eff_center = (
            self.config.only_center_face if only_center_face is None else only_center_face
        )

        # Normalize input image channels to RGB uint8, preserving alpha if present
        alpha_channel: np.ndarray | None = None
        if image_rgb_uint8.ndim == 2:
            src_rgb = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_GRAY2RGB)
        elif image_rgb_uint8.ndim == 3 and image_rgb_uint8.shape[2] == 4:
            alpha_channel = image_rgb_uint8[:, :, 3:4]
            src_rgb = image_rgb_uint8[:, :, :3]
        elif image_rgb_uint8.ndim == 3 and image_rgb_uint8.shape[2] == 3:
            src_rgb = image_rgb_uint8
        else:
            raise ValueError(
                f"Expected HxW, HxWx3, or HxWx4 image, got shape {image_rgb_uint8.shape}."
            )

        if src_rgb.dtype != np.uint8:
            src_rgb = np.clip(np.rint(src_rgb), 0, 255).astype(np.uint8)

        if eff_aligned:
            crop_w = int(round(self.config.face_size * self.config.crop_ratio[1]))
            crop_h = int(round(self.config.face_size * self.config.crop_ratio[0]))
            cropped = (
                src_rgb
                if src_rgb.shape[:2] == (crop_h, crop_w)
                else cv2.resize(src_rgb, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
            )
            restored = self._restore_single_face(cropped, weight=eff_weight, key=key)
            return FaceRestorationResult(
                image=restored,
                cropped_faces=[cropped],
                restored_faces=[restored],
                detections=np.zeros((0, 15), dtype=np.float32),
            )

        if detections_override is not None:
            raw_dets = np.asarray(detections_override, dtype=np.float32)
        else:
            if self.detector is None:
                raise RuntimeError(
                    "FaceRestorer has no detector attached and detections_override was not given."
                )
            raw_dets = detect_faces(
                self.detector,
                src_rgb,
                conf_threshold=self.config.det_conf_threshold,
                nms_threshold=self.config.det_nms_threshold,
                input_format="rgb",
            )

        # Filter detections by eye distance threshold
        kept_rows: list[np.ndarray] = []
        for row in raw_dets:
            eye_dist = float(np.hypot(row[5] - row[7], row[6] - row[8]))
            if (
                self.config.eye_dist_threshold is not None
                and eye_dist < self.config.eye_dist_threshold
            ):
                continue
            kept_rows.append(row)

        canvas, effective_upscale = self._prepare_background(src_rgb, background_rgb_uint8)
        if not kept_rows:
            if alpha_channel is not None and canvas.shape[2] == 3:
                up_alpha = cv2.resize(
                    alpha_channel[:, :, 0],
                    (canvas.shape[1], canvas.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )[:, :, None]
                canvas = np.concatenate([canvas, up_alpha], axis=2)
            return FaceRestorationResult(
                image=canvas,
                cropped_faces=[],
                restored_faces=[],
                detections=np.zeros((0, 15), dtype=np.float32),
            )

        dets = np.stack(kept_rows, axis=0)
        h, w = src_rgb.shape[:2]
        if self.config.only_keep_largest:
            dets = dets[_select_largest_index(dets, h, w) : _select_largest_index(dets, h, w) + 1]
        elif eff_center:
            idx = _select_center_index(dets, h, w)
            dets = dets[idx : idx + 1]

        cropped_faces: list[np.ndarray] = []
        restored_faces: list[np.ndarray] = []
        subkeys = (
            list(jax.random.split(key, dets.shape[0]))
            if key is not None
            else [None] * dets.shape[0]
        )

        for det, subkey in zip(dets, subkeys, strict=True):
            landmarks_5 = det[5:15].reshape(5, 2)
            cropped, affine = align_and_crop_face(
                src_rgb,
                landmarks_5,
                face_size=self.config.face_size,
                crop_ratio=self.config.crop_ratio,
            )
            restored = self._restore_single_face(cropped, weight=eff_weight, key=subkey)
            soft_mask = self._predict_parsing_mask(restored)
            inv_affine = invert_affine_matrix(affine, upscale_factor=effective_upscale)
            canvas = paste_face_back(
                restored,
                canvas,
                inv_affine,
                soft_mask=soft_mask,
                upscale_factor=effective_upscale,
            )
            cropped_faces.append(cropped)
            restored_faces.append(restored)

        if alpha_channel is not None and canvas.shape[2] == 3:
            up_alpha = cv2.resize(
                alpha_channel[:, :, 0],
                (canvas.shape[1], canvas.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )[:, :, None]
            canvas = np.concatenate([canvas, up_alpha], axis=2)

        return FaceRestorationResult(
            image=canvas,
            cropped_faces=cropped_faces,
            restored_faces=restored_faces,
            detections=dets,
        )

    def enhance(
        self,
        image_rgb_uint8: np.ndarray,
        background_rgb_uint8: np.ndarray | None = None,
        weight: float = 0.5,
        *,
        has_aligned: bool | None = None,
        only_center_face: bool | None = None,
        key: PRNGKey | None = None,
    ) -> np.ndarray:
        """Restore faces in ``image_rgb_uint8`` and paste them onto ``background_rgb_uint8``.

        Args:
            image_rgb_uint8: Input RGB uint8 image of shape ``(H, W, 3)``.
            background_rgb_uint8: Optional upscaled RGB uint8 background image (for example,
                the output of a Real-ESRGAN upsampler).
            weight: Face restoration blend factor in ``[0.0, 1.0]`` (default ``0.5``).
            has_aligned: Override ``config.has_aligned`` for this call.
            only_center_face: Override ``config.only_center_face`` for this call.
            key: Optional JAX ``PRNGKey`` for stochastic StyleGAN2 noise injection.

        Returns:
            Restored RGB uint8 image array.
        """
        result = self.enhance_with_details(
            image_rgb_uint8,
            background_rgb_uint8=background_rgb_uint8,
            weight=weight,
            has_aligned=has_aligned,
            only_center_face=only_center_face,
            key=key,
        )
        return result.image

    def __call__(
        self,
        image_rgb_uint8: np.ndarray,
        background_rgb_uint8: np.ndarray | None = None,
        weight: float = 0.5,
    ) -> np.ndarray:
        """Callable alias for :meth:`enhance`."""
        return self.enhance(
            image_rgb_uint8, background_rgb_uint8=background_rgb_uint8, weight=weight
        )
