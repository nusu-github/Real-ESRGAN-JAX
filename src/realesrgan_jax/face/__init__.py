"""Face detection, semantic parsing, alignment, and GFPGAN restoration on the JAX AI Stack.

Canonical import path: ``realesrgan_jax.face``.
"""

from realesrgan_jax.face._align import (
    FFHQ_512_TEMPLATE,
    align_and_crop_face,
    apply_affine_points,
    build_parsing_mask,
    build_square_soft_mask,
    estimate_similarity_transform,
    get_face_template,
    invert_affine_matrix,
    paste_face_back,
)
from realesrgan_jax.face._gfpgan import GFPGANConfig, GFPGANv1Clean, StyleGAN2GeneratorCSFT
from realesrgan_jax.face._parsenet import ParseNet, ParseNetConfig
from realesrgan_jax.face._restorer import (
    FaceRestorationResult,
    FaceRestorer,
    FaceRestorerConfig,
)
from realesrgan_jax.face._retinaface import (
    PriorBox,
    RetinaFace,
    RetinaFaceConfig,
    decode_boxes,
    decode_landmarks,
    detect_faces,
    nms_boxes,
)
from realesrgan_jax.face._stylegan2 import (
    ConstantInput,
    EqualLinear,
    ModulatedConv2d,
    NormStyleCode,
    StyledConv,
    StyleGAN2GeneratorClean,
    ToRGB,
)
from realesrgan_jax.face._weights import (
    PRETRAINED_FACE_MODELS,
    download_face_weights,
    load_gfpgan_weights,
    load_parsenet_weights,
    load_pytorch_state_dict,
    load_retinaface_weights,
)

__all__ = [
    "ConstantInput",
    "EqualLinear",
    "FFHQ_512_TEMPLATE",
    "FaceRestorationResult",
    "FaceRestorer",
    "FaceRestorerConfig",
    "GFPGANConfig",
    "GFPGANv1Clean",
    "ModulatedConv2d",
    "NormStyleCode",
    "PRETRAINED_FACE_MODELS",
    "ParseNet",
    "ParseNetConfig",
    "PriorBox",
    "RetinaFace",
    "RetinaFaceConfig",
    "StyleGAN2GeneratorCSFT",
    "StyleGAN2GeneratorClean",
    "StyledConv",
    "ToRGB",
    "align_and_crop_face",
    "apply_affine_points",
    "build_parsing_mask",
    "build_square_soft_mask",
    "decode_boxes",
    "decode_landmarks",
    "detect_faces",
    "download_face_weights",
    "estimate_similarity_transform",
    "get_face_template",
    "invert_affine_matrix",
    "load_gfpgan_weights",
    "load_parsenet_weights",
    "load_pytorch_state_dict",
    "load_retinaface_weights",
    "nms_boxes",
    "paste_face_back",
]
