"""End-to-end Real-ESRGAN upscaling example with optional GFPGAN face restoration.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/infer_upscale.py \\
        --input input.png --output output.png --model RealESRGAN_x4plus --tile 256 --face-enhance
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from flax import nnx

from realesrgan_jax.face import FaceRestorer, FaceRestorerConfig
from realesrgan_jax.inference import (
    AlphaUpsamplerMode,
    RealESRGANUpsampler,
    UpsamplerConfig,
    load_image,
    save_image,
)
from realesrgan_jax.models import RRDBNet, RRDBNetConfig, SRVGGNetCompact
from realesrgan_jax.types import Precision
from realesrgan_jax.weights import (
    PRETRAINED_MODELS,
    download_weights,
    load_pytorch_state_dict,
    load_rrdbnet_weights,
    load_srvgg_weights,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upscale an image with Real-ESRGAN-JAX.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Path to output image.")
    parser.add_argument(
        "--model",
        choices=sorted(PRETRAINED_MODELS),
        default="RealESRGAN_x4plus",
        help="Pretrained Real-ESRGAN model name.",
    )
    parser.add_argument("--outscale", type=float, default=None, help="Target scale factor.")
    parser.add_argument("--tile", type=int, default=0, help="Tile size (0 disables tiling).")
    parser.add_argument(
        "--precision", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument(
        "--face-enhance", action="store_true", help="Enable GFPGAN face restoration."
    )
    parser.add_argument("--face-weight", type=float, default=0.5, help="GFPGAN blend weight.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    precision = Precision(args.precision)
    spec = PRETRAINED_MODELS[args.model]
    cfg = replace(spec.config, dtype=precision)

    rngs = nnx.Rngs(0)
    ckpt_path = download_weights(args.model)
    state_dict = load_pytorch_state_dict(ckpt_path)

    model: RRDBNet | SRVGGNetCompact
    if isinstance(cfg, RRDBNetConfig):
        rrdb = RRDBNet(cfg, rngs=rngs)
        load_rrdbnet_weights(rrdb, state_dict)
        model = rrdb
    else:
        srvgg = SRVGGNetCompact(cfg, rngs=rngs)
        load_srvgg_weights(srvgg, state_dict)
        model = srvgg

    outscale = float(args.outscale) if args.outscale is not None else float(spec.scale)
    face_enhancer = (
        FaceRestorer.from_pretrained(
            config=FaceRestorerConfig(upscale=outscale, precision=precision)
        )
        if args.face_enhance
        else None
    )

    upsampler = RealESRGANUpsampler(
        model,
        config=UpsamplerConfig(
            scale=spec.scale,
            tile_size=args.tile,
            alpha_upsampler=AlphaUpsamplerMode.REALESRGAN,
            precision=precision,
        ),
        face_enhancer=face_enhancer,
    )

    image = load_image(args.input)
    restored, mode = upsampler.enhance(image, outscale=outscale, face_weight=args.face_weight)
    save_image(restored, args.output)
    print(f"Restored {args.input} ({mode.value}) -> {args.output} ({restored.shape})")


if __name__ == "__main__":
    main()
