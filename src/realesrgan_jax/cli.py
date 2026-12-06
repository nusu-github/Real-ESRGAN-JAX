"""Command-line interface for Real-ESRGAN-JAX inference, training, quantization, and export.

Canonical import path: ``realesrgan_jax.cli``.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax
from flax import nnx

from realesrgan_jax.inference import (
    AlphaUpsamplerMode,
    RealESRGANUpsampler,
    UpsamplerConfig,
    interpolate_params,
    load_image,
    save_image,
)
from realesrgan_jax.models import (
    RRDBNet,
    RRDBNetConfig,
    SRVGGConfig,
    SRVGGNetCompact,
    VGG19FeatureExtractor,
)
from realesrgan_jax.quantize import (
    W8_INT8,
    W8A8_FP8,
    W8A8_INT8,
    QuantRecipe,
    benchmark_sr_model,
    enable_compilation_cache,
    export_pjrt_bundle,
    export_sr_model,
    quantize_sr_model,
    quantized_param_dtypes,
    save_exported,
    trace_to,
)
from realesrgan_jax.types import Precision, ScaleFactor
from realesrgan_jax.weights import (
    PRETRAINED_MODELS,
    download_weights,
    load_nnx_safetensors,
    load_pytorch_state_dict,
    load_rrdbnet_weights,
    load_srvgg_weights,
    load_vgg19_weights,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

_RECIPE_MAP: dict[str, QuantRecipe] = {
    "w8a8_int8": W8A8_INT8,
    "w8_int8": W8_INT8,
    "w8a8_fp8": W8A8_FP8,
}


_DISABLE_CACHE_ENV = "REALESRGAN_JAX_DISABLE_CACHE"


def _should_enable_compilation_cache(no_cache: bool) -> bool:
    if no_cache:
        return False
    raw = os.environ.get(_DISABLE_CACHE_ENV, "").strip().lower()
    return raw not in ("1", "true", "yes")


def _add_no_cache_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "Disable the persistent XLA compilation cache "
            f"(also controlled via {_DISABLE_CACHE_ENV}=1)."
        ),
    )


def _add_model_args(
    parser: argparse.ArgumentParser,
    *,
    default_precision: str | None = "float32",
) -> None:
    """Attach shared SR model selection and local-checkpoint architecture flags."""
    parser.add_argument(
        "--model",
        type=str,
        default="RealESRGAN_x4plus",
        help=(
            "Pretrained model name from PRETRAINED_MODELS or path to a local "
            ".pth / .safetensors checkpoint."
        ),
    )
    parser.add_argument(
        "--arch",
        choices=("rrdb", "srvgg"),
        default="rrdb",
        help="Architecture used when --model points to a local checkpoint (default: rrdb).",
    )
    parser.add_argument(
        "--scale",
        type=int,
        choices=(1, 2, 4),
        default=None,
        help="Native model scale factor (inferred from registry or 4 for local checkpoints).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=("float32", "float16", "bfloat16"),
        default=default_precision,
        help=(
            "Compute floating-point precision "
            f"(default: {default_precision or 'format-dependent'})."
        ),
    )
    parser.add_argument(
        "--num-feat",
        type=int,
        default=64,
        help="Feature channel count for local checkpoints (default: 64).",
    )
    parser.add_argument(
        "--num-block",
        type=int,
        default=23,
        help="Number of RRDB blocks for local RRDB checkpoints (default: 23).",
    )
    parser.add_argument(
        "--num-conv",
        type=int,
        default=16,
        help="Number of body convolutions for local SRVGG checkpoints (default: 16).",
    )
    parser.add_argument(
        "--num-grow-ch",
        type=int,
        default=32,
        help="Growth channels per RRDB dense block for local checkpoints (default: 32).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for caching downloaded pretrained checkpoints.",
    )


def _load_weights_into_model(
    model: RRDBNet | SRVGGNetCompact,
    ckpt_path: Path,
) -> None:
    if ckpt_path.suffix == ".safetensors":
        load_nnx_safetensors(model, ckpt_path, strict=True)
        return
    state_dict = load_pytorch_state_dict(ckpt_path)
    if isinstance(model, RRDBNet):
        load_rrdbnet_weights(model, state_dict)
    else:
        load_srvgg_weights(model, state_dict)


def _instantiate_sr_model(
    args: argparse.Namespace,
    *,
    dni_weight: float | None = None,
) -> tuple[RRDBNet | SRVGGNetCompact, ScaleFactor]:
    """Build and load an SR model from either ``PRETRAINED_MODELS`` or a local file."""
    precision = Precision(args.precision)
    model_arg: str = args.model
    rngs = nnx.Rngs(0)

    if model_arg in PRETRAINED_MODELS:
        spec = PRETRAINED_MODELS[model_arg]
        cfg = replace(spec.config, dtype=precision)
        model: RRDBNet | SRVGGNetCompact = (
            RRDBNet(cfg, rngs=rngs)
            if isinstance(cfg, RRDBNetConfig)
            else SRVGGNetCompact(cfg, rngs=rngs)
        )
        ckpt_path = download_weights(model_arg, cache_dir=args.cache_dir)
        _load_weights_into_model(model, ckpt_path)

        if dni_weight is not None:
            if spec.dni_pair is None:
                raise ValueError(f"Model {model_arg!r} does not define a DNI companion checkpoint.")
            if not (0.0 <= dni_weight <= 1.0):
                raise ValueError(f"--dni-weight must be in [0.0, 1.0], got {dni_weight}.")
            pair_model: RRDBNet | SRVGGNetCompact = (
                RRDBNet(cfg, rngs=nnx.Rngs(0))
                if isinstance(cfg, RRDBNetConfig)
                else SRVGGNetCompact(cfg, rngs=nnx.Rngs(0))
            )
            pair_path = download_weights(spec.dni_pair, cache_dir=args.cache_dir)
            _load_weights_into_model(pair_model, pair_path)
            blended = interpolate_params(
                nnx.state(model, nnx.Param),
                nnx.state(pair_model, nnx.Param),
                dni_weight,
            )
            nnx.update(model, blended)

        return model, spec.scale

    ckpt_path = Path(model_arg)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Model {model_arg!r} is neither a registered pretrained name "
            f"({sorted(PRETRAINED_MODELS)}) nor an existing checkpoint file."
        )
    if dni_weight is not None:
        raise ValueError("--dni-weight is only supported with registered DNI pretrained models.")

    scale = cast("ScaleFactor", args.scale if args.scale is not None else 4)
    if args.arch == "rrdb":
        rrdb_cfg = RRDBNetConfig(
            scale=scale,
            num_feat=args.num_feat,
            num_block=args.num_block,
            num_grow_ch=args.num_grow_ch,
            dtype=precision,
        )
        local_model: RRDBNet | SRVGGNetCompact = RRDBNet(rrdb_cfg, rngs=rngs)
    else:
        srvgg_cfg = SRVGGConfig(
            upscale=scale,
            num_feat=args.num_feat,
            num_conv=args.num_conv,
            dtype=precision,
        )
        local_model = SRVGGNetCompact(srvgg_cfg, rngs=rngs)

    _load_weights_into_model(local_model, ckpt_path)
    return local_model, scale


def _collect_input_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(f"No supported image files found in {input_path}.")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _cmd_upscale(args: argparse.Namespace) -> int:
    model, native_scale = _instantiate_sr_model(args, dni_weight=args.dni_weight)
    precision = Precision(args.precision)
    outscale = float(args.outscale) if args.outscale is not None else float(native_scale)

    face_enhancer = None
    if args.face_enhance:
        from realesrgan_jax.face import FaceRestorer, FaceRestorerConfig

        face_enhancer = FaceRestorer.from_pretrained(
            config=FaceRestorerConfig(upscale=outscale, precision=precision),
            cache_dir=args.cache_dir,
        )

    upsampler = RealESRGANUpsampler(
        model,
        config=UpsamplerConfig(
            scale=native_scale,
            tile_size=args.tile,
            tile_pad=args.tile_pad,
            tile_batch_size=args.tile_batch_size,
            pre_pad=args.pre_pad,
            alpha_upsampler=AlphaUpsamplerMode(args.alpha_upsampler),
            precision=precision,
        ),
        face_enhancer=face_enhancer,
    )

    input_path = Path(args.input)
    output_path = Path(args.output)
    inputs = _collect_input_images(input_path)

    if len(inputs) == 1 and not output_path.is_dir() and output_path.suffix:
        img = load_image(inputs[0])
        restored, _ = upsampler.enhance(img, outscale=outscale, face_weight=args.face_weight)
        save_image(restored, output_path)
        print(f"Saved upscaled image: {output_path} ({restored.shape[1]}x{restored.shape[0]})")
        return 0

    output_path.mkdir(parents=True, exist_ok=True)
    for src in inputs:
        img = load_image(src)
        restored, _ = upsampler.enhance(img, outscale=outscale, face_weight=args.face_weight)
        dst = output_path / src.name
        save_image(restored, dst)
        print(f"Saved upscaled image: {dst} ({restored.shape[1]}x{restored.shape[0]})")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from realesrgan_jax.data import DatasetConfig, build_realesrgan_dataset
    from realesrgan_jax.training import (
        CheckpointConfig,
        RealESRGANState,
        RealESRGANTrainConfig,
        RealESRNetState,
        RealESRNetTrainConfig,
        TrainingCheckpointer,
        build_generator,
        create_data_parallel_sharding,
        load_train_config,
        train_realesrgan,
        train_realesrnet,
    )

    if args.config is not None:
        config = load_train_config(args.config, checkpoint_dir=args.checkpoint_dir)
    elif args.stage == "realesrnet":
        config = RealESRNetTrainConfig(
            total_iter=args.steps if args.steps is not None else 1000,
        )
    else:
        config = RealESRGANTrainConfig(
            total_iter=args.steps if args.steps is not None else 1000,
        )

    if args.data_dir is None:
        raise ValueError("--data-dir is required to build the training dataset pipeline.")

    ds_cfg = DatasetConfig(
        gt_root=args.data_dir,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        seed=config.seed,
        worker_count=args.num_workers,
    )
    data_iter = iter(build_realesrgan_dataset(ds_cfg))

    use_dp = jax.device_count() > 1 if args.data_parallel is None else args.data_parallel
    mesh = create_data_parallel_sharding() if use_dp else None

    rngs = nnx.Rngs(config.seed)
    net_g: RRDBNet | SRVGGNetCompact | None = None
    if args.pretrained_g is not None:
        net_g = build_generator(config.net_g, rngs=rngs)
        _load_weights_into_model(net_g, args.pretrained_g)

    ckpt_dir = args.checkpoint_dir
    with contextlib.ExitStack() as stack:
        checkpointer: TrainingCheckpointer | None = None
        resume = False
        if ckpt_dir is not None:
            default_interval = (
                config.checkpoint.save_interval_steps if config.checkpoint is not None else 100
            )
            save_every = max(1, min(default_interval, args.steps or 100))
            ckpt_cfg = CheckpointConfig(directory=ckpt_dir, save_interval_steps=save_every)
            checkpointer = stack.enter_context(TrainingCheckpointer(ckpt_cfg))
            resume = args.resume

        if isinstance(config, RealESRNetTrainConfig):
            net_state = (
                RealESRNetState.create(config, rngs=rngs, net_g=net_g)
                if net_g is not None
                else None
            )
            result = train_realesrnet(
                config,
                data_iter,
                state=net_state,
                checkpointer=checkpointer,
                mesh=mesh,
                max_steps=args.steps,
                resume=resume,
                trace_dir=args.trace_dir,
            )
        else:
            vgg: VGG19FeatureExtractor | None = None
            if args.vgg_weights is not None:
                vgg = VGG19FeatureExtractor(config.perceptual.vgg_config(), rngs=rngs)
                if args.vgg_weights.suffix == ".safetensors":
                    load_nnx_safetensors(vgg, args.vgg_weights, strict=True)
                else:
                    load_vgg19_weights(vgg, load_pytorch_state_dict(args.vgg_weights))
            else:
                logging.getLogger("realesrgan_jax.cli").warning(
                    "Stage 2 training started without --vgg-weights; "
                    "VGG19 perceptual extractor is randomly initialized."
                )
            gan_state = (
                RealESRGANState.create(config, rngs=rngs, net_g=net_g, vgg=vgg)
                if (net_g is not None or vgg is not None)
                else None
            )
            result = train_realesrgan(
                config,
                data_iter,
                state=gan_state,
                checkpointer=checkpointer,
                mesh=mesh,
                max_steps=args.steps,
                resume=resume,
                trace_dir=args.trace_dir,
            )

    print(f"Training completed at step {result.state.step} ({len(result.history)} logged steps).")
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    model, _ = _instantiate_sr_model(args)
    recipe = _RECIPE_MAP[args.recipe]
    dtype = Precision(args.precision).to_dtype()
    sample = jax.random.uniform(
        jax.random.key(0),
        (args.batch_size, args.height, args.width, 3),
        dtype=dtype,
    )

    qmodel = quantize_sr_model(model, recipe, sample)
    out = nnx.jit(lambda m, a: m(a))(qmodel, sample)
    out.block_until_ready()
    dtypes = sorted(quantized_param_dtypes(qmodel))
    print(
        f"Quantized model with recipe={recipe.scheme.value}: "
        f"output_shape={tuple(out.shape)}, state_dtypes={dtypes}"
    )

    if args.output is not None:
        exported = export_sr_model(
            qmodel,
            batch_size=args.batch_size,
            height=args.height,
            width=args.width,
            dtype=dtype,
        )
        saved = save_exported(exported, args.output)
        print(f"Saved quantized StableHLO export: {saved}")

    if args.benchmark:
        input_shape = (args.batch_size, args.height, args.width, 3)
        fp_res = benchmark_sr_model(model, input_shape, warmup=2, iterations=5, dtype=dtype)
        if args.trace_dir is not None:
            with trace_to(args.trace_dir):
                q_res = benchmark_sr_model(qmodel, input_shape, warmup=2, iterations=5, dtype=dtype)
        else:
            q_res = benchmark_sr_model(qmodel, input_shape, warmup=2, iterations=5, dtype=dtype)
        print(
            f"FP median: {fp_res.median_latency_seconds * 1e3:.2f} ms "
            f"({fp_res.output_megapixels_per_second:.2f} MP/s) | "
            f"Quantized median: {q_res.median_latency_seconds * 1e3:.2f} ms "
            f"({q_res.output_megapixels_per_second:.2f} MP/s)"
        )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    if args.format == "pjrt":
        if args.polymorphic:
            raise ValueError("--polymorphic is only supported with --format stablehlo.")
        if args.batch_size != 1:
            raise ValueError(f"--batch-size must be 1 for --format pjrt, got {args.batch_size}.")
        precision_str = args.precision if args.precision is not None else "float16"
        height = args.height if args.height is not None else 256
        width = args.width if args.width is not None else 256
        args.precision = precision_str
        model, _ = _instantiate_sr_model(args)
        dtype = Precision(precision_str).to_dtype()
        model_name = args.model if args.model in PRETRAINED_MODELS else Path(args.model).stem
        meta = export_pjrt_bundle(
            model,
            args.output,
            tile_height=height,
            tile_width=width,
            dtype=dtype,
            model_name=model_name,
        )
        print(
            f"Exported PJRT bundle to {args.output} "
            f"(in={meta.input_shape}, out={meta.output_shape}, dtype={meta.dtype}, "
            f"platform={meta.platform})"
        )
        return 0

    args.precision = args.precision if args.precision is not None else "float32"
    height = args.height if args.height is not None else 64
    width = args.width if args.width is not None else 64
    model, _ = _instantiate_sr_model(args)
    dtype = Precision(args.precision).to_dtype()
    if args.polymorphic:
        exported = export_sr_model(
            model,
            batch_size=None,
            height=None,
            width=None,
            dtype=dtype,
            platforms=tuple(args.platforms),
        )
    else:
        exported = export_sr_model(
            model,
            batch_size=args.batch_size,
            height=height,
            width=width,
            dtype=dtype,
            platforms=tuple(args.platforms),
        )

    saved = save_exported(exported, args.output)
    print(
        f"Exported StableHLO to {saved} "
        f"(in={exported.in_avals[0].shape}, out={exported.out_avals[0].shape})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``realesrgan-jax`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="realesrgan-jax",
        description="Real-ESRGAN, GFPGAN, and Qwix quantization CLI on the JAX AI Stack.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help=(
            "Disable the persistent XLA compilation cache "
            f"(also controlled via {_DISABLE_CACHE_ENV}=1)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. upscale
    p_up = subparsers.add_parser("upscale", help="Upscale a single image or directory of images.")
    _add_no_cache_arg(p_up)
    p_up.add_argument("--input", "-i", type=Path, required=True, help="Input image or folder.")
    p_up.add_argument("--output", "-o", type=Path, required=True, help="Output image or folder.")
    _add_model_args(p_up)
    p_up.add_argument("--outscale", type=float, default=None, help="Final output scale factor.")
    p_up.add_argument("--tile", type=int, default=0, help="Tile size (0 disables tiling).")
    p_up.add_argument("--tile-pad", type=int, default=10, help="Tile overlap padding in pixels.")
    p_up.add_argument(
        "--tile-batch-size",
        type=int,
        default=1,
        help="Number of spatial tiles batched per device call when tiling (default: 1).",
    )
    p_up.add_argument("--pre-pad", type=int, default=10, help="Border pre-padding in pixels.")
    p_up.add_argument(
        "--dni-weight",
        type=float,
        default=None,
        help="Deep Network Interpolation weight in [0, 1] for paired general models.",
    )
    p_up.add_argument(
        "--face-enhance",
        action="store_true",
        help="Enhance detected faces with GFPGAN and paste back onto the upscaled image.",
    )
    p_up.add_argument(
        "--face-weight",
        type=float,
        default=0.5,
        help="GFPGAN restoration blend weight in [0, 1] (default: 0.5).",
    )
    p_up.add_argument(
        "--alpha-upsampler",
        choices=("realesrgan", "bicubic"),
        default="realesrgan",
        help="Alpha channel upscaling strategy for RGBA images (default: realesrgan).",
    )
    p_up.set_defaults(handler=_cmd_upscale)

    # 2. train
    p_tr = subparsers.add_parser("train", help="Run Stage 1 RealESRNet or Stage 2 RealESRGAN.")
    _add_no_cache_arg(p_tr)
    p_tr.add_argument(
        "--stage",
        choices=("realesrnet", "realesrgan"),
        default="realesrnet",
        help="Training stage when --config is omitted (default: realesrnet).",
    )
    p_tr.add_argument("--config", type=Path, default=None, help="Optional YAML training config.")
    p_tr.add_argument("--data-dir", type=Path, required=True, help="Ground-truth image folder.")
    p_tr.add_argument("--checkpoint-dir", type=Path, default=None, help="Orbax checkpoint folder.")
    p_tr.add_argument("--steps", type=int, default=None, help="Maximum training iterations.")
    p_tr.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    p_tr.add_argument("--crop-size", type=int, default=256, help="GT crop patch size.")
    p_tr.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from latest checkpoint in --checkpoint-dir if present (default: True).",
    )
    p_tr.add_argument(
        "--pretrained-g",
        type=Path,
        default=None,
        help="Optional .pth or .safetensors checkpoint to initialize the generator.",
    )
    p_tr.add_argument(
        "--vgg-weights",
        type=Path,
        default=None,
        help="Optional VGG19 .pth or .safetensors checkpoint for Stage 2 perceptual loss.",
    )
    p_tr.add_argument(
        "--data-parallel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Replicate model state and shard batches across all devices "
            "(default: auto when >1 device)."
        ),
    )
    p_tr.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="Optional XProf trace output directory during training.",
    )
    p_tr.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of Grain multiprocessing data-loading workers (default: 0).",
    )
    p_tr.set_defaults(handler=_cmd_train)

    # 3. quantize
    p_q = subparsers.add_parser("quantize", help="Apply Qwix PTQ and optionally benchmark.")
    _add_no_cache_arg(p_q)
    _add_model_args(p_q)
    p_q.add_argument(
        "--recipe",
        choices=tuple(_RECIPE_MAP),
        default="w8a8_int8",
        help="Quantization recipe preset (default: w8a8_int8).",
    )
    p_q.add_argument("--batch-size", type=int, default=1, help="Calibration/benchmark batch size.")
    p_q.add_argument("--height", type=int, default=64, help="Sample input height.")
    p_q.add_argument("--width", type=int, default=64, help="Sample input width.")
    p_q.add_argument("--benchmark", action="store_true", help="Run FP vs quantized benchmark.")
    p_q.add_argument("--trace-dir", type=Path, default=None, help="Optional XProf trace output.")
    p_q.add_argument("--output", "-o", type=Path, default=None, help="Optional StableHLO output.")
    p_q.set_defaults(handler=_cmd_quantize)

    # 4. export
    p_ex = subparsers.add_parser(
        "export",
        help="Serialize an SR model to StableHLO or a PJRT AOT bundle.",
    )
    _add_no_cache_arg(p_ex)
    _add_model_args(p_ex, default_precision=None)
    p_ex.add_argument(
        "--format",
        choices=("stablehlo", "pjrt"),
        default="stablehlo",
        help="Export format: stablehlo file or pjrt AOT bundle directory (default: stablehlo).",
    )
    p_ex.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output .stablehlo file path or PJRT bundle directory.",
    )
    p_ex.add_argument("--batch-size", type=int, default=1, help="Fixed batch size.")
    p_ex.add_argument(
        "--height",
        type=int,
        default=None,
        help="Fixed input height (default: 64 for stablehlo, 256 for pjrt).",
    )
    p_ex.add_argument(
        "--width",
        type=int,
        default=None,
        help="Fixed input width (default: 64 for stablehlo, 256 for pjrt).",
    )
    p_ex.add_argument(
        "--polymorphic",
        action="store_true",
        help="Export with symbolic batch, height, and width dimensions (stablehlo only).",
    )
    p_ex.add_argument(
        "--platforms",
        nargs="+",
        choices=("cpu", "cuda", "rocm", "tpu"),
        default=["cpu", "cuda"],
        help="Target lowering platforms for StableHLO export (default: cpu cuda).",
    )
    p_ex.set_defaults(handler=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if _should_enable_compilation_cache(bool(getattr(args, "no_cache", False))):
        enable_compilation_cache()
    handler = args.handler
    return int(handler(args))


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
