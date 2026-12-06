# Real-ESRGAN-JAX

Image super-resolution and blind face restoration implementing Real-ESRGAN, BasicSR core components, GFPGAN, and facexlib natively on the JAX AI Stack.

## Architecture & Stack

- **JAX + XLA**: Pure-array computations, JIT compilation, `vmap` vectorization, NHWC tensor layout, and shape-polymorphic StableHLO export (`jax.export`).
- **Flax NNX (`flax.nnx`)**: Object-oriented neural networks (`RRDBNet`, `SRVGGNetCompact`, `UNetDiscriminatorSN`, `VGG19FeatureExtractor`, `GFPGANv1Clean`, `RetinaFace`, `ParseNet`).
- **Optax**: Composable gradient transformations, learning-rate schedules, and Stage 1 / Stage 2 adversarial training.
- **Orbax Checkpoint**: Asynchronous composite checkpointing for model parameters, EMA weights, optimizer states, and data iterators.
- **Grain**: Deterministic, checkpointable input pipelines for online 2nd-order degradation and paired datasets.
- **Qwix**: Non-intrusive post-training quantization (PTQ) and quantization-aware training (QAT).

## Package Layout

| Package | Canonical Scope |
|---|---|
| `realesrgan_jax.types` | Domain tensor type aliases (`ImageNHWC`, `ImageHWC`, `PRNGKey`), `Precision`, `ScaleFactor` |
| `realesrgan_jax.models` | `RRDBNet`, `SRVGGNetCompact`, `UNetDiscriminatorSN`, `SpectralNormConv`, `VGG19FeatureExtractor` |
| `realesrgan_jax.face` | `RetinaFace` (ResNet50 & MobileNet0.25), `ParseNet`, `StyleGAN2GeneratorClean`, `GFPGANv1Clean`, 5-point alignment, `FaceRestorer` |
| `realesrgan_jax.degradation` | Pure-JAX 2nd-order degradation, blur/sinc kernels, `filter2d`, noise, `diff_jpeg`, `usm_sharpen`, `DegradationPool` |
| `realesrgan_jax.losses` | Functional L1/MSE/Charbonnier, perceptual/style, GAN losses, and BT.601 PSNR/SSIM |
| `realesrgan_jax.data` | Grain `MapDataset` and `IterDataset` pipelines (`build_realesrgan_dataset`, `build_paired_dataset`) |
| `realesrgan_jax.training` | Typed training configs, YAML loader, EMA, SPMD `DataParallelMesh`, `TrainingCheckpointer`, `train_realesrnet`, `train_realesrgan` |
| `realesrgan_jax.inference` | `RealESRGANUpsampler` (tiling, RGBA alpha handling, `outscale`), Deep Network Interpolation (`interpolate_params`), image I/O |
| `realesrgan_jax.weights` | Pure-Python PyTorch `.pth` reader (no `torch` dependency), NCHW-to-NHWC converters, safetensors I/O, pretrained hub |
| `realesrgan_jax.quantize` | Qwix PTQ/QAT recipes (`W8A8_INT8`, `W8_INT8`, `W8A8_FP8`), polymorphic StableHLO export, latency/memory benchmarking, XProf tracing |
| `realesrgan_jax.cli` | `realesrgan-jax` command-line interface (`upscale`, `train`, `quantize`, `export`) |

## Installation

CPU backend (default):

```bash
uv sync --group dev
```

For CUDA 13, CUDA 12, or Cloud TPU accelerators:

```bash
uv sync --group dev --extra cuda13
# or: uv sync --group dev --extra cuda12
# or: uv sync --group dev --extra tpu
```

To also install CPU PyTorch/torchvision for running upstream numerical parity tests:

```bash
uv sync --group dev --group reference
```

On GPUs with limited VRAM (e.g. 6 GB), set `XLA_PYTHON_CLIENT_PREALLOCATE=false` when running inference, training, or tests.

## CLI Usage

```bash
# Upscale an image or directory (with optional tiling and GFPGAN face restoration)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run realesrgan-jax upscale \
    --input input.png --output output.png \
    --model RealESRGAN_x4plus --tile 256 --face-enhance

# Stage 1 (RealESRNet) or Stage 2 (RealESRGAN) training with Orbax checkpointing
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run realesrgan-jax train \
    --stage realesrnet --data-dir datasets/DF2K --checkpoint-dir checkpoints/stage1 --steps 1000

# Post-training quantization and benchmarking
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run realesrgan-jax quantize \
    --model realesr-general-x4v3 --recipe w8a8_int8 --height 64 --width 64 --benchmark

# Shape-polymorphic StableHLO export
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run realesrgan-jax export \
    --model realesr-general-x4v3 --output outputs/realesr_x4v3.stablehlo --polymorphic
```

## Python API Quickstart

```python
from flax import nnx

from realesrgan_jax.face import FaceRestorer, FaceRestorerConfig
from realesrgan_jax.inference import RealESRGANUpsampler, UpsamplerConfig, load_image, save_image
from realesrgan_jax.models import RRDBNet
from realesrgan_jax.weights import (
    PRETRAINED_MODELS,
    download_weights,
    load_pytorch_state_dict,
    load_rrdbnet_weights,
)

spec = PRETRAINED_MODELS["RealESRGAN_x4plus"]
model = RRDBNet(spec.config, rngs=nnx.Rngs(0))
load_rrdbnet_weights(model, load_pytorch_state_dict(download_weights("RealESRGAN_x4plus")))

face_restorer = FaceRestorer.from_pretrained("gfpgan_v1.4", config=FaceRestorerConfig(upscale=4.0))
upsampler = RealESRGANUpsampler(
    model,
    config=UpsamplerConfig(scale=spec.scale, tile_size=256),
    face_enhancer=face_restorer,
)

restored, _ = upsampler.enhance(load_image("input.png"), outscale=4.0, face_weight=0.5)
save_image(restored, "output.png")
```

## Examples

- [`examples/infer_upscale.py`](examples/infer_upscale.py): Image upscaling with optional GFPGAN face restoration.
- [`examples/train_realesrgan.py`](examples/train_realesrgan.py): Stage 1 RealESRNet and Stage 2 RealESRGAN training with Grain and Orbax checkpoint resume.
- [`examples/quantize_and_export.py`](examples/quantize_and_export.py): Qwix PTQ/QAT, shape-polymorphic StableHLO export/reload, and XProf benchmarking.

## Verification & Parity Tests

```bash
uv run ruff format --check src tests examples
uv run ruff check src tests examples
uv run pyrefly check
uv run pyright src examples
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest -m "not parity" -v
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --group reference pytest tests/parity/ -v
```
