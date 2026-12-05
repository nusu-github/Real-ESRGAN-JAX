# Real-ESRGAN-JAX

Practical image super-resolution and blind face restoration implementing Real-ESRGAN, BasicSR core components, GFPGAN, and facexlib natively on the JAX AI Stack.

## Architecture & Stack

- **JAX + XLA**: Pure-array computations, JIT compilation, `vmap` vectorization, and NHWC tensor layout for accelerator throughput.
- **Flax NNX (`flax.nnx`)**: Object-oriented neural network definitions (`RRDBNet`, `SRVGGNetCompact`, `UNetDiscriminatorSN`, `VGG19`, `GFPGANv1Clean`, `RetinaFace`, `ParseNet`).
- **Optax**: Composable gradient transformations, learning-rate schedules, and adversarial training optimization.
- **Orbax Checkpoint**: Asynchronous OCDBT checkpointing for model parameters, optimizer states, and data pipeline iterators.
- **Grain**: Deterministic, checkpointable input pipelines.
- **Qwix**: Non-intrusive post-training quantization (PTQ) and quantization-aware training (QAT).

## Package Layout

| Package | Canonical Scope |
|---|---|
| `realesrgan_jax.types` | Domain tensor type aliases, precision enums, and scale factor types |
| `realesrgan_jax.models` | Flax NNX network architectures |
| `realesrgan_jax.degradation` | Pure-JAX 2nd-order image degradation, blur kernels, noise, DiffJPEG, and USM |
| `realesrgan_jax.losses` | Functional L1, perceptual, and GAN loss functions |
| `realesrgan_jax.data` | Grain `MapDataset` and `IterDataset` training pipelines |
| `realesrgan_jax.training` | Optax training steps, EMA updates, and Orbax checkpointing |
| `realesrgan_jax.inference` | Tiled super-resolution, DNI, alpha channel handling, and face restoration |
| `realesrgan_jax.weights` | Weight conversion from PyTorch `.pth` and safetensors checkpoints into Flax NNX state |
| `realesrgan_jax.quantize` | Non-intrusive Qwix quantization recipes |

## Installation & Verification

```bash
uv sync --group dev
uv run pytest -v
uv run ruff check src tests
uv run pyright src
```
