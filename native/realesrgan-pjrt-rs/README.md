# `realesrgan-pjrt`

Native Rust inference runtime for Real-ESRGAN super-resolution using pre-compiled XLA PJRT AOT executables (`executable.pjrt` + `metadata.json`), with zero Python or JAX dependency at runtime.

## Features

- Loads an XLA PJRT plugin shared library (`xla_cuda_plugin.so`) directly via the OpenXLA PJRT C API (`pjrt_c_api.h` v0.x).
- Deserializes AOT-compiled `executable.pjrt` bundles onto the GPU in milliseconds without XLA compilation overhead.
- Supports `float16`, `bfloat16`, and `float32` bundles with safe RAII cleanup for PJRT plugins, clients, executables, buffers, and events.
- Performs reflection pre-padding, modulo border padding, and overlapping fixed-shape tiled inference matching `realesrgan_jax.inference._tiling`.
- Built-in `--benchmark <N>` mode reporting plugin load time, client init time, AOT deserialize time, per-tile latency, and output throughput (MP/s).

## Building

```bash
cd native/realesrgan-pjrt-rs
cargo build --release
```

## Exporting a PJRT Bundle

Generate an AOT bundle from the repository root using `realesrgan-jax`:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run realesrgan-jax export \
  --model realesr-general-x4v3 \
  --format pjrt \
  --height 256 \
  --width 256 \
  --precision float16 \
  --output /tmp/realesrgan_pjrt_bundles/srvgg_x4v3_fp16
```

A bundle directory contains:

- `metadata.json`: model name, scale, static tile dimensions, channels, dtype (`float16` | `float32` | `bfloat16`), input/output shapes, target platform, and executable filename.
- `executable.pjrt`: raw serialized PJRT executable bytes accepted by `PJRT_Executable_DeserializeAndLoad`.

## Usage

### Upscale an image

```bash
./target/release/realesrgan-pjrt \
  --bundle /tmp/realesrgan_pjrt_bundles/srvgg_x4v3_fp16 \
  --plugin /path/to/xla_cuda_plugin.so \
  --input ../../_references/Real-ESRGAN/inputs/0014.jpg \
  --output /tmp/out_rust.png \
  --tile-pad 10 \
  --pre-pad 10
```

### Benchmark AOT load and tile throughput

```bash
./target/release/realesrgan-pjrt \
  --bundle /tmp/realesrgan_pjrt_bundles/srvgg_x4v3_fp16 \
  --plugin /path/to/xla_cuda_plugin.so \
  --benchmark 20
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--bundle <DIR>` | required | Directory containing `metadata.json` and `executable.pjrt` |
| `--plugin <PATH>` | `$PJRT_CUDA_PLUGIN_PATH` or `.venv/.../xla_cuda_plugin.so` | Path to the PJRT plugin shared library |
| `-i, --input <PATH>` | optional | Input PNG/JPEG image to upscale |
| `-o, --output <PATH>` | required with `--input` | Output PNG/JPEG image path |
| `--tile-pad <N>` | `10` | Overlap context in input pixels around each tile |
| `--pre-pad <N>` | `10` | Reflection pre-padding in input pixels on bottom/right borders |
| `--allocator <NAME>` | `default` | PJRT GPU allocator (`default`, `bfc`, `cuda_async`, `platform`) |
| `--preallocate` | `false` | Preallocate GPU VRAM on client startup |
| `--benchmark <N>` | optional | Run 1 warmup + `N` timed tile executions and report latency/MP/s |

## CUDA Library Resolution

`xla_cuda_plugin.so` uses an `$ORIGIN`-relative `RPATH` for sibling NVIDIA CUDA 13, cuDNN 9, and NCCL 2 libraries. In addition, `PjrtPlugin::load` automatically preloads sibling `nvidia/{cu13,cudnn,nccl,nvshmem}/lib` shared libraries when `--plugin` points into a `jax_plugins/xla_cuda13/` layout.

When deploying `xla_cuda_plugin.so` outside that layout without system-installed CUDA 13 / cuDNN 9 libraries, set `LD_LIBRARY_PATH` to include the directories containing `libcudart.so.13`, `libnvrtc.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libcudnn.so.9`, and `libnccl.so.2`.

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```
