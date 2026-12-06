//! Python-free native Rust inference runtime for Real-ESRGAN XLA PJRT AOT bundles.
//!
//! This crate loads an XLA PJRT plugin shared library (such as `xla_cuda_plugin.so`),
//! deserializes a pre-compiled `executable.pjrt` bundle directly onto the GPU, and
//! runs tiled super-resolution without a Python interpreter or JAX runtime.

pub mod bundle;
mod ffi;
pub mod image_io;
pub mod pjrt;
pub mod tiling;
