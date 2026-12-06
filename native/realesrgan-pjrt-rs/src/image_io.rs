//! Image loading, saving, and float dtype byte conversion utilities.

use std::fs;
use std::path::Path;

use half::slice::HalfFloatSliceExt;
use half::{bf16, f16};
use image::RgbImage;
use thiserror::Error;

use crate::bundle::Dtype;
use crate::tiling::ImageF32;

/// Errors returned by image I/O or tensor byte conversion.
#[derive(Debug, Error)]
pub enum ImageIoError {
    /// Failed to decode or encode an image file.
    #[error("image I/O error for `{path}`: {source}")]
    Image {
        /// Path of the image file.
        path: String,
        /// Underlying `image` crate error.
        source: image::ImageError,
    },

    /// Failed to create parent directories for an output image.
    #[error("failed to create output directory `{path}`: {source}")]
    Io {
        /// Directory path.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },

    /// Output image was not 3-channel RGB or did not fit `RgbImage`.
    #[error("invalid RGB image dimensions {height}x{width}x{channels}")]
    InvalidRgbImage {
        height: usize,
        width: usize,
        channels: usize,
    },

    /// Byte buffer length was not a multiple of the element byte size.
    #[error("byte buffer length {len} is not a multiple of {elem_size} bytes for {dtype}")]
    UnalignedByteBuffer {
        dtype: Dtype,
        elem_size: usize,
        len: usize,
    },

    /// Caller-supplied destination buffer length did not match the expected size.
    #[error("destination buffer length mismatch: expected {expected}, got {actual}")]
    BufferLengthMismatch {
        /// Expected destination slice length.
        expected: usize,
        /// Actual destination slice length provided.
        actual: usize,
    },
}

/// Loads a PNG or JPEG image as an RGB `f32` tensor normalized to `[0.0, 1.0]`.
///
/// # Errors
///
/// Returns [`ImageIoError::Image`] if the file cannot be opened or decoded.
pub fn load_rgb_f32(path: impl AsRef<Path>) -> Result<ImageF32, ImageIoError> {
    let path = path.as_ref();
    let rgb = image::open(path)
        .map_err(|source| ImageIoError::Image {
            path: path.display().to_string(),
            source,
        })?
        .to_rgb8();

    let width = rgb.width() as usize;
    let height = rgb.height() as usize;
    let data: Vec<f32> = rgb
        .into_raw()
        .into_iter()
        .map(|v| f32::from(v) / 255.0)
        .collect();

    Ok(ImageF32 {
        height,
        width,
        channels: 3,
        data,
    })
}

/// Clamps an RGB `f32` image to `[0.0, 1.0]`, rounds to `u8`, and saves to disk.
///
/// # Errors
///
/// Returns [`ImageIoError`] if the image is not 3-channel RGB, parent directories
/// cannot be created, or encoding fails.
pub fn save_rgb_f32(img: &ImageF32, path: impl AsRef<Path>) -> Result<(), ImageIoError> {
    if img.channels != 3 || img.data.len() != img.height * img.width * 3 {
        return Err(ImageIoError::InvalidRgbImage {
            height: img.height,
            width: img.width,
            channels: img.channels,
        });
    }
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| ImageIoError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }

    let width = u32::try_from(img.width).map_err(|_| ImageIoError::InvalidRgbImage {
        height: img.height,
        width: img.width,
        channels: img.channels,
    })?;
    let height = u32::try_from(img.height).map_err(|_| ImageIoError::InvalidRgbImage {
        height: img.height,
        width: img.width,
        channels: img.channels,
    })?;

    let raw: Vec<u8> = img
        .data
        .iter()
        .map(|&v| {
            let clamped = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
            (clamped * 255.0).round() as u8
        })
        .collect();

    let rgb = RgbImage::from_raw(width, height, raw).ok_or(ImageIoError::InvalidRgbImage {
        height: img.height,
        width: img.width,
        channels: img.channels,
    })?;

    rgb.save(path).map_err(|source| ImageIoError::Image {
        path: path.display().to_string(),
        source,
    })
}

const SIMD_CHUNK: usize = 1024;

/// Converts normalized `f32` values into native-endian bytes for `dtype`,
/// writing directly into the caller-supplied `dst` buffer without allocating.
///
/// # Errors
///
/// Returns [`ImageIoError::BufferLengthMismatch`] if `dst.len() != src.len() * dtype.byte_size()`.
pub fn f32_to_dtype_bytes_into(
    src: &[f32],
    dtype: Dtype,
    dst: &mut [u8],
) -> Result<(), ImageIoError> {
    let expected = src.len() * dtype.byte_size();
    if dst.len() != expected {
        return Err(ImageIoError::BufferLengthMismatch {
            expected,
            actual: dst.len(),
        });
    }
    match dtype {
        Dtype::Float16 => {
            let mut tmp = [f16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK).zip(dst.chunks_mut(SIMD_CHUNK * 2))
            {
                let halfs = &mut tmp[..src_chunk.len()];
                halfs.convert_from_f32_slice(src_chunk);
                for (&h, out) in halfs.iter().zip(dst_chunk.chunks_exact_mut(2)) {
                    out.copy_from_slice(&h.to_ne_bytes());
                }
            }
        }
        Dtype::BFloat16 => {
            let mut tmp = [bf16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK).zip(dst.chunks_mut(SIMD_CHUNK * 2))
            {
                let halfs = &mut tmp[..src_chunk.len()];
                halfs.convert_from_f32_slice(src_chunk);
                for (&h, out) in halfs.iter().zip(dst_chunk.chunks_exact_mut(2)) {
                    out.copy_from_slice(&h.to_ne_bytes());
                }
            }
        }
        Dtype::Float32 => {
            for (&v, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
                chunk.copy_from_slice(&v.to_ne_bytes());
            }
        }
    }
    Ok(())
}

/// Converts normalized `f32` values into native-endian bytes for `dtype`.
#[must_use]
pub fn f32_to_dtype_bytes(src: &[f32], dtype: Dtype) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * dtype.byte_size()];
    let _ = f32_to_dtype_bytes_into(src, dtype, &mut out);
    out
}

/// Converts native-endian bytes of `dtype` back into `f32` values,
/// writing directly into the caller-supplied `dst` buffer without allocating.
///
/// # Errors
///
/// Returns [`ImageIoError::UnalignedByteBuffer`] if `src.len()` is not divisible by
/// `dtype.byte_size()`, or [`ImageIoError::BufferLengthMismatch`] if `dst.len()` does not
/// match `src.len() / dtype.byte_size()`.
pub fn dtype_bytes_to_f32_into(
    src: &[u8],
    dtype: Dtype,
    dst: &mut [f32],
) -> Result<(), ImageIoError> {
    let elem_size = dtype.byte_size();
    if src.len() % elem_size != 0 {
        return Err(ImageIoError::UnalignedByteBuffer {
            dtype,
            elem_size,
            len: src.len(),
        });
    }
    let expected = src.len() / elem_size;
    if dst.len() != expected {
        return Err(ImageIoError::BufferLengthMismatch {
            expected,
            actual: dst.len(),
        });
    }

    match dtype {
        Dtype::Float16 => {
            let mut tmp = [f16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK * 2).zip(dst.chunks_mut(SIMD_CHUNK))
            {
                let halfs = &mut tmp[..dst_chunk.len()];
                for (bytes, h) in src_chunk.chunks_exact(2).zip(halfs.iter_mut()) {
                    *h = f16::from_ne_bytes([bytes[0], bytes[1]]);
                }
                halfs.convert_to_f32_slice(dst_chunk);
            }
        }
        Dtype::BFloat16 => {
            let mut tmp = [bf16::ZERO; SIMD_CHUNK];
            for (src_chunk, dst_chunk) in src.chunks(SIMD_CHUNK * 2).zip(dst.chunks_mut(SIMD_CHUNK))
            {
                let halfs = &mut tmp[..dst_chunk.len()];
                for (bytes, h) in src_chunk.chunks_exact(2).zip(halfs.iter_mut()) {
                    *h = bf16::from_ne_bytes([bytes[0], bytes[1]]);
                }
                halfs.convert_to_f32_slice(dst_chunk);
            }
        }
        Dtype::Float32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
    }
    Ok(())
}

/// Converts native-endian bytes of `dtype` back into `f32` values.
///
/// # Errors
///
/// Returns [`ImageIoError::UnalignedByteBuffer`] if `src.len()` is not divisible by
/// `dtype.byte_size()`.
pub fn dtype_bytes_to_f32(src: &[u8], dtype: Dtype) -> Result<Vec<f32>, ImageIoError> {
    let elem_size = dtype.byte_size();
    if src.len() % elem_size != 0 {
        return Err(ImageIoError::UnalignedByteBuffer {
            dtype,
            elem_size,
            len: src.len(),
        });
    }
    let mut out = vec![0.0_f32; src.len() / elem_size];
    dtype_bytes_to_f32_into(src, dtype, &mut out)?;
    Ok(out)
}
