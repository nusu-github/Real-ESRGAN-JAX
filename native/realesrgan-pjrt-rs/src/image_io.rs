//! Image loading, saving, and float dtype byte conversion utilities.

use std::fs;
use std::path::Path;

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

/// Converts normalized `f32` values into native-endian bytes for `dtype`.
#[must_use]
pub fn f32_to_dtype_bytes(src: &[f32], dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::Float16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&f16::from_f32(v).to_ne_bytes());
            }
            out
        }
        Dtype::BFloat16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&bf16::from_f32(v).to_ne_bytes());
            }
            out
        }
        Dtype::Float32 => {
            let mut out = Vec::with_capacity(src.len() * 4);
            for &v in src {
                out.extend_from_slice(&v.to_ne_bytes());
            }
            out
        }
    }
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

    match dtype {
        Dtype::Float16 => Ok(src
            .chunks_exact(2)
            .map(|c| f16::from_ne_bytes([c[0], c[1]]).to_f32())
            .collect()),
        Dtype::BFloat16 => Ok(src
            .chunks_exact(2)
            .map(|c| bf16::from_ne_bytes([c[0], c[1]]).to_f32())
            .collect()),
        Dtype::Float32 => Ok(src
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
    }
}
