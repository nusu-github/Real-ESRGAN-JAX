//! Pre-padding, modulo-padding, and fixed-shape tiled super-resolution utilities.
//!
//! Algorithms match `realesrgan_jax.inference._tiling` so native PJRT output
//! maintains numerical parity with the Python JAX reference implementation.

use thiserror::Error;

/// Dense row-major `H x W x C` floating-point image buffer in `[0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageF32 {
    /// Image height in pixels.
    pub height: usize,
    /// Image width in pixels.
    pub width: usize,
    /// Number of channels per pixel (typically 3 for RGB).
    pub channels: usize,
    /// Interleaved `H * W * C` pixel values in row-major order.
    pub data: Vec<f32>,
}

impl ImageF32 {
    /// Creates a new `ImageF32` after verifying `data.len() == height * width * channels`.
    ///
    /// # Errors
    ///
    /// Returns [`TilingError::InvalidImageShape`] if any dimension is zero or `data.len()`
    /// does not match `height * width * channels`.
    pub fn new(
        height: usize,
        width: usize,
        channels: usize,
        data: Vec<f32>,
    ) -> Result<Self, TilingError> {
        let expected = height
            .checked_mul(width)
            .and_then(|hw| hw.checked_mul(channels))
            .ok_or(TilingError::InvalidImageShape {
                height,
                width,
                channels,
                len: data.len(),
            })?;
        if height == 0 || width == 0 || channels == 0 || data.len() != expected {
            return Err(TilingError::InvalidImageShape {
                height,
                width,
                channels,
                len: data.len(),
            });
        }
        Ok(Self {
            height,
            width,
            channels,
            data,
        })
    }

    /// Creates a zero-initialized image buffer of shape `(height, width, channels)`.
    #[must_use]
    pub fn zeros(height: usize, width: usize, channels: usize) -> Self {
        Self {
            height,
            width,
            channels,
            data: vec![0.0; height * width * channels],
        }
    }
}

/// Padding amounts recorded by [`pad_for_inference`] and consumed by [`unpad_output`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadInfo {
    /// Reflection padding applied to bottom and right borders prior to inference.
    pub pre_pad: usize,
    /// Extra bottom padding applied to satisfy the scale's modulo divisibility requirement.
    pub mod_pad_h: usize,
    /// Extra right padding applied to satisfy the scale's modulo divisibility requirement.
    pub mod_pad_w: usize,
}

/// Errors produced by padding, unpadding, or tiled inference.
#[derive(Debug, Error)]
pub enum TilingError {
    /// Image dimensions were zero or did not match backing buffer length.
    #[error("invalid image shape ({height}x{width}x{channels}) for buffer of length {len}")]
    InvalidImageShape {
        height: usize,
        width: usize,
        channels: usize,
        len: usize,
    },

    /// Unsupported super-resolution scale factor.
    #[error("unsupported scale factor {0} (expected 1, 2, or 4)")]
    UnsupportedScale(usize),

    /// `2 * tile_pad` was greater than or equal to the static tile size.
    #[error("tile_pad ({tile_pad}) is too large for static tile {tile_h}x{tile_w}")]
    TilePadTooLarge {
        tile_pad: usize,
        tile_h: usize,
        tile_w: usize,
    },

    /// Unpad crop exceeded the upscaled output image dimensions.
    #[error("crop ({crop_h}x{crop_w}) exceeds output dimensions ({out_h}x{out_w})")]
    CropOutOfBounds {
        crop_h: usize,
        crop_w: usize,
        out_h: usize,
        out_w: usize,
    },

    /// Per-tile forward callback returned an unexpected tile shape.
    #[error(
        "tile forward returned {actual_h}x{actual_w}x{actual_c}, expected {expected_h}x{expected_w}x{expected_c}"
    )]
    TileOutputShapeMismatch {
        expected_h: usize,
        expected_w: usize,
        expected_c: usize,
        actual_h: usize,
        actual_w: usize,
        actual_c: usize,
    },
}

const fn mod_scale_for(scale: usize) -> Result<usize, TilingError> {
    match scale {
        1 => Ok(4),
        2 => Ok(2),
        4 => Ok(1),
        other => Err(TilingError::UnsupportedScale(other)),
    }
}

/// Maps an out-of-bounds index `idx >= len` using NumPy/JAX `mode="reflect"` semantics
/// (reflecting around the boundary element without duplicating it).
#[inline]
fn reflect_index(idx: usize, len: usize) -> usize {
    debug_assert!(len > 0);
    if len == 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let r = idx % period;
    if r < len { r } else { period - r }
}

/// Pads `img` on its bottom and right edges using reflect mode (or edge mode if
/// `height <= 1 || width <= 1`), matching `realesrgan_jax.inference._tiling._pad_bottom_right`.
fn pad_bottom_right(img: &ImageF32, pad_h: usize, pad_w: usize) -> ImageF32 {
    if pad_h == 0 && pad_w == 0 {
        return img.clone();
    }
    let out_h = img.height + pad_h;
    let out_w = img.width + pad_w;
    let c = img.channels;
    let use_edge = img.height <= 1 || img.width <= 1;

    let mut out = vec![0.0_f32; out_h * out_w * c];
    for y in 0..out_h {
        let src_y = if y < img.height {
            y
        } else if use_edge {
            img.height - 1
        } else {
            reflect_index(y, img.height)
        };
        for x in 0..out_w {
            let src_x = if x < img.width {
                x
            } else if use_edge {
                img.width - 1
            } else {
                reflect_index(x, img.width)
            };
            let src_off = (src_y * img.width + src_x) * c;
            let dst_off = (y * out_w + x) * c;
            out[dst_off..dst_off + c].copy_from_slice(&img.data[src_off..src_off + c]);
        }
    }
    ImageF32 {
        height: out_h,
        width: out_w,
        channels: c,
        data: out,
    }
}

/// Applies Real-ESRGAN bottom/right pre-padding and modulo border padding.
///
/// # Errors
///
/// Returns [`TilingError::UnsupportedScale`] if `scale` is not 1, 2, or 4.
pub fn pad_for_inference(
    img: &ImageF32,
    scale: usize,
    pre_pad: usize,
) -> Result<(ImageF32, PadInfo), TilingError> {
    let mod_scale = mod_scale_for(scale)?;
    let mut padded = if pre_pad > 0 {
        pad_bottom_right(img, pre_pad, pre_pad)
    } else {
        img.clone()
    };

    let mut mod_pad_h = 0;
    let mut mod_pad_w = 0;
    if mod_scale > 1 {
        mod_pad_h = (mod_scale - padded.height % mod_scale) % mod_scale;
        mod_pad_w = (mod_scale - padded.width % mod_scale) % mod_scale;
        if mod_pad_h > 0 || mod_pad_w > 0 {
            padded = pad_bottom_right(&padded, mod_pad_h, mod_pad_w);
        }
    }

    Ok((
        padded,
        PadInfo {
            pre_pad,
            mod_pad_h,
            mod_pad_w,
        },
    ))
}

/// Removes scaled pre-padding and modulo-padding from an upscaled image.
///
/// # Errors
///
/// Returns [`TilingError::CropOutOfBounds`] if the computed crop exceeds `output` bounds.
pub fn unpad_output(
    output: &ImageF32,
    scale: usize,
    pad_info: PadInfo,
) -> Result<ImageF32, TilingError> {
    let crop_h = (pad_info.mod_pad_h + pad_info.pre_pad) * scale;
    let crop_w = (pad_info.mod_pad_w + pad_info.pre_pad) * scale;
    if crop_h >= output.height || crop_w >= output.width {
        return Err(TilingError::CropOutOfBounds {
            crop_h,
            crop_w,
            out_h: output.height,
            out_w: output.width,
        });
    }
    if crop_h == 0 && crop_w == 0 {
        return Ok(output.clone());
    }
    let end_h = output.height - crop_h;
    let end_w = output.width - crop_w;
    let c = output.channels;
    let mut cropped = vec![0.0_f32; end_h * end_w * c];
    for y in 0..end_h {
        let src_row = y * output.width * c;
        let dst_row = y * end_w * c;
        cropped[dst_row..dst_row + end_w * c]
            .copy_from_slice(&output.data[src_row..src_row + end_w * c]);
    }
    Ok(ImageF32 {
        height: end_h,
        width: end_w,
        channels: c,
        data: cropped,
    })
}

/// Runs super-resolution over overlapping tiles padded to a fixed static tile shape
/// `(static_tile_h, static_tile_w)` suitable for AOT-compiled PJRT executables.
///
/// Each tile covers a non-overlapping content region of at most
/// `(static_tile_h - 2 * tile_pad) x (static_tile_w - 2 * tile_pad)` plus `tile_pad`
/// pixels of overlap context on each interior border, edge-padded on bottom/right
/// to `(static_tile_h, static_tile_w)`.
///
/// # Errors
///
/// Returns [`TilingError`] on invalid tile parameters or mismatched tile outputs, or
/// propagates errors returned by `forward_tile`.
pub fn run_tiled_fixed<E, F>(
    img: &ImageF32,
    scale: usize,
    static_tile_h: usize,
    static_tile_w: usize,
    tile_pad: usize,
    mut forward_tile: F,
) -> Result<ImageF32, E>
where
    E: From<TilingError>,
    F: FnMut(&ImageF32) -> Result<ImageF32, E>,
{
    let _ = mod_scale_for(scale)?;
    if 2 * tile_pad >= static_tile_h || 2 * tile_pad >= static_tile_w {
        return Err(TilingError::TilePadTooLarge {
            tile_pad,
            tile_h: static_tile_h,
            tile_w: static_tile_w,
        }
        .into());
    }

    let step_h = static_tile_h - 2 * tile_pad;
    let step_w = static_tile_w - 2 * tile_pad;
    let tiles_y = img.height.div_ceil(step_h);
    let tiles_x = img.width.div_ceil(step_w);

    let c = img.channels;
    let out_h = img.height * scale;
    let out_w = img.width * scale;
    let mut output = ImageF32::zeros(out_h, out_w, c);

    let mut tile_buf = ImageF32::zeros(static_tile_h, static_tile_w, c);
    let expected_out_h = static_tile_h * scale;
    let expected_out_w = static_tile_w * scale;

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let row_start = ty * step_h;
            let row_end = (row_start + step_h).min(img.height);
            let col_start = tx * step_w;
            let col_end = (col_start + step_w).min(img.width);

            let pad_row_start = row_start.saturating_sub(tile_pad);
            let pad_row_end = (row_end + tile_pad).min(img.height);
            let pad_col_start = col_start.saturating_sub(tile_pad);
            let pad_col_end = (col_end + tile_pad).min(img.width);

            let valid_h = pad_row_end - pad_row_start;
            let valid_w = pad_col_end - pad_col_start;

            // Fill tile_buf with the cropped region and edge-pad bottom/right to static shape.
            for y in 0..static_tile_h {
                let src_y = pad_row_start + y.min(valid_h - 1);
                for x in 0..static_tile_w {
                    let src_x = pad_col_start + x.min(valid_w - 1);
                    let src_off = (src_y * img.width + src_x) * c;
                    let dst_off = (y * static_tile_w + x) * c;
                    tile_buf.data[dst_off..dst_off + c]
                        .copy_from_slice(&img.data[src_off..src_off + c]);
                }
            }

            let out_tile = forward_tile(&tile_buf)?;
            if out_tile.height != expected_out_h
                || out_tile.width != expected_out_w
                || out_tile.channels != c
            {
                return Err(TilingError::TileOutputShapeMismatch {
                    expected_h: expected_out_h,
                    expected_w: expected_out_w,
                    expected_c: c,
                    actual_h: out_tile.height,
                    actual_w: out_tile.width,
                    actual_c: out_tile.channels,
                }
                .into());
            }

            let tile_h = row_end - row_start;
            let tile_w = col_end - col_start;
            let dst_row_start = row_start * scale;
            let dst_col_start = col_start * scale;
            let crop_row = (row_start - pad_row_start) * scale;
            let crop_col = (col_start - pad_col_start) * scale;
            let copy_w = tile_w * scale;

            for dy in 0..(tile_h * scale) {
                let src_off = ((crop_row + dy) * expected_out_w + crop_col) * c;
                let dst_off = ((dst_row_start + dy) * out_w + dst_col_start) * c;
                output.data[dst_off..dst_off + copy_w * c]
                    .copy_from_slice(&out_tile.data[src_off..src_off + copy_w * c]);
            }
        }
    }

    Ok(output)
}

/// Computes the number of tiles `(tiles_y, tiles_x)` needed for an image of size
/// `(height, width)` given fixed tile dimensions and overlap `tile_pad`.
///
/// # Errors
///
/// Returns [`TilingError::TilePadTooLarge`] if `2 * tile_pad >= static_tile_{h,w}`.
pub fn tile_grid(
    height: usize,
    width: usize,
    static_tile_h: usize,
    static_tile_w: usize,
    tile_pad: usize,
) -> Result<(usize, usize), TilingError> {
    if 2 * tile_pad >= static_tile_h || 2 * tile_pad >= static_tile_w {
        return Err(TilingError::TilePadTooLarge {
            tile_pad,
            tile_h: static_tile_h,
            tile_w: static_tile_w,
        });
    }
    let step_h = static_tile_h - 2 * tile_pad;
    let step_w = static_tile_w - 2 * tile_pad;
    Ok((height.div_ceil(step_h), width.div_ceil(step_w)))
}
