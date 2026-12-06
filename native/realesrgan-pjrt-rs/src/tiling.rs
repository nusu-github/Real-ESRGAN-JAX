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
    if img.height == 0 || img.width == 0 {
        return ImageF32::zeros(out_h, out_w, c);
    }
    let use_edge = img.height <= 1 || img.width <= 1;
    let src_stride = img.width * c;
    let out_stride = out_w * c;

    let mut out = vec![0.0_f32; out_h * out_stride];
    for y in 0..img.height {
        let src_row = y * src_stride;
        let dst_row = y * out_stride;
        out[dst_row..dst_row + src_stride]
            .copy_from_slice(&img.data[src_row..src_row + src_stride]);
        for x in img.width..out_w {
            let src_x = if use_edge {
                img.width - 1
            } else {
                reflect_index(x, img.width)
            };
            let src_off = src_row + src_x * c;
            let dst_off = dst_row + x * c;
            out[dst_off..dst_off + c].copy_from_slice(&img.data[src_off..src_off + c]);
        }
    }
    for y in img.height..out_h {
        let src_y = if use_edge {
            img.height - 1
        } else {
            reflect_index(y, img.height)
        };
        let src_row = src_y * out_stride;
        let dst_row = y * out_stride;
        out.copy_within(src_row..src_row + out_stride, dst_row);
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

/// Geometry of a single fixed-shape inference tile and its destination crop region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRegion {
    /// Static input tile height in pixels.
    pub static_tile_h: usize,
    /// Static input tile width in pixels.
    pub static_tile_w: usize,
    /// Non-overlapping output start row in input pixel coordinates.
    pub row_start: usize,
    /// Non-overlapping output end row (exclusive) in input pixel coordinates.
    pub row_end: usize,
    /// Non-overlapping output start column in input pixel coordinates.
    pub col_start: usize,
    /// Non-overlapping output end column (exclusive) in input pixel coordinates.
    pub col_end: usize,
    /// Overlap-padded extraction start row in input pixel coordinates.
    pub pad_row_start: usize,
    /// Overlap-padded extraction end row (exclusive) in input pixel coordinates.
    pub pad_row_end: usize,
    /// Overlap-padded extraction start column in input pixel coordinates.
    pub pad_col_start: usize,
    /// Overlap-padded extraction end column (exclusive) in input pixel coordinates.
    pub pad_col_end: usize,
}

/// Computes the ordered list of [`TileRegion`] descriptors covering an image of size
/// `(height, width)` with fixed static tile dimensions and `tile_pad` overlap context.
///
/// # Errors
///
/// Returns [`TilingError::TilePadTooLarge`] if `2 * tile_pad >= static_tile_{h,w}`.
pub fn plan_tiles(
    height: usize,
    width: usize,
    static_tile_h: usize,
    static_tile_w: usize,
    tile_pad: usize,
) -> Result<Vec<TileRegion>, TilingError> {
    let (tiles_y, tiles_x) = tile_grid(height, width, static_tile_h, static_tile_w, tile_pad)?;
    let step_h = static_tile_h - 2 * tile_pad;
    let step_w = static_tile_w - 2 * tile_pad;

    let mut regions = Vec::with_capacity(tiles_y * tiles_x);
    for ty in 0..tiles_y {
        let row_start = ty * step_h;
        let row_end = (row_start + step_h).min(height);
        let pad_row_start = row_start.saturating_sub(tile_pad);
        let pad_row_end = (row_end + tile_pad).min(height);

        for tx in 0..tiles_x {
            let col_start = tx * step_w;
            let col_end = (col_start + step_w).min(width);
            let pad_col_start = col_start.saturating_sub(tile_pad);
            let pad_col_end = (col_end + tile_pad).min(width);

            regions.push(TileRegion {
                static_tile_h,
                static_tile_w,
                row_start,
                row_end,
                col_start,
                col_end,
                pad_row_start,
                pad_row_end,
                pad_col_start,
                pad_col_end,
            });
        }
    }
    Ok(regions)
}

/// Extracts `region` from `img` into a preallocated `dst` tile buffer using row-level
/// slice copies, edge-padding bottom and right borders when the crop is smaller than
/// `(region.static_tile_h, region.static_tile_w)`.
///
/// # Errors
///
/// Returns [`TilingError::InvalidImageShape`] if `dst` does not match
/// `(region.static_tile_h, region.static_tile_w, img.channels)` or `region` exceeds `img`.
pub fn extract_tile_into(
    img: &ImageF32,
    region: &TileRegion,
    dst: &mut ImageF32,
) -> Result<(), TilingError> {
    let c = img.channels;
    let expected_dst_len = region.static_tile_h * region.static_tile_w * c;
    if dst.height != region.static_tile_h
        || dst.width != region.static_tile_w
        || dst.channels != c
        || dst.data.len() != expected_dst_len
    {
        return Err(TilingError::InvalidImageShape {
            height: dst.height,
            width: dst.width,
            channels: dst.channels,
            len: dst.data.len(),
        });
    }
    if region.pad_row_start >= region.pad_row_end
        || region.pad_col_start >= region.pad_col_end
        || region.pad_row_end > img.height
        || region.pad_col_end > img.width
    {
        return Err(TilingError::InvalidImageShape {
            height: img.height,
            width: img.width,
            channels: img.channels,
            len: img.data.len(),
        });
    }

    let valid_h = region.pad_row_end - region.pad_row_start;
    let valid_w = region.pad_col_end - region.pad_col_start;
    let src_stride = img.width * c;
    let dst_stride = region.static_tile_w * c;
    let valid_row_elems = valid_w * c;

    for y in 0..valid_h {
        let src_off = (region.pad_row_start + y) * src_stride + region.pad_col_start * c;
        let dst_row = y * dst_stride;
        dst.data[dst_row..dst_row + valid_row_elems]
            .copy_from_slice(&img.data[src_off..src_off + valid_row_elems]);

        if valid_w < region.static_tile_w {
            let last_px = dst_row + (valid_w - 1) * c;
            for x in valid_w..region.static_tile_w {
                let pad_off = dst_row + x * c;
                dst.data.copy_within(last_px..last_px + c, pad_off);
            }
        }
    }

    if valid_h < region.static_tile_h {
        let last_row = (valid_h - 1) * dst_stride;
        for y in valid_h..region.static_tile_h {
            let dst_row = y * dst_stride;
            dst.data
                .copy_within(last_row..last_row + dst_stride, dst_row);
        }
    }

    Ok(())
}

/// Stitches the non-overlapping interior of an upscaled tile `out_tile` into `dst`
/// using row-level slice copies.
///
/// # Errors
///
/// Returns [`TilingError::UnsupportedScale`] if `scale` is not 1, 2, or 4, or
/// [`TilingError::TileOutputShapeMismatch`] if `out_tile` does not match the expected
/// scaled static tile dimensions.
pub fn stitch_tile_into(
    out_tile: &ImageF32,
    region: &TileRegion,
    scale: usize,
    dst: &mut ImageF32,
) -> Result<(), TilingError> {
    let _ = mod_scale_for(scale)?;
    let c = dst.channels;
    let expected_out_h = region.static_tile_h * scale;
    let expected_out_w = region.static_tile_w * scale;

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
        });
    }

    let tile_h = region.row_end - region.row_start;
    let tile_w = region.col_end - region.col_start;
    let dst_row_start = region.row_start * scale;
    let dst_col_start = region.col_start * scale;
    let crop_row = (region.row_start - region.pad_row_start) * scale;
    let crop_col = (region.col_start - region.pad_col_start) * scale;
    let copy_elems = tile_w * scale * c;
    let src_stride = expected_out_w * c;
    let dst_stride = dst.width * c;

    for dy in 0..(tile_h * scale) {
        let src_off = (crop_row + dy) * src_stride + crop_col * c;
        let dst_off = (dst_row_start + dy) * dst_stride + dst_col_start * c;
        dst.data[dst_off..dst_off + copy_elems]
            .copy_from_slice(&out_tile.data[src_off..src_off + copy_elems]);
    }

    Ok(())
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
    let regions = plan_tiles(
        img.height,
        img.width,
        static_tile_h,
        static_tile_w,
        tile_pad,
    )?;

    let c = img.channels;
    let mut output = ImageF32::zeros(img.height * scale, img.width * scale, c);
    let mut tile_buf = ImageF32::zeros(static_tile_h, static_tile_w, c);

    for region in &regions {
        extract_tile_into(img, region, &mut tile_buf)?;
        let out_tile = forward_tile(&tile_buf)?;
        stitch_tile_into(&out_tile, region, scale, &mut output)?;
    }

    Ok(output)
}

/// Runs fixed-shape tiled super-resolution while reusing preallocated input and output
/// tile scratch buffers across all tiles.
///
/// # Errors
///
/// Returns [`TilingError`] on invalid tile parameters, or propagates errors returned by
/// `forward_tile`.
pub fn run_tiled_fixed_into<E, F>(
    img: &ImageF32,
    scale: usize,
    static_tile_h: usize,
    static_tile_w: usize,
    tile_pad: usize,
    mut forward_tile: F,
) -> Result<ImageF32, E>
where
    E: From<TilingError>,
    F: FnMut(&ImageF32, &mut ImageF32) -> Result<(), E>,
{
    let _ = mod_scale_for(scale)?;
    let regions = plan_tiles(
        img.height,
        img.width,
        static_tile_h,
        static_tile_w,
        tile_pad,
    )?;

    let c = img.channels;
    let mut output = ImageF32::zeros(img.height * scale, img.width * scale, c);
    let mut in_tile = ImageF32::zeros(static_tile_h, static_tile_w, c);
    let mut out_tile = ImageF32::zeros(static_tile_h * scale, static_tile_w * scale, c);

    for region in &regions {
        extract_tile_into(img, region, &mut in_tile)?;
        forward_tile(&in_tile, &mut out_tile)?;
        stitch_tile_into(&out_tile, region, scale, &mut output)?;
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
