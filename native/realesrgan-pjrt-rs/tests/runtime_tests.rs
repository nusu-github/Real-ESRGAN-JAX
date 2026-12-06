//! Behavioral tests for bundle loading, tiling, padding, and image I/O.

use std::fs;

use realesrgan_pjrt::bundle::{BundleError, BundleMetadata, Dtype, PjrtBundle};
use realesrgan_pjrt::image_io::{
    ImageIoError, dtype_bytes_to_f32, dtype_bytes_to_f32_into, f32_to_dtype_bytes,
    f32_to_dtype_bytes_into, load_rgb_f32, save_rgb_f32,
};
use realesrgan_pjrt::tiling::{
    ImageF32, TilingError, extract_tile_into, pad_for_inference, plan_tiles, run_tiled_fixed,
    run_tiled_fixed_into, stitch_tile_into, tile_grid, unpad_output,
};
use tempfile::tempdir;

fn make_gradient_image(height: usize, width: usize) -> ImageF32 {
    let mut data = Vec::with_capacity(height * width * 3);
    for y in 0..height {
        for x in 0..width {
            let r = (y as f32) / (height.max(1) as f32);
            let g = (x as f32) / (width.max(1) as f32);
            let b = ((x + y) as f32) / ((height + width).max(1) as f32);
            data.extend_from_slice(&[r, g, b]);
        }
    }
    ImageF32::new(height, width, 3, data).expect("valid gradient image")
}

fn nearest_upscale(img: &ImageF32, scale: usize) -> ImageF32 {
    let out_h = img.height * scale;
    let out_w = img.width * scale;
    let c = img.channels;
    let mut out = vec![0.0_f32; out_h * out_w * c];
    for y in 0..out_h {
        let sy = y / scale;
        for x in 0..out_w {
            let sx = x / scale;
            let src = (sy * img.width + sx) * c;
            let dst = (y * out_w + x) * c;
            out[dst..dst + c].copy_from_slice(&img.data[src..src + c]);
        }
    }
    ImageF32::new(out_h, out_w, c, out).expect("valid upscaled image")
}

#[test]
fn tiled_inference_matches_full_image_across_seams_and_edges() {
    let img = make_gradient_image(37, 53);
    let scale = 4;
    let expected = nearest_upscale(&img, scale);

    let mut tile_calls = 0usize;
    let actual = run_tiled_fixed::<TilingError, _>(&img, scale, 32, 32, 4, |tile| {
        tile_calls += 1;
        assert_eq!((tile.height, tile.width, tile.channels), (32, 32, 3));
        Ok(nearest_upscale(tile, scale))
    })
    .expect("tiled inference succeeds");

    let (ty, tx) = tile_grid(37, 53, 32, 32, 4).expect("valid grid");
    assert_eq!(tile_calls, ty * tx);
    assert_eq!(actual, expected);
}

#[test]
fn tiled_inference_handles_image_smaller_than_static_tile() {
    let img = make_gradient_image(11, 17);
    let scale = 2;
    let expected = nearest_upscale(&img, scale);

    let mut tile_calls = 0usize;
    let actual = run_tiled_fixed::<TilingError, _>(&img, scale, 32, 32, 4, |tile| {
        tile_calls += 1;
        assert_eq!((tile.height, tile.width), (32, 32));
        Ok(nearest_upscale(tile, scale))
    })
    .expect("single-tile inference succeeds");

    assert_eq!(tile_calls, 1);
    assert_eq!(actual, expected);
}

#[test]
fn pad_and_unpad_preserve_content_and_satisfy_modulo_invariants() {
    let img = make_gradient_image(13, 19);

    for (scale, expected_mod) in [(1usize, 4usize), (2, 2), (4, 1)] {
        let (padded, info) = pad_for_inference(&img, scale, 5).expect("pad succeeds");
        assert_eq!(padded.height % expected_mod, 0);
        assert_eq!(padded.width % expected_mod, 0);
        assert_eq!(info.pre_pad, 5);

        let upscaled = nearest_upscale(&padded, scale);
        let unpadded = unpad_output(&upscaled, scale, info).expect("unpad succeeds");
        assert_eq!(unpadded, nearest_upscale(&img, scale));
    }
}

#[test]
fn reflect_padding_matches_numpy_reflect_semantics() {
    // 1x4 horizontal ramp: [0, 1, 2, 3] -> reflect pad by 3 on right gives [0, 1, 2, 3, 2, 1, 0].
    // Use 2x4 so height > 1 enables reflect mode rather than 1D edge fallback.
    let mut data = Vec::new();
    for _row in 0..2 {
        for x in 0..4 {
            let v = x as f32;
            data.extend_from_slice(&[v, v, v]);
        }
    }
    let img = ImageF32::new(2, 4, 3, data).expect("valid 2x4 image");
    let (padded, _) = pad_for_inference(&img, 4, 3).expect("pad succeeds");
    assert_eq!((padded.height, padded.width), (5, 7));

    let row0: Vec<f32> = (0..7).map(|x| padded.data[x * 3]).collect();
    assert_eq!(row0, vec![0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0]);
}

#[test]
fn tiling_rejects_excessive_tile_pad() {
    let img = make_gradient_image(16, 16);
    let err = run_tiled_fixed::<TilingError, _>(&img, 4, 16, 16, 8, |t| Ok(nearest_upscale(t, 4)))
        .expect_err("2 * tile_pad == static_tile must fail");
    assert!(matches!(err, TilingError::TilePadTooLarge { .. }));
}

#[test]
fn bundle_loader_validates_metadata_and_rejects_invalid_bundles() {
    let dir = tempdir().expect("tempdir");
    let meta = BundleMetadata {
        model_name: "realesr-general-x4v3".to_owned(),
        scale: 4,
        tile_height: 256,
        tile_width: 256,
        channels: 3,
        dtype: Dtype::Float16,
        input_shape: [1, 256, 256, 3],
        output_shape: [1, 1024, 1024, 3],
        platform: "cuda".to_owned(),
        executable_filename: "executable.pjrt".to_owned(),
    };
    fs::write(
        dir.path().join("metadata.json"),
        serde_json::to_string_pretty(&meta).expect("serialize"),
    )
    .expect("write metadata");
    fs::write(dir.path().join("executable.pjrt"), b"dummy-pjrt-payload").expect("write exe");

    let loaded = PjrtBundle::load(dir.path()).expect("valid bundle loads");
    assert_eq!(loaded.metadata, meta);
    assert_eq!(loaded.executable_bytes, b"dummy-pjrt-payload");

    // Path traversal in executable_filename must be rejected.
    let mut bad_meta = meta.clone();
    bad_meta.executable_filename = "../escape.pjrt".to_owned();
    assert!(matches!(
        bad_meta.validate(),
        Err(BundleError::InvalidMetadata(_))
    ));

    // Empty executable file must be rejected.
    fs::write(dir.path().join("executable.pjrt"), b"").expect("truncate exe");
    assert!(matches!(
        PjrtBundle::load(dir.path()),
        Err(BundleError::EmptyExecutable(_))
    ));
}

#[test]
fn dtype_byte_conversions_and_png_round_trip() {
    let values = vec![0.0_f32, 0.25, 0.5, 0.75, 1.0];
    for dtype in [Dtype::Float16, Dtype::BFloat16, Dtype::Float32] {
        let bytes = f32_to_dtype_bytes(&values, dtype);
        assert_eq!(bytes.len(), values.len() * dtype.byte_size());
        let decoded = dtype_bytes_to_f32(&bytes, dtype).expect("decode succeeds");
        for (a, b) in values.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-2, "dtype {dtype}: {a} vs {b}");
        }
    }

    assert!(matches!(
        dtype_bytes_to_f32(&[0u8; 3], Dtype::Float16),
        Err(ImageIoError::UnalignedByteBuffer { .. })
    ));

    let dir = tempdir().expect("tempdir");
    let png_path = dir.path().join("out.png");
    let img = ImageF32::new(
        1,
        3,
        3,
        vec![-0.5, 0.0, 0.5, 1.0, 1.5, f32::NAN, 0.25, 0.75, 1.0],
    )
    .expect("valid image");
    save_rgb_f32(&img, &png_path).expect("save png");
    let reloaded = load_rgb_f32(&png_path).expect("load png");
    assert_eq!((reloaded.height, reloaded.width), (1, 3));
    assert_eq!(reloaded.data[0], 0.0); // -0.5 clamped to 0
    assert_eq!(reloaded.data[4], 1.0); // 1.5 clamped to 1
    assert_eq!(reloaded.data[5], 0.0); // NaN clamped to 0
}

#[test]
fn run_tiled_fixed_into_reuses_scratch_buffers_and_matches_full_image() {
    let img = make_gradient_image(41, 67);
    let scale = 4;
    let expected = nearest_upscale(&img, scale);

    let mut tile_calls = 0usize;
    let actual = run_tiled_fixed_into::<TilingError, _>(&img, scale, 32, 32, 4, |in_tile, out| {
        tile_calls += 1;
        let upscaled = nearest_upscale(in_tile, scale);
        out.data.copy_from_slice(&upscaled.data);
        Ok(())
    })
    .expect("reused-buffer tiled inference succeeds");

    let (ty, tx) = tile_grid(41, 67, 32, 32, 4).expect("valid grid");
    assert_eq!(tile_calls, ty * tx);
    assert_eq!(actual, expected);
}

#[test]
fn extract_tile_into_edge_pads_partial_right_and_bottom_borders() {
    // 3x4 image where each pixel has unique channel values (y*10 + x, y, x).
    let mut data = Vec::with_capacity(3 * 4 * 3);
    for y in 0..3 {
        for x in 0..4 {
            data.extend_from_slice(&[(y * 10 + x) as f32, y as f32, x as f32]);
        }
    }
    let img = ImageF32::new(3, 4, 3, data).expect("valid 3x4 image");
    let regions = plan_tiles(3, 4, 6, 7, 1).expect("single tile plan");
    assert_eq!(regions.len(), 1);

    // Pre-fill with sentinel values to ensure every element is overwritten.
    let mut tile = ImageF32::new(6, 7, 3, vec![-99.0_f32; 6 * 7 * 3]).expect("valid tile");
    extract_tile_into(&img, &regions[0], &mut tile).expect("extract succeeds");

    for y in 0..6 {
        let clamped_y = y.min(2);
        for x in 0..7 {
            let clamped_x = x.min(3);
            let off = (y * 7 + x) * 3;
            assert_eq!(
                &tile.data[off..off + 3],
                &[
                    (clamped_y * 10 + clamped_x) as f32,
                    clamped_y as f32,
                    clamped_x as f32
                ],
                "mismatch at tile ({y}, {x})"
            );
        }
    }

    // Mismatched destination buffer shape must be rejected.
    let mut wrong_dst = ImageF32::zeros(5, 7, 3);
    assert!(matches!(
        extract_tile_into(&img, &regions[0], &mut wrong_dst),
        Err(TilingError::InvalidImageShape { .. })
    ));

    // Mismatched output tile shape in stitch_tile_into must be rejected.
    let mut out_img = ImageF32::zeros(12, 16, 3);
    let wrong_out_tile = ImageF32::zeros(12, 14, 3);
    assert!(matches!(
        stitch_tile_into(&wrong_out_tile, &regions[0], 4, &mut out_img),
        Err(TilingError::TileOutputShapeMismatch { .. })
    ));
}

#[test]
fn reflect_padding_handles_bottom_right_corner_in_both_axes() {
    // 3x3 image where pixel (y, x) has R = y, G = x, B = y * 10 + x.
    let mut data = Vec::with_capacity(3 * 3 * 3);
    for y in 0..3 {
        for x in 0..3 {
            data.extend_from_slice(&[y as f32, x as f32, (y * 10 + x) as f32]);
        }
    }
    let img = ImageF32::new(3, 3, 3, data).expect("valid 3x3 image");
    let (padded, _) = pad_for_inference(&img, 4, 2).expect("pad succeeds");
    assert_eq!((padded.height, padded.width), (5, 5));

    // Expected index reflection for length 3 padded by 2: [0, 1, 2, 1, 0].
    let expected_idx = [0usize, 1, 2, 1, 0];
    for (y, &sy) in expected_idx.iter().enumerate() {
        for (x, &sx) in expected_idx.iter().enumerate() {
            let off = (y * 5 + x) * 3;
            assert_eq!(
                &padded.data[off..off + 3],
                &[sy as f32, sx as f32, (sy * 10 + sx) as f32],
                "corner/reflect mismatch at ({y}, {x})"
            );
        }
    }
}

#[test]
fn dtype_conversion_into_reuses_buffers_and_validates_lengths() {
    let values_a = [0.0_f32, 0.25, 0.5, 1.0];
    let values_b = [1.0_f32, 0.75, 0.125, 0.0];

    for dtype in [Dtype::Float16, Dtype::BFloat16, Dtype::Float32] {
        let mut bytes = vec![0xAAu8; values_a.len() * dtype.byte_size()];
        let mut decoded = vec![-1.0_f32; values_a.len()];

        for values in [&values_a, &values_b] {
            f32_to_dtype_bytes_into(values, dtype, &mut bytes).expect("encode into succeeds");
            dtype_bytes_to_f32_into(&bytes, dtype, &mut decoded).expect("decode into succeeds");
            for (expected, actual) in values.iter().zip(decoded.iter()) {
                assert!(
                    (expected - actual).abs() < 1e-2,
                    "dtype {dtype}: {expected} vs {actual}"
                );
            }
        }

        let mut short_bytes = vec![0u8; values_a.len() * dtype.byte_size() - 1];
        assert!(matches!(
            f32_to_dtype_bytes_into(&values_a, dtype, &mut short_bytes),
            Err(ImageIoError::BufferLengthMismatch { .. })
        ));

        let mut short_f32 = vec![0.0_f32; values_a.len() - 1];
        assert!(matches!(
            dtype_bytes_to_f32_into(&bytes, dtype, &mut short_f32),
            Err(ImageIoError::BufferLengthMismatch { .. })
        ));
    }
}
