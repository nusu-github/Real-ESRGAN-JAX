//! CLI binary for Python-free Real-ESRGAN super-resolution on XLA PJRT.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::Parser;
use thiserror::Error;

use realesrgan_pjrt::bundle::{BundleError, PjrtBundle};
use realesrgan_pjrt::image_io::{
    ImageIoError, dtype_bytes_to_f32_into, f32_to_dtype_bytes, f32_to_dtype_bytes_into,
    load_rgb_f32, save_rgb_f32,
};
use realesrgan_pjrt::pjrt::{ClientOptions, PjrtClient, PjrtError, PjrtExecutable, PjrtPlugin};
use realesrgan_pjrt::tiling::{
    ImageF32, TilingError, extract_tile_into, pad_for_inference, plan_tiles, stitch_tile_into,
    tile_grid, unpad_output,
};

#[derive(Debug, Parser)]
#[command(
    name = "realesrgan-pjrt",
    version,
    about = "Python-free Real-ESRGAN super-resolution using XLA PJRT AOT executables"
)]
struct Cli {
    /// Directory containing `metadata.json` and `executable.pjrt`.
    #[arg(long)]
    bundle: PathBuf,

    /// Path to the PJRT plugin shared library (e.g. `xla_cuda_plugin.so`).
    #[arg(long, env = "PJRT_CUDA_PLUGIN_PATH")]
    plugin: Option<PathBuf>,

    /// Input PNG/JPEG image path to upscale.
    #[arg(short, long)]
    input: Option<PathBuf>,

    /// Output PNG/JPEG image path (required when `--input` is provided).
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Overlap context in input pixels around each tile.
    #[arg(long, default_value_t = 10)]
    tile_pad: usize,

    /// Reflection pre-padding in input pixels on bottom and right borders.
    #[arg(long, default_value_t = 10)]
    pre_pad: usize,

    /// PJRT GPU allocator strategy (`default`, `bfc`, `cuda_async`, or `platform`).
    #[arg(long, default_value = "default")]
    allocator: String,

    /// Preallocate most of GPU VRAM during PJRT client initialization.
    #[arg(long, default_value_t = false)]
    preallocate: bool,

    /// Run 1 warmup + N timed single-tile executions and print latency/MP/s stats.
    #[arg(long, value_name = "N")]
    benchmark: Option<usize>,
}

#[derive(Debug, Error)]
enum AppError {
    #[error("{0}")]
    Usage(String),

    #[error(transparent)]
    Bundle(#[from] BundleError),

    #[error(transparent)]
    Pjrt(#[from] PjrtError),

    #[error(transparent)]
    Tiling(#[from] TilingError),

    #[error(transparent)]
    ImageIo(#[from] ImageIoError),
}

fn resolve_plugin_path(explicit: Option<PathBuf>) -> Result<PathBuf, AppError> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    let default_candidates = [
        PathBuf::from(
            ".venv/lib/python3.13/site-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so",
        ),
        PathBuf::from(
            "../../.venv/lib/python3.13/site-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so",
        ),
    ];
    for candidate in default_candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(AppError::Usage(
        "PJRT plugin path not specified; pass --plugin <path> or set PJRT_CUDA_PLUGIN_PATH"
            .to_owned(),
    ))
}

fn upscale_padded_pipelined(
    client: &PjrtClient,
    executable: &PjrtExecutable,
    bundle: &PjrtBundle,
    padded: &ImageF32,
    tile_pad: usize,
) -> Result<ImageF32, AppError> {
    let meta = &bundle.metadata;
    let regions = plan_tiles(
        padded.height,
        padded.width,
        meta.tile_height,
        meta.tile_width,
        tile_pad,
    )?;

    let out_h = meta.output_shape[1];
    let out_w = meta.output_shape[2];
    let out_c = meta.output_shape[3];
    let mut output = ImageF32::zeros(
        padded.height * meta.scale,
        padded.width * meta.scale,
        padded.channels,
    );
    if regions.is_empty() {
        return Ok(output);
    }

    let mut in_tile = ImageF32::zeros(meta.tile_height, meta.tile_width, meta.channels);
    let mut in_bytes = vec![0u8; in_tile.data.len() * meta.dtype.byte_size()];
    let mut out_tile = ImageF32::zeros(out_h, out_w, out_c);
    let mut out_bytes = vec![0u8; out_tile.data.len() * meta.dtype.byte_size()];
    let in_dims = meta.input_dims_i64();
    let buf_type = meta.dtype.to_buffer_type();

    // Launch the first tile asynchronously.
    extract_tile_into(padded, &regions[0], &mut in_tile)?;
    f32_to_dtype_bytes_into(&in_tile.data, meta.dtype, &mut in_bytes)?;
    let first_in = client.buffer_from_host_bytes(&in_bytes, buf_type, &in_dims)?;
    let mut pending = executable.execute_single_async(first_in)?;

    // Overlap next tile extraction + H2D and previous tile D2H + stitching with GPU compute.
    for idx in 1..regions.len() {
        extract_tile_into(padded, &regions[idx], &mut in_tile)?;
        f32_to_dtype_bytes_into(&in_tile.data, meta.dtype, &mut in_bytes)?;
        let next_in = client.buffer_from_host_bytes(&in_bytes, buf_type, &in_dims)?;

        let prev_out = pending.await_output()?;
        pending = executable.execute_single_async(next_in)?;

        prev_out.to_host_into(&mut out_bytes)?;
        dtype_bytes_to_f32_into(&out_bytes, meta.dtype, &mut out_tile.data)?;
        stitch_tile_into(&out_tile, &regions[idx - 1], meta.scale, &mut output)?;
    }

    // Drain the final tile.
    let last_out = pending.await_output()?;
    last_out.to_host_into(&mut out_bytes)?;
    dtype_bytes_to_f32_into(&out_bytes, meta.dtype, &mut out_tile.data)?;
    stitch_tile_into(
        &out_tile,
        &regions[regions.len() - 1],
        meta.scale,
        &mut output,
    )?;

    Ok(output)
}

fn run_benchmark(
    client: &PjrtClient,
    executable: &PjrtExecutable,
    bundle: &PjrtBundle,
    iterations: usize,
) -> Result<(), AppError> {
    if iterations == 0 {
        return Err(AppError::Usage("--benchmark N must be >= 1".to_owned()));
    }
    let meta = &bundle.metadata;
    let in_elems = meta.tile_height * meta.tile_width * meta.channels;
    let out_elems = meta.output_shape[1] * meta.output_shape[2] * meta.output_shape[3];
    let dummy_f32 = vec![0.5_f32; in_elems];
    let in_bytes = f32_to_dtype_bytes(&dummy_f32, meta.dtype);
    let mut out_bytes = vec![0u8; out_elems * meta.dtype.byte_size()];
    let in_dims = meta.input_dims_i64();
    let buf_type = meta.dtype.to_buffer_type();

    // Warmup run (H2D + execute + D2H into preallocated host buffer).
    let warmup_in = client.buffer_from_host_bytes(&in_bytes, buf_type, &in_dims)?;
    let warmup_out = executable.execute_single(&warmup_in)?;
    warmup_out.to_host_into(&mut out_bytes)?;

    let mut tile_latencies: Vec<Duration> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        let in_buf = client.buffer_from_host_bytes(&in_bytes, buf_type, &in_dims)?;
        let out_buf = executable.execute_single(&in_buf)?;
        out_buf.to_host_into(&mut out_bytes)?;
        tile_latencies.push(t0.elapsed());
    }

    tile_latencies.sort_unstable();
    let total: Duration = tile_latencies.iter().copied().sum();
    let mean_s = total.as_secs_f64() / (iterations as f64);
    let median_s = if iterations % 2 == 1 {
        tile_latencies[iterations / 2].as_secs_f64()
    } else {
        let a = tile_latencies[iterations / 2 - 1].as_secs_f64();
        let b = tile_latencies[iterations / 2].as_secs_f64();
        f64::midpoint(a, b)
    };
    let min_s = tile_latencies[0].as_secs_f64();
    let max_s = tile_latencies[iterations - 1].as_secs_f64();

    let out_pixels = (meta.output_shape[1] * meta.output_shape[2]) as f64;
    let mp_per_sec_median = (out_pixels / 1_000_000.0) / median_s;
    let mp_per_sec_mean = (out_pixels / 1_000_000.0) / mean_s;

    println!(
        "Benchmark ({iterations} tiles, {}x{} -> {}x{}, {}):",
        meta.tile_width, meta.tile_height, meta.output_shape[2], meta.output_shape[1], meta.dtype
    );
    println!(
        "  median tile latency : {:.2} ms ({:.2} output MP/s)",
        median_s * 1e3,
        mp_per_sec_median
    );
    println!(
        "  mean tile latency   : {:.2} ms ({:.2} output MP/s)",
        mean_s * 1e3,
        mp_per_sec_mean
    );
    println!(
        "  min / max latency   : {:.2} ms / {:.2} ms",
        min_s * 1e3,
        max_s * 1e3
    );
    Ok(())
}

fn upscale_image(
    client: &PjrtClient,
    executable: &PjrtExecutable,
    bundle: &PjrtBundle,
    input_path: &Path,
    output_path: &Path,
    tile_pad: usize,
    pre_pad: usize,
) -> Result<(), AppError> {
    let meta = &bundle.metadata;
    let t_load = Instant::now();
    let input = load_rgb_f32(input_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let (padded, pad_info) = pad_for_inference(&input, meta.scale, pre_pad)?;
    let (tiles_y, tiles_x) = tile_grid(
        padded.height,
        padded.width,
        meta.tile_height,
        meta.tile_width,
        tile_pad,
    )?;
    let total_tiles = tiles_y * tiles_x;

    let t_infer = Instant::now();
    let upscaled_padded = upscale_padded_pipelined(client, executable, bundle, &padded, tile_pad)?;
    let infer_s = t_infer.elapsed().as_secs_f64();

    let upscaled = unpad_output(&upscaled_padded, meta.scale, pad_info)?;
    let t_save = Instant::now();
    save_rgb_f32(&upscaled, output_path)?;
    let save_ms = t_save.elapsed().as_secs_f64() * 1e3;

    let out_mp = (upscaled.height * upscaled.width) as f64 / 1_000_000.0;
    println!(
        "Upscaled {} ({}x{}) -> {} ({}x{}) in {:.2} ms ({total_tiles} tiles [{tiles_x}x{tiles_y}], {:.2} output MP/s; image load {:.1} ms, save {:.1} ms)",
        input_path.display(),
        input.width,
        input.height,
        output_path.display(),
        upscaled.width,
        upscaled.height,
        infer_s * 1e3,
        out_mp / infer_s,
        load_ms,
        save_ms,
    );
    Ok(())
}

fn run(cli: Cli) -> Result<(), AppError> {
    if cli.input.is_none() && cli.benchmark.is_none() {
        return Err(AppError::Usage(
            "provide --input <path> --output <path>, --benchmark <N>, or both".to_owned(),
        ));
    }
    if cli.input.is_some() && cli.output.is_none() {
        return Err(AppError::Usage(
            "--output <path> is required when --input is specified".to_owned(),
        ));
    }

    let plugin_path = resolve_plugin_path(cli.plugin)?;
    let bundle = PjrtBundle::load(&cli.bundle)?;
    let meta = &bundle.metadata;

    let t_plugin = Instant::now();
    let plugin = PjrtPlugin::load(&plugin_path)?;
    let plugin_ms = t_plugin.elapsed().as_secs_f64() * 1e3;

    let t_client = Instant::now();
    let client = plugin.create_client(&ClientOptions {
        platform_name: meta.platform.clone(),
        allocator: cli.allocator,
        preallocate: cli.preallocate,
    })?;
    let client_ms = t_client.elapsed().as_secs_f64() * 1e3;

    let t_deser = Instant::now();
    let executable = client.deserialize_and_load(&bundle.executable_bytes)?;
    let deser_ms = t_deser.elapsed().as_secs_f64() * 1e3;

    let device_desc = client
        .default_device_description()
        .unwrap_or_else(|_| "<unknown>".to_owned());

    println!(
        "Model: {} (scale x{}, tile {}x{}, {}, platform={}, bundle={:.2} MiB)",
        meta.model_name,
        meta.scale,
        meta.tile_width,
        meta.tile_height,
        meta.dtype,
        meta.platform,
        bundle.executable_bytes.len() as f64 / (1024.0 * 1024.0),
    );
    println!(
        "PJRT: v{} (struct_size={}), device={device_desc}",
        plugin.api_version(),
        plugin.reported_struct_size()
    );
    println!(
        "Startup: plugin load {plugin_ms:.2} ms | client init {client_ms:.2} ms | AOT deserialize {deser_ms:.2} ms"
    );

    if let Some(iters) = cli.benchmark {
        run_benchmark(&client, &executable, &bundle, iters)?;
    }

    if let (Some(input_path), Some(output_path)) = (cli.input.as_deref(), cli.output.as_deref()) {
        upscale_image(
            &client,
            &executable,
            &bundle,
            input_path,
            output_path,
            cli.tile_pad,
            cli.pre_pad,
        )?;
    }

    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
