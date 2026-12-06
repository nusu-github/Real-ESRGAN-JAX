//! PJRT AOT bundle metadata and executable loader.

use std::fmt;
use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::pjrt::BufferType;

/// Floating-point dtype recorded in a PJRT bundle's `metadata.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    /// IEEE 754 binary16 (`"float16"`).
    Float16,
    /// IEEE 754 binary32 (`"float32"`).
    Float32,
    /// Brain floating-point 16 (`"bfloat16"`).
    BFloat16,
}

impl Dtype {
    /// Converts this bundle dtype into the corresponding [`BufferType`].
    #[must_use]
    pub const fn to_buffer_type(self) -> BufferType {
        match self {
            Self::Float16 => BufferType::F16,
            Self::Float32 => BufferType::F32,
            Self::BFloat16 => BufferType::BF16,
        }
    }

    /// Size of one scalar element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        self.to_buffer_type().byte_size()
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Float16 => f.write_str("float16"),
            Self::Float32 => f.write_str("float32"),
            Self::BFloat16 => f.write_str("bfloat16"),
        }
    }
}

fn default_executable_filename() -> String {
    "executable.pjrt".to_owned()
}

/// Schema of `metadata.json` produced by `realesrgan-jax export --format pjrt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleMetadata {
    /// Human-readable model identifier (e.g. `"realesr-general-x4v3"`).
    pub model_name: String,
    /// Native super-resolution upscaling factor (`1`, `2`, or `4`).
    pub scale: usize,
    /// Static input tile height in pixels.
    pub tile_height: usize,
    /// Static input tile width in pixels.
    pub tile_width: usize,
    /// Number of image channels (3 for RGB).
    pub channels: usize,
    /// Element dtype expected by the compiled executable.
    pub dtype: Dtype,
    /// Static NHWC input shape `[1, tile_height, tile_width, channels]`.
    pub input_shape: [usize; 4],
    /// Static NHWC output shape `[1, tile_height * scale, tile_width * scale, channels]`.
    pub output_shape: [usize; 4],
    /// Target PJRT platform name (e.g. `"cuda"`).
    pub platform: String,
    /// Filename of the serialized PJRT executable inside the bundle directory.
    #[serde(default = "default_executable_filename")]
    pub executable_filename: String,
}

impl BundleMetadata {
    /// Validates internal consistency of the bundle metadata.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError::InvalidMetadata`] if shapes, scale, channels, or
    /// executable filename are inconsistent.
    pub fn validate(&self) -> Result<(), BundleError> {
        if !matches!(self.scale, 1 | 2 | 4) {
            return Err(BundleError::InvalidMetadata(format!(
                "unsupported scale {} (expected 1, 2, or 4)",
                self.scale
            )));
        }
        if self.channels != 3 {
            return Err(BundleError::InvalidMetadata(format!(
                "unsupported channel count {} (expected 3 for RGB)",
                self.channels
            )));
        }
        if self.tile_height == 0 || self.tile_width == 0 {
            return Err(BundleError::InvalidMetadata(format!(
                "tile dimensions must be positive, got {}x{}",
                self.tile_height, self.tile_width
            )));
        }
        let expected_in = [1, self.tile_height, self.tile_width, self.channels];
        if self.input_shape != expected_in {
            return Err(BundleError::InvalidMetadata(format!(
                "input_shape {:?} does not match expected {:?}",
                self.input_shape, expected_in
            )));
        }
        let expected_out = [
            1,
            self.tile_height * self.scale,
            self.tile_width * self.scale,
            self.channels,
        ];
        if self.output_shape != expected_out {
            return Err(BundleError::InvalidMetadata(format!(
                "output_shape {:?} does not match expected {:?}",
                self.output_shape, expected_out
            )));
        }
        let exe_path = Path::new(&self.executable_filename);
        if self.executable_filename.is_empty()
            || exe_path
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(BundleError::InvalidMetadata(format!(
                "invalid executable_filename {:?}",
                self.executable_filename
            )));
        }
        Ok(())
    }

    /// Returns the input dimensions as `i64` for PJRT buffer creation.
    #[must_use]
    pub fn input_dims_i64(&self) -> [i64; 4] {
        self.input_shape.map(|d| d as i64)
    }

    /// Returns the output dimensions as `i64`.
    #[must_use]
    pub fn output_dims_i64(&self) -> [i64; 4] {
        self.output_shape.map(|d| d as i64)
    }
}

/// Errors encountered when loading or validating a PJRT AOT bundle directory.
#[derive(Debug, Error)]
pub enum BundleError {
    /// I/O error reading `metadata.json` or the serialized executable.
    #[error("failed to read bundle file `{path}`: {source}")]
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },

    /// `metadata.json` could not be parsed as JSON matching [`BundleMetadata`].
    #[error("failed to parse metadata.json: {0}")]
    Json(#[from] serde_json::Error),

    /// Metadata fields failed consistency checks.
    #[error("invalid bundle metadata: {0}")]
    InvalidMetadata(String),

    /// The serialized executable file was empty.
    #[error("serialized PJRT executable `{0}` is empty")]
    EmptyExecutable(String),
}

/// Loaded PJRT AOT bundle containing validated metadata and raw executable bytes.
#[derive(Debug, Clone)]
pub struct PjrtBundle {
    /// Validated bundle metadata.
    pub metadata: BundleMetadata,
    /// Raw serialized PJRT executable bytes accepted by `PJRT_Executable_DeserializeAndLoad`.
    pub executable_bytes: Vec<u8>,
}

impl PjrtBundle {
    /// Loads `metadata.json` and the referenced serialized PJRT executable from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`BundleError`] if either file is missing, unreadable, malformed, or empty.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, BundleError> {
        let dir = dir.as_ref();
        let meta_path = dir.join("metadata.json");
        let meta_text = fs::read_to_string(&meta_path).map_err(|source| BundleError::Io {
            path: meta_path.display().to_string(),
            source,
        })?;
        let metadata: BundleMetadata = serde_json::from_str(&meta_text)?;
        metadata.validate()?;

        let exe_path = dir.join(&metadata.executable_filename);
        let executable_bytes = fs::read(&exe_path).map_err(|source| BundleError::Io {
            path: exe_path.display().to_string(),
            source,
        })?;
        if executable_bytes.is_empty() {
            return Err(BundleError::EmptyExecutable(exe_path.display().to_string()));
        }

        Ok(Self {
            metadata,
            executable_bytes,
        })
    }
}
