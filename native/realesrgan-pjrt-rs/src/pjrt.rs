//! Safe RAII wrappers around the `OpenXLA` PJRT C API.

use std::ffi::{c_char, c_void};
use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::Arc;

use libloading::Library;
use thiserror::Error;

use crate::ffi::{
    GetPjrtApiFn, PJRT_Api, PJRT_Buffer, PJRT_Buffer_Destroy_Args,
    PJRT_Buffer_Destroy_Args_STRUCT_SIZE, PJRT_Buffer_Dimensions_Args,
    PJRT_Buffer_Dimensions_Args_STRUCT_SIZE, PJRT_Buffer_ElementType_Args,
    PJRT_Buffer_ElementType_Args_STRUCT_SIZE, PJRT_Buffer_ToHostBuffer_Args,
    PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE, PJRT_Buffer_Type, PJRT_Client,
    PJRT_Client_AddressableDevices_Args, PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
    PJRT_Client_BufferFromHostBuffer_Args, PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
    PJRT_Client_Create_Args, PJRT_Client_Create_Args_STRUCT_SIZE, PJRT_Client_Destroy_Args,
    PJRT_Client_Destroy_Args_STRUCT_SIZE, PJRT_Client_PlatformName_Args,
    PJRT_Client_PlatformName_Args_STRUCT_SIZE, PJRT_Device, PJRT_Device_GetDescription_Args,
    PJRT_Device_GetDescription_Args_STRUCT_SIZE, PJRT_DeviceDescription_ToString_Args,
    PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE, PJRT_Error, PJRT_Error_Code,
    PJRT_Error_Destroy_Args, PJRT_Error_Destroy_Args_STRUCT_SIZE, PJRT_Error_GetCode_Args,
    PJRT_Error_GetCode_Args_STRUCT_SIZE, PJRT_Error_Message_Args,
    PJRT_Error_Message_Args_STRUCT_SIZE, PJRT_Event, PJRT_Event_Await_Args,
    PJRT_Event_Await_Args_STRUCT_SIZE, PJRT_Event_Destroy_Args,
    PJRT_Event_Destroy_Args_STRUCT_SIZE, PJRT_Executable_DeserializeAndLoad_Args,
    PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE, PJRT_ExecuteOptions,
    PJRT_ExecuteOptions_STRUCT_SIZE, PJRT_HostBufferSemantics, PJRT_LoadedExecutable,
    PJRT_LoadedExecutable_Delete_Args, PJRT_LoadedExecutable_Delete_Args_STRUCT_SIZE,
    PJRT_LoadedExecutable_Destroy_Args, PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
    PJRT_LoadedExecutable_Execute_Args, PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
    PJRT_NamedValue, PJRT_NamedValue_STRUCT_SIZE, PJRT_NamedValue_Type, PJRT_NamedValue_Value,
    PJRT_Plugin_Initialize_Args, PJRT_Plugin_Initialize_Args_STRUCT_SIZE,
};

/// Errors returned by PJRT plugin loading, client initialization, and execution.
#[derive(Debug, Error)]
pub enum PjrtError {
    /// Failed to load the PJRT plugin shared library or resolve `GetPjrtApi`.
    #[error("failed to load PJRT plugin: {0}")]
    LibraryLoad(#[from] libloading::Error),

    /// Plugin returned a null `PJRT_Api` pointer or an incompatible ABI version/size.
    #[error("incompatible PJRT plugin ABI: {0}")]
    IncompatibleAbi(String),

    /// A required PJRT function pointer was null in `PJRT_Api`.
    #[error("PJRT plugin missing required function `{0}`")]
    MissingFunction(&'static str),

    /// The PJRT plugin returned an error status.
    #[error("PJRT error ({code}): {message}")]
    Api {
        /// Status code reported by `PJRT_Error_GetCode`.
        code: PjrtErrorCode,
        /// Human-readable error message from `PJRT_Error_Message`.
        message: String,
    },

    /// No addressable accelerator device was reported by the PJRT client.
    #[error("PJRT client reported no addressable devices")]
    NoAddressableDevices,

    /// Host buffer byte length did not match the declared tensor shape and element type.
    #[error("host buffer byte length mismatch: expected {expected} bytes, got {actual}")]
    BufferSizeMismatch {
        /// Expected byte count (`product(dims) * elem_size`).
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },

    /// A tensor dimension was negative or overflowed `usize`.
    #[error("invalid tensor dimensions: {0:?}")]
    InvalidDimensions(Vec<i64>),
}

/// PJRT status code mirroring `PJRT_Error_Code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PjrtErrorCode {
    Ok,
    Cancelled,
    Unknown,
    InvalidArgument,
    DeadlineExceeded,
    NotFound,
    AlreadyExists,
    PermissionDenied,
    ResourceExhausted,
    FailedPrecondition,
    Aborted,
    OutOfRange,
    Unimplemented,
    Internal,
    Unavailable,
    DataLoss,
    Unauthenticated,
}

impl fmt::Display for PjrtErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl From<PJRT_Error_Code> for PjrtErrorCode {
    fn from(code: PJRT_Error_Code) -> Self {
        match code {
            PJRT_Error_Code::OK => Self::Ok,
            PJRT_Error_Code::CANCELLED => Self::Cancelled,
            PJRT_Error_Code::UNKNOWN => Self::Unknown,
            PJRT_Error_Code::INVALID_ARGUMENT => Self::InvalidArgument,
            PJRT_Error_Code::DEADLINE_EXCEEDED => Self::DeadlineExceeded,
            PJRT_Error_Code::NOT_FOUND => Self::NotFound,
            PJRT_Error_Code::ALREADY_EXISTS => Self::AlreadyExists,
            PJRT_Error_Code::PERMISSION_DENIED => Self::PermissionDenied,
            PJRT_Error_Code::RESOURCE_EXHAUSTED => Self::ResourceExhausted,
            PJRT_Error_Code::FAILED_PRECONDITION => Self::FailedPrecondition,
            PJRT_Error_Code::ABORTED => Self::Aborted,
            PJRT_Error_Code::OUT_OF_RANGE => Self::OutOfRange,
            PJRT_Error_Code::UNIMPLEMENTED => Self::Unimplemented,
            PJRT_Error_Code::INTERNAL => Self::Internal,
            PJRT_Error_Code::UNAVAILABLE => Self::Unavailable,
            PJRT_Error_Code::DATA_LOSS => Self::DataLoss,
            PJRT_Error_Code::UNAUTHENTICATED => Self::Unauthenticated,
        }
    }
}

/// Supported floating-point element types for PJRT device buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferType {
    /// IEEE 754 binary16 (`float16`).
    F16,
    /// IEEE 754 binary32 (`float32`).
    F32,
    /// Brain floating-point 16 (`bfloat16`).
    BF16,
}

impl BufferType {
    /// Size of a single element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
        }
    }

    pub(crate) const fn to_ffi(self) -> PJRT_Buffer_Type {
        match self {
            Self::F16 => PJRT_Buffer_Type::F16,
            Self::F32 => PJRT_Buffer_Type::F32,
            Self::BF16 => PJRT_Buffer_Type::BF16,
        }
    }

    pub(crate) const fn from_ffi(ty: PJRT_Buffer_Type) -> Option<Self> {
        match ty {
            PJRT_Buffer_Type::F16 => Some(Self::F16),
            PJRT_Buffer_Type::F32 => Some(Self::F32),
            PJRT_Buffer_Type::BF16 => Some(Self::BF16),
            _ => None,
        }
    }
}

/// PJRT API version reported by `PJRT_Api.pjrt_api_version`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PjrtApiVersion {
    /// Major API version (0 for `OpenXLA` v0.x).
    pub major: i32,
    /// Minor API version.
    pub minor: i32,
}

impl fmt::Display for PjrtApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Options passed to `PJRT_Client_Create`.
#[derive(Debug, Clone)]
pub struct ClientOptions {
    /// Platform name option (e.g. `"cuda"`).
    pub platform_name: String,
    /// GPU allocator strategy (`"default"`, `"bfc"`, `"cuda_async"`, or `"platform"`).
    pub allocator: String,
    /// Whether XLA should preallocate most of GPU VRAM on client startup.
    pub preallocate: bool,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            platform_name: "cuda".to_owned(),
            allocator: "default".to_owned(),
            preallocate: false,
        }
    }
}

struct PluginInner {
    // Keep preloaded NVIDIA shared libraries alive for the plugin's lifetime.
    _preloaded_libs: Vec<Library>,
    // Keep the plugin library alive while `api` is referenced.
    _library: Library,
    api: *const PJRT_Api,
    version: PjrtApiVersion,
    reported_struct_size: usize,
}

// SAFETY: `PJRT_Api` is a static immutable function-pointer table exported by the
// loaded plugin library; it is safe to share across threads.
unsafe impl Send for PluginInner {}
// SAFETY: All function pointers in `PJRT_Api` are read-only once loaded.
unsafe impl Sync for PluginInner {}

impl PluginInner {
    #[inline]
    fn api(&self) -> &PJRT_Api {
        // SAFETY: `self.api` was validated non-null with `struct_size >= size_of::<PJRT_Api>()`
        // during `PjrtPlugin::load` and remains valid for the lifetime of `self._library`.
        unsafe { &*self.api }
    }

    fn check_error(&self, err: *mut PJRT_Error) -> Result<(), PjrtError> {
        if err.is_null() {
            return Ok(());
        }
        let api = self.api();

        let message = if let Some(msg_fn) = api.PJRT_Error_Message {
            let mut msg_args = PJRT_Error_Message_Args {
                struct_size: PJRT_Error_Message_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                error: err,
                message: ptr::null(),
                message_size: 0,
            };
            // SAFETY: `err` is non-null and valid until `PJRT_Error_Destroy` below.
            unsafe { msg_fn(&raw mut msg_args) };
            if msg_args.message.is_null() || msg_args.message_size == 0 {
                String::new()
            } else {
                // SAFETY: `PJRT_Error_Message` guarantees `message` points to
                // `message_size` valid bytes for the lifetime of `err`.
                let bytes = unsafe {
                    slice::from_raw_parts(msg_args.message.cast::<u8>(), msg_args.message_size)
                };
                String::from_utf8_lossy(bytes).into_owned()
            }
        } else {
            String::from("<unavailable>")
        };

        let code = if let Some(code_fn) = api.PJRT_Error_GetCode {
            let mut code_args = PJRT_Error_GetCode_Args {
                struct_size: PJRT_Error_GetCode_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                error: err,
                code: PJRT_Error_Code::UNKNOWN,
            };
            // SAFETY: `err` is non-null and valid.
            let code_err = unsafe { code_fn(&raw mut code_args) };
            if code_err.is_null() {
                PjrtErrorCode::from(code_args.code)
            } else {
                self.destroy_error(code_err);
                PjrtErrorCode::Unknown
            }
        } else {
            PjrtErrorCode::Unknown
        };

        self.destroy_error(err);
        Err(PjrtError::Api { code, message })
    }

    fn destroy_error(&self, err: *mut PJRT_Error) {
        if err.is_null() {
            return;
        }
        if let Some(destroy_fn) = self.api().PJRT_Error_Destroy {
            let mut args = PJRT_Error_Destroy_Args {
                struct_size: PJRT_Error_Destroy_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                error: err,
            };
            // SAFETY: `err` is an owned non-null `PJRT_Error*` not yet destroyed.
            unsafe { destroy_fn(&raw mut args) };
        }
    }

    fn await_and_destroy_event(&self, event: *mut PJRT_Event) -> Result<(), PjrtError> {
        if event.is_null() {
            return Ok(());
        }
        let guard = EventGuard {
            plugin: self,
            raw: event,
        };
        let await_fn = self
            .api()
            .PJRT_Event_Await
            .ok_or(PjrtError::MissingFunction("PJRT_Event_Await"))?;
        let mut args = PJRT_Event_Await_Args {
            struct_size: PJRT_Event_Await_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            event: guard.raw,
        };
        // SAFETY: `guard.raw` is a valid non-null `PJRT_Event*` destroyed on guard drop.
        let err = unsafe { await_fn(&raw mut args) };
        self.check_error(err)
    }
}

struct EventGuard<'a> {
    plugin: &'a PluginInner,
    raw: *mut PJRT_Event,
}

impl Drop for EventGuard<'_> {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Some(destroy_fn) = self.plugin.api().PJRT_Event_Destroy {
            let mut args = PJRT_Event_Destroy_Args {
                struct_size: PJRT_Event_Destroy_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                event: self.raw,
            };
            // SAFETY: `self.raw` is an owned non-null `PJRT_Event*`.
            let err = unsafe { destroy_fn(&raw mut args) };
            self.plugin.destroy_error(err);
        }
    }
}

/// Preloads sibling NVIDIA CUDA/cuDNN/NCCL libraries when `plugin_path` lives
/// inside a Python `site-packages/jax_plugins/xla_cuda*/` tree.
#[cfg(unix)]
fn preload_sibling_nvidia_libs(plugin_path: &Path) -> Vec<Library> {
    use libloading::os::unix::{Library as UnixLibrary, RTLD_GLOBAL, RTLD_LAZY};

    let Some(site_packages) = plugin_path
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
    else {
        return Vec::new();
    };
    let nvidia_dir = site_packages.join("nvidia");
    if !nvidia_dir.is_dir() {
        return Vec::new();
    }

    let candidates: &[(&str, &[&str])] = &[
        ("cu13", &["libcudart.so.13", "libnvrtc.so.13"]),
        ("cu13", &["libcublas.so.13", "libcublasLt.so.13"]),
        ("nccl", &["libnccl.so.2"]),
        (
            "cu13",
            &[
                "libcupti.so.13",
                "libcusparse.so.12",
                "libcusolver.so.12",
                "libcufft.so.12",
            ],
        ),
        ("nvshmem", &["libnvshmem_host.so.3"]),
        ("cudnn", &["libcudnn.so.9"]),
    ];

    let mut loaded = Vec::new();
    for (subdir, libs) in candidates {
        let lib_dir = nvidia_dir.join(subdir).join("lib");
        for lib_name in *libs {
            let candidate = lib_dir.join(lib_name);
            if candidate.is_file() {
                // SAFETY: Loading standard NVIDIA CUDA/cuDNN runtime libraries with
                // `RTLD_LAZY | RTLD_GLOBAL` exposes their symbols to `xla_cuda_plugin.so`.
                if let Ok(lib) = unsafe {
                    UnixLibrary::open(Some(&candidate), RTLD_LAZY | RTLD_GLOBAL).map(Library::from)
                } {
                    loaded.push(lib);
                }
            }
        }
    }
    loaded
}

#[cfg(not(unix))]
fn preload_sibling_nvidia_libs(_plugin_path: &Path) -> Vec<Library> {
    Vec::new()
}

/// Loaded PJRT C API plugin shared library.
pub struct PjrtPlugin {
    inner: Arc<PluginInner>,
}

impl fmt::Debug for PjrtPlugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtPlugin")
            .field("version", &self.inner.version)
            .field("struct_size", &self.inner.reported_struct_size)
            .finish()
    }
}

impl PjrtPlugin {
    /// Loads a PJRT plugin shared library (such as `xla_cuda_plugin.so`), verifies
    /// its ABI version and struct size, and calls `PJRT_Plugin_Initialize`.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if the shared library cannot be loaded, `GetPjrtApi`
    /// is missing or returns an incompatible ABI table, or `PJRT_Plugin_Initialize`
    /// fails.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, PjrtError> {
        let path = path.as_ref();
        let preloaded_libs = preload_sibling_nvidia_libs(path);

        // SAFETY: `Library::new` executes the shared library's constructors. The caller
        // provides the path to a trusted XLA PJRT plugin shared library.
        let library = unsafe { Library::new(path)? };

        // SAFETY: `GetPjrtApi` is the documented C entry point exported by PJRT plugins.
        let get_api: libloading::Symbol<'_, GetPjrtApiFn> = unsafe { library.get(b"GetPjrtApi")? };
        // SAFETY: `GetPjrtApi` takes no arguments and returns a static `const PJRT_Api*`.
        let api_ptr = unsafe { get_api() };
        if api_ptr.is_null() {
            return Err(PjrtError::IncompatibleAbi(
                "GetPjrtApi() returned null".to_owned(),
            ));
        }

        // Read the prefix `struct_size` before dereferencing the full `PJRT_Api` struct.
        // SAFETY: `api_ptr` is non-null and its first field is `size_t struct_size`.
        let reported_struct_size = unsafe { (*api_ptr).struct_size };
        let required_size = size_of::<PJRT_Api>();
        if reported_struct_size < required_size {
            return Err(PjrtError::IncompatibleAbi(format!(
                "PJRT_Api.struct_size ({reported_struct_size}) is smaller than required ({required_size})"
            )));
        }

        // SAFETY: `reported_struct_size >= size_of::<PJRT_Api>()`, so reading
        // `pjrt_api_version` is within bounds.
        let raw_version = unsafe { (*api_ptr).pjrt_api_version };
        let version = PjrtApiVersion {
            major: raw_version.major_version,
            minor: raw_version.minor_version,
        };
        if version.major != 0 {
            return Err(PjrtError::IncompatibleAbi(format!(
                "unsupported PJRT API major version {version} (expected 0.x)"
            )));
        }

        let inner = Arc::new(PluginInner {
            _preloaded_libs: preloaded_libs,
            _library: library,
            api: api_ptr,
            version,
            reported_struct_size,
        });

        let init_fn = inner
            .api()
            .PJRT_Plugin_Initialize
            .ok_or(PjrtError::MissingFunction("PJRT_Plugin_Initialize"))?;
        let mut init_args = PJRT_Plugin_Initialize_Args {
            struct_size: PJRT_Plugin_Initialize_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
        };
        // SAFETY: `init_args` is properly initialized with its exact `struct_size`.
        let err = unsafe { init_fn(&raw mut init_args) };
        inner.check_error(err)?;

        Ok(Self { inner })
    }

    /// Returns the PJRT API version reported by the plugin.
    #[must_use]
    pub fn api_version(&self) -> PjrtApiVersion {
        self.inner.version
    }

    /// Returns the `PJRT_Api.struct_size` reported by the plugin in bytes.
    #[must_use]
    pub fn reported_struct_size(&self) -> usize {
        self.inner.reported_struct_size
    }

    /// Creates a [`PjrtClient`] configured with `options`.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if `PJRT_Client_Create` fails or no addressable devices
    /// are available.
    pub fn create_client(&self, options: &ClientOptions) -> Result<PjrtClient, PjrtError> {
        let create_fn = self
            .inner
            .api()
            .PJRT_Client_Create
            .ok_or(PjrtError::MissingFunction("PJRT_Client_Create"))?;

        let named_options = [
            named_string("platform_name", &options.platform_name),
            named_string("allocator", &options.allocator),
            named_bool("preallocate", options.preallocate),
        ];

        let mut args = PJRT_Client_Create_Args {
            struct_size: PJRT_Client_Create_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            create_options: named_options.as_ptr(),
            num_options: named_options.len(),
            kv_get_callback: None,
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: None,
            kv_put_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
            kv_try_get_callback: None,
            kv_try_get_user_arg: ptr::null_mut(),
        };

        // SAFETY: `named_options` and all referenced string slices remain alive for the
        // entire duration of `PJRT_Client_Create`.
        let err = unsafe { create_fn(&raw mut args) };
        self.inner.check_error(err)?;

        if args.client.is_null() {
            return Err(PjrtError::IncompatibleAbi(
                "PJRT_Client_Create succeeded with null client".to_owned(),
            ));
        }

        let client_inner = Arc::new(ClientInner {
            plugin: Arc::clone(&self.inner),
            raw: args.client,
        });

        let devices = query_addressable_devices(&client_inner)?;
        let default_device = *devices.first().ok_or(PjrtError::NoAddressableDevices)?;

        Ok(PjrtClient {
            inner: client_inner,
            default_device,
        })
    }
}

fn named_string(name: &str, value: &str) -> PJRT_NamedValue {
    PJRT_NamedValue {
        struct_size: PJRT_NamedValue_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        name: name.as_ptr().cast::<c_char>(),
        name_size: name.len(),
        value_type: PJRT_NamedValue_Type::kString,
        value: PJRT_NamedValue_Value {
            string_value: value.as_ptr().cast::<c_char>(),
        },
        value_size: value.len(),
    }
}

fn named_bool(name: &str, value: bool) -> PJRT_NamedValue {
    PJRT_NamedValue {
        struct_size: PJRT_NamedValue_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        name: name.as_ptr().cast::<c_char>(),
        name_size: name.len(),
        value_type: PJRT_NamedValue_Type::kBool,
        value: PJRT_NamedValue_Value { bool_value: value },
        value_size: 1,
    }
}

struct ClientInner {
    plugin: Arc<PluginInner>,
    raw: *mut PJRT_Client,
}

// SAFETY: `PJRT_Client` is documented thread-safe in OpenXLA PJRT.
unsafe impl Send for ClientInner {}
// SAFETY: `PJRT_Client` operations are synchronized by the XLA runtime.
unsafe impl Sync for ClientInner {}

impl Drop for ClientInner {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Some(destroy_fn) = self.plugin.api().PJRT_Client_Destroy {
            let mut args = PJRT_Client_Destroy_Args {
                struct_size: PJRT_Client_Destroy_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                client: self.raw,
            };
            // SAFETY: `ClientInner` is dropped only after all executables and buffers
            // holding `Arc<ClientInner>` have been dropped.
            let err = unsafe { destroy_fn(&raw mut args) };
            self.plugin.destroy_error(err);
        }
    }
}

fn query_addressable_devices(client: &ClientInner) -> Result<Vec<*mut PJRT_Device>, PjrtError> {
    let devices_fn = client
        .plugin
        .api()
        .PJRT_Client_AddressableDevices
        .ok_or(PjrtError::MissingFunction("PJRT_Client_AddressableDevices"))?;
    let mut args = PJRT_Client_AddressableDevices_Args {
        struct_size: PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        client: client.raw,
        addressable_devices: ptr::null(),
        num_addressable_devices: 0,
    };
    // SAFETY: `client.raw` is a valid `PJRT_Client*`.
    let err = unsafe { devices_fn(&raw mut args) };
    client.plugin.check_error(err)?;

    if args.addressable_devices.is_null() || args.num_addressable_devices == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: `addressable_devices` points to `num_addressable_devices` valid pointers
    // owned by `client.raw`.
    let slice =
        unsafe { slice::from_raw_parts(args.addressable_devices, args.num_addressable_devices) };
    Ok(slice.to_vec())
}

/// Active PJRT client bound to a GPU/accelerator plugin.
pub struct PjrtClient {
    inner: Arc<ClientInner>,
    default_device: *mut PJRT_Device,
}

// SAFETY: `PJRT_Device*` is owned by `ClientInner` and safe to send with `Arc<ClientInner>`.
unsafe impl Send for PjrtClient {}

impl fmt::Debug for PjrtClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtClient")
            .field("platform", &self.platform_name().ok())
            .field("device", &self.default_device_description().ok())
            .finish()
    }
}

impl PjrtClient {
    /// Returns the platform name reported by the PJRT client (e.g. `"cuda"`).
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if `PJRT_Client_PlatformName` is unavailable or fails.
    pub fn platform_name(&self) -> Result<String, PjrtError> {
        let name_fn = self
            .inner
            .plugin
            .api()
            .PJRT_Client_PlatformName
            .ok_or(PjrtError::MissingFunction("PJRT_Client_PlatformName"))?;
        let mut args = PJRT_Client_PlatformName_Args {
            struct_size: PJRT_Client_PlatformName_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            client: self.inner.raw,
            platform_name: ptr::null(),
            platform_name_size: 0,
        };
        // SAFETY: `self.inner.raw` is a valid `PJRT_Client*`.
        let err = unsafe { name_fn(&raw mut args) };
        self.inner.plugin.check_error(err)?;
        if args.platform_name.is_null() || args.platform_name_size == 0 {
            return Ok(String::new());
        }
        // SAFETY: `platform_name` has the lifetime of `client` and length `platform_name_size`.
        let bytes = unsafe {
            slice::from_raw_parts(args.platform_name.cast::<u8>(), args.platform_name_size)
        };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Returns a human-readable description of the default addressable device.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if the device description query fails.
    pub fn default_device_description(&self) -> Result<String, PjrtError> {
        let get_desc_fn = self
            .inner
            .plugin
            .api()
            .PJRT_Device_GetDescription
            .ok_or(PjrtError::MissingFunction("PJRT_Device_GetDescription"))?;
        let mut desc_args = PJRT_Device_GetDescription_Args {
            struct_size: PJRT_Device_GetDescription_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            device: self.default_device,
            device_description: ptr::null_mut(),
        };
        // SAFETY: `self.default_device` is owned by `self.inner.raw`.
        let err = unsafe { get_desc_fn(&raw mut desc_args) };
        self.inner.plugin.check_error(err)?;

        let to_str_fn = self
            .inner
            .plugin
            .api()
            .PJRT_DeviceDescription_ToString
            .ok_or(PjrtError::MissingFunction(
                "PJRT_DeviceDescription_ToString",
            ))?;
        let mut str_args = PJRT_DeviceDescription_ToString_Args {
            struct_size: PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            device_description: desc_args.device_description,
            to_string: ptr::null(),
            to_string_size: 0,
        };
        // SAFETY: `device_description` is owned by the device and valid for `self.inner`.
        let err = unsafe { to_str_fn(&raw mut str_args) };
        self.inner.plugin.check_error(err)?;

        if str_args.to_string.is_null() || str_args.to_string_size == 0 {
            return Ok(String::new());
        }
        // SAFETY: `to_string` points to `to_string_size` valid bytes.
        let bytes = unsafe {
            slice::from_raw_parts(str_args.to_string.cast::<u8>(), str_args.to_string_size)
        };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Deserializes and loads a pre-compiled PJRT executable blob directly onto the device.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if deserialization fails or the executable is incompatible
    /// with the active device/plugin.
    pub fn deserialize_and_load(&self, serialized: &[u8]) -> Result<PjrtExecutable, PjrtError> {
        let load_fn = self
            .inner
            .plugin
            .api()
            .PJRT_Executable_DeserializeAndLoad
            .ok_or(PjrtError::MissingFunction(
                "PJRT_Executable_DeserializeAndLoad",
            ))?;

        let mut args = PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            client: self.inner.raw,
            serialized_executable: serialized.as_ptr().cast::<c_char>(),
            serialized_executable_size: serialized.len(),
            loaded_executable: ptr::null_mut(),
            overridden_serialized_compile_options: ptr::null(),
            overridden_serialized_compile_options_size: 0,
        };

        // SAFETY: `serialized` remains valid for the duration of the FFI call.
        let err = unsafe { load_fn(&raw mut args) };
        self.inner.plugin.check_error(err)?;

        if args.loaded_executable.is_null() {
            return Err(PjrtError::IncompatibleAbi(
                "PJRT_Executable_DeserializeAndLoad succeeded with null executable".to_owned(),
            ));
        }

        Ok(PjrtExecutable {
            inner: Arc::new(ExecutableInner {
                client: Arc::clone(&self.inner),
                raw: args.loaded_executable,
            }),
        })
    }

    /// Transfers a dense row-major host byte slice to a device [`PjrtBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if `dims` are invalid, `bytes.len()` does not match
    /// `product(dims) * dtype.byte_size()`, or the host-to-device transfer fails.
    pub fn buffer_from_host_bytes(
        &self,
        bytes: &[u8],
        dtype: BufferType,
        dims: &[i64],
    ) -> Result<PjrtBuffer, PjrtError> {
        let expected_elems = checked_element_count(dims)?;
        let expected_bytes = expected_elems
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| PjrtError::InvalidDimensions(dims.to_vec()))?;
        if bytes.len() != expected_bytes {
            return Err(PjrtError::BufferSizeMismatch {
                expected: expected_bytes,
                actual: bytes.len(),
            });
        }

        let transfer_fn = self
            .inner
            .plugin
            .api()
            .PJRT_Client_BufferFromHostBuffer
            .ok_or(PjrtError::MissingFunction(
                "PJRT_Client_BufferFromHostBuffer",
            ))?;

        let mut args = PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            client: self.inner.raw,
            data: bytes.as_ptr().cast::<c_void>(),
            buffer_type: dtype.to_ffi(),
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: PJRT_HostBufferSemantics::kImmutableUntilTransferCompletes,
            device: self.default_device,
            memory: ptr::null_mut(),
            device_layout: ptr::null_mut(),
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };

        // SAFETY: `bytes` and `dims` are valid and immutable until `done_with_host_buffer`
        // completes below, and `bytes.len() == expected_bytes`.
        let err = unsafe { transfer_fn(&raw mut args) };
        let transfer_res = self.inner.plugin.check_error(err);
        let event_res = self
            .inner
            .plugin
            .await_and_destroy_event(args.done_with_host_buffer);

        transfer_res?;
        event_res?;

        if args.buffer.is_null() {
            return Err(PjrtError::IncompatibleAbi(
                "PJRT_Client_BufferFromHostBuffer succeeded with null buffer".to_owned(),
            ));
        }

        Ok(PjrtBuffer {
            client: Arc::clone(&self.inner),
            raw: args.buffer,
        })
    }
}

fn checked_element_count(dims: &[i64]) -> Result<usize, PjrtError> {
    let mut total: usize = 1;
    for &d in dims {
        let dim = usize::try_from(d).map_err(|_| PjrtError::InvalidDimensions(dims.to_vec()))?;
        total = total
            .checked_mul(dim)
            .ok_or_else(|| PjrtError::InvalidDimensions(dims.to_vec()))?;
    }
    Ok(total)
}

struct ExecutableInner {
    client: Arc<ClientInner>,
    raw: *mut PJRT_LoadedExecutable,
}

// SAFETY: `PJRT_LoadedExecutable` is safe to move and share across threads alongside `Arc<ClientInner>`.
unsafe impl Send for ExecutableInner {}
// SAFETY: Concurrent execution of a loaded PJRT executable is thread-safe in OpenXLA PJRT.
unsafe impl Sync for ExecutableInner {}

impl Drop for ExecutableInner {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        let api = self.client.plugin.api();
        if let Some(delete_fn) = api.PJRT_LoadedExecutable_Delete {
            let mut del_args = PJRT_LoadedExecutable_Delete_Args {
                struct_size: PJRT_LoadedExecutable_Delete_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                executable: self.raw,
            };
            // SAFETY: `self.raw` is a valid owned `PJRT_LoadedExecutable*`.
            let err = unsafe { delete_fn(&raw mut del_args) };
            self.client.plugin.destroy_error(err);
        }
        if let Some(destroy_fn) = api.PJRT_LoadedExecutable_Destroy {
            let mut args = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                executable: self.raw,
            };
            // SAFETY: `self.raw` is a valid owned `PJRT_LoadedExecutable*` not yet destroyed.
            let err = unsafe { destroy_fn(&raw mut args) };
            self.client.plugin.destroy_error(err);
        }
    }
}

/// Loaded PJRT executable ready for synchronous or asynchronous single-input/single-output execution.
pub struct PjrtExecutable {
    inner: Arc<ExecutableInner>,
}

impl fmt::Debug for PjrtExecutable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtExecutable")
            .field("raw", &self.inner.raw)
            .finish_non_exhaustive()
    }
}

/// In-flight asynchronous PJRT execution handle.
///
/// Retains ownership of the input buffer and executable until execution completes.
/// Dropping a `PendingExecution` without calling [`Self::await_output`] awaits and
/// destroys the completion event before releasing device buffers.
pub struct PendingExecution {
    executable: Arc<ExecutableInner>,
    // Kept alive until `complete_event` finishes so device reads remain valid.
    _input: PjrtBuffer,
    output: Option<PjrtBuffer>,
    complete_event: *mut PJRT_Event,
}

// SAFETY: All owned PJRT handles are safe to move across threads alongside `Arc<ExecutableInner>`.
unsafe impl Send for PendingExecution {}

impl fmt::Debug for PendingExecution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingExecution")
            .field("pending", &(!self.complete_event.is_null()))
            .finish_non_exhaustive()
    }
}

impl Drop for PendingExecution {
    fn drop(&mut self) {
        if !self.complete_event.is_null() {
            let event = std::mem::replace(&mut self.complete_event, ptr::null_mut());
            let _ = self.executable.client.plugin.await_and_destroy_event(event);
        }
    }
}

impl PendingExecution {
    /// Awaits completion of the in-flight execution and returns the output [`PjrtBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if awaiting device completion fails.
    pub fn await_output(mut self) -> Result<PjrtBuffer, PjrtError> {
        let event = std::mem::replace(&mut self.complete_event, ptr::null_mut());
        self.executable
            .client
            .plugin
            .await_and_destroy_event(event)?;
        self.output.take().ok_or_else(|| {
            PjrtError::IncompatibleAbi(
                "PendingExecution missing output buffer after completion".to_owned(),
            )
        })
    }
}

impl PjrtExecutable {
    fn launch_single_raw(
        &self,
        input_raw: *mut PJRT_Buffer,
    ) -> Result<(PjrtBuffer, *mut PJRT_Event), PjrtError> {
        let exec_fn = self
            .inner
            .client
            .plugin
            .api()
            .PJRT_LoadedExecutable_Execute
            .ok_or(PjrtError::MissingFunction("PJRT_LoadedExecutable_Execute"))?;

        let mut options = PJRT_ExecuteOptions {
            struct_size: PJRT_ExecuteOptions_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null_mut(),
            recv_callbacks: ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
            call_location: ptr::null(),
            num_tasks: 0,
            task_ids: ptr::null_mut(),
            incarnation_ids: ptr::null_mut(),
        };

        let device_inputs: [*mut PJRT_Buffer; 1] = [input_raw];
        let argument_lists: [*const *mut PJRT_Buffer; 1] = [device_inputs.as_ptr()];

        let mut device_outputs: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
        let output_lists: [*mut *mut PJRT_Buffer; 1] = [device_outputs.as_mut_ptr()];

        let mut complete_events: [*mut PJRT_Event; 1] = [ptr::null_mut()];

        let mut args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            executable: self.inner.raw,
            options: &raw mut options,
            argument_lists: argument_lists.as_ptr(),
            num_devices: 1,
            num_args: 1,
            output_lists: output_lists.as_ptr(),
            device_complete_events: complete_events.as_mut_ptr(),
            execute_device: ptr::null_mut(),
        };

        // SAFETY: All pointer arrays have length matching `num_devices = 1`, `num_args = 1`,
        // and `options` stays alive for the duration of `PJRT_LoadedExecutable_Execute`.
        let err = unsafe { exec_fn(&raw mut args) };
        if let Err(e) = self.inner.client.plugin.check_error(err) {
            let _ = self
                .inner
                .client
                .plugin
                .await_and_destroy_event(complete_events[0]);
            if !device_outputs[0].is_null() {
                drop(PjrtBuffer {
                    client: Arc::clone(&self.inner.client),
                    raw: device_outputs[0],
                });
            }
            return Err(e);
        }

        if device_outputs[0].is_null() {
            let event_res = self
                .inner
                .client
                .plugin
                .await_and_destroy_event(complete_events[0]);
            event_res?;
            return Err(PjrtError::IncompatibleAbi(
                "PJRT_LoadedExecutable_Execute produced null output buffer".to_owned(),
            ));
        }

        let output = PjrtBuffer {
            client: Arc::clone(&self.inner.client),
            raw: device_outputs[0],
        };
        Ok((output, complete_events[0]))
    }

    /// Executes the loaded executable on a single device with one input buffer and
    /// awaits completion, returning the single output [`PjrtBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if execution or device synchronization fails.
    pub fn execute_single(&self, input: &PjrtBuffer) -> Result<PjrtBuffer, PjrtError> {
        let (output, event) = self.launch_single_raw(input.raw)?;
        self.inner.client.plugin.await_and_destroy_event(event)?;
        Ok(output)
    }

    /// Enqueues asynchronous execution on a single device with one owned input buffer,
    /// returning a [`PendingExecution`] handle without blocking on GPU completion.
    ///
    /// This enables pipelining CPU preprocessing and host-to-device transfers for the
    /// next tile alongside device execution of the current tile.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if launching execution fails.
    pub fn execute_single_async(&self, input: PjrtBuffer) -> Result<PendingExecution, PjrtError> {
        let (output, complete_event) = self.launch_single_raw(input.raw)?;
        Ok(PendingExecution {
            executable: Arc::clone(&self.inner),
            _input: input,
            output: Some(output),
            complete_event,
        })
    }
}

/// Device-resident PJRT tensor buffer with RAII destruction.
pub struct PjrtBuffer {
    client: Arc<ClientInner>,
    raw: *mut PJRT_Buffer,
}

// SAFETY: `PJRT_Buffer` is safe to move across threads alongside `Arc<ClientInner>`.
unsafe impl Send for PjrtBuffer {}

impl fmt::Debug for PjrtBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtBuffer")
            .field("dtype", &self.element_type().ok())
            .field("dims", &self.dimensions().ok())
            .finish()
    }
}

impl Drop for PjrtBuffer {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Some(destroy_fn) = self.client.plugin.api().PJRT_Buffer_Destroy {
            let mut args = PJRT_Buffer_Destroy_Args {
                struct_size: PJRT_Buffer_Destroy_Args_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                buffer: self.raw,
            };
            // SAFETY: `self.raw` is a valid owned `PJRT_Buffer*`.
            let err = unsafe { destroy_fn(&raw mut args) };
            self.client.plugin.destroy_error(err);
        }
    }
}

impl PjrtBuffer {
    /// Returns the element type of this device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if `PJRT_Buffer_ElementType` fails or reports an unsupported dtype.
    pub fn element_type(&self) -> Result<BufferType, PjrtError> {
        let ty_fn = self
            .client
            .plugin
            .api()
            .PJRT_Buffer_ElementType
            .ok_or(PjrtError::MissingFunction("PJRT_Buffer_ElementType"))?;
        let mut args = PJRT_Buffer_ElementType_Args {
            struct_size: PJRT_Buffer_ElementType_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.raw,
            buffer_type: PJRT_Buffer_Type::INVALID,
        };
        // SAFETY: `self.raw` is a valid `PJRT_Buffer*`.
        let err = unsafe { ty_fn(&raw mut args) };
        self.client.plugin.check_error(err)?;
        BufferType::from_ffi(args.buffer_type).ok_or_else(|| {
            PjrtError::IncompatibleAbi(format!(
                "unsupported PJRT buffer type {:?}",
                args.buffer_type
            ))
        })
    }

    fn dims_slice(&self) -> Result<&[i64], PjrtError> {
        let dims_fn = self
            .client
            .plugin
            .api()
            .PJRT_Buffer_Dimensions
            .ok_or(PjrtError::MissingFunction("PJRT_Buffer_Dimensions"))?;
        let mut args = PJRT_Buffer_Dimensions_Args {
            struct_size: PJRT_Buffer_Dimensions_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            buffer: self.raw,
            dims: ptr::null(),
            num_dims: 0,
        };
        // SAFETY: `self.raw` is a valid `PJRT_Buffer*`.
        let err = unsafe { dims_fn(&raw mut args) };
        self.client.plugin.check_error(err)?;
        if args.dims.is_null() || args.num_dims == 0 {
            return Ok(&[]);
        }
        // SAFETY: `dims` has the lifetime of `self.raw` (tied to `&self`) and length `num_dims`.
        Ok(unsafe { slice::from_raw_parts(args.dims, args.num_dims) })
    }

    /// Returns the shape dimensions of this device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if `PJRT_Buffer_Dimensions` fails.
    pub fn dimensions(&self) -> Result<Vec<i64>, PjrtError> {
        Ok(self.dims_slice()?.to_vec())
    }

    /// Returns the dense row-major host byte size (`product(dims) * element_type.byte_size()`).
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if querying the element type or dimensions fails, or if
    /// the tensor dimensions are negative or overflow `usize`.
    pub fn byte_size(&self) -> Result<usize, PjrtError> {
        let dtype = self.element_type()?;
        let dims = self.dims_slice()?;
        let elems = checked_element_count(dims)?;
        elems
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| PjrtError::InvalidDimensions(dims.to_vec()))
    }

    /// Copies the device buffer contents directly into a caller-supplied host buffer
    /// in dense row-major layout without heap allocation.
    ///
    /// Validates `dst.len()` against [`Self::byte_size`] before initiating the transfer,
    /// avoiding an extra `dst = null` `PJRT_Buffer_ToHostBuffer` size query.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError::BufferSizeMismatch`] if `dst.len()` does not match the
    /// expected dense byte size, or [`PjrtError`] if the device-to-host transfer fails.
    pub fn to_host_into(&self, dst: &mut [u8]) -> Result<(), PjrtError> {
        let expected_bytes = self.byte_size()?;
        if dst.len() != expected_bytes {
            return Err(PjrtError::BufferSizeMismatch {
                expected: expected_bytes,
                actual: dst.len(),
            });
        }
        if expected_bytes == 0 {
            return Ok(());
        }

        let to_host_fn = self
            .client
            .plugin
            .api()
            .PJRT_Buffer_ToHostBuffer
            .ok_or(PjrtError::MissingFunction("PJRT_Buffer_ToHostBuffer"))?;

        let mut copy_args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
            extension_start: ptr::null_mut(),
            src: self.raw,
            host_layout: ptr::null_mut(),
            dst: dst.as_mut_ptr().cast::<c_void>(),
            dst_size: dst.len(),
            event: ptr::null_mut(),
        };
        // SAFETY: `dst` is uniquely borrowed with `dst.len() == expected_bytes` and
        // stays alive until `copy_args.event` completes below.
        let err = unsafe { to_host_fn(&raw mut copy_args) };
        let copy_res = self.client.plugin.check_error(err);
        let event_res = self.client.plugin.await_and_destroy_event(copy_args.event);
        copy_res?;
        event_res?;
        Ok(())
    }

    /// Copies the device buffer contents back to host memory in dense row-major layout.
    ///
    /// # Errors
    ///
    /// Returns [`PjrtError`] if the byte size query or device-to-host transfer fails.
    pub fn to_host_bytes(&self) -> Result<Vec<u8>, PjrtError> {
        let mut host = vec![0u8; self.byte_size()?];
        self.to_host_into(&mut host)?;
        Ok(host)
    }
}
