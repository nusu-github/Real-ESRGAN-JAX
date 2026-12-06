"""StableHLO and PJRT AOT export of SR forward passes.

StableHLO exports (:func:`export_sr_model`) are shape-polymorphic, serialized
StableHLO programs with weights embedded as constants that can be reloaded with
:func:`load_exported`.

PJRT AOT bundles (:func:`export_pjrt_bundle`) compile a static tile shape to
raw PJRT executable bytes (``executable.pjrt``) alongside ``metadata.json`` so
native runtimes can load them directly with ``PJRT_Client_DeserializeAndLoad``.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax import export
from jax.typing import DTypeLike

from realesrgan_jax.models import RRDBNet, SRVGGNetCompact

_DEFAULT_PLATFORMS: tuple[str, ...] = ("cpu", "cuda")
_SUPPORTED_PJRT_DTYPES: frozenset[str] = frozenset({"float16", "float32", "bfloat16"})


@dataclass(frozen=True)
class PjrtBundleMetadata:
    """Metadata describing a serialized PJRT AOT executable bundle."""

    model_name: str
    scale: int
    tile_height: int
    tile_width: int
    channels: int
    dtype: str
    input_shape: tuple[int, int, int, int]
    output_shape: tuple[int, int, int, int]
    platform: str
    executable_filename: str = "executable.pjrt"


def default_spatial_multiple(model: nnx.Module) -> int:
    """Return the factor that input height and width must be divisible by.

    ``RRDBNet`` with ``scale=2`` or ``scale=1`` pixel-unshuffles its input by 2 or 4;
    every other supported model accepts any spatial size.
    """
    if isinstance(model, RRDBNet):
        return {4: 1, 2: 2, 1: 4}[model.config.scale]
    return 1


def _input_channels(model: nnx.Module) -> int:
    if isinstance(model, RRDBNet | SRVGGNetCompact):
        return model.config.num_in_ch
    return 3


def export_sr_model(
    model: nnx.Module,
    *,
    batch_size: int | None = None,
    height: int | None = None,
    width: int | None = None,
    spatial_multiple: int | None = None,
    channels: int | None = None,
    dtype: jnp.dtype | None = None,
    platforms: Sequence[str] = _DEFAULT_PLATFORMS,
) -> export.Exported:
    """Export an SR model's forward pass as shape-polymorphic StableHLO.

    Dimensions left as ``None`` are symbolic: the batch dimension becomes ``b`` and
    the spatial dimensions become ``m*h`` and ``m*w``, where ``m`` is
    ``spatial_multiple``. One export then serves every input size the model
    accepts.

    Args:
        model: Flax NNX SR model; it is not modified. Its current weights are
            embedded in the exported program.
        batch_size: Fixed batch size, or ``None`` for a symbolic batch.
        height: Fixed input height, or ``None`` for a symbolic height.
        width: Fixed input width, or ``None`` for a symbolic width.
        spatial_multiple: Required divisor of symbolic height and width; defaults to
            :func:`default_spatial_multiple`.
        channels: Input channels; defaults to the model config's ``num_in_ch``.
        dtype: Input dtype; defaults to ``float32``.
        platforms: Lowering platforms (``"cpu"``, ``"cuda"``, ``"rocm"``, ``"tpu"``). The
            exported program runs on any of them.

    Returns:
        The :class:`jax.export.Exported` program. Call it with ``exported.call(x)``.

    Example:
        >>> exp = export_sr_model(model)  # doctest: +SKIP
        >>> save_exported(exp, "srvgg_x4.stablehlo")  # doctest: +SKIP
    """
    multiple = spatial_multiple if spatial_multiple is not None else default_spatial_multiple(model)
    if multiple < 1:
        raise ValueError(f"spatial_multiple must be >= 1, got {multiple}.")
    for name, value in (("height", height), ("width", width)):
        if value is not None and value % multiple:
            raise ValueError(f"{name}={value} must be divisible by spatial_multiple={multiple}.")

    def dim(value: int | None, symbol: str, scaled: bool) -> str:
        if value is not None:
            return str(value)
        return f"{multiple}*{symbol}" if scaled and multiple > 1 else symbol

    spec = ", ".join(
        (
            dim(batch_size, "b", scaled=False),
            dim(height, "h", scaled=True),
            dim(width, "w", scaled=True),
            str(channels if channels is not None else _input_channels(model)),
        )
    )
    in_aval = jax.ShapeDtypeStruct(
        export.symbolic_shape(spec), dtype if dtype is not None else jnp.float32
    )

    graphdef, state = nnx.split(model)

    def forward(images: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, state)(images)

    return export.export(jax.jit(forward), platforms=tuple(platforms))(in_aval)


def save_exported(exported: export.Exported, path: str | Path) -> Path:
    """Serialize an exported program to ``path`` and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(exported.serialize())
    return out


def load_exported(path: str | Path) -> export.Exported:
    """Deserialize a program written by :func:`save_exported`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    data = Path(path).read_bytes()
    return export.deserialize(bytearray(data))


def _default_dtype(model: nnx.Module) -> jnp.dtype:
    if isinstance(model, RRDBNet | SRVGGNetCompact):
        return model.config.dtype.to_dtype()
    return jnp.dtype(jnp.float32)


def _active_device() -> Any:
    default_dev = jax.config.jax_default_device
    if default_dev is not None and hasattr(default_dev, "platform"):
        return default_dev
    return jax.devices()[0]


def _lowering_platform(device: Any) -> str:
    if device.platform == "gpu":
        version = str(getattr(device.client, "platform_version", "")).lower()
        return "rocm" if "rocm" in version else "cuda"
    return str(device.platform)


def _strip_ifrt_header(serialized: bytes) -> bytes:
    """Strip the leading varint-delimited ``SerializedXlaExecutableMetadata`` header.

    ``jaxlib``'s ``LoadedExecutable.serialize()`` wraps raw PJRT executable bytes
    with an unsigned LEB128 length prefix and an IFRT protobuf header containing
    ``pjrt_ifrt``. Native ``PJRT_Client_DeserializeAndLoad`` expects the inner raw
    PJRT bytes directly.
    """
    header_len = 0
    shift = 0
    pos = 0
    n = len(serialized)
    while pos < n:
        byte = serialized[pos]
        pos += 1
        header_len |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            break
        shift += 7
        if shift > 63:
            raise ValueError("Malformed IFRT varint header in serialized executable.")
    else:
        raise ValueError("Unexpected EOF while reading IFRT header length.")

    payload_start = pos + header_len
    if payload_start >= n:
        raise ValueError("Serialized executable is missing the raw PJRT payload.")
    header = serialized[pos:payload_start]
    if b"pjrt_ifrt" not in header:
        raise ValueError("Serialized executable does not contain an IFRT pjrt_ifrt header.")
    return serialized[payload_start:]


def _infer_scale(model: nnx.Module, tile_height: int, out_height: int) -> int:
    if isinstance(model, RRDBNet):
        return int(model.config.scale)
    if isinstance(model, SRVGGNetCompact):
        return int(model.config.upscale)
    if out_height % tile_height != 0:
        raise ValueError(
            f"Output height {out_height} is not an integer multiple of tile_height {tile_height}."
        )
    return out_height // tile_height


def export_pjrt_bundle(
    model: nnx.Module,
    output_dir: str | Path,
    *,
    tile_height: int = 256,
    tile_width: int = 256,
    dtype: DTypeLike | None = None,
    model_name: str = "custom",
) -> PjrtBundleMetadata:
    """Compile and serialize an SR model as a standalone PJRT AOT bundle.

    Writes ``executable.pjrt`` (raw PJRT serialized executable bytes accepted
    directly by ``PJRT_Client_DeserializeAndLoad``, with all model weights
    embedded as HLO constants) and ``metadata.json`` into ``output_dir``.

    Args:
        model: Flax NNX SR model; it is not modified.
        output_dir: Destination directory for ``executable.pjrt`` and ``metadata.json``.
        tile_height: Fixed static input tile height in pixels.
        tile_width: Fixed static input tile width in pixels.
        dtype: Input dtype (``float16``, ``float32``, or ``bfloat16``). Defaults
            to the model's configured compute dtype, or ``float32`` for custom
            modules.
        model_name: Model identifier recorded in ``metadata.json``.

    Returns:
        The :class:`PjrtBundleMetadata` written to ``metadata.json``.
    """
    if tile_height < 1 or tile_width < 1:
        raise ValueError(
            f"tile_height and tile_width must be >= 1, got ({tile_height}, {tile_width})."
        )
    multiple = default_spatial_multiple(model)
    for name, value in (("tile_height", tile_height), ("tile_width", tile_width)):
        if value % multiple:
            raise ValueError(f"{name}={value} must be divisible by spatial_multiple={multiple}.")

    resolved_dtype = jnp.dtype(dtype) if dtype is not None else _default_dtype(model)
    dtype_name = resolved_dtype.name
    if dtype_name not in _SUPPORTED_PJRT_DTYPES:
        raise ValueError(
            f"Unsupported PJRT bundle dtype {dtype_name!r}; "
            f"expected one of {sorted(_SUPPORTED_PJRT_DTYPES)}."
        )

    channels = _input_channels(model)
    input_shape = (1, tile_height, tile_width, channels)
    in_aval = jax.ShapeDtypeStruct(input_shape, resolved_dtype)

    device = _active_device()
    platform = _lowering_platform(device)

    graphdef, state = nnx.split(model)

    def forward(images: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, state)(images)

    # Export first so closed-over weights are embedded as HLO constants rather
    # than hoisted into JAX const_args, yielding a single-input PJRT executable.
    exported = export.export(jax.jit(forward), platforms=(platform,))(in_aval)
    compiled: Any = jax.jit(exported.call).lower(in_aval).compile()

    if compiled._params.const_args:
        raise RuntimeError(
            "Compiled PJRT executable unexpectedly captured closed-over const_args "
            f"(count={len(compiled._params.const_args)})."
        )

    xla_executable = compiled._executable.xla_executable
    raw_pjrt_bytes = _strip_ifrt_header(bytes(xla_executable.serialize()))

    out_shape_raw = tuple(int(dim) for dim in exported.out_avals[0].shape)
    if len(out_shape_raw) != 4:
        raise ValueError(f"Expected 4D NHWC output shape, got {out_shape_raw}.")
    output_shape: tuple[int, int, int, int] = (
        out_shape_raw[0],
        out_shape_raw[1],
        out_shape_raw[2],
        out_shape_raw[3],
    )
    scale = _infer_scale(model, tile_height, output_shape[1])

    metadata = PjrtBundleMetadata(
        model_name=model_name,
        scale=scale,
        tile_height=tile_height,
        tile_width=tile_width,
        channels=channels,
        dtype=dtype_name,
        input_shape=input_shape,
        output_shape=output_shape,
        platform=platform,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / metadata.executable_filename).write_bytes(raw_pjrt_bytes)
    (out_dir / "metadata.json").write_text(
        json.dumps(asdict(metadata), indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata
