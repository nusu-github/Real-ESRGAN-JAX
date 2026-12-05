"""Pure Python/NumPy PyTorch ``.pth`` reader and Flax NNX safetensors I/O.

Reads both modern PyTorch ZIP checkpoints (PyTorch >= 1.6) and legacy
sequential-pickle checkpoints (PyTorch < 1.6) using a restricted unpickler
with no runtime ``torch`` dependency.
"""

from __future__ import annotations

import builtins
import codecs
import collections
import io
import pickle
import struct
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from safetensors import flax as st_flax

_PYTORCH_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C


@dataclass(frozen=True, slots=True)
class _StorageTypeSpec:
    """NumPy dtype mapping for a PyTorch storage class."""

    name: str
    itemsize: int
    little_dtype: str
    big_dtype: str
    is_bfloat16: bool = False


_STORAGE_SPECS: dict[str, _StorageTypeSpec] = {
    "FloatStorage": _StorageTypeSpec("FloatStorage", 4, "<f4", ">f4"),
    "DoubleStorage": _StorageTypeSpec("DoubleStorage", 8, "<f8", ">f8"),
    "HalfStorage": _StorageTypeSpec("HalfStorage", 2, "<f2", ">f2"),
    "BFloat16Storage": _StorageTypeSpec(
        "BFloat16Storage", 2, "<u2", ">u2", is_bfloat16=True
    ),
    "LongStorage": _StorageTypeSpec("LongStorage", 8, "<i8", ">i8"),
    "IntStorage": _StorageTypeSpec("IntStorage", 4, "<i4", ">i4"),
    "ShortStorage": _StorageTypeSpec("ShortStorage", 2, "<i2", ">i2"),
    "CharStorage": _StorageTypeSpec("CharStorage", 1, "i1", "i1"),
    "ByteStorage": _StorageTypeSpec("ByteStorage", 1, "u1", "u1"),
    "BoolStorage": _StorageTypeSpec("BoolStorage", 1, "?", "?"),
    "UntypedStorage": _StorageTypeSpec("UntypedStorage", 1, "u1", "u1"),
}

_TORCH_DTYPE_TO_SPEC: dict[str, _StorageTypeSpec] = {
    "float32": _STORAGE_SPECS["FloatStorage"],
    "float": _STORAGE_SPECS["FloatStorage"],
    "float64": _STORAGE_SPECS["DoubleStorage"],
    "double": _STORAGE_SPECS["DoubleStorage"],
    "float16": _STORAGE_SPECS["HalfStorage"],
    "half": _STORAGE_SPECS["HalfStorage"],
    "bfloat16": _STORAGE_SPECS["BFloat16Storage"],
    "int64": _STORAGE_SPECS["LongStorage"],
    "long": _STORAGE_SPECS["LongStorage"],
    "int32": _STORAGE_SPECS["IntStorage"],
    "int": _STORAGE_SPECS["IntStorage"],
    "int16": _STORAGE_SPECS["ShortStorage"],
    "short": _STORAGE_SPECS["ShortStorage"],
    "int8": _STORAGE_SPECS["CharStorage"],
    "uint8": _STORAGE_SPECS["ByteStorage"],
    "bool": _STORAGE_SPECS["BoolStorage"],
}


def _decode_storage_bytes(
    raw: bytes,
    spec: _StorageTypeSpec,
    *,
    little_endian: bool = True,
) -> np.ndarray:
    """Decode raw storage bytes into a 1D NumPy array."""
    dtype_str = spec.little_dtype if little_endian else spec.big_dtype
    arr = np.frombuffer(raw, dtype=np.dtype(dtype_str))
    if spec.is_bfloat16:
        # Convert IEEE bfloat16 (upper 16 bits of float32) to float32.
        as_u32 = arr.astype(np.uint32) << np.uint32(16)
        return as_u32.view(np.float32).copy()
    return arr.copy()


def _materialize_tensor(
    storage_arr: np.ndarray,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
) -> np.ndarray:
    """Construct a contiguous NumPy tensor view from flat storage, offset, shape, and stride."""
    shape = tuple(int(d) for d in size)
    strides_elems = tuple(int(s) for s in stride)
    offset = int(storage_offset)

    if len(shape) == 0:
        if offset < 0 or offset >= storage_arr.size:
            raise ValueError(
                f"Scalar tensor offset {offset} out of bounds for storage size {storage_arr.size}"
            )
        return np.asarray(storage_arr[offset]).copy()

    if any(d < 0 for d in shape):
        raise ValueError(f"Negative tensor dimension in shape {shape}")
    if any(d == 0 for d in shape):
        return np.empty(shape, dtype=storage_arr.dtype)

    if len(strides_elems) != len(shape):
        raise ValueError(
            f"Stride rank {len(strides_elems)} does not match shape rank {len(shape)}"
        )

    # Validate bounds before calling as_strided.
    max_index = offset + sum((d - 1) * max(s, 0) for d, s in zip(shape, strides_elems, strict=True))
    min_index = offset + sum((d - 1) * min(s, 0) for d, s in zip(shape, strides_elems, strict=True))
    if min_index < 0 or max_index >= storage_arr.size:
        raise ValueError(
            f"Tensor slice [{min_index}..{max_index}] out of bounds for "
            f"storage size {storage_arr.size}"
        )

    itemsize = storage_arr.dtype.itemsize
    byte_strides = tuple(s * itemsize for s in strides_elems)
    base = storage_arr[offset:]
    return np.lib.stride_tricks.as_strided(base, shape=shape, strides=byte_strides).copy()


class _TypedStorageStub:
    """Placeholder matching ``torch.storage._TypedStorage`` during unpickling."""

    def __init__(self, *, wrap_storage: Any = None, dtype: _StorageTypeSpec | None = None) -> None:
        self.wrap_storage = wrap_storage
        self.dtype = dtype

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) >= 2:
            self.wrap_storage = state[0]
            if isinstance(state[1], _StorageTypeSpec):
                self.dtype = state[1]


@dataclass(slots=True)
class _LazyStorageRef:
    """Deferred storage reference for legacy sequential-pickle PyTorch checkpoints."""

    key: str
    spec: _StorageTypeSpec
    num_elements: int


@dataclass(slots=True)
class _LazyTensorRef:
    """Deferred tensor view awaiting raw storage bytes in legacy checkpoints."""

    storage: _LazyStorageRef
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


def _rebuild_tensor_v2(
    storage: Any,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> np.ndarray | _LazyTensorRef:
    del requires_grad, backward_hooks, metadata
    if isinstance(storage, _TypedStorageStub):
        inner = storage.wrap_storage
        if isinstance(inner, np.ndarray) and storage.dtype is not None:
            storage = _decode_storage_bytes(inner.tobytes(), storage.dtype, little_endian=True)
        else:
            storage = inner
    if isinstance(storage, _LazyStorageRef):
        return _LazyTensorRef(
            storage=storage,
            offset=int(storage_offset),
            size=tuple(int(d) for d in size),
            stride=tuple(int(s) for s in stride),
        )
    if not isinstance(storage, np.ndarray):
        raise ValueError(f"Unsupported PyTorch storage object: {type(storage).__name__}")
    return _materialize_tensor(storage, storage_offset, size, stride)


def _rebuild_tensor(
    storage: Any,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
) -> np.ndarray | _LazyTensorRef:
    return _rebuild_tensor_v2(storage, storage_offset, size, stride)


def _rebuild_parameter(
    data: Any,
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> Any:
    del requires_grad, backward_hooks
    return data


def _rebuild_parameter_with_state(
    data: Any,
    requires_grad: bool = False,
    backward_hooks: Any = None,
    state: Any = None,
) -> Any:
    del requires_grad, backward_hooks, state
    return data


def _torch_size(iterable: Any = ()) -> tuple[int, ...]:
    return tuple(int(x) for x in iterable)


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing only safe PyTorch tensor reconstruction symbols."""

    def __init__(
        self,
        file: io.BufferedIOBase | io.BytesIO,
        *,
        zip_archive: zipfile.ZipFile | None = None,
        zip_prefix: str = "",
        little_endian: bool = True,
        legacy_storages: dict[str, _LazyStorageRef] | None = None,
    ) -> None:
        super().__init__(file)
        self._zip = zip_archive
        self._zip_prefix = zip_prefix
        self._little_endian = little_endian
        self._legacy_storages = legacy_storages
        self._loaded_zip_storages: dict[str, np.ndarray] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "_codecs" and name == "encode":
            return codecs.encode
        if module in {"builtins", "__builtin__"} and name in {
            "slice",
            "set",
            "frozenset",
            "complex",
            "bytearray",
            "bytes",
            "tuple",
            "list",
            "dict",
            "int",
            "float",
            "str",
            "bool",
        }:
            return getattr(builtins, name)

        if module == "torch":
            if name in _STORAGE_SPECS:
                return _STORAGE_SPECS[name]
            if name in _TORCH_DTYPE_TO_SPEC:
                return _TORCH_DTYPE_TO_SPEC[name]
            if name == "Size":
                return _torch_size
            if name == "dtype":
                return lambda s: _TORCH_DTYPE_TO_SPEC.get(str(s), _STORAGE_SPECS["FloatStorage"])

        if module == "torch._utils":
            if name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if name == "_rebuild_tensor":
                return _rebuild_tensor
            if name == "_rebuild_parameter":
                return _rebuild_parameter
            if name == "_rebuild_parameter_with_state":
                return _rebuild_parameter_with_state

        if module == "torch.storage" and name in {"_TypedStorage", "TypedStorage"}:
            return _TypedStorageStub

        if module == "torch.nn.parameter" and name == "Parameter":
            return _rebuild_parameter

        raise pickle.UnpicklingError(
            f"Disallowed global '{module}.{name}' in PyTorch checkpoint"
        )

    def persistent_load(self, pid: Any) -> Any:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_load id: {pid!r}")

        _, storage_type, key, _location, num_elements = pid[:5]
        if not isinstance(storage_type, _StorageTypeSpec):
            raise pickle.UnpicklingError(f"Unknown PyTorch storage type: {storage_type!r}")
        key_str = str(key)

        if self._zip is not None:
            if key_str not in self._loaded_zip_storages:
                member = f"{self._zip_prefix}data/{key_str}"
                try:
                    raw = self._zip.read(member)
                except KeyError as exc:
                    raise ValueError(
                        f"Missing storage blob '{member}' in PyTorch archive"
                    ) from exc
                arr = _decode_storage_bytes(
                    raw, storage_type, little_endian=self._little_endian
                )
                expected_elems = int(num_elements)
                if storage_type.name != "UntypedStorage" and arr.size < expected_elems:
                    raise ValueError(
                        f"Storage '{member}' truncated: expected {expected_elems} "
                        f"elements, got {arr.size}"
                    )
                self._loaded_zip_storages[key_str] = arr
            return self._loaded_zip_storages[key_str]

        # Legacy format: defer reading binary blobs until after pickle 5.
        assert self._legacy_storages is not None
        if key_str not in self._legacy_storages:
            self._legacy_storages[key_str] = _LazyStorageRef(
                key=key_str,
                spec=storage_type,
                num_elements=int(num_elements),
            )
        return self._legacy_storages[key_str]


def _resolve_lazy_tensors(obj: Any, loaded_storages: Mapping[str, np.ndarray]) -> Any:
    """Recursively replace ``_LazyTensorRef`` placeholders with materialized NumPy arrays."""
    if isinstance(obj, _LazyTensorRef):
        storage_arr = loaded_storages[obj.storage.key]
        return _materialize_tensor(storage_arr, obj.offset, obj.size, obj.stride)
    if isinstance(obj, collections.OrderedDict):
        return collections.OrderedDict(
            (k, _resolve_lazy_tensors(v, loaded_storages)) for k, v in obj.items()
        )
    if isinstance(obj, dict):
        return {k: _resolve_lazy_tensors(v, loaded_storages) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_lazy_tensors(v, loaded_storages) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_resolve_lazy_tensors(v, loaded_storages) for v in obj)
    return obj


def _load_zip_checkpoint(path: Path) -> Any:
    """Load a modern PyTorch ZIP checkpoint."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_members = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
        if not pkl_members:
            raise ValueError(f"No data.pkl found inside PyTorch ZIP archive '{path}'")
        pkl_name = pkl_members[0]
        prefix = pkl_name[: -len("data.pkl")]

        little_endian = True
        byteorder_name = f"{prefix}byteorder"
        if byteorder_name in names:
            bo = zf.read(byteorder_name).decode("ascii").strip().lower()
            little_endian = bo != "big"

        pkl_bytes = zf.read(pkl_name)
        unpickler = _RestrictedTorchUnpickler(
            io.BytesIO(pkl_bytes),
            zip_archive=zf,
            zip_prefix=prefix,
            little_endian=little_endian,
        )
        return unpickler.load()


def _load_legacy_checkpoint(path: Path) -> Any:
    """Load a legacy (PyTorch < 1.6) sequential-pickle checkpoint."""
    with path.open("rb") as f:
        magic = _RestrictedTorchUnpickler(f).load()
        if magic != _PYTORCH_LEGACY_MAGIC:
            raise ValueError(
                f"File '{path}' is neither a PyTorch ZIP archive nor a valid legacy "
                f"PyTorch checkpoint (unexpected magic {magic!r})"
            )
        _protocol_version = _RestrictedTorchUnpickler(f).load()
        sys_info = _RestrictedTorchUnpickler(f).load()
        if not isinstance(sys_info, Mapping):
            raise ValueError(
                f"Legacy checkpoint '{path}' has a malformed sys_info record "
                f"({type(sys_info).__name__})"
            )
        little_endian = bool(sys_info.get("little_endian", True))

        legacy_storages: dict[str, _LazyStorageRef] = {}
        obj = _RestrictedTorchUnpickler(
            f,
            little_endian=little_endian,
            legacy_storages=legacy_storages,
        ).load()
        storage_keys = _RestrictedTorchUnpickler(f).load()
        if not isinstance(storage_keys, list):
            raise ValueError(
                f"Legacy checkpoint '{path}' has a malformed storage_keys record "
                f"({type(storage_keys).__name__})"
            )

        count_fmt = "<q" if little_endian else ">q"
        loaded_storages: dict[str, np.ndarray] = {}
        for key in storage_keys:
            key_str = str(key)
            if key_str not in legacy_storages:
                raise ValueError(f"Legacy checkpoint '{path}' lists unknown storage '{key_str}'")
            ref = legacy_storages[key_str]
            header = f.read(8)
            if len(header) != 8:
                raise ValueError(f"Unexpected EOF reading storage header for key '{key_str}'")
            (count,) = struct.unpack(count_fmt, header)
            raw = f.read(count * ref.spec.itemsize)
            if len(raw) != count * ref.spec.itemsize:
                raise ValueError(f"Unexpected EOF reading storage payload for key '{key_str}'")
            loaded_storages[key_str] = _decode_storage_bytes(
                raw, ref.spec, little_endian=little_endian
            )

        return _resolve_lazy_tensors(obj, loaded_storages)


def load_pytorch_state_dict(
    path: str | Path,
    *,
    key: str | None = None,
) -> dict[str, np.ndarray]:
    """Load a PyTorch ``.pth`` checkpoint as a dictionary of NumPy arrays without ``torch``.

    Supports both modern PyTorch ZIP checkpoints and legacy sequential-pickle
    checkpoints. When ``key`` is omitted, prefers ``"params_ema"``, then
    ``"params"``, then ``"state_dict"``, and finally treats the top-level
    mapping as a raw state dictionary.

    Args:
        path: Path to the ``.pth`` checkpoint file.
        key: Optional explicit top-level dictionary key (e.g. ``"params_ema"``
            or ``"params"``).

    Returns:
        Dictionary mapping parameter names to contiguous NumPy arrays.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file format is unsupported or the requested key is
            missing or does not contain tensor arrays.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    obj = (
        _load_zip_checkpoint(ckpt_path)
        if zipfile.is_zipfile(ckpt_path)
        else _load_legacy_checkpoint(ckpt_path)
    )

    if not isinstance(obj, Mapping):
        raise ValueError(
            f"Expected checkpoint root to be a mapping, got {type(obj).__name__}"
        )

    if key is not None:
        if key not in obj:
            raise ValueError(
                f"Key '{key}' not found in checkpoint '{ckpt_path}'. "
                f"Available keys: {sorted(obj.keys())}"
            )
        selected = obj[key]
    else:
        selected = None
        for candidate in ("params_ema", "params", "state_dict"):
            if candidate in obj and isinstance(obj[candidate], Mapping):
                selected = obj[candidate]
                break
        if selected is None:
            selected = obj

    if not isinstance(selected, Mapping):
        raise ValueError(
            f"Selected state_dict is not a mapping, got {type(selected).__name__}"
        )

    state_dict: dict[str, np.ndarray] = {}
    for param_name, tensor in selected.items():
        if not isinstance(param_name, str):
            raise ValueError(f"Expected string parameter key, got {type(param_name).__name__}")
        if not isinstance(tensor, np.ndarray):
            raise ValueError(
                f"Expected NumPy array for key '{param_name}', got {type(tensor).__name__}"
            )
        state_dict[param_name] = tensor
    return state_dict


def _flat_key_to_str(path_tuple: tuple[Any, ...]) -> str:
    return ".".join(str(part) for part in path_tuple)


def save_nnx_safetensors(model: nnx.Module, path: str | Path) -> Path:
    """Save all state variables of a Flax NNX module to a ``.safetensors`` file.

    Args:
        model: Flax NNX module whose state will be serialized.
        path: Destination ``.safetensors`` path (parent directories are created).

    Returns:
        Resolved path to the written ``.safetensors`` file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = nnx.state(model)
    flat = nnx.to_flat_state(state)
    tensors: dict[str, jax.Array] = {}
    for key_path, value in flat:
        if not isinstance(value, jax.Array):
            value = jnp.asarray(value)
        tensors[_flat_key_to_str(key_path)] = value
    st_flax.save_file(tensors, str(out_path))
    return out_path


def load_nnx_safetensors(
    model: nnx.Module,
    path: str | Path,
    *,
    strict: bool = True,
) -> None:
    """Load a ``.safetensors`` checkpoint into an existing Flax NNX module in place.

    Args:
        model: Target Flax NNX module.
        path: Source ``.safetensors`` file path.
        strict: If ``True``, raise ``ValueError`` on missing or unexpected keys.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: On shape mismatches, or on missing/unexpected keys when
            ``strict=True``.
    """
    src_path = Path(path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {src_path}")

    loaded: dict[str, jax.Array] = st_flax.load_file(str(src_path))
    current_state = nnx.state(model)
    flat_current = list(nnx.to_flat_state(current_state))

    expected_keys = {_flat_key_to_str(k) for k, _ in flat_current}
    loaded_keys = set(loaded.keys())

    missing = sorted(expected_keys - loaded_keys)
    unexpected = sorted(loaded_keys - expected_keys)
    if strict and (missing or unexpected):
        details: list[str] = []
        if missing:
            details.append(f"missing keys ({len(missing)}): {missing[:10]}")
        if unexpected:
            details.append(f"unexpected keys ({len(unexpected)}): {unexpected[:10]}")
        raise ValueError(f"Safetensors key mismatch for '{src_path}': {'; '.join(details)}")

    updated_flat: list[tuple[tuple[Any, ...], Any]] = []
    for key_path, current_val in flat_current:
        key_str = _flat_key_to_str(key_path)
        if key_str not in loaded:
            updated_flat.append((key_path, current_val))
            continue
        new_val = loaded[key_str]
        if tuple(new_val.shape) != tuple(current_val.shape):
            raise ValueError(
                f"Shape mismatch for '{key_str}': expected {tuple(current_val.shape)}, "
                f"got {tuple(new_val.shape)}"
            )
        updated_flat.append((key_path, new_val.astype(current_val.dtype)))

    restored_state = nnx.from_flat_state(updated_flat)
    nnx.update(model, restored_state)
