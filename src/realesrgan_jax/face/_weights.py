"""Pure Python/NumPy PyTorch checkpoint reader, NCHW->NHWC weight loaders, and URL registry.

Loads official facexlib (RetinaFace, ParseNet) and GFPGAN ``.pth`` checkpoints
without requiring PyTorch at runtime.
"""

import builtins
import collections
import io
import math
import os
import pickle
import struct
import tempfile
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import nnx
from safetensors.numpy import load_file as load_safetensors_file

from realesrgan_jax.face._gfpgan import (
    GFPGANv1Clean,
    StyleGAN2GeneratorCSFT,
    _GFPGANResBlock,
    _SFTConditionHead,
)
from realesrgan_jax.face._parsenet import ParseNet, _ParseConvLayer, _ParseResidualBlock
from realesrgan_jax.face._retinaface import (
    RetinaFace,
    _ConvBNAct,
    _DepthwiseSeparableConv,
    _MobileNetV1Backbone,
    _ResNet50Backbone,
)
from realesrgan_jax.face._stylegan2 import ModulatedConv2d, StyledConv, ToRGB

PRETRAINED_FACE_MODELS: dict[str, str] = {
    "retinaface_resnet50": (
        "https://github.com/xinntao/facexlib/releases/download/v0.1.0/"
        "detection_Resnet50_Final.pth"
    ),
    "retinaface_mobilenet0.25": (
        "https://github.com/xinntao/facexlib/releases/download/v0.1.0/"
        "detection_mobilenet0.25_Final.pth"
    ),
    "parsenet": (
        "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth"
    ),
    "gfpgan_v1.2": (
        "https://github.com/TencentARC/GFPGAN/releases/download/v0.2.0/"
        "GFPGANCleanv1-NoCE-C2.pth"
    ),
    "gfpgan_v1.3": (
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth"
    ),
    "gfpgan_v1.4": (
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
    ),
}

_LEGACY_PYTORCH_MAGIC: int = 0x1950A86A20F9469CFC6C

_STORAGE_DTYPE_MAP: dict[str, tuple[np.dtype[Any], bool]] = {
    "FloatStorage": (np.dtype("<f4"), False),
    "DoubleStorage": (np.dtype("<f8"), False),
    "HalfStorage": (np.dtype("<f2"), False),
    "BFloat16Storage": (np.dtype("<u2"), True),
    "LongStorage": (np.dtype("<i8"), False),
    "IntStorage": (np.dtype("<i4"), False),
    "ShortStorage": (np.dtype("<i2"), False),
    "CharStorage": (np.dtype("<i1"), False),
    "ByteStorage": (np.dtype("<u1"), False),
    "UntypedStorage": (np.dtype("<u1"), False),
    "BoolStorage": (np.dtype("?"), False),
}

_TORCH_DTYPE_MAP: dict[str, tuple[np.dtype[Any], bool]] = {
    "float32": (np.dtype("<f4"), False),
    "float": (np.dtype("<f4"), False),
    "float64": (np.dtype("<f8"), False),
    "double": (np.dtype("<f8"), False),
    "float16": (np.dtype("<f2"), False),
    "half": (np.dtype("<f2"), False),
    "bfloat16": (np.dtype("<u2"), True),
    "int64": (np.dtype("<i8"), False),
    "long": (np.dtype("<i8"), False),
    "int32": (np.dtype("<i4"), False),
    "int": (np.dtype("<i4"), False),
    "int16": (np.dtype("<i2"), False),
    "short": (np.dtype("<i2"), False),
    "int8": (np.dtype("<i1"), False),
    "uint8": (np.dtype("<u1"), False),
    "bool": (np.dtype("?"), False),
}


class _StorageTypeStub:
    """Stub representing a PyTorch storage class during unpickling."""

    def __init__(self, name: str) -> None:
        self.__name__ = name
        self.dtype, self.is_bfloat16 = _STORAGE_DTYPE_MAP.get(
            name, (np.dtype("<f4"), False)
        )


class _TorchDtypeStub:
    """Stub representing a ``torch.<dtype>`` singleton during unpickling."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.dtype, self.is_bfloat16 = _TORCH_DTYPE_MAP.get(name, (np.dtype("<f4"), False))


class _RawStorage:
    """In-memory raw byte buffer backed by a PyTorch checkpoint storage record."""

    def __init__(
        self,
        key: str,
        dtype: np.dtype[Any],
        is_bfloat16: bool,
        numel: int,
        raw_bytes: bytes | None = None,
    ) -> None:
        self.key = key
        self.dtype = dtype
        self.is_bfloat16 = is_bfloat16
        self.numel = numel
        self.raw_bytes = raw_bytes


class _TypedStorageStub:
    """Stub for PyTorch ``torch.storage._TypedStorage`` wrapping an untyped storage."""

    def __init__(
        self,
        wrap_storage: _RawStorage,
        dtype: _TorchDtypeStub | None = None,
        _internal: bool = False,
    ) -> None:
        self.wrap_storage = wrap_storage
        if dtype is not None:
            self.dtype = dtype.dtype
            self.is_bfloat16 = dtype.is_bfloat16
        else:
            self.dtype = wrap_storage.dtype
            self.is_bfloat16 = wrap_storage.is_bfloat16

    @property
    def raw_bytes(self) -> bytes | None:
        return self.wrap_storage.raw_bytes

    @property
    def key(self) -> str:
        return self.wrap_storage.key


class _DeferredTensor:
    """Placeholder tensor for legacy non-ZIP PyTorch checkpoints whose data follows the pickle."""

    def __init__(
        self,
        storage: _RawStorage | _TypedStorageStub,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
    ) -> None:
        self.storage = storage
        self.storage_offset = storage_offset
        self.size = size
        self.stride = stride


def _bfloat16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw little-endian bfloat16 uint16 bit patterns to float32."""
    as_u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return as_u32.view(np.float32)


def _materialize_tensor(
    storage: _RawStorage | _TypedStorageStub,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    *,
    byteorder: str = "little",
) -> np.ndarray:
    if storage.raw_bytes is None:
        raise RuntimeError(f"Storage {storage.key!r} has no loaded byte payload.")

    dtype = storage.dtype
    if byteorder == "big" and dtype.byteorder == "<":
        dtype = dtype.newbyteorder(">")

    flat = np.frombuffer(storage.raw_bytes, dtype=dtype)
    shape = tuple(int(dim) for dim in size)
    strides = tuple(int(s) for s in stride)
    offset = int(storage_offset)

    if len(shape) == 0:
        arr = flat[offset].reshape(())
    else:
        numel = math.prod(shape)
        if numel == 0:
            arr = np.empty(shape, dtype=dtype)
        else:
            # Check if strides match standard C-contiguous layout
            expected_stride = 1
            is_c_contiguous = True
            for dim, st in zip(reversed(shape), reversed(strides), strict=True):
                if dim != 1 and st != expected_stride:
                    is_c_contiguous = False
                    break
                expected_stride *= dim
            if is_c_contiguous:
                arr = flat[offset : offset + numel].reshape(shape).copy()
            else:
                byte_strides = tuple(st * flat.itemsize for st in strides)
                arr = np.lib.stride_tricks.as_strided(
                    flat[offset:], shape=shape, strides=byte_strides
                ).copy()

    if storage.is_bfloat16:
        return _bfloat16_u16_to_float32(arr)
    if arr.dtype.byteorder == ">":
        arr = arr.astype(arr.dtype.newbyteorder("<"))
    return arr


def _make_torch_unpickler(
    source: bytes | io.BytesIO,
    *,
    zip_file: zipfile.ZipFile | None,
    zip_prefix: str,
    byteorder: str,
    deferred_storages: dict[str, _RawStorage] | None = None,
) -> pickle.Unpickler:
    """Create a restricted Unpickler that reconstructs PyTorch tensors as NumPy arrays."""
    is_deferred = zip_file is None
    stream = source if isinstance(source, io.BytesIO) else io.BytesIO(source)

    def _rebuild_tensor(
        storage: _RawStorage | _TypedStorageStub,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        *_extra: Any,
    ) -> np.ndarray | _DeferredTensor:
        if is_deferred:
            return _DeferredTensor(storage, storage_offset, tuple(size), tuple(stride))
        return _materialize_tensor(storage, storage_offset, size, stride, byteorder=byteorder)

    def _rebuild_parameter(
        tensor: Any,
        _requires_grad: bool = False,
        _backward_hooks: Any = None,
    ) -> Any:
        return tensor

    def _rebuild_from_type_v2(
        func: Any,
        _new_type: Any,
        args: tuple[Any, ...],
        _state: Any,
    ) -> Any:
        return func(*args)

    class _PyTorchUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module == "_codecs" and name == "encode":
                return lambda obj, enc="latin1": (
                    obj.encode(enc) if isinstance(obj, str) else bytes(obj)
                )
            if module == "torch._utils" and name in (
                "_rebuild_tensor",
                "_rebuild_tensor_v2",
                "_rebuild_tensor_v3",
            ):
                return _rebuild_tensor
            if module == "torch._utils" and name == "_rebuild_parameter":
                return _rebuild_parameter
            if module == "torch._tensor" and name == "_rebuild_from_type_v2":
                return _rebuild_from_type_v2
            if module == "torch.nn.parameter" and name == "Parameter":
                return _rebuild_parameter
            if module == "torch.storage" and name == "_TypedStorage":
                return _TypedStorageStub
            if module == "torch" and name in _STORAGE_DTYPE_MAP:
                return _StorageTypeStub(name)
            if module == "torch" and name in _TORCH_DTYPE_MAP:
                return _TorchDtypeStub(name)
            if module in ("builtins", "__builtin__") and name in (
                "dict",
                "list",
                "tuple",
                "set",
                "frozenset",
                "str",
                "bytes",
                "int",
                "float",
                "bool",
                "slice",
            ):
                return getattr(builtins, name)
            raise pickle.UnpicklingError(
                f"Disallowed global in PyTorch checkpoint: {module}.{name}"
            )

        def persistent_load(self, saved_id: Any) -> Any:
            if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
                raise pickle.UnpicklingError(f"Unsupported persistent_id: {saved_id!r}")
            _, storage_type, key, _location, numel = saved_id[:5]
            key_str = str(key)
            if isinstance(storage_type, _StorageTypeStub):
                dtype = storage_type.dtype
                is_bf16 = storage_type.is_bfloat16
            else:
                dtype, is_bf16 = np.dtype("<f4"), False

            if zip_file is not None:
                member = f"{zip_prefix}data/{key_str}"
                raw_bytes = zip_file.read(member)
                return _RawStorage(key_str, dtype, is_bf16, int(numel), raw_bytes=raw_bytes)

            assert deferred_storages is not None
            storage = deferred_storages.get(key_str)
            if storage is None:
                storage = _RawStorage(key_str, dtype, is_bf16, int(numel), raw_bytes=None)
                deferred_storages[key_str] = storage
            return storage

    return _PyTorchUnpickler(stream)


def _resolve_deferred(obj: Any, *, byteorder: str) -> Any:
    """Recursively materialize deferred tensors loaded from legacy `.pth` files."""
    if isinstance(obj, _DeferredTensor):
        return _materialize_tensor(
            obj.storage,
            obj.storage_offset,
            obj.size,
            obj.stride,
            byteorder=byteorder,
        )
    if isinstance(obj, dict):
        return {k: _resolve_deferred(v, byteorder=byteorder) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_deferred(v, byteorder=byteorder) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_resolve_deferred(v, byteorder=byteorder) for v in obj)
    return obj


def _read_legacy_pytorch_file(path: Path) -> Any:
    """Read a legacy (pre-1.6 non-ZIP) PyTorch pickle checkpoint without torch."""
    stream = io.BytesIO(path.read_bytes())
    deferred_storages: dict[str, _RawStorage] = {}

    def _restricted_load(byteorder: str = "little") -> Any:
        return _make_torch_unpickler(
            stream,
            zip_file=None,
            zip_prefix="",
            byteorder=byteorder,
            deferred_storages=deferred_storages,
        ).load()

    magic = _restricted_load()
    if magic != _LEGACY_PYTORCH_MAGIC:
        raise ValueError(
            f"Invalid legacy PyTorch magic number in {path}: expected "
            f"{_LEGACY_PYTORCH_MAGIC:#x}, got {magic!r}."
        )
    _protocol_version = _restricted_load()
    sys_info = _restricted_load()
    if not isinstance(sys_info, Mapping):
        raise ValueError(f"Invalid legacy PyTorch sys_info in {path}: {type(sys_info)}.")
    byteorder = "little" if sys_info.get("little_endian", True) else "big"

    result = _restricted_load(byteorder=byteorder)
    storage_keys = _restricted_load(byteorder=byteorder)
    if not isinstance(storage_keys, list):
        raise ValueError(
            f"Invalid legacy PyTorch storage_keys in {path}: expected list, got "
            f"{type(storage_keys)}."
        )

    for key in storage_keys:
        key_str = str(key)
        raw_count = stream.read(8)
        if len(raw_count) < 8:
            raise EOFError(
                f"Unexpected EOF reading legacy PyTorch storage count at offset {stream.tell()}."
            )
        (elem_count,) = struct.unpack("<Q" if byteorder == "little" else ">Q", raw_count)
        storage = deferred_storages[key_str]
        byte_len = elem_count * storage.dtype.itemsize
        storage.raw_bytes = stream.read(byte_len)
        if len(storage.raw_bytes) < byte_len:
            raise EOFError(f"Unexpected EOF reading legacy storage {key_str!r}.")

    return _resolve_deferred(result, byteorder=byteorder)


def load_pytorch_state_dict(
    path: str | Path,
    *,
    preferred_keys: tuple[str, ...] = ("params_ema", "params", "state_dict", "model"),
    strip_module_prefix: bool = True,
) -> dict[str, np.ndarray]:
    """Load a PyTorch ``.pth``/``.pt`` or ``.safetensors`` state dictionary as NumPy arrays.

    Supports both modern ZIP-based and legacy non-ZIP PyTorch checkpoints using only
    the Python standard library and NumPy.

    Args:
        path: Filesystem path to the checkpoint file.
        preferred_keys: Nested dictionary keys checked in order when the checkpoint wraps
            a state dict inside metadata.
        strip_module_prefix: If ``True``, strip leading ``"module."`` DDP prefixes from keys.

    Returns:
        Flat mapping from parameter names to NumPy ``ndarray`` tensors.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {file_path}")

    if file_path.suffix == ".safetensors":
        raw_obj: Any = load_safetensors_file(str(file_path))
    elif zipfile.is_zipfile(file_path):
        with zipfile.ZipFile(file_path, "r") as zf:
            names = zf.namelist()
            pkl_candidates = [n for n in names if n.endswith("data.pkl")]
            if not pkl_candidates:
                raise ValueError(f"Invalid PyTorch ZIP archive (missing data.pkl): {file_path}")
            pkl_name = pkl_candidates[0]
            prefix = pkl_name[: -len("data.pkl")]
            byteorder_member = f"{prefix}byteorder"
            byteorder = (
                zf.read(byteorder_member).decode("ascii").strip()
                if byteorder_member in names
                else "little"
            )
            unpickler = _make_torch_unpickler(
                zf.read(pkl_name),
                zip_file=zf,
                zip_prefix=prefix,
                byteorder=byteorder,
            )
            raw_obj = unpickler.load()
    else:
        raw_obj = _read_legacy_pytorch_file(file_path)

    if not isinstance(raw_obj, Mapping):
        raise ValueError(f"Expected mapping in checkpoint {file_path}, got {type(raw_obj)}.")

    state_map: Mapping[str, Any] = raw_obj
    for key in preferred_keys:
        candidate = state_map.get(key)
        if isinstance(candidate, Mapping):
            state_map = candidate
            break

    tensors: dict[str, np.ndarray] = {}
    for k, v in state_map.items():
        if not isinstance(v, np.ndarray):
            continue
        clean_key = k[7:] if strip_module_prefix and k.startswith("module.") else k
        tensors[clean_key] = v
    return tensors


def download_face_weights(
    model_name_or_url: str,
    *,
    cache_dir: str | Path | None = None,
    filename: str | None = None,
) -> Path:
    """Download and cache pretrained face model weights by registry name or HTTPS URL.

    Args:
        model_name_or_url: Either a key in :data:`PRETRAINED_FACE_MODELS` or an ``https://`` URL.
        cache_dir: Optional cache directory; defaults to
            ``$XDG_CACHE_HOME/realesrgan_jax/face`` or ``~/.cache/realesrgan_jax/face``.
        filename: Optional destination filename; inferred from the URL basename when omitted.

    Returns:
        Path to the cached local weight file.
    """
    if model_name_or_url in PRETRAINED_FACE_MODELS:
        url = PRETRAINED_FACE_MODELS[model_name_or_url]
    elif model_name_or_url.startswith(("https://", "http://")):
        url = model_name_or_url
    else:
        raise ValueError(
            f"Unknown face model {model_name_or_url!r}. "
            f"Expected a URL or one of {sorted(PRETRAINED_FACE_MODELS)}."
        )

    if cache_dir is None:
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        base_dir = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
        target_dir = base_dir / "realesrgan_jax" / "face"
    else:
        target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    target_name = filename if filename is not None else url.rsplit("/", maxsplit=1)[-1]
    target_path = target_dir / target_name
    if target_path.is_file():
        return target_path

    fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=f".{target_name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


# ---------------------------------------------------------------------------
# Internal NCHW -> NHWC assignment helpers
# ---------------------------------------------------------------------------


class _StateAssigner:
    """Tracks consumed PyTorch state-dict keys and enforces strict shape/key validation."""

    def __init__(self, state_dict: Mapping[str, np.ndarray], *, strict: bool) -> None:
        self.state_dict = state_dict
        self.strict = strict
        self.consumed: set[str] = set()
        self.missing: list[str] = []

    def get(self, key: str) -> np.ndarray | None:
        arr = self.state_dict.get(key)
        if arr is None:
            self.missing.append(key)
            return None
        self.consumed.add(key)
        return arr

    @staticmethod
    def _assign_var(var: nnx.Variable[Any], value: np.ndarray, key: str) -> None:
        expected_shape = var[...].shape
        if value.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch for {key!r}: expected {expected_shape}, got {value.shape}."
            )
        var[...] = jnp.asarray(value, dtype=var[...].dtype)

    def assign_conv(self, conv: nnx.Conv, prefix: str) -> None:
        w = self.get(f"{prefix}.weight")
        if w is not None:
            # PyTorch (O, I_g, kH, kW) -> Flax (kH, kW, I_g, O)
            self._assign_var(conv.kernel, np.transpose(w, (2, 3, 1, 0)), f"{prefix}.weight")
        if conv.bias is not None:
            b = self.get(f"{prefix}.bias")
            if b is not None:
                self._assign_var(conv.bias, b, f"{prefix}.bias")

    def assign_linear(self, linear: nnx.Linear, prefix: str) -> None:
        w = self.get(f"{prefix}.weight")
        if w is not None:
            # PyTorch (O, I) -> Flax (I, O)
            self._assign_var(linear.kernel, np.transpose(w, (1, 0)), f"{prefix}.weight")
        if linear.bias is not None:
            b = self.get(f"{prefix}.bias")
            if b is not None:
                self._assign_var(linear.bias, b, f"{prefix}.bias")

    def assign_bn(self, bn: nnx.BatchNorm, prefix: str) -> None:
        for pt_suffix, var in (
            ("weight", bn.scale),
            ("bias", bn.bias),
            ("running_mean", bn.mean),
            ("running_var", bn.var),
        ):
            if var is None:
                continue
            arr = self.get(f"{prefix}.{pt_suffix}")
            if arr is not None:
                self._assign_var(var, arr, f"{prefix}.{pt_suffix}")

    def assign_conv_bn_act(self, block: _ConvBNAct, prefix: str) -> None:
        self.assign_conv(block.conv, f"{prefix}.0")
        self.assign_bn(block.bn, f"{prefix}.1")

    def assign_dw_sep(self, block: _DepthwiseSeparableConv, prefix: str) -> None:
        self.assign_conv(block.dw_conv, f"{prefix}.0")
        self.assign_bn(block.dw_bn, f"{prefix}.1")
        self.assign_conv(block.pw_conv, f"{prefix}.3")
        self.assign_bn(block.pw_bn, f"{prefix}.4")

    def finalize(self) -> None:
        if not self.strict:
            return
        unexpected = sorted(
            k
            for k in self.state_dict
            if k not in self.consumed and not k.endswith(".num_batches_tracked")
        )
        errors: list[str] = []
        if self.missing:
            errors.append(f"Missing keys ({len(self.missing)}): {self.missing[:10]}")
        if unexpected:
            errors.append(f"Unexpected keys ({len(unexpected)}): {unexpected[:10]}")
        if errors:
            raise KeyError("Strict weight loading failed: " + "; ".join(errors))


def load_retinaface_weights(
    model: RetinaFace,
    state_dict: Mapping[str, np.ndarray],
    *,
    strict: bool = True,
) -> RetinaFace:
    """Load PyTorch facexlib RetinaFace weights into a Flax NNX :class:`RetinaFace` module."""
    assigner = _StateAssigner(state_dict, strict=strict)

    if isinstance(model.body, _MobileNetV1Backbone):
        for idx, block in enumerate(model.body.stage1):
            if isinstance(block, _ConvBNAct):
                assigner.assign_conv_bn_act(block, f"body.stage1.{idx}")
            else:
                assigner.assign_dw_sep(block, f"body.stage1.{idx}")
        for idx, block in enumerate(model.body.stage2):
            assigner.assign_dw_sep(block, f"body.stage2.{idx}")
        for idx, block in enumerate(model.body.stage3):
            assigner.assign_dw_sep(block, f"body.stage3.{idx}")
    else:
        assert isinstance(model.body, _ResNet50Backbone)
        assigner.assign_conv(model.body.conv1, "body.conv1")
        assigner.assign_bn(model.body.bn1, "body.bn1")
        for layer_idx, layer in enumerate(
            (model.body.layer1, model.body.layer2, model.body.layer3, model.body.layer4),
            start=1,
        ):
            for block_idx, bottleneck in enumerate(layer):
                pfx = f"body.layer{layer_idx}.{block_idx}"
                assigner.assign_conv(bottleneck.conv1, f"{pfx}.conv1")
                assigner.assign_bn(bottleneck.bn1, f"{pfx}.bn1")
                assigner.assign_conv(bottleneck.conv2, f"{pfx}.conv2")
                assigner.assign_bn(bottleneck.bn2, f"{pfx}.bn2")
                assigner.assign_conv(bottleneck.conv3, f"{pfx}.conv3")
                assigner.assign_bn(bottleneck.bn3, f"{pfx}.bn3")
                if bottleneck.downsample_conv is not None and bottleneck.downsample_bn is not None:
                    assigner.assign_conv(bottleneck.downsample_conv, f"{pfx}.downsample.0")
                    assigner.assign_bn(bottleneck.downsample_bn, f"{pfx}.downsample.1")

    for name in ("output1", "output2", "output3", "merge1", "merge2"):
        assigner.assign_conv_bn_act(getattr(model.fpn, name), f"fpn.{name}")

    for ssh_idx, ssh in enumerate((model.ssh1, model.ssh2, model.ssh3), start=1):
        for name in ("conv3X3", "conv5X5_1", "conv5X5_2", "conv7X7_2", "conv7x7_3"):
            assigner.assign_conv_bn_act(getattr(ssh, name), f"ssh{ssh_idx}.{name}")

    for pt_head, jax_head in (
        ("ClassHead", model.class_head),
        ("BboxHead", model.bbox_head),
        ("LandmarkHead", model.landmark_head),
    ):
        for idx, head in enumerate(jax_head):
            assigner.assign_conv(head.conv1x1, f"{pt_head}.{idx}.conv1x1")

    assigner.finalize()
    return model


def _assign_parse_conv_layer(
    assigner: _StateAssigner,
    layer: _ParseConvLayer,
    prefix: str,
) -> None:
    assigner.assign_conv(layer.conv2d, f"{prefix}.conv2d")
    if isinstance(layer.norm.norm, nnx.BatchNorm):
        assigner.assign_bn(layer.norm.norm, f"{prefix}.norm.norm")
    elif isinstance(layer.norm.norm, nnx.GroupNorm):
        if layer.norm.norm.scale is not None:
            w = assigner.get(f"{prefix}.norm.norm.weight")
            if w is not None:
                assigner._assign_var(layer.norm.norm.scale, w, f"{prefix}.norm.norm.weight")
        if layer.norm.norm.bias is not None:
            b = assigner.get(f"{prefix}.norm.norm.bias")
            if b is not None:
                assigner._assign_var(layer.norm.norm.bias, b, f"{prefix}.norm.norm.bias")
    if layer.relu.weight is not None:
        w = assigner.get(f"{prefix}.relu.func.weight")
        if w is not None:
            assigner._assign_var(layer.relu.weight, w, f"{prefix}.relu.func.weight")


def _assign_parse_resblock(
    assigner: _StateAssigner,
    block: _ParseResidualBlock,
    prefix: str,
) -> None:
    if block.shortcut_func is not None:
        _assign_parse_conv_layer(assigner, block.shortcut_func, f"{prefix}.shortcut_func")
    _assign_parse_conv_layer(assigner, block.conv1, f"{prefix}.conv1")
    _assign_parse_conv_layer(assigner, block.conv2, f"{prefix}.conv2")


def load_parsenet_weights(
    model: ParseNet,
    state_dict: Mapping[str, np.ndarray],
    *,
    strict: bool = True,
) -> ParseNet:
    """Load PyTorch facexlib ParseNet weights into a Flax NNX :class:`ParseNet` module."""
    assigner = _StateAssigner(state_dict, strict=strict)

    for idx, layer in enumerate(model.encoder):
        if isinstance(layer, _ParseConvLayer):
            _assign_parse_conv_layer(assigner, layer, f"encoder.{idx}")
        else:
            _assign_parse_resblock(assigner, layer, f"encoder.{idx}")

    for idx, block in enumerate(model.body):
        _assign_parse_resblock(assigner, block, f"body.{idx}")

    for idx, block in enumerate(model.decoder):
        _assign_parse_resblock(assigner, block, f"decoder.{idx}")

    _assign_parse_conv_layer(assigner, model.out_img_conv, "out_img_conv")
    _assign_parse_conv_layer(assigner, model.out_mask_conv, "out_mask_conv")

    assigner.finalize()
    return model


def _assign_modulated_conv(
    assigner: _StateAssigner,
    mod_conv: ModulatedConv2d,
    prefix: str,
) -> None:
    assigner.assign_linear(mod_conv.modulation, f"{prefix}.modulation")
    w = assigner.get(f"{prefix}.weight")
    if w is not None:
        # PyTorch ModulatedConv2d.weight has 5D shape (1, O, I, kH, kW)
        if w.ndim == 5 and w.shape[0] == 1:
            w = w[0]
        assigner._assign_var(mod_conv.weight, np.transpose(w, (2, 3, 1, 0)), f"{prefix}.weight")


def _assign_styled_conv(assigner: _StateAssigner, block: StyledConv, prefix: str) -> None:
    _assign_modulated_conv(assigner, block.modulated_conv, f"{prefix}.modulated_conv")
    w = assigner.get(f"{prefix}.weight")
    if w is not None:
        assigner._assign_var(block.weight, w.reshape(block.weight[...].shape), f"{prefix}.weight")
    b = assigner.get(f"{prefix}.bias")
    if b is not None:
        # PyTorch (1, C, 1, 1) -> Flax (1, 1, 1, C)
        assigner._assign_var(block.bias, np.transpose(b, (0, 2, 3, 1)), f"{prefix}.bias")


def _assign_to_rgb(assigner: _StateAssigner, to_rgb: ToRGB, prefix: str) -> None:
    _assign_modulated_conv(assigner, to_rgb.modulated_conv, f"{prefix}.modulated_conv")
    b = assigner.get(f"{prefix}.bias")
    if b is not None:
        assigner._assign_var(to_rgb.bias, np.transpose(b, (0, 2, 3, 1)), f"{prefix}.bias")


def _assign_gfpgan_resblock(
    assigner: _StateAssigner,
    block: _GFPGANResBlock,
    prefix: str,
) -> None:
    assigner.assign_conv(block.conv1, f"{prefix}.conv1")
    assigner.assign_conv(block.conv2, f"{prefix}.conv2")
    assigner.assign_conv(block.skip, f"{prefix}.skip")


def _assign_sft_head(
    assigner: _StateAssigner,
    head: _SFTConditionHead,
    prefix: str,
) -> None:
    assigner.assign_conv(head.conv1, f"{prefix}.0")
    assigner.assign_conv(head.conv2, f"{prefix}.2")


def _assign_stylegan2_decoder(
    assigner: _StateAssigner,
    decoder: StyleGAN2GeneratorCSFT,
    prefix: str,
) -> None:
    for idx, linear in enumerate(decoder.style_mlp):
        # PyTorch style_mlp: [NormStyleCode (0), Linear (1), LeakyReLU (2), Linear (3), ...]
        assigner.assign_linear(linear, f"{prefix}.style_mlp.{2 * idx + 1}")

    const_w = assigner.get(f"{prefix}.constant_input.weight")
    if const_w is not None:
        assigner._assign_var(
            decoder.constant_input.weight,
            np.transpose(const_w, (0, 2, 3, 1)),
            f"{prefix}.constant_input.weight",
        )

    _assign_styled_conv(assigner, decoder.style_conv1, f"{prefix}.style_conv1")
    _assign_to_rgb(assigner, decoder.to_rgb1, f"{prefix}.to_rgb1")

    for idx, conv in enumerate(decoder.style_convs):
        _assign_styled_conv(assigner, conv, f"{prefix}.style_convs.{idx}")
    for idx, to_rgb in enumerate(decoder.to_rgbs):
        _assign_to_rgb(assigner, to_rgb, f"{prefix}.to_rgbs.{idx}")
    for idx, noise_buf in enumerate(decoder.noises):
        n_arr = assigner.get(f"{prefix}.noises.noise{idx}")
        if n_arr is not None:
            assigner._assign_var(
                noise_buf,
                np.transpose(n_arr, (0, 2, 3, 1)),
                f"{prefix}.noises.noise{idx}",
            )


def load_gfpgan_weights(
    model: GFPGANv1Clean,
    state_dict: Mapping[str, np.ndarray],
    *,
    strict: bool = True,
) -> GFPGANv1Clean:
    """Load PyTorch GFPGANv1Clean weights into a Flax NNX :class:`GFPGANv1Clean` module.

    Handles all NCHW->NHWC layout transpositions including permuting
    ``final_linear.weight`` columns from ``(C, 4, 4)`` flatten order to ``(4, 4, C)``
    flatten order so the forward pass stays natively NHWC with exact numerical parity.
    """
    assigner = _StateAssigner(state_dict, strict=strict)

    assigner.assign_conv(model.conv_body_first, "conv_body_first")
    for idx, block in enumerate(model.conv_body_down):
        _assign_gfpgan_resblock(assigner, block, f"conv_body_down.{idx}")
    assigner.assign_conv(model.final_conv, "final_conv")

    # final_linear: PyTorch flattens (B, C4, 4, 4) -> (B, C4*16); permute to (4, 4, C4)
    fl_w = assigner.get("final_linear.weight")
    if fl_w is not None:
        c4 = model.unet_channels[4]
        out_dim = fl_w.shape[0]
        if fl_w.shape[1] != c4 * 16:
            raise ValueError(
                f"Shape mismatch for 'final_linear.weight': expected input dim {c4 * 16}, "
                f"got {fl_w.shape[1]}."
            )
        fl_w_nhwc = fl_w.reshape(out_dim, c4, 4, 4).transpose(0, 2, 3, 1).reshape(out_dim, 16 * c4)
        assigner._assign_var(
            model.final_linear.kernel,
            np.transpose(fl_w_nhwc, (1, 0)),
            "final_linear.weight",
        )
    if model.final_linear.bias is not None:
        fl_b = assigner.get("final_linear.bias")
        if fl_b is not None:
            assigner._assign_var(model.final_linear.bias, fl_b, "final_linear.bias")

    for idx, block in enumerate(model.conv_body_up):
        _assign_gfpgan_resblock(assigner, block, f"conv_body_up.{idx}")
    for idx, head in enumerate(model.to_rgb):
        assigner.assign_conv(head, f"toRGB.{idx}")
    for idx, head in enumerate(model.condition_scale):
        _assign_sft_head(assigner, head, f"condition_scale.{idx}")
    for idx, head in enumerate(model.condition_shift):
        _assign_sft_head(assigner, head, f"condition_shift.{idx}")

    _assign_stylegan2_decoder(assigner, model.stylegan_decoder, "stylegan_decoder")

    assigner.finalize()
    return model
