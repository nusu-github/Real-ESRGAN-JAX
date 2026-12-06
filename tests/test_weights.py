"""Tests for pure-Python PyTorch .pth reader, safetensors I/O, converters, and hub."""

from __future__ import annotations

import collections
import io
import os
import pickle
import struct
import zipfile
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.models import (
    VGG19_LAYER_NAMES,
    ActivationType,
    RRDBNet,
    RRDBNetConfig,
    SRVGGConfig,
    SRVGGNetCompact,
    UNetDiscriminatorSN,
    UNetDiscriminatorSNConfig,
    VGG19Config,
    VGG19FeatureExtractor,
)
from realesrgan_jax.types import Precision
from realesrgan_jax.weights import (
    PRETRAINED_MODELS,
    download_weights,
    load_discriminator_weights,
    load_nnx_safetensors,
    load_pytorch_state_dict,
    load_rrdbnet_weights,
    load_srvgg_weights,
    load_vgg19_weights,
    save_nnx_safetensors,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# ---------------------------------------------------------------------------
# Pure-Python synthetic PyTorch checkpoint writers (ZIP and legacy formats)
# ---------------------------------------------------------------------------

_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
# Pickle invoking os.system("echo") when loaded by an unrestricted unpickler.
_MALICIOUS_PICKLE = b"\x80\x02cos\nsystem\n(X\x04\x00\x00\x00echotR."

_DTYPE_TO_TORCH_STORAGE: dict[np.dtype[Any], str] = {
    np.dtype(np.float32): "FloatStorage",
    np.dtype(np.float64): "DoubleStorage",
    np.dtype(np.float16): "HalfStorage",
    np.dtype(np.int64): "LongStorage",
    np.dtype(np.int32): "IntStorage",
    np.dtype(np.uint8): "ByteStorage",
}


class _StorageTypeRef:
    """Global pickle reference emitting ``torch.<StorageName>``."""

    def __init__(self, storage_name: str) -> None:
        self.storage_name = storage_name

    def __reduce__(self) -> tuple[Any, ...]:
        raise NotImplementedError


def _make_pickle_op_global(module: str, name: str) -> bytes:
    return f"c{module}\n{name}\n".encode("ascii")


def _write_pytorch_zip_pth(
    path: Path,
    payload: dict[str, Any],
    *,
    bfloat16_keys: set[str] | None = None,
) -> None:
    """Serialize a nested dict of NumPy arrays into a genuine PyTorch ZIP ``.pth`` file."""
    bf16_keys = bfloat16_keys or set()
    storages: dict[str, bytes] = {}
    counter = 0

    class _FakeGlobal:
        def __init__(self, mod: str, name: str) -> None:
            self.__module__ = mod
            self.__name__ = name
            self.__qualname__ = name

    # Build a custom Pickler that emits real PyTorch persistent_id and _rebuild_tensor_v2 calls.
    class _StorageToken:
        def __init__(self, key: str, storage_name: str, numel: int) -> None:
            self.key = key
            self.storage_name = storage_name
            self.numel = numel

    class _TensorProxy:
        def __init__(
            self,
            token: _StorageToken,
            offset: int,
            shape: tuple[int, ...],
            stride: tuple[int, ...],
        ) -> None:
            self.token = token
            self.offset = offset
            self.shape = shape
            self.stride = stride

    def _wrap(obj: Any, name_hint: str = "") -> Any:
        nonlocal counter
        if isinstance(obj, dict):
            return collections.OrderedDict((k, _wrap(v, k)) for k, v in obj.items())
        if isinstance(obj, np.ndarray):
            key = str(counter)
            counter += 1
            if name_hint in bf16_keys:
                f32 = np.ascontiguousarray(obj, dtype=np.float32)
                u16 = (f32.view(np.uint32) >> np.uint32(16)).astype("<u2")
                storages[key] = u16.tobytes()
                storage_name = "BFloat16Storage"
                arr = f32
            else:
                arr = obj.copy() if obj.ndim == 0 else np.ascontiguousarray(obj)
                storages[key] = arr.tobytes()
                storage_name = _DTYPE_TO_TORCH_STORAGE[arr.dtype]
            elem_strides = tuple(s // arr.dtype.itemsize for s in arr.strides)
            tok = _StorageToken(key, storage_name, arr.size)
            return _TensorProxy(tok, 0, arr.shape, elem_strides)
        return obj

    wrapped = _wrap(payload)

    # Create dynamic module-level callables via pickle dispatch_table.
    buf = io.BytesIO()

    class _TorchZipPickler(pickle._Pickler):  # type: ignore[attr-defined]
        save_global: Callable[[Any, str | None], None]

        def persistent_id(self, obj: Any) -> Any:
            if isinstance(obj, _StorageToken):
                # Use a callable class proxy so Pickler emits GLOBAL torch.<StorageName>
                return ("storage", _storage_cls(obj.storage_name), obj.key, "cpu", obj.numel)
            return None

    storage_classes: dict[str, type] = {}

    def _storage_cls(name: str) -> type:
        if name not in storage_classes:
            cls = type(name, (), {"__module__": "torch"})
            storage_classes[name] = cls
        return storage_classes[name]

    rebuild_fn = type("_rebuild_tensor_v2", (), {"__module__": "torch._utils"})

    def _reduce_proxy(p: _TensorProxy) -> tuple[Any, ...]:
        return (
            rebuild_fn,
            (p.token, p.offset, p.shape, p.stride, False, collections.OrderedDict()),
        )

    pickler = _TorchZipPickler(buf, protocol=2)
    pickler.dispatch_table = {_TensorProxy: _reduce_proxy}  # type: ignore[assignment]
    # Patch save_global to emit torch.* without requiring torch to be imported.
    orig_save_global = pickler.save_global

    def _save_global(obj: Any, name: str | None = None) -> None:
        mod = getattr(obj, "__module__", None)
        if mod in ("torch", "torch._utils"):
            buf.write(_make_pickle_op_global(mod, obj.__name__))
            return
        orig_save_global(obj, name)

    pickler.save_global = _save_global
    pickler.dump(wrapped)

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
        zf.writestr("archive/byteorder", "little")
        for k, raw in storages.items():
            zf.writestr(f"archive/data/{k}", raw)


def _write_pytorch_legacy_pth(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Serialize a dict of float32 arrays into a legacy (PyTorch < 1.6) ``.pth`` file."""
    storage_keys: list[str] = []
    storage_blobs: list[tuple[int, bytes]] = []

    class _LegacyToken:
        def __init__(self, key: str, numel: int) -> None:
            self.key = key
            self.numel = numel

    class _LegacyProxy:
        def __init__(
            self,
            token: _LegacyToken,
            shape: tuple[int, ...],
            stride: tuple[int, ...],
        ) -> None:
            self.token = token
            self.shape = shape
            self.stride = stride

    float_storage_cls = type("FloatStorage", (), {"__module__": "torch"})
    rebuild_cls = type("_rebuild_tensor_v2", (), {"__module__": "torch._utils"})

    wrapped = collections.OrderedDict()
    for idx, (k, arr) in enumerate(tensors.items()):
        c_arr = np.ascontiguousarray(arr, dtype=np.float32)
        skey = str(idx)
        storage_keys.append(skey)
        storage_blobs.append((c_arr.size, c_arr.tobytes()))
        elem_strides = tuple(s // c_arr.dtype.itemsize for s in c_arr.strides)
        wrapped[k] = _LegacyProxy(_LegacyToken(skey, c_arr.size), c_arr.shape, elem_strides)

    with path.open("wb") as f:
        pickle.dump(0x1950A86A20F9469CFC6C, f, protocol=2)
        pickle.dump(1001, f, protocol=2)
        pickle.dump({"protocol_version": 1001, "little_endian": True}, f, protocol=2)

        class _LegacyPickler(pickle._Pickler):  # type: ignore[attr-defined]
            save_global: Callable[[Any, str | None], None]

            def persistent_id(self, obj: Any) -> Any:
                if isinstance(obj, _LegacyToken):
                    return ("storage", float_storage_cls, obj.key, "cpu", obj.numel, None)
                return None

        p = _LegacyPickler(f, protocol=2)
        p.dispatch_table = {  # type: ignore[assignment]
            _LegacyProxy: lambda pr: (
                rebuild_cls,
                (pr.token, 0, pr.shape, pr.stride, False, collections.OrderedDict()),
            )
        }
        orig_sg = p.save_global

        def _sg(obj: Any, name: str | None = None) -> None:
            mod = getattr(obj, "__module__", None)
            if mod in ("torch", "torch._utils"):
                f.write(_make_pickle_op_global(mod, obj.__name__))
                return
            orig_sg(obj, name)

        p.save_global = _sg
        p.dump(wrapped)
        pickle.dump(storage_keys, f, protocol=2)
        for numel, raw in storage_blobs:
            f.write(struct.pack("<q", numel))
            f.write(raw)


def _numpy_conv2d_nchw_pad1(
    x_nhwc: np.ndarray,
    weight_oihw: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
) -> np.ndarray:
    """Reference NumPy 2D convolution using PyTorch (O, I, kH, kW) layout with padding=1."""
    b, h, w, _c_in = x_nhwc.shape
    c_out, _, kh, kw = weight_oihw.shape
    padded = np.pad(x_nhwc, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    out_h = (h + 2 - kh) // stride + 1
    out_w = (w + 2 - kw) // stride + 1
    out = np.zeros((b, out_h, out_w, c_out), dtype=np.float32)
    for oy in range(out_h):
        for ox in range(out_w):
            patch = padded[:, oy * stride : oy * stride + kh, ox * stride : ox * stride + kw, :]
            # patch: (B, kH, kW, I), weight: (O, I, kH, kW)
            out[:, oy, ox, :] = np.einsum("bhwi,oihw->bo", patch, weight_oihw)
    if bias is not None:
        out += bias.reshape(1, 1, 1, c_out)
    return out


class TestPyTorchIOAndSafetensors:
    def test_zip_checkpoint_params_ema_preference_and_dtypes(self, tmp_path: Path) -> None:
        pth = tmp_path / "model.pth"
        rng = np.random.default_rng(0)
        ema_w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
        raw_w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
        half_v = rng.standard_normal((4,)).astype(np.float16)
        bf16_v = np.array([1.0, -2.5, 0.25, 3.5], dtype=np.float32)
        scalar_i = np.array(42, dtype=np.int64)

        _write_pytorch_zip_pth(
            pth,
            {
                "params": {"w": raw_w},
                "params_ema": {"w": ema_w, "h": half_v, "bf": bf16_v, "step": scalar_i},
            },
            bfloat16_keys={"bf"},
        )

        # Default prefers params_ema over params.
        sd = load_pytorch_state_dict(pth)
        np.testing.assert_array_equal(sd["w"], ema_w)
        np.testing.assert_array_equal(sd["h"], half_v)
        np.testing.assert_allclose(sd["bf"], bf16_v, atol=1e-2)
        assert sd["step"].shape == ()
        assert int(sd["step"]) == 42

        # Explicit key="params" selects raw params.
        sd_params = load_pytorch_state_dict(pth, key="params")
        np.testing.assert_array_equal(sd_params["w"], raw_w)

        with pytest.raises(ValueError, match="not found"):
            load_pytorch_state_dict(pth, key="missing_key")

    def test_legacy_checkpoint_loader(self, tmp_path: Path) -> None:
        pth = tmp_path / "legacy_vgg.pth"
        rng = np.random.default_rng(1)
        w = rng.standard_normal((8, 3, 3, 3)).astype(np.float32)
        b = rng.standard_normal((8,)).astype(np.float32)
        _write_pytorch_legacy_pth(pth, {"features.0.weight": w, "features.0.bias": b})

        sd = load_pytorch_state_dict(pth)
        np.testing.assert_array_equal(sd["features.0.weight"], w)
        np.testing.assert_array_equal(sd["features.0.bias"], b)

    def test_restricted_unpickler_allows_builtins_and_blocks_arbitrary_globals(
        self, tmp_path: Path
    ) -> None:
        # Allowed builtins global (e.g. builtins.set / builtins.slice) inside metadata.
        pth_ok = tmp_path / "with_builtins.pth"
        rng = np.random.default_rng(9)
        w = rng.standard_normal((2, 2)).astype(np.float32)
        _write_pytorch_zip_pth(
            pth_ok,
            {
                "params": {"w": w},
                "meta": {"tags": {"a", "b"}, "window": slice(0, 2)},
            },
        )
        sd_ok = load_pytorch_state_dict(pth_ok)
        np.testing.assert_array_equal(sd_ok["w"], w)

        pth = tmp_path / "malicious.pth"
        # Pickle containing os.system call inside a zip archive.
        bad_pkl = b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R."
        with zipfile.ZipFile(pth, "w") as zf:
            zf.writestr("archive/data.pkl", bad_pkl)
        with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
            load_pytorch_state_dict(pth)

    @pytest.mark.parametrize(
        ("records", "error", "match"),
        [
            # Malicious global in the legacy magic-number header.
            (("malicious",), pickle.UnpicklingError, "Disallowed global"),
            (
                (_LEGACY_MAGIC, 1001, {"little_endian": True}, {}, "malicious"),
                pickle.UnpicklingError,
                "Disallowed global",
            ),
            ((0xDEADBEEF,), ValueError, "magic"),
            ((_LEGACY_MAGIC, 1001, [1, 2, 3], {}, []), ValueError, "sys_info"),
            ((_LEGACY_MAGIC, 1001, {"little_endian": True}, {}, "ab"), ValueError, "storage_keys"),
        ],
        ids=["header-global", "storage-keys-global", "bad-magic", "sys-info", "storage-keys"],
    )
    def test_legacy_reader_rejects_malicious_or_malformed_records(
        self,
        tmp_path: Path,
        records: tuple[Any, ...],
        error: type[Exception],
        match: str,
    ) -> None:
        pth = tmp_path / "legacy.pth"
        with pth.open("wb") as f:
            for record in records:
                if record == "malicious":
                    f.write(_MALICIOUS_PICKLE)
                else:
                    pickle.dump(record, f, protocol=2)
        with pytest.raises(error, match=match):
            load_pytorch_state_dict(pth)

    def test_safetensors_roundtrip_and_strict_checks(self, tmp_path: Path) -> None:
        cfg = UNetDiscriminatorSNConfig(num_feat=8, param_dtype=Precision.BFLOAT16)
        src = UNetDiscriminatorSN(cfg, rngs=nnx.Rngs(11))
        dst = UNetDiscriminatorSN(cfg, rngs=nnx.Rngs(99))

        st_path = tmp_path / "disc.safetensors"
        save_nnx_safetensors(src, st_path)
        load_nnx_safetensors(dst, st_path, strict=True)

        x = jax.random.uniform(jax.random.key(3), (1, 16, 16, 3))
        np.testing.assert_array_equal(
            src(x, update_stats=False),
            dst(x, update_stats=False),
        )

        # Mismatched architecture must fail strict loading.
        wrong_dst = UNetDiscriminatorSN(UNetDiscriminatorSNConfig(num_feat=16), rngs=nnx.Rngs(0))
        with pytest.raises(ValueError, match="Shape mismatch"):
            load_nnx_safetensors(wrong_dst, st_path, strict=True)


class TestWeightConverters:
    def test_load_rrdbnet_weights_exact_conv_parity_and_errors(self) -> None:
        cfg = RRDBNetConfig(scale=4, num_feat=4, num_block=1, num_grow_ch=2)
        model = RRDBNet(cfg, rngs=nnx.Rngs(0))
        rng = np.random.default_rng(7)

        sd: dict[str, np.ndarray] = {
            "conv_first.weight": rng.standard_normal((4, 3, 3, 3)).astype(np.float32),
            "conv_first.bias": rng.standard_normal((4,)).astype(np.float32),
            "conv_body.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32),
            "conv_body.bias": rng.standard_normal((4,)).astype(np.float32),
            "conv_up1.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32),
            "conv_up1.bias": rng.standard_normal((4,)).astype(np.float32),
            "conv_up2.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32),
            "conv_up2.bias": rng.standard_normal((4,)).astype(np.float32),
            "conv_hr.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32),
            "conv_hr.bias": rng.standard_normal((4,)).astype(np.float32),
            "conv_last.weight": rng.standard_normal((3, 4, 3, 3)).astype(np.float32),
            "conv_last.bias": rng.standard_normal((3,)).astype(np.float32),
        }
        for rdb in ("rdb1", "rdb2", "rdb3"):
            in_ch_list = [4, 6, 8, 10, 12]
            out_ch_list = [2, 2, 2, 2, 4]
            for c_idx, (ic, oc) in enumerate(zip(in_ch_list, out_ch_list, strict=True), start=1):
                sd[f"body.0.{rdb}.conv{c_idx}.weight"] = rng.standard_normal((oc, ic, 3, 3)).astype(
                    np.float32
                )
                sd[f"body.0.{rdb}.conv{c_idx}.bias"] = rng.standard_normal((oc,)).astype(np.float32)

        load_rrdbnet_weights(model, sd)

        # Verify conv_first reproduces reference NCHW convolution math identically.
        x = rng.standard_normal((1, 5, 6, 3)).astype(np.float32)
        ref = _numpy_conv2d_nchw_pad1(x, sd["conv_first.weight"], sd["conv_first.bias"])
        actual = np.asarray(model.conv_first(jnp.asarray(x)))
        np.testing.assert_allclose(actual, ref, atol=1e-5)

        # Unexpected key raises ValueError.
        with pytest.raises(ValueError, match="unexpected"):
            load_rrdbnet_weights(model, {**sd, "extra.weight": np.zeros((1,))})

        # Missing key raises ValueError.
        sd_missing = dict(sd)
        del sd_missing["conv_last.bias"]
        with pytest.raises(ValueError, match="missing"):
            load_rrdbnet_weights(model, sd_missing)

    def test_load_rrdbnet_weights_scanned_body(self) -> None:
        rng = np.random.default_rng(17)
        num_block = 2
        sd: dict[str, np.ndarray] = {
            "conv_first.weight": (rng.standard_normal((4, 3, 3, 3)) * 0.1).astype(np.float32),
            "conv_first.bias": (rng.standard_normal((4,)) * 0.1).astype(np.float32),
            "conv_body.weight": (rng.standard_normal((4, 4, 3, 3)) * 0.1).astype(np.float32),
            "conv_body.bias": (rng.standard_normal((4,)) * 0.1).astype(np.float32),
            "conv_up1.weight": (rng.standard_normal((4, 4, 3, 3)) * 0.1).astype(np.float32),
            "conv_up1.bias": (rng.standard_normal((4,)) * 0.1).astype(np.float32),
            "conv_up2.weight": (rng.standard_normal((4, 4, 3, 3)) * 0.1).astype(np.float32),
            "conv_up2.bias": (rng.standard_normal((4,)) * 0.1).astype(np.float32),
            "conv_hr.weight": (rng.standard_normal((4, 4, 3, 3)) * 0.1).astype(np.float32),
            "conv_hr.bias": (rng.standard_normal((4,)) * 0.1).astype(np.float32),
            "conv_last.weight": (rng.standard_normal((3, 4, 3, 3)) * 0.1).astype(np.float32),
            "conv_last.bias": (rng.standard_normal((3,)) * 0.1).astype(np.float32),
        }
        in_ch_list = [4, 6, 8, 10, 12]
        out_ch_list = [2, 2, 2, 2, 4]
        for idx in range(num_block):
            for rdb in ("rdb1", "rdb2", "rdb3"):
                for c_idx, (ic, oc) in enumerate(
                    zip(in_ch_list, out_ch_list, strict=True), start=1
                ):
                    sd[f"body.{idx}.{rdb}.conv{c_idx}.weight"] = (
                        rng.standard_normal((oc, ic, 3, 3)) * 0.1
                    ).astype(np.float32)
                    sd[f"body.{idx}.{rdb}.conv{c_idx}.bias"] = (
                        rng.standard_normal((oc,)) * 0.1
                    ).astype(np.float32)

        plain = RRDBNet(
            RRDBNetConfig(scale=4, num_feat=4, num_block=num_block, num_grow_ch=2, scan_body=False),
            rngs=nnx.Rngs(0),
        )
        scanned = RRDBNet(
            RRDBNetConfig(scale=4, num_feat=4, num_block=num_block, num_grow_ch=2, scan_body=True),
            rngs=nnx.Rngs(1),
        )
        load_rrdbnet_weights(plain, sd)
        load_rrdbnet_weights(scanned, sd)

        x = jax.random.uniform(jax.random.key(4), (1, 6, 6, 3))
        np.testing.assert_allclose(
            np.asarray(scanned(x)), np.asarray(plain(x)), rtol=1e-5, atol=1e-5
        )

        sd_missing = dict(sd)
        del sd_missing["body.1.rdb2.conv3.bias"]
        with pytest.raises(ValueError, match="missing"):
            load_rrdbnet_weights(scanned, sd_missing)

        with pytest.raises(ValueError, match="unexpected"):
            load_rrdbnet_weights(scanned, {**sd, "body.0.extra": np.zeros((1,))})

    def test_load_srvgg_weights_prelu_and_conv_parity(self) -> None:
        cfg = SRVGGConfig(num_feat=4, num_conv=2, upscale=2, act_type=ActivationType.PRELU)
        model = SRVGGNetCompact(cfg, rngs=nnx.Rngs(0))
        rng = np.random.default_rng(13)

        sd = {
            "body.0.weight": rng.standard_normal((4, 3, 3, 3)).astype(np.float32),
            "body.0.bias": rng.standard_normal((4,)).astype(np.float32),
            "body.1.weight": rng.standard_normal((4,)).astype(np.float32),
            "body.2.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32),
            "body.2.bias": rng.standard_normal((4,)).astype(np.float32),
            "body.3.weight": rng.standard_normal((4,)).astype(np.float32),
            "body.4.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32),
            "body.4.bias": rng.standard_normal((4,)).astype(np.float32),
            "body.5.weight": rng.standard_normal((4,)).astype(np.float32),
            "body.6.weight": rng.standard_normal((12, 4, 3, 3)).astype(np.float32),
            "body.6.bias": rng.standard_normal((12,)).astype(np.float32),
        }
        load_srvgg_weights(model, sd)
        np.testing.assert_allclose(np.asarray(model.prelus[1].weight[...]), sd["body.3.weight"])

        x = rng.standard_normal((1, 4, 4, 3)).astype(np.float32)
        ref = _numpy_conv2d_nchw_pad1(x, sd["body.0.weight"], sd["body.0.bias"])
        np.testing.assert_allclose(np.asarray(model.convs[0](jnp.asarray(x))), ref, atol=1e-5)

    def test_load_discriminator_weights_spectral_norm_exact_sigma(self) -> None:
        cfg = UNetDiscriminatorSNConfig(num_in_ch=3, num_feat=4)
        disc = UNetDiscriminatorSN(cfg, rngs=nnx.Rngs(0))
        rng = np.random.default_rng(21)

        sd: dict[str, np.ndarray] = {
            "conv0.weight": rng.standard_normal((4, 3, 3, 3)).astype(np.float32),
            "conv0.bias": rng.standard_normal((4,)).astype(np.float32),
            "conv9.weight": rng.standard_normal((1, 4, 3, 3)).astype(np.float32),
            "conv9.bias": rng.standard_normal((1,)).astype(np.float32),
        }
        sn_specs = [
            ("conv1", 8, 4, 4),
            ("conv2", 16, 8, 4),
            ("conv3", 32, 16, 4),
            ("conv4", 16, 32, 3),
            ("conv5", 8, 16, 3),
            ("conv6", 4, 8, 3),
            ("conv7", 4, 4, 3),
            ("conv8", 4, 4, 3),
        ]
        for name, out_c, in_c, k in sn_specs:
            w = rng.standard_normal((out_c, in_c, k, k)).astype(np.float32)
            u = rng.standard_normal((out_c,)).astype(np.float32)
            u /= np.linalg.norm(u)
            v = w.reshape(out_c, -1).T @ u
            v /= np.linalg.norm(v)
            sd[f"{name}.weight_orig"] = w
            sd[f"{name}.weight_u"] = u
            sd[f"{name}.weight_v"] = v

        load_discriminator_weights(disc, sd)

        # In eval mode (update_stats=False), conv1 must use exact sigma = u @ W_mat @ v.
        w1 = sd["conv1.weight_orig"]
        u1 = sd["conv1.weight_u"]
        v1 = sd["conv1.weight_v"]
        sigma1 = float(u1 @ (w1.reshape(8, -1) @ v1))
        w1_sn_expected = w1 / sigma1

        x = rng.standard_normal((1, 8, 8, 4)).astype(np.float32)
        ref = _numpy_conv2d_nchw_pad1(x, w1_sn_expected, bias=None, stride=2)
        actual = np.asarray(disc.conv1(jnp.asarray(x), update_stats=False))
        np.testing.assert_allclose(actual, ref, atol=1e-5)

    def test_load_vgg19_weights_torchvision_and_unexpected(self) -> None:
        cfg = VGG19Config(layer_names=("conv1_2", "conv2_1"))
        vgg = VGG19FeatureExtractor(cfg, rngs=nnx.Rngs(0))
        rng = np.random.default_rng(31)

        idx_of = {n: i for i, n in enumerate(VGG19_LAYER_NAMES)}
        sd = {
            f"features.{idx_of['conv1_1']}.weight": rng.standard_normal((64, 3, 3, 3)).astype(
                np.float32
            ),
            f"features.{idx_of['conv1_1']}.bias": rng.standard_normal((64,)).astype(np.float32),
            f"features.{idx_of['conv1_2']}.weight": rng.standard_normal((64, 64, 3, 3)).astype(
                np.float32
            ),
            f"features.{idx_of['conv1_2']}.bias": rng.standard_normal((64,)).astype(np.float32),
            f"features.{idx_of['conv2_1']}.weight": rng.standard_normal((128, 64, 3, 3)).astype(
                np.float32
            ),
            f"features.{idx_of['conv2_1']}.bias": rng.standard_normal((128,)).astype(np.float32),
            # Unused deeper feature layer and classifier weights should be ignored cleanly.
            f"features.{idx_of['conv2_2']}.weight": np.zeros((128, 128, 3, 3), dtype=np.float32),
            "classifier.0.weight": np.zeros((4, 4), dtype=np.float32),
        }
        load_vgg19_weights(vgg, sd)

        # Unrecognized key prefix must still raise ValueError.
        with pytest.raises(ValueError, match="unexpected"):
            load_vgg19_weights(vgg, {**sd, "bogus.weight": np.zeros((1,))})

        # Unprefixed named VGG19 state_dict ignores deeper conv*_* layers when truncated.
        named_sd = {
            "conv1_1.weight": sd[f"features.{idx_of['conv1_1']}.weight"],
            "conv1_1.bias": sd[f"features.{idx_of['conv1_1']}.bias"],
            "conv1_2.weight": sd[f"features.{idx_of['conv1_2']}.weight"],
            "conv1_2.bias": sd[f"features.{idx_of['conv1_2']}.bias"],
            "conv2_1.weight": sd[f"features.{idx_of['conv2_1']}.weight"],
            "conv2_1.bias": sd[f"features.{idx_of['conv2_1']}.bias"],
            "conv5_4.weight": np.zeros((512, 512, 3, 3), dtype=np.float32),
            "conv5_4.bias": np.zeros((512,), dtype=np.float32),
        }
        load_vgg19_weights(vgg, named_sd, ignore_unused=True)
        with pytest.raises(ValueError, match="unexpected"):
            load_vgg19_weights(vgg, {**named_sd, "conv5_4.bogus": np.zeros((1,))})


class TestPretrainedHub:
    def test_registry_invariants_and_cache_hit(self, tmp_path: Path) -> None:
        # Registry is read-only.
        with pytest.raises(TypeError):
            PRETRAINED_MODELS["new"] = None  # type: ignore[index]

        for name, spec in PRETRAINED_MODELS.items():
            assert spec.name == name
            assert spec.url.startswith("https://")
            assert spec.filename.endswith(".pth")
            if spec.dni_pair is not None:
                assert spec.dni_pair in PRETRAINED_MODELS

        # Cache hit avoids any network request.
        cached = tmp_path / "RealESRGAN_x4plus.pth"
        cached.write_bytes(b"stub")
        resolved = download_weights("RealESRGAN_x4plus", cache_dir=tmp_path)
        assert resolved == cached
        assert os.path.isfile(resolved)

        with pytest.raises(ValueError, match="Unknown pretrained model"):
            download_weights("nonexistent_model_name", cache_dir=tmp_path)
