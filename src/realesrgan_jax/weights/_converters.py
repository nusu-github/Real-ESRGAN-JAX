"""Exact NCHW-to-NHWC PyTorch weight converters for Flax NNX models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from realesrgan_jax.models import (
    RRDB,
    VGG19_LAYER_NAMES,
    RRDBNet,
    SpectralNormConv,
    SRVGGNetCompact,
    UNetDiscriminatorSN,
    VGG19FeatureExtractor,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from flax import nnx


def _transpose_conv2d(weight: np.ndarray, key: str) -> np.ndarray:
    """Transpose PyTorch Conv2d weight ``(O, I, kH, kW)`` to JAX ``(kH, kW, I, O)``."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D Conv2d kernel for '{key}', got shape {weight.shape}")
    return np.transpose(weight, (2, 3, 1, 0))


def _assign_array(var: nnx.Variable[jnp.ndarray], arr: np.ndarray, key: str) -> None:
    """Validate shape and write a NumPy array into an NNX variable."""
    expected_shape = tuple(var[...].shape)
    actual_shape = tuple(arr.shape)
    if actual_shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for key '{key}': expected {expected_shape}, got {actual_shape}"
        )
    var[...] = jnp.asarray(arr, dtype=var[...].dtype)


def _load_conv2d(
    conv: nnx.Conv,
    state_dict: Mapping[str, np.ndarray],
    prefix: str,
    used_keys: set[str],
    missing_keys: list[str],
) -> None:
    w_key = f"{prefix}.weight"
    if w_key in state_dict:
        used_keys.add(w_key)
        _assign_array(conv.kernel, _transpose_conv2d(state_dict[w_key], w_key), w_key)
    else:
        missing_keys.append(w_key)

    if conv.bias is not None:
        b_key = f"{prefix}.bias"
        if b_key in state_dict:
            used_keys.add(b_key)
            _assign_array(conv.bias, state_dict[b_key], b_key)
        else:
            missing_keys.append(b_key)


def _load_sn_conv2d(
    conv: SpectralNormConv,
    state_dict: Mapping[str, np.ndarray],
    prefix: str,
    used_keys: set[str],
    missing_keys: list[str],
) -> None:
    w_key = f"{prefix}.weight_orig"
    u_key = f"{prefix}.weight_u"
    v_key = f"{prefix}.weight_v"

    if w_key in state_dict:
        used_keys.add(w_key)
        _assign_array(conv.kernel, _transpose_conv2d(state_dict[w_key], w_key), w_key)
    else:
        missing_keys.append(w_key)

    if u_key in state_dict:
        used_keys.add(u_key)
        _assign_array(conv.u, state_dict[u_key], u_key)
    else:
        missing_keys.append(u_key)

    if v_key in state_dict:
        used_keys.add(v_key)
        _assign_array(conv.v, state_dict[v_key], v_key)
    else:
        missing_keys.append(v_key)

    if conv.bias is not None:
        b_key = f"{prefix}.bias"
        if b_key in state_dict:
            used_keys.add(b_key)
            _assign_array(conv.bias, state_dict[b_key], b_key)
        else:
            missing_keys.append(b_key)


def _check_keys(
    model_name: str,
    missing_keys: list[str],
    unexpected_keys: list[str],
) -> None:
    if not missing_keys and not unexpected_keys:
        return
    parts: list[str] = []
    if missing_keys:
        parts.append(f"missing ({len(missing_keys)}): {missing_keys[:10]}")
    if unexpected_keys:
        parts.append(f"unexpected ({len(unexpected_keys)}): {unexpected_keys[:10]}")
    raise ValueError(f"Weight key mismatch for {model_name}: {'; '.join(parts)}")


def load_rrdbnet_weights(
    model: RRDBNet,
    state_dict: Mapping[str, np.ndarray],
) -> None:
    """Load BasicSR / Real-ESRGAN PyTorch weights into an :class:`RRDBNet` in place.

    Transposes all Conv2d kernels from ``(O, I, H, W)`` to ``(H, W, I, O)`` and
    verifies an exact 1-to-1 key match. Supports both standard list trunks
    (``scan_body=False``) and stacked scanned trunks (``scan_body=True``).

    Args:
        model: Target :class:`RRDBNet` instance.
        state_dict: Mapping of PyTorch parameter names to NumPy arrays.

    Raises:
        ValueError: If any expected key is missing, unexpected keys are present,
            or any tensor shape mismatches.
    """
    used_keys: set[str] = set()
    missing_keys: list[str] = []

    _load_conv2d(model.conv_first, state_dict, "conv_first", used_keys, missing_keys)

    if isinstance(model.body, RRDB):
        num_block = model.config.num_block
        for rdb_name, rdb in (
            ("rdb1", model.body.rdb1),
            ("rdb2", model.body.rdb2),
            ("rdb3", model.body.rdb3),
        ):
            for conv_name, conv in (
                ("conv1", rdb.conv1),
                ("conv2", rdb.conv2),
                ("conv3", rdb.conv3),
                ("conv4", rdb.conv4),
                ("conv5", rdb.conv5),
            ):
                kernel_slices: list[np.ndarray] = []
                for block_idx in range(num_block):
                    w_key = f"body.{block_idx}.{rdb_name}.{conv_name}.weight"
                    if w_key in state_dict:
                        used_keys.add(w_key)
                        kernel_slices.append(_transpose_conv2d(state_dict[w_key], w_key))
                    else:
                        missing_keys.append(w_key)
                if len(kernel_slices) == num_block:
                    _assign_array(
                        conv.kernel,
                        np.stack(kernel_slices, axis=0),
                        f"body.*.{rdb_name}.{conv_name}.weight",
                    )

                if conv.bias is not None:
                    bias_slices: list[np.ndarray] = []
                    for block_idx in range(num_block):
                        b_key = f"body.{block_idx}.{rdb_name}.{conv_name}.bias"
                        if b_key in state_dict:
                            used_keys.add(b_key)
                            bias_slices.append(state_dict[b_key])
                        else:
                            missing_keys.append(b_key)
                    if len(bias_slices) == num_block:
                        _assign_array(
                            conv.bias,
                            np.stack(bias_slices, axis=0),
                            f"body.*.{rdb_name}.{conv_name}.bias",
                        )
    else:
        for block_idx, block in enumerate(model.body):
            for rdb_name, rdb in (
                ("rdb1", block.rdb1),
                ("rdb2", block.rdb2),
                ("rdb3", block.rdb3),
            ):
                for conv_name, conv in (
                    ("conv1", rdb.conv1),
                    ("conv2", rdb.conv2),
                    ("conv3", rdb.conv3),
                    ("conv4", rdb.conv4),
                    ("conv5", rdb.conv5),
                ):
                    prefix = f"body.{block_idx}.{rdb_name}.{conv_name}"
                    _load_conv2d(conv, state_dict, prefix, used_keys, missing_keys)

    _load_conv2d(model.conv_body, state_dict, "conv_body", used_keys, missing_keys)
    _load_conv2d(model.conv_up1, state_dict, "conv_up1", used_keys, missing_keys)
    _load_conv2d(model.conv_up2, state_dict, "conv_up2", used_keys, missing_keys)
    _load_conv2d(model.conv_hr, state_dict, "conv_hr", used_keys, missing_keys)
    _load_conv2d(model.conv_last, state_dict, "conv_last", used_keys, missing_keys)

    unexpected_keys = sorted(set(state_dict.keys()) - used_keys)
    _check_keys("RRDBNet", missing_keys, unexpected_keys)


def load_srvgg_weights(
    model: SRVGGNetCompact,
    state_dict: Mapping[str, np.ndarray],
) -> None:
    """Load Real-ESRGAN PyTorch weights into an :class:`SRVGGNetCompact` in place.

    Maps ``body.{2*i}.weight/bias`` to convolution ``i`` and
    ``body.{2*i + 1}.weight`` to PReLU ``i`` (when ``act_type == "prelu"``).

    Args:
        model: Target :class:`SRVGGNetCompact` instance.
        state_dict: Mapping of PyTorch parameter names to NumPy arrays.

    Raises:
        ValueError: If any expected key is missing, unexpected keys are present,
            or any tensor shape mismatches.
    """
    used_keys: set[str] = set()
    missing_keys: list[str] = []

    for i, conv in enumerate(model.convs):
        _load_conv2d(conv, state_dict, f"body.{2 * i}", used_keys, missing_keys)

    for i, prelu in enumerate(model.prelus):
        p_key = f"body.{2 * i + 1}.weight"
        if p_key in state_dict:
            used_keys.add(p_key)
            _assign_array(prelu.weight, state_dict[p_key], p_key)
        else:
            missing_keys.append(p_key)

    unexpected_keys = sorted(set(state_dict.keys()) - used_keys)
    _check_keys("SRVGGNetCompact", missing_keys, unexpected_keys)


def load_discriminator_weights(
    model: UNetDiscriminatorSN,
    state_dict: Mapping[str, np.ndarray],
) -> None:
    """Load Real-ESRGAN PyTorch weights into a :class:`UNetDiscriminatorSN` in place.

    Loads plain convolutions ``conv0`` and ``conv9`` as well as spectrally
    normalized convolutions ``conv1`` through ``conv8`` (``weight_orig``,
    ``weight_u``, and ``weight_v``).

    Args:
        model: Target :class:`UNetDiscriminatorSN` instance.
        state_dict: Mapping of PyTorch parameter names to NumPy arrays.

    Raises:
        ValueError: If any expected key is missing, unexpected keys are present,
            or any tensor shape mismatches.
    """
    used_keys: set[str] = set()
    missing_keys: list[str] = []

    _load_conv2d(model.conv0, state_dict, "conv0", used_keys, missing_keys)
    for name, sn_conv in (
        ("conv1", model.conv1),
        ("conv2", model.conv2),
        ("conv3", model.conv3),
        ("conv4", model.conv4),
        ("conv5", model.conv5),
        ("conv6", model.conv6),
        ("conv7", model.conv7),
        ("conv8", model.conv8),
    ):
        _load_sn_conv2d(sn_conv, state_dict, name, used_keys, missing_keys)
    _load_conv2d(model.conv9, state_dict, "conv9", used_keys, missing_keys)

    unexpected_keys = sorted(set(state_dict.keys()) - used_keys)
    _check_keys("UNetDiscriminatorSN", missing_keys, unexpected_keys)


def load_vgg19_weights(
    model: VGG19FeatureExtractor,
    state_dict: Mapping[str, np.ndarray],
    *,
    ignore_unused: bool = True,
) -> None:
    """Load torchvision or BasicSR VGG19 weights into a :class:`VGG19FeatureExtractor`.

    Supports both torchvision's indexed naming (``features.{idx}.weight/bias``)
    and BasicSR's named layers (``conv1_1.weight/bias`` or ``vgg_net.conv1_1.*``).

    Args:
        model: Target :class:`VGG19FeatureExtractor` instance.
        state_dict: Mapping of PyTorch parameter names to NumPy arrays.
        ignore_unused: When ``True`` (default), ignores torchvision ``classifier.*``
            parameters and ``features.*`` layers deeper than ``model.max_layer_idx``.
            Unrecognized key prefixes still raise ``ValueError``.

    Raises:
        ValueError: If any required layer is missing, unexpected keys are found,
            or any tensor shape mismatches.
    """
    used_keys: set[str] = set()
    missing_keys: list[str] = []

    has_features_prefix = any(k.startswith("features.") for k in state_dict)
    has_vgg_net_prefix = any(k.startswith("vgg_net.") for k in state_dict)

    name_to_idx = {name: idx for idx, name in enumerate(VGG19_LAYER_NAMES)}

    for name in model.active_layers:
        if not name.startswith("conv"):
            continue
        conv = model.convs[name]
        if has_features_prefix:
            prefix = f"features.{name_to_idx[name]}"
        elif has_vgg_net_prefix:
            prefix = f"vgg_net.{name}"
        else:
            prefix = name
        _load_conv2d(conv, state_dict, prefix, used_keys, missing_keys)

    remaining = sorted(set(state_dict.keys()) - used_keys)
    if ignore_unused:
        unexpected_keys: list[str] = []
        valid_vgg_conv_names = {n for n in VGG19_LAYER_NAMES if n.startswith("conv")}
        for k in remaining:
            if k.startswith("classifier."):
                continue
            if has_features_prefix and k.startswith("features."):
                parts = k.split(".")
                if len(parts) == 3 and parts[1].isdigit() and parts[2] in {"weight", "bias"}:
                    idx = int(parts[1])
                    if idx > model.max_layer_idx and idx < len(VGG19_LAYER_NAMES):
                        continue
            if has_vgg_net_prefix and k.startswith("vgg_net."):
                parts = k.split(".")
                if (
                    len(parts) == 3
                    and parts[1] in valid_vgg_conv_names
                    and parts[2] in {"weight", "bias"}
                ):
                    continue
            if not has_features_prefix and not has_vgg_net_prefix:
                parts = k.split(".")
                if (
                    len(parts) == 2
                    and parts[0] in valid_vgg_conv_names
                    and parts[1] in {"weight", "bias"}
                ):
                    continue
            if k in {"mean", "std"}:
                continue
            unexpected_keys.append(k)
    else:
        unexpected_keys = remaining

    _check_keys("VGG19FeatureExtractor", missing_keys, unexpected_keys)
