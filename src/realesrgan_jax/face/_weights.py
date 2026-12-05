"""NCHW->NHWC weight loaders and pretrained URL registry for the face restoration models.

Converts official facexlib (RetinaFace, ParseNet) and GFPGAN PyTorch state dicts,
as returned by :func:`realesrgan_jax.weights.load_pytorch_state_dict`, into the
Flax NNX modules of :mod:`realesrgan_jax.face`.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import nnx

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

PRETRAINED_FACE_MODELS: Mapping[str, str] = MappingProxyType(
    {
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
)
"""Official download URLs of the facexlib and GFPGAN checkpoints, keyed by model name.

Pass a URL from this mapping to :func:`realesrgan_jax.weights.download_weights` to
fetch and cache the checkpoint.
"""


def _strip_module_prefix(state_dict: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Drop the ``"module."`` prefix that ``DataParallel`` checkpoints add to every key."""
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}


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
    """Load PyTorch facexlib RetinaFace weights into a Flax NNX :class:`RetinaFace` module.

    Keys may carry the ``"module."`` prefix written by ``DataParallel`` (as in the
    official ``detection_*_Final.pth`` checkpoints); it is stripped before matching.

    Args:
        model: Target module whose backbone matches the checkpoint.
        state_dict: PyTorch state dict, e.g. from
            :func:`realesrgan_jax.weights.load_pytorch_state_dict`.
        strict: If ``True``, raise ``KeyError`` on missing or unexpected keys.

    Returns:
        ``model`` with its parameters and BatchNorm statistics updated in place.
    """
    assigner = _StateAssigner(_strip_module_prefix(state_dict), strict=strict)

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
