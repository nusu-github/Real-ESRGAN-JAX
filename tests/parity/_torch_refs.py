"""Load upstream PyTorch reference modules straight from ``_references/``.

The upstream packages (``basicsr``, ``realesrgan``, ``gfpgan``, ``facexlib``) are
not installed. Each package is registered in ``sys.modules`` as a namespace whose
``__path__`` points at the reference checkout, without executing its heavy
``__init__.py``. Submodules are then imported normally from the original files.
Only import-time dependencies that cannot load here are shimmed:

- ``basicsr.ops.dcn`` (compiled CUDA deformable convolution, unused by the
  architectures under test),
- ``basicsr.utils`` package attributes used by ``from basicsr.utils import ...``,
- ``distutils.version.LooseVersion`` (``distutils`` was removed in Python 3.12),
- ``facexlib.utils`` (download helpers only).
"""

from __future__ import annotations

import importlib
import logging
import sys
import types
from functools import cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCES_DIR = REPO_ROOT / "_references"

_PACKAGE_ROOTS: dict[str, Path] = {
    "basicsr": REFERENCES_DIR / "BasicSR" / "basicsr",
    "realesrgan": REFERENCES_DIR / "Real-ESRGAN" / "realesrgan",
    "gfpgan": REFERENCES_DIR / "GFPGAN" / "gfpgan",
    "facexlib": REFERENCES_DIR / "facexlib" / "facexlib",
}


def references_available() -> bool:
    """Return whether every upstream reference checkout is present."""
    return all(path.is_dir() for path in _PACKAGE_ROOTS.values())


def _namespace(name: str, path: Path) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        module.__package__ = name
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)
    return module


class _LooseVersion:
    """Minimal ``distutils.version.LooseVersion`` replacement for version comparisons."""

    def __init__(self, version: str) -> None:
        parts: list[int] = []
        for token in version.split("+")[0].split("."):
            digits = "".join(ch for ch in token if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        self.version = tuple(parts)

    def __ge__(self, other: _LooseVersion) -> bool:
        return self.version >= other.version

    def __lt__(self, other: _LooseVersion) -> bool:
        return self.version < other.version


def _install_shims() -> None:
    if "distutils.version" not in sys.modules:
        try:
            importlib.import_module("distutils.version")
        except ImportError:
            distutils = types.ModuleType("distutils")
            version = types.ModuleType("distutils.version")
            version.LooseVersion = _LooseVersion  # type: ignore[attr-defined]
            distutils.version = version  # type: ignore[attr-defined]
            sys.modules["distutils"] = distutils
            sys.modules["distutils.version"] = version

    for name, root in _PACKAGE_ROOTS.items():
        _namespace(name, root)

    basicsr_root = _PACKAGE_ROOTS["basicsr"]
    for sub in ("archs", "data", "losses", "metrics", "models", "utils", "ops"):
        _namespace(f"basicsr.{sub}", basicsr_root / sub)
    dcn = types.ModuleType("basicsr.ops.dcn")
    dcn.ModulatedDeformConvPack = object  # type: ignore[attr-defined]
    dcn.modulated_deform_conv = None  # type: ignore[attr-defined]
    sys.modules["basicsr.ops.dcn"] = dcn

    utils = sys.modules["basicsr.utils"]
    utils.get_root_logger = lambda *args, **kwargs: logging.getLogger("basicsr")  # type: ignore[attr-defined]
    color_util = importlib.import_module("basicsr.utils.color_util")
    for attr in ("bgr2ycbcr", "rgb2ycbcr", "ycbcr2bgr", "ycbcr2rgb", "rgb2ycbcr_pt"):
        setattr(utils, attr, getattr(color_util, attr))

    _namespace("realesrgan.archs", _PACKAGE_ROOTS["realesrgan"] / "archs")
    _namespace("gfpgan.archs", _PACKAGE_ROOTS["gfpgan"] / "archs")
    facexlib_root = _PACKAGE_ROOTS["facexlib"]
    _namespace("facexlib.detection", facexlib_root / "detection")
    _namespace("facexlib.parsing", facexlib_root / "parsing")
    fx_utils = types.ModuleType("facexlib.utils")
    fx_utils.load_file_from_url = None  # type: ignore[attr-defined]
    sys.modules["facexlib.utils"] = fx_utils


@cache
def ref(module: str) -> Any:
    """Import an upstream reference module by dotted name (e.g. ``basicsr.archs.rrdbnet_arch``)."""
    if not references_available():
        raise FileNotFoundError(f"Upstream references not found under {REFERENCES_DIR}.")
    _install_shims()
    return importlib.import_module(module)


def torch_state_dict_numpy(module: Any) -> dict[str, Any]:
    """Copy a PyTorch module's ``state_dict`` into independent NumPy arrays.

    The arrays are copied because ``Tensor.numpy()`` shares memory with the tensor
    and JAX may alias host buffers on CPU, so in-place PyTorch buffer updates
    (e.g. spectral-norm power iteration) would otherwise leak into JAX state.
    """
    return {k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}
