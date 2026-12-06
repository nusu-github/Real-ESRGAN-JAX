"""Official Real-ESRGAN pretrained model registry and cached weight downloader."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse

from realesrgan_jax.models import RRDBNetConfig, SRVGGConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

    from realesrgan_jax.types import ScaleFactor

_DEFAULT_CACHE_ENV = "REALESRGAN_JAX_CACHE_DIR"


@dataclass(frozen=True, slots=True)
class PretrainedModelSpec:
    """Metadata describing an official Real-ESRGAN pretrained checkpoint.

    Attributes:
        name: Canonical pretrained model identifier.
        url: Official release download URL.
        arch: Architecture family (``"rrdb"`` or ``"srvgg"``).
        scale: Native model upscaling factor.
        config: Default architecture configuration matching the checkpoint.
        filename: Local filename stored inside the weight cache directory.
        dni_pair: Optional companion model name for Deep Network Interpolation
            (e.g. ``"realesr-general-wdn-x4v3"`` for ``"realesr-general-x4v3"``).
    """

    name: str
    url: str
    arch: Literal["rrdb", "srvgg"]
    scale: ScaleFactor
    config: RRDBNetConfig | SRVGGConfig
    filename: str
    dni_pair: str | None = None


_MODELS_DICT: dict[str, PretrainedModelSpec] = {
    "RealESRGAN_x4plus": PretrainedModelSpec(
        name="RealESRGAN_x4plus",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        arch="rrdb",
        scale=4,
        config=RRDBNetConfig(
            num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32
        ),
        filename="RealESRGAN_x4plus.pth",
    ),
    "RealESRNet_x4plus": PretrainedModelSpec(
        name="RealESRNet_x4plus",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        arch="rrdb",
        scale=4,
        config=RRDBNetConfig(
            num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32
        ),
        filename="RealESRNet_x4plus.pth",
    ),
    "RealESRGAN_x4plus_anime_6B": PretrainedModelSpec(
        name="RealESRGAN_x4plus_anime_6B",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        arch="rrdb",
        scale=4,
        config=RRDBNetConfig(
            num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=6, num_grow_ch=32
        ),
        filename="RealESRGAN_x4plus_anime_6B.pth",
    ),
    "RealESRGAN_x2plus": PretrainedModelSpec(
        name="RealESRGAN_x2plus",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        arch="rrdb",
        scale=2,
        config=RRDBNetConfig(
            num_in_ch=3, num_out_ch=3, scale=2, num_feat=64, num_block=23, num_grow_ch=32
        ),
        filename="RealESRGAN_x2plus.pth",
    ),
    "realesr-animevideov3": PretrainedModelSpec(
        name="realesr-animevideov3",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        arch="srvgg",
        scale=4,
        config=SRVGGConfig(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4),
        filename="realesr-animevideov3.pth",
    ),
    "realesr-general-x4v3": PretrainedModelSpec(
        name="realesr-general-x4v3",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        arch="srvgg",
        scale=4,
        config=SRVGGConfig(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4),
        filename="realesr-general-x4v3.pth",
        dni_pair="realesr-general-wdn-x4v3",
    ),
    "realesr-general-wdn-x4v3": PretrainedModelSpec(
        name="realesr-general-wdn-x4v3",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        arch="srvgg",
        scale=4,
        config=SRVGGConfig(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4),
        filename="realesr-general-wdn-x4v3.pth",
    ),
}

PRETRAINED_MODELS: Mapping[str, PretrainedModelSpec] = MappingProxyType(_MODELS_DICT)


def default_cache_dir() -> Path:
    """Return the default directory for cached pretrained model weights."""
    env_dir = os.environ.get(_DEFAULT_CACHE_ENV)
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "realesrgan_jax" / "weights"


def download_weights(
    model_name_or_url: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    filename: str | None = None,
) -> Path:
    """Download and cache pretrained weights by registry name or direct URL.

    Writes to a temporary file inside ``cache_dir`` and atomically renames into
    place so partial downloads never corrupt the cache.

    Args:
        model_name_or_url: Registered model name in :data:`PRETRAINED_MODELS`
            or an ``http://`` / ``https://`` URL.
        cache_dir: Directory for cached files. Defaults to
            :func:`default_cache_dir`.
        force: Re-download even if the cached file already exists.
        filename: Optional explicit filename inside ``cache_dir``.

    Returns:
        Path to the locally cached weight file.

    Raises:
        ValueError: If ``model_name_or_url`` is neither a registered model name
            nor an HTTP(S) URL.
    """
    if model_name_or_url in PRETRAINED_MODELS:
        spec = PRETRAINED_MODELS[model_name_or_url]
        url = spec.url
        resolved_name = filename or spec.filename
    elif model_name_or_url.startswith(("https://", "http://")):
        url = model_name_or_url
        parsed_name = Path(urlparse(url).path).name
        if not parsed_name and filename is None:
            raise ValueError(f"Cannot infer filename from URL '{url}'; specify filename")
        resolved_name = filename or parsed_name
    else:
        raise ValueError(
            f"Unknown pretrained model '{model_name_or_url}'. "
            f"Available models: {sorted(PRETRAINED_MODELS.keys())}"
        )

    target_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dest_path = target_dir / resolved_name

    if dest_path.is_file() and not force:
        return dest_path

    fd, tmp_name = tempfile.mkstemp(prefix=".download_", suffix=".tmp", dir=target_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(url) as response:
            while chunk := response.read(1024 * 1024):
                out_f.write(chunk)
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return dest_path
