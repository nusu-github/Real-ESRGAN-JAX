"""Grain random-access data sources for HR and paired LR/HR image datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from etils import epath
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


def _load_rgb_float32(path: epath.Path) -> NDArray[np.float32]:
    """Load an image file as a contiguous RGB ``float32`` array in ``[0, 1]``."""
    with path.open("rb") as fin, Image.open(fin) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr, dtype=np.float32)


def _scan_image_files(root: epath.Path, extensions: Sequence[str]) -> list[epath.Path]:
    ext_set = {ext.lower() for ext in extensions}
    files: list[epath.Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        for entry in current.iterdir():
            if entry.is_dir():
                stack.append(entry)
            elif entry.suffix.lower() in ext_set and entry.is_file():
                files.append(entry)
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    return files


class ImageDirectorySource:
    """Grain ``RandomAccessDataSource`` for single-folder or meta-info HR image sets.

    Each record is a dictionary containing:
    - ``"gt"``: RGB ``float32`` NumPy array of shape ``(H, W, 3)`` in ``[0, 1]``.
    - ``"gt_path"``: String path to the source image file.
    """

    def __init__(
        self,
        root: epath.PathLike,
        *,
        meta_info: epath.PathLike | None = None,
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
    ) -> None:
        self._root = epath.Path(root)
        self._meta_info = epath.Path(meta_info) if meta_info is not None else None
        self._extensions = tuple(extensions)

        if not self._root.exists():
            raise FileNotFoundError(f"Image root directory does not exist: {self._root}")

        if self._meta_info is not None:
            if not self._meta_info.is_file():
                raise FileNotFoundError(f"Meta-info file does not exist: {self._meta_info}")
            paths: list[epath.Path] = []
            with self._meta_info.open("r", encoding="utf-8") as fin:
                for raw_line in fin:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    rel = stripped.split()[0]
                    paths.append(self._root / rel)
            self._paths = paths
        else:
            self._paths = _scan_image_files(self._root, self._extensions)

        if not self._paths:
            raise ValueError(f"No images found under {self._root}.")

    @property
    def paths(self) -> tuple[epath.Path, ...]:
        """Ordered tuple of resolved image paths."""
        return tuple(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> dict[str, NDArray[np.float32] | str]:
        path = self._paths[index]
        return {
            "gt": _load_rgb_float32(path),
            "gt_path": str(path),
        }

    def __repr__(self) -> str:
        return (
            f"ImageDirectorySource(root={str(self._root)!r}, "
            f"meta_info={str(self._meta_info)!r}, size={len(self)})"
        )


class PairedImageSource:
    """Grain ``RandomAccessDataSource`` for paired LR/HR fine-tuning and evaluation.

    Pairs images either from a ``meta_info`` file (lines formatted as
    ``<gt_rel> <lq_rel>`` or a single ``<rel>`` shared across both roots) or by
    matching relative stems across ``gt_root`` and ``lq_root`` (optionally
    stripping ``lq_suffix`` from LQ filenames).

    Each record is a dictionary containing:
    - ``"gt"``: RGB ``float32`` NumPy array of shape ``(H_gt, W_gt, 3)`` in ``[0, 1]``.
    - ``"lq"``: RGB ``float32`` NumPy array of shape ``(H_lq, W_lq, 3)`` in ``[0, 1]``.
    - ``"gt_path"``: String path to the GT image file.
    - ``"lq_path"``: String path to the LQ image file.
    """

    def __init__(
        self,
        gt_root: epath.PathLike,
        lq_root: epath.PathLike,
        *,
        meta_info: epath.PathLike | None = None,
        lq_suffix: str = "",
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
    ) -> None:
        self._gt_root = epath.Path(gt_root)
        self._lq_root = epath.Path(lq_root)
        self._meta_info = epath.Path(meta_info) if meta_info is not None else None
        self._lq_suffix = lq_suffix
        self._extensions = tuple(extensions)

        if not self._gt_root.exists():
            raise FileNotFoundError(f"GT root directory does not exist: {self._gt_root}")
        if not self._lq_root.exists():
            raise FileNotFoundError(f"LQ root directory does not exist: {self._lq_root}")

        if self._meta_info is not None:
            if not self._meta_info.is_file():
                raise FileNotFoundError(f"Meta-info file does not exist: {self._meta_info}")
            pairs: list[tuple[epath.Path, epath.Path]] = []
            with self._meta_info.open("r", encoding="utf-8") as fin:
                for raw_line in fin:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    tokens = stripped.split()
                    gt_rel = tokens[0]
                    lq_rel = tokens[1] if len(tokens) >= 2 else tokens[0]
                    pairs.append((self._gt_root / gt_rel, self._lq_root / lq_rel))
            self._pairs = pairs
        else:
            gt_files = _scan_image_files(self._gt_root, self._extensions)
            lq_files = _scan_image_files(self._lq_root, self._extensions)
            lq_by_key: dict[str, epath.Path] = {}
            for lq_path in lq_files:
                rel = lq_path.relative_to(self._lq_root)
                stem = rel.stem
                if lq_suffix and stem.endswith(lq_suffix):
                    stem = stem[: -len(lq_suffix)]
                key = (rel.parent / stem).as_posix()
                lq_by_key[key] = lq_path

            pairs = []
            for gt_path in gt_files:
                rel = gt_path.relative_to(self._gt_root)
                key = (rel.parent / rel.stem).as_posix()
                if key not in lq_by_key:
                    raise ValueError(
                        f"No matching LQ image found for GT image {gt_path} (key={key!r})."
                    )
                pairs.append((gt_path, lq_by_key[key]))
            self._pairs = pairs

        if not self._pairs:
            raise ValueError(
                f"No paired images found under GT={self._gt_root} and LQ={self._lq_root}."
            )

    @property
    def pairs(self) -> tuple[tuple[epath.Path, epath.Path], ...]:
        """Ordered tuple of ``(gt_path, lq_path)`` pairs."""
        return tuple(self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, index: int) -> dict[str, NDArray[np.float32] | str]:
        gt_path, lq_path = self._pairs[index]
        return {
            "gt": _load_rgb_float32(gt_path),
            "lq": _load_rgb_float32(lq_path),
            "gt_path": str(gt_path),
            "lq_path": str(lq_path),
        }

    def __repr__(self) -> str:
        return (
            f"PairedImageSource(gt_root={str(self._gt_root)!r}, "
            f"lq_root={str(self._lq_root)!r}, lq_suffix={self._lq_suffix!r}, size={len(self)})"
        )
