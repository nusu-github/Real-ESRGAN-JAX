"""StableHLO export of SR forward passes with ``jax.export``.

An exported model is a self-contained, serialized StableHLO program with the
model weights embedded as constants. It can be reloaded and executed with
:func:`load_exported` without the Python model definition or Flax.
"""

from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx
from jax import export

from realesrgan_jax.models import RRDBNet, SRVGGNetCompact

_DEFAULT_PLATFORMS: tuple[str, ...] = ("cpu", "cuda")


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
