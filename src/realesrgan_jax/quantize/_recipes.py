"""Qwix post-training quantization (PTQ) and quantization-aware training (QAT) recipes.

Quantization is applied non-intrusively: :func:`quantize_sr_model` and
:func:`qat_sr_model` return a quantized copy of an unmodified Flax NNX model by
intercepting its JAX ops with a Qwix provider.

Backend constraint:
    XLA:GPU cannot lower an ``int8 x int8 -> int32`` convolution (cuDNN reports
    ``UNIMPLEMENTED`` for every channel count), and Qwix always accumulates
    integer-by-integer convolutions in ``int32``. Integer-kernel int8 execution of
    convolutional SR models is therefore only available on CPU (and TPU). On GPU,
    int8 recipes run as *simulated* quantization: weights and activations are
    quantized and immediately dequantized ("fake quantization"), so the output
    carries the int8 rounding and clipping error while the convolution itself runs
    in floating point. FP8 (``float8_e4m3fn``) recipes run with real FP8 operands on
    every backend.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import jax
import jax.numpy as jnp
import qwix
from flax import nnx
from jax import Array

from realesrgan_jax.types import ImageNHWC

type Backend = Literal["cpu", "gpu", "tpu"]


class QuantScheme(StrEnum):
    """Numeric format applied to convolution weights and input activations."""

    W8A8_INT8 = "w8a8_int8"
    """Symmetric int8 weights (per output channel) and int8 activations."""

    W8_INT8 = "w8_int8"
    """Weight-only symmetric int8 (per output channel); activations stay floating point."""

    W8A8_FP8 = "w8a8_fp8"
    """``float8_e4m3fn`` weights and activations."""


class QuantExecution(StrEnum):
    """How a quantized model executes its convolutions."""

    AUTO = "auto"
    """Pick :attr:`INTEGER` where the backend supports it, else :attr:`SIMULATED`."""

    INTEGER = "integer"
    """Low-precision operands feed the convolution directly (real quantized storage)."""

    SIMULATED = "simulated"
    """Quantize-dequantize operands, then convolve in floating point (GPU-safe)."""


class UnsupportedQuantizationError(ValueError):
    """Raised when a scheme/execution combination cannot run on the requested backend."""


@dataclass(frozen=True, slots=True)
class QuantRecipe:
    """Quantization recipe for super-resolution models.

    Attributes:
        scheme: Numeric format for weights and activations.
        execution: Execution strategy; :attr:`QuantExecution.AUTO` resolves per backend
            via :meth:`resolve_execution`.
        weight_calibration: Qwix weight calibration method (for example ``"absmax"`` or
            ``"absmax,0.9"`` to clip the range to 90 %).
        input_range: Value range of model inputs, used to fix the scale of the quantized
            model input in simulated int8 execution. SR models take images in ``[0, 1]``.

    Example:
        >>> recipe = QuantRecipe(QuantScheme.W8A8_INT8)
        >>> recipe.resolve_execution("gpu")
        <QuantExecution.SIMULATED: 'simulated'>
        >>> recipe.resolve_execution("cpu")
        <QuantExecution.INTEGER: 'integer'>
    """

    scheme: QuantScheme = QuantScheme.W8A8_INT8
    execution: QuantExecution = QuantExecution.AUTO
    weight_calibration: str = "absmax"
    input_range: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if self.input_range[0] >= self.input_range[1]:
            raise ValueError(f"input_range must be increasing, got {self.input_range}.")

    def resolve_execution(self, backend: Backend) -> QuantExecution:
        """Return the concrete execution strategy for ``backend``.

        Raises:
            UnsupportedQuantizationError: If an explicit :attr:`QuantExecution.INTEGER`
                request cannot run on ``backend`` (int8 activations on GPU) or is not
                expressible in Qwix (weight-only int8 convolutions).
        """
        if self.execution == QuantExecution.SIMULATED:
            return QuantExecution.SIMULATED

        if self.scheme == QuantScheme.W8A8_FP8:
            return QuantExecution.INTEGER

        if self.scheme == QuantScheme.W8_INT8:
            if self.execution == QuantExecution.INTEGER:
                raise UnsupportedQuantizationError(
                    "Weight-only int8 has no integer execution for convolutions: Qwix "
                    "quantized convolutions require act_qtype == weight_qtype. Use "
                    "QuantExecution.SIMULATED or QuantScheme.W8A8_INT8."
                )
            return QuantExecution.SIMULATED

        # W8A8_INT8
        if backend == "gpu":
            if self.execution == QuantExecution.INTEGER:
                raise UnsupportedQuantizationError(
                    "Integer int8 convolution is not available on GPU: XLA:GPU cannot lower "
                    "an int8 x int8 -> int32 convolution. Use QuantExecution.SIMULATED "
                    "(or AUTO) on GPU, or run integer int8 on CPU."
                )
            return QuantExecution.SIMULATED
        return QuantExecution.INTEGER


W8A8_INT8 = QuantRecipe(QuantScheme.W8A8_INT8)
"""Preset: int8 weights and activations, executed per :meth:`QuantRecipe.resolve_execution`."""

W8_INT8 = QuantRecipe(QuantScheme.W8_INT8)
"""Preset: weight-only int8 (simulated)."""

W8A8_FP8 = QuantRecipe(QuantScheme.W8A8_FP8)
"""Preset: ``float8_e4m3fn`` weights and activations."""


def input_backend(x: ImageNHWC) -> Backend:
    """Return the platform (``"cpu"``, ``"gpu"``, or ``"tpu"``) holding array ``x``.

    Host (NumPy) inputs report the platform of the current default device, which
    honours ``jax.default_device(...)`` contexts.
    """
    arr = jnp.asarray(x)
    platform = next(iter(arr.devices())).platform
    if platform not in ("cpu", "gpu", "tpu"):
        raise UnsupportedQuantizationError(f"Unsupported quantization backend: {platform!r}.")
    return platform  # type: ignore[return-value]


def _qtype(scheme: QuantScheme) -> str:
    return "float8_e4m3fn" if scheme == QuantScheme.W8A8_FP8 else "int8"


def _ptq_provider(recipe: QuantRecipe) -> qwix.QuantizationProvider:
    qtype = _qtype(recipe.scheme)
    return qwix.PtqProvider(
        [
            qwix.QuantizationRule(
                weight_qtype=qtype,
                act_qtype=qtype,
                weight_calibration_method=recipe.weight_calibration,
            )
        ]
    )


def _simulated_provider(recipe: QuantRecipe) -> qwix.QuantizationProvider:
    if recipe.scheme == QuantScheme.W8A8_INT8:
        # Static-range int8 fake quantization of weights and of every op output.
        return qwix.OdmlQatProvider(
            [
                qwix.QuantizationRule(
                    weight_qtype="int8",
                    act_qtype="int8",
                    weight_calibration_method=recipe.weight_calibration,
                )
            ],
            fixed_range_for_inputs=recipe.input_range,
        )
    act_qtype = "float8_e4m3fn" if recipe.scheme == QuantScheme.W8A8_FP8 else None
    return qwix.QtProvider(
        [
            qwix.QtRule(
                weight_qtype=_qtype(recipe.scheme),
                act_qtype=act_qtype,
                weight_calibration_method=recipe.weight_calibration,
            )
        ]
    )


def _set_calibration_frozen(model: nnx.Module, frozen: bool) -> None:
    """Stop (or resume) updates of Qwix ``QuantStat`` activation-range statistics."""
    model.set_attributes(disable_quant_stats_update=frozen, raise_if_not_found=False)


def quantize_sr_model(
    model: nnx.Module,
    recipe: QuantRecipe,
    sample_input: ImageNHWC,
    *,
    calibration_data: Iterable[ImageNHWC] = (),
) -> nnx.Module:
    """Return a post-training-quantized copy of an SR model.

    The input ``model`` is not modified. The execution strategy is resolved from the
    backend that holds ``sample_input`` (see :meth:`QuantRecipe.resolve_execution`):

    * ``INTEGER``: Qwix PTQ replaces weights with quantized arrays (int8 or FP8
      storage) and quantizes activations dynamically per call.
    * ``SIMULATED``: weights and activations are fake-quantized. For
      :attr:`QuantScheme.W8A8_INT8`, activation ranges are calibrated statically on
      ``sample_input`` followed by every batch in ``calibration_data``, then frozen,
      so inference is deterministic and independent of the batch being processed.

    Args:
        model: Floating-point Flax NNX SR model (for example ``RRDBNet`` or
            ``SRVGGNetCompact``).
        recipe: Quantization recipe.
        sample_input: Representative NHWC input batch in ``recipe.input_range``. Its
            device selects the backend.
        calibration_data: Additional representative batches for static activation
            calibration (only used by simulated int8).

    Returns:
        A quantized model with the same call signature and output shape and dtype.

    Raises:
        UnsupportedQuantizationError: If the recipe cannot run on the sample's backend.

    Example:
        >>> q = quantize_sr_model(model, W8A8_INT8, lq_batch)  # doctest: +SKIP
        >>> sr = q(lq_batch)  # doctest: +SKIP
    """
    execution = recipe.resolve_execution(input_backend(sample_input))
    if execution == QuantExecution.INTEGER:
        return qwix.quantize_model(model, _ptq_provider(recipe), sample_input)

    qmodel = qwix.quantize_model(model, _simulated_provider(recipe), sample_input)
    if recipe.scheme == QuantScheme.W8A8_INT8:
        # quantize_model only initialises the statistics; accumulate them now.
        qmodel(sample_input)
        for batch in calibration_data:
            qmodel(batch)
    _set_calibration_frozen(qmodel, True)
    return qmodel


def qat_sr_model(
    model: nnx.Module,
    recipe: QuantRecipe,
    sample_input: ImageNHWC,
) -> nnx.Module:
    """Return a quantization-aware-training copy of an SR model.

    The returned model keeps floating-point ``nnx.Param`` weights at the same state
    paths as ``model`` and fake-quantizes weights (and activations, for W8A8 schemes)
    in its forward pass with straight-through gradients, so it trains with the usual
    ``nnx.value_and_grad`` / ``nnx.Optimizer(..., wrt=nnx.Param)`` loop on any
    backend, including GPU. Simulated int8 activation ranges are tracked as running
    statistics while training. After training, copy the weights back into a float
    model with ``nnx.update(float_model, nnx.state(qat_model, nnx.Param))`` and pass
    it to :func:`quantize_sr_model`.

    Args:
        model: Floating-point Flax NNX SR model; it is not modified.
        recipe: Quantization recipe; ``recipe.execution`` is ignored because QAT is
            always simulated.
        sample_input: Representative NHWC input batch used to trace the model.

    Returns:
        The QAT model.
    """
    return qwix.quantize_model(model, _simulated_provider(recipe), sample_input)


def quantized_param_dtypes(model: nnx.Module) -> frozenset[str]:
    """Return the set of dtype names stored in ``model``'s state (for inspection)."""
    return frozenset(
        str(leaf.dtype) for leaf in jax.tree.leaves(nnx.state(model)) if isinstance(leaf, Array)
    )
