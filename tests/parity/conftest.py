"""Shared fixtures for numerical parity tests against upstream PyTorch implementations.

Run with the ``reference`` dependency group, e.g.::

    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --group reference pytest tests/parity -m parity -v

Every parity test records its maximum absolute error, and the session prints a
per-check error table in the terminal summary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class ParityRecord:
    """One recorded parity comparison."""

    name: str
    max_abs_err: float
    tolerance: float


_RECORDS: list[ParityRecord] = []


class ParityChecker:
    """Compare a JAX result against a PyTorch reference and record the error."""

    def __call__(
        self,
        name: str,
        actual: np.ndarray,
        expected: np.ndarray,
        *,
        atol: float = 1e-4,
        relative: bool = False,
    ) -> float:
        """Assert ``max|actual - expected| <= atol`` and record the error.

        With ``relative=True`` the error is divided by ``max(1, max|expected|)``,
        for deep activations whose magnitude grows far beyond 1.
        """
        actual_np = np.asarray(actual, dtype=np.float64)
        expected_np = np.asarray(expected, dtype=np.float64)
        assert actual_np.shape == expected_np.shape, (
            f"{name}: shape mismatch {actual_np.shape} vs {expected_np.shape}"
        )
        err = float(np.max(np.abs(actual_np - expected_np))) if actual_np.size else 0.0
        if relative and expected_np.size:
            err /= max(1.0, float(np.max(np.abs(expected_np))))
            name = f"{name} (rel)"
        _RECORDS.append(ParityRecord(name=name, max_abs_err=err, tolerance=atol))
        assert err <= atol, f"{name}: max abs error {err:.3e} exceeds {atol:.1e}"
        return err


@pytest.fixture
def parity() -> ParityChecker:
    """Return the parity comparison helper."""
    return ParityChecker()


@pytest.fixture(autouse=True)
def _full_precision_matmul() -> Iterator[None]:
    with jax.default_matmul_precision("float32"):
        yield


@pytest.fixture(autouse=True)
def _torch_determinism() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    torch.set_grad_enabled(False)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Print the per-check maximum absolute error table."""
    if not _RECORDS:
        return
    terminalreporter.section("parity: max abs error vs upstream PyTorch")
    width = max(len(r.name) for r in _RECORDS)
    for record in _RECORDS:
        status = "ok" if record.max_abs_err <= record.tolerance else "FAIL"
        terminalreporter.write_line(
            f"{record.name:<{width}}  {record.max_abs_err:10.3e}  "
            f"(tol {record.tolerance:.0e})  {status}"
        )
