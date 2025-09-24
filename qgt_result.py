"""
QGT result class
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from qiskit.providers import Options

from ..utils import DerivativeType


@dataclass(frozen=True)
class QGTResult:
    """Result of QGT."""

    qgts: list[np.ndarray]
    """The QGT."""
    derivative_type: DerivativeType
    """The type of derivative."""
    metadata: list[dict[str, Any]] | list[list[dict[str, Any]]]
    """Additional information about the job."""
    options: Options
    """Primitive runtime options for the execution of the job."""