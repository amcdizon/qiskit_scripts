"""
Estimator result class
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from qiskit.providers import Options


@dataclass(frozen=True)
class EstimatorGradientResult:
    """Result of EstimatorGradient."""

    gradients: list[np.ndarray]
    """The gradients of the expectation values."""
    metadata: list[dict[str, Any]]
    """Additional information about the job."""
    options: Options
    """Primitive runtime options for the execution of the job."""