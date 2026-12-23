"""Distribution-free prediction intervals from out-of-fold residuals."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def half_width(residuals: Array, alpha: float) -> float:
    """Finite-sample conformal quantile of absolute residuals.

    ``prediction ± half_width`` covers a new exchangeable observation with
    probability of about ``1 - alpha``. The ``n + 1`` correction makes small
    calibration sets wider rather than optimistic.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    n = len(residuals)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if rank > n:
        raise ValueError(f"{n} residuals are too few for alpha={alpha}")
    return float(np.sort(np.abs(residuals))[rank - 1])


def coverage(y: Array, predicted: Array, width: float) -> float:
    """Share of observations that fall inside ``predicted ± width``."""
    return float(np.mean(np.abs(y - predicted) <= width))
