"""Synthetic oxygen-dependent linear-quadratic response maps, in Gy and mmHg."""

import numpy as np


def radiosensitivity_maps(
    po2: np.ndarray,
    *,
    alpha: float = 0.3,
    beta: float = 0.03,
    oer_max: float = 3.0,
    half_mmhg: float = 3.0,
) -> dict[str, np.ndarray]:
    """Scale effective dose by OMF relative to the fully oxygenated limit."""
    p = np.asarray(po2, dtype=np.float64)
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Oxygen pressures must be finite and non-negative")
    if (
        not np.isfinite([alpha, beta, oer_max, half_mmhg]).all()
        or min(alpha, beta) < 0
        or oer_max < 1
        or half_mmhg <= 0
    ):
        raise ValueError("Invalid LQ or oxygen response parameters")
    factor = (p + half_mmhg / oer_max) / (p + half_mmhg)
    return {
        "omf": factor,
        "alpha_per_gy": alpha * factor,
        "beta_per_gy2": beta * factor**2,
    }
