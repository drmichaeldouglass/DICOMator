"""Generate blinded image observations from a separate synthetic truth grid."""

from math import ceil

import numpy as np

from .artifacts import _gaussian_blur


def infiltrate(core: np.ndarray, tissue: np.ndarray, spacing: float, extent: float, fraction: float) -> np.ndarray:
    """Add an exponentially declining six-connected halo within tissue."""
    if core.shape != tissue.shape or np.any(core & ~tissue) or not core.any():
        raise ValueError("A nonempty tumour seed must fit entirely inside tissue")
    if spacing <= 0 or extent < 0 or not 0 <= fraction <= 1:
        raise ValueError("Invalid infiltration parameters")
    seed = core.astype(float) * 0.6
    reached = core.copy()
    for step in range(1, int(extent / spacing) + 1):
        expanded = reached.copy()
        for axis in range(3):
            left = (slice(None),) * axis + (slice(None, -1),)
            right = (slice(None),) * axis + (slice(1, None),)
            expanded[left] |= reached[right]
            expanded[right] |= reached[left]
        expanded &= tissue
        seed[expanded & ~reached] = fraction * np.exp(-3 * (step - 1) * spacing / extent)
        reached = expanded
    return seed


def observations(
    density: np.ndarray,
    tissue: np.ndarray,
    spacing: float,
    thresholds: tuple[float, float, float],
    fwhm: float,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Threshold tumour contribution before PET resolution loss and counting noise."""

    def visible(limit: float) -> np.ndarray:
        return np.where(density >= limit, density, 0)

    ct, mr, pet = thresholds
    counts = 100.0 * tissue + 900 * visible(pet)
    if fwhm > 0:
        sigma = fwhm / (2.35482 * spacing)
        counts = _gaussian_blur(counts, 2 * ceil(3 * sigma) + 1, sigma)
    rng = np.random.default_rng(random_seed)
    return {
        "CT": np.where(tissue, 35 + 30 * visible(ct), -1000),
        "MR": 80 * tissue + 150 * visible(mr),
        "PT": rng.poisson(np.maximum(counts, 0)),
    }
