"""Synthetic observations. All tracer contrasts are illustrative, not fitted kinetics."""

from dataclasses import dataclass
from math import ceil, erf, exp, pi, sqrt

import numpy as np

from .artifacts import _convolve_along_axis, _gaussian_blur


def below(values, limit):
    """Compare at Blender RNA float precision, including the 0.6 seed boundary."""
    return np.asarray(values, dtype=np.float32) < np.float32(limit)


def infiltrate(*args, **kwargs):
    job = infiltrate_iter(*args, **kwargs)
    while True:
        try:
            next(job)
        except StopIteration as done:
            return done.value


def infiltrate_iter(core, tissue, spacing, extent, fraction):
    """Solve the upwind Eikonal equation in tissue, starting at exposed seed faces."""
    if (
        core.shape != tissue.shape
        or core.ndim != 3
        or core.dtype != bool
        or tissue.dtype != bool
        or np.any(core & ~tissue)
        or not core.any()
    ):
        raise ValueError("A nonempty tumour seed must fit entirely inside tissue")
    if not np.isfinite([spacing, extent, fraction]).all() or spacing <= 0 or extent < 0 or not 0 <= fraction <= 1:
        raise ValueError("Invalid infiltration parameters")
    seed = core.astype(float) * 0.6
    if extent < spacing / 2 or not fraction:
        return seed
    # Work in voxel units. A finite sentinel avoids inf-inf in quadratic updates.
    distance = np.pad(np.where(core, -0.5, 1e5), 1, constant_values=1e5)
    interior = distance[1:-1, 1:-1, 1:-1]
    active = tissue & ~core
    neighbours = []
    for axis in range(3):
        ends = []
        for edge in (slice(None, -2), slice(2, None)):
            region = [slice(1, -1)] * 3
            region[axis] = edge
            ends.append(distance[tuple(region)])
        neighbours.append(ends)
    # Monotone relaxation of sum(max(d - nearest_axis, 0)^2) = 1.
    iterations = ceil(3 * extent / spacing) + 2
    for i in range(iterations):
        yield i / iterations
        a, b, c = np.sort([np.minimum(*pair) for pair in neighbours], axis=0)
        update = a + 1
        use = update > b
        update[use] = ((a + b + np.sqrt(np.maximum(0, 2 - (a - b) ** 2))) / 2)[use]
        use = update > c
        if use.any():
            x, y, z = a[use], b[use], c[use]
            update[use] = (x + y + z + np.sqrt(np.maximum(0, 3 - (x - y) ** 2 - (y - z) ** 2 - (z - x) ** 2))) / 3
        update[a < 0] = 0.5
        changed = active & (update < interior - 1e-7) & (update <= extent / spacing + 1e-6)
        if not changed.any():
            break
        interior[changed] = update[changed]
    halo = active & (interior < 1e5)
    seed[halo] = fraction * np.exp(-3 * interior[halo] * spacing / extent)
    return seed


@dataclass(frozen=True)
class PETSettings:
    tracer: str = "DENSITY"
    units: str = "CNTS"
    binning: int = 1
    duration: float = 1.0
    background_bqml: float = 2500.0
    weight_kg: float = 70.0
    activity_mbq: float = 175.0  # reference activity at image time
    sensitivity: float = 5.0  # illustrative effective counts / (Bq s)
    correlation_mm: float = 0.0
    attenuation_per_mm: float = 0.0
    scatter: float = 0.0
    organ_ratio: float = 1.0
    custom: tuple = (1.0, 0.0, 0.0)


def _blur(volume, spacing, fwhm):
    if fwhm == 0:
        return volume
    sigma = fwhm / (2.35482 * spacing)
    if sigma < 1:
        # Exact Gaussian convolution of a piecewise-constant source voxel
        # integrated over each destination voxel. Preserve sub-voxel spill.
        def primitive(x):
            return x * erf(x / (sqrt(2) * sigma)) / 2 + sigma * exp(-0.5 * (x / sigma) ** 2) / sqrt(2 * pi)

        radius = ceil(4 * sigma) + 1
        kernel = np.array([primitive(x + 1) - 2 * primitive(x) + primitive(x - 1) for x in range(-radius, radius + 1)])
        kernel = np.maximum(0, kernel)
        for axis in range(3):
            volume = _convolve_along_axis(volume, kernel / kernel.sum(), axis)
        return volume
    return _gaussian_blur(volume, 2 * ceil(3 * sigma) + 1, sigma)


def _bin(volume, factor):
    """Volume average with zero activity beyond the high end of the field."""
    if factor == 1:
        return volume
    padded = np.pad(volume, [(0, -n % factor) for n in volume.shape])
    shape = tuple(k for n in padded.shape for k in (n // factor, factor))
    return padded.reshape(shape).mean(axis=(1, 3, 5))


def concentration(density, tissue, cutoff, settings, biology, organ=None):
    """Noiseless tracer field in Bq/mL on the biological grid."""
    s = settings
    background = tissue.astype(float)
    if organ is not None:
        if organ.shape != tissue.shape or np.any(organ & ~tissue):
            raise ValueError("Background organ must be inside tissue")
        background[organ] = s.organ_ratio
    signal = np.where(below(density, cutoff), 0, density)
    if s.tracer != "DENSITY":
        if biology is None:
            raise ValueError("Tracer requires oxygen and perfusion fields")
        hypoxia = 3 / (3 + biology["po2_mmhg"])
        flow = biology["perfusion"]
        delivery = flow / (flow + 0.1)
        weights = {
            "FDG": delivery * (1 + hypoxia),
            "FET": np.sqrt(delivery),
            "FMISO": delivery * hypoxia,
            "FAZA": delivery * hypoxia**2,
            "CUSTOM": s.custom[0] + s.custom[1] * hypoxia + s.custom[2] * flow,
        }
        if s.tracer not in weights:
            raise ValueError("Unknown synthetic tracer")
        signal = signal * weights[s.tracer]
    return s.background_bqml * (background + 9 * signal)


def observations(
    density, tissue, spacing, thresholds, fwhm, random_seed, *, settings=PETSettings(), biology=None, organ=None
):
    """Blur before binning, then sample counts for the actual reconstructed voxel volume."""
    s = settings
    positive = (spacing, s.duration, s.sensitivity, s.activity_mbq, s.weight_kg, s.background_bqml)
    nonnegative = (fwhm, s.correlation_mm, s.attenuation_per_mm, s.scatter, s.organ_ratio, *s.custom, *thresholds)
    if (
        not np.isfinite(positive + nonnegative).all()
        or min(positive) <= 0
        or min(nonnegative) < 0
        or max(thresholds) > 1
        or not isinstance(s.binning, int)
        or not 1 <= s.binning <= 8
        or s.units not in {"CNTS", "BQML", "GML"}
        or not 0 <= s.scatter <= 1
    ):
        raise ValueError("Invalid imaging settings")
    ct, mr, pet = thresholds
    activity = concentration(density, tissue, pet, s, biology, organ)
    if s.attenuation_per_mm:
        # Single opposed-ray path length proxy along y, no reconstruction correction.
        activity *= np.exp(-s.attenuation_per_mm * spacing * tissue.sum(axis=1, keepdims=True))
    if s.scatter:
        activity += s.scatter * _blur(activity, spacing, 20)
    activity = _bin(_blur(activity, spacing, fwhm), s.binning)
    pitch = spacing * s.binning
    exposure = pitch**3 / 1000 * s.duration * s.sensitivity
    counts = np.random.default_rng(random_seed).poisson(np.maximum(activity * exposure, 0))
    if s.correlation_mm:
        counts = _blur(counts, pitch, s.correlation_mm)
    if s.units != "CNTS":
        counts = counts / exposure
        if s.units == "GML":
            counts *= s.weight_kg * 1000 / (s.activity_mbq * 1e6)
    return {
        "CT": np.where(tissue, 35 + 30 * np.where(below(density, ct), 0, density), -1000),
        "MR": 80 * tissue + 150 * np.where(below(density, mr), 0, density),
        "PT": counts,
    }
