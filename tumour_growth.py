"""Synthetic isotropic tumour invasion, vascular adaptation and oxygen supply."""

from dataclasses import dataclass, astuple
from math import ceil

import numpy as np


@dataclass(frozen=True)
class GrowthSettings:
    spacing_mm: float = 2.0
    diffusion: float = 0.2  # mm²/day
    proliferation: float = 0.08  # per day
    vascular_base: float = 0.25
    angiogenesis: float = 0.1  # per day
    supply_mmhg: float = 40.0
    consumption: float = 2.0  # relative to vascular supply


def _flux(field: np.ndarray, edges: list[tuple]) -> np.ndarray:
    """Conservative nearest-neighbour exchange across internal faces only."""
    result = np.zeros_like(field)
    for left, right, connected in edges:
        transfer = (field[right] - field[left]) * connected
        result[left] += transfer
        result[right] -= transfer
    return result


def simulate(
    seed: np.ndarray,
    days: int,
    settings: GrowthSettings = GrowthSettings(),
    *,
    tissue: np.ndarray | None = None,
    vessels: np.ndarray | None = None,
    max_steps: int = 10000,
) -> dict[str, np.ndarray]:
    """Evolve a fractional cell-density field with impermeable tissue boundaries."""
    s = settings
    if (
        not np.isfinite(astuple(s)).all()
        or min(astuple(s)) < 0
        or s.spacing_mm <= 0
        or s.vascular_base > 1
        or s.supply_mmhg <= 0
    ):
        raise ValueError("Invalid growth parameters")
    if not isinstance(days, int) or days < 0:
        raise ValueError("Days must be a non-negative integer")
    cells = np.array(seed, dtype=np.float64, copy=True)
    if cells.ndim != 3 or not cells.size or not np.isfinite(cells).all() or cells.min() < 0 or cells.max() > 1:
        raise ValueError("Expected a 3D seed with fractions from zero to one")
    mask = np.ones_like(cells, dtype=bool) if tissue is None else np.asarray(tissue, dtype=bool)
    if mask.shape != cells.shape or not mask.any() or np.any(cells[~mask]):
        raise ValueError("Seed must lie inside a nonempty tissue mask on the same grid")
    vascular = mask * s.vascular_base
    if vessels is not None:
        source = np.asarray(vessels, dtype=bool)
        if source.shape != cells.shape or np.any(source & ~mask):
            raise ValueError("Vascular sources must lie inside tissue")
        vascular[source] = 1.0

    # Explicit diffusion has six neighbours. Keep the centre weight positive.
    rate = s.diffusion / s.spacing_mm**2
    per_day = max(1, ceil(6.1 * rate), ceil(4 * max(s.proliferation, s.angiogenesis)))
    steps = days * per_day
    if steps > max_steps:
        raise ValueError("Too many steps. Reduce duration or increase voxel spacing")
    dt = 1 / per_day
    edges = []
    for axis in range(3):
        left = (slice(None),) * axis + (slice(None, -1),)
        right = (slice(None),) * axis + (slice(1, None),)
        edges.append((left, right, mask[left] & mask[right]))

    def oxygen() -> np.ndarray:
        # Local supply-demand equilibrium, then a bounded mixing step
        # representing unresolved oxygen spread over a 1 mm scale.
        demand = vascular + s.consumption * cells
        fraction = np.divide(vascular, demand, out=np.zeros_like(cells), where=demand > 0)
        fraction += _flux(fraction, edges) / (6 + s.spacing_mm**2)
        return np.clip(fraction, 0, 1)

    for _ in range(steps):
        available = oxygen()
        # Hypoxic viable cells recruit vascular capacity towards saturation.
        signal = cells * (1 - available)
        vascular += (1 - vascular) * (-np.expm1(-s.angiogenesis * dt * signal))
        if rate:
            cells += dt * rate * _flux(cells, edges)
        if s.proliferation:
            # Exact local logistic reaction for frozen oxygen during this step.
            cells /= cells + (1 - cells) * np.exp(-s.proliferation * dt * available)
    return {"density": cells, "vascular": vascular, "po2_mmhg": s.supply_mmhg * oxygen()}
