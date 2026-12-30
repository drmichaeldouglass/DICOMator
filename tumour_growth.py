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
    consumption: float = 2.0
    transport_mm: float = 1.0
    regression: float = 0.0
    compression: float = 0.0
    necrosis_days: float = 0.0
    necrosis_mmhg: float = 2.0


def _flux(field: np.ndarray, edges: list[tuple]) -> np.ndarray:
    """Conservative nearest-neighbour exchange across internal faces only."""
    result = np.zeros_like(field)
    for left, right, connected in edges:
        transfer = (field[right] - field[left]) * connected
        result[left] += transfer
        result[right] -= transfer
    return result


def simulate(*args, **kwargs):
    """Blocking entry point for scripted experiments."""
    job = simulate_iter(*args, **kwargs)
    while True:
        try:
            next(job)
        except StopIteration as done:
            return done.value


def simulate_iter(
    seed: np.ndarray,
    days: int,
    settings: GrowthSettings = GrowthSettings(),
    *,
    tissue: np.ndarray | None = None,
    vessels: np.ndarray | None = None,
    max_steps: int = 10000,
    state=None,
):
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
    vascular = mask * float(s.vascular_base)
    source = np.zeros_like(mask)
    hypoxic_days = np.zeros_like(cells)
    necrotic = np.zeros_like(mask)
    if state is not None:
        vascular = state["vascular"].astype(float, copy=True)
        hypoxic_days = np.asarray(state["hypoxic_days"], dtype=np.float64).copy()
        necrotic = np.asarray(state["necrotic"], dtype=bool).copy()
        if any(a.shape != cells.shape for a in (vascular, hypoxic_days, necrotic)):
            raise ValueError("Invalid continuation state")
        mask = mask & ~necrotic
    if vessels is not None:
        source = np.asarray(vessels, dtype=bool)
        if source.shape != cells.shape or np.any(source & ~(mask | necrotic)):
            raise ValueError("Vascular sources must lie inside tissue")
        vascular[source & mask] = 1.0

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

    def refresh_edges():
        for left, right, connected in edges:
            np.logical_and(mask[left], mask[right], out=connected)

    def oxygen():
        # Screened diffusion of local equilibrium oxygen. Missing faces have zero flux.
        flow = vascular / (1 + s.compression * cells)
        demand = flow + s.consumption * cells
        local = np.divide(flow, demand, out=np.zeros_like(cells), where=demand > 0)
        length2 = (s.transport_mm / s.spacing_mm) ** 2
        if not length2:
            return flow, local
        # Conjugate gradients for (I - L² Laplacian) p = local.
        # The symmetric no-flux stencil is positive definite after adding I.
        field = local.copy()
        residual = length2 * _flux(field, edges)
        direction = residual.copy()
        squared = np.sum(residual**2)
        for _ in range(512):
            if np.max(np.abs(residual)) <= 1e-6:
                return flow, np.clip(field, 0, 1)
            product = direction - length2 * _flux(direction, edges)
            alpha = squared / np.sum(direction * product)
            field += alpha * direction
            residual -= alpha * product
            next_squared = np.sum(residual**2)
            direction = residual + (next_squared / squared) * direction
            squared = next_squared
        raise ValueError("Oxygen solver did not converge. Reduce transport length or increase voxel size")

    for step_index in range(steps):
        _, available = oxygen()
        # Local and neighbouring vessels seed recruitment. An isolated avascular
        # component cannot grow vessels spontaneously.
        # Seven-point stencil: centre plus six neighbours, with no-flux
        # faces retaining their weight at tissue boundaries.
        support = np.clip(vascular + _flux(vascular, edges) / 7, 0, 1)
        signal = cells * (1 - available) * support
        vascular += (1 - vascular) * (-np.expm1(-s.angiogenesis * dt * signal))
        vascular *= np.exp(-s.regression * dt * (1 - cells))
        vascular[source & mask] = 1
        if rate:
            cells += dt * rate * _flux(cells, edges)
        if s.proliferation:
            cells /= cells + (1 - cells) * np.exp(-s.proliferation * dt * available)
        if s.necrosis_days:
            hypoxic = (cells > 0) & (s.supply_mmhg * available < s.necrosis_mmhg)
            hypoxic_days[~hypoxic] = 0
            hypoxic_days[hypoxic] += dt
            # Accumulated floating point steps may round just below the
            # threshold. Bound the time tolerance to roundoff, not a full step.
            tolerance = min(
                dt * 1e-6,
                8 * np.finfo(np.float64).eps * max(1, s.necrosis_days * per_day) * s.necrosis_days,
            )
            dead = hypoxic & (hypoxic_days >= s.necrosis_days - tolerance)
            if dead.any():
                necrotic |= dead
                mask = mask & ~dead
                cells[dead] = vascular[dead] = 0
                refresh_edges()
        yield (step_index + 1) / steps
    flow, available = oxygen()
    return {
        "density": cells,
        "vascular": vascular,
        "perfusion": flow,
        "po2_mmhg": s.supply_mmhg * available,
        "hypoxic_days": hypoxic_days,
        "necrotic": necrotic,
        "vessels": source,
    }
