"""Compare synthetic disease burden with an axial physical PLAN RT Dose."""

import numpy as np


def sample_dose(ds, frame_uid: str, points: np.ndarray) -> np.ndarray:
    """Trilinear sampling in DICOM patient mm. Reject ambiguous or partial coverage."""
    if (
        ds.Modality != "RTDOSE"
        or ds.DoseUnits != "GY"
        or ds.DoseType != "PHYSICAL"
        or ds.DoseSummationType != "PLAN"
        or not frame_uid
        or ds.FrameOfReferenceUID != frame_uid
    ):
        raise ValueError("Expected matching frame and PHYSICAL PLAN RT Dose in Gy")
    if not np.allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0], atol=1e-6, rtol=0):
        raise ValueError("Only axial identity orientation is supported")
    offsets = np.array(ds.GridFrameOffsetVector, dtype=float)
    origin = np.asarray(ds.ImagePositionPatient, dtype=float)
    dy, dx = map(float, ds.PixelSpacing)
    scale = float(ds.DoseGridScaling)
    if (
        not np.isfinite([*origin, *offsets, dy, dx, scale]).all()
        or min(dx, dy, scale) <= 0
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid geometry or dose scaling")
    if offsets[0] == 0:
        offsets += origin[2]
    elif not np.isclose(offsets[0], origin[2], rtol=0, atol=1e-5):
        raise ValueError("Ambiguous frame offset convention")
    grid = np.asarray(ds.pixel_array)
    if grid.ndim != 3 or min(grid.shape) < 2 or len(offsets) != len(grid) or grid.min() < 0:
        raise ValueError("Expected a nonnegative multi-frame 3D grid")
    if offsets[0] > offsets[-1]:
        offsets, grid = offsets[::-1], grid[::-1]
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Frame offsets must be strictly monotonic")
    result = np.empty(len(points))
    for start in range(0, len(points), 65536):
        x, y, z = points[start : start + 65536].T
        if np.any((z < offsets[0] - 1e-5) | (z > offsets[-1] + 1e-5)):
            raise ValueError("Dose grid misses disease. Extend grid coverage")
        coords = np.array([np.interp(z, offsets, np.arange(len(grid))), (y - origin[1]) / dy, (x - origin[0]) / dx])
        high = np.array(grid.shape)[:, None] - 1
        if np.any((coords < -1e-5) | (coords > high + 1e-5)):
            raise ValueError("Dose grid misses disease. Extend grid coverage")
        coords = np.clip(coords, 0, high)
        base = np.minimum(coords.astype(int), high - 1)
        frac = coords - base
        sampled = np.zeros_like(x, dtype=float)
        for corner in np.ndindex(2, 2, 2):
            shift = np.array(corner)[:, None]
            weight = np.prod(np.where(shift, frac, 1 - frac), axis=0)
            sampled += weight * grid[tuple(base + shift)]
        result[start : start + len(x)] = sampled * scale
    return result


def score_plan(truth, ds, fractions: int) -> dict:
    """Density-weighted surviving fractions for equal fractions and frozen biology."""
    if not isinstance(fractions, int) or fractions < 1:
        raise ValueError("Enter the number of equal fractions")
    active = truth["density"] > 0
    weights = truth["density"][active]
    if not weights.size:
        raise ValueError("No disease to score")
    points = truth["origin_mm"] + np.argwhere(active) * truth["spacing_mm"]
    dose = sample_dose(ds, str(truth["frame_uid"]), points)
    survival = np.exp(-truth["alpha_per_gy"][active] * dose - truth["beta_per_gy2"][active] * dose**2 / fractions)
    report = {"equal_fractions": fractions, "groups": {}}
    for group in ("all", "microscopic", "ct_mr_occult", "all_occult"):
        use = np.ones_like(weights, dtype=bool) if group == "all" else truth[group][active]
        if not use.any():
            report["groups"][group] = None
            continue
        w = weights[use]
        report["groups"][group] = {
            "initial_share": float(w.sum() / weights.sum()),
            "mean_gy": float(np.average(dose[use], weights=w)),
            "surviving_fraction": float(np.average(survival[use], weights=w)),
            "residual_relative_to_total": float(w @ survival[use] / weights.sum()),
        }
    return report
