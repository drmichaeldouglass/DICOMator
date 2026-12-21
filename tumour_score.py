"""Compare synthetic disease burden with an axial physical PLAN RT Dose."""

import numpy as np


def sample_dose(ds, frame_uid: str, points: np.ndarray, *, display=False) -> np.ndarray:
    """Trilinear sampling in DICOM patient mm. Reject ambiguous or partial coverage."""
    if (
        str(getattr(ds, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.481.2")) != "1.2.840.10008.5.1.4.1.1.481.2"
        or ds.Modality != "RTDOSE"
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
    if (
        grid.ndim != 3
        or min(grid.shape) < 2
        or len(offsets) != len(grid)
        or not np.isfinite(grid).all()
        or grid.min() < 0
    ):
        raise ValueError("Expected a nonnegative multi-frame 3D grid")
    if offsets[0] > offsets[-1]:
        offsets, grid = offsets[::-1], grid[::-1]
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Frame offsets must be strictly monotonic")
    result = np.empty(len(points))
    for start in range(0, len(points), 65536):
        x, y, z = points[start : start + 65536].T
        outside = (z < offsets[0] - 1e-5) | (z > offsets[-1] + 1e-5)
        coords = np.array([np.interp(z, offsets, np.arange(len(grid))), (y - origin[1]) / dy, (x - origin[0]) / dx])
        high = np.array(grid.shape)[:, None] - 1
        outside |= np.any((coords < -1e-5) | (coords > high + 1e-5), axis=0)
        if outside.any() and not display:
            raise ValueError("Dose grid misses disease. Extend grid coverage")
        coords = np.clip(coords, 0, high)
        base = np.minimum(coords.astype(int), high - 1)
        frac = coords - base
        sampled = np.zeros_like(x, dtype=float)
        for corner in np.ndindex(2, 2, 2):
            shift = np.array(corner)[:, None]
            weight = np.prod(np.where(shift, frac, 1 - frac), axis=0)
            sampled += weight * grid[tuple(base + shift)]
        sampled *= scale
        if not np.isfinite(sampled).all():
            raise ValueError("Non-finite dose")
        if display:
            sampled[outside] = np.nan
        result[start : start + len(x)] = sampled
    return result


#: Largest share of the surviving burden that may lie outside the dose grid.
OUTSIDE_BURDEN_TOLERANCE = 1e-4


def sample_disease_dose(ds, frame_uid: str, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dose, outside)`` for disease voxels, with zero dose off the grid.

    The growth model spreads vanishingly small densities one voxel per step, so
    some voxels may lie off a clinically adequate grid. Callers must pass their
    surviving burden to :func:`require_coverage` before using the result.
    """
    dose = sample_dose(ds, frame_uid, points, display=True)
    outside = np.isnan(dose)
    dose[outside] = 0
    return dose, outside


def require_coverage(surviving: np.ndarray, outside: np.ndarray) -> None:
    """Reject a grid whose unirradiated disease could affect the result.

    Comparing with the burden left *after* irradiation matters: cells off the
    grid all survive, so a small initial share can still dominate the outcome.
    """
    if outside.any() and (
        outside.all() or surviving[outside].sum() > OUTSIDE_BURDEN_TOLERANCE * surviving.sum()
    ):
        raise ValueError("Dose grid misses disease. Extend grid coverage")


def validate_truth(truth):
    """Validate stored fields before using any of them as indices or weights."""
    d = np.asarray(truth["density"])
    if d.ndim != 3 or not d.size or max(d.shape) > 512 or d.size > 2500000:
        raise ValueError("Invalid truth shape")
    spacing = np.asarray(truth["spacing_mm"])
    origin = np.asarray(truth["origin_mm"])
    if (
        origin.shape != (3,)
        or not np.isfinite(origin).all()
        or spacing.ndim
        or not np.isfinite(spacing)
        or spacing <= 0
        or str(truth.get("axis_order", "xyz")) != "xyz"
        or not str(truth["frame_uid"]).strip()
    ):
        raise ValueError("Invalid truth geometry")
    for key in (
        "density",
        "alpha_per_gy",
        "beta_per_gy2",
        "vascular",
        "po2_mmhg",
        "perfusion",
        "initial",
        "omf",
        "hypoxic_days",
        "clonogen_fraction",
    ):
        if key not in truth and key not in ("density", "alpha_per_gy", "beta_per_gy2"):
            continue
        a = np.asarray(truth[key])
        if (
            a.shape != d.shape
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or a.min() < 0
            or (key in {"density", "vascular", "initial", "omf", "perfusion", "clonogen_fraction"} and a.max() > 1)
        ):
            raise ValueError(f"Invalid truth field {key}")
    for key in (
        "microscopic",
        "ct_mr_occult",
        "all_occult",
        "pet_exclusive",
        "tissue",
        "core",
        "vessels",
        "necrotic",
        "organ",
    ):
        if key not in truth and key not in ("microscopic", "ct_mr_occult", "all_occult"):
            continue
        mask = truth[key]
        if mask.shape != d.shape or mask.dtype != bool:
            raise ValueError(f"Invalid truth mask {key}")
        if key in ("microscopic", "ct_mr_occult", "all_occult", "pet_exclusive") and np.any(mask & (d == 0)):
            raise ValueError("Disease mask extends beyond viable disease")
    exclusive = truth["ct_mr_occult"] & ~truth["all_occult"]
    if np.any(truth["all_occult"] & ~truth["ct_mr_occult"]) or (
        "pet_exclusive" in truth and not np.array_equal(truth["pet_exclusive"], exclusive)
    ):
        raise ValueError("Inconsistent occult masks")
    if "tissue" in truth and np.any((d > 0) & ~truth["tissue"]):
        raise ValueError("Disease outside tissue")
    return exclusive


def score_plan(truth, ds, fractions: int) -> dict:
    """Density-weighted surviving fractions for equal fractions and frozen biology."""
    if not isinstance(fractions, int) or fractions < 1:
        raise ValueError("Enter the number of equal fractions")
    exclusive = validate_truth(truth)
    active = truth["density"] > 0
    weights = truth["density"][active]
    if not weights.size:
        raise ValueError("No disease to score")
    points = truth["origin_mm"] + np.argwhere(active) * truth["spacing_mm"]
    dose, outside = sample_disease_dose(ds, str(truth["frame_uid"]), points)
    survival = np.exp(-truth["alpha_per_gy"][active] * dose - truth["beta_per_gy2"][active] * dose**2 / fractions)
    if not np.isfinite(survival).all() or np.any((survival < 0) | (survival > 1)):
        raise ValueError("Invalid surviving fraction")
    report = {"equal_fractions": fractions, "groups": {}}
    for group in ("all", "microscopic", "ct_mr_occult", "all_occult", "pet_exclusive"):
        use = (
            np.ones_like(weights, dtype=bool)
            if group == "all"
            else (exclusive if group == "pet_exclusive" else truth[group])[active]
        )
        if not use.any():
            report["groups"][group] = None
            continue
        w = weights[use]
        require_coverage(w * survival[use], outside[use])
        report["groups"][group] = {
            "initial_share": float(w.sum() / weights.sum()),
            "mean_gy": float(np.average(dose[use], weights=w)),
            "surviving_fraction": float(np.average(survival[use], weights=w)),
            "residual_relative_to_total": float(w @ survival[use] / weights.sum()),
        }
    return report
