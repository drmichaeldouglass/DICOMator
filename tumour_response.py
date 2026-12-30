"""Research-only treatment experiments on synthetic fields. No patient outcome estimates."""

import json
from dataclasses import replace

import numpy as np

from .tumour_growth import GrowthSettings, simulate_iter
from .tumour_score import require_coverage, sample_disease_dose, score_plan, validate_truth
from .radiosensitivity import radiosensitivity_maps


def course(*args, **kwargs):
    job = course_iter(*args, **kwargs)
    while True:
        try:
            next(job)
        except StopIteration as done:
            return done.value


def course_iter(
    truth, schedule, *, followup=0, clonogens_mm3=0.0, growth_scale=1.0, sensitivity_scale=1.0, return_fields=False,
    seed=42,
):
    """Each (day, PLAN dataset, multiplier) specifies one model exposure, including variable plans.

    Burden and TCP during treatment are expected (mean) values. With
    ``clonogens_mm3`` set, follow-up instead regrows one random draw of whole
    surviving cells, repeatable through ``seed``. Without it there is no cell
    count to draw from, so arbitrarily small densities regrow.
    """
    validate_truth(truth)
    params = json.loads(str(truth["parameters"]))
    settings = GrowthSettings(**json.loads(str(truth["growth_settings"])))
    if (
        not schedule
        or not isinstance(followup, int)
        or followup < 0
        or not np.isfinite([growth_scale, sensitivity_scale, clonogens_mm3]).all()
        or min(growth_scale, sensitivity_scale, clonogens_mm3) < 0
    ):
        raise ValueError("Invalid course parameters")
    settings = replace(settings, proliferation=settings.proliferation * growth_scale)
    spacing = float(truth["spacing_mm"])
    if settings.spacing_mm != spacing:
        raise ValueError("Inconsistent biological spacing")
    tissue = truth["tissue"]
    vessels = truth["vessels"]
    state = {k: truth[k] for k in ("density", "vascular", "hypoxic_days", "necrotic", "po2_mmhg")}
    density = state["density"].astype(float, copy=True)
    if not density.any() or np.any(state["necrotic"] & (density > 0)):
        raise ValueError("Invalid viable disease")
    if (len(schedule) + schedule[-1][0] + followup) * density.size > 250_000_000:
        raise ValueError("Course exceeds work budget. Use coarser voxels or shorter follow-up")
    baseline = float(density.sum())
    history = []
    last = 0

    def advance(days, completed):
        job = simulate_iter(
            density,
            days,
            settings,
            tissue=tissue,
            vessels=vessels,
            state=state,
            max_steps=min(2000, 120000000 // density.size),
        )
        while True:
            try:
                yield (completed + next(job)) / (len(schedule) + followup)
            except StopIteration as done:
                return done.value

    for day, ds, scale in schedule:
        if not isinstance(day, int) or day < last or scale <= 0 or not np.isfinite(scale):
            raise ValueError("Use ordered nonnegative integer days and positive dose multipliers")
        if day > last:
            state = yield from advance(day - last, len(history))
            density = state["density"]
        active = density > 0
        points = truth["origin_mm"] + np.argwhere(active) * spacing
        dose, outside = sample_disease_dose(ds, str(truth["frame_uid"]), points)
        dose *= scale
        maps = radiosensitivity_maps(
            state["po2_mmhg"][active],
            alpha=params["bio_alpha"],
            beta=params["bio_beta"],
            oer_max=params["bio_oer"],
            half_mmhg=params["bio_half"],
        )
        loss = maps["alpha_per_gy"] * dose + maps["beta_per_gy2"] * dose**2
        density[active] *= np.exp(-sensitivity_scale * loss)
        if not np.isfinite(density).all():
            raise ValueError("Invalid response")
        require_coverage(density[active], outside)
        history.append(
            dict(day=day, dose_uid=str(ds.SOPInstanceUID), scale=scale, burden_ratio=float(density.sum() / baseline))
        )
        last = day
        yield len(history) / (len(schedule) + followup)
    result = dict(
        history=history,
        end_burden_ratio=history[-1]["burden_ratio"],
        clonogens_mm3=clonogens_mm3,
        followup_days=followup,
        return_to_baseline_day=None,
        growth_scale=growth_scale,
        sensitivity_scale=sensitivity_scale,
    )
    if clonogens_mm3:
        expected = float((density * truth["clonogen_fraction"]).sum() * spacing**3 * clonogens_mm3)
        result.update(expected_survivors=expected, poisson_tcp=float(np.exp(-expected)))
    if return_fields:
        result["end_density"] = density.copy()
    if clonogens_mm3 and followup:
        density, survivors = draw_surviving_clonogens(
            density, truth["clonogen_fraction"], spacing**3, clonogens_mm3, seed
        )
        result.update(regrowth_survivors=survivors, regrowth_seed=seed)
    if density.sum() >= baseline:
        result["return_to_baseline_day"] = 0
    for day in range(1, followup + 1):
        state = yield from advance(1, len(schedule) + day - 1)
        density = state["density"]
        if result["return_to_baseline_day"] is None and density.sum() >= baseline:
            result["return_to_baseline_day"] = day
    result["followup_burden_ratio"] = float(density.sum() / baseline)
    if return_fields:
        result["followup_density"] = density
    return result


def draw_surviving_clonogens(density, clonogen_fraction, voxel_mm3, clonogens_mm3, seed):
    """Replace expected survivors by a random whole number of cells per voxel.

    Averaged over many tumours, a voxel may hold 0.001 surviving clonogens. In
    any one tumour it holds none or at least one, so only whole cells may seed
    regrowth. Counts are Poisson distributed about the expected value, which
    makes the chance of no survivors anywhere equal to the reported Poisson
    TCP. Returns ``(density, survivors)``.
    """
    full_voxel = clonogen_fraction * voxel_mm3 * clonogens_mm3
    survivors = np.random.default_rng(seed).poisson(density * full_voxel)
    whole = np.divide(survivors, full_voxel, out=np.zeros_like(density), where=full_voxel > 0)
    return np.minimum(whole, 1), int(survivors.sum())


def paired_cohort(cases, *, samples=10, seed=42, relative_sd=0.1, followup=0, clonogens_mm3=0.0):
    """Paired synthetic scenarios with identical parameter draws across plans in each case."""
    if not isinstance(samples, int) or samples < 1 or not 0 <= relative_sd <= 1:
        raise ValueError("Invalid ensemble parameters")
    root_seed = np.random.SeedSequence(seed)
    rng = np.random.default_rng(root_seed)
    # Generate one root of integer entropy, reused for each paired plan.
    paired_entropy = [int(seed)] if isinstance(seed, (int, np.integer)) else root_seed.generate_state(4).tolist()
    rows = []
    for case_index, (case_id, truth, plans) in enumerate(cases):
        if len(plans) < 2:
            raise ValueError("Provide at least two plans per phantom")
        reference = None
        reference_label = next(iter(plans))
        draws = rng.normal(1, relative_sd, (samples, 2)).clip(0)
        for label, (ds, n, interval) in plans.items():
            if not isinstance(interval, int) or interval < 0:
                raise ValueError("Invalid interval")
            static = score_plan(truth, ds, n)
            schedule = [(k * interval, ds, 1 / n) for k in range(n)]
            ratios = [
                course(
                    truth,
                    schedule,
                    growth_scale=g,
                    sensitivity_scale=s,
                    followup=followup,
                    clonogens_mm3=clonogens_mm3,
                    seed=[*paired_entropy, case_index, i],
                )["followup_burden_ratio"]
                for i, (g, s) in enumerate(draws)
            ]
            if reference is None:
                reference = np.asarray(ratios)
            differences = np.asarray(ratios) - reference
            rows.append(
                dict(
                    case=case_id,
                    plan=label,
                    reference=reference_label,
                    frame_uid=str(truth["frame_uid"]),
                    paired_difference_5_50_95=np.percentile(differences, [5, 50, 95]).tolist(),
                    dose_uid=str(ds.SOPInstanceUID),
                    static=static,
                    interval=interval,
                    followup=followup,
                    burden_ratios=ratios,
                    percentiles_5_50_95=np.percentile(ratios, [5, 50, 95]).tolist(),
                )
            )
    return dict(
        seed=seed, samples=samples, relative_sd=relative_sd, clonogens_mm3=clonogens_mm3, results=rows
    )


def compare_exports(manifest, output):
    """Run paired experiments from an explicit file list. Write a new JSON report."""
    from pathlib import Path
    import pydicom

    path = Path(manifest)
    spec = json.loads(path.read_text(encoding="utf-8"))

    def read_cases():
        if not spec["cases"]:
            raise ValueError("No phantoms specified")
        for case in spec["cases"]:
            plans = {
                label: (pydicom.dcmread(path.parent / plan["dose"]), plan["fractions"], plan["interval"])
                for label, plan in case["plans"].items()
            }
            with np.load(path.parent / case["truth"], allow_pickle=False) as truth:
                yield case["id"], dict(truth), plans

    report = paired_cohort(
        read_cases(),
        samples=spec.get("samples", 10),
        seed=spec.get("seed", 42),
        relative_sd=spec.get("relative_sd", 0.1),
        followup=spec.get("followup", 0),
        clonogens_mm3=spec.get("clonogens_mm3", 0.0),
    )
    report["research_only"] = True
    data = json.dumps(report, allow_nan=False, indent=2)
    with Path(output).open("x", encoding="utf-8") as f:
        f.write(data)
    return report
