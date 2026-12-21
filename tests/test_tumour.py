"""Independent limiting cases for the synthetic tumour workflow."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import load_module

growth = load_module("tumour_growth")
maps = load_module("radiosensitivity").radiosensitivity_maps
imaging = load_module("tumour_imaging")
score = load_module("tumour_score")


def test_no_flux_and_stable_substeps():
    mask = np.ones((7, 5, 4), bool)
    mask[3] = False
    cells = np.zeros(mask.shape)
    cells[2, 2, 2] = 1
    settings = growth.GrowthSettings(spacing_mm=0.5, diffusion=2, proliferation=0)
    out = growth.simulate(cells, 2, settings, tissue=mask)["density"]
    assert out.sum() == pytest.approx(1)
    assert out.min() >= 0 and not out[3:].any()
    assert cells.max() == 1


def test_uniform_logistic():
    s = growth.GrowthSettings(consumption=0, proliferation=0.1)
    out = growth.simulate(np.full((3, 2, 1), 0.25), 10, s)
    np.testing.assert_allclose(out["density"], 1 / (1 + 3 * np.exp(-1)))


def test_angiogenesis_and_oxygen():
    cells = np.full((4, 4, 4), 0.5)
    off = growth.simulate(cells, 5, growth.GrowthSettings(angiogenesis=0, proliferation=0))
    on = growth.simulate(cells, 5, growth.GrowthSettings(proliferation=0))
    assert np.all(on["vascular"] > off["vascular"])
    assert np.all(on["po2_mmhg"] > off["po2_mmhg"])
    source = np.zeros_like(cells, dtype=bool)
    source[0] = True
    with_source = growth.simulate(cells, 0, vessels=source)
    assert with_source["po2_mmhg"][0, 0, 0] > with_source["po2_mmhg"][-1, 0, 0]


def test_oxygen_response():
    values = maps([0, 3, 1e10])
    np.testing.assert_allclose(values["omf"], [1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(values["beta_per_gy2"], 0.03 * values["omf"] ** 2)
    np.testing.assert_allclose(maps([0, 1], oer_max=1)["alpha_per_gy"], 0.3)
    with pytest.raises(ValueError):
        maps([np.nan])


def test_hidden_halo_and_pet():
    tissue = np.ones((15, 16, 17), bool)
    tissue[9] = False
    core = np.zeros_like(tissue)
    core[7, 7, 7] = True
    cells = imaging.infiltrate(core, tissue, 1, 5, 0.04)
    assert not cells[9:].any()
    a = imaging.observations(cells, tissue, 1, (0.3, 0.1, 0.01), 3, 42)
    b = imaging.observations(core * 0.6, tissue, 1, (0.3, 0.1, 0.01), 3, 42)
    c = imaging.observations(cells, tissue, 1, (0.3, 0.1, 0.01), 3, 42)
    for key in a:
        np.testing.assert_array_equal(a[key], c[key])
    for key in ["CT", "MR"]:
        np.testing.assert_array_equal(a[key], b[key])
    assert np.any(a["PT"] != b["PT"])


def dose():
    z, y, x = np.indices((3, 4, 5))
    return SimpleNamespace(
        Modality="RTDOSE",
        DoseUnits="GY",
        DoseType="PHYSICAL",
        DoseSummationType="PLAN",
        FrameOfReferenceUID="1.2.3",
        ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
        GridFrameOffsetVector=[0, 2, 5],
        ImagePositionPatient=[-1, 2, 7],
        PixelSpacing=[3, 2],
        DoseGridScaling=0.1,
        pixel_array=x + 10 * y + 100 * z,
    )


def test_resample():
    ds = dose()
    points = np.array([[0, 3.5, 10.5], [7, 11, 12]])
    for offsets in ([0, 2, 5], [7, 9, 12], [12, 9, 7]):
        ds.GridFrameOffsetVector = offsets
        if offsets[0] == 12:
            ds.ImagePositionPatient[2] = 12
            ds.pixel_array = ds.pixel_array[::-1]
        np.testing.assert_allclose(score.sample_dose(ds, "1.2.3", points), [15.55, 23.4])


@pytest.mark.parametrize(
    "key,value",
    [
        ("FrameOfReferenceUID", "1.2.4"),
        ("DoseUnits", "RELATIVE"),
        ("DoseType", "EFFECTIVE"),
        ("DoseSummationType", "BEAM"),
        ("GridFrameOffsetVector", [0, 2, 1]),
        ("ImageOrientationPatient", [0, 1, 0, -1, 0, 0]),
        ("DoseGridScaling", 0),
        ("ImagePositionPatient", [20, 2, 7]),
    ],
)
def test_reject_invalid_dose(key, value):
    ds = dose()
    setattr(ds, key, value)
    with pytest.raises(ValueError):
        score.sample_dose(ds, "1.2.3", np.array([[0, 3.5, 10.5]]))


def test_surviving_fraction():
    ds = dose()
    ds.pixel_array[:] = 40
    cells = np.array([[[0.1]], [[0.6]]])
    truth = dict(
        density=cells,
        origin_mm=np.array([-1, 2, 7]),
        spacing_mm=1,
        frame_uid="1.2.3",
        microscopic=cells < 0.2,
        ct_mr_occult=cells < 0.2,
        all_occult=cells < 0.01,
        **maps(cells, oer_max=1),
    )
    result = score.score_plan(truth, ds, 2)["groups"]
    assert result["all"]["surviving_fraction"] == pytest.approx(np.exp(-0.3 * 4 - 0.03 * 8))
    assert result["microscopic"]["initial_share"] == pytest.approx(1 / 7)
    assert result["all_occult"] is None


def test_float32_cutoff_and_resolution_convergence():
    cells = np.full((5, 5, 5), 0.6)
    limit = float(np.float32(0.6))
    assert not imaging.below(cells, limit).any()
    images = imaging.observations(cells, cells > 0, 2, (limit,) * 3, 0, 42)
    assert np.all(images["CT"] == 53) and np.all(images["MR"] == 170)
    assert images["PT"].mean() == pytest.approx(640, rel=0.03)
    mass = []
    for spacing in [1, 2, 4]:
        axis = np.arange(-20, 21, spacing)
        x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
        core = x * x + y * y + z * z <= 36
        halo = imaging.infiltrate(core, np.ones_like(core), spacing, 8, 0.02)
        mass.append(halo[~core].sum() * spacing**3)
    np.testing.assert_allclose(mass, mass[0], rtol=0.12)


@pytest.mark.parametrize("base", [0, 1])
def test_integer_vascular_and_necrosis(base):
    cells = np.full((3, 3, 3), 0.5)
    result = growth.simulate(cells, 3, growth.GrowthSettings(vascular_base=base, necrosis_days=2))
    assert np.all(result["vascular"] == base)
    assert np.all(result["necrotic"] == (base == 0))
    if base == 0:
        assert not result["density"].any()


def test_oxygen_transport_and_vascular_compression():
    cells = np.ones((9, 3, 3))
    vessels = np.zeros_like(cells, bool)
    vessels[0] = True
    result = growth.simulate(cells, 0, growth.GrowthSettings(vascular_base=0, compression=1), vessels=vessels)
    assert result["perfusion"][0, 0, 0] == 0.5
    assert np.all(np.diff(result["po2_mmhg"][:, 1, 1]) < 0)
    assert result["po2_mmhg"].sum() == pytest.approx(9 * 40 * 0.5 / 2.5, abs=0.001)


def test_pet_count_scaling_and_units():
    d = np.zeros((24, 24, 24))

    def image(**kw):
        return imaging.observations(d, np.ones_like(d, bool), 2, (0.1,) * 3, 0, 42, settings=imaging.PETSettings(**kw))[
            "PT"
        ]

    assert image().mean() == pytest.approx(100, rel=0.01)
    binned = image(binning=2, duration=2)
    assert binned.shape == (12, 12, 12)
    assert binned.mean() == pytest.approx(1600, rel=0.01)
    np.testing.assert_allclose(image(units="BQML"), image() * 25)
    np.testing.assert_allclose(image(units="GML"), image() / 100)
    assert image(attenuation_per_mm=0.01).mean() < 100
    assert image(scatter=0.2).mean() > 110
    assert image(correlation_mm=4).std() < image().std()
    impulse = np.zeros_like(d)
    impulse[12, 12, 12] = 1
    blurred = imaging._blur(impulse, 10, 5)
    assert blurred[11, 12, 12] > 0.01
    assert blurred.sum() == pytest.approx(1)


def test_hypoxia_contrast_and_organ():
    d = np.full((2, 1, 1), 0.5)
    bio = dict(perfusion=np.ones_like(d), po2_mmhg=np.array([0, 40]).reshape(d.shape))
    for tracer in ["FMISO", "FAZA", "FDG", "FET", "CUSTOM"]:
        s = imaging.PETSettings(tracer=tracer, organ_ratio=2)
        field = imaging.concentration(d, d > 0, 0.01, s, bio)
        if tracer in ("FMISO", "FAZA", "FDG"):
            assert field[0] > field[1]
        assert np.all(imaging.concentration(d, d > 0, 1, s, bio, d > 0) == 5000)


def _case():
    import json
    from dataclasses import asdict

    ds = dose()
    ds.SOPInstanceUID = "1.2.3.4"
    ds.pixel_array[:] = 40
    d = np.full((2, 2, 2), 0.1)
    s = growth.GrowthSettings(spacing_mm=1, diffusion=0, proliferation=0, angiogenesis=0)
    fields = growth.simulate(d, 0, s)
    truth = dict(
        **fields,
        **maps(fields["po2_mmhg"], oer_max=1),
        origin_mm=np.array([-1, 2, 7]),
        spacing_mm=1,
        frame_uid="1.2.3",
        axis_order="xyz",
        tissue=d > 0,
        clonogen_fraction=np.ones_like(d),
        microscopic=d > 0,
        ct_mr_occult=d > 0,
        all_occult=d < 0,
        growth_settings=json.dumps(asdict(s)),
        parameters=json.dumps(dict(bio_alpha=0.3, bio_beta=0.03, bio_half=3, bio_oer=1)),
    )
    return truth, ds


@pytest.mark.parametrize(
    "key,bad",
    [
        ("alpha_per_gy", -1),
        ("beta_per_gy2", np.nan),
        ("density", 2),
        ("microscopic", 1),
        ("spacing_mm", 0),
        ("axis_order", "zyx"),
        ("density", np.ones((3, 2, 2))),
    ],
)
def test_invalid_truth(key, bad):
    truth, ds = _case()
    truth[key] = np.full((2, 2, 2), bad) if np.isscalar(bad) and key not in ("axis_order", "spacing_mm") else bad
    with pytest.raises(ValueError):
        score.score_plan(truth, ds, 2)


def test_course_fractionation_and_cohort():
    response = load_module("tumour_response")
    truth, ds = _case()
    static = score.score_plan(truth, ds, 2)["groups"]
    assert static["pet_exclusive"] == static["all"]
    result = response.course(truth, [(0, ds, 0.5), (1, ds, 0.5)], followup=2, clonogens_mm3=10, return_fields=True)
    sf = static["all"]["surviving_fraction"]
    assert result["end_burden_ratio"] == pytest.approx(sf)
    # The untreated case holds eight clonogens. Regrowth starts from whole cells only.
    assert result["followup_burden_ratio"] == pytest.approx(result["regrowth_survivors"] / 8)
    assert result["poisson_tcp"] == pytest.approx(np.exp(-8 * sf))
    assert result["return_to_baseline_day"] is None
    assert np.allclose(result["end_density"], 0.1 * sf)
    assert np.all(truth["density"] == 0.1)
    unequal = response.course(truth, [(0, ds, 0.25), (1, ds, 0.75)])
    assert unequal["end_burden_ratio"] == pytest.approx(np.exp(-0.3 * 4 - 0.03 * 10))
    cases = [("A", truth, dict(first=(ds, 2, 1), second=(ds, 2, 1)))]
    a, b = response.paired_cohort(cases, samples=3)["results"]
    assert a["burden_ratios"] == b["burden_ratios"]
    assert np.std(a["burden_ratios"]) > 0


def _boxed_dose(shape, spacing, low, high, gy):
    """Uniform dose on a grid spanning voxels ``low`` to ``high`` of a truth array."""
    ds = dose()
    ds.SOPInstanceUID = "1.2.3.5"
    count = high - low + 1
    ds.GridFrameOffsetVector = list(np.arange(count) * spacing)
    ds.ImagePositionPatient = [low * spacing] * 3
    ds.PixelSpacing = [spacing, spacing]
    ds.DoseGridScaling = 1
    ds.pixel_array = np.full((count,) * 3, float(gy))
    return ds


def _spreading_case(n=31):
    import json
    from dataclasses import asdict

    settings = growth.GrowthSettings()
    seed = np.zeros((n,) * 3)
    seed[14:17, 14:17, 14:17] = 0.6
    fields = growth.simulate(seed, 2, settings)
    density = fields["density"]
    return dict(
        **fields,
        **maps(fields["po2_mmhg"]),
        origin_mm=np.zeros(3),
        spacing_mm=2.0,
        frame_uid="1.2.3",
        tissue=np.ones_like(density, bool),
        clonogen_fraction=np.ones_like(density),
        microscopic=(density > 0) & (density < 0.05),
        ct_mr_occult=density > 0,
        all_occult=density < 0,
        growth_settings=json.dumps(asdict(settings)),
        parameters=json.dumps(dict(bio_alpha=0.3, bio_beta=0.03, bio_half=3, bio_oer=3)),
    )


def test_course_ignores_only_negligible_disease_outside_the_grid():
    response = load_module("tumour_response")
    truth = _spreading_case()
    # The front advances one voxel per day and leaves this 20 mm margin.
    partial = _boxed_dose(31, 2.0, 4, 26, 20)
    full = _boxed_dose(31, 2.0, 0, 30, 20)
    results = [response.course(truth, [(day, ds, 0.1) for day in range(10)]) for ds in (partial, full)]
    assert results[0]["end_burden_ratio"] == pytest.approx(results[1]["end_burden_ratio"], rel=1e-6)
    # A grid that cuts through meaningful disease is still rejected.
    with pytest.raises(ValueError, match="misses disease"):
        response.course(truth, [(0, _boxed_dose(31, 2.0, 14, 16, 20), 1)])


def test_coverage_is_judged_against_surviving_burden():
    truth, _ = _case()
    truth["density"] = np.full((2, 2, 2), 0.1)
    truth["density"][1] = 1e-9
    truth["origin_mm"] = np.zeros(3)
    ds = _boxed_dose(2, 1.0, 0, 1, 1)
    ds.ImagePositionPatient = [-1, 0, 0]  # Covers x = -1..0, so x = 1 is outside.
    score.score_plan(truth, ds, 1)
    ds.pixel_array[:] = 60  # Now the unirradiated trace would dominate the survivors.
    with pytest.raises(ValueError, match="misses disease"):
        score.score_plan(truth, ds, 1)


def test_regrowth_starts_from_whole_surviving_cells():
    """The chance that nothing regrows must equal the reported Poisson TCP."""
    response = load_module("tumour_response")
    truth, ds = _case()
    plan = [(0, ds, 1.0)]

    def follow(seed, clonogens=10):
        return response.course(truth, plan, followup=1, clonogens_mm3=clonogens, seed=seed)

    results = [follow(seed) for seed in range(400)]
    tcp = results[0]["poisson_tcp"]
    assert 0.2 < tcp < 0.9
    cured = [r["followup_burden_ratio"] == 0 for r in results]
    assert np.mean(cured) == pytest.approx(tcp, abs=0.08)
    survivors = [r["regrowth_survivors"] for r in results]
    assert np.mean(survivors) == pytest.approx(results[0]["expected_survivors"], rel=0.2)
    assert follow(3) == results[3]
    # The expected burden during treatment does not depend on the draw.
    assert len({r["end_burden_ratio"] for r in results}) == 1
    # Without a clonogen density there are no whole cells to count.
    continuous = follow(0, clonogens=0)
    assert "regrowth_survivors" not in continuous
    assert continuous["followup_burden_ratio"] == pytest.approx(continuous["end_burden_ratio"])


def test_sterilised_tumour_never_regrows():
    response = load_module("tumour_response")
    truth = _spreading_case()
    plan = [(0, _boxed_dose(31, 2.0, 0, 30, 60), 1)]
    sterile = response.course(truth, plan, followup=5, clonogens_mm3=1000, return_fields=True)
    assert sterile["regrowth_survivors"] == 0 and not sterile["followup_density"].any()
    assert response.course(truth, plan, followup=5)["followup_burden_ratio"] > 0
