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
