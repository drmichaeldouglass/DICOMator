"""Case consistency, resampling, linked-view and preset regression tests."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import load_module

studio = load_module("studio")
viewer = load_module("viewer")
tools = load_module("tumour_tools")


@pytest.mark.parametrize("idx", range(3))
def test_linked_planes_round_trip(idx):
    volume = np.arange(5 * 8 * 7).reshape(5, 8, 7)
    pos = (1, 5, 2)
    image = viewer.plane(volume, pos, idx)
    row, col = np.argwhere(image == volume[pos])[0]
    initial = list(pos)
    x, y, _, _ = viewer.PLANES[idx]
    initial[x] = initial[y] = 0
    assert viewer.pick(initial, volume.shape, idx, (col + 0.5) / image.shape[1], (row + 0.5) / image.shape[0]) == pos


def test_true_volume_rotation():
    a = np.zeros((12, 8, 7))
    a[1:4, 2:5, 3:6] = 0.7
    front = viewer.render_anatomy(a > 0, a, 0)
    side = viewer.render_anatomy(a > 0, a, 90)
    assert front.shape == side.shape and front.max() <= 1
    assert np.any(front != side)


def test_dose_outside_display_only():
    ds = SimpleNamespace(
        Modality="RTDOSE",
        DoseUnits="GY",
        DoseType="PHYSICAL",
        DoseSummationType="PLAN",
        FrameOfReferenceUID="1.2.3",
        ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
        GridFrameOffsetVector=[0, 2],
        ImagePositionPatient=[0, 0, 0],
        PixelSpacing=[1, 1],
        DoseGridScaling=1,
        pixel_array=np.ones((2, 2, 2)),
    )
    points = np.array([[0.5, 0.5, 1], [0.5, 0.5, 3], [-1, 0.5, 1]])
    result = viewer.sample_dose(ds, "1.2.3", points, display=True)
    assert result[0] == 1 and np.isnan(result[1:]).all()
    with pytest.raises(ValueError):
        viewer.sample_dose(ds, "1.2.3", points)


def test_comparison_rejects_mismatched_subgroups():
    report = {
        "frame_uid": "a",
        "research_only": True,
        "groups": {"all": dict(initial_share=1, mean_gy=1, residual_relative_to_total=0.5)},
    }
    with pytest.raises(ValueError):
        studio.compare(report, report, "b")
    with pytest.raises(ValueError):
        studio.compare(report, dict(report, mask_digest="b"), "a")
    with pytest.raises(ValueError):
        studio.compare(report, dict(report, groups={"all": {"initial_share": 0.8}}), "a")


def test_presets_cannot_replace_case_or_treatment_identity():
    for key in ("bio_dose", "bio_fractions", "bio_truth", "report_a", "patient_id", "export_directory"):
        with pytest.raises(ValueError):
            studio.apply_settings(SimpleNamespace(), {key: "other"})


def _acquisition_settings(mr="MRI_T1"):
    return SimpleNamespace(
        imaging_modality=mr,
        study_noise=3,
        study_rings=True,
        bio_ct=0.3,
        bio_mr=0.1,
        bio_pet=0.01,
        bio_tracer="DENSITY",
        bio_units="CNTS",
        bio_binning=2,
        bio_duration=1,
        bio_background=2500,
        bio_weight=70,
        bio_activity=175,
        bio_sensitivity=5,
        bio_correlation=0,
        bio_attenuation=0,
        bio_scatter=0,
        bio_organ_ratio=1,
        bio_custom_base=1,
        bio_custom_hypoxia=0,
        bio_custom_flow=0,
        bio_fwhm=4,
        bio_rng=4,
    )


@pytest.mark.parametrize("mr", ["MRI_T1", "MRI_T2", "T1C", "DWI", "FLAIR"])
def test_study_sequence_and_preview(mr):
    shape = (10, 9, 8)
    d = np.zeros(shape)
    d[2:4] = 0.6
    data = dict(density=d, tissue=np.ones(shape, bool), vascular=d, spacing_mm=2)
    p = _acquisition_settings(mr)
    result = tools.acquire(data, p, ["CT", "MR"])
    assert set(result) == {"CT", "MR"} and data["mr_weighting"] == mr
    assert result["MR"][2, 0, 0] > result["MR"][0, 0, 0]
    assert np.isfinite(result["CT"]).all()
    assert not data["pet_exclusive"].any()
    assert np.array_equal(data["density"], d)
    second = tools.acquire(data, p, ["PT"])
    assert set(second) == {"PT"} and second["PT"].shape == (5, 5, 4)
    np.testing.assert_array_equal(data["pet_exclusive"], d > 0)


def test_study_rings_do_not_change_the_noise():
    shape = (24, 24, 3)
    d = np.zeros(shape)
    images = {}
    for rings in (False, True):
        for noise in (0, 25):
            data = dict(density=d, tissue=np.ones(shape, bool), vascular=d, spacing_mm=2)
            p = _acquisition_settings()
            p.study_rings, p.study_noise = rings, noise
            images[rings, noise] = tools.acquire(data, p, ["CT"])["CT"]
    pattern = images[True, 25] - images[False, 25]
    expected = images[True, 0] - images[False, 0]
    assert expected.std() > 1
    np.testing.assert_allclose(pattern, expected, atol=1)  # Integer HU rounding.
