"""Regression tests for the export, geometry and numerical review findings."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mathutils import Vector

from conftest import load_module
from test_export_safety import _props
from test_tumour import _case
from test_walk_loops import FakeVert, FakeEdge

artifacts = load_module("artifacts")
constants = load_module("constants")
operators = load_module("operators")
voxelization = load_module("voxelization")
growth = load_module("tumour_growth")
response = load_module("tumour_response")
common = load_module("dicom_common")
dc = load_module("dicom_export")
dose = load_module("rtdose_export")
rtstruct = load_module("rtstruct_export")
drr = load_module("drr")
viewer = load_module("viewer")
tools = load_module("tumour_tools")
studio = load_module("studio")


@pytest.mark.parametrize("broken", [False, True])
def test_symlink_destination_rejected_before_staging(tmp_path, broken):
    target = tmp_path / "target"
    if not broken:
        target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        operators._prepare_atomic_output_directory(str(link))
    assert not list(tmp_path.glob(".link-*"))


def test_completed_stage_preserved_when_publish_fails(tmp_path):
    final, staged = operators._prepare_atomic_output_directory(str(tmp_path / "export"))
    Path(staged, "CT.dcm").write_bytes(b"completed")
    Path(final).mkdir()
    Path(final, "existing").write_bytes(b"do not touch")
    op = operators.DICOMATOR_OT_export_dicom()
    op._staging_dir, op._final_output_dir, op._synchronous = staged, final, True
    context = SimpleNamespace(window_manager=None)
    error = op._finish(context, commit=True)
    assert "Complete export retained" in error
    assert Path(staged, "CT.dcm").read_bytes() == b"completed"
    assert Path(final, "existing").read_bytes() == b"do not touch"


@pytest.mark.parametrize("background", [True, False])
def test_operator_headless_or_failed_modal_registration(tmp_path, monkeypatch, background):
    mesh = SimpleNamespace(type="MESH", name="Cube", dicomator_object_type="CT")
    p = _props(ui_mode="BASIC", export_directory=str(tmp_path / "export"))
    called = []
    reports = []

    def job(self, context, config):
        Path(config["output_dir"], "CT.dcm").write_bytes(b"complete")
        yield 0.5
        return {"success": "done"}

    def register(op):
        called.append("register")
        return False

    monkeypatch.setattr(operators, "resolve_output_directory", lambda path: path)
    monkeypatch.setattr(operators.bpy, "app", SimpleNamespace(background=background), raising=False)
    monkeypatch.setattr(operators.DICOMATOR_OT_export_dicom, "_export_job", job)
    ctx = SimpleNamespace(
        scene=SimpleNamespace(dicomator_props=p, frame_current=1, frame_subframe=0),
        selected_objects=[mesh], active_object=mesh, window=object(),
        workspace=SimpleNamespace(status_text_set=lambda value: None),
        window_manager=SimpleNamespace(
            progress_begin=lambda *args: called.append("start"),
            progress_end=lambda: called.append("end"),
            event_timer_add=lambda *a, **kw: object(),
            event_timer_remove=lambda timer: called.append("remove"),
            modal_handler_add=register,
        ),
    )
    op = operators.DICOMATOR_OT_export_dicom()
    op.report = lambda level, message: reports.append(message)
    assert op.execute(ctx) == ({"FINISHED"} if background else {"CANCELLED"})
    assert not op._running and op._job is None and op._timer is None
    if background:
        assert not called
        assert Path(p.export_directory, "CT.dcm").read_bytes() == b"complete"
    else:
        assert called == ["start", "register", "remove", "end"]
        assert not Path(p.export_directory).exists()
    assert not list(tmp_path.glob(".export-*"))


def test_missing_evaluated_mesh_and_faceless_bounds():
    cleared = []
    evaluated = SimpleNamespace(to_mesh=lambda **kwargs: None, to_mesh_clear=lambda: cleared.append(True))
    obj = SimpleNamespace(evaluated_get=lambda graph: evaluated, data=SimpleNamespace(polygons=[]))
    assert voxelization._object_geometry(obj, object(), apply_modifiers=True) is None
    assert voxelization._object_world_vertices(obj, object(), apply_modifiers=True).shape == (0, 3)
    assert len(cleared) == 2
    assert voxelization._object_world_vertices(obj, None, apply_modifiers=False).shape == (0, 3)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64, np.int8])
def test_dicom_hu_encoding_integer_bounds(dtype):
    grid = np.array([0, np.iinfo(dtype).max], dtype=dtype)
    pixels, _, _ = dc._encode_voxel_grid(grid, "CT", True, "CNTS", 1)
    assert pixels.tolist() == [0, min(3071, np.iinfo(dtype).max)]


def _one_voxel(monkeypatch, crossings, cavity=False):
    obj = SimpleNamespace(name="Solid")
    bounds = (0, 0.001, 0, 0.001, 0, 0.001)
    shell = SimpleNamespace(ray_cast=object())
    shells = [(shell, 1, bounds)]
    if cavity:
        hole = SimpleNamespace(ray_cast=object())
        shells.append((hole, -1, bounds))
    else:
        hole = None

    def cast(ray, x, y, *_):
        if hole is not None and ray is hole.ray_cast:
            return [0.0004, 0.0006], False
        return crossings(x, y)

    monkeypatch.setattr(voxelization, "_column_hits", cast)
    messages = []
    grid, _, _ = voxelization._drive(voxelization._voxelize_objects_iter(
        [obj], 0.001, 0, bounds, apply_modifiers=False, depsgraph=None,
        value_for_object=lambda _: 7, dtype=np.float32, background_value=0,
        accumulate=True, label="dose", messages=messages,
        prepared={"Solid": (shells, bounds)},
    ), None)
    return grid.item(), messages


def test_empty_even_grazing_recovery(monkeypatch):
    value, messages = _one_voxel(
        monkeypatch, lambda x, y: ([0.0005] if x == y == 0.0005 else [], False)
    )
    assert value == 0
    assert any("1 recovered" in msg for msg in messages)
    assert not any("remained ambiguous" in msg for msg in messages)


@pytest.mark.parametrize("cavity,expected", [(False, 7), (True, 0)])
def test_padded_ranges_count_each_shell_only_once(monkeypatch, cavity, expected):
    value, _ = _one_voxel(
        monkeypatch, lambda *_: ([0.0001, 0.00049925, 0.00050075, 0.0009], False), cavity
    )
    assert value == expected


def test_local_vascular_support_recruits_in_isolated_interior_voxel():
    cells = np.zeros((3, 3, 3))
    cells[1, 1, 1] = 1
    vascular = cells * 0.25
    state = dict(vascular=vascular, hypoxic_days=np.zeros_like(cells), necrotic=cells < 0)
    s = growth.GrowthSettings(diffusion=0, proliferation=0, angiogenesis=0.5, transport_mm=0)
    result = growth.simulate(cells, 1, s, state=state)
    assert result["vascular"][1, 1, 1] > 0.25


def test_necrosis_at_exact_time_and_integer_continuation():
    cells = np.ones((3, 3, 3))
    s = growth.GrowthSettings(spacing_mm=0.5, diffusion=0.2, proliferation=0, vascular_base=0,
                              angiogenesis=0, transport_mm=0, necrosis_days=2)
    state = dict(vascular=np.zeros_like(cells), hypoxic_days=np.zeros_like(cells, dtype=np.int32),
                 necrotic=cells < 0)
    one = growth.simulate(cells, 1, s, state=state)
    assert not one["necrotic"].any()
    two = growth.simulate(one["density"], 1, s, state=one)
    assert two["necrotic"].all()
    assert growth.simulate(cells, 2, s)["necrotic"].all()


def test_nondeterministic_paired_cohort_keeps_common_draws():
    truth, ds = _case()
    cases = [("case", truth, dict(first=(ds, 2, 1), second=(ds, 2, 1)))]
    a, b = response.paired_cohort(cases, seed=None, samples=4, followup=1, clonogens_mm3=10)["results"]
    assert a["burden_ratios"] == b["burden_ratios"]


def test_tangent_hole_detected_and_off_plane_reference_omitted():
    z = 0.0009  # not the centre of the referenced 1 mm slice
    outer = [(0, 0, z), (0.004, 0, z), (0.004, 0.004, z), (0, 0.004, z)]
    inner = [(0.002, 0.004, z), (0.003, 0.002, z), (0.002, 0.001, z), (0.001, 0.002, z)]
    assert rtstruct._has_nested_loops([outer, inner])
    assert not rtstruct._has_nested_loops([outer, outer])
    assert constants.ensure_pydicom_available()
    ds = rtstruct.build_rtstruct_dataset(
        [("Tangent", (255, 0, 0), "OAR", {z: [outer, inner]})],
        series_instance_uid=constants.generate_uid(), sop_instance_uid=constants.generate_uid(),
        bbox_min_z_m=0, vz_m=0.001,
        referenced_ct_series_instance_uid=constants.generate_uid(),
        referenced_ct_sop_class_uid=str(constants.pydicom.uid.CTImageStorage),
        referenced_ct_sop_instance_uids=[constants.generate_uid(), constants.generate_uid()],
    )
    for contour in ds.ROIContourSequence[0].ContourSequence:
        assert contour.ContourGeometricType == "CLOSEDPLANAR_XOR"
        assert "ContourImageSequence" not in contour


def test_pinch_loop_walk_is_non_crossing_for_shuffled_edges():
    import random

    # Two tangent diamonds share left and right pinch vertices, with
    # two disjoint C-like lobes bounded by four distinct paths.
    left, right = FakeVert(-2, 0), FakeVert(2, 0)
    paths = [[left, FakeVert(0, y), right] for y in (3, 1, -1, -3)]
    edges = [FakeEdge(a, b) for path in paths for a, b in zip(path, path[1:])]
    for seed in range(30):
        loops, dropped = rtstruct._walk_loops(random.Random(seed).sample(edges, len(edges)))
        assert dropped == 0
        assert sum(map(len, loops)) == len(edges)
        # Test the actual DICOM combination convention, not merely parity of all edges.
        xor = rtstruct._has_nested_loops(loops)
        for y, expected in ((2, True), (0, False), (-2, True)):
            hits = sum(rtstruct._point_in_loop(0, y, np.asarray(loop)[:, :2]) for loop in loops)
            assert bool(hits % 2 if xor else hits) == expected


def test_gibbs_even_band_does_not_retain_one_cutoff_frequency():
    x = np.arange(64)
    wave = 100 + 20 * np.cos(2 * np.pi * 19 * x / 64)
    source = np.broadcast_to(wave[:, None, None], (64, 64, 1)).astype(np.float32)
    out = artifacts.add_gibbs_ringing(source, strength=1, truncation=0.20)
    np.testing.assert_allclose(out, 100, atol=1e-4)


def test_maximum_positive_gradient_does_not_fold_uniform_mr():
    volume = np.full((129, 129, 1), 1000, dtype=np.float32)
    out = artifacts.add_mri_geometric_distortion(volume, gradient_strength=0.5, b0_strength=0)
    assert out.min() > 50
    assert out[64, 64, 0] > out[0, 0, 0]


def test_artifact_nan_parameters_and_thin_metal_slice(monkeypatch):
    volume = np.zeros((2, 300, 1), dtype=np.int16)
    with pytest.raises(ValueError, match="thickness"):
        artifacts.add_ring_artifacts(volume, thickness=float("nan"))
    with pytest.raises(ValueError, match="scale"):
        artifacts.add_poisson_noise(volume, scale=float("nan"))
    volume[0, 150, 0] = 3071
    seen = []
    resample = artifacts._area_resample

    def record(array, shape):
        seen.append(shape)
        return resample(array, shape)

    monkeypatch.setattr(artifacts, "_area_resample", record)
    out = artifacts.add_metal_artifacts(volume, num_streaks=4, rng=1)
    assert out.shape == volume.shape
    assert seen and all(shape == (2, 256) for shape in seen)


def test_viewer_region_overlap():
    area = SimpleNamespace(regions=[SimpleNamespace(type="TOOLS", width=50), SimpleNamespace(type="UI", width=200)])
    assert viewer.viewer_dimensions(area, SimpleNamespace(width=1000, height=600), True) == (50, 750, 600)
    assert viewer.viewer_dimensions(area, SimpleNamespace(width=750, height=600), False) == (0, 750, 600)


def test_viewer_honours_report_fields_path_and_empty_path_validation(tmp_path, monkeypatch):
    truth = tmp_path / "truth.npz"
    truth.touch()
    (tmp_path / "observations.npz").touch()
    fields = np.ones((2, 2, 2))
    np.savez(tmp_path / "fields.npz", frame_uid="1", end_density=fields, followup_density=fields)
    report = tmp_path / "renamed.json"
    report.write_text(json.dumps(dict(frame_uid="1", research_only=True, fields="fields.npz")))
    monkeypatch.setattr(tools.bpy, "path", SimpleNamespace(abspath=str), raising=False)
    monkeypatch.setattr(viewer, "load_case", lambda path: dict(density=fields, tissue=fields,
                                                            frame_uid="1", spacing_mm=1))
    monkeypatch.setattr(viewer, "read_preview", lambda folder, data: {})
    p = SimpleNamespace(bio_truth=str(truth), report_a=str(report), bio_dose="", view_plan="A")
    assert np.array_equal(viewer.load_volumes(p)["followup_density"], fields)
    p.report_a = ""
    with pytest.raises(ValueError, match="Plan A report"):
        viewer.load_volumes(p)


def test_ct_overlay_max_changes_render():
    data = dict(TISSUE=np.zeros((2, 2, 2)), CT=np.full((2, 2, 2), 500))
    p = SimpleNamespace(view_base="TISSUE", view_level=0, view_width=100,
                        view_layer="CT", view_pet=False, view_contours=False,
                        view_opacity=1, view_max=1000)
    first = viewer.view_slice(data, p, (0, 0, 0), 0, dict(CT=500))
    p.view_max = 2000
    second = viewer.view_slice(data, p, (0, 0, 0), 0, dict(CT=500))
    assert np.all(first > second)


def test_viewer_load_cleanup_releases_handler_and_owner(monkeypatch):
    calls = []
    monkeypatch.setattr(viewer, "HANDLE", object())
    monkeypatch.setattr(viewer, "ACTIVE_VIEW", SimpleNamespace(release=lambda: calls.append("owner")))
    monkeypatch.setattr(viewer.bpy.types, "SpaceView3D",
                        SimpleNamespace(draw_handler_remove=lambda *args: calls.append("draw")), raising=False)
    viewer._load_pre(None)
    assert calls == ["draw", "owner"]
    assert viewer.HANDLE is viewer.ACTIVE_VIEW is None
    viewer.close_view()


def test_sidebar_focus_visits_all_workspace_windows(monkeypatch):
    regions = [SimpleNamespace(type="UI", active_panel_category="Other") for _ in range(2)]
    windows = [
        SimpleNamespace(workspace=SimpleNamespace(name="Layout" if index == 0 else "DICOMator"),
                        screen=SimpleNamespace(areas=[SimpleNamespace(type="VIEW_3D", regions=[r],
                                                                      tag_redraw=lambda: None)]))
        for index, r in enumerate(regions)
    ]
    monkeypatch.setattr(studio.bpy, "context", SimpleNamespace(window_manager=SimpleNamespace(windows=windows)),
                        raising=False)
    studio.focus_sidebar()
    assert [r.active_panel_category for r in regions] == ["Other", "DICOMator"]


def test_mr_drr_only_never_creates_signal_grid(monkeypatch):
    calls = []

    def write(phase, volume, origin, start, end):
        calls.append((volume, origin, start, end))
        yield end

    monkeypatch.setattr(operators, "_write_drr_iter", write)
    phase = SimpleNamespace(config=dict(dicom_modality="MR", export_image_series=False, export_drr=True))
    assert list(operators._export_images_iter(phase, 0, 1)) == [1]
    assert calls == [(None, None, 0, 1)]


def test_single_frame_phase_and_patient_metadata(tmp_path):
    result = dc.export_projection_to_dicom(
        np.array([[0.8, 65535.0]]), str(tmp_path), patient_sex=" f ",
        patient_position="hfs", temporal_position_index=2, number_of_temporal_positions=3,
    )
    assert "success" in result, result
    ds = constants.pydicom.dcmread(next(tmp_path.glob("*.dcm")))
    assert ds.TemporalPositionIdentifier == 2
    assert "TemporalPositionIndex" not in ds
    assert ds.AcquisitionNumber == 2
    assert ds.PatientSex == "F" and ds.PatientPosition == "HFS"
    np.testing.assert_array_equal(ds.pixel_array, [[1, 65535]])
    with pytest.raises(ValueError, match="PatientSex"):
        common.resolve_study_details(None, dict(patient_sex="INVALID"))
    with pytest.raises(ValueError, match="PatientPosition"):
        common.resolve_study_details(None, dict(patient_position="HFS\\HFP"))
    for index in (0, -1, 1.5, 4):
        assert "error" in dc.export_projection_to_dicom(
            np.ones((2, 2)), str(tmp_path), temporal_position_index=index, number_of_temporal_positions=3,
        )


@pytest.mark.parametrize("rotation", [np.diag([1, 1, 0]), np.array([[1, .25, 0], [0, 1, 0], [0, 0, 1]])])
def test_bad_drr_camera_geometry_rejected(rotation):
    camera = SimpleNamespace(type="CAMERA", data=SimpleNamespace(type="ORTHO"),
                             matrix_world=SimpleNamespace(to_3x3=lambda: rotation))
    assert drr.drr_camera_error(camera)


def test_pet_slice_count_prevalidated(tmp_path):
    result = dc.export_voxel_grid_to_dicom(np.ones((1, 1, 65536)), 0.001,
                                           str(tmp_path), Vector(), dicom_modality="PT")
    assert "65535" in result["error"]
    assert not list(tmp_path.glob("*.dcm"))


def test_rtdose_save_failure_leaves_no_orphan(tmp_path, monkeypatch):
    assert constants.ensure_pydicom_available()
    save = constants.FileDataset.save_as

    def fail(ds, *args, **kwargs):
        if getattr(ds, "Modality", None) == "RTDOSE":
            raise OSError("simulated write failure")
        return save(ds, *args, **kwargs)

    monkeypatch.setattr(constants.FileDataset, "save_as", fail)
    (tmp_path / "RTPlan.dcm").write_bytes(b"previous plan")
    result = dose.export_rtdose_to_dicom(np.ones((2, 2, 2)), 0.001, Vector(), str(tmp_path))
    assert "simulated write failure" in result["error"]
    assert (tmp_path / "RTPlan.dcm").read_bytes() == b"previous plan"
    assert not (tmp_path / "RTDose.dcm").exists()
    assert not list(tmp_path.glob(".dicomator-dose-*"))


def test_research_cancel_closes_generator_when_timer_cleanup_fails():
    events = []
    def generator():
        try:
            yield 0
        finally:
            events.append("closed")
    def fail(timer):
        raise RuntimeError("removed")
    job = tools._ResearchJob()
    job._job = generator()
    next(job._job)
    job._timer = object()
    job._progress_started = True
    job.report = lambda *_: None
    context = SimpleNamespace(window_manager=SimpleNamespace(
        event_timer_remove=fail, progress_end=lambda: events.append("progress")))
    job.cancel(context)
    assert events == ["closed", "progress"]
    assert job._timer is job._job is None


def test_memory_estimator_gibbs_and_invalid_detector():
    kwargs = dict(export_image_series=True, export_drr=False, export_rtdose=False,
                  artifacts_enabled=False, gibbs_enabled=True)
    assert constants.estimate_peak_memory_bytes(100, **kwargs) >= 6100
    kwargs["export_drr"] = True
    with pytest.raises(ValueError, match="Detector"):
        constants.estimate_peak_memory_bytes(100, detector_size=(0, 20), **kwargs)


def test_contour_data_uses_finite_length_limited_ds():
    assert constants.ensure_pydicom_available()
    z = 0.001
    loop = [(123456789.123456, 0, z), (123456789.123456, 0.01, z), (0, 0.01, z)]
    kw = dict(series_instance_uid=constants.generate_uid(), sop_instance_uid=constants.generate_uid())
    result = rtstruct.build_rtstruct_dataset([("Large", (1, 2, 3), "OAR", {z: [loop]})], **kw)
    contour = result.ROIContourSequence[0].ContourSequence[0]
    assert all(len(str(value)) <= 16 for value in contour.ContourData)
    bad = [(float("nan"), 0, z), *loop[1:]]
    with pytest.raises(ValueError, match="finite"):
        rtstruct.build_rtstruct_dataset([("Invalid", (1, 2, 3), "OAR", {z: [bad]})], **kw)


def test_rtdose_publish_failure_rolls_back_existing_pair(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    paths = [stage / name for name in ("RTPlan.dcm", "RTDose.dcm")]
    for path in paths:
        path.write_bytes(b"new")
        (tmp_path / path.name).write_bytes(b"old")
    replace = dose.os.replace

    def fail(source, target):
        if Path(source) == paths[1]:
            raise OSError("failed publication")
        return replace(source, target)

    monkeypatch.setattr(dose.os, "replace", fail)
    with pytest.raises(OSError, match="failed publication"):
        dose._publish_dose_pair(paths, str(tmp_path))
    assert all((tmp_path / path.name).read_bytes() == b"old" for path in paths)


def test_research_timer_creation_failure_ends_progress(monkeypatch):
    events = []
    monkeypatch.setattr(tools.bpy, "app", SimpleNamespace(background=False), raising=False)
    job = tools._ResearchJob()
    job.run = lambda ctx: (v for v in [])
    job.report = lambda *args: None

    def fail(*args, **kwargs):
        raise RuntimeError("timer failed")

    ctx = SimpleNamespace(window=object(), window_manager=SimpleNamespace(
        progress_begin=lambda *a: events.append("start"),
        event_timer_add=fail, progress_end=lambda: events.append("end"),
    ))
    assert job.execute(ctx) == {"CANCELLED"}
    assert events == ["start", "end"]
    assert job._job is None and not job.running
