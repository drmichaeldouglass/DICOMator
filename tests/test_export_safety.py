"""Tests for atomic export-directory handling and memory preflight."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime

import numpy as np
import pytest

from conftest import REPO_ROOT, load_module

constants = load_module("constants")
operators = load_module("operators")
panels = load_module("panels")


def _props(**overrides) -> SimpleNamespace:
    """Return a property stand-in with every export/artifact flag defined."""

    values = {
        "export_image_series": True,
        "export_drr": False,
        "export_rtdose": False,
        "lateral_resolution_mm": 2.0,
        "axial_resolution_mm": 2.0,
    }
    values.update({flag: False for flag in constants.ARTIFACT_FLAGS})
    values.update(overrides)
    return SimpleNamespace(**values)


def test_atomic_output_commit_replaces_empty_destination(tmp_path):
    final = tmp_path / "export"
    final.mkdir()
    final_path, staging = operators._prepare_atomic_output_directory(str(final))
    staged_file = Path(staging) / "CT_Slice_0001.dcm"
    staged_file.write_bytes(b"complete")

    operators._finalize_atomic_output_directory(staging, final_path, commit=True)

    assert (final / "CT_Slice_0001.dcm").read_bytes() == b"complete"
    assert not Path(staging).exists()


def test_atomic_output_cancel_removes_partial_staging(tmp_path):
    final = tmp_path / "export"
    final_path, staging = operators._prepare_atomic_output_directory(str(final))
    Path(staging, "partial.dcm").write_bytes(b"partial")

    operators._finalize_atomic_output_directory(staging, final_path, commit=False)

    assert not Path(staging).exists()
    assert not final.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_export_folder_gets_ordinary_folder_permissions(tmp_path):
    """The staging folder becomes the export folder, so it must not be private."""

    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    final_path, staging = operators._prepare_atomic_output_directory(str(tmp_path / "export"))
    operators._finalize_atomic_output_directory(staging, final_path, commit=True)

    assert stat.S_IMODE(os.stat(final_path).st_mode) == stat.S_IMODE(ordinary.stat().st_mode)


def test_mr_signal_is_never_negative():
    """A custom CT value left on a mesh must not become negative MR signal."""

    assert operators._mr_signal_for_object(SimpleNamespace(dicomator_hu=-700.0)) == 0.0
    assert operators._mr_signal_for_object(SimpleNamespace(dicomator_hu=210.0)) == 210.0
    assert operators._mr_signal_for_object(SimpleNamespace()) == 0.0


def test_atomic_output_rejects_nonempty_destination(tmp_path):
    final = tmp_path / "export"
    final.mkdir()
    (final / "old-study.dcm").write_bytes(b"old")

    with pytest.raises(ValueError, match="not empty"):
        operators._prepare_atomic_output_directory(str(final))

    assert (final / "old-study.dcm").read_bytes() == b"old"


def _estimate(**kwargs):
    defaults = dict(
        export_image_series=False,
        export_drr=False,
        export_rtdose=False,
        artifacts_enabled=False,
        gibbs_enabled=False,
    )
    defaults.update(kwargs)
    return constants.estimate_peak_memory_bytes(100_000_000, **defaults)


def test_memory_estimate_accounts_for_rtdose_temporaries():
    assert _estimate(export_rtdose=True) == 100_000_000 * 24


@pytest.mark.parametrize(
    ("kwargs", "measured_bytes_per_voxel"),
    [
        # Measured with tracemalloc around each pipeline stage; the estimate
        # has to stay at or above the real high-water mark, because the export
        # operator refuses a grid on the strength of it.
        (dict(export_image_series=True), 2),
        (dict(export_image_series=True, export_drr=True), 10),
        (dict(export_image_series=True, artifacts_enabled=True), 38),
        (dict(export_image_series=True, artifacts_enabled=True, gibbs_enabled=True), 58),
        (dict(export_rtdose=True), 24),
    ],
)
def test_memory_estimate_covers_the_measured_peak(kwargs, measured_bytes_per_voxel):
    assert _estimate(**kwargs) >= 100_000_000 * measured_bytes_per_voxel


def test_property_snapshot_is_independent_of_later_edits():
    props = SimpleNamespace(patient_name="Before", artifact_seed=7)
    snapshot = operators._snapshot_properties(props)
    props.patient_name = "After"
    props.artifact_seed = 8
    assert snapshot.patient_name == "Before"
    assert snapshot.artifact_seed == 7


@pytest.mark.parametrize("cancel", [False, True])
def test_bounds_sweep_restores_animation_subframe(monkeypatch, cancel):
    class Scene:
        frame_current = 7
        frame_subframe = 0.375

        def frame_set(self, frame, subframe=0.0):
            self.frame_current = frame
            self.frame_subframe = subframe

    scene = Scene()
    context = SimpleNamespace(scene=scene, evaluated_depsgraph_get=lambda: None)
    monkeypatch.setattr(operators, "_mesh_bounds_for_objects", lambda *a, **k: (0, 1, 0, 1, 0, 1))
    job = operators._bounds_across_frames_iter(context, [], [1, 2], apply_modifiers=False)
    if cancel:
        next(job)
        job.close()
    else:
        list(job)
    assert scene.frame_current == 7
    assert scene.frame_subframe == 0.375


# ---------------------------------------------------------------------------
# Grid guardrails
# ---------------------------------------------------------------------------


def test_grid_within_every_limit_is_allowed():
    assert not constants.grid_limits_exceeded(100, 100, 100, 1024)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_grid_limits_catch_each_oversized_dimension(axis):
    dimensions = [10, 10, 10]
    dimensions[axis] = constants.MAX_GRID_DIMENSION + 1
    assert constants.grid_limits_exceeded(*dimensions, 0)


def test_grid_limits_catch_total_voxel_count():
    side = 1000  # 1e9 voxels, but no single dimension is oversized
    assert side <= constants.MAX_GRID_DIMENSION
    assert constants.grid_limits_exceeded(side, side, side, 0)


def test_grid_limits_catch_memory_only_overruns():
    """The case the export button used to miss.

    440^3 stays under both the per-dimension and total voxel caps, yet with
    artifacts enabled the estimated peak allocation passes 2 GiB, so the
    operator aborts. The UI must reach the same verdict.
    """

    side = 440
    total_voxels = side**3
    assert side <= constants.MAX_GRID_DIMENSION
    assert total_voxels <= constants.MAX_TOTAL_VOXELS

    props = _props(enable_noise=True, noise_std_dev_hu=20.0)
    memory_bytes = constants.estimate_peak_memory_bytes_for_props(total_voxels, props)
    assert memory_bytes > constants.MAX_ESTIMATED_MEMORY_BYTES
    assert constants.grid_limits_exceeded(side, side, side, memory_bytes)

    # Without artifacts the same grid fits, so the limit is genuinely the
    # memory estimate rather than the voxel count.
    lean_bytes = constants.estimate_peak_memory_bytes_for_props(total_voxels, _props())
    assert not constants.grid_limits_exceeded(side, side, side, lean_bytes)


def test_memory_estimate_from_props_matches_explicit_arguments():
    props = _props(export_drr=True, enable_gibbs_ringing=True, imaging_modality="MRI_T1")
    assert constants.estimate_peak_memory_bytes_for_props(1000, props) == (
        constants.estimate_peak_memory_bytes(
            1000,
            export_image_series=True,
            export_drr=True,
            export_rtdose=False,
            artifacts_enabled=True,
            gibbs_enabled=True,
        )
    )


def test_artifact_flags_cover_every_enable_toggle():
    """A new artifact toggle must reach the shared list, not just the UI."""

    source = (REPO_ROOT / "properties.py").read_text()
    declared = {
        line.split(":")[0].strip()
        for line in source.splitlines()
        if line.strip().startswith("enable_")
    }
    assert declared, "expected enable_* properties in properties.py"
    assert declared == set(constants.ARTIFACT_FLAGS)


@pytest.mark.parametrize(
    "dimensions_m",
    [(0.2, 0.3, 0.4), (0.05, 0.05, 0.05), (1.0, 0.75, 0.5), (0.123, 0.456, 0.789)],
)
def test_panel_estimate_matches_the_operator_grid(dimensions_m):
    """The panel's preview must predict the grid the export actually builds.

    Both apply one voxel of padding on every side; if they drift the UI will
    green-light a selection the operator then rejects (or vice versa).
    """

    props = _props(lateral_resolution_mm=1.3, axial_resolution_mm=2.7)
    voxel_size_m = (0.0013, 0.0013, 0.0027)

    est_width, est_height, est_depth, total_voxels = panels._grid_estimate(
        dimensions_m, props
    )
    assert total_voxels == est_width * est_height * est_depth

    width, height, depth = dimensions_m
    bounds = (0.0, width, 0.0, height, 0.0, depth)
    padded = operators._pad_bounds(bounds, voxel_size_m, 1)
    assert operators._estimate_grid_dimensions(padded, voxel_size_m) == (
        est_width,
        est_height,
        est_depth,
    )


def test_mr_drr_attenuation_comes_from_ct_presets():
    bone = SimpleNamespace(name="Bone", dicomator_material="CORTICAL_BONE", dicomator_hu=10.0)
    custom = SimpleNamespace(name="Custom", dicomator_material="CUSTOM", dicomator_hu=180.0)
    # The MR intensity (10) is ignored in favour of the preset's CT number.
    assert operators._drr_ct_number_for_object(bone) == constants.MATERIAL_INTENSITIES["CORTICAL_BONE"]["CT"]
    assert operators._drr_ct_number_for_object(custom) is None
    assert operators._drr_hu_for_mr_export(custom) == 0.0


@pytest.mark.parametrize("mode, export_4d, expected_subframe, use_priority", [
    ("BASIC", True, 0.375, False),
    ("INTERMEDIATE", False, 0.375, True),
    ("ADVANCED", True, 0.0, True),
])
def test_export_job_samples_current_subframe_and_mode_priority(
    tmp_path, monkeypatch, mode, export_4d, expected_subframe, use_priority,
):
    assert constants.ensure_pydicom_available()
    class Scene:
        frame_current = 7
        frame_subframe = 0.375

        def frame_set(self, frame, subframe=0.0):
            self.frame_current = frame
            self.frame_subframe = subframe

    scene = Scene()
    context = SimpleNamespace(scene=scene, evaluated_depsgraph_get=lambda: None)
    props = _props(ui_mode=mode, export_4d=export_4d, series_description="Test",
                   patient_name="Test", patient_id="1", patient_sex="O", patient_position="HFS")
    sampled = []
    priorities = []

    def non_manifold(*args, **kwargs):
        yield 1, 1
        return []

    def prepare(*args, **kwargs):
        sampled.append(scene.frame_subframe)
        yield 1, 1
        return {"Cube": (None, (0, 0.002, 0, 0.002, 0, 0.002))}

    def voxelize(*args, **kwargs):
        sampled.append(scene.frame_subframe)
        priorities.append(kwargs.get("use_object_priority", True))
        yield 1, 1
        return np.zeros((3, 3, 3), dtype=np.int16), operators.Vector((0, 0, 0)), (3, 3, 3)

    monkeypatch.setattr(operators, "_non_manifold_names_iter", non_manifold)
    monkeypatch.setattr(operators, "prepare_object_geometry_iter", prepare)
    monkeypatch.setattr(operators, "voxelize_objects_to_hu_iter", voxelize)
    config = dict(props=props, frames=[7], subframe=expected_subframe,
                  voxel_size_m=(0.002,) * 3, lateral_mm=2, axial_mm=2,
                  apply_modifiers=False, output_dir=str(tmp_path), final_output_dir=str(tmp_path),
                  dicom_modality="CT", modality_key="CT", export_image_series=True,
                  export_drr=False, export_rtdose=False, export_rtstruct=False,
                  ct_objects=[object()], dose_objects=[], struct_objects=[],
                  export_objects=[object()], study_datetime=datetime(2026, 1, 1))
    operator = SimpleNamespace(report=lambda *args: None)
    list(operators.DICOMATOR_OT_export_dicom._export_job(operator, context, config))
    assert sampled == [expected_subframe, expected_subframe]
    assert priorities == [use_priority]
    assert (scene.frame_current, scene.frame_subframe) == (7, 0.375)


@pytest.mark.parametrize("failure", ["timer", "job"])
def test_finish_releases_every_resource_even_when_cleanup_raises(tmp_path, failure):
    final_path, staging = operators._prepare_atomic_output_directory(str(tmp_path / "export"))
    Path(staging, "partial.dcm").write_bytes(b"partial")
    cleaned = []

    def remove_timer(timer):
        cleaned.append("timer")
        if failure == "timer":
            raise RuntimeError("timer already removed")

    def job():
        try:
            yield 0.0
        finally:
            cleaned.append("job")
            if failure == "job":
                raise RuntimeError("frame restore failed")

    operator = operators.DICOMATOR_OT_export_dicom()
    operator._timer = object()
    operator._job = job()
    next(operator._job)
    operator._staging_dir = staging
    operator._final_output_dir = final_path
    operators.DICOMATOR_OT_export_dicom._running = True
    context = SimpleNamespace(
        window_manager=SimpleNamespace(event_timer_remove=remove_timer,
                                       progress_end=lambda: cleaned.append("progress")),
        workspace=SimpleNamespace(status_text_set=lambda value: cleaned.append("status")),
    )
    error = operator._finish(context, commit=True)
    assert error
    assert cleaned == ["timer", "job", "status", "progress"]
    assert operator._job is operator._timer is operator._staging_dir is None
    assert not operators.DICOMATOR_OT_export_dicom._running
    assert not Path(staging).exists()
    assert not Path(final_path).exists()


@pytest.mark.parametrize("mode, expected_subframe", [("BASIC", 0.375), ("ADVANCED", 0.0)])
def test_execute_snapshots_subframe_and_cleans_up_failed_start(tmp_path, monkeypatch, mode, expected_subframe):
    props = _props(ui_mode=mode, export_4d=True, use_timeline_range=False,
                   frame_start=7, frame_end=7, frame_step=1,
                   export_directory=str(tmp_path / "export"))
    captured = []
    reports = []

    def export_job(self, context, config):
        captured.append(config)
        return (value for value in ())

    def fail_timer(*args, **kwargs):
        raise RuntimeError("window closed")

    def fail_progress_end():
        raise RuntimeError("progress unavailable")

    monkeypatch.setattr(operators, "resolve_output_directory", lambda path: path)
    monkeypatch.setattr(operators.DICOMATOR_OT_export_dicom, "_export_job", export_job)
    mesh = SimpleNamespace(type="MESH", name="Cube", dicomator_object_type="CT")
    context = SimpleNamespace(
        scene=SimpleNamespace(dicomator_props=props, frame_current=7, frame_subframe=0.375),
        selected_objects=[mesh], active_object=mesh, window=object(),
        window_manager=SimpleNamespace(progress_begin=lambda *args: None,
                                       event_timer_add=fail_timer, progress_end=fail_progress_end),
        workspace=SimpleNamespace(status_text_set=lambda value: None),
    )
    operator = operators.DICOMATOR_OT_export_dicom()
    operator.report = lambda level, message: reports.append(message)
    assert operator.execute(context) == {'CANCELLED'}
    assert captured[0]['subframe'] == expected_subframe
    assert not Path(captured[0]['output_dir']).exists()
    assert operator._job is operator._staging_dir is None
    assert not operators.DICOMATOR_OT_export_dicom._running
    assert "window closed" in reports[-1]
    assert "progress unavailable" in reports[-1]


@pytest.mark.parametrize("modality, flag", [
    ("CT", "enable_bias_field"),
    ("CT", "enable_gibbs_ringing"),
    ("CT", "enable_geometric_distortion"),
    ("MRI_T1", "enable_poisson_noise"),
    ("MRI_T1", "enable_metal_artifacts"),
    ("MRI_T2", "enable_partial_volume"),
])
def test_artifacts_of_the_other_modality_do_not_inflate_the_estimate(modality, flag):
    """A stored MR-only toggle never runs on a CT export (and vice versa), so it
    must not push a valid grid over the memory guardrail."""

    props = _props(imaging_modality=modality, poisson_scale=150.0, **{flag: True})
    assert constants.active_artifact_flags(props) == frozenset()
    assert operators._configured_artifact_stages(props) == []
    lean = constants.estimate_peak_memory_bytes_for_props(1000, _props(imaging_modality=modality))
    assert constants.estimate_peak_memory_bytes_for_props(1000, props) == lean


def test_zero_amount_noise_is_not_counted():
    props = _props(enable_noise=True, noise_std_dev_hu=0.0, enable_poisson_noise=True, poisson_scale=0.0)
    assert constants.active_artifact_flags(props) == frozenset()


def test_artifacts_do_not_count_without_an_image_series():
    """Artifacts are applied to the image series only, never to the DRR."""

    props = _props(export_image_series=False, export_drr=True, enable_noise=True, noise_std_dev_hu=20.0)
    drr_only = _props(export_image_series=False, export_drr=True)
    assert constants.estimate_peak_memory_bytes_for_props(1000, props) == (
        constants.estimate_peak_memory_bytes_for_props(1000, drr_only)
    )


@pytest.mark.parametrize("modality, expected_per_voxel", [("CT", 45), ("MRI_T1", 61)])
def test_artifact_estimate_covers_the_measured_chain_peak(modality, expected_per_voxel):
    """Measured with tracemalloc on 200^3 grids: the full CT chain peaks at
    44.1 B/voxel and the full MR chain (with Gibbs) at 60.0 B/voxel, because
    the chain holds the grid and the previous stage's output while a stage
    runs. The guardrail must not sit below those figures."""

    flags = {flag: True for flag in constants.ARTIFACT_FLAGS}
    props = _props(imaging_modality=modality, noise_std_dev_hu=20.0, poisson_scale=150.0, **flags)
    assert constants.estimate_peak_memory_bytes_for_props(1000, props) == 1000 * expected_per_voxel


def test_output_directory_expands_the_home_folder(monkeypatch, tmp_path):
    """A typed "~/DICOM" is the home folder, not a directory named "~"."""

    from types import SimpleNamespace as _NS

    utils = load_module("utils")
    monkeypatch.setattr(utils, "bpy", _NS(path=_NS(abspath=lambda value: value)))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert utils.resolve_output_directory("~/DICOM") == str(tmp_path / "DICOM")


def test_relative_export_path_of_an_unsaved_file_uses_the_home_folder(monkeypatch, tmp_path):
    """An unsaved .blend has no folder for '//' to be relative to.

    Blender would fall back to the working directory, which is '/' for an app
    started from the macOS Finder, so the default export folder was unwritable
    on a brand-new scene.
    """

    from types import SimpleNamespace as _NS

    utils = load_module("utils")
    monkeypatch.setattr(
        utils, "bpy", _NS(data=_NS(filepath=""), path=_NS(abspath=lambda value: value))
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    assert utils.resolve_output_directory("//DICOM_Export") == str(tmp_path / "DICOM_Export")


def test_relative_export_path_of_a_saved_file_stays_beside_the_blend(monkeypatch, tmp_path):
    from types import SimpleNamespace as _NS

    utils = load_module("utils")
    blend_dir = tmp_path / "project"
    monkeypatch.setattr(
        utils,
        "bpy",
        _NS(
            data=_NS(filepath=str(blend_dir / "phantom.blend")),
            path=_NS(abspath=lambda value: str(blend_dir / value[2:])),
        ),
    )
    assert utils.resolve_output_directory("//DICOM_Export") == str(blend_dir / "DICOM_Export")


def test_drr_memory_accounts_for_detector_and_sample_blocks():
    scene = SimpleNamespace(render=SimpleNamespace(
        resolution_x=1920, resolution_y=1080, resolution_percentage=100,
    ))
    props = _props(ui_mode="ADVANCED", export_image_series=False, export_drr=True)
    estimate = operators.estimate_export_memory
    assert estimate(32**3, props, scene) >= 46_761_965
    scene.render.resolution_x, scene.render.resolution_y = 4096, 4
    assert estimate(32 * 32 * 520, props, scene) >= 68_700_014
    scene.render.resolution_x = scene.render.resolution_y = 16384
    assert constants.grid_limits_exceeded(32, 32, 32, estimate(32**3, props, scene))
    props.drr_resolution_scale = 0.1
    assert not constants.grid_limits_exceeded(32, 32, 32, estimate(32**3, props, scene))


def test_all_empty_animation_has_no_grid_and_restores_time(monkeypatch):
    scene = SimpleNamespace(frame_current=10, frame_subframe=0.5)

    def set_time(frame, subframe):
        scene.frame_current, scene.frame_subframe = frame, subframe

    scene.frame_set = set_time
    context = SimpleNamespace(scene=scene, evaluated_depsgraph_get=lambda: None)
    monkeypatch.setattr(operators, "_mesh_bounds_for_objects", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="any requested frame"):
        list(operators._bounds_across_frames_iter(context, [], [1, 2], apply_modifiers=True))
    assert (scene.frame_current, scene.frame_subframe) == (10, 0.5)


def test_custom_intensity_and_scene_presets():
    mesh = SimpleNamespace(dicomator_material="CORTICAL_BONE", dicomator_hu=-75)
    assert operators._image_intensity(mesh, "CT") == 1100
    assert operators._image_intensity(mesh, "MRI_T1") == 10
    assert operators._image_intensity(mesh, "MRI_T2") == 8
    mesh.dicomator_material = "CUSTOM"
    assert operators._image_intensity(mesh, "CT") == -75
    assert operators._image_intensity(mesh, "MRI_T1") == 0
