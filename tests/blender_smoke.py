"""Exercise DICOMator registration and a small export in real Blender."""
from __future__ import annotations

import os
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
import pydicom
from mathutils import Vector

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT.parent))

import DICOMator  # noqa: E402
from DICOMator import constants  # noqa: E402
from DICOMator.operators import DICOMATOR_OT_export_dicom  # noqa: E402


def _assert_registration_cycle() -> None:
    """Verify registration is fully reversible within one Blender session."""

    DICOMator.register()
    try:
        assert hasattr(bpy.types.Scene, "dicomator_props")
        assert hasattr(bpy.types.Object, "dicomator_object_type")
        assert hasattr(bpy.types.Object, "dicomator_priority")
    finally:
        DICOMator.unregister()

    assert not hasattr(bpy.types.Scene, "dicomator_props")
    assert not hasattr(bpy.types.Object, "dicomator_object_type")


def _assert_failed_registration_rolls_back() -> None:
    """Force a late registration failure and verify that nothing leaks."""

    original_classes = DICOMator.classes
    DICOMator.classes = original_classes + (original_classes[0],)
    try:
        try:
            DICOMator.register()
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("duplicate class registration unexpectedly succeeded")
    finally:
        DICOMator.classes = original_classes

    assert not hasattr(bpy.types.Scene, "dicomator_props")
    assert not hasattr(bpy.types.Object, "dicomator_object_type")
    assert all(not getattr(cls, "is_registered", False) for cls in original_classes)


def _assert_cube_ct_export() -> None:
    """Voxelize a Blender cube, export CT slices, and read them back."""

    DICOMator.register()
    try:
        bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0.0, 0.0, 0.0))
        cube = bpy.context.active_object
        cube.name = "DICOMator Smoke Cube"
        cube.dicomator_hu = 250.0

        voxel_size = (0.01, 0.01, 0.01)
        volume, bbox_min, dimensions = DICOMator.voxelize_objects_to_hu(
            [cube],
            voxel_size=voxel_size,
            padding=1,
        )
        # Blender stores mesh coordinates as float32, so a nominal 100 mm
        # cube can land one representable value above 100 mm and require one
        # extra voxel after the ceiling operation. The grid must still be
        # cubic and include the two requested padding voxels.
        assert len(set(dimensions)) == 1, dimensions
        assert 12 <= dimensions[0] <= 13, dimensions
        assert volume.shape == dimensions
        assert int(volume.max()) == 250
        assert int(volume.min()) == constants.AIR_DENSITY

        # Both surfaces lie outside this crop. It must still be entirely
        # inside the cube when the real BVH is used.
        cropped, _, _ = DICOMator.voxelize_objects_to_hu(
            [cube], voxel_size=voxel_size, padding=0,
            bbox_override=(-0.01, 0.01, -0.01, 0.01, -0.01, 0.01),
        )
        assert np.all(cropped == 250), cropped

        with tempfile.TemporaryDirectory(prefix="dicomator-blender-smoke-") as output_dir:
            result = DICOMator.export_voxel_grid_to_dicom(
                volume,
                voxel_size,
                output_dir,
                bbox_min,
                direct_hu=True,
            )
            assert "error" not in result, result

            slices = sorted(Path(output_dir).glob("*.dcm"))
            assert len(slices) == dimensions[2]
            first = pydicom.dcmread(slices[0])
            assert first.Modality == "CT"
            assert (first.Rows, first.Columns) == dimensions[:2]
            assert first.pixel_array.shape == dimensions[:2]
    finally:
        DICOMator.unregister()


def _assert_thin_wall_voxelization() -> None:
    """A sub-voxel wall of a watertight C-section must not invert the cavity."""
    profile = [
        (0, 0), (0.01, 0), (0.01, 0.000005), (0.002, 0.000005),
        (0.002, 0.004), (0.01, 0.004), (0.01, 0.008), (0, 0.008),
    ]
    count = len(profile)
    vertices = [(x, y, z) for y in (0.0, 0.01) for x, z in profile]
    faces = [tuple(range(count)), tuple(reversed(range(count, 2 * count)))]
    for index in range(count):
        following = (index + 1) % count
        faces.append((following, index, index + count, following + count))
    mesh = bpy.data.meshes.new("Thin wall")
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new("Thin wall", mesh)
    bpy.context.collection.objects.link(obj)
    volume, _, _ = DICOMator.voxelize_objects_to_hu(
        [obj], voxel_size=0.001, padding=0,
        bbox_override=(0.005, 0.006, 0.005, 0.006, 0.0, 0.008),
    )
    np.testing.assert_array_equal(
        volume[0, 0], [constants.AIR_DENSITY] * 4 + [constants.DEFAULT_DENSITY] * 4,
    )


def _assert_split_seam_rtstruct_export() -> None:
    """A closed cube with vertices split per face still has a square contour."""
    bpy.ops.mesh.primitive_cube_add(size=0.1)
    cube = bpy.context.active_object.data
    vertices, faces = [], []
    for face in cube.polygons:
        faces.append(tuple(range(len(vertices), len(vertices) + len(face.vertices))))
        vertices.extend(tuple(cube.vertices[i].co) for i in face.vertices)
    mesh = bpy.data.meshes.new("Cube with seams")
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new("Cube with seams", mesh)
    bpy.context.collection.objects.link(obj)
    with tempfile.TemporaryDirectory() as output_dir:
        result = DICOMator.export_rtstruct_to_dicom(
            [obj], Vector((0, 0, -0.0005)), 0.001, 1, output_dir,
            bpy.context.evaluated_depsgraph_get(),
        )
        assert "success" in result and not result["warnings"], result
        ds = pydicom.dcmread(Path(output_dir) / "RTStruct.dcm")
        contours = ds.ROIContourSequence[0].ContourSequence
        assert len(contours) == 1
        points = np.asarray(contours[0].ContourData, dtype=float).reshape(-1, 3)
        assert set(map(tuple, points)) == {(x, y, 0.0) for x in (-50, 50) for y in (-50, 50)}
        assert len(mesh.vertices) == 24


def _assert_hollow_rtstruct_export() -> None:
    """Check that real mesh bisection preserves a torus's inner boundary."""
    DICOMator.register()
    try:
        bpy.ops.mesh.primitive_torus_add(major_radius=0.05, minor_radius=0.01)
        torus = bpy.context.active_object
        with tempfile.TemporaryDirectory(prefix="dicomator-torus-smoke-") as output_dir:
            result = DICOMator.export_rtstruct_to_dicom(
                [torus], Vector((0.0, 0.0, 0.0005)), (0.001, 0.001, 0.001),
                1, output_dir, bpy.context.evaluated_depsgraph_get(),
            )
            assert "error" not in result, result
            ds = pydicom.dcmread(Path(output_dir) / "RTStruct.dcm")
            contours = ds.ROIContourSequence[0].ContourSequence
            assert len(contours) == 2, len(contours)
            assert {c.ContourGeometricType for c in contours} == {"CLOSEDPLANAR_XOR"}
    finally:
        DICOMator.unregister()


def _assert_buried_lobe_is_not_a_hole() -> None:
    """A part overlapping a bigger part of the same mesh must not cut a hole."""
    DICOMator.register()
    try:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=(0.0, 0.0, 0.0))
        body = bpy.context.active_object
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.02, location=(0.035, 0.0, 0.0))
        lobe = bpy.context.active_object
        body.select_set(True)
        lobe.select_set(True)
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.join()
        bpy.context.view_layer.update()
        # At z = 18 mm the lobe's cut lies wholly inside the body's cut, yet
        # the lobe pokes out of the body elsewhere, so it is solid, not a hole.
        with tempfile.TemporaryDirectory(prefix="dicomator-lobe-smoke-") as output_dir:
            result = DICOMator.export_rtstruct_to_dicom(
                [body], Vector((0.0, 0.0, 0.0175)), (0.001, 0.001, 0.001),
                1, output_dir, bpy.context.evaluated_depsgraph_get(),
            )
            assert "error" not in result, result
            ds = pydicom.dcmread(Path(output_dir) / "RTStruct.dcm")
            contours = ds.ROIContourSequence[0].ContourSequence
            assert len(contours) == 1, len(contours)
            assert contours[0].ContourGeometricType == "CLOSED_PLANAR"
    finally:
        DICOMator.unregister()


def _assert_face_on_slice_plane_fills_the_slice() -> None:
    """A flat face exactly on a plane of voxel centres must not speckle."""
    DICOMator.register()
    try:
        bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0.0, 0.0, 0.0))
        cube = bpy.context.active_object
        cube.dicomator_hu = 250.0
        # Slice centres at -52, -50, ... +50, +52 mm: slices 1 and 51 sit
        # exactly on the cube's bottom and top faces.
        volume, _, _ = DICOMator.voxelize_objects_to_hu(
            [cube], voxel_size=(0.002, 0.002, 0.002), padding=0,
            bbox_override=(-0.02, 0.02, -0.02, 0.02, -0.053, 0.053),
        )
        assert np.all(volume[:, :, 1:52] == 250), "face slice is not uniformly filled"
        assert np.all(volume[:, :, 0] == constants.AIR_DENSITY)
        assert np.all(volume[:, :, 52] == constants.AIR_DENSITY)
    finally:
        DICOMator.unregister()


def _run_operator(scene, meshes, report=lambda *args: None):
    """Run the real export operator synchronously in background Blender."""
    def no_modal(*args, **kwargs):
        raise AssertionError("Background export must not install a modal handler")

    context = SimpleNamespace(
        scene=scene, selected_objects=meshes, active_object=meshes[0], window=None,
        evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
        window_manager=SimpleNamespace(event_timer_add=no_modal, modal_handler_add=no_modal),
    )
    outcome = {}

    def record(level, message):
        report(level, message)
        if "INFO" in level:
            outcome["success"] = message
        if "ERROR" in level:
            outcome["error"] = message

    operator = SimpleNamespace(report=record, _timer=None, _job=None)
    operator._export_job = lambda ctx, config: DICOMATOR_OT_export_dicom._export_job(operator, ctx, config)
    operator._drain = lambda ctx, deadline: DICOMATOR_OT_export_dicom._drain(operator, ctx, deadline)
    operator._finish = lambda ctx, **kwargs: DICOMATOR_OT_export_dicom._finish(operator, ctx, **kwargs)
    result = DICOMATOR_OT_export_dicom.execute(operator, context)
    assert result in ({"FINISHED"}, {"CANCELLED"}), result
    if result == {"CANCELLED"}:
        outcome.pop("success", None)
    assert not DICOMATOR_OT_export_dicom._running
    assert operator._job is None and operator._timer is None
    return outcome


def _assert_animated_export_and_mode_priority() -> None:
    """Run the operator pipeline on overlapping animated Blender meshes."""
    DICOMator.register()
    scene = bpy.context.scene
    saved_frame, saved_subframe = scene.frame_current, scene.frame_subframe
    try:
        meshes = []
        for name, hu, priority in (("A", 100, 10), ("Z", 250, 0)):
            bpy.ops.mesh.primitive_cube_add(size=0.02)
            cube = bpy.context.active_object
            cube.name = name
            cube.dicomator_hu, cube.dicomator_priority = hu, priority
            cube.location.x = 0.0
            cube.keyframe_insert(data_path="location", frame=1)
            cube.location.x = 0.02
            cube.keyframe_insert(data_path="location", frame=2)
            meshes.append(cube)
        scene.frame_set(1, subframe=0.375)
        expected_x_mm = (meshes[0].matrix_world.translation.x - 0.01 - 0.001) * 1000
        props = scene.dicomator_props
        props.export_4d = False
        for mode, expected_hu in (("BASIC", 250), ("INTERMEDIATE", 100)):
            with tempfile.TemporaryDirectory(prefix="dicomator-animation-smoke-") as parent:
                props.ui_mode = mode
                props.export_directory = str(Path(parent) / "export")
                outcome = _run_operator(scene, meshes)
                assert "success" in outcome, outcome
                files = sorted(Path(props.export_directory).glob("CT_Slice_*.dcm"))
                assert files
                slices = [pydicom.dcmread(path) for path in files]
                assert abs(float(slices[0].ImagePositionPatient[0]) - expected_x_mm) < 1e-4
                assert max(int(ds.pixel_array.max()) for ds in slices) == expected_hu
                assert scene.frame_current == 1 and abs(scene.frame_subframe - 0.375) < 1e-6
                assert meshes[0].dicomator_priority == 10
    finally:
        scene.frame_set(saved_frame, subframe=saved_subframe)
        DICOMator.unregister()


def _assert_mr_export_is_non_negative_in_a_shared_folder() -> None:
    """A stale CT value is not written as negative MR signal; the folder is not private."""
    DICOMator.register()
    scene = bpy.context.scene
    try:
        bpy.ops.mesh.primitive_cube_add(size=0.02)
        cube = bpy.context.object
        cube.dicomator_hu = -700.0
        props = scene.dicomator_props
        props.ui_mode, props.imaging_modality = "BASIC", "MRI_T1"
        with warnings.catch_warnings():
            # Blender warns when '//' is assigned to a path property that
            # does not declare support for blend-relative paths.
            warnings.simplefilter("error")
            props.export_directory = "//DICOM_Export"
        with tempfile.TemporaryDirectory() as parent:
            props.export_directory = str(Path(parent) / "mr")
            outcome = _run_operator(scene, [cube])
            assert "success" in outcome, outcome
            slices = [pydicom.dcmread(p) for p in Path(props.export_directory).glob("MR_Slice_*.dcm")]
            assert slices and min(int(ds.pixel_array.min()) for ds in slices) == 0
            if os.name == "posix":
                ordinary = Path(parent) / "ordinary"
                ordinary.mkdir()
                assert Path(props.export_directory).stat().st_mode == ordinary.stat().st_mode
    finally:
        scene.dicomator_props.imaging_modality = "CT"
        DICOMator.unregister()


def _assert_marker_bound_drr_export() -> None:
    """A timeline cut changes both the projected pixels and their orientation."""
    DICOMator.register()
    scene = bpy.context.scene
    try:
        bpy.ops.mesh.primitive_cube_add(size=0.02)
        cube = bpy.context.object
        cube.scale.x = 2.0
        for frame, position in ((1, (0, 0, 1)), (2, (1, 0, 0))):
            bpy.ops.object.camera_add(location=position)
            camera = bpy.context.object
            camera.rotation_euler = (-camera.location).to_track_quat('-Z', 'Y').to_euler()
            camera.data.type = 'ORTHO'
            camera.data.ortho_scale = 0.06
            scene.timeline_markers.new(str(frame), frame=frame).camera = camera
        scene.frame_set(1)
        scene.render.resolution_x = scene.render.resolution_y = 24
        scene.render.resolution_percentage = 100
        props = scene.dicomator_props
        props.ui_mode = "ADVANCED"
        props.export_image_series = False
        props.export_drr = props.export_4d = True
        props.use_timeline_range = False
        props.frame_start, props.frame_end, props.frame_step = 1, 2, 1
        with tempfile.TemporaryDirectory() as parent:
            props.export_directory = str(Path(parent) / "projections")
            outcome = _run_operator(scene, [cube])
            assert "success" in outcome, outcome
            a, b = [pydicom.dcmread(p) for p in sorted(Path(props.export_directory).glob("*DRR.dcm"))]
            assert not np.allclose(a.ImageOrientationPatient, b.ImageOrientationPatient)
            assert np.count_nonzero(a.pixel_array) > np.count_nonzero(b.pixel_array)
            assert a.WindowCenter == b.WindowCenter and a.WindowWidth == b.WindowWidth
            assert scene.frame_current == 1 and scene.camera == scene.timeline_markers["1"].camera
            # Two perspective phases give one warning, not one per phase.
            for marker in scene.timeline_markers:
                marker.camera.data.type = 'PERSP'
            props.export_directory = str(Path(parent) / "perspective")
            messages = []
            outcome = _run_operator(scene, [cube], report=lambda level, text: messages.append(text))
            assert "success" in outcome, outcome
            assert sum("Perspective DRRs omit" in text for text in messages) == 1, messages
    finally:
        DICOMator.unregister()


def _joined_cubes(specs):
    """Join independent cube shells without performing a Boolean union."""
    parts = []
    for size, x, y, z in specs:
        bpy.ops.mesh.primitive_cube_add(size=size, location=(x, y, z))
        parts.append(bpy.context.object)
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    bpy.context.view_layer.update()
    return bpy.context.object


def _assert_export_regressions() -> None:
    DICOMator.register()
    scene = bpy.context.scene
    other = bpy.data.scenes.new("Linked MR")
    try:
        props = scene.dicomator_props
        props.ui_mode = "BASIC"
        props.imaging_modality = "CT"
        stacked = _joined_cubes([(0.02, 0, 0, z) for z in (-0.01, 0.01)])
        stacked.dicomator_material = "CORTICAL_BONE"
        other.collection.objects.link(stacked)
        other.dicomator_props.imaging_modality = "MRI_T1"
        with tempfile.TemporaryDirectory() as root:
            props.export_directory = str(Path(root) / "ct")
            outcome = _run_operator(scene, [stacked])
            assert "success" in outcome, outcome
            slices = [pydicom.dcmread(f) for f in Path(props.export_directory).glob("CT*.dcm")]
            assert sum(np.count_nonzero(ds.pixel_array == 1100) for ds in slices) == 2000
        stacked.dicomator_dose = 5
        dose, _, _ = DICOMator.voxelize_objects_to_dose([stacked], 0.002)
        assert np.count_nonzero(dose == 5) == 2000 and dose.max() == 5

        # A real cavity forces XOR across the ROI. Overlapping solids must
        # still be a union, both for collinear edges and true crossings.
        for offset in (0, 0.005):
            roi = _joined_cubes([
                (0.04, 0, 0, 0), (0.02, 0, 0, 0),
                (0.02, 0.06, 0, 0), (0.02, 0.07, offset, 0),
            ])
            with tempfile.TemporaryDirectory() as root:
                result = DICOMator.export_rtstruct_to_dicom(
                    [roi], Vector((0, 0, -0.0005)), 0.001, 1, root,
                    bpy.context.evaluated_depsgraph_get(),
                )
                assert "success" in result, result
                ds = pydicom.dcmread(Path(root) / "RTStruct.dcm")
                contours = ds.ROIContourSequence[0].ContourSequence
                assert len(contours) == 3
                areas = []
                for contour in contours:
                    assert contour.ContourGeometricType == "CLOSEDPLANAR_XOR"
                    x, y, _ = np.array(contour.ContourData, dtype=float).reshape(-1, 3).T
                    areas.append(abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2)
                assert np.allclose(sorted(areas), [400, 600 + offset * 10000, 1600])

        bpy.ops.mesh.primitive_cube_add(size=0.02)
        animated = bpy.context.object
        animated.dicomator_hu = 250
        build = animated.modifiers.new("Build", "BUILD")
        build.frame_start, build.frame_duration = 1, 3
        scene.frame_set(5)
        props.ui_mode = "ADVANCED"
        props.export_image_series = props.apply_modifiers = props.export_4d = True
        props.export_drr = props.use_timeline_range = False
        props.frame_start, props.frame_end, props.frame_step = 1, 4, 1
        with tempfile.TemporaryDirectory() as root:
            props.export_directory = str(Path(root) / "animated")
            reports = []
            outcome = _run_operator(scene, [animated], lambda level, msg: reports.append(msg))
            assert "success" in outcome, outcome
            assert any("Frame 1: No filled" in msg for msg in reports), reports
            assert any("Frame 2: Non-manifold" in msg for msg in reports), reports
            grids = []
            for phase in range(1, 5):
                files = sorted(Path(props.export_directory).glob(f"Phase_{phase:03d}_CT*.dcm"))
                grids.append(np.stack([pydicom.dcmread(f).pixel_array for f in files]))
            assert len({grid.shape for grid in grids}) == 1
            assert grids[0].max() == -1000 and grids[-1].max() == 250
            assert scene.frame_current == 5
    finally:
        bpy.data.scenes.remove(other)
        DICOMator.unregister()


def _assert_tumour_study() -> None:
    """Exercise the real operators, all three image series and dose read-back."""
    import json

    DICOMator.register()
    try:
        p = bpy.context.scene.dicomator_props
        bpy.ops.mesh.primitive_cube_add(size=0.04)
        p.bio_tissue = bpy.context.object
        p.bio_tissue.scale.y = 0.8
        bpy.ops.mesh.primitive_cube_add(size=0.008, location=(0.004, 0, 0))
        p.bio_seed = bpy.context.object
        p.bio_days = 2
        with tempfile.TemporaryDirectory() as tmp:
            p.export_directory = tmp
            assert bpy.ops.dicomator.tumour_study() == {"FINISHED"}
            root = Path(p.bio_truth).parent
            with np.load(p.bio_truth) as truth:
                assert truth["ct_mr_occult"].any()
                assert truth["microscopic"].any()
                active = truth["density"] > 0
                frame = str(truth["frame_uid"])
                first = truth["origin_mm"]
                assert json.loads(str(truth["parameters"]))["bio_days"] == 2
                study_ids = set()
                for modality in ("CT", "MR", "PT"):
                    files = sorted((root / "images" / modality).glob("*.dcm"))
                    assert len(files) == active.shape[2]
                    ds = pydicom.dcmread(files[0])
                    study_ids.add(ds.StudyInstanceUID)
                    assert ds.Modality == modality and ds.FrameOfReferenceUID == frame
                    assert ds.SyntheticData == "YES"
                    assert np.allclose(ds.ImagePositionPatient, first)
                    assert ds.pixel_array.T.shape == active.shape[:2]
                    if modality == "PT":
                        assert ds.SOPClassUID == pydicom.uid.PositronEmissionTomographyImageStorage
                        assert ds.Units == "CNTS" and ds.ImageIndex == 1
                assert len(study_ids) == 1
                result = DICOMator.export_rtdose_to_dicom(
                    np.ones(active.shape, dtype=np.float32), (0.002,) * 3,
                    Vector((first - 1) / 1000), tmp, frame_of_reference_uid=frame,
                )
                assert "error" not in result, result
            assert bpy.ops.dicomator.review_tumour() == {"FINISHED"}
            assert any(im.name.startswith("Truth density") for im in bpy.data.images)
            p.bio_fractions = 30
            p.bio_dose = str(Path(tmp) / "RTDose.dcm")
            assert p.bio_fractions == 0
            p.bio_fractions = 1
            assert bpy.ops.dicomator.score_tumour() == {"FINISHED"}
            report = json.loads(next(root.glob("score-*.json")).read_text())
            assert np.isclose(report["groups"]["ct_mr_occult"]["mean_gy"], 1)

            # Simulate two exposures, reoxygenation and regrowth with the same dose file.
            p.bio_dynamic = True
            p.bio_fractions = 2
            p.bio_followup = 2
            p.bio_clonogens = 1
            assert bpy.ops.dicomator.score_tumour() == {"FINISHED"}
            scores = [json.loads(f.read_text()) for f in root.glob("score-*.json")]
            dynamic = next(r for r in scores if "course" in r)
            assert bpy.ops.dicomator.studio(action="COMPARE")=={"FINISHED"}
            assert json.loads(p.comparison)["fractions"]==[1,2]
            assert p.view_plan=="B"
            from DICOMator.viewer import load_volumes
            loaded=load_volumes(p)
            assert loaded["end_density"].shape == active.shape
            assert np.isclose(np.nanmax(loaded["dose"]),1)
            assert len(dynamic["course"]["history"]) == 2
            assert 0 <= dynamic["course"]["poisson_tcp"] <= 1
            with np.load(root / dynamic["fields"]) as response:
                assert response["end_density"].shape == active.shape
                assert response["followup_density"].shape == active.shape

            from DICOMator.tumour_response import compare_exports
            case_list = Path(tmp) / "cases.json"
            plan = {"dose": "RTDose.dcm", "fractions": 2, "interval": 1}
            case_list.write_text(json.dumps({"samples": 2, "cases": [
                {"id": "paired", "truth": str(root / "truth.npz"), "plans": {"A": plan, "B": plan}}
            ]}))
            comparison = compare_exports(case_list, Path(tmp) / "comparison.json")
            assert comparison["results"][1]["paired_difference_5_50_95"] == [0, 0, 0]
            p.bio_days = 0
            p.bio_ct = p.bio_mr = p.bio_pet = 0.6
            p.bio_binning = 2
            p.bio_units = "GML"
            p.bio_tracer = "FMISO"
            assert bpy.ops.dicomator.tumour_study() == {"FINISHED"}
            assert not p.bio_dose and p.bio_fractions == 0
            second = Path(p.bio_truth).parent
            with np.load(p.bio_truth) as truth:
                assert not truth["all_occult"][truth["core"]].any()
                pet = pydicom.dcmread(sorted((second/"images"/"PT").glob("*.dcm"))[0])
                np.testing.assert_allclose(pet.ImagePositionPatient, truth["origin_mm"] + 1)
                assert list(pet.PixelSpacing) == [4, 4] and pet.SUVType == "BW"
                assert pet.FrameOfReferenceUID == str(truth["frame_uid"])
                assert pet.NumberOfSlices == (truth["density"].shape[2]+1)//2

            # Cancel while writing slices and check that staging is removed.
            from DICOMator.tumour_tools import build_study_iter, _phantom
            before = set(Path(tmp).iterdir())
            job = build_study_iter(bpy.context)
            for progress in job:
                if progress > .8:
                    break
            assert set(Path(tmp).iterdir()) != before
            job.close()
            assert set(Path(tmp).iterdir()) == before

            import bmesh
            bm = bmesh.new()
            bm.from_mesh(p.bio_seed.data)
            bm.faces.remove(max(bm.faces, key=lambda f: f.normal.x))
            bm.to_mesh(p.bio_seed.data)
            bm.free()
            p.bio_seed.data.update()
            try:
                _phantom(bpy.context, p)
            except ValueError as error:
                assert "non-manifold" in str(error)
            else:
                raise AssertionError("Open tumour seed was accepted")
    finally:
        DICOMator.unregister()


def _assert_research_workspace() -> None:
    """Exercise saved presets, acquisition reuse, geometry and locked preview pixels."""
    import json
    import hashlib
    from DICOMator import studio, viewer

    DICOMator.register()
    try:
        p = bpy.context.scene.dicomator_props
        assert studio.ALLOWED <= set(p.bl_rna.properties.keys())
        bpy.ops.mesh.primitive_cube_add(size=0.04)
        p.bio_tissue = bpy.context.object
        bpy.ops.mesh.primitive_cube_add(size=0.008, location=(0.004, 0, 0))
        p.bio_seed = bpy.context.object
        p.bio_vessels = p.bio_organ = None
        p.tumour_model = "GBM"
        assert bpy.ops.dicomator.studio(action="MODEL") == {"FINISHED"}
        p.bio_days = 2
        p.config_scope = "FULL"
        p.config_name = "Test biology"
        assert bpy.ops.dicomator.studio(action="SAVE") == {"FINISHED"}
        p.bio_days = 1
        assert bpy.ops.dicomator.studio(action="RESTORE", key=p.config_name) == {"FINISHED"}
        assert p.bio_days == 2
        with tempfile.TemporaryDirectory() as tmp:
            p.export_directory = tmp
            assert bpy.ops.dicomator.stage(action="VALIDATE") == {"FINISHED"}
            assert bpy.ops.dicomator.stage(action="SIMULATE") == {"FINISHED"}
            original = Path(p.bio_truth)
            digest = hashlib.sha256(original.read_bytes()).digest()
            assert not (original.parent / "images").exists()
            assert p.workflow == "IMAGING" and p.image_source == "STUDY"
            p.protocol = "FET"
            assert bpy.ops.dicomator.studio(action="PROTOCOL") == {"FINISHED"}
            assert p.bio_tracer == "FET" and not p.acquire_ct
            p.acquire_ct = p.acquire_mr = True
            p.bio_binning = 2
            p.bio_units = "CNTS"
            p.imaging_modality = "FLAIR"
            p.study_noise = 25
            p.study_rings = True
            assert bpy.ops.dicomator.stage(action="PREVIEW") == {"FINISHED"}
            acq = Path(p.bio_truth)
            assert acq != original
            volumes = viewer.load_volumes(p)
            assert volumes["PT"].shape == volumes["density"].shape
            with np.load(original) as base:
                np.testing.assert_equal(volumes["density"], base["density"])
                assert volumes["frame_uid"] == base["frame_uid"]
            p.bio_units = "GML"
            p.imaging_modality = "DWI"
            assert bpy.ops.dicomator.stage(action="EXPORT") == {"FINISHED"}
            folder = acq.parent / "images"
            pt = pydicom.dcmread(sorted((folder / "PT").glob("*.dcm"))[0])
            assert pt.Units == "CNTS"
            assert pt.FrameOfReferenceUID == str(volumes["frame_uid"])
            assert pt.StudyInstanceUID == str(volumes["study_uid"])
            assert pt.PixelSpacing == [4, 4]
            mr = pydicom.dcmread(sorted((folder / "MR").glob("*.dcm"))[0])
            assert mr.InversionTime == 2500
            with np.load(acq.parent / "observations.npz") as raw:
                np.testing.assert_array_equal(pt.pixel_array.T, raw["PT"][:, :, 0])
            assert bpy.ops.dicomator.stage(action="PREVIEW") == {"FINISHED"}
            assert Path(p.bio_truth) != acq and (folder / "PT").exists()
            assert hashlib.sha256(original.read_bytes()).digest() == digest
            assert str(original) in json.loads(p.case_history)
            assert bpy.ops.dicomator.studio(action="REOPEN", key=str(original)) == {"FINISHED"}
            assert p.bio_truth == str(original)
    finally:
        DICOMator.unregister()


def _assert_grazing_rays_do_not_abort_rtstruct() -> None:
    """Overlapping tori whose shared edges are grazed by fill-test rays."""
    parts = []
    for x in (0.0, 0.03):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.03, minor_radius=0.01, location=(x, 0, 0))
        parts.append(bpy.context.object)
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    bpy.context.view_layer.update()
    volume, origin, dimensions = DICOMator.voxelize_objects_to_hu([bpy.context.object], 0.001)
    with tempfile.TemporaryDirectory() as root:
        result = DICOMator.export_rtstruct_to_dicom(
            [bpy.context.object], origin, 0.001, dimensions[2], root,
            bpy.context.evaluated_depsgraph_get(),
        )
        assert "success" in result and not result["warnings"], result
        ds = pydicom.dcmread(Path(root) / "RTStruct.dcm")
        planes = {float(c.ContourData[2]) for c in ds.ROIContourSequence[0].ContourSequence}
        assert len(planes) == np.count_nonzero((volume == 0).any(axis=(0, 1)))


def _assert_axial_review_and_distant_study() -> None:
    """Anterior is up in the Image Editor; a phantom metres from the origin loads."""
    from DICOMator import viewer

    DICOMator.register()
    try:
        p = bpy.context.scene.dicomator_props
        bpy.ops.mesh.primitive_cube_add(size=0.04, location=(3.3, 0.123, 0))
        p.bio_tissue = bpy.context.object
        bpy.ops.mesh.primitive_cube_add(size=0.008, location=(3.3, 0.113, 0))
        p.bio_seed = bpy.context.object
        p.bio_vessels = p.bio_organ = None
        p.bio_days, p.bio_extent, p.bio_field, p.bio_slice = 0, 0, "density", 50
        with tempfile.TemporaryDirectory() as root:
            p.export_directory = root
            assert bpy.ops.dicomator.tumour_study() == {"FINISHED"}
            data = viewer.load_volumes(p)
            before = set(bpy.data.images)
            assert bpy.ops.dicomator.review_tumour() == {"FINISHED"}
            image = next(im for im in bpy.data.images if im not in before)
            pixels = np.array(image.pixels[:]).reshape(image.size[1], image.size[0], 4)[:, :, 0]
            index = round((data["density"].shape[2] - 1) / 2)
            expected = viewer.plane(data["density"], (0, 0, index), 0)
            np.testing.assert_array_equal(pixels > 0.5, expected > 0.3)
            assert np.argwhere(pixels > 0.5)[:, 0].min() > image.size[1] / 2
    finally:
        DICOMator.unregister()


def main() -> None:
    assert constants.ensure_pydicom_available(), constants.get_pydicom_error()
    _assert_failed_registration_rolls_back()
    _assert_registration_cycle()
    _assert_cube_ct_export()
    _assert_thin_wall_voxelization()
    _assert_split_seam_rtstruct_export()
    _assert_hollow_rtstruct_export()
    _assert_buried_lobe_is_not_a_hole()
    _assert_face_on_slice_plane_fills_the_slice()
    _assert_animated_export_and_mode_priority()
    _assert_mr_export_is_non_negative_in_a_shared_folder()
    _assert_marker_bound_drr_export()
    _assert_export_regressions()
    _assert_tumour_study()
    _assert_research_workspace()
    _assert_grazing_rays_do_not_abort_rtstruct()
    _assert_axial_review_and_distant_study()
    print(f"DICOMator Blender smoke test passed in Blender {bpy.app.version_string}")


if __name__ == "__main__":
    main()
