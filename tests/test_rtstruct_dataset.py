"""Tests for the Blender-free RT Structure Set dataset builder."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from conftest import load_module

constants = load_module("constants")
rtstruct_export = load_module("rtstruct_export")

pydicom = pytest.importorskip("pydicom")


@pytest.fixture(scope="module", autouse=True)
def _require_pydicom():
    assert constants.ensure_pydicom_available()


SQUARE_M = [(0.0, 0.0), (0.05, 0.0), (0.05, 0.05), (0.0, 0.05)]
VZ_M = 0.003
BBOX_MIN_Z_M = -0.01


def _loop_at(z_m: float):
    return [(x, y, z_m) for x, y in SQUARE_M]


def _z_for_slice(index: int) -> float:
    return BBOX_MIN_Z_M + (index + 0.5) * VZ_M


def _build(roi_defs=None, **overrides):
    generate_uid = constants.generate_uid
    ct_uids = [generate_uid() for _ in range(4)]
    z0 = _z_for_slice(1)
    z1 = _z_for_slice(2)
    default_roi_defs = [
        (
            "A very long structure name exceeding limits",
            (255, 0, 0),
            "GTV",
            {z0: [_loop_at(z0)], z1: [_loop_at(z1)]},
        ),
        ("Cord", (0, 0, 255), "OAR", {z0: [_loop_at(z0)]}),
    ]
    kwargs = dict(
        study_instance_uid=generate_uid(),
        frame_of_reference_uid=generate_uid(),
        series_instance_uid=generate_uid(),
        sop_instance_uid=generate_uid(),
        study_datetime=datetime(2026, 7, 8, 12),
        series_description="Structures from a long series description",
        bbox_min_z_m=BBOX_MIN_Z_M,
        vz_m=VZ_M,
        referenced_ct_series_instance_uid=generate_uid(),
        referenced_ct_sop_class_uid=str(pydicom.uid.CTImageStorage),
        referenced_ct_sop_instance_uids=ct_uids,
    )
    kwargs.update(overrides)
    return rtstruct_export.build_rtstruct_dataset(
        default_roi_defs if roi_defs is None else roi_defs, **kwargs
    ), kwargs, ct_uids


@pytest.mark.parametrize("reverse_inner", [False, True])
def test_hollow_roi_uses_xor_on_every_slice(tmp_path, reverse_inner):
    z0, z1 = _z_for_slice(1), _z_for_slice(2)
    outer = _loop_at(z0)
    inner = [(0.01, 0.01, z0), (0.04, 0.01, z0), (0.04, 0.04, z0), (0.01, 0.04, z0)]
    if reverse_inner:
        inner.reverse()
    ds, _, ct_uids = _build(roi_defs=[
        ("Hollow", (255, 0, 0), "OAR", {z0: [outer, inner], z1: [_loop_at(z1)]}),
        ("Solid", (0, 255, 0), "OAR", {z0: [outer]}),
    ])
    output = tmp_path / "RTStruct.dcm"
    ds.save_as(output, enforce_file_format=True)
    restored = pydicom.dcmread(output)
    contours = restored.ROIContourSequence[0].ContourSequence
    assert len(contours) == 3
    assert {c.ContourGeometricType for c in contours} == {"CLOSEDPLANAR_XOR"}
    np.testing.assert_allclose(np.array(contours[1].ContourData, dtype=float).reshape(-1, 3),
                               np.array(inner) * 1000.0, atol=1e-4)
    assert contours[0].ContourImageSequence[0].ReferencedSOPInstanceUID == ct_uids[1]
    assert contours[2].ContourImageSequence[0].ReferencedSOPInstanceUID == ct_uids[2]
    assert restored.ROIContourSequence[1].ContourSequence[0].ContourGeometricType == "CLOSED_PLANAR"


def test_degenerate_loop_does_not_change_roi_combination_rule():
    z0 = _z_for_slice(1)
    ds, _, _ = _build(roi_defs=[
        ("Solid", (255, 0, 0), "OAR", {z0: [_loop_at(z0), [(0, 0, z0)]]}),
    ])
    contours = ds.ROIContourSequence[0].ContourSequence
    assert len(contours) == 1
    assert contours[0].ContourGeometricType == "CLOSED_PLANAR"


def test_sequences_and_cross_references():
    ds, kwargs, _ = _build()

    assert ds.SOPClassUID == constants.RTSTRUCT_SOP_CLASS
    assert ds.Modality == "RTSTRUCT"
    assert ds.SyntheticData == "YES"
    assert ds.SpecificCharacterSet == "ISO_IR 192"
    assert "OperatorsName" in ds
    assert "Blender geometry" in ds.DerivationDescription
    assert ds.StudyInstanceUID == kwargs["study_instance_uid"]
    assert (
        ds.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID
        == kwargs["frame_of_reference_uid"]
    )

    assert len(ds.StructureSetROISequence) == 2
    assert len(ds.ROIContourSequence) == 2
    assert len(ds.RTROIObservationsSequence) == 2

    for index, (roi, contour, obs) in enumerate(
        zip(ds.StructureSetROISequence, ds.ROIContourSequence, ds.RTROIObservationsSequence),
        start=1,
    ):
        assert int(roi.ROINumber) == index
        assert int(contour.ReferencedROINumber) == index
        assert int(obs.ReferencedROINumber) == index
        assert roi.ReferencedFrameOfReferenceUID == kwargs["frame_of_reference_uid"]

    assert ds.RTROIObservationsSequence[0].RTROIInterpretedType == "GTV"
    assert ds.RTROIObservationsSequence[1].RTROIInterpretedType == "OAR"


def test_label_truncation():
    ds, _, _ = _build()
    assert len(str(ds.StructureSetLabel)) <= 16
    assert len(str(ds.RTROIObservationsSequence[0].ROIObservationLabel)) <= 16
    # ROIName is VR LO (64 chars) and keeps the full name here.
    assert ds.StructureSetROISequence[0].ROIName == "A very long structure name exceeding limits"


def test_contour_geometry_and_mm_conversion():
    ds, _, _ = _build()
    contour = ds.ROIContourSequence[0].ContourSequence[0]
    assert contour.ContourGeometricType == "CLOSED_PLANAR"
    assert int(contour.NumberOfContourPoints) == 4

    data = [float(v) for v in contour.ContourData]
    assert len(data) == 12
    z0_mm = _z_for_slice(1) * 1000.0
    expected = []
    for x_m, y_m in SQUARE_M:
        expected.extend([x_m * 1000.0, y_m * 1000.0, z0_mm])
    np.testing.assert_allclose(data, expected, atol=1e-4)


def test_contour_image_sequence_maps_z_to_ct_slice():
    ds, _, ct_uids = _build()
    contours = ds.ROIContourSequence[0].ContourSequence
    # First ROI has contours on slice indices 1 and 2.
    referenced = [item.ContourImageSequence[0].ReferencedSOPInstanceUID for item in contours]
    assert referenced == [ct_uids[1], ct_uids[2]]


def test_no_ct_reference_omits_study_sequence():
    ds, _, _ = _build(
        referenced_ct_series_instance_uid=None,
        referenced_ct_sop_class_uid=None,
        referenced_ct_sop_instance_uids=None,
    )
    ref_frame = ds.ReferencedFrameOfReferenceSequence[0]
    assert "RTReferencedStudySequence" not in ref_frame
    for item in ds.ROIContourSequence[0].ContourSequence:
        assert "ContourImageSequence" not in item


def test_study_metadata_fields():
    ds, _, _ = _build(
        study_id="PHANTOM-01",
        accession_number="ACC-42",
        patient_birth_date="1980/02/01",
    )
    assert str(ds.StudyID) == "PHANTOM-01"
    assert str(ds.AccessionNumber) == "ACC-42"
    assert str(ds.PatientBirthDate) == "19800201"


def test_display_colour_round_trip():
    ds, _, _ = _build()
    assert [int(v) for v in ds.ROIContourSequence[0].ROIDisplayColor] == [255, 0, 0]
    assert [int(v) for v in ds.ROIContourSequence[1].ROIDisplayColor] == [0, 0, 255]


def test_dense_contour_survives_save_as_ds(tmp_path):
    """A loop over 64 KB of ContourData must still read back as DS numbers.

    Explicit VR gives DS a 2-byte length, so pydicom re-encoded long loops
    (finely tessellated outlines) as UN bytes.
    """
    z0 = _z_for_slice(1)
    angles = np.linspace(0.0, 2.0 * np.pi, 3000, endpoint=False)
    loop = [(0.1 * np.cos(a) + 0.123456, 0.1 * np.sin(a) - 0.098765, z0) for a in angles]
    ds, _, _ = _build(roi_defs=[("Body", (0, 255, 0), "EXTERNAL", {z0: [loop]})])
    output = tmp_path / "RTStruct.dcm"
    ds.save_as(output, enforce_file_format=True)
    restored = pydicom.dcmread(output)
    element = restored.ROIContourSequence[0].ContourSequence[0]["ContourData"]
    assert element.VR == "DS"
    assert len(element.value) == 3 * len(loop)


def test_disjoint_loops_stay_closed_planar():
    """Two separate loops on a plane (e.g. both lungs in one mesh) are not a
    cavity, so they keep the widely supported CLOSED_PLANAR type."""
    z0 = _z_for_slice(1)
    left = _loop_at(z0)
    right = [(x + 0.1, y, z) for x, y, z in left]
    ds, _, _ = _build(roi_defs=[("Lungs", (0, 255, 0), "ORGAN", {z0: [left, right]})])
    contours = ds.ROIContourSequence[0].ContourSequence
    assert len(contours) == 2
    assert {c.ContourGeometricType for c in contours} == {"CLOSED_PLANAR"}


def test_nesting_detection_on_concave_outer_loop():
    """A point in the notch of a concave loop is outside it."""
    outer = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.1, 0.0), (0.05, 0.02, 0.0), (0.0, 0.1, 0.0)]
    notch = [(0.04, 0.08, 0.0), (0.06, 0.08, 0.0), (0.05, 0.09, 0.0)]
    hole = [(0.02, 0.005, 0.0), (0.08, 0.005, 0.0), (0.05, 0.015, 0.0)]
    assert not rtstruct_export._has_nested_loops([outer, notch])
    assert rtstruct_export._has_nested_loops([outer, hole])


def test_crossing_loops_are_not_treated_as_a_cavity():
    """Overlapping surfaces joined into one mesh cut crossing loops; XOR would
    turn their shared area into a hole."""
    a = [(0.0, 0.0, 0.0), (0.06, 0.0, 0.0), (0.06, 0.06, 0.0), (0.0, 0.06, 0.0)]
    b = [(0.03, 0.03, 0.0), (0.09, 0.03, 0.0), (0.09, 0.09, 0.0), (0.03, 0.09, 0.0)]
    assert not rtstruct_export._has_nested_loops([a, b])


def _square(x0, y0, size, z=0.0):
    return [(x0, y0, z), (x0 + size, y0, z), (x0 + size, y0 + size, z), (x0, y0 + size, z)]


def _inside_square(x, y, x0, y0, size):
    return x0 < x < x0 + size and y0 < y < y0 + size


def test_hole_of_a_ring_is_kept():
    """A torus or tube is one closed surface, yet its inner loop is a hole:
    the solid ends there, so the loop must survive."""
    outer = _square(0.0, 0.0, 0.1)
    hole = _square(0.03, 0.03, 0.04)

    def ring(x, y, _z):
        return _inside_square(x, y, 0.0, 0.0, 0.1) and not _inside_square(x, y, 0.03, 0.03, 0.04)

    assert rtstruct_export._keep_boundary_loops([outer, hole], 0.0, ring) == [outer, hole]


def test_loop_buried_in_solid_is_dropped():
    """The cut of a lobe overlapping a bigger part is solid on both sides."""
    big = _square(0.0, 0.0, 0.1)
    lobe = _square(0.03, 0.03, 0.02)
    apart = _square(0.2, 0.0, 0.05)

    def solid(x, y, _z):
        return _inside_square(x, y, 0.0, 0.0, 0.1) or _inside_square(x, y, 0.2, 0.0, 0.05)

    assert rtstruct_export._keep_boundary_loops([lobe, apart, big], 0.0, solid) == [apart, big]


def test_island_inside_a_hole_is_kept():
    outer = _square(0.0, 0.0, 0.1)
    hole = _square(0.02, 0.02, 0.06)
    island = _square(0.04, 0.04, 0.02)

    def filled(x, y, _z):
        in_wall = _inside_square(x, y, 0.0, 0.0, 0.1) and not _inside_square(x, y, 0.02, 0.02, 0.06)
        return in_wall or _inside_square(x, y, 0.04, 0.04, 0.02)

    kept = rtstruct_export._keep_boundary_loops([outer, hole, island], 0.0, filled)
    assert kept == [outer, hole, island]


def test_crossing_loops_are_kept_whole():
    a = _square(0.0, 0.0, 0.06)
    b = _square(0.03, 0.03, 0.06)

    def union(x, y, _z):
        return _inside_square(x, y, 0.0, 0.0, 0.06) or _inside_square(x, y, 0.03, 0.03, 0.06)

    assert rtstruct_export._keep_boundary_loops([a, b], 0.0, union) == [a, b]


def test_nested_loop_is_kept_when_the_fill_test_is_ambiguous():
    """Unpaired ray crossings (open mesh) give no verdict; never drop on that."""
    outer = _square(0.0, 0.0, 0.1)
    inner = _square(0.03, 0.03, 0.02)
    assert rtstruct_export._keep_boundary_loops([outer, inner], 0.0, lambda *_: None) == [outer, inner]
    assert rtstruct_export._keep_boundary_loops([outer, inner], 0.0, None) == [outer, inner]


def test_roi_without_contours_omits_the_empty_contour_sequence(tmp_path):
    """A present Contour Sequence must hold at least one item (PS3.3 C.8.8.6)."""
    ds, _, _ = _build(roi_defs=[("Thin", (0, 255, 0), "ORGAN", {_z_for_slice(1): []})])
    output = tmp_path / "rs.dcm"
    ds.save_as(output, enforce_file_format=True)
    restored = pydicom.dcmread(output)
    assert "ContourSequence" not in restored.ROIContourSequence[0]
    assert len(restored.StructureSetROISequence) == 1


@pytest.mark.parametrize("lobe_is_hole, expected_types, expected_count", [
    (False, {"CLOSED_PLANAR"}, 1),
    (True, {"CLOSEDPLANAR_XOR"}, 2),
])
def test_nested_loops_follow_the_voxelizer_fill_rule(
    tmp_path, monkeypatch, lobe_is_hole, expected_types, expected_count
):
    """A lobe joined to a bigger solid can cut a loop inside the bigger loop on
    some planes. It is a hole only where the voxelized image is empty inside
    it; where the image is solid the ROI must be too."""
    from types import SimpleNamespace

    z0 = _z_for_slice(0)
    outer = _square(0.0, 0.0, 0.1, z0)
    lobe = _square(0.03, 0.03, 0.02, z0)
    # Strictly nested squares have no edge intersections. The Blender
    # smoke suite exercises the real CDT on crossing and nested contours.
    monkeypatch.setattr(rtstruct_export, "_triangulate_intersections", lambda loops: None)

    def fake_extract(obj, z_positions_m, depsgraph, *, apply_modifiers=True):
        yield 1, 1
        return {float(z): ([outer, lobe] if abs(z - z0) < 1e-9 else []) for z in z_positions_m}, 0

    monkeypatch.setattr(rtstruct_export, "_extract_contours_iter", fake_extract)

    def is_filled(x, y, _z):
        in_lobe = _inside_square(x, y, 0.03, 0.03, 0.02)
        return _inside_square(x, y, 0.0, 0.0, 0.1) and not (lobe_is_hole and in_lobe)

    monkeypatch.setattr(rtstruct_export, "object_fill_test", lambda *a, **k: is_filled)
    obj = SimpleNamespace(name="Body", material_slots=[], dicomator_roi_type="ORGAN")
    generator = rtstruct_export.export_rtstruct_to_dicom_iter(
        [obj], SimpleNamespace(z=BBOX_MIN_Z_M), (0.001, 0.001, VZ_M), 2, str(tmp_path), None,
    )
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            result = stop.value
            break
    assert "error" not in result, result
    restored = pydicom.dcmread(tmp_path / "RTStruct.dcm")
    contours = restored.ROIContourSequence[0].ContourSequence
    assert len(contours) == expected_count
    assert {c.ContourGeometricType for c in contours} == expected_types


def test_structure_set_carries_the_mandatory_approval_module(tmp_path):
    """Approval is a mandatory module of the RT Structure Set IOD (PS3.3
    A.19.3) and Approval Status (300E,0002) is Type 1."""
    ds, _, _ = _build()
    output = tmp_path / "rs.dcm"
    ds.save_as(output, enforce_file_format=True)
    assert pydicom.dcmread(output).ApprovalStatus == "UNAPPROVED"


def test_roi_colour_matches_the_material_colour_shown_in_the_viewport():
    """Material colours are stored linear; ROI Display Color is 8-bit sRGB.

    Blender's default grey material stores 0.8 and is drawn as 231. Scaling
    the stored value by 255 wrote 204, so every ROI came out darker than the
    material the user picked for it.
    """
    from types import SimpleNamespace

    def object_with_colour(*rgb):
        material = SimpleNamespace(diffuse_color=(*rgb, 1.0))
        return SimpleNamespace(material_slots=[SimpleNamespace(material=material)])

    colour = rtstruct_export._roi_colour_from_object
    assert colour(object_with_colour(0.8, 0.8, 0.8), 0) == (231, 231, 231)
    assert colour(object_with_colour(0.5, 0.2, 0.05), 0) == (188, 124, 63)
    # Pure primaries and out-of-range values are unaffected / clamped.
    assert colour(object_with_colour(1.0, 0.0, 0.0), 0) == (255, 0, 0)
    assert colour(object_with_colour(2.0, -1.0, 0.0), 0) == (255, 0, 0)
    # No material: the palette fallback is already display-referred.
    assert colour(SimpleNamespace(material_slots=[]), 1) == (255, 165, 0)


def test_ambiguous_fill_test_is_retried_at_another_interior_point():
    from types import SimpleNamespace

    corners = [SimpleNamespace(x=x, y=y) for x, y in ((0.0, 0.0), (3.0, 0.0), (0.0, 3.0))]
    probes = []

    def grazes_once(x, y, _z):
        probes.append((x, y))
        return None if len(probes) == 1 else True

    assert rtstruct_export._triangle_is_filled(*corners, 0.0, grazes_once) is True
    assert len(set(probes)) == 2
    assert rtstruct_export._triangle_is_filled(*corners, 0.0, lambda *_: None) is None
    for weights in rtstruct_export._TRIANGLE_PROBE_WEIGHTS:
        assert min(weights) > 0 and sum(weights) == pytest.approx(1)


def test_unresolvable_slice_is_omitted_with_a_warning(tmp_path, monkeypatch):
    """One ambiguous slice must not discard the other slices or the export."""
    from types import SimpleNamespace

    def fake_extract(obj, z_positions_m, depsgraph, *, apply_modifiers=True):
        yield 1, 1
        # Only slices with several loops need their overlaps resolved.
        return {float(z): [_loop_at(z), _loop_at(z)] for z in z_positions_m}, 0

    def resolve(loops, z_m, is_filled):
        if abs(z_m - _z_for_slice(0)) < 1e-9:
            raise ValueError("Ambiguous")
        return loops[:1]

    monkeypatch.setattr(rtstruct_export, "_extract_contours_iter", fake_extract)
    monkeypatch.setattr(rtstruct_export, "_resolve_slice_boundaries", resolve)
    monkeypatch.setattr(rtstruct_export, "object_fill_test", lambda *a, **k: lambda *_: True)
    obj = SimpleNamespace(name="Body", material_slots=[], dicomator_roi_type="ORGAN")
    generator = rtstruct_export.export_rtstruct_to_dicom_iter(
        [obj], SimpleNamespace(z=BBOX_MIN_Z_M), (0.001, 0.001, VZ_M), 3, str(tmp_path), None,
    )
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            result = stop.value
            break
    assert "error" not in result, result
    assert any("omitted on 1 slice" in message for message in result["warnings"])
    ds = pydicom.dcmread(tmp_path / "RTStruct.dcm")
    assert len(ds.ROIContourSequence[0].ContourSequence) == 2
    # The gap is recorded in the file, with the plane it affects.
    description = ds.StructureSetROISequence[0].ROIDescription
    assert description.startswith("INCOMPLETE")
    assert f"{_z_for_slice(0) * 1000:g}" in description


def test_complete_roi_has_no_description():
    ds, _, _ = _build()
    assert all("ROIDescription" not in roi for roi in ds.StructureSetROISequence)
