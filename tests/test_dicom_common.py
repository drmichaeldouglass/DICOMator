"""Tests for the patient and study details shared by the DICOM writers."""
from __future__ import annotations

import numpy as np
import pytest
from mathutils import Vector

from conftest import load_module

constants = load_module("constants")
common = load_module("dicom_common")
dicom_export = load_module("dicom_export")
rtdose_export = load_module("rtdose_export")

pydicom = pytest.importorskip("pydicom")


@pytest.fixture(autouse=True)
def _require_pydicom():
    assert constants.ensure_pydicom_available()


def test_one_study_object_keeps_every_output_consistent(tmp_path):
    study = common.resolve_study_details(None, dict(patient_id="P1", study_id="S1"))
    grid, origin = np.ones((3, 3, 2), dtype=np.int16), Vector((0, 0, 0))
    results = [
        dicom_export.export_voxel_grid_to_dicom(grid, 0.001, str(tmp_path), origin, study=study),
        dicom_export.export_projection_to_dicom(grid[:, :, 0], str(tmp_path), study=study),
        rtdose_export.export_rtdose_to_dicom(grid, 0.001, origin, str(tmp_path), study=study),
    ]
    assert all("success" in result for result in results), results
    datasets = [pydicom.dcmread(path) for path in tmp_path.glob("*.dcm")]
    assert {ds.Modality for ds in datasets} == {"CT", "OT", "RTDOSE", "RTPLAN"}
    for tag in ("PatientID", "StudyInstanceUID", "FrameOfReferenceUID", "StudyDate", "StudyTime", "StudyID"):
        assert len({str(ds[tag].value) for ds in datasets}) == 1, tag
    assert datasets[0].StudyInstanceUID == study.study_instance_uid


def test_keyword_arguments_still_work_and_override_the_study_object(tmp_path):
    study = common.StudyDetails(patient_id="P1", patient_name="Kept")
    result = rtdose_export.export_rtdose_to_dicom(
        np.ones((2, 2, 2)), 0.001, Vector((0, 0, 0)), str(tmp_path), study=study, patient_id="P2"
    )
    assert "success" in result
    ds = pydicom.dcmread(tmp_path / "RTDose.dcm")
    assert (ds.PatientID, str(ds.PatientName)) == ("P2", "Kept")


def test_misspelled_keyword_is_rejected(tmp_path):
    with pytest.raises(TypeError, match="patient_nam"):
        dicom_export.export_projection_to_dicom(np.ones((2, 2)), str(tmp_path), patient_nam="x")
