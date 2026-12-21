"""Patient, study and series details shared by every DICOMator DICOM writer.

Objects exported together (CT/MR slices, DRR, RT Dose, RT Plan, RT Structure
Set) must agree on who the patient is, which study they belong to and which
frame of reference their coordinates use. Holding those values in one
:class:`StudyDetails` and writing them in one place keeps them consistent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Mapping, Optional

from . import constants as shared_constants
from .constants import apply_synthetic_metadata, normalize_dicom_date, truncate_lo, truncate_pn, truncate_sh


@dataclass(frozen=True)
class StudyDetails:
    """Patient and study attributes common to all objects of one export.

    ``study_datetime`` and the two UIDs are generated when left as ``None``.
    Pass the same instance, with UIDs set, to each exporter to place several
    objects in one study and coordinate system.
    """

    patient_name: str = "Anonymous"
    patient_id: str = "12345678"
    patient_sex: str = "M"
    patient_birth_date: str = ""
    #: Written to image objects only. The RT objects use the RT Series module
    #: (PS3.3 C.8.8.1), which has no Patient Position.
    patient_position: str = "HFS"
    study_id: str = "1"
    accession_number: str = "1"
    study_datetime: Optional[datetime] = None
    study_instance_uid: Optional[str] = None
    frame_of_reference_uid: Optional[str] = None

    @property
    def date_str(self) -> str:
        """Study date in DICOM DA format."""
        return self.study_datetime.strftime("%Y%m%d")

    @property
    def time_str(self) -> str:
        """Study time in DICOM TM format."""
        return self.study_datetime.strftime("%H%M%S.%f")


def resolve_study_details(study: Optional[StudyDetails], overrides: Mapping[str, object]) -> StudyDetails:
    """Return complete details, with ``overrides`` replacing fields of ``study``.

    Exporters accept any :class:`StudyDetails` field as a keyword argument,
    e.g. ``patient_id="P1"``, and forward them here. An unknown keyword raises
    ``TypeError``. pydicom must be available, since missing UIDs are generated.
    """
    details = replace(study or StudyDetails(), **overrides)
    return replace(
        details,
        study_datetime=details.study_datetime or datetime.now(),
        study_instance_uid=details.study_instance_uid or shared_constants.generate_uid(),
        frame_of_reference_uid=details.frame_of_reference_uid or shared_constants.generate_uid(),
    )


def new_dicom_dataset(sop_class_uid: str, sop_instance_uid: str, derivation: str, *, implicit_vr: bool = False):
    """Return an empty pydicom ``FileDataset`` identified and marked as synthetic."""
    uid = shared_constants.pydicom.uid
    file_meta = shared_constants.Dataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.ImplementationClassUID = uid.PYDICOM_IMPLEMENTATION_UID
    file_meta.TransferSyntaxUID = uid.ImplicitVRLittleEndian if implicit_vr else uid.ExplicitVRLittleEndian

    dataset = shared_constants.FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = sop_class_uid
    dataset.SOPInstanceUID = sop_instance_uid
    apply_synthetic_metadata(dataset, derivation)
    return dataset


def write_patient_and_study(dataset, study: StudyDetails) -> None:
    """Write the Patient and General Study modules."""
    dataset.PatientName = truncate_pn(study.patient_name, "Anonymous")
    dataset.PatientID = truncate_lo(study.patient_id, "12345678")
    dataset.PatientBirthDate = normalize_dicom_date(study.patient_birth_date)
    dataset.PatientSex = study.patient_sex

    dataset.StudyInstanceUID = study.study_instance_uid
    dataset.StudyID = truncate_sh(study.study_id, "1")
    dataset.AccessionNumber = truncate_sh(study.accession_number, "1")
    dataset.StudyDate = study.date_str
    dataset.StudyTime = study.time_str
    dataset.ReferringPhysicianName = ""


def write_frame_of_reference(dataset, study: StudyDetails) -> None:
    """Write the Frame of Reference module."""
    dataset.FrameOfReferenceUID = study.frame_of_reference_uid
    dataset.PositionReferenceIndicator = ""


def write_series(
    dataset,
    study: StudyDetails,
    *,
    modality: str,
    series_instance_uid: str,
    series_number: int,
    description: str,
) -> None:
    """Write the series attributes. ``description`` must already fit VR LO."""
    dataset.Modality = modality
    dataset.SeriesInstanceUID = series_instance_uid
    dataset.SeriesNumber = int(series_number)
    dataset.SeriesDescription = description
    dataset.SeriesDate = study.date_str
    dataset.SeriesTime = study.time_str
    dataset.Manufacturer = "DICOMator"


def write_virtual_equipment(dataset) -> None:
    """Name the fictitious institution and station that made the object."""
    dataset.InstitutionName = "Virtual Hospital"
    dataset.StationName = "Blender"


def write_temporal_position(
    dataset,
    *,
    identifier: Optional[int],
    index: Optional[int],
    count: Optional[int],
) -> None:
    """Write the 4D phase attributes that are not ``None``."""
    if count is not None:
        dataset.NumberOfTemporalPositions = int(count)
    if index is not None:
        dataset.TemporalPositionIndex = int(index)
    if identifier is not None:
        dataset.TemporalPositionIdentifier = int(identifier)


__all__ = [
    "StudyDetails",
    "new_dicom_dataset",
    "resolve_study_details",
    "write_frame_of_reference",
    "write_patient_and_study",
    "write_series",
    "write_temporal_position",
    "write_virtual_equipment",
]
