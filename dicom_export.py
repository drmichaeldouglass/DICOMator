"""DICOM export helpers used by the DICOMator add-on."""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Callable, Generator, Optional, Sequence

import numpy as np
from mathutils import Vector

from . import constants as shared_constants
from .constants import (
    AIR_DENSITY,
    DEFAULT_DENSITY,
    MAX_HU_VALUE,
    MIN_HU_VALUE,
    MODALITY_MRI_T1,
    MR_SEQUENCE_PARAMETERS,
    apply_synthetic_metadata,
    format_ds,
    format_ds_sequence,
    normalize_dicom_date,
    resolve_positive_voxel_size,
    truncate_lo,
    truncate_pn,
    truncate_sh,
    validate_dicom_pixel_size,
    validate_numeric_array,
)

LOGGER = logging.getLogger(__name__)

SliceProgressCallback = Optional[Callable[[int, int], None]]
ExportGenerator = Generator[tuple[int, int], None, dict]

#: Patient-axis direction letters for the +/- ends of X, Y and Z (DICOM LPS:
#: +X towards the patient's left, +Y posterior, +Z head).
_PATIENT_DIRECTION_CODES = (("L", "R"), ("P", "A"), ("H", "F"))


def _patient_orientation_codes(orientation: Optional[Sequence[float]]) -> list[str] | str:
    """Return Patient Orientation (0020,0020) for an image orientation.

    Each of the row and column directions is described by up to three
    anatomical letters, strongest component first (e.g. ``L`` or ``LP`` for an
    oblique direction). Returns an empty value when the orientation is unknown,
    which the Type 2C attribute permits.
    """

    if orientation is None:
        return ''
    codes = []
    for vector in (orientation[:3], orientation[3:]):
        ranked = sorted(range(3), key=lambda axis: -abs(float(vector[axis])))
        letters = "".join(
            _PATIENT_DIRECTION_CODES[axis][0 if float(vector[axis]) > 0.0 else 1]
            for axis in ranked
            if abs(float(vector[axis])) > 1e-3
        )
        codes.append(letters)
    if not all(codes):
        return ''
    return codes


def export_voxel_grid_to_dicom(
    voxel_grid: np.ndarray,
    voxel_size: Sequence[float] | float,
    output_dir: str,
    bbox_min: Vector,
    *,
    progress_callback: SliceProgressCallback = None,
    **kwargs,
) -> dict[str, str]:
    """Export ``voxel_grid`` to a folder of DICOM slices.

    Blocking wrapper around :func:`export_voxel_grid_to_dicom_iter`; see that
    function for the keyword arguments.
    """
    generator = export_voxel_grid_to_dicom_iter(voxel_grid, voxel_size, output_dir, bbox_min, **kwargs)
    while True:
        try:
            current, total = next(generator)
        except StopIteration as stop:
            return stop.value
        if progress_callback:
            progress_callback(current, total)


def export_voxel_grid_to_dicom_iter(
    voxel_grid: np.ndarray,
    voxel_size: Sequence[float] | float,
    output_dir: str,
    bbox_min: Vector,
    *,
    patient_name: str = "Anonymous",
    patient_id: str = "12345678",
    patient_sex: str = "M",
    patient_birth_date: str = "",
    series_description: str = "CT Series from DICOMator",
    direct_hu: bool = False,
    patient_position: str = "HFS",
    dicom_modality: str = "CT",
    pet_units: str = "CNTS",
    pet_duration_s: float = 1.0,
    mr_weighting: Optional[str] = None,
    study_id: str = "1",
    accession_number: str = "1",
    study_datetime: Optional[datetime] = None,
    study_instance_uid: Optional[str] = None,
    frame_of_reference_uid: Optional[str] = None,
    series_instance_uid: Optional[str] = None,
    series_number: int = 1,
    temporal_position_identifier: Optional[int] = None,
    number_of_temporal_positions: Optional[int] = None,
    phase_index: Optional[int] = None,
    temporal_position_index: Optional[int] = None,
    derivation_description: Optional[str] = None,
) -> ExportGenerator:
    """Export ``voxel_grid`` to DICOM slices, yielding per-slice progress.

    Yields ``(slices_written, total_slices)`` after each slice and returns the
    result dict (``{'success': ...}`` or ``{'error': ...}``).

    CT alone uses direct_hu. MR takes magnitude values and PT takes native
    units (CNTS, BQML or body-weight SUV in GML) with series-wide scaling.
    ``mr_weighting`` selects the emitted MR acquisition parameters (TR/TE,
    echo train) so the metadata matches the T1/T2 intensity preset;
    ``study_datetime`` lets callers share one timestamp across co-exported
    series so Study/Series/Content times agree between objects.
    """
    if not shared_constants.ensure_pydicom_available():
        return {'error': 'pydicom not available'}

    pydicom = shared_constants.pydicom
    Dataset = shared_constants.Dataset
    FileDataset = shared_constants.FileDataset
    generate_uid = shared_constants.generate_uid

    modality = str(dicom_modality or "CT").upper()
    if modality not in {"CT", "MR", "PT"}:
        modality = "CT"

    try:
        source_grid = validate_numeric_array(voxel_grid, name="voxel_grid", ndim=3)
        validate_dicom_pixel_size(*source_grid.shape[:2], bytes_per_pixel=2)
        vx_m, vy_m, vz_m = resolve_positive_voxel_size(voxel_size)
        bbox_components = [float(bbox_min.x), float(bbox_min.y), float(bbox_min.z)]
        if not all(np.isfinite(component) for component in bbox_components):
            raise ValueError("bbox_min components must be finite")
        os.makedirs(output_dir, exist_ok=True)
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        return {'error': str(exc)}

    current_datetime = study_datetime or datetime.now()
    date_str = current_datetime.strftime('%Y%m%d')
    time_str = current_datetime.strftime('%H%M%S.%f')

    num_slices = source_grid.shape[2]
    slope = "1"
    if modality == "PT":
        if pet_units not in {"CNTS", "BQML", "GML"} or source_grid.min() < 0:
            return {"error": "Expected nonnegative PET data in CNTS, BQML or GML"}
        if not 0.001 <= pet_duration_s <= 86400:
            return {"error": "Invalid PET acquisition duration"}
        peak = float(source_grid.max())
        fractional = source_grid.dtype.kind == "f" and np.any(source_grid != np.rint(source_grid))
        if peak and (peak > 65535 or pet_units != "CNTS" or fractional):
            slope = format_ds(peak / 65535)
            if float(slope) <= 0:
                return {"error": "PET scale is too small"}
        encoded = np.rint(source_grid.astype(np.float64) / float(slope))
        hu_grid = np.clip(encoded, 0, 65535).astype("<u2")
        del encoded
    elif modality == "MR":
        if source_grid.max() > 65535:
            return {"error": "MR magnitude exceeds the unsigned 16-bit range"}
        hu_grid = source_grid  # Convert one MR slice at a time to bound peak memory.
    elif direct_hu:
        # Clip before casting so values outside int16 cannot wrap around.
        clipped = np.clip(source_grid, MIN_HU_VALUE, MAX_HU_VALUE)
        if np.issubdtype(clipped.dtype, np.floating):
            np.rint(clipped, out=clipped)
        hu_grid = clipped.astype(np.int16, copy=False)
        del clipped
    else:
        hu_grid = np.where(source_grid > 0, DEFAULT_DENSITY, AIR_DENSITY).astype(
            np.int16, copy=False
        )
    vx_mm, vy_mm, vz_mm = vx_m * 1000.0, vy_m * 1000.0, vz_m * 1000.0

    # Plain floats: a mathutils.Vector is single precision, which misplaces
    # images by over 0.0001 mm once they are a few metres from the origin.
    min_x_mm, min_y_mm, min_z_mm = (component * 1000.0 for component in bbox_components)

    study_instance_uid = study_instance_uid or generate_uid()
    frame_of_reference_uid = frame_of_reference_uid or generate_uid()
    series_instance_uid = series_instance_uid or generate_uid()

    common_metadata = {
        'study_instance_uid': study_instance_uid,
        'frame_of_reference_uid': frame_of_reference_uid,
        'series_instance_uid': series_instance_uid,
        'series_number': series_number,
        'series_description': truncate_lo(series_description, "DICOMator Export"),
        'patient_name': truncate_pn(patient_name, "Anonymous"),
        'patient_id': truncate_lo(patient_id, "12345678"),
        'patient_sex': patient_sex,
        'date_str': date_str,
        'time_str': time_str,
    }

    slice_sop_instance_uids: list[str] = []
    storage_uid = {
        "CT": pydicom.uid.CTImageStorage,
        "MR": pydicom.uid.MRImageStorage,
        "PT": pydicom.uid.PositronEmissionTomographyImageStorage,
    }[modality]

    for index in range(num_slices):
        slice_data = hu_grid[:, :, index]
        try:
            file_meta = Dataset()
            file_meta.MediaStorageSOPClassUID = storage_uid
            sop_instance_uid = generate_uid()
            file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
            slice_sop_instance_uids.append(sop_instance_uid)
            file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
            file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

            dataset = FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
            dataset.ImageType = (
                ['DERIVED', 'PRIMARY', 'AXIAL']
                if modality == "CT"
                else ['DERIVED', 'PRIMARY', 'OTHER']
            )
            dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
            dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
            apply_synthetic_metadata(
                dataset,
                derivation_description
                or f"Synthetic {modality} image voxelized from Blender geometry",
            )

            dataset.PatientName = common_metadata['patient_name']
            dataset.PatientID = common_metadata['patient_id']
            dataset.PatientBirthDate = normalize_dicom_date(patient_birth_date)
            dataset.PatientSex = common_metadata['patient_sex']
            dataset.PatientPosition = str(patient_position)

            dataset.StudyInstanceUID = common_metadata['study_instance_uid']
            dataset.FrameOfReferenceUID = common_metadata['frame_of_reference_uid']
            dataset.PositionReferenceIndicator = ''
            dataset.StudyID = truncate_sh(study_id, '1')
            dataset.AccessionNumber = truncate_sh(accession_number, '1')
            dataset.StudyDate = common_metadata['date_str']
            dataset.StudyTime = common_metadata['time_str']
            dataset.ReferringPhysicianName = ''

            dataset.SeriesInstanceUID = common_metadata['series_instance_uid']
            dataset.SeriesNumber = common_metadata['series_number']
            dataset.SeriesDescription = common_metadata['series_description']
            dataset.SeriesDate = common_metadata['date_str']
            dataset.SeriesTime = common_metadata['time_str']

            if number_of_temporal_positions is not None:
                dataset.NumberOfTemporalPositions = int(number_of_temporal_positions)
            if temporal_position_index is not None:
                dataset.TemporalPositionIndex = int(temporal_position_index)
            if temporal_position_identifier is not None:
                dataset.TemporalPositionIdentifier = int(temporal_position_identifier)

            dataset.Modality = modality
            if modality == "CT":
                # KVP is Type 2 in the CT Image module (PS3.3 C.8.2.1);
                # validators flag its absence. 120 kVp is a typical setting.
                dataset.KVP = '120'
            if modality == "MR":
                # MR Image module (PS3.3 C.8.3.1) Type 1/2 attributes using
                # spin-echo parameters representative of the selected T1/T2
                # weighting preset so the metadata matches the intensities.
                sequence = MR_SEQUENCE_PARAMETERS.get(
                    mr_weighting, MR_SEQUENCE_PARAMETERS[MODALITY_MRI_T1]
                )
                dataset.ScanningSequence = {"FLAIR": ["IR","SE"], "DWI": ["EP","SE"]}.get(mr_weighting,"SE")
                if mr_weighting == "FLAIR":
                    dataset.InversionTime = "2500"
                if mr_weighting in {"FLAIR","DWI","T1C"}:
                    dataset.ProtocolName = f"Synthetic {mr_weighting} contrast"
                dataset.SequenceVariant = sequence['SequenceVariant']
                dataset.ScanOptions = ''
                dataset.MRAcquisitionType = '3D'
                dataset.RepetitionTime = sequence['RepetitionTime']
                dataset.EchoTime = sequence['EchoTime']
                dataset.EchoTrainLength = sequence['EchoTrainLength']
                dataset.EchoNumbers = '1'
                dataset.ImagedNucleus = '1H'
                dataset.MagneticFieldStrength = '1.5'
            dataset.Manufacturer = 'DICOMator'
            dataset.InstitutionName = 'Virtual Hospital'
            dataset.StationName = 'Blender'

            dataset.InstanceNumber = index + 1
            dataset.AcquisitionNumber = int(phase_index or 1)
            dataset.ContentDate = common_metadata['date_str']
            dataset.ContentTime = common_metadata['time_str']
            dataset.AcquisitionDate = common_metadata['date_str']
            dataset.AcquisitionTime = common_metadata['time_str']

            # Per DICOM PS3.3 C.7.6.2.1.1, ImagePositionPatient is the center
            # of the first transmitted voxel, not the grid corner.
            slice_z_center_mm = min_z_mm + (index + 0.5) * vz_mm
            dataset.ImagePositionPatient = format_ds_sequence((
                min_x_mm + 0.5 * vx_mm,
                min_y_mm + 0.5 * vy_mm,
                slice_z_center_mm,
            ))
            dataset.ImageOrientationPatient = format_ds_sequence(
                (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            )
            dataset.SliceLocation = format_ds(slice_z_center_mm)
            dataset.SliceThickness = format_ds(vz_mm)
            dataset.SpacingBetweenSlices = format_ds(vz_mm)

            if modality == "MR":
                slice_data = np.rint(np.maximum(slice_data.astype(float), 0))
            pixel_array = slice_data.T.astype("<i2" if modality == "CT" else "<u2", copy=False)
            rows, cols = pixel_array.shape
            dataset.SamplesPerPixel = 1
            dataset.PhotometricInterpretation = 'MONOCHROME2'
            dataset.Rows = int(rows)
            dataset.Columns = int(cols)
            dataset.PixelSpacing = format_ds_sequence((vy_mm, vx_mm))
            dataset.BitsAllocated = 16
            dataset.BitsStored = 16
            dataset.HighBit = 15
            dataset.PixelRepresentation = int(modality == "CT")
            if modality == "CT":
                # Rescale attributes belong to the CT Image module; the MR
                # Image IOD does not include them.
                dataset.RescaleIntercept = format_ds(0.0)
                dataset.RescaleSlope = format_ds(1.0)
                dataset.RescaleType = 'HU'
            if modality == "PT":
                dataset.ImageType = ["DERIVED", "PRIMARY"]
                dataset.SeriesType = ["STATIC", "IMAGE"]
                dataset.Units = pet_units
                if pet_units == "GML":
                    dataset.SUVType = "BW"
                dataset.CollimatorType = "NONE"
                dataset.PatientOrientationCodeSequence = []
                dataset.PatientGantryRelationshipCodeSequence = []
                dataset.CountsSource = "EMISSION"
                dataset.NumberOfSlices = num_slices
                dataset.ImageIndex = index + 1
                dataset.DecayCorrection = "NONE"
                dataset.CorrectedImage = ""
                dataset.RadiopharmaceuticalInformationSequence = []
                dataset.FrameReferenceTime = "0"
                dataset.ActualFrameDuration = round(1000 * pet_duration_s)
                dataset.RescaleIntercept = "0"
                dataset.RescaleSlope = slope
                dataset.WindowCenter = format_ds(peak / 2)
                dataset.WindowWidth = format_ds(max(1.0, peak))
            elif modality == "MR":
                dataset.WindowCenter = 128
                dataset.WindowWidth = 256
            else:
                dataset.WindowCenter = 40
                dataset.WindowWidth = 400
            dataset.PixelData = pixel_array.tobytes()

            if phase_index is not None:
                filename = os.path.join(output_dir, f"Phase_{int(phase_index):03d}_{modality}_Slice_{index + 1:04d}.dcm")
            else:
                filename = os.path.join(output_dir, f"{modality}_Slice_{index + 1:04d}.dcm")

            dataset.save_as(filename, enforce_file_format=True)

            yield index + 1, num_slices
        except Exception as exc:  # pragma: no cover - Blender runtime feedback
            # The operator surfaces the returned message in the UI; log the
            # traceback as well so the console keeps enough detail to debug a
            # write failure (a full disk, a revoked permission, ...).
            LOGGER.exception("Error saving DICOM file for slice %d", index + 1)
            return {'error': f"Error saving DICOM file for slice {index + 1}: {exc}"}

    return {
        'success': f"Successfully exported {num_slices} DICOM slices to {output_dir}",
        'sop_class_uid': str(storage_uid),
        'sop_instance_uids': slice_sop_instance_uids,
    }


def export_projection_to_dicom(
    projection_image: np.ndarray,
    output_dir: str,
    *,
    filename: str = "DRR_Image_0001.dcm",
    patient_name: str = "Anonymous",
    patient_id: str = "12345678",
    patient_sex: str = "M",
    patient_birth_date: str = "",
    patient_position: str = "HFS",
    series_description: str = "DRR from DICOMator",
    study_id: str = "1",
    accession_number: str = "1",
    study_datetime: Optional[datetime] = None,
    pixel_spacing_mm: Optional[Sequence[float]] = None,
    image_position_patient: Optional[Sequence[float]] = None,
    image_orientation_patient: Optional[Sequence[float]] = None,
    study_instance_uid: Optional[str] = None,
    frame_of_reference_uid: Optional[str] = None,
    series_instance_uid: Optional[str] = None,
    series_number: int = 1,
    instance_number: int = 1,
    temporal_position_identifier: Optional[int] = None,
    temporal_position_index: Optional[int] = None,
    number_of_temporal_positions: Optional[int] = None,
    derivation_description: Optional[str] = None,
) -> dict[str, str]:
    """Export a single DRR projection image to DICOM secondary capture."""

    if not shared_constants.ensure_pydicom_available():
        return {'error': 'pydicom not available'}

    pydicom = shared_constants.pydicom
    Dataset = shared_constants.Dataset
    FileDataset = shared_constants.FileDataset
    generate_uid = shared_constants.generate_uid

    try:
        image_2d = validate_numeric_array(
            projection_image,
            name="projection_image",
            ndim=2,
        )
        validate_dicom_pixel_size(image_2d.shape[1], image_2d.shape[0], bytes_per_pixel=2)
        if pixel_spacing_mm is not None:
            if len(pixel_spacing_mm) != 2:
                raise ValueError("pixel_spacing_mm must contain two values")
            spacing = [float(value) for value in pixel_spacing_mm]
            if not all(np.isfinite(value) and value > 0.0 for value in spacing):
                raise ValueError("pixel_spacing_mm values must be finite and greater than zero")
        else:
            spacing = None
        if image_position_patient is not None:
            if len(image_position_patient) != 3:
                raise ValueError("image_position_patient must contain three values")
            position = [float(value) for value in image_position_patient]
            if not all(np.isfinite(value) for value in position):
                raise ValueError("image_position_patient values must be finite")
        else:
            position = None
        if image_orientation_patient is not None:
            if len(image_orientation_patient) != 6:
                raise ValueError("image_orientation_patient must contain six values")
            orientation = [float(value) for value in image_orientation_patient]
            if not all(np.isfinite(value) for value in orientation):
                raise ValueError("image_orientation_patient values must be finite")
        else:
            orientation = None
        os.makedirs(output_dir, exist_ok=True)
    except (TypeError, ValueError, OSError) as exc:
        return {'error': str(exc)}

    if image_2d.dtype != np.uint16:
        image_2d = np.clip(image_2d, 0, 65535).astype(np.uint16, copy=False)

    current_datetime = study_datetime or datetime.now()
    date_str = current_datetime.strftime('%Y%m%d')
    time_str = current_datetime.strftime('%H%M%S.%f')

    study_instance_uid = study_instance_uid or generate_uid()
    frame_of_reference_uid = frame_of_reference_uid or generate_uid()
    series_instance_uid = series_instance_uid or generate_uid()

    try:
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

        dataset = FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
        dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
        dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        dataset.ImageType = ['DERIVED', 'PRIMARY', 'DRR']
        dataset.ConversionType = 'SYN'
        apply_synthetic_metadata(
            dataset,
            derivation_description
            or 'Digital radiograph reconstruction from voxelized Blender geometry',
        )

        dataset.PatientName = truncate_pn(patient_name, "Anonymous")
        dataset.PatientID = truncate_lo(patient_id, "12345678")
        dataset.PatientBirthDate = normalize_dicom_date(patient_birth_date)
        dataset.PatientSex = patient_sex
        dataset.PatientPosition = str(patient_position)

        dataset.StudyInstanceUID = study_instance_uid
        dataset.FrameOfReferenceUID = frame_of_reference_uid
        dataset.PositionReferenceIndicator = ''
        dataset.StudyID = truncate_sh(study_id, '1')
        dataset.AccessionNumber = truncate_sh(accession_number, '1')
        dataset.StudyDate = date_str
        dataset.StudyTime = time_str
        dataset.ReferringPhysicianName = ''

        dataset.SeriesInstanceUID = series_instance_uid
        dataset.SeriesNumber = int(series_number)
        dataset.SeriesDescription = truncate_lo(series_description, "DRR from DICOMator")
        dataset.SeriesDate = date_str
        dataset.SeriesTime = time_str

        if number_of_temporal_positions is not None:
            dataset.NumberOfTemporalPositions = int(number_of_temporal_positions)
        if temporal_position_index is not None:
            dataset.TemporalPositionIndex = int(temporal_position_index)
        if temporal_position_identifier is not None:
            dataset.TemporalPositionIdentifier = int(temporal_position_identifier)

        dataset.Modality = 'OT'
        dataset.Manufacturer = 'DICOMator'
        dataset.InstitutionName = 'Virtual Hospital'
        dataset.StationName = 'Blender'
        dataset.BurnedInAnnotation = 'NO'

        dataset.InstanceNumber = int(instance_number)
        dataset.AcquisitionNumber = int(temporal_position_identifier or 1)
        dataset.ContentDate = date_str
        dataset.ContentTime = time_str
        dataset.AcquisitionDate = date_str
        dataset.AcquisitionTime = time_str

        if position is not None:
            dataset.ImagePositionPatient = format_ds_sequence(position)
        # Patient Orientation is Type 2C in the Secondary Capture IOD, which has
        # no Image Plane module: required (possibly empty) for every DRR.
        dataset.PatientOrientation = _patient_orientation_codes(orientation)
        if orientation is not None:
            dataset.ImageOrientationPatient = format_ds_sequence(orientation)
        if spacing is not None:
            dataset.PixelSpacing = format_ds_sequence(spacing)

        rows, cols = image_2d.shape
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = 'MONOCHROME2'
        dataset.Rows = int(rows)
        dataset.Columns = int(cols)
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 0
        dataset.RescaleIntercept = format_ds(0.0)
        dataset.RescaleSlope = format_ds(1.0)
        # Rescale Type is Type 1C in the Modality LUT module whenever Rescale
        # Intercept is present; DRR pixel values carry no physical unit.
        dataset.RescaleType = 'US'

        # A temporal DRR uses one physical intensity scale. A separate VOI
        # window per phase would undo that mapping in a DICOM viewer.
        image_min, image_max = 0, 65535
        if (number_of_temporal_positions or 1) <= 1:
            low, high = int(image_2d.min()), int(image_2d.max())
            if low < high:
                image_min, image_max = low, high
        # Inclusive integer input range for DICOM's default LINEAR VOI.
        dataset.WindowCenter = (image_min + image_max + 1) / 2
        dataset.WindowWidth = image_max - image_min + 1
        dataset.PixelData = image_2d.tobytes()

        safe_filename = os.path.basename(str(filename))
        if not safe_filename:
            return {'error': 'filename must not be empty'}
        output_path = os.path.join(output_dir, safe_filename)
        dataset.save_as(output_path, enforce_file_format=True)
    except Exception as exc:  # pragma: no cover - Blender runtime feedback
        return {'error': f"Error saving DRR DICOM file: {exc}"}

    return {'success': f"Successfully exported DRR image to {output_dir}"}


__all__ = [
    "export_projection_to_dicom",
    "export_voxel_grid_to_dicom",
    "export_voxel_grid_to_dicom_iter",
]
