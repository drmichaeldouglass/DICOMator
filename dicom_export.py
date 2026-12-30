"""DICOM export helpers used by the DICOMator add-on."""
from __future__ import annotations

import logging
import os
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
    format_ds,
    format_ds_sequence,
    resolve_positive_voxel_size,
    truncate_lo,
    validate_dicom_pixel_size,
    validate_numeric_array,
)
from .dicom_common import (
    StudyDetails,
    new_dicom_dataset,
    resolve_study_details,
    write_frame_of_reference,
    write_patient_and_study,
    write_series,
    write_temporal_position,
    validate_temporal_position,
    write_virtual_equipment,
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


def _encode_voxel_grid(
    source_grid: np.ndarray, modality: str, direct_hu: bool, pet_units: str, pet_duration_s: float,
) -> tuple[np.ndarray, str, float]:
    """Return ``(stored values, rescale slope, PET peak)`` for one image series."""
    if modality == "PT":
        if pet_units not in {"CNTS", "BQML", "GML"} or source_grid.min() < 0:
            raise ValueError("Expected nonnegative PET data in CNTS, BQML or GML")
        if not 0.001 <= pet_duration_s <= 86400:
            raise ValueError("Invalid PET acquisition duration")
        slope = "1"
        peak = float(source_grid.max())
        fractional = source_grid.dtype.kind == "f" and np.any(source_grid != np.rint(source_grid))
        if peak and (peak > 65535 or pet_units != "CNTS" or fractional):
            slope = format_ds(peak / 65535)
            if float(slope) <= 0:
                raise ValueError("PET scale is too small")
        encoded = np.rint(source_grid.astype(np.float64) / float(slope))
        return np.clip(encoded, 0, 65535).astype("<u2"), slope, peak
    if modality == "MR":
        if source_grid.max() > 65535:
            raise ValueError("MR magnitude exceeds the unsigned 16-bit range")
        return source_grid, "1", 0.0  # Convert one MR slice at a time to bound peak memory.
    if direct_hu:
        # Clip before casting so values outside int16 cannot wrap around.
        lower, upper = MIN_HU_VALUE, MAX_HU_VALUE
        if source_grid.dtype.kind in "iu":
            limits = np.iinfo(source_grid.dtype)
            lower, upper = max(lower, limits.min), min(upper, limits.max)
        clipped = np.clip(source_grid, lower, upper)
        if np.issubdtype(clipped.dtype, np.floating):
            np.rint(clipped, out=clipped)
        return clipped.astype(np.int16, copy=False), "1", 0.0
    occupancy = np.where(source_grid > 0, DEFAULT_DENSITY, AIR_DENSITY)
    return occupancy.astype(np.int16, copy=False), "1", 0.0


def _write_mr_acquisition(dataset, mr_weighting: Optional[str]) -> None:
    """Write MR Image module (PS3.3 C.8.3.1) Type 1/2 attributes.

    Spin-echo parameters representative of the selected weighting preset make
    the metadata match the intensities.
    """
    sequence = MR_SEQUENCE_PARAMETERS.get(mr_weighting, MR_SEQUENCE_PARAMETERS[MODALITY_MRI_T1])
    dataset.ScanningSequence = {"FLAIR": ["IR", "SE"], "DWI": ["EP", "SE"]}.get(mr_weighting, "SE")
    if mr_weighting == "FLAIR":
        dataset.InversionTime = "2500"
    if mr_weighting in {"FLAIR", "DWI", "T1C"}:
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


def _write_pet_image(
    dataset, *, units: str, duration_s: float, slope: str, peak: float, image_index: int, num_slices: int,
) -> None:
    """Write the PET Series, Isotope and Image module attributes."""
    dataset.ImageType = ["DERIVED", "PRIMARY"]
    dataset.SeriesType = ["STATIC", "IMAGE"]
    dataset.Units = units
    if units == "GML":
        dataset.SUVType = "BW"
    dataset.CollimatorType = "NONE"
    dataset.PatientOrientationCodeSequence = []
    dataset.PatientGantryRelationshipCodeSequence = []
    dataset.CountsSource = "EMISSION"
    dataset.NumberOfSlices = num_slices
    dataset.ImageIndex = image_index
    dataset.DecayCorrection = "NONE"
    dataset.CorrectedImage = ""
    dataset.RadiopharmaceuticalInformationSequence = []
    dataset.FrameReferenceTime = "0"
    dataset.ActualFrameDuration = round(1000 * duration_s)
    dataset.RescaleIntercept = "0"
    dataset.RescaleSlope = slope
    dataset.WindowCenter = format_ds(peak / 2)
    dataset.WindowWidth = format_ds(max(1.0, peak))


def export_voxel_grid_to_dicom_iter(
    voxel_grid: np.ndarray,
    voxel_size: Sequence[float] | float,
    output_dir: str,
    bbox_min: Vector,
    *,
    study: Optional[StudyDetails] = None,
    series_description: str = "CT Series from DICOMator",
    direct_hu: bool = False,
    dicom_modality: str = "CT",
    pet_units: str = "CNTS",
    pet_duration_s: float = 1.0,
    mr_weighting: Optional[str] = None,
    series_instance_uid: Optional[str] = None,
    series_number: int = 1,
    temporal_position_identifier: Optional[int] = None,
    number_of_temporal_positions: Optional[int] = None,
    phase_index: Optional[int] = None,
    temporal_position_index: Optional[int] = None,
    derivation_description: Optional[str] = None,
    **study_fields,
) -> ExportGenerator:
    """Export ``voxel_grid`` to DICOM slices, yielding per-slice progress.

    Yields ``(slices_written, total_slices)`` after each slice and returns the
    result dict (``{'success': ...}`` or ``{'error': ...}``).

    CT alone uses direct_hu. MR takes magnitude values and PT takes native
    units (CNTS, BQML or body-weight SUV in GML) with series-wide scaling.
    ``mr_weighting`` selects the emitted MR acquisition parameters (TR/TE,
    echo train) so the metadata matches the T1/T2 intensity preset;
    ``study`` holds the patient, study and frame of reference to share with
    co-exported objects. Its fields may also be given as keyword arguments.
    """
    if not shared_constants.ensure_pydicom_available():
        return {'error': 'pydicom not available'}

    try:
        study = resolve_study_details(study, study_fields)
        temporal_position_identifier, number_of_temporal_positions = validate_temporal_position(
            temporal_position_identifier, temporal_position_index, number_of_temporal_positions
        )
    except ValueError as exc:
        return {'error': str(exc)}
    pydicom = shared_constants.pydicom
    generate_uid = shared_constants.generate_uid

    modality = str(dicom_modality or "CT").upper()
    if modality not in {"CT", "MR", "PT"}:
        modality = "CT"

    try:
        source_grid = validate_numeric_array(voxel_grid, name="voxel_grid", ndim=3)
        validate_dicom_pixel_size(*source_grid.shape[:2], bytes_per_pixel=2)
        if modality == "PT" and source_grid.shape[2] > 65535:
            raise ValueError("PET NumberOfSlices and ImageIndex cannot exceed 65535")
        vx_m, vy_m, vz_m = resolve_positive_voxel_size(voxel_size)
        bbox_components = [float(bbox_min.x), float(bbox_min.y), float(bbox_min.z)]
        if not all(np.isfinite(component) for component in bbox_components):
            raise ValueError("bbox_min components must be finite")
        os.makedirs(output_dir, exist_ok=True)
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        return {'error': str(exc)}

    num_slices = source_grid.shape[2]
    try:
        stored_grid, slope, peak = _encode_voxel_grid(source_grid, modality, direct_hu, pet_units, pet_duration_s)
    except ValueError as exc:
        return {'error': str(exc)}
    vx_mm, vy_mm, vz_mm = vx_m * 1000.0, vy_m * 1000.0, vz_m * 1000.0

    # Plain floats: a mathutils.Vector is single precision, which misplaces
    # images by over 0.0001 mm once they are a few metres from the origin.
    min_x_mm, min_y_mm, min_z_mm = (component * 1000.0 for component in bbox_components)

    series_instance_uid = series_instance_uid or generate_uid()
    derivation = derivation_description or f"Synthetic {modality} image voxelized from Blender geometry"

    slice_sop_instance_uids: list[str] = []
    storage_uid = {
        "CT": pydicom.uid.CTImageStorage,
        "MR": pydicom.uid.MRImageStorage,
        "PT": pydicom.uid.PositronEmissionTomographyImageStorage,
    }[modality]

    for index in range(num_slices):
        slice_data = stored_grid[:, :, index]
        try:
            sop_instance_uid = generate_uid()
            slice_sop_instance_uids.append(sop_instance_uid)
            dataset = new_dicom_dataset(storage_uid, sop_instance_uid, derivation)
            dataset.ImageType = (
                ['DERIVED', 'PRIMARY', 'AXIAL']
                if modality == "CT"
                else ['DERIVED', 'PRIMARY', 'OTHER']
            )
            write_patient_and_study(dataset, study)
            dataset.PatientPosition = str(study.patient_position)
            write_frame_of_reference(dataset, study)
            write_series(
                dataset,
                study,
                modality=modality,
                series_instance_uid=series_instance_uid,
                series_number=series_number,
                description=truncate_lo(series_description, "DICOMator Export"),
            )
            write_temporal_position(
                dataset,
                identifier=temporal_position_identifier,
                index=temporal_position_index,
                count=number_of_temporal_positions,
            )

            if modality == "CT":
                # KVP is Type 2 in the CT Image module (PS3.3 C.8.2.1);
                # validators flag its absence. 120 kVp is a typical setting.
                dataset.KVP = '120'
            elif modality == "MR":
                _write_mr_acquisition(dataset, mr_weighting)
            dataset.InstitutionName = 'Virtual Hospital'
            dataset.StationName = 'Blender'

            dataset.InstanceNumber = index + 1
            dataset.AcquisitionNumber = int(phase_index or 1)
            dataset.ContentDate = study.date_str
            dataset.ContentTime = study.time_str
            dataset.AcquisitionDate = study.date_str
            dataset.AcquisitionTime = study.time_str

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
                _write_pet_image(
                    dataset,
                    units=pet_units,
                    duration_s=pet_duration_s,
                    slope=slope,
                    peak=peak,
                    image_index=index + 1,
                    num_slices=num_slices,
                )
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
    study: Optional[StudyDetails] = None,
    series_description: str = "DRR from DICOMator",
    pixel_spacing_mm: Optional[Sequence[float]] = None,
    image_position_patient: Optional[Sequence[float]] = None,
    image_orientation_patient: Optional[Sequence[float]] = None,
    series_instance_uid: Optional[str] = None,
    series_number: int = 1,
    instance_number: int = 1,
    temporal_position_identifier: Optional[int] = None,
    temporal_position_index: Optional[int] = None,
    number_of_temporal_positions: Optional[int] = None,
    derivation_description: Optional[str] = None,
    **study_fields,
) -> dict[str, str]:
    """Export a single DRR projection image to DICOM secondary capture.

    ``study`` is described in :func:`export_voxel_grid_to_dicom_iter`.
    """

    if not shared_constants.ensure_pydicom_available():
        return {'error': 'pydicom not available'}

    try:
        study = resolve_study_details(study, study_fields)
        temporal_position_identifier, number_of_temporal_positions = validate_temporal_position(
            temporal_position_identifier, temporal_position_index, number_of_temporal_positions
        )
    except ValueError as exc:
        return {'error': str(exc)}
    pydicom = shared_constants.pydicom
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
            cosine = np.array(orientation).reshape(2, 3)
            if not np.allclose(cosine @ cosine.T, np.eye(2), rtol=0, atol=1e-5):
                raise ValueError("image_orientation_patient must contain orthonormal directions")
        else:
            orientation = None
        os.makedirs(output_dir, exist_ok=True)
    except (TypeError, ValueError, OSError) as exc:
        return {'error': str(exc)}

    if image_2d.dtype.kind in "iu":
        upper = min(65535, np.iinfo(image_2d.dtype).max)
        image_2d = np.clip(image_2d, 0, upper).astype("<u2", copy=False)
    else:
        image_2d = np.rint(np.clip(image_2d, 0, 65535)).astype("<u2", copy=False)

    series_instance_uid = series_instance_uid or generate_uid()

    try:
        dataset = new_dicom_dataset(
            pydicom.uid.SecondaryCaptureImageStorage,
            generate_uid(),
            derivation_description or 'Digital radiograph reconstruction from voxelized Blender geometry',
        )
        dataset.ImageType = ['DERIVED', 'PRIMARY', 'DRR']
        dataset.ConversionType = 'SYN'
        write_patient_and_study(dataset, study)
        dataset.PatientPosition = str(study.patient_position)
        write_frame_of_reference(dataset, study)
        write_series(
            dataset,
            study,
            modality='OT',
            series_instance_uid=series_instance_uid,
            series_number=series_number,
            description=truncate_lo(series_description, "DRR from DICOMator"),
        )
        write_virtual_equipment(dataset)
        write_temporal_position(
            dataset,
            identifier=temporal_position_identifier,
            index=temporal_position_index,
            count=number_of_temporal_positions,
        )
        dataset.BurnedInAnnotation = 'NO'

        dataset.InstanceNumber = int(instance_number)
        dataset.AcquisitionNumber = int(temporal_position_identifier or 1)
        dataset.ContentDate = study.date_str
        dataset.ContentTime = study.time_str
        dataset.AcquisitionDate = study.date_str
        dataset.AcquisitionTime = study.time_str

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
