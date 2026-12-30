"""RT Dose DICOM export helper for the DICOMator add-on.

Writes a dose grid (3-D float32 NumPy array in Gy) as a single multi-frame
DICOM RT Dose file (SOP class 1.2.840.10008.5.1.4.1.1.481.2).

Physical description
--------------------
The DICOM RT Dose storage format encodes dose as 32-bit unsigned integers
scaled by a ``DoseGridScaling`` factor:

    actual_dose_Gy = pixel_value × DoseGridScaling

The scaling factor is chosen so that the maximum dose in the grid maps to the
largest *signed* 32-bit value (2 147 483 647). The pixels are still unsigned,
but a number of RT readers load 32-bit dose as int32; keeping the top bit
clear stops their hottest voxels wrapping to negative dose, at no practical
cost in precision (the float32 source carries only 24 bits anyway).  If the grid is entirely zero the
scaling defaults to 1.0 Gy/count so the file is still valid.

The pixel data is a contiguous sequence of frames (slices) in inferior-to-
superior order, each frame stored as uint32 in row-major (C) order, matching
the ``rows × columns`` dimensions declared in the DICOM header.

Coordinate convention
---------------------
Spatial coordinates follow the same metres-to-mm conversion used throughout
DICOMator: Blender world-space units are assumed to be metres.  All DICOM
spatial attributes (``ImagePositionPatient``, ``PixelSpacing``,
``GridFrameOffsetVector``) are expressed in millimetres.
"""
from __future__ import annotations

import os
from tempfile import TemporaryDirectory, mkdtemp
import shutil
from typing import Optional, Sequence

import numpy as np
from mathutils import Vector

from . import constants as shared_constants
from .constants import (
    RTDOSE_SOP_CLASS,
    RTPLAN_SOP_CLASS,
    describe_with_suffix,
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
    write_virtual_equipment,
)


def _export_minimal_rtplan(
    output_dir: str,
    *,
    study: StudyDetails,
    series_description: str,
    series_number: int,
    phase_index: Optional[int],
    derivation_description: Optional[str] = None,
) -> tuple[str, str]:
    """Write a minimal RT Plan that the RT Dose object can reference.

    ``ReferencedRTPlanSequence`` is Type 1C for a plan-level RT Dose, so a
    companion plan object is required for strict importers. ``RTPlanGeometry``
    is set to TREATMENT_DEVICE because no structure set is referenced.

    Returns ``(sop_instance_uid, filename)``.
    """
    generate_uid = shared_constants.generate_uid

    plan_sop_instance_uid = generate_uid()
    plan = new_dicom_dataset(
        RTPLAN_SOP_CLASS,
        plan_sop_instance_uid,
        derivation_description
        or "Synthetic unapproved RT Plan generated to reference a DICOMator plan dose",
    )
    write_patient_and_study(plan, study)
    write_series(
        plan,
        study,
        modality="RTPLAN",
        series_instance_uid=generate_uid(),
        # Offset so the companion plan series does not share the dose series'
        # number within the study.
        series_number=int(series_number) + 1000,
        description=describe_with_suffix(series_description, " - RT Plan"),
    )
    write_virtual_equipment(plan)
    plan.OperatorsName = ""
    write_frame_of_reference(plan, study)

    plan.InstanceNumber = "1"
    plan.RTPlanLabel = "DICOMator"
    plan.RTPlanName = "Synthetic plan"
    plan.RTPlanDate = study.date_str
    plan.RTPlanTime = study.time_str
    plan.RTPlanGeometry = "TREATMENT_DEVICE"
    plan.ApprovalStatus = "UNAPPROVED"

    if phase_index is not None:
        filename = os.path.join(output_dir, f"Phase_{int(phase_index):03d}_RTPlan.dcm")
    else:
        filename = os.path.join(output_dir, "RTPlan.dcm")
    plan.save_as(filename, enforce_file_format=True)

    return plan_sop_instance_uid, filename


def _encode_dose_grid(source_grid: np.ndarray) -> tuple[np.ndarray, str]:
    """Return ``(uint32 frames, DoseGridScaling text)`` for a dose grid in Gy."""
    # Ensure we have a float32 array in (W, H, D) order; clamp negatives.
    dose_f32 = np.clip(source_grid, 0.0, None).astype(np.float32, copy=False)

    # Compute the linear scaling factor.  Each pixel encodes:
    #   actual_dose = pixel_value × DoseGridScaling
    #
    # DoseGridScaling has VR DS, so the factor that is written to the file is
    # limited to 16 characters and generally cannot hold the full float
    # precision of ``max_dose / max_pixel_value``.  The encoded factor is therefore
    # resolved *first* and the pixel values are derived from it, so that
    # ``pixel_value × DoseGridScaling`` reproduces the intended dose instead
    # of the un-representable ideal factor.
    max_dose = float(dose_f32.max())
    # Peak dose maps to the int32 maximum (see the module docstring).
    max_pixel_value = float(np.iinfo(np.int32).max)  # 2 147 483 647
    if max_dose > 0.0:
        dose_grid_scaling_text = format_ds(max_dose / max_pixel_value)
        dose_grid_scaling = float(dose_grid_scaling_text)
        if dose_grid_scaling <= 0.0 or max_dose / dose_grid_scaling > max_pixel_value:
            # The DS rounding went down, which would push the peak voxel past
            # the int32 range; step the last retained digit up instead.
            dose_grid_scaling_text = format_ds(dose_grid_scaling * (1.0 + 1e-9))
            dose_grid_scaling = float(dose_grid_scaling_text)
    else:
        # Grid is all-zero; use 1.0 Gy/count as a nominal scale so the
        # file round-trips correctly (all pixels remain zero).
        dose_grid_scaling_text = format_ds(1.0)
        dose_grid_scaling = 1.0

    # Encode all frames into a (D × H × W) uint32 array: transpose the
    # (W, H, D) grid so each frame is an (H, W) slice, matching the DICOM
    # row-major convention (rows first).
    # Clip before casting: float32 precision can push values a fraction
    # above max_pixel_value. The clip bound itself must be a float32 value
    # that does not exceed it: 2**31 - 1 is not representable in float32
    # and rounds up to 2**31, which would set the top bit on the peak voxels.
    safe_max_pixel = np.nextafter(np.float32(max_pixel_value), np.float32(0.0))
    if dose_grid_scaling < np.finfo(np.float32).tiny:
        # The DS scale may be smaller than the smallest float32 divisor.
        # Normalize by the representable peak before converting to counts.
        scaled = dose_f32 / np.float32(max_dose)
        scaled *= np.float32(max_dose / dose_grid_scaling)
    else:
        scaled = dose_f32 / np.float32(dose_grid_scaling)
    np.clip(scaled, np.float32(0.0), safe_max_pixel, out=scaled)
    pixel_frames = np.ascontiguousarray(
        scaled.astype("<u4").transpose(2, 1, 0)
    )
    return pixel_frames, dose_grid_scaling_text


def _publish_dose_pair(staged_files, output_dir):
    """Publish both saved objects, retaining backups if rollback itself fails."""
    destinations = [(source, os.path.join(output_dir, os.path.basename(source))) for source in staged_files]
    for _, final in destinations:
        if os.path.lexists(final) and (not os.path.isfile(final) or os.path.islink(final)):
            raise ValueError(f"RT output is not a regular file: {final}")
    backup_dir = None
    backups = []
    published = []
    try:
        for _, final in destinations:
            if os.path.lexists(final):
                if backup_dir is None:
                    backup_dir = mkdtemp(prefix=".dicomator-previous-dose-", dir=output_dir)
                backup = os.path.join(backup_dir, os.path.basename(final))
                os.replace(final, backup)
                backups.append((backup, final))
        for source, final in destinations:
            os.replace(source, final)
            published.append(final)
    except Exception as exc:
        errors = []
        backed_up = {final for _, final in backups}
        for final in published:
            if final not in backed_up:
                try:
                    os.unlink(final)
                except OSError as cleanup_exc:
                    errors.append(str(cleanup_exc))
        for backup, final in backups:
            try:
                os.replace(backup, final)
            except OSError as cleanup_exc:
                errors.append(str(cleanup_exc))
        if errors:
            # This backup is deliberately outside the staging directory, so
            # TemporaryDirectory cleanup cannot remove the prior dataset.
            raise RuntimeError(
                f"{exc}; rollback incomplete: {'; '.join(errors)}. "
                f"Prior files retained at {backup_dir or output_dir}"
            ) from exc
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    if backup_dir is not None:
        shutil.rmtree(backup_dir, ignore_errors=True)


def export_rtdose_to_dicom(
    dose_grid: np.ndarray,
    voxel_size: Sequence[float] | float,
    bbox_min: Vector,
    output_dir: str,
    *,
    study: Optional[StudyDetails] = None,
    series_description: str = "RT Dose from DICOMator",
    dose_type: str = "PHYSICAL",
    dose_summation_type: str = "PLAN",
    series_instance_uid: Optional[str] = None,
    series_number: int = 1,
    phase_index: Optional[int] = None,
    write_rtplan: bool = True,
    derivation_description: Optional[str] = None,
    **study_fields,
) -> dict[str, str]:
    """Write ``dose_grid`` to a single multi-frame DICOM RT Dose file.

    Parameters
    ----------
    dose_grid:
        Float32 array with shape ``(W, H, D)`` — width (X), height (Y),
        depth (Z slices) — in Gy.  Background voxels should be 0.0 Gy.
    voxel_size:
        Voxel edge lengths in metres; either a scalar or a 3-tuple
        ``(vx_m, vy_m, vz_m)``.
    bbox_min:
        World-space origin of the voxel grid in metres
        (``mathutils.Vector``).
    output_dir:
        Absolute path to the output directory.  Created if it does not
        exist.
    study:
        Patient, study and frame of reference to share with a co-exported CT
        or RT Structure Set. Its fields may also be given as keyword
        arguments. Patient Position is accepted but not written, because the
        RT Dose IOD does not contain it.
    series_description:
        Human-readable label placed in ``SeriesDescription``.
    dose_type:
        DICOM ``DoseType`` attribute — ``'PHYSICAL'`` or ``'EFFECTIVE'``.
    dose_summation_type:
        DICOM ``DoseSummationType`` attribute. Only ``'PLAN'`` is supported;
        fraction and beam dose require treatment geometry that DICOMator does
        not currently model.
    series_instance_uid:
        Series UID. A new one is generated if *None*.
    series_number:
        DICOM series number for this RT Dose object.
    phase_index:
        Optional 1-based phase index used in the output filename when
        exporting a 4D sequence.
    write_rtplan:
        Must remain True. A minimal companion RT Plan file is written and
        referenced via ``ReferencedRTPlanSequence``, which a plan-level RT
        Dose requires.

    Returns
    -------
    dict
        ``{'success': ...}`` on success or ``{'error': ...}`` on failure.
    """
    if not shared_constants.ensure_pydicom_available():
        return {"error": "pydicom not available"}

    try:
        study = resolve_study_details(study, study_fields)
    except ValueError as exc:
        return {"error": str(exc)}
    pydicom = shared_constants.pydicom
    generate_uid = shared_constants.generate_uid

    summation_type = str(dose_summation_type or "PLAN").upper()
    if summation_type != "PLAN":
        return {
            "error": (
                "Only PLAN DoseSummationType is supported. FRACTION and BEAM "
                "require a referenced fraction scheme and treatment beam geometry."
            )
        }
    if not write_rtplan:
        return {
            "error": (
                "PLAN dose requires a referenced RT Plan; write_rtplan=False "
                "would create a non-conformant RT Dose object"
            )
        }
    resolved_dose_type = str(dose_type or "PHYSICAL").upper()
    if resolved_dose_type not in {"PHYSICAL", "EFFECTIVE"}:
        return {"error": "dose_type must be PHYSICAL or EFFECTIVE"}

    try:
        source_grid = validate_numeric_array(dose_grid, name="dose_grid", ndim=3)
        if float(source_grid.max()) > float(np.finfo(np.float32).max):
            raise ValueError("dose_grid exceeds the float32 dose range")
        width, height, depth = source_grid.shape
        validate_dicom_pixel_size(width, height, frames=depth, bytes_per_pixel=4)
        vx_m, vy_m, vz_m = resolve_positive_voxel_size(voxel_size)
        bbox_components = [float(bbox_min.x), float(bbox_min.y), float(bbox_min.z)]
        if not all(np.isfinite(component) for component in bbox_components):
            raise ValueError("bbox_min components must be finite")
        os.makedirs(output_dir, exist_ok=True)
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        return {"error": str(exc)}

    vx_mm = vx_m * 1000.0
    vy_mm = vy_m * 1000.0
    vz_mm = vz_m * 1000.0

    # Plain floats: a mathutils.Vector is single precision, which misplaces
    # images by over 0.0001 mm once they are a few metres from the origin.
    min_x_mm, min_y_mm, min_z_mm = (component * 1000.0 for component in bbox_components)

    pixel_frames, dose_grid_scaling_text = _encode_dose_grid(source_grid)

    series_instance_uid = series_instance_uid or generate_uid()
    sop_instance_uid = generate_uid()

    try:
        staging = TemporaryDirectory(prefix=".dicomator-dose-", dir=output_dir)
    except OSError as exc:
        return {"error": f"Cannot stage RT Dose output: {exc}"}
    with staging as staged_dir:
        plan_sop_instance_uid: Optional[str] = None
        if write_rtplan:
            try:
                plan_sop_instance_uid, _plan_filename = _export_minimal_rtplan(
                    staged_dir,
                    study=study,
                    series_description=series_description,
                    series_number=series_number,
                    phase_index=phase_index,
                    derivation_description=derivation_description,
                )
            except Exception as exc:
                return {"error": f"Error saving companion RT Plan DICOM file: {exc}"}

        try:
            ds = new_dicom_dataset(
                RTDOSE_SOP_CLASS,
                sop_instance_uid,
                derivation_description or "Synthetic RT Dose voxelized from Blender geometry",
            )
            write_patient_and_study(ds, study)
            write_series(
                ds,
                study,
                modality="RTDOSE",
                series_instance_uid=series_instance_uid,
                series_number=series_number,
                description=truncate_lo(series_description, "RT Dose from DICOMator"),
            )
            write_virtual_equipment(ds)
            ds.OperatorsName = ""
            write_frame_of_reference(ds, study)

            # --- General image / multi-frame ---
            ds.InstanceNumber = "1"
            ds.ContentDate = study.date_str
            ds.ContentTime = study.time_str
            ds.ImageType = ["DERIVED", "PRIMARY", "DOSE"]
            if depth > 1:
                ds.NumberOfFrames = int(depth)
                ds.FrameIncrementPointer = pydicom.tag.Tag(0x3004, 0x000C)
                ds.GridFrameOffsetVector = format_ds_sequence(iz * vz_mm for iz in range(depth))

            # --- Image plane ---
            # ImagePositionPatient is the center of the first voxel (PS3.3
            # C.7.6.2.1.1), not the grid corner.  Offset by half a voxel so the
            # dose grid aligns with the co-exported CT/RT Structure Set.
            ds.ImagePositionPatient = format_ds_sequence((
                min_x_mm + 0.5 * vx_mm,
                min_y_mm + 0.5 * vy_mm,
                min_z_mm + 0.5 * vz_mm,
            ))
            ds.ImageOrientationPatient = format_ds_sequence((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
            ds.PixelSpacing = format_ds_sequence((vy_mm, vx_mm))
            ds.SliceThickness = format_ds(vz_mm)

            # --- Pixel dimensions ---
            ds.Rows = int(height)
            ds.Columns = int(width)
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = 32
            ds.BitsStored = 32
            ds.HighBit = 31
            ds.PixelRepresentation = 0  # unsigned

            # --- RT Dose specific ---
            ds.DoseUnits = "GY"
            ds.DoseType = resolved_dose_type
            ds.DoseSummationType = summation_type
            ds.DoseGridScaling = dose_grid_scaling_text
            if plan_sop_instance_uid is not None:
                ref_plan = shared_constants.Dataset()
                ref_plan.ReferencedSOPClassUID = RTPLAN_SOP_CLASS
                ref_plan.ReferencedSOPInstanceUID = plan_sop_instance_uid
                ds.ReferencedRTPlanSequence = [ref_plan]

            # Pixel data: all frames concatenated in slice order (C-contiguous).
            ds.PixelData = pixel_frames.tobytes()

            if phase_index is not None:
                filename = os.path.join(staged_dir, f"Phase_{int(phase_index):03d}_RTDose.dcm")
            else:
                filename = os.path.join(staged_dir, "RTDose.dcm")

            ds.save_as(filename, enforce_file_format=True)
            _publish_dose_pair((_plan_filename, filename), output_dir)
            filename = os.path.join(output_dir, os.path.basename(filename))

        except Exception as exc:
            return {"error": f"Error saving RT Dose DICOM file: {exc}"}

    return {"success": f"Successfully exported RT Dose to {filename}"}


__all__ = ["export_rtdose_to_dicom"]
