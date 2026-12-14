"""Operator definitions for the DICOMator add-on.

The export operator runs modally: the heavy pipeline stages (voxelization,
slice writing, DRR projection, contour extraction) are generators that yield
progress, and a window-manager timer drains them in small time slices so the
Blender UI stays responsive and the export can be cancelled with ESC.
"""
from __future__ import annotations

import math
import os
import shutil
import time
import uuid
from datetime import datetime
from functools import partial
from types import SimpleNamespace
from typing import Generator, Iterable, Sequence

import bpy
import numpy as np
from bpy.types import Operator
from mathutils import Vector

from .artifacts import (
    add_bias_field_shading,
    add_gaussian_noise,
    add_gibbs_ringing,
    add_metal_artifacts,
    add_motion_artifact,
    add_mri_geometric_distortion,
    add_poisson_noise,
    add_rician_noise,
    add_ring_artifacts,
    apply_partial_volume_effect,
)
from . import constants as shared_constants
from .constants import (
    AIR_DENSITY,
    DEFAULT_DENSITY,
    MODALITY_CT,
    MRI_MODALITIES,
    UI_FEATURE_OBJECT_PRIORITY,
    UI_FEATURE_RT_DOSE,
    UI_MODE_LABELS,
    active_artifact_flags,
    describe_grid_limits,
    describe_with_suffix,
    ensure_pydicom_available,
    four_d_export_enabled,
    get_material_intensity,
    grid_limits_exceeded,
    oversized_grids_allowed,
    resolve_export_outputs,
    suppressed_feature_labels,
    ui_feature_visible,
    ui_mode_of,
    validate_dicom_pixel_size,
)
from .dicom_export import export_projection_to_dicom, export_voxel_grid_to_dicom_iter
from .drr import drr_camera_error, estimate_export_memory, generate_drr_from_hu_volume_iter
from .rtdose_export import export_rtdose_to_dicom
from .rtstruct_export import _world_bmesh, export_rtstruct_to_dicom_iter
from .utils import get_float_prop, resolve_output_directory
from .voxelization import (
    _object_world_vertices,
    prepare_object_geometry_iter,
    voxelize_objects_to_dose_iter,
    voxelize_objects_to_hu_iter,
)

#: Wall-clock budget (seconds) spent inside the export job per timer tick.
_MODAL_TIME_BUDGET_S = 0.1


def _get_int_prop(props, name: str, default: int) -> int:
    """Safely read an integer property, falling back to ``default`` on failure."""

    try:
        return int(getattr(props, name))
    except Exception:
        return int(default)


#: Stable per-stage keys for the artifact random streams. Never renumber an
#: existing entry: the numbers are part of what makes a stored seed reproduce
#: an earlier export.
_ARTIFACT_STREAM_KEYS = {
    "metal": 1,
    "ring": 2,
    "motion": 3,
    "distortion": 4,
    "bias": 5,
    "noise": 6,
    "poisson": 7,
}


def _artifact_stage_rng(base_seed: int, phase_index: int, stage: str) -> np.random.Generator:
    """Return the independent random stream for one artifact stage.

    Each stage draws from its own stream, so switching one artifact on or off
    (or changing its settings) never changes the random pattern of another.
    Ring artifacts model a miscalibrated detector channel, a property of the
    scanner rather than of the acquisition, so every 4D phase shares one ring
    pattern; all other stages get a deterministic sub-seed per phase.
    """

    key = _ARTIFACT_STREAM_KEYS[stage]
    entropy = [int(base_seed), key] if stage == "ring" else [int(base_seed), int(phase_index), key]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def _configured_artifact_stages(props, *, base_seed: int = 0, phase_index: int = 0) -> list:
    """Build the ordered artifact operations enabled in ``props``.

    Each entry is a callable taking and returning a volume; parameters are
    read from ``props`` once, when the list is built.
    """

    def stage_rng(stage: str) -> np.random.Generator:
        return _artifact_stage_rng(base_seed, phase_index, stage)

    # Basic mode hides the Artifacts panel, so stored toggles must not keep
    # altering the exported images from behind a panel the user cannot see;
    # the same set gates artifacts by modality and drives the memory estimate.
    active = active_artifact_flags(props)
    if not active:
        return []

    stages: list = []
    # Voxel spacing (mm) so smooth MR fields have one physical length scale.
    lateral_mm = get_float_prop(props, "lateral_resolution_mm", 1.0)
    axial_mm = get_float_prop(props, "axial_resolution_mm", 1.0)
    voxel_size_mm = (
        (lateral_mm, lateral_mm, axial_mm)
        if lateral_mm > 0.0 and axial_mm > 0.0 and math.isfinite(lateral_mm + axial_mm)
        else None
    )
    modality = getattr(props, "imaging_modality", MODALITY_CT)
    if modality not in MRI_MODALITIES and modality != MODALITY_CT:
        modality = MODALITY_CT
    is_mri = modality in MRI_MODALITIES

    if "enable_metal_artifacts" in active:
        intensity = max(0.0, get_float_prop(props, "metal_intensity", 400.0))
        threshold = get_float_prop(props, "metal_density_threshold", 2000.0)
        streaks = max(0, _get_int_prop(props, "metal_num_streaks", 10))
        falloff = max(0.1, get_float_prop(props, "metal_falloff", 6.0))
        stages.append(partial(
            add_metal_artifacts,
            intensity=float(intensity),
            density_threshold=float(threshold),
            num_streaks=streaks,
            falloff=float(falloff),
            rng=stage_rng("metal"),
        ))

    if "enable_ring_artifacts" in active:
        ring_intensity = max(0.0, get_float_prop(props, "ring_intensity", 80.0))
        ring_radius = None if getattr(props, "ring_random_radius", False) else get_float_prop(props, "ring_radius", 0.5)
        # ``add_ring_artifacts`` requires strictly positive thickness.
        # Keep UI-entered zero values from aborting the export pipeline.
        thickness = max(1e-4, get_float_prop(props, "ring_thickness", 0.02))
        jitter = max(0.0, get_float_prop(props, "ring_jitter", 0.02))
        stages.append(partial(
            add_ring_artifacts,
            ring_intensity=float(ring_intensity),
            ring_radius=float(ring_radius) if ring_radius is not None else None,
            thickness=float(thickness),
            jitter=float(jitter),
            rng=stage_rng("ring"),
        ))

    # Partial volume models the scanner's finite resolution, so it acts on
    # the reconstructed image including its streaks and rings. It runs after
    # them: blurring first would dilute a small implant below the metal
    # threshold before the metal stage could see it.
    if "enable_partial_volume" in active:
        kernel = max(1, _get_int_prop(props, "partial_volume_kernel", 3))
        if kernel % 2 == 0:
            kernel += 1
        iterations = max(1, _get_int_prop(props, "partial_volume_iterations", 1))
        mix = max(0.0, min(1.0, get_float_prop(props, "partial_volume_mix", 1.0)))
        stages.append(partial(apply_partial_volume_effect, kernel_size=kernel, iterations=iterations, mix=mix))

    if "enable_motion_artifact" in active:
        blur_size = max(1, _get_int_prop(props, "motion_blur_size", 9))
        if blur_size % 2 == 0:
            blur_size += 1
        severity = max(0.0, min(1.0, get_float_prop(props, "motion_severity", 0.5)))
        axis_prop = getattr(props, "motion_axis", 'X')
        axis = 0 if str(axis_prop).upper() != 'Y' else 1
        stages.append(partial(
            add_motion_artifact,
            blur_size=blur_size,
            severity=float(severity),
            axis=axis,
            rng=stage_rng("motion"),
            fill_value=0.0 if is_mri else AIR_DENSITY,
        ))

    if "enable_geometric_distortion" in active:
        gradient = get_float_prop(props, "geometric_gradient_strength", 0.05)
        b0 = max(0.0, get_float_prop(props, "geometric_b0_shift", 3.0))
        b0_scale = max(0.05, min(1.0, get_float_prop(props, "geometric_b0_scale", 0.35)))
        readout_axis = 0 if str(getattr(props, "geometric_readout_axis", 'Y')).upper() != 'Y' else 1
        stages.append(partial(
            add_mri_geometric_distortion,
            gradient_strength=float(gradient),
            b0_strength=float(b0),
            b0_scale=float(b0_scale),
            readout_axis=readout_axis,
            rng=stage_rng("distortion"),
            voxel_size=voxel_size_mm,
        ))

    if "enable_gibbs_ringing" in active:
        gibbs_strength = max(0.0, min(1.0, get_float_prop(props, "gibbs_strength", 0.6)))
        gibbs_truncation = max(0.0, min(0.49, get_float_prop(props, "gibbs_truncation", 0.2)))
        stages.append(partial(add_gibbs_ringing, strength=float(gibbs_strength), truncation=float(gibbs_truncation)))

    if "enable_bias_field" in active:
        strength = max(0.0, min(1.0, get_float_prop(props, "bias_field_strength", 0.25)))
        scale = max(0.05, min(1.0, get_float_prop(props, "bias_field_scale", 0.3)))
        stages.append(partial(
            add_bias_field_shading,
            strength=float(strength),
            scale=float(scale),
            rng=stage_rng("bias"),
            voxel_size=voxel_size_mm,
        ))

    if "enable_noise" in active:
        std_dev = max(0.0, get_float_prop(props, "noise_std_dev_hu", 20.0))
        if is_mri:
            # MR magnitude images carry Rician (not Gaussian) noise; the value is
            # reused as the underlying complex-channel standard deviation.
            stages.append(partial(add_rician_noise, sigma=float(std_dev), rng=stage_rng("noise")))
        else:
            stages.append(partial(add_gaussian_noise, std_hu=float(std_dev), rng=stage_rng("noise")))

    if "enable_poisson_noise" in active:
        scale = max(1.0, get_float_prop(props, "poisson_scale", 150.0))
        stages.append(partial(add_poisson_noise, scale=float(scale), rng=stage_rng("poisson")))

    if is_mri and stages:
        # The artifact helpers clamp to the CT HU range, which permits
        # negative values; MR magnitude images are physically non-negative.
        stages.append(lambda volume: np.maximum(volume, 0))

    return stages


def _apply_configured_artifacts_iter(
    hu_array,
    props,
    *,
    phase_index: int = 0,
) -> Generator[tuple[int, int], None, object]:
    """Apply the configured artifacts, yielding ``(stage, total)`` progress.

    Yields between artifact stages so the modal operator can update the UI
    instead of running the whole chain inside a single timer tick.
    """

    base_seed = max(0, _get_int_prop(props, "artifact_seed", 0))
    stages = _configured_artifact_stages(props, base_seed=base_seed, phase_index=phase_index)
    total = max(1, len(stages))
    result = hu_array
    yield 0, total
    for index, stage in enumerate(stages, start=1):
        result = stage(result)
        yield index, total
    return result


def _drr_ct_number_for_object(obj) -> float | None:
    """Return the CT number a mesh contributes to a DRR, or None if unknown.

    A DRR is an X-ray projection, so it needs attenuation even when the image
    series is MR. Meshes with a material preset use that material's CT value;
    custom meshes carry an MR signal, not an attenuation, and return None.
    """

    material = getattr(obj, "dicomator_material", "CUSTOM")
    if material == "CUSTOM":
        return None
    value = get_material_intensity(material, MODALITY_CT)
    return None if value is None else float(value)


def _drr_hu_for_mr_export(obj) -> float:
    """CT number used for ``obj`` in the DRR of an MR export (water if custom)."""

    value = _drr_ct_number_for_object(obj)
    return 0.0 if value is None else value


def _image_intensity(obj, modality: str) -> float:
    """Resolve shared mesh presets in the exporting scene's modality."""
    preset = get_material_intensity(getattr(obj, "dicomator_material", "CUSTOM"), modality)
    if preset is not None:
        return float(preset)
    if modality in MRI_MODALITIES:
        return _mr_signal_for_object(obj)
    return float(getattr(obj, "dicomator_hu", DEFAULT_DENSITY))


def _mr_signal_for_object(obj) -> float:
    """Signal intensity a mesh contributes to an MR image (never negative).

    An MR magnitude image cannot hold negative values. A custom mesh keeps the
    number typed for it when the modality changes, so a CT value such as
    -700 HU would otherwise be written into the MR series as negative signal.
    """

    return max(0.0, float(getattr(obj, "dicomator_hu", DEFAULT_DENSITY)))


def _run_subtask(
    subtask: Generator[tuple[int, int], None, object],
    start: float,
    end: float,
) -> Generator[float, None, object]:
    """Drive a ``(current, total)``-yielding generator, re-yielding overall
    progress mapped into ``[start, end]``; returns the subtask's return value."""

    span = max(0.0, float(end) - float(start))
    while True:
        try:
            current, total = next(subtask)
        except StopIteration as stop:
            return stop.value
        fraction = min(1.0, max(0.0, float(current) / max(1.0, float(total))))
        yield float(start) + span * fraction


def _mesh_bounds_for_objects(
    objects: Sequence[bpy.types.Object],
    *,
    apply_modifiers: bool,
    depsgraph: bpy.types.Depsgraph | None,
) -> tuple[float, float, float, float, float, float] | None:
    """Return world-space bounds for the selected objects on the current frame."""

    min_x = min_y = min_z = float('inf')
    max_x = max_y = max_z = float('-inf')
    found_vertex = False

    for obj in objects:
        # Same mesh as the voxelizer ray-casts, so the shared grid covers it.
        verts_world = _object_world_vertices(obj, depsgraph, apply_modifiers=apply_modifiers)
        if verts_world.size:
            mins = verts_world.min(axis=0)
            maxs = verts_world.max(axis=0)
            min_x = min(min_x, float(mins[0]))
            max_x = max(max_x, float(maxs[0]))
            min_y = min(min_y, float(mins[1]))
            max_y = max(max_y, float(maxs[1]))
            min_z = min(min_z, float(mins[2]))
            max_z = max(max_z, float(maxs[2]))
            found_vertex = True

    if not found_vertex:
        return None
    return min_x, max_x, min_y, max_y, min_z, max_z


def _bounds_across_frames_iter(
    context: bpy.types.Context,
    objects: Sequence[bpy.types.Object],
    frames: Iterable[int],
    *,
    apply_modifiers: bool,
) -> Generator[tuple[int, int], None, tuple[float, float, float, float, float, float]]:
    """Yield per-frame progress while gathering bounds across animation frames."""

    frames = list(frames)
    saved_frame = context.scene.frame_current
    saved_subframe = context.scene.frame_subframe
    min_x = min_y = min_z = float('inf')
    max_x = max_y = max_z = float('-inf')

    try:
        for index, frame in enumerate(frames, start=1):
            context.scene.frame_set(int(frame), subframe=0.0)
            depsgraph = context.evaluated_depsgraph_get()
            frame_bounds = _mesh_bounds_for_objects(
                objects,
                apply_modifiers=apply_modifiers,
                depsgraph=depsgraph,
            )
            if frame_bounds is None:
                yield index, len(frames)
                continue
            min_x = min(min_x, frame_bounds[0])
            max_x = max(max_x, frame_bounds[1])
            min_y = min(min_y, frame_bounds[2])
            max_y = max(max_y, frame_bounds[3])
            min_z = min(min_z, frame_bounds[4])
            max_z = max(max_z, frame_bounds[5])
            yield index, len(frames)
    finally:
        context.scene.frame_set(saved_frame, subframe=saved_subframe)

    if min_x == math.inf:
        raise ValueError("No valid mesh geometry found in any requested frame")
    return min_x, max_x, min_y, max_y, min_z, max_z


def _non_manifold_names_iter(
    objects: Sequence[bpy.types.Object],
    *,
    apply_modifiers: bool,
    depsgraph: bpy.types.Depsgraph | None,
) -> Generator[tuple[int, int], None, list[str]]:
    """Return names of objects whose exported mesh has non-manifold edges.

    Ray-cast voxelization assumes watertight surfaces; non-manifold meshes can
    produce incorrectly filled columns. When modifiers are enabled the check
    runs on the evaluated mesh used for export.
    """

    names: list[str] = []
    for index, obj in enumerate(objects, start=1):
        bm = _world_bmesh(obj, depsgraph, apply_modifiers=apply_modifiers)
        try:
            if any(not edge.is_manifold for edge in bm.edges):
                names.append(obj.name)
        finally:
            bm.free()
        yield index, len(objects)
    return names


def _pad_bounds(
    bounds: tuple[float, float, float, float, float, float],
    voxel_size_m: tuple[float, float, float],
    padding_voxels: int,
) -> tuple[float, float, float, float, float, float]:
    """Expand bounds by ``padding_voxels`` in each direction."""

    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    vx_m, vy_m, vz_m = voxel_size_m
    return (
        min_x - padding_voxels * vx_m,
        max_x + padding_voxels * vx_m,
        min_y - padding_voxels * vy_m,
        max_y + padding_voxels * vy_m,
        min_z - padding_voxels * vz_m,
        max_z + padding_voxels * vz_m,
    )


def _estimate_grid_dimensions(
    bounds: tuple[float, float, float, float, float, float],
    voxel_size_m: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Estimate voxel grid dimensions from a padded world-space bounding box."""

    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    vx_m, vy_m, vz_m = voxel_size_m
    width = max(1, int(math.ceil((max_x - min_x) / vx_m)))
    height = max(1, int(math.ceil((max_y - min_y) / vy_m)))
    depth = max(1, int(math.ceil((max_z - min_z) / vz_m)))
    return width, height, depth


def _frame_sequence(context: bpy.types.Context, props) -> list[int]:
    """Return the frames selected for export.

    Modes that hide the 4D controls always export the current frame, so a
    stored frame range cannot silently multiply the exported series.
    """

    if not four_d_export_enabled(props):
        return [int(context.scene.frame_current)]

    if props.use_timeline_range:
        start = int(context.scene.frame_start)
        end = int(context.scene.frame_end)
    else:
        start = int(props.frame_start)
        end = int(props.frame_end)
    step = max(1, int(props.frame_step))
    if end < start:
        raise ValueError("End frame must be >= start frame")
    return list(range(start, end + 1, step))


def _series_description(base_description: str) -> str:
    """Return a series description appropriate for the requested output mode."""

    return str(base_description or "DICOMator Export").strip() or "DICOMator Export"


def _snapshot_properties(props) -> SimpleNamespace:
    """Freeze scalar Blender properties so a modal export is consistent."""

    values: dict[str, object] = {}
    rna_properties = getattr(getattr(props, "bl_rna", None), "properties", ())
    names = {getattr(item, "identifier", "") for item in rna_properties}
    names.update(dir(props))
    for name in names:
        if name.startswith("_"):
            continue
        try:
            value = getattr(props, name)
        except Exception:
            continue
        if isinstance(value, (bool, int, float, str)) or value is None:
            values[name] = value
    return SimpleNamespace(**values)


def _prepare_atomic_output_directory(output_dir: str) -> tuple[str, str]:
    """Return ``(final, staging)`` paths for a new empty export."""

    final_output_dir = os.path.abspath(output_dir)
    output_parent = os.path.dirname(final_output_dir)
    os.makedirs(output_parent, exist_ok=True)
    if os.path.exists(final_output_dir):
        if not os.path.isdir(final_output_dir):
            raise ValueError("export path exists and is not a directory")
        if os.listdir(final_output_dir):
            raise ValueError(
                "export directory is not empty; choose a new or empty directory to avoid mixing studies"
            )
    if not os.access(output_parent, os.W_OK):
        raise PermissionError(f"directory is not writable: {output_parent}")
    # The staging folder is renamed into place and so becomes the export
    # folder itself. os.mkdir gives it the permissions of any newly created
    # folder; tempfile.mkdtemp would make it readable by its owner only, which
    # hides the export from other accounts on a shared drive or workstation.
    base_name = os.path.basename(final_output_dir) or "DICOMator"
    while True:
        staging_dir = os.path.join(output_parent, f".{base_name}-{uuid.uuid4().hex[:8]}")
        try:
            os.mkdir(staging_dir)
        except FileExistsError:
            continue
        return final_output_dir, staging_dir


def _finalize_atomic_output_directory(
    staging_dir: str,
    final_output_dir: str,
    *,
    commit: bool,
) -> None:
    """Commit a complete staging directory or remove it after failure."""

    if not os.path.isdir(staging_dir):
        return
    if not commit:
        shutil.rmtree(staging_dir)
        return
    if os.path.isdir(final_output_dir):
        os.rmdir(final_output_dir)
    os.replace(staging_dir, final_output_dir)


class DICOMATOR_OT_export_dicom(Operator):
    """Export selected meshes to enabled DICOM outputs (ESC cancels)."""

    bl_idname = "dicomator.export_dicom"
    bl_label = "Export to DICOM"
    bl_options = {'REGISTER'}

    _timer = None
    _job = None
    _staging_dir = None
    _final_output_dir = None
    # Class-level flag: only one modal export may run at a time.
    _running = False

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:  # pragma: no cover - Blender UI code
        return (
            not cls._running
            and context.active_object is not None
            and context.active_object.type == 'MESH'
            and context.active_object.mode == 'OBJECT'
        )

    def execute(self, context: bpy.types.Context):  # pragma: no cover - Blender runtime
        if DICOMATOR_OT_export_dicom._running:
            self.report({'ERROR'}, "A DICOM export is already running")
            return {'CANCELLED'}

        if not ensure_pydicom_available():
            self.report({'ERROR'}, "pydicom library not available")
            return {'CANCELLED'}

        selected_meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
        if not selected_meshes:
            self.report({'ERROR'}, "Please select at least one mesh object")
            return {'CANCELLED'}

        active_obj = context.active_object
        if not active_obj or active_obj.type != 'MESH':
            self.report({'ERROR'}, "Please select a mesh object")
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # Partition selected meshes by their declared DICOM object type.
        # Objects whose dicomator_object_type is not set default to 'CT'
        # (backward-compatible with pre-RT versions of the add-on).
        # ------------------------------------------------------------------
        ct_objects = [obj for obj in selected_meshes if getattr(obj, "dicomator_object_type", "CT") == "CT"]
        dose_objects = [obj for obj in selected_meshes if getattr(obj, "dicomator_object_type", "CT") == "RTDOSE"]
        struct_objects = [obj for obj in selected_meshes if getattr(obj, "dicomator_object_type", "CT") == "RTSTRUCT"]

        if not ct_objects and not dose_objects and not struct_objects:
            self.report({'ERROR'}, "No selected meshes have a DICOM object type assigned")
            return {'CANCELLED'}

        props = context.scene.dicomator_props
        output_dir = resolve_output_directory(props.export_directory)
        if not output_dir:
            self.report({'ERROR'}, "Please specify an export directory")
            return {'CANCELLED'}

        # Outputs follow the UI mode: Basic and Intermediate hide the output
        # selector, so they always write exactly one image series.
        outputs = resolve_export_outputs(props)
        export_image_series = outputs['image_series']
        export_drr = outputs['drr']
        export_rtdose = outputs['rtdose']
        export_rtstruct = outputs['rtstruct']

        suppressed = suppressed_feature_labels(props)
        if suppressed:
            self.report(
                {'WARNING'},
                (
                    f"{UI_MODE_LABELS[ui_mode_of(props)]} mode is not applying: "
                    f"{', '.join(suppressed)}. Switch to Research mode to use them."
                ),
            )

        if not (export_image_series or export_drr or export_rtdose or export_rtstruct):
            self.report({'ERROR'}, "Enable at least one DICOM output")
            return {'CANCELLED'}

        if (export_image_series or export_drr) and not ct_objects:
            hint = (
                ""
                if ui_feature_visible(props, UI_FEATURE_RT_DOSE)
                else "; the DICOM Type of each mesh is set in Research mode"
            )
            self.report(
                {'ERROR'},
                f"Image Series and DRR exports require at least one image-type mesh{hint}",
            )
            return {'CANCELLED'}
        if export_rtdose and not dose_objects:
            self.report({'ERROR'}, "RT Dose export requires at least one RT Dose mesh")
            return {'CANCELLED'}
        if export_rtstruct and not struct_objects:
            self.report({'ERROR'}, "RT Structure export requires at least one RT Structure mesh")
            return {'CANCELLED'}
        if export_rtdose and str(getattr(props, "dose_summation_type", "PLAN")).upper() != "PLAN":
            self.report(
                {'ERROR'},
                "Only PLAN dose summation is supported until fraction and beam geometry are implemented",
            )
            return {'CANCELLED'}

        export_objects = []
        if export_image_series or export_drr:
            export_objects.extend(ct_objects)
        if export_rtdose:
            export_objects.extend(dose_objects)
        if export_rtstruct:
            export_objects.extend(struct_objects)

        # Timeline markers can bind a different camera on each exported frame.
        check_camera_now = export_drr and not four_d_export_enabled(props)
        camera_error = drr_camera_error(context.scene.camera) if check_camera_now else None
        if camera_error:
            self.report({'ERROR'}, camera_error)
            return {'CANCELLED'}

        lateral_mm = get_float_prop(props, "lateral_resolution_mm", 2.0)
        axial_mm = get_float_prop(props, "axial_resolution_mm", 2.0)
        if lateral_mm <= 0.0 or axial_mm <= 0.0:
            self.report({'ERROR'}, "Voxel spacing must be greater than zero")
            return {'CANCELLED'}

        unit_settings = getattr(context.scene, "unit_settings", None)
        scene_scale = float(getattr(unit_settings, "scale_length", 1.0) or 1.0)
        if not math.isfinite(scene_scale) or not math.isclose(scene_scale, 1.0, rel_tol=0.0, abs_tol=1e-9):
            self.report(
                {'ERROR'},
                "DICOMator requires Scene Unit Scale = 1.0 because one Blender unit is interpreted as one metre",
            )
            return {'CANCELLED'}

        modality_key = getattr(props, "imaging_modality", MODALITY_CT)
        if export_image_series and modality_key in MRI_MODALITIES:
            negative = [
                obj.name for obj in ct_objects
                if getattr(obj, "dicomator_material", "CUSTOM") == "CUSTOM"
                and float(getattr(obj, "dicomator_hu", DEFAULT_DENSITY)) < 0.0
            ]
            if negative:
                shown = ", ".join(negative[:5]) + ("..." if len(negative) > 5 else "")
                self.report(
                    {'WARNING'},
                    f"MR signal cannot be negative; exported as 0 (signal void): {shown}",
                )
        if export_drr and modality_key in MRI_MODALITIES:
            custom = [obj.name for obj in ct_objects if _drr_ct_number_for_object(obj) is None]
            message = "MR export: the DRR uses each mesh's CT material preset for attenuation"
            if custom:
                shown = ", ".join(custom[:5]) + ("..." if len(custom) > 5 else "")
                message += f"; custom-intensity meshes are treated as water (0 HU): {shown}"
            self.report({'WARNING'}, message)

        try:
            frames = _frame_sequence(context, props)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        try:
            final_output_dir, staging_dir = _prepare_atomic_output_directory(
                output_dir
            )
        except Exception as exc:
            self.report({'ERROR'}, f"Cannot prepare output directory: {exc}")
            return {'CANCELLED'}

        props_snapshot = _snapshot_properties(props)

        config = {
            'ct_objects': ct_objects,
            'dose_objects': dose_objects,
            'struct_objects': struct_objects,
            'export_objects': export_objects,
            'export_image_series': export_image_series,
            'export_drr': export_drr,
            'export_rtdose': export_rtdose,
            'export_rtstruct': export_rtstruct,
            'output_dir': staging_dir,
            'final_output_dir': final_output_dir,
            'props': props_snapshot,
            'lateral_mm': float(lateral_mm),
            'axial_mm': float(axial_mm),
            'voxel_size_m': (float(lateral_mm) * 0.001, float(lateral_mm) * 0.001, float(axial_mm) * 0.001),
            'modality_key': modality_key,
            'dicom_modality': "MR" if modality_key in MRI_MODALITIES else "CT",
            'frames': frames,
            # Plain image exports sample the exact current animation time;
            # a configured 4D range deliberately samples integer frames.
            'subframe': 0.0 if four_d_export_enabled(props) else float(context.scene.frame_subframe),
            'apply_modifiers': bool(getattr(props, "apply_modifiers", True)),
            # One timestamp for the whole export so Study/Series/Content
            # dates and times agree across every co-exported object.
            'study_datetime': datetime.now(),
        }

        self._job = self._export_job(context, config)
        self._staging_dir = staging_dir
        self._final_output_dir = final_output_dir
        window_manager = context.window_manager
        try:
            window_manager.progress_begin(0, 1)
            context.workspace.status_text_set("DICOMator: exporting... (ESC to cancel)")
            self._timer = window_manager.event_timer_add(0.02, window=context.window)
            window_manager.modal_handler_add(self)
        except Exception as exc:
            finish_error = self._finish(context, commit=False)
            message = f"Cannot start background export: {exc}"
            if finish_error:
                message += f"; {finish_error}"
            self.report({'ERROR'}, message)
            return {'CANCELLED'}
        DICOMATOR_OT_export_dicom._running = True
        return {'RUNNING_MODAL'}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event):  # pragma: no cover - Blender runtime
        if event.type == 'ESC':
            finish_error = self._finish(context, commit=False)
            if finish_error:
                self.report({'ERROR'}, finish_error)
            else:
                self.report({'WARNING'}, "DICOM export cancelled")
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'RUNNING_MODAL'}

        deadline = time.monotonic() + _MODAL_TIME_BUDGET_S
        progress = None
        try:
            while time.monotonic() < deadline:
                progress = next(self._job)
        except StopIteration as stop:
            outcome = stop.value or {}
            if 'error' in outcome:
                self._finish(context, commit=False)
                self.report({'ERROR'}, outcome['error'])
                return {'CANCELLED'}
            finish_error = self._finish(context, commit=True)
            if finish_error:
                self.report({'ERROR'}, finish_error)
                return {'CANCELLED'}
            self.report({'INFO'}, outcome.get('success', "DICOM export complete"))
            return {'FINISHED'}
        except Exception as exc:
            self._finish(context, commit=False)
            self.report({'ERROR'}, f"Export failed: {exc}")
            return {'CANCELLED'}

        if progress is not None:
            context.window_manager.progress_update(float(progress))
        return {'RUNNING_MODAL'}

    def cancel(self, context: bpy.types.Context) -> None:  # pragma: no cover - Blender runtime
        """Clean up when Blender aborts the modal run from outside.

        Blender calls this when the modal handler is removed without the
        operator finishing (loading another .blend, closing the window). The
        job, timer, and staging directory would otherwise leak, and the
        class-level ``_running`` flag would stay set and keep :meth:`poll`
        returning False for the rest of the session.
        """

        if not DICOMATOR_OT_export_dicom._running and self._job is None:
            return
        finish_error = self._finish(context, commit=False)
        if finish_error:
            self.report({'ERROR'}, finish_error)

    def _finish(
        self,
        context: bpy.types.Context,
        *,
        commit: bool,
    ) -> str | None:  # pragma: no cover - Blender runtime
        DICOMATOR_OT_export_dicom._running = False
        window_manager = context.window_manager
        errors: list[str] = []
        timer, self._timer = self._timer, None
        job, self._job = self._job, None
        if timer is not None:
            try:
                window_manager.event_timer_remove(timer)
            except Exception as exc:
                errors.append(f"timer cleanup: {exc}")
        if job is not None:
            # Closing the generator runs its finally blocks (frame restore).
            # A removed scene/window can make those blocks fail. The staging
            # directory and UI progress must still be cleaned up afterwards.
            try:
                job.close()
            except Exception as exc:
                errors.append(f"job cleanup: {exc}")
        staging_dir = self._staging_dir
        final_output_dir = self._final_output_dir
        self._staging_dir = None
        self._final_output_dir = None
        try:
            if staging_dir and os.path.isdir(staging_dir):
                if final_output_dir is None:
                    raise RuntimeError("final output directory was not recorded")
                _finalize_atomic_output_directory(
                    staging_dir,
                    final_output_dir,
                    commit=commit and not errors,
                )
        except Exception as exc:
            errors.append(f"output cleanup: {exc}")
            if staging_dir and os.path.isdir(staging_dir):
                try:
                    shutil.rmtree(staging_dir)
                except Exception as cleanup_exc:
                    errors.append(f"staging cleanup: {cleanup_exc}")
        finally:
            try:
                context.workspace.status_text_set(None)
            except Exception as exc:
                errors.append(f"status cleanup: {exc}")
            try:
                window_manager.progress_end()
            except Exception as exc:
                errors.append(f"progress cleanup: {exc}")
        return f"Could not finalize DICOM export: {'; '.join(errors)}" if errors else None

    def _export_job(self, context: bpy.types.Context, config: dict) -> Generator[float, None, dict[str, str]]:
        """Generator that performs the full export, yielding 0..1 progress."""

        props = config['props']
        frames: list[int] = config['frames']
        subframe = float(config.get('subframe', 0.0))
        num_phases = len(frames)
        voxel_size_m: tuple[float, float, float] = config['voxel_size_m']
        apply_modifiers: bool = config['apply_modifiers']
        output_dir: str = config['output_dir']
        final_output_dir: str = config['final_output_dir']
        dicom_modality: str = config['dicom_modality']
        export_image_series: bool = config['export_image_series']
        export_drr: bool = config['export_drr']
        export_rtdose: bool = config['export_rtdose']
        export_rtstruct: bool = config['export_rtstruct']
        ct_objects = config['ct_objects']
        dose_objects = config['dose_objects']
        struct_objects = config['struct_objects']
        padding_voxels = 1

        # MR represents air as signal void (0), not as -1000 HU.
        background_value = 0.0 if dicom_modality == "MR" else AIR_DENSITY

        # ------------------------------------------------------------------
        # Compute a UNIFIED bounding box across enabled export objects
        # (CT + RTDOSE + RTSTRUCT as requested) so exported files share the
        # same coordinate space and FrameOfReferenceUID is meaningful.
        #
        # Single-phase exports prepare each mesh here (BVH +
        # bounds) and reuse the prepared geometry during voxelization; 4D
        # exports must re-evaluate per frame, so they keep the bounds-only
        # sweep and rebuild geometry inside each phase.
        # ------------------------------------------------------------------
        prepared_geometry = None
        if num_phases == 1:
            frame_before_prepare = context.scene.frame_current
            subframe_before_prepare = context.scene.frame_subframe
            context.scene.frame_set(int(frames[0]), subframe=subframe)
            try:
                prepared_geometry = yield from _run_subtask(
                    prepare_object_geometry_iter(
                        config['export_objects'],
                        context.evaluated_depsgraph_get(),
                        apply_modifiers=apply_modifiers,
                    ),
                    0.01,
                    0.03,
                )
            finally:
                context.scene.frame_set(frame_before_prepare, subframe=subframe_before_prepare)
            if not prepared_geometry:
                return {'error': "No valid mesh geometry found in the selected objects"}
            object_bounds = list(prepared_geometry.values())
            bounds = (
                min(geo[1][0] for geo in object_bounds),
                max(geo[1][1] for geo in object_bounds),
                min(geo[1][2] for geo in object_bounds),
                max(geo[1][3] for geo in object_bounds),
                min(geo[1][4] for geo in object_bounds),
                max(geo[1][5] for geo in object_bounds),
            )
        else:
            bounds = yield from _run_subtask(
                _bounds_across_frames_iter(
                    context,
                    config['export_objects'],
                    frames,
                    apply_modifiers=apply_modifiers,
                ),
                0.01,
                0.03,
            )
        padded_bounds = _pad_bounds(bounds, voxel_size_m, padding_voxels)
        estimated_width, estimated_height, estimated_depth = _estimate_grid_dimensions(padded_bounds, voxel_size_m)

        if export_image_series:
            validate_dicom_pixel_size(estimated_width, estimated_height, bytes_per_pixel=2)
        if export_rtdose:
            validate_dicom_pixel_size(estimated_width, estimated_height, bytes_per_pixel=4, frames=estimated_depth)
        total_estimated_voxels = estimated_width * estimated_height * estimated_depth
        estimated_peak_bytes = estimate_export_memory(
            total_estimated_voxels, props, context.scene
        )
        oversized = grid_limits_exceeded(
            estimated_width,
            estimated_height,
            estimated_depth,
            estimated_peak_bytes,
        )
        if oversized:
            size_text = (
                f"{estimated_width}x{estimated_height}x{estimated_depth} "
                f"({total_estimated_voxels:,} voxels). "
                f"Estimated peak memory: {estimated_peak_bytes / (1024**3):.2f} GiB. "
                f"Selection size: {(bounds[1] - bounds[0]):.3f}x{(bounds[3] - bounds[2]):.3f}x{(bounds[5] - bounds[4]):.3f}m."
            )
            if not oversized_grids_allowed(props):
                return {
                    'error': (
                        f"Voxel grid too large: {size_text} "
                        f"Limits: {describe_grid_limits()}. "
                        "Increase the voxel spacing or enable 'Allow Oversized Grids' "
                        "in the Export panel (Research mode)."
                    )
                }
            self.report(
                {'WARNING'},
                (
                    f"Voxel grid very large: {size_text} "
                    "Continuing anyway (oversized grids allowed). "
                    "This may be slow or run out of memory."
                ),
            )

        series_description_base = _series_description(props.series_description)

        # Generate study-level UIDs once so enabled outputs belong to one
        # study and frame of reference.
        study_uid = shared_constants.generate_uid()
        frame_of_ref_uid = shared_constants.generate_uid()
        saved_frame = context.scene.frame_current
        saved_subframe = context.scene.frame_subframe

        # Build a human-readable list of active export types for reporting.
        active_types: list[str] = []
        if export_image_series:
            active_types.append(dicom_modality)
        if export_drr:
            active_types.append("DRR")
        if export_rtdose:
            active_types.append("RT Dose")
        if export_rtstruct:
            active_types.append("RT Structure")
        types_label = " + ".join(active_types)

        self.report(
            {'INFO'},
            (
                f"Exporting {num_phases} phase(s) [{types_label}] "
                f"lateral {config['lateral_mm']}mm / axial {config['axial_mm']}mm. "
                f"Grid: {estimated_width}x{estimated_height}x{estimated_depth}. "
                f"Shared StudyUID: {study_uid[:12]}... ForUID: {frame_of_ref_uid[:12]}..."
            ),
        )

        warned_perspective = False
        work_start = 0.03

        try:
            for phase_index, frame in enumerate(frames, start=1):
                phase_start = work_start + (1.0 - work_start) * (phase_index - 1) / num_phases
                phase_end = work_start + (1.0 - work_start) * phase_index / num_phases

                # Sub-divide the phase span across active export types.
                num_active = len(active_types)
                type_span = (phase_end - phase_start) / max(1, num_active)
                slot = 0

                context.scene.frame_set(frame, subframe=subframe)
                depsgraph = context.evaluated_depsgraph_get()
                non_manifold = yield from _run_subtask(
                    _non_manifold_names_iter(
                        config['export_objects'], apply_modifiers=apply_modifiers, depsgraph=depsgraph,
                    ),
                    phase_start, phase_start + 0.02 * type_span,
                )
                if non_manifold:
                    shown = ", ".join(non_manifold[:5])
                    suffix = "..." if len(non_manifold) > 5 else ""
                    self.report(
                        {'WARNING'},
                        f"Frame {frame}: Non-manifold meshes may voxelize/contour incorrectly: {shown}{suffix}",
                    )
                camera_obj = None
                if export_drr:
                    camera_obj = context.scene.camera
                    camera_error = drr_camera_error(camera_obj)
                    if camera_error:
                        return {'error': f"Frame {frame}: {camera_error}"}
                    camera_obj = camera_obj.evaluated_get(depsgraph)
                    if camera_obj.data.type == 'PERSP' and not warned_perspective:
                        self.report({'WARNING'}, "Perspective DRRs omit patient-space geometry")
                        warned_perspective = True
                phase_start += 0.02 * type_span
                type_span = (phase_end - phase_start) / num_active
                yield phase_start

                phase_suffix = ""
                if num_phases > 1:
                    # Label phases with their position in the respiratory/
                    # acquisition cycle starting at 0% (4DCT convention).
                    percent = ((phase_index - 1) / num_phases) * 100.0
                    phase_suffix = f" - Phase {phase_index} ({percent:.1f}%)"

                def describe(type_suffix: str = "", phase_suffix: str = phase_suffix) -> str:
                    # The phase and output type are what tell the series of
                    # one export apart, so a long description gives way to
                    # them rather than pushing them past the 64-byte limit.
                    return describe_with_suffix(
                        series_description_base, phase_suffix + type_suffix, "DICOMator Export"
                    )

                # References collected from image export; RT Struct uses them
                # when an image series is exported in the same phase.
                ct_series_uid_for_struct: str | None = None
                ct_sop_class_uid_for_struct: str | None = None
                ct_sop_instance_uids_for_struct: list[str] = []

                # ----------------------------------------------------------
                # Image Series / DRR export from image-type meshes
                # ----------------------------------------------------------
                if ct_objects and (export_image_series or export_drr):
                    t_start = phase_start + slot * type_span
                    voxel_messages: list[str] = []
                    hu_array, origin, _dimensions = yield from _run_subtask(
                        voxelize_objects_to_hu_iter(
                            ct_objects,
                            voxel_size=voxel_size_m,
                            padding=0,
                            bbox_override=padded_bounds,
                            apply_modifiers=apply_modifiers,
                            depsgraph=depsgraph,
                            background_value=background_value,
                            messages=voxel_messages,
                            prepared=prepared_geometry,
                            allow_empty=num_phases > 1,
                            value_for_object=partial(_image_intensity, modality=config["modality_key"]),
                            use_object_priority=ui_feature_visible(props, UI_FEATURE_OBJECT_PRIORITY),
                        ),
                        t_start,
                        t_start + type_span * 0.45,
                    )
                    for message in voxel_messages:
                        self.report({'WARNING'}, f"Frame {frame}: {message}")

                    if export_image_series:
                        write_start = phase_start + slot * type_span
                        slot += 1
                        image_series_uid = shared_constants.generate_uid()
                        hu_array_to_export = yield from _run_subtask(
                            _apply_configured_artifacts_iter(
                                hu_array,
                                props,
                                phase_index=phase_index,
                            ),
                            write_start + type_span * 0.45,
                            write_start + type_span * 0.55,
                        )
                        result = yield from _run_subtask(
                            export_voxel_grid_to_dicom_iter(
                                hu_array_to_export,
                                voxel_size_m,
                                output_dir,
                                origin,
                                patient_name=props.patient_name,
                                patient_id=props.patient_id,
                                patient_sex=props.patient_sex,
                                patient_birth_date=getattr(props, "patient_birth_date", ""),
                                series_description=describe(),
                                direct_hu=True,
                                patient_position=props.patient_position,
                                dicom_modality=dicom_modality,
                                mr_weighting=config['modality_key'] if dicom_modality == "MR" else None,
                                study_id=getattr(props, "study_id", "1"),
                                accession_number=getattr(props, "accession_number", "1"),
                                study_datetime=config['study_datetime'],
                                study_instance_uid=study_uid,
                                frame_of_reference_uid=frame_of_ref_uid,
                                series_instance_uid=image_series_uid,
                                series_number=phase_index,
                                number_of_temporal_positions=num_phases if num_phases > 1 else None,
                                temporal_position_index=phase_index if num_phases > 1 else None,
                                temporal_position_identifier=phase_index if num_phases > 1 else None,
                                phase_index=phase_index if num_phases > 1 else None,
                                derivation_description=(
                                    f"Synthetic {dicom_modality} voxelization from Blender geometry; "
                                    f"artifact seed {getattr(props, 'artifact_seed', 0)}; phase {phase_index}"
                                ),
                            ),
                            write_start + type_span * 0.55,
                            write_start + type_span,
                        )
                        if 'error' in result:
                            return result

                        # Capture references for RTStruct to link back.
                        ct_series_uid_for_struct = image_series_uid
                        ct_sop_class_uid_for_struct = result.get('sop_class_uid')
                        ct_sop_instance_uids_for_struct = list(result.get('sop_instance_uids') or [])
                        # The slices are written; drop the artifact copy so it
                        # does not stay alive through the DRR and dose stages.
                        hu_array_to_export = None

                    if export_drr:
                        write_start = phase_start + slot * type_span
                        progress_start = write_start if export_image_series else write_start + type_span * 0.45
                        slot += 1
                        drr_volume = hu_array
                        if dicom_modality == "MR":
                            # MR intensities are signal, not attenuation, and the
                            # MR background (0) would read as water. Re-voxelize
                            # with CT numbers and an air background for the DRR,
                            # releasing the MR grid first so only one is held.
                            hu_array = drr_volume = None
                            drr_volume, _drr_origin, _drr_dims = yield from _run_subtask(
                                voxelize_objects_to_hu_iter(
                                    ct_objects,
                                    voxel_size=voxel_size_m,
                                    padding=0,
                                    bbox_override=padded_bounds,
                                    apply_modifiers=apply_modifiers,
                                    depsgraph=depsgraph,
                                    background_value=AIR_DENSITY,
                                    prepared=prepared_geometry,
                                    allow_empty=num_phases > 1,
                                    value_for_object=_drr_hu_for_mr_export,
                                    use_object_priority=ui_feature_visible(props, UI_FEATURE_OBJECT_PRIORITY),
                                ),
                                progress_start,
                                progress_start + (write_start + type_span - progress_start) * 0.5,
                            )
                            progress_start += (write_start + type_span - progress_start) * 0.5
                        drr_series_uid = shared_constants.generate_uid()
                        projection_image, projection_metadata = yield from _run_subtask(
                            generate_drr_from_hu_volume_iter(
                                drr_volume,
                                voxel_size_m,
                                origin,
                                context.scene,
                                camera_obj,
                                resolution_scale=get_float_prop(props, "drr_resolution_scale", 1.0),
                                # Percentile auto-windowing varies per image;
                                # use the fixed physical mapping for 4D so
                                # intensities are comparable across phases.
                                fixed_normalization=num_phases > 1,
                                water_attenuation_coefficient_m_inv=get_float_prop(
                                    props,
                                    "drr_water_attenuation_m_inv",
                                    20.0,
                                ),
                            ),
                            progress_start,
                            write_start + type_span,
                        )
                        filename = (
                            f"Phase_{phase_index:03d}_DRR.dcm"
                            if num_phases > 1 else
                            "DRR_Image_0001.dcm"
                        )
                        drr_description = describe(
                            "" if "DRR" in series_description_base.upper() else " - DRR"
                        )
                        result = export_projection_to_dicom(
                            projection_image,
                            output_dir,
                            filename=filename,
                            patient_name=props.patient_name,
                            patient_id=props.patient_id,
                            patient_sex=props.patient_sex,
                            patient_birth_date=getattr(props, "patient_birth_date", ""),
                            patient_position=props.patient_position,
                            series_description=drr_description,
                            study_id=getattr(props, "study_id", "1"),
                            accession_number=getattr(props, "accession_number", "1"),
                            study_datetime=config['study_datetime'],
                            pixel_spacing_mm=projection_metadata.get("pixel_spacing_mm"),
                            image_position_patient=projection_metadata.get("image_position_patient"),
                            image_orientation_patient=projection_metadata.get("image_orientation_patient"),
                            study_instance_uid=study_uid,
                            frame_of_reference_uid=frame_of_ref_uid,
                            series_instance_uid=drr_series_uid,
                            series_number=phase_index + (len(frames) if export_image_series else 0),
                            instance_number=1,
                            number_of_temporal_positions=num_phases if num_phases > 1 else None,
                            temporal_position_index=phase_index if num_phases > 1 else None,
                            temporal_position_identifier=phase_index if num_phases > 1 else None,
                            derivation_description=(
                                "Synthetic monoenergetic DRR from Blender geometry; "
                                f"water attenuation coefficient "
                                f"{projection_metadata['water_attenuation_coefficient_m_inv']:.6g} m^-1"
                            ),
                        )
                        if 'error' in result:
                            return result
                        projection_image = drr_volume = None

                    # Release the image grid before the dose stage: the peak
                    # memory estimate treats the image and dose stages as
                    # separate high-water marks, not one on top of the other.
                    hu_array = None

                # ----------------------------------------------------------
                # RT Dose export
                # ----------------------------------------------------------
                if export_rtdose and dose_objects:
                    t_start = phase_start + slot * type_span
                    slot += 1

                    dose_messages: list[str] = []
                    dose_array, dose_origin, _dose_dims = yield from _run_subtask(
                        voxelize_objects_to_dose_iter(
                            dose_objects,
                            voxel_size=voxel_size_m,
                            padding=0,
                            bbox_override=padded_bounds,
                            apply_modifiers=apply_modifiers,
                            depsgraph=depsgraph,
                            accumulate=getattr(props, "dose_accumulation", "SUM") == "SUM",
                            messages=dose_messages,
                            prepared=prepared_geometry,
                            allow_empty=num_phases > 1,
                        ),
                        t_start,
                        t_start + type_span * 0.9,
                    )
                    for message in dose_messages:
                        self.report({'WARNING'}, f"Frame {frame}: {message}")

                    dose_series_uid = shared_constants.generate_uid()
                    result = export_rtdose_to_dicom(
                        dose_array,
                        voxel_size_m,
                        dose_origin,
                        output_dir,
                        patient_name=props.patient_name,
                        patient_id=props.patient_id,
                        patient_sex=props.patient_sex,
                        patient_birth_date=getattr(props, "patient_birth_date", ""),
                        patient_position=props.patient_position,
                        series_description=describe(" - RT Dose"),
                        dose_type=getattr(props, "dose_type", "PHYSICAL"),
                        dose_summation_type=getattr(props, "dose_summation_type", "PLAN"),
                        study_id=getattr(props, "study_id", "1"),
                        accession_number=getattr(props, "accession_number", "1"),
                        study_datetime=config['study_datetime'],
                        study_instance_uid=study_uid,
                        frame_of_reference_uid=frame_of_ref_uid,
                        series_instance_uid=dose_series_uid,
                        series_number=phase_index + len(frames) * (int(export_image_series) + int(export_drr)),
                        phase_index=phase_index if num_phases > 1 else None,
                        derivation_description=(
                            "Synthetic plan-level RT Dose voxelized from Blender geometry"
                        ),
                    )
                    if 'error' in result:
                        return result
                    # Do not carry this phase's dose grid into the next phase.
                    dose_array = None

                # ----------------------------------------------------------
                # RT Structure Set export
                # ----------------------------------------------------------
                if export_rtstruct and struct_objects:
                    t_start = phase_start + slot * type_span
                    slot += 1

                    struct_series_uid = shared_constants.generate_uid()
                    # bbox_min for RTSTRUCT uses the padded grid origin:
                    # padded_bounds = (min_x, max_x, min_y, max_y, min_z, max_z)
                    struct_bbox_min = Vector((padded_bounds[0], padded_bounds[2], padded_bounds[4]))
                    result = yield from _run_subtask(
                        export_rtstruct_to_dicom_iter(
                            struct_objects,
                            bbox_min=struct_bbox_min,
                            voxel_size=voxel_size_m,
                            n_slices=estimated_depth,
                            output_dir=output_dir,
                            depsgraph=depsgraph,
                            patient_name=props.patient_name,
                            patient_id=props.patient_id,
                            patient_sex=props.patient_sex,
                            patient_birth_date=getattr(props, "patient_birth_date", ""),
                            series_description=describe(" - RT Structure"),
                            study_id=getattr(props, "study_id", "1"),
                            accession_number=getattr(props, "accession_number", "1"),
                            study_datetime=config['study_datetime'],
                            apply_modifiers=apply_modifiers,
                            study_instance_uid=study_uid,
                            frame_of_reference_uid=frame_of_ref_uid,
                            series_instance_uid=struct_series_uid,
                            series_number=phase_index + len(frames) * (
                                int(export_image_series) + int(export_drr) + int(export_rtdose)
                            ),
                            phase_index=phase_index if num_phases > 1 else None,
                            referenced_ct_series_instance_uid=ct_series_uid_for_struct,
                            referenced_ct_sop_class_uid=ct_sop_class_uid_for_struct,
                            referenced_ct_sop_instance_uids=ct_sop_instance_uids_for_struct,
                            derivation_description=(
                                "Synthetic RT Structure Set contoured from Blender geometry"
                            ),
                        ),
                        t_start,
                        t_start + type_span,
                    )
                    if 'error' in result:
                        return result
                    for warning in result.get('warnings') or []:
                        self.report({'WARNING'}, warning)

                yield phase_end
        finally:
            context.scene.frame_set(saved_frame, subframe=saved_subframe)

        return {'success': f"Successfully exported {num_phases} phase(s) [{types_label}] to {final_output_dir}"}


__all__ = ["DICOMATOR_OT_export_dicom"]
