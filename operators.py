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
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from types import SimpleNamespace
from typing import Callable, Generator, Iterable, Sequence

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
from .dicom_common import StudyDetails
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
    if os.path.islink(final_output_dir):
        raise ValueError("Choose a real export directory, not a symbolic link")
    if os.path.lexists(final_output_dir):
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
    if os.path.islink(final_output_dir):
        raise ValueError("Export destination became a symbolic link")
    if os.path.isdir(final_output_dir):
        os.rmdir(final_output_dir)
    os.replace(staging_dir, final_output_dir)


class _ExportError(Exception):
    """A problem that ends the export and is shown to the user as written."""


def _raise_on_error(result: dict) -> dict:
    """Return a writer's result, turning a reported failure into an exception."""
    if 'error' in result:
        raise _ExportError(result['error'])
    return result


@dataclass(frozen=True)
class _ExportGrid:
    """The voxel grid shared by every object and phase of one export.

    A single grid keeps the files in one coordinate space, which is what makes
    their common Frame of Reference UID meaningful.
    """

    #: Evaluated geometry by object, reused by the voxelizer. ``None`` for 4D
    #: exports, whose geometry is rebuilt in every phase.
    prepared: dict | None
    #: ``(min_x, max_x, min_y, max_y, min_z, max_z)`` in metres, unpadded.
    bounds: tuple[float, float, float, float, float, float]
    padded_bounds: tuple[float, float, float, float, float, float]
    #: Voxel counts ``(width, height, depth)``.
    size: tuple[int, int, int]


@dataclass(frozen=True)
class _PhaseExport:
    """Everything the output stages need to know about one phase."""

    context: bpy.types.Context
    config: dict
    report: Callable[[set, str], None]
    grid: _ExportGrid
    study: StudyDetails
    depsgraph: bpy.types.Depsgraph
    camera: bpy.types.Object | None
    frame: int
    phase_index: int
    num_phases: int

    @property
    def props(self):
        return self.config['props']

    @property
    def is_4d(self) -> bool:
        return self.num_phases > 1

    @property
    def file_phase(self) -> int | None:
        """Phase number used in file names, or ``None`` for a single phase."""
        return self.phase_index if self.is_4d else None

    @property
    def temporal_position(self) -> dict[str, int | None]:
        """DICOM temporal position arguments for the image writers."""
        return dict(
            number_of_temporal_positions=self.num_phases if self.is_4d else None,
            temporal_position_index=self.file_phase,
            temporal_position_identifier=self.file_phase,
        )

    def describe(self, type_suffix: str = "") -> str:
        """Return the series description for one output of this phase.

        The phase and output type are what tell the series of one export
        apart, so a long description gives way to them rather than pushing
        them past the 64-byte limit.
        """
        phase_suffix = ""
        if self.is_4d:
            # Label phases with their position in the respiratory/acquisition
            # cycle starting at 0% (4DCT convention).
            percent = ((self.phase_index - 1) / self.num_phases) * 100.0
            phase_suffix = f" - Phase {self.phase_index} ({percent:.1f}%)"
        return describe_with_suffix(
            _series_description(self.props.series_description), phase_suffix + type_suffix, "DICOMator Export"
        )

    def series_number(self, *preceding_outputs: str) -> int:
        """Number this phase's series after all phases of the preceding outputs."""
        enabled = sum(int(self.config[output]) for output in preceding_outputs)
        return self.phase_index + self.num_phases * enabled

    def voxelize_iter(self, voxelizer, objects, messages=None, **options):
        """Voxelize ``objects`` onto the shared grid with ``voxelizer``."""
        return voxelizer(
            objects,
            voxel_size=self.config['voxel_size_m'],
            padding=0,
            bbox_override=self.grid.padded_bounds,
            apply_modifiers=self.config['apply_modifiers'],
            depsgraph=self.depsgraph,
            messages=messages,
            prepared=self.grid.prepared,
            allow_empty=self.is_4d,
            **options,
        )

    def warn(self, messages: Iterable[str]) -> None:
        for message in messages:
            self.report({'WARNING'}, f"Frame {self.frame}: {message}")


def _measure_export_grid_iter(
    context: bpy.types.Context, config: dict, start: float, end: float,
) -> Generator[float, None, _ExportGrid]:
    """Find the unified bounding box of every exported object, and its grid.

    A single-phase export prepares each mesh here (BVH + bounds) and reuses
    that geometry during voxelization. A 4D export must re-evaluate per frame,
    so it only sweeps the bounds.
    """
    frames = config['frames']
    apply_modifiers = config['apply_modifiers']
    prepared = None
    if len(frames) == 1:
        scene = context.scene
        saved_frame, saved_subframe = scene.frame_current, scene.frame_subframe
        scene.frame_set(int(frames[0]), subframe=float(config.get('subframe', 0.0)))
        try:
            prepared = yield from _run_subtask(
                prepare_object_geometry_iter(
                    config['export_objects'],
                    context.evaluated_depsgraph_get(),
                    apply_modifiers=apply_modifiers,
                ),
                start,
                end,
            )
        finally:
            scene.frame_set(saved_frame, subframe=saved_subframe)
        if not prepared:
            raise _ExportError("No valid mesh geometry found in the selected objects")
        # Even entries are minima and odd entries maxima.
        object_bounds = [geometry[1] for geometry in prepared.values()]
        bounds = tuple(
            (max if side % 2 else min)(each[side] for each in object_bounds) for side in range(6)
        )
    else:
        bounds = yield from _run_subtask(
            _bounds_across_frames_iter(context, config['export_objects'], frames, apply_modifiers=apply_modifiers),
            start,
            end,
        )
    padded_bounds = _pad_bounds(bounds, config['voxel_size_m'], 1)
    return _ExportGrid(
        prepared, bounds, padded_bounds, _estimate_grid_dimensions(padded_bounds, config['voxel_size_m'])
    )


def _check_export_grid(grid: _ExportGrid, context: bpy.types.Context, config: dict, report) -> None:
    """Refuse grids that DICOM cannot store or that exceed the guardrails."""
    props = config['props']
    width, height, depth = grid.size
    if config['export_image_series']:
        validate_dicom_pixel_size(width, height, bytes_per_pixel=2)
    if config['export_rtdose']:
        validate_dicom_pixel_size(width, height, bytes_per_pixel=4, frames=depth)
    total_voxels = width * height * depth
    peak_bytes = estimate_export_memory(total_voxels, props, context.scene)
    if not grid_limits_exceeded(width, height, depth, peak_bytes):
        return
    bounds = grid.bounds
    size_text = (
        f"{width}x{height}x{depth} "
        f"({total_voxels:,} voxels). "
        f"Estimated peak memory: {peak_bytes / (1024**3):.2f} GiB. "
        f"Selection size: {(bounds[1] - bounds[0]):.3f}x{(bounds[3] - bounds[2]):.3f}x{(bounds[5] - bounds[4]):.3f}m."
    )
    if not oversized_grids_allowed(props):
        raise _ExportError(
            f"Voxel grid too large: {size_text} "
            f"Limits: {describe_grid_limits()}. "
            "Increase the voxel spacing or enable 'Allow Oversized Grids' "
            "in the Export panel (Research mode)."
        )
    report(
        {'WARNING'},
        f"Voxel grid very large: {size_text} "
        "Continuing anyway (oversized grids allowed). "
        "This may be slow or run out of memory.",
    )


def _export_images_iter(
    phase: _PhaseExport, start: float, span: float,
) -> Generator[float, None, dict | None]:
    """Voxelize the image meshes once, then write the CT/MR series and/or DRR.

    Each enabled output takes ``span`` of the progress bar. Returns the image
    series references for the RT Structure Set, or ``None`` without a series.
    """
    config = phase.config
    is_mr = config['dicom_modality'] == "MR"
    if is_mr and not config['export_image_series'] and config['export_drr']:
        yield from _write_drr_iter(phase, None, None, start, start + span)
        return None
    messages: list[str] = []
    grid, origin, _size = yield from _run_subtask(
        phase.voxelize_iter(
            voxelize_objects_to_hu_iter,
            config['ct_objects'],
            messages,
            # MR represents air as signal void (0), not as -1000 HU.
            background_value=0.0 if is_mr else AIR_DENSITY,
            value_for_object=partial(_image_intensity, modality=config['modality_key']),
            use_object_priority=ui_feature_visible(phase.props, UI_FEATURE_OBJECT_PRIORITY),
        ),
        start,
        start + span * 0.45,
    )
    phase.warn(messages)

    references = None
    drr_start, drr_end = start + span * 0.45, start + span
    if config['export_image_series']:
        references = yield from _write_image_series_iter(phase, grid, origin, start + span * 0.45, start + span)
        drr_start, drr_end = start + span, start + 2 * span
    if config['export_drr']:
        if is_mr:
            # MR intensities are signal, not attenuation. Release them before
            # the DRR stage voxelizes CT numbers, so only one grid is held.
            grid = None
        yield from _write_drr_iter(phase, grid, origin, drr_start, drr_end)
    return references


def _write_image_series_iter(
    phase: _PhaseExport, voxels: np.ndarray, origin: Vector, start: float, end: float,
) -> Generator[float, None, dict]:
    """Apply the artifacts and write one CT or MR series."""
    config, props = phase.config, phase.props
    modality = config['dicom_modality']
    artifacts_end = start + (end - start) * 0.1 / 0.55
    image = yield from _run_subtask(
        _apply_configured_artifacts_iter(voxels, props, phase_index=phase.phase_index), start, artifacts_end,
    )
    series_uid = shared_constants.generate_uid()
    result = yield from _run_subtask(
        export_voxel_grid_to_dicom_iter(
            image,
            config['voxel_size_m'],
            config['output_dir'],
            origin,
            study=phase.study,
            series_description=phase.describe(),
            direct_hu=True,
            dicom_modality=modality,
            mr_weighting=config['modality_key'] if modality == "MR" else None,
            series_instance_uid=series_uid,
            series_number=phase.series_number(),
            phase_index=phase.file_phase,
            derivation_description=(
                f"Synthetic {modality} voxelization from Blender geometry; "
                f"artifact seed {getattr(props, 'artifact_seed', 0)}; phase {phase.phase_index}"
            ),
            **phase.temporal_position,
        ),
        artifacts_end,
        end,
    )
    _raise_on_error(result)
    return dict(
        referenced_ct_series_instance_uid=series_uid,
        referenced_ct_sop_class_uid=result.get('sop_class_uid'),
        referenced_ct_sop_instance_uids=list(result.get('sop_instance_uids') or []),
    )


def _write_drr_iter(
    phase: _PhaseExport, hu_volume: np.ndarray | None, origin: Vector | None, start: float, end: float,
) -> Generator[float, None, None]:
    """Project the CT numbers through the scene camera and write the DRR.

    Pass ``hu_volume=None`` for an MR export: its background (0) would read as
    water, so CT numbers are voxelized here with an air background.
    """
    config, props = phase.config, phase.props
    if hu_volume is None:
        middle = start + (end - start) * 0.5
        messages: list[str] = []
        hu_volume, origin, _size = yield from _run_subtask(
            phase.voxelize_iter(
                voxelize_objects_to_hu_iter,
                config['ct_objects'],
                messages,
                background_value=AIR_DENSITY,
                value_for_object=_drr_hu_for_mr_export,
                use_object_priority=ui_feature_visible(props, UI_FEATURE_OBJECT_PRIORITY),
            ),
            start,
            middle,
        )
        phase.warn(messages)
        start = middle
    projection, metadata = yield from _run_subtask(
        generate_drr_from_hu_volume_iter(
            hu_volume,
            config['voxel_size_m'],
            origin,
            phase.context.scene,
            phase.camera,
            resolution_scale=get_float_prop(props, "drr_resolution_scale", 1.0),
            # Percentile auto-windowing varies per image; use the fixed
            # physical mapping for 4D so intensities are comparable across
            # phases.
            fixed_normalization=phase.is_4d,
            water_attenuation_coefficient_m_inv=get_float_prop(props, "drr_water_attenuation_m_inv", 20.0),
        ),
        start,
        end,
    )
    named_drr = "DRR" in _series_description(props.series_description).upper()
    _raise_on_error(export_projection_to_dicom(
        projection,
        config['output_dir'],
        filename=f"Phase_{phase.phase_index:03d}_DRR.dcm" if phase.is_4d else "DRR_Image_0001.dcm",
        study=phase.study,
        series_description=phase.describe("" if named_drr else " - DRR"),
        pixel_spacing_mm=metadata.get("pixel_spacing_mm"),
        image_position_patient=metadata.get("image_position_patient"),
        image_orientation_patient=metadata.get("image_orientation_patient"),
        series_instance_uid=shared_constants.generate_uid(),
        series_number=phase.series_number('export_image_series'),
        instance_number=1,
        derivation_description=(
            "Synthetic monoenergetic DRR from Blender geometry; "
            f"water attenuation coefficient "
            f"{metadata['water_attenuation_coefficient_m_inv']:.6g} m^-1"
        ),
        **phase.temporal_position,
    ))


def _export_dose_iter(phase: _PhaseExport, start: float, span: float) -> Generator[float, None, None]:
    """Voxelize the dose meshes and write the RT Dose and its RT Plan."""
    config, props = phase.config, phase.props
    messages: list[str] = []
    dose, origin, _size = yield from _run_subtask(
        phase.voxelize_iter(
            voxelize_objects_to_dose_iter,
            config['dose_objects'],
            messages,
            accumulate=getattr(props, "dose_accumulation", "SUM") == "SUM",
        ),
        start,
        start + span * 0.9,
    )
    phase.warn(messages)
    _raise_on_error(export_rtdose_to_dicom(
        dose,
        config['voxel_size_m'],
        origin,
        config['output_dir'],
        study=phase.study,
        series_description=phase.describe(" - RT Dose"),
        dose_type=getattr(props, "dose_type", "PHYSICAL"),
        dose_summation_type=getattr(props, "dose_summation_type", "PLAN"),
        series_instance_uid=shared_constants.generate_uid(),
        series_number=phase.series_number('export_image_series', 'export_drr'),
        phase_index=phase.file_phase,
        derivation_description="Synthetic plan-level RT Dose voxelized from Blender geometry",
    ))


def _export_structures_iter(
    phase: _PhaseExport, image_references: dict | None, start: float, span: float,
) -> Generator[float, None, None]:
    """Contour the structure meshes and write the RT Structure Set."""
    config = phase.config
    min_x, _max_x, min_y, _max_y, min_z, _max_z = phase.grid.padded_bounds
    result = yield from _run_subtask(
        export_rtstruct_to_dicom_iter(
            config['struct_objects'],
            bbox_min=Vector((min_x, min_y, min_z)),
            voxel_size=config['voxel_size_m'],
            n_slices=phase.grid.size[2],
            output_dir=config['output_dir'],
            depsgraph=phase.depsgraph,
            study=phase.study,
            series_description=phase.describe(" - RT Structure"),
            apply_modifiers=config['apply_modifiers'],
            series_instance_uid=shared_constants.generate_uid(),
            series_number=phase.series_number('export_image_series', 'export_drr', 'export_rtdose'),
            phase_index=phase.file_phase,
            derivation_description="Synthetic RT Structure Set contoured from Blender geometry",
            **(image_references or {}),
        ),
        start,
        start + span,
    )
    for warning in _raise_on_error(result).get('warnings') or []:
        phase.report({'WARNING'}, warning)


def _phase_camera(context: bpy.types.Context, depsgraph, frame: int, warn_once) -> bpy.types.Object:
    """Return the evaluated camera for this frame's DRR."""
    camera = context.scene.camera
    camera_error = drr_camera_error(camera)
    if camera_error:
        raise _ExportError(f"Frame {frame}: {camera_error}")
    camera = camera.evaluated_get(depsgraph)
    camera_error = drr_camera_error(camera)
    if camera_error:
        raise _ExportError(f"Frame {frame}: {camera_error}")
    if camera.data.type == 'PERSP':
        warn_once("Perspective DRRs omit patient-space geometry")
    return camera


def _export_phase_iter(
    context: bpy.types.Context,
    config: dict,
    report,
    grid: _ExportGrid,
    study: StudyDetails,
    phase_index: int,
    warn_once: Callable[[str], None],
    start: float,
    end: float,
) -> Generator[float, None, None]:
    """Write every enabled output for one frame, sharing progress equally."""
    frame = config['frames'][phase_index - 1]
    outputs = ('export_image_series', 'export_drr', 'export_rtdose', 'export_rtstruct')
    num_outputs = max(1, sum(bool(config[output]) for output in outputs))

    context.scene.frame_set(frame, subframe=float(config.get('subframe', 0.0)))
    depsgraph = context.evaluated_depsgraph_get()
    check_end = start + 0.02 * (end - start) / num_outputs
    non_manifold = yield from _run_subtask(
        _non_manifold_names_iter(
            config['export_objects'], apply_modifiers=config['apply_modifiers'], depsgraph=depsgraph,
        ),
        start,
        check_end,
    )
    if non_manifold:
        shown = ", ".join(non_manifold[:5])
        suffix = "..." if len(non_manifold) > 5 else ""
        report(
            {'WARNING'},
            f"Frame {frame}: Non-manifold meshes may voxelize/contour incorrectly: {shown}{suffix}",
        )
    phase = _PhaseExport(
        context=context,
        config=config,
        report=report,
        grid=grid,
        study=study,
        depsgraph=depsgraph,
        camera=_phase_camera(context, depsgraph, frame, warn_once) if config['export_drr'] else None,
        frame=frame,
        phase_index=phase_index,
        num_phases=len(config['frames']),
    )
    yield check_end

    span = (end - check_end) / num_outputs
    position = check_end
    image_references = None
    if config['ct_objects'] and (config['export_image_series'] or config['export_drr']):
        # Each stage frees its grids on return: the peak memory estimate
        # treats the image and dose stages as separate high-water marks.
        image_references = yield from _export_images_iter(phase, position, span)
        position += span * (int(config['export_image_series']) + int(config['export_drr']))
    if config['export_rtdose'] and config['dose_objects']:
        yield from _export_dose_iter(phase, position, span)
        position += span
    if config['export_rtstruct'] and config['struct_objects']:
        yield from _export_structures_iter(phase, image_references, position, span)
    yield end


class DICOMATOR_OT_export_dicom(Operator):
    """Export selected meshes to enabled DICOM outputs (ESC cancels)."""

    bl_idname = "dicomator.export_dicom"
    bl_label = "Export to DICOM"
    bl_options = {'REGISTER'}

    _timer = None
    _job = None
    _staging_dir = None
    _final_output_dir = None
    _synchronous = False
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
        DICOMATOR_OT_export_dicom._running = True
        self._synchronous = bool(getattr(getattr(bpy, "app", None), "background", False)
                                 or getattr(context, "window", None) is None)
        if self._synchronous:
            return self._drain(context, float("inf"))
        try:
            window_manager.progress_begin(0, 1)
            context.workspace.status_text_set("DICOMator: exporting... (ESC to cancel)")
            self._timer = window_manager.event_timer_add(0.02, window=context.window)
            if not window_manager.modal_handler_add(self):
                raise RuntimeError("Blender could not register the modal export handler")
        except Exception as exc:
            finish_error = self._finish(context, commit=False)
            message = f"Cannot start background export: {exc}"
            if finish_error:
                message += f"; {finish_error}"
            self.report({'ERROR'}, message)
            return {'CANCELLED'}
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

        return self._drain(context, time.monotonic() + _MODAL_TIME_BUDGET_S)

    def _drain(self, context, deadline: float):
        progress = None
        try:
            while time.monotonic() < deadline:
                progress = next(self._job)
            if progress is not None and not self._synchronous:
                context.window_manager.progress_update(float(progress))
        except StopIteration as stop:
            outcome = stop.value or {}
            if 'error' in outcome:
                finish_error = self._finish(context, commit=False)
                message = outcome['error']
                if finish_error:
                    message += f"; {finish_error}"
                self.report({'ERROR'}, message)
                return {'CANCELLED'}
            finish_error = self._finish(context, commit=True)
            if finish_error:
                self.report({'ERROR'}, finish_error)
                return {'CANCELLED'}
            self.report({'INFO'}, outcome.get('success', "DICOM export complete"))
            return {'FINISHED'}
        except Exception as exc:
            finish_error = self._finish(context, commit=False)
            message = f"Export failed: {exc}"
            if finish_error:
                message += f"; {finish_error}"
            self.report({'ERROR'}, message)
            return {'CANCELLED'}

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
                if commit and len(errors) == 1:
                    # The export is complete but publishing failed (e.g. a
                    # competing writer populated the destination). Preserve it.
                    errors.append(f"Complete export retained at {staging_dir}")
                else:
                    try:
                        shutil.rmtree(staging_dir)
                    except Exception as cleanup_exc:
                        errors.append(f"staging cleanup: {cleanup_exc}")
        finally:
            if not self._synchronous:
                try:
                    context.workspace.status_text_set(None)
                except Exception as exc:
                    errors.append(f"status cleanup: {exc}")
                try:
                    window_manager.progress_end()
                except Exception as exc:
                    errors.append(f"progress cleanup: {exc}")
            self._synchronous = False
        return f"Could not finalize DICOM export: {'; '.join(errors)}" if errors else None

    def _export_job(self, context: bpy.types.Context, config: dict) -> Generator[float, None, dict[str, str]]:
        """Generator that performs the full export, yielding 0..1 progress."""

        props = config['props']
        scene = context.scene
        num_phases = len(config['frames'])
        saved_frame, saved_subframe = scene.frame_current, scene.frame_subframe
        work_start = 0.03
        try:
            grid = yield from _measure_export_grid_iter(context, config, 0.01, work_start)
            _check_export_grid(grid, context, config, self.report)

            # One set of details, so all outputs belong to one study and
            # frame of reference.
            study = StudyDetails(
                patient_name=props.patient_name,
                patient_id=props.patient_id,
                patient_sex=props.patient_sex,
                patient_birth_date=getattr(props, "patient_birth_date", ""),
                patient_position=props.patient_position,
                study_id=getattr(props, "study_id", "1"),
                accession_number=getattr(props, "accession_number", "1"),
                study_datetime=config['study_datetime'],
                study_instance_uid=shared_constants.generate_uid(),
                frame_of_reference_uid=shared_constants.generate_uid(),
            )
            labels = {
                'export_image_series': config['dicom_modality'],
                'export_drr': "DRR",
                'export_rtdose': "RT Dose",
                'export_rtstruct': "RT Structure",
            }
            types_label = " + ".join(label for output, label in labels.items() if config[output])
            width, height, depth = grid.size
            self.report(
                {'INFO'},
                (
                    f"Exporting {num_phases} phase(s) [{types_label}] "
                    f"lateral {config['lateral_mm']}mm / axial {config['axial_mm']}mm. "
                    f"Grid: {width}x{height}x{depth}. "
                    f"Shared StudyUID: {study.study_instance_uid[:12]}... "
                    f"ForUID: {study.frame_of_reference_uid[:12]}..."
                ),
            )
            shown_warnings: set[str] = set()

            def warn_once(message: str) -> None:
                """Report a warning in the first phase that raises it only."""
                if message not in shown_warnings:
                    shown_warnings.add(message)
                    self.report({'WARNING'}, message)

            phase_span = (1.0 - work_start) / num_phases
            for phase_index in range(1, num_phases + 1):
                phase_start = work_start + phase_span * (phase_index - 1)
                yield from _export_phase_iter(
                    context, config, self.report, grid, study, phase_index, warn_once,
                    phase_start, phase_start + phase_span,
                )
        except _ExportError as exc:
            return {'error': str(exc)}
        finally:
            scene.frame_set(saved_frame, subframe=saved_subframe)

        return {
            'success': f"Successfully exported {num_phases} phase(s) [{types_label}] to {config['final_output_dir']}"
        }


__all__ = ["DICOMATOR_OT_export_dicom"]
