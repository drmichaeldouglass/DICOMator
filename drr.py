"""Digital reconstructed radiograph (DRR) generation helpers."""
from __future__ import annotations

import math
from typing import Callable, Generator, Optional, Sequence

import bpy
import numpy as np
from mathutils import Vector

from .constants import (
    DRR_RAYS_PER_CHUNK, estimate_peak_memory_bytes_for_props,
    resolve_export_outputs, resolve_positive_voxel_size, validate_dicom_pixel_size, validate_numeric_array,
)
from .utils import get_float_prop

ProgressCallback = Optional[Callable[[int, int], None]]
DRRResult = tuple[np.ndarray, dict[str, object]]
DRRGenerator = Generator[tuple[int, int], None, DRRResult]


def drr_camera_error(camera_obj: bpy.types.Object | None) -> str | None:
    """Return the reason this camera cannot produce a planar DRR."""
    if camera_obj is None or camera_obj.type != 'CAMERA':
        return "Set an active scene camera for DRR export"
    if camera_obj.data.type not in {'ORTHO', 'PERSP'}:
        return "DRR export requires an orthographic or perspective camera"
    matrix = getattr(camera_obj, "matrix_world", None)
    if matrix is not None:
        try:
            _camera_rotation(matrix)
        except ValueError as exc:
            return str(exc)
    return None


def _camera_rotation(matrix) -> np.ndarray:
    rotation = np.array(matrix.to_3x3(), dtype=np.float64)
    lengths = np.linalg.norm(rotation, axis=0)
    if not np.isfinite(rotation).all() or np.any(lengths <= 1e-12):
        raise ValueError("DRR camera transform has zero scale or non-finite values")
    rotation /= lengths
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError("DRR camera transform is sheared; remove camera or parent shear")
    return rotation


def resolve_drr_detector_size(scene: bpy.types.Scene, resolution_scale: float = 1.0) -> tuple[int, int]:
    """Return the DRR detector size in pixels from the active render settings."""

    render = scene.render
    percentage = int(render.resolution_percentage)
    scale = max(0.1, float(resolution_scale))
    # Blender renders at ``resolution * percentage // 100`` (whole pixels,
    # rounded down); start from that size so a DRR at scale 1.0 matches a
    # render from the same camera pixel for pixel.
    render_width = int(render.resolution_x) * percentage // 100
    render_height = int(render.resolution_y) * percentage // 100
    width = max(1, int(round(render_width * scale)))
    height = max(1, int(round(render_height * scale)))
    return width, height


def estimate_export_memory(total_voxels: int, props, scene: bpy.types.Scene) -> int:
    """Use the actual render dimensions for both sidebar and export checks."""
    detector = None
    if resolve_export_outputs(props)["drr"] and hasattr(scene, "render"):
        detector = resolve_drr_detector_size(scene, get_float_prop(props, "drr_resolution_scale", 1.0))
    return estimate_peak_memory_bytes_for_props(total_voxels, props, detector_size=detector)


def _camera_frame_corners(scene: bpy.types.Scene, camera_obj: bpy.types.Object) -> tuple[Vector, Vector, Vector, Vector]:
    """Return the detector plane corners in camera-local coordinates."""

    frame = [Vector(point) for point in camera_obj.data.view_frame(scene=scene)]
    min_x = min(point.x for point in frame)
    max_x = max(point.x for point in frame)
    min_y = min(point.y for point in frame)
    max_y = max(point.y for point in frame)
    mean_z = sum(point.z for point in frame) / max(1, len(frame))
    bottom_left = Vector((min_x, min_y, mean_z))
    bottom_right = Vector((max_x, min_y, mean_z))
    top_left = Vector((min_x, max_y, mean_z))
    top_right = Vector((max_x, max_y, mean_z))
    return bottom_left, bottom_right, top_left, top_right


def _ray_box_intersections(
    origins: np.ndarray,
    directions: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect a batch of rays with an axis-aligned bounding box."""

    # Parallel rays impose no distance limit when inside the axis slab, and
    # cannot hit it when outside. Replacing zero with a small positive value
    # tilts the ray, losing rays on the upper face and admitting outside rays.
    parallel = directions == 0.0
    safe_directions = np.where(parallel, 1.0, directions)
    t0 = (bounds_min - origins) / safe_directions
    t1 = (bounds_max - origins) / safe_directions
    t_min = np.where(parallel, -np.inf, np.minimum(t0, t1))
    t_max = np.where(parallel, np.inf, np.maximum(t0, t1))
    entry = np.max(t_min, axis=1)
    exit_ = np.min(t_max, axis=1)
    outside_parallel = np.any(
        parallel & ((origins < bounds_min) | (origins > bounds_max)), axis=1
    )
    valid = (
        ~outside_parallel
        & np.any(~parallel, axis=1)
        & (exit_ > np.maximum(entry, 0.0))
    )
    entry = np.where(valid, np.maximum(entry, 0.0), 0.0)
    exit_ = np.where(valid, exit_, 0.0)
    return entry, exit_, valid


def _exact_line_integrals(
    attenuation: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    entry: np.ndarray,
    exit_: np.ndarray,
    bounds_min: np.ndarray,
    voxel_size: np.ndarray,
) -> np.ndarray:
    """Return ``sum(mu * length)`` over every voxel each ray crosses.

    Exact radiological path (Siddon, Med. Phys. 12, 252, 1985), found by
    stepping each ray from one voxel face to the next (Amanatides and Woo,
    1987). ``directions`` are unit vectors, so ray parameters are in metres.
    Rays advance together, one voxel per pass, and leave the batch once done.
    """
    shape = np.array(attenuation.shape)
    flat = attenuation.ravel()
    strides = np.array((shape[1] * shape[2], shape[2], 1))
    integrals = np.zeros(len(origins), dtype=np.float64)

    # Starting voxel. Clipping absorbs rounding on the outer faces.
    relative = (origins + directions * entry[:, None] - bounds_min) / voxel_size
    index = np.clip(np.floor(relative).astype(np.int64), 0, shape - 1)
    voxel = index @ strides

    # Ray parameter of the next face along each axis, and the gap between
    # faces. A ray parallel to an axis never reaches a face on it.
    moving = directions != 0.0
    safe = np.where(moving, directions, 1.0)
    next_face = np.where(
        moving, (bounds_min + (index + (directions > 0.0)) * voxel_size - origins) / safe, np.inf
    ).ravel()
    face_gap = np.where(moving, voxel_size / np.abs(safe), np.inf).ravel()
    voxel_step = (np.sign(directions).astype(np.int64) * strides).ravel()

    ray = np.arange(len(origins))
    position = entry.astype(np.float64)
    end = exit_.astype(np.float64)
    row = 3 * ray
    # A ray crosses at most this many faces. The bound only guards against an
    # endless loop, since each pass moves every ray to its next face.
    for step in range(int(shape.sum()) + 3):
        if step % 8 == 0:
            going = position < end
            if not going.all():
                keep = np.flatnonzero(going)
                if not keep.size:
                    break
                ray, position, end, voxel = ray[keep], position[keep], end[keep], voxel[keep]
                next_face = next_face.reshape(-1, 3)[keep].ravel()
                face_gap = face_gap.reshape(-1, 3)[keep].ravel()
                voxel_step = voxel_step.reshape(-1, 3)[keep].ravel()
                row = 3 * np.arange(len(keep))
        axis = row + np.argmin(next_face.reshape(-1, 3), axis=1)
        face = next_face[axis]
        length = np.maximum(np.minimum(face, end) - position, 0.0)
        # A finished ray may point outside the grid, where its length is zero.
        integrals[ray] += flat.take(voxel, mode="clip") * length
        position = np.maximum(position, face)
        voxel += voxel_step[axis]
        next_face[axis] += face_gap[axis]
    return integrals


#: Line integral ``L = sum(mu * dl)`` (dimensionless) mapped to the top of the
#: uint16 range by the fixed 4D mapping. 40 is about 2 m of water at the default
#: 20 m^-1, so no patient path saturates, while one grey level is still only
#: ~6e-4 attenuation lengths (2 mm of bone is ~0.04, i.e. ~65 levels).
FIXED_MAX_LINE_INTEGRAL = 40.0


def _normalize_projection(line_integrals: np.ndarray, fixed: bool = False) -> np.ndarray:
    """Map line integrals into a 16-bit display-ready DRR image.

    Pixel values are proportional to the line integral ``L``, i.e. to
    ``-ln(I / I0)``, which is what a radiograph's optical density tracks and
    how DRRs are conventionally displayed. Mapping the absorbed fraction
    ``1 - exp(-L)`` instead would saturate: a 30 cm patient already has
    ``L`` ~ 6, where that curve is flat, so bone and soft tissue would differ
    by only a few dozen of the 65535 grey levels.

    When ``fixed`` is True ``L`` is scaled by the constant
    :data:`FIXED_MAX_LINE_INTEGRAL` without percentile stretching, so
    intensities stay comparable across 4D phases.
    """

    integrals = np.clip(line_integrals.astype(np.float32, copy=False), 0.0, None)

    if fixed:
        scaled = np.clip(integrals / np.float32(FIXED_MAX_LINE_INTEGRAL), 0.0, 1.0)
        return np.round(scaled * 65535.0).astype(np.uint16, copy=False)

    radiograph = integrals

    if not np.any(radiograph > 0.0):
        return np.zeros(radiograph.shape, dtype=np.uint16)

    low = float(np.percentile(radiograph, 1.0))
    # The upper limit is taken over attenuated rays only. Measured over the
    # whole detector, a phantom covering a few percent of the frame had all
    # of its dense structures above the 99.5th percentile and clipped to
    # white; rays through air say nothing about the brightest anatomy.
    high = float(np.percentile(radiograph[radiograph > 0.0], 99.5))
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        low = float(radiograph.min())
        high = float(radiograph.max())

    if high == low:
        # A homogeneous slab filling the detector has no contrast to stretch.
        # Use the physical scale used for a 4D acquisition.
        low, high = 0.0, FIXED_MAX_LINE_INTEGRAL

    scale = max(high - low, 1e-6)
    normalized = np.clip((radiograph - low) / scale, 0.0, 1.0)
    return np.round(normalized * 65535.0).astype(np.uint16, copy=False)


def _hu_to_linear_attenuation(
    hu_volume: np.ndarray,
    water_attenuation_coefficient_m_inv: float,
) -> np.ndarray:
    """Convert HU to a non-negative linear attenuation coefficient in m^-1."""

    mu_water = float(water_attenuation_coefficient_m_inv)
    if not np.isfinite(mu_water) or mu_water <= 0.0:
        raise ValueError("water_attenuation_coefficient_m_inv must be finite and greater than zero")
    return np.maximum(
        0.0,
        np.float32(mu_water) * (1.0 + (hu_volume.astype(np.float32) / 1000.0)),
    ).astype(np.float32, copy=False)


def generate_drr_from_hu_volume(
    hu_volume: np.ndarray,
    voxel_size: Sequence[float] | float,
    origin: Vector,
    scene: bpy.types.Scene,
    camera_obj: bpy.types.Object,
    *,
    resolution_scale: float = 1.0,
    progress_callback: ProgressCallback = None,
    fixed_normalization: bool = False,
    water_attenuation_coefficient_m_inv: float = 20.0,
) -> DRRResult:
    """Project ``hu_volume`` into a DRR using the active camera geometry.

    Blocking wrapper around :func:`generate_drr_from_hu_volume_iter`.
    """
    generator = generate_drr_from_hu_volume_iter(
        hu_volume,
        voxel_size,
        origin,
        scene,
        camera_obj,
        resolution_scale=resolution_scale,
        fixed_normalization=fixed_normalization,
        water_attenuation_coefficient_m_inv=water_attenuation_coefficient_m_inv,
    )
    while True:
        try:
            current, total = next(generator)
        except StopIteration as stop:
            return stop.value
        if progress_callback:
            progress_callback(current, total)


def generate_drr_from_hu_volume_iter(
    hu_volume: np.ndarray,
    voxel_size: Sequence[float] | float,
    origin: Vector,
    scene: bpy.types.Scene,
    camera_obj: bpy.types.Object,
    *,
    resolution_scale: float = 1.0,
    fixed_normalization: bool = False,
    water_attenuation_coefficient_m_inv: float = 20.0,
) -> DRRGenerator:
    """Generator variant: yields ``(rows_done, total_rows)`` per detector chunk."""

    camera_error = drr_camera_error(camera_obj)
    if camera_error:
        raise ValueError(camera_error)
    hu_volume = validate_numeric_array(hu_volume, name="hu_volume", ndim=3)
    vx, vy, vz = resolve_positive_voxel_size(voxel_size)
    mu_water = float(water_attenuation_coefficient_m_inv)

    detector_width, detector_height = resolve_drr_detector_size(scene, resolution_scale=resolution_scale)
    validate_dicom_pixel_size(detector_width, detector_height, bytes_per_pixel=2)
    bounds_min = np.array((float(origin.x), float(origin.y), float(origin.z)), dtype=np.float64)
    voxel_size_m = np.array((vx, vy, vz), dtype=np.float64)
    bounds_max = bounds_min + np.array(hu_volume.shape) * voxel_size_m

    # Convert CT HU to a true linear attenuation coefficient in m^-1 using
    # mu = mu_water * (1 + HU / 1000). The configurable monoenergetic water
    # coefficient keeps the Beer-Lambert line integral dimensionless.
    attenuation_volume = _hu_to_linear_attenuation(hu_volume, mu_water)
    step_size = max(1e-5, min(vx, vy, vz))

    bottom_left, bottom_right, top_left, top_right = _camera_frame_corners(scene, camera_obj)

    camera_matrix = camera_obj.matrix_world
    camera_origin_m = np.array(camera_matrix.translation, dtype=np.float64)
    # Blender renders through the camera's *normalized* world matrix: scaling
    # the camera object only changes how it is drawn in the viewport, never
    # what it sees. Normalizing the columns strips that scale (uniform or not)
    # and leaves the pure rotation, so the DRR frames exactly what the camera
    # view and a render show.
    rotation_m = _camera_rotation(camera_matrix)

    local_bottom_left_m = np.array(bottom_left, dtype=np.float64)
    local_bottom_right_m = np.array(bottom_right, dtype=np.float64)
    local_top_left_m = np.array(top_left, dtype=np.float64)
    local_top_right_m = np.array(top_right, dtype=np.float64)

    # Detector extents in world space (``view_frame`` corners are
    # camera-local; the rotation preserves lengths).
    frame_width_m = float(np.linalg.norm(rotation_m @ (local_bottom_right_m - local_bottom_left_m)))
    frame_height_m = float(np.linalg.norm(rotation_m @ (local_top_left_m - local_bottom_left_m)))

    is_orthographic = str(getattr(camera_obj.data, "type", "PERSP")).upper() == "ORTHO"
    orthographic_direction = rotation_m @ np.array((0.0, 0.0, -1.0))
    orthographic_direction /= max(np.linalg.norm(orthographic_direction), 1e-8)

    # Blender's view frame sits one unit in front of the camera, so parallel
    # rays launched from it would start *inside* (or past) a grid placed closer
    # than that; the entry distance is clamped to zero, silently dropping the
    # part of the volume nearest the camera. Parallel rays carry no perspective,
    # so the origins can simply slide back along the view direction until the
    # whole grid is ahead of them. The projection of the nearest bounding-box
    # corner onto the view direction is the axis-wise minimum of the two bounds.
    nearest_corner_projection = float(
        np.sum(
            np.minimum(
                orthographic_direction * bounds_min,
                orthographic_direction * bounds_max,
            )
        )
    )

    line_integrals = np.zeros((detector_height, detector_width), dtype=np.float32)
    rays_per_chunk_target = DRR_RAYS_PER_CHUNK
    rows_per_chunk = max(1, min(detector_height, rays_per_chunk_target // max(1, detector_width)))

    pixel_u = (np.arange(detector_width) + 0.5) / float(detector_width)

    for row_start in range(0, detector_height, rows_per_chunk):
        row_end = min(detector_height, row_start + rows_per_chunk)
        # Row 0 must map to the top of the camera frame so the rendered image
        # matches the ImagePositionPatient/column-direction metadata written
        # below (which anchor the image at top_left).
        pixel_v = 1.0 - (np.arange(row_start, row_end) + 0.5) / float(detector_height)
        uu, vv = np.meshgrid(pixel_u, pixel_v, indexing='xy')

        bottom_edge = local_bottom_left_m[None, None, :] + (local_bottom_right_m - local_bottom_left_m)[None, None, :] * uu[:, :, None]
        top_edge = local_top_left_m[None, None, :] + (local_top_right_m - local_top_left_m)[None, None, :] * uu[:, :, None]
        detector_points_local = bottom_edge + (top_edge - bottom_edge) * vv[:, :, None]
        ray_count = detector_points_local.shape[0] * detector_points_local.shape[1]
        detector_points_local = detector_points_local.reshape(ray_count, 3)

        if is_orthographic:
            origins = detector_points_local @ rotation_m.T + camera_origin_m[None, :]
            directions = np.repeat(orthographic_direction[None, :], ray_count, axis=0)
            back_off = origins @ orthographic_direction - nearest_corner_projection
            if np.any(back_off > 0.0):
                # Every ray is moved back until it starts just before the
                # grid. Sliding along a parallel ray leaves its path through
                # the grid unchanged.
                back_off = np.maximum(back_off, 0.0) + step_size
                origins = origins - orthographic_direction[None, :] * back_off[:, None]
        else:
            origins = np.repeat(camera_origin_m[None, :], ray_count, axis=0)
            directions = detector_points_local @ rotation_m.T
            norms = np.linalg.norm(directions, axis=1, keepdims=True)
            directions = directions / np.maximum(norms, 1e-8)

        entry_t, exit_t, valid = _ray_box_intersections(origins, directions, bounds_min, bounds_max)
        chunk_integrals = np.zeros(ray_count)

        if np.any(valid):
            chunk_integrals[valid] = _exact_line_integrals(
                attenuation_volume,
                origins[valid],
                directions[valid],
                entry_t[valid],
                exit_t[valid],
                bounds_min,
                voxel_size_m,
            )

        line_integrals[row_start:row_end, :] = chunk_integrals.reshape(row_end - row_start, detector_width)

        yield row_end, detector_height

    projection_image = _normalize_projection(line_integrals, fixed=fixed_normalization)

    row_direction_world = rotation_m @ (local_top_right_m - local_top_left_m)
    row_direction_world /= max(float(np.linalg.norm(row_direction_world)), 1e-12)
    column_direction_world = rotation_m @ (local_bottom_left_m - local_top_left_m)
    column_direction_world /= max(float(np.linalg.norm(column_direction_world)), 1e-12)

    pixel_spacing_mm = None
    image_position_patient = None
    image_orientation_patient = None
    if is_orthographic:
        row_step_local = (local_top_right_m - local_top_left_m) / float(detector_width)
        column_step_local = (local_bottom_left_m - local_top_left_m) / float(detector_height)
        first_pixel_center_local = local_top_left_m + 0.5 * row_step_local + 0.5 * column_step_local
        first_pixel_center_world = rotation_m @ first_pixel_center_local + camera_origin_m
        pixel_spacing_mm = (
            (frame_height_m / float(detector_height)) * 1000.0,
            (frame_width_m / float(detector_width)) * 1000.0,
        )
        image_position_patient = tuple(float(value * 1000.0) for value in first_pixel_center_world)
        image_orientation_patient = (
            *(float(value) for value in row_direction_world),
            *(float(value) for value in column_direction_world),
        )

    metadata = {
        "detector_size": (detector_width, detector_height),
        "pixel_spacing_mm": pixel_spacing_mm,
        "image_position_patient": image_position_patient,
        "image_orientation_patient": image_orientation_patient,
        "spatial_geometry_valid": bool(is_orthographic),
        "water_attenuation_coefficient_m_inv": mu_water,
    }
    return projection_image, metadata


__all__ = [
    "drr_camera_error",
    "generate_drr_from_hu_volume",
    "generate_drr_from_hu_volume_iter",
    "resolve_drr_detector_size",
]
