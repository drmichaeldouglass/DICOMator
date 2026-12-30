"""Mesh voxelization helpers used by the DICOMator add-on.

All voxelizers share one ray-casting core (:func:`_voxelize_objects_iter`)
that fills axis-aligned voxel columns by casting +Z rays through each mesh
and pairing entry/exit hits. A mesh made of several separate closed surfaces
is ray-cast one surface (shell) at a time: nested shells make cavities and
overlapping shells are merged (see :func:`_object_geometry`). The core is a generator yielding
``(processed_columns, total_columns)`` so callers (e.g. the modal export
operator) can keep the Blender UI responsive; the blocking wrappers drive
the generator to completion and forward progress to an optional callback.
"""
from __future__ import annotations

import logging
import math
from typing import Callable, Generator, Optional, Sequence, Tuple

import bpy
import numpy as np
from bpy.types import Object
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .constants import (
    AIR_DENSITY,
    DEFAULT_DENSITY,
    MAX_HU_VALUE,
    MIN_HU_VALUE,
    resolve_positive_voxel_size,
)

LOGGER = logging.getLogger(__name__)

VectorLike = Sequence[float]
VoxelSize = Sequence[float]
ProgressCallback = Optional[Callable[[int, int], None]]
Bounds = Tuple[float, float, float, float, float, float]
VoxelizeResult = Tuple[np.ndarray, Vector, Tuple[int, int, int]]
VoxelizeGenerator = Generator[Tuple[int, int], None, VoxelizeResult]
#: One connected closed surface of a mesh: its BVH, its winding sign (+1 for a
#: solid, -1 for a cavity inside another shell of the same object) and its
#: world-space bounds.
Shell = Tuple[BVHTree, int, Bounds]
#: ``(shells, world_bounds)`` pair produced by :func:`_object_geometry` /
#: :func:`prepare_object_geometry_iter`. A bare BVH is accepted in place of the
#: shell list and treated as a single solid shell.
PreparedGeometry = Tuple["list[Shell] | BVHTree", Bounds]

#: Vertices of a shell tested against another shell to decide whether it is
#: nested inside it.
_NESTING_SAMPLE_VERTICES = 8

#: Vertices closer than this distance (metres) count as one point when the
#: faces of a mesh are grouped into connected surfaces.
_WELD_TOLERANCE_M = 1e-6

#: Number of voxel columns processed between progress yields.
_PROGRESS_CHUNK = 2048

#: Hard cap on surface crossings recorded for one voxel column. A closed mesh
#: produces a handful; a runaway count means the marching ray stopped making
#: progress, so the column is abandoned rather than looping forever.
_MAX_COLUMN_HITS = 4096

#: Smallest absolute distance (metres) a restarted ray is pushed past the face
#: it just hit.
_RAY_RESTART_EPSILON_M = 1e-6


def _float32_spacing(z: float) -> float:
    # Binary32 has 24 significant bits, including its implicit leading bit.
    _, exponent = math.frexp(z)
    return math.ldexp(1.0, exponent - 24) if z else 0.0


def restart_z_past_hit(hit_z: float) -> float:
    """Advance at least a micron or one float32 step past the previous face."""
    return hit_z + max(_RAY_RESTART_EPSILON_M, _float32_spacing(hit_z))


def surface_tolerance(z: float) -> float:
    """Allow two float32 steps of hit noise when including a boundary voxel."""
    return max(_RAY_RESTART_EPSILON_M, 2.0 * _float32_spacing(z))


def _geometry_key(obj: Object) -> str:
    """Key for prepared geometry that is unique per object.

    A local object and one linked from a library can share ``name``; only
    ``name_full`` (which carries the library) tells them apart, so keying by
    ``name`` let one object be voxelized with the other's geometry.
    """
    return getattr(obj, "name_full", None) or obj.name


def _resolve_voxel_size(voxel_size: VoxelSize | float) -> Tuple[float, float, float]:
    """Return ``(vx, vy, vz)`` in metres from a scalar or 3-sequence."""
    return resolve_positive_voxel_size(voxel_size)


def _object_priority_key(obj: Object, *, use_object_priority: bool = True) -> tuple[int, str, str]:
    """Sort low-priority objects first so higher priorities overwrite them."""

    return (
        int(getattr(obj, "dicomator_priority", 0)) if use_object_priority else 0,
        obj.name.casefold(),
        _geometry_key(obj),
    )


def _world_vertex_array(mesh: bpy.types.Mesh, matrix_world) -> np.ndarray:
    """Return the mesh vertices as an ``(N, 3)`` world-space float64 array.

    Uses ``foreach_get`` plus one NumPy matrix multiply instead of a Python
    loop over vertices, which is dramatically faster on dense meshes. The
    returned buffer is caller-owned, so it stays valid after
    ``to_mesh_clear()``.

    The read buffer must be ``float32``: ``foreach_get`` only takes its bulk
    C copy path when the buffer's format matches the RNA property's raw type,
    and ``MeshVertex.co`` is a float32 vector. A float64 buffer silently falls
    back to a per-vertex Python loop, which is the very cost this helper
    exists to avoid. Blender stores the coordinates as float32 anyway, so
    widening afterwards loses nothing.
    """
    count = len(mesh.vertices)
    coords = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    matrix = np.array(matrix_world, dtype=np.float64)
    local = coords.reshape(count, 3).astype(np.float64)
    return local @ matrix[:3, :3].T + matrix[:3, 3]


def _mesh_polygon_indices(mesh: bpy.types.Mesh) -> list[list[int]]:
    """Return per-polygon vertex index lists via ``foreach_get`` batch reads."""
    poly_count = len(mesh.polygons)
    if poly_count == 0:
        return []
    loop_start = np.empty(poly_count, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    return [segment.tolist() for segment in np.split(loop_verts, loop_start[1:])]


def _vertex_bounds(verts: np.ndarray) -> Bounds:
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    return (
        float(mins[0]), float(maxs[0]),
        float(mins[1]), float(maxs[1]),
        float(mins[2]), float(maxs[2]),
    )


def _flatten_polygons(polygons: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(flat_vertex_indices, corners_per_polygon, first_corner_of_polygon)``."""
    counts = np.fromiter((len(poly) for poly in polygons), dtype=np.int64, count=len(polygons))
    flat = np.fromiter(
        (index for poly in polygons for index in poly), dtype=np.int64, count=int(counts.sum())
    )
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    return flat, counts, starts


def _welded_vertex_ids(verts: np.ndarray) -> np.ndarray:
    """Give coincident vertices (within :data:`_WELD_TOLERANCE_M`) one shared id.

    Hard-edged meshes (flat-shaded glTF/OBJ imports, Edge Split, faces split
    with Y) duplicate vertices along their seams. They are still one closed
    surface, so shells are grouped by vertex *position*, not vertex index.
    """
    if len(verts) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(np.asarray(verts, dtype=np.float64) / _WELD_TOLERANCE_M + 0.5).astype(np.int64)
    _unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1).astype(np.int64)


def _polygon_islands(
    polygons: list[list[int]],
    vertex_count: int,
    vertex_ids: Optional[np.ndarray] = None,
) -> list[np.ndarray]:
    """Group polygon indices into connected islands (shared-vertex connectivity).

    ``vertex_ids`` optionally maps each vertex index to a shared id (see
    :func:`_welded_vertex_ids`) so polygons touching at coincident but
    unshared vertices count as connected.

    Vectorized union-find: every polygon links its vertices to its first
    vertex; roots are hooked to the smaller root and paths fully compressed
    each round, so the loop needs only a handful of NumPy passes.
    """
    flat, counts, starts = _flatten_polygons(polygons)
    if vertex_ids is not None:
        flat = vertex_ids[flat]
    first = np.repeat(flat[starts], counts)
    parent = np.arange(max(vertex_count, int(flat.max()) + 1), dtype=np.int64)
    while True:
        root_a = parent[first]
        root_b = parent[flat]
        differs = root_a != root_b
        if not np.any(differs):
            break
        low = np.minimum(root_a, root_b)[differs]
        high = np.maximum(root_a, root_b)[differs]
        np.minimum.at(parent, high, low)
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    labels = parent[flat[starts]]
    order = np.argsort(labels, kind="stable")
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, boundaries)


def _polygons_on_open_edges(
    polygons: list[list[int]],
    vertex_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a per-polygon flag: True where the polygon has an edge not shared
    by exactly two polygons (a hole or a non-manifold fan).

    A closed (watertight) surface has every edge on exactly two faces, so an
    island with no flagged polygon is closed.
    """
    flat, counts, starts = _flatten_polygons(polygons)
    if vertex_ids is not None:
        flat = vertex_ids[flat]
    following = np.arange(1, len(flat) + 1, dtype=np.int64)
    following[starts + counts - 1] = starts
    a = flat
    b = flat[following]
    polygon_of_corner = np.repeat(np.arange(len(polygons), dtype=np.int64), counts)
    keep = a != b  # Welding can collapse an edge to a point; it has no neighbour.
    edges = np.stack((np.minimum(a, b)[keep], np.maximum(a, b)[keep]), axis=1)
    flagged = np.zeros(len(polygons), dtype=bool)
    if len(edges) == 0:
        return flagged
    _unique, inverse, edge_counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    open_corner = edge_counts[inverse.reshape(-1)] != 2
    flagged[polygon_of_corner[keep][open_corner]] = True
    return flagged


def _column_hits(ray_cast, x: float, y: float, z_start: float, z_end: float) -> tuple[list[float], bool]:
    """Return distinct +Z surface crossings of one column and a stall flag."""
    origin_ray = Vector((x, y, z_start))
    ray_dir = Vector((0.0, 0.0, 1.0))
    hits_z: list[float] = []
    stalled = False
    while True:
        location, _normal, _face_index, _distance = ray_cast(
            origin_ray, ray_dir, max(0.0, z_end - origin_ray.z)
        )
        if location is None:
            break
        # The next cast starts above this hit. Two distinct heights may be
        # opposite sides of a thin wall. Merging them changes the parity of
        # every interval above the wall, even when it contains no voxel centre.
        if not hits_z or location.z > hits_z[-1]:
            hits_z.append(location.z)
        if len(hits_z) >= _MAX_COLUMN_HITS:
            stalled = True
            break
        next_origin = Vector((location.x, location.y, restart_z_past_hit(float(location.z))))
        if next_origin.z <= origin_ray.z:
            # The restart point rounded back onto the face just hit, so the
            # next cast would report the same crossing forever.
            stalled = True
            break
        origin_ray = next_origin
    return hits_z, stalled


def _shell_contains_points(bvh: BVHTree, bounds: Bounds, points: np.ndarray) -> bool:
    """Even-odd test: are (most of) ``points`` inside the closed shell ``bvh``?

    A majority vote tolerates the odd sample whose ray grazes an edge.
    """
    z_end = bounds[5] + 1.0
    inside = 0
    for x, y, z in points:
        merged, _stalled = _column_hits(bvh.ray_cast, float(x), float(y), float(z), z_end)
        inside += len(merged) % 2
    return inside * 4 >= len(points) * 3


def _object_geometry(
    obj: Object,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    *,
    apply_modifiers: bool = False,
) -> Optional[PreparedGeometry]:
    """Build world-space shells (one BVH per connected surface) and bounds.

    Returns ``(shells, (min_x, max_x, min_y, max_y, min_z, max_z))``, or
    ``None`` when the (evaluated) mesh has no vertices or faces.

    Each connected surface is ray-cast on its own and combined by winding:
    a shell nested inside an odd number of the object's other shells is a
    cavity (-1), everything else is solid (+1), and a voxel is filled where
    the sum over shells is positive. Nested shells therefore still make
    hollow objects, exactly as even/odd pairing did, while two separate
    surfaces that merely overlap (organs joined into one object) fill their
    overlap instead of cancelling it. Face normals are never consulted.

    Closed islands keep their original connectivity. Open fragments are
    welded by position to repair seams with duplicated vertices. Pieces that are still
    open after that are pooled into one even/odd surface.
    """
    if apply_modifiers and depsgraph is not None:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        try:
            if mesh is None:
                return None
            verts_world = _world_vertex_array(mesh, obj_eval.matrix_world)
            polygons = _mesh_polygon_indices(mesh)
        finally:
            obj_eval.to_mesh_clear()
    else:
        mesh = obj.data
        verts_world = _world_vertex_array(mesh, obj.matrix_world)
        polygons = _mesh_polygon_indices(mesh)
    if verts_world.size == 0 or not polygons:
        return None
    bounds = _vertex_bounds(verts_world)

    # A Blender join preserves separate topology. Welding first would
    # connect two watertight solids at their common face, giving three
    # crossings instead of two independent entry/exit pairs.
    islands = _polygon_islands(polygons, len(verts_world))
    if len(islands) == 1:
        return [(BVHTree.FromPolygons(verts_world.tolist(), polygons), 1, bounds)], bounds

    open_edges = _polygons_on_open_edges(polygons)
    closed_islands = []
    fragments = []
    for island in islands:
        (fragments if open_edges[island].any() else closed_islands).append(island)

    # Repair split seams only among pieces that actually need welding.
    open_islands = []
    if fragments:
        indices = np.concatenate(fragments)
        pieces = [polygons[i] for i in indices]
        vertex_ids = _welded_vertex_ids(verts_world)
        open_edges = _polygons_on_open_edges(pieces, vertex_ids)
        for island in _polygon_islands(pieces, len(verts_world), vertex_ids):
            target = open_islands if open_edges[island].any() else closed_islands
            target.append(indices[island])

    def island_surface(polygon_indices: np.ndarray) -> tuple[BVHTree, np.ndarray]:
        island_polygons = [polygons[index] for index in polygon_indices.tolist()]
        used = np.unique(np.fromiter(
            (vertex for poly in island_polygons for vertex in poly), dtype=np.int64
        ))
        remap = {int(old): new for new, old in enumerate(used.tolist())}
        island_verts = verts_world[used]
        bvh = BVHTree.FromPolygons(
            island_verts.tolist(),
            [[remap[vertex] for vertex in poly] for poly in island_polygons],
        )
        return bvh, island_verts

    shells: list[tuple[BVHTree, Bounds, np.ndarray]] = []
    for island in closed_islands:
        bvh, island_verts = island_surface(island)
        step = max(1, len(island_verts) // _NESTING_SAMPLE_VERTICES)
        shells.append((bvh, _vertex_bounds(island_verts), island_verts[::step][:_NESTING_SAMPLE_VERTICES]))

    result: list[Shell] = []
    if shells:
        # Bounding-box containment is checked for all pairs at once, so only
        # the few candidate pairs reach the (Python-level) ray-cast test.
        all_bounds = np.array([shell_bounds for _bvh, shell_bounds, _samples in shells], dtype=np.float64)
        for index, (bvh, shell_bounds, samples) in enumerate(shells):
            inner = all_bounds[index]
            candidates = np.flatnonzero(
                (all_bounds[:, 0] <= inner[0]) & (inner[1] <= all_bounds[:, 1])
                & (all_bounds[:, 2] <= inner[2]) & (inner[3] <= all_bounds[:, 3])
                & (all_bounds[:, 4] <= inner[4]) & (inner[5] <= all_bounds[:, 5])
            )
            depth = sum(
                1
                for other_index in candidates.tolist()
                if other_index != index
                and _shell_contains_points(shells[other_index][0], shells[other_index][1], samples)
            )
            result.append((bvh, -1 if depth % 2 else 1, shell_bounds))

    if open_islands:
        bvh, open_verts = island_surface(np.concatenate(open_islands))
        result.append((bvh, 1, _vertex_bounds(open_verts)))
    return result, bounds


#: Distance (metres) the fill-test ray starts below and ends above a shell.
_FILL_TEST_MARGIN_M = 1e-3

#: Answers "is this world-space point inside the object?"; ``None`` means the
#: ray through the point was ambiguous (grazed an edge, open surface).
FillTest = Callable[[float, float, float], Optional[bool]]


def object_fill_test(
    obj: Object,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    *,
    apply_modifiers: bool = False,
) -> Optional[FillTest]:
    """Return a point-in-object test that follows the voxelizer's fill rule.

    The returned function casts the same vertical ray the voxelizer casts
    through a voxel column and applies the same rule: per shell, a point is
    inside when an odd number of surface crossings lie below it, and the
    object is filled where the signed sum over shells (solid +1, cavity -1,
    see :func:`_object_geometry`) is positive. Exporters that describe the
    same object another way (RT Structure contours) use it so they agree with
    the voxelized image about what is solid and what is a hole.

    Returns ``None`` when the object has no usable geometry.
    """
    geometry = _object_geometry(obj, depsgraph, apply_modifiers=apply_modifiers)
    if geometry is None:
        return None
    shells, _bounds = geometry

    def is_filled(x: float, y: float, z: float) -> Optional[bool]:
        winding = 0
        for bvh, sign, (min_x, max_x, min_y, max_y, min_z, max_z) in shells:
            if not (min_x <= x <= max_x and min_y <= y <= max_y and min_z <= z <= max_z):
                continue
            hits, stalled = _column_hits(
                bvh.ray_cast, x, y, min_z - _FILL_TEST_MARGIN_M, max_z + _FILL_TEST_MARGIN_M
            )
            if stalled or len(hits) % 2:
                # An unpaired crossing: the ray grazed an edge or the surface
                # is open, so "inside" is not defined along this line.
                return None
            # Same inclusive rule as the voxel columns: a point on a surface
            # belongs to the solid.
            below = sum(1 for hit_z in hits if hit_z < z)
            on_surface = any(abs(hit_z - z) <= surface_tolerance(hit_z) for hit_z in hits)
            if on_surface or below % 2:
                winding += sign
        return winding > 0

    return is_filled


def _object_world_vertices(
    obj: Object,
    depsgraph: Optional[bpy.types.Depsgraph],
    *,
    apply_modifiers: bool,
) -> np.ndarray:
    """Return the world-space vertices of the mesh that is actually exported.

    Bounds must come from the same mesh as the ray-cast geometry. With
    modifiers off that is the base mesh (``obj.data``); ``obj.bound_box``
    would describe the *evaluated* mesh instead, which a Boolean or Mask
    modifier can make smaller than the base mesh (cropping it at the grid
    edge), and which is unset for objects the depsgraph has not evaluated.
    """
    if apply_modifiers and depsgraph is not None:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        try:
            if mesh is None or not len(mesh.polygons):
                return np.empty((0, 3), dtype=np.float64)
            return _world_vertex_array(mesh, obj_eval.matrix_world)
        finally:
            obj_eval.to_mesh_clear()
    if not len(obj.data.polygons):
        return np.empty((0, 3), dtype=np.float64)
    return _world_vertex_array(obj.data, obj.matrix_world)


def _objects_world_bounds(
    objects: Sequence[Object],
    depsgraph: Optional[bpy.types.Depsgraph],
    *,
    apply_modifiers: bool,
) -> Bounds:
    """Return the combined world-space bounds of ``objects``.

    Objects without vertices are ignored; when none has any, the bounds stay
    at +/-inf for the caller to report.
    """
    min_x = min_y = min_z = float('inf')
    max_x = max_y = max_z = float('-inf')
    for obj in objects:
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
    return min_x, max_x, min_y, max_y, min_z, max_z


def _voxelize_objects_iter(
    objects: Sequence[Object],
    voxel_size: VoxelSize | float,
    padding: int,
    bbox_override: Optional[Bounds],
    *,
    apply_modifiers: bool,
    depsgraph: Optional[bpy.types.Depsgraph],
    value_for_object: Callable[[Object], float],
    dtype: np.dtype,
    background_value: float,
    accumulate: bool,
    label: str,
    messages: Optional[list[str]] = None,
    prepared: Optional[dict[str, PreparedGeometry]] = None,
    use_object_priority: bool = True,
    allow_empty: bool = False,
) -> VoxelizeGenerator:
    """Shared ray-casting voxelizer.

    Fills a ``(width, height, depth)`` grid of ``dtype`` initialized to
    ``background_value``. Meshes are processed by ``dicomator_priority`` then
    name; when ``accumulate`` is False the highest-priority mesh wins any
    overlapping voxels, when True the per-object values are summed.

    When ``messages`` is provided, human-readable warnings about skipped
    objects are appended to it so callers can surface them in the UI.

    ``prepared`` optionally supplies pre-built world-space geometry (from
    :func:`prepare_object_geometry_iter`) keyed by ``name_full``, avoiding a
    second mesh evaluation and BVH build; objects missing from the cache are
    treated as skipped (they had no usable geometry when prepared).
    With a shared bounding box, allow_empty permits background-only phases.
    """
    if not objects:
        raise ValueError(f"No objects provided for {label} voxelization")

    if apply_modifiers and depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()

    vx, vy, vz = _resolve_voxel_size(voxel_size)

    if bbox_override is not None:
        min_x, max_x, min_y, max_y, min_z, max_z = bbox_override
    else:
        min_x, max_x, min_y, max_y, min_z, max_z = _objects_world_bounds(
            objects, depsgraph, apply_modifiers=apply_modifiers
        )
        # Objects that evaluate to an empty mesh contribute no corners, so the
        # running extremes stay at +/-inf. Report that directly instead of
        # letting math.ceil() below fail with 'cannot convert float infinity
        # to integer', which tells the user nothing about their scene.
        if not all(
            math.isfinite(value)
            for value in (min_x, max_x, min_y, max_y, min_z, max_z)
        ):
            raise ValueError(
                f"No voxelizable {label} objects: none of the selected meshes "
                "have any vertices (a modifier that empties the mesh will do "
                "this)"
            )
        min_x -= padding * vx
        max_x += padding * vx
        min_y -= padding * vy
        max_y += padding * vy
        min_z -= padding * vz
        max_z += padding * vz

    width = max(1, int(math.ceil((max_x - min_x) / vx)))
    height = max(1, int(math.ceil((max_y - min_y) / vy)))
    depth = max(1, int(math.ceil((max_z - min_z) / vz)))
    origin = Vector((min_x, min_y, min_z))

    # NumPy casts a float into an integer grid by truncating toward zero, so an
    # integer-valued grid has to be given values that are already whole. Without
    # this a mesh set to -75.6 HU would be stored as -75 and one at 50.7 HU as
    # 50: a sub-HU error whose sign follows the tissue rather than cancelling
    # out. Rounding here (half-to-even, matching ``artifacts.py``) keeps every
    # voxel at the nearest value the user actually asked for.
    stores_integers = np.issubdtype(np.dtype(dtype), np.integer)

    def _grid_value(value: float) -> float:
        return float(round(float(value))) if stores_integers else float(value)

    grid = np.full((width, height, depth), _grid_value(background_value), dtype=dtype)

    sorted_objects = sorted(
        objects, key=lambda obj: _object_priority_key(obj, use_object_priority=use_object_priority)
    )
    def _skip(reason: str) -> None:
        LOGGER.warning(reason)
        if messages is not None:
            messages.append(reason)

    skipped_names: list[str] = []
    object_data: list[tuple[str, list[Shell], float, int, int, int, int, float, float]] = []
    for obj in sorted_objects:
        if prepared is not None:
            geometry = prepared.get(_geometry_key(obj))
        else:
            geometry = _object_geometry(obj, depsgraph=depsgraph, apply_modifiers=apply_modifiers)
        if geometry is None:
            skipped_names.append(obj.name)
            _skip(f"Skipped '{obj.name}' during {label} voxelization: mesh has no faces")
            continue
        shells, (obj_min_x, obj_max_x, obj_min_y, obj_max_y, obj_min_z, obj_max_z) = geometry
        if not isinstance(shells, list):
            shells = [(shells, 1, geometry[1])]
        # Rays outside the object's XY footprint cannot intersect it, so only
        # the covered column range (plus one voxel of slack) is visited. For
        # small objects inside a large grid this skips almost all columns.
        ix0 = max(0, int(math.floor((obj_min_x - min_x) / vx)) - 1)
        ix1 = min(width - 1, int(math.ceil((obj_max_x - min_x) / vx)) + 1)
        iy0 = max(0, int(math.floor((obj_min_y - min_y) / vy)) - 1)
        iy1 = min(height - 1, int(math.ceil((obj_max_y - min_y) / vy)) + 1)
        if ix1 < ix0 or iy1 < iy0:
            skipped_names.append(obj.name)
            _skip(f"Skipped '{obj.name}' during {label} voxelization: outside the voxel grid")
            continue
        object_data.append((
            obj.name, shells, _grid_value(value_for_object(obj)), ix0, ix1, iy0, iy1,
            obj_min_z, obj_max_z,
        ))

    if not object_data and not (allow_empty and bbox_override is not None):
        raise ValueError(
            f"No voxelizable {label} objects: all selected meshes were skipped "
            f"({', '.join(skipped_names)})"
        )

    LOGGER.info(
        "Voxelizing %d object(s) into a %dx%dx%d %s grid",
        len(object_data), width, height, depth, label,
    )

    xs = [float(min_x + (index + 0.5) * vx) for index in range(width)]
    ys = [float(min_y + (index + 0.5) * vy) for index in range(height)]
    z0_center = min_z + 0.5 * vz
    inv_dz = 1.0 / vz

    total_columns = max(
        1,
        sum(
            (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
            for _name, _shells, _value, ix0, ix1, iy0, iy1, _z_min, _z_max in object_data
        ),
    )
    processed = 0
    filled = False

    for object_name, shells, value, ix0, ix1, iy0, iy1, obj_min_z, obj_max_z in object_data:
        # A bbox_override may crop through a solid. Start below the mesh and
        # allow the ray to reach its exit so entry/exit pairing remains valid;
        # the resulting filled intervals are clipped to the grid below.
        ray_start_z = min(min_z, obj_min_z) - 2.0 * vz
        ray_end_z = max(max_z, obj_max_z) + 2.0 * vz
        odd_columns = 0
        recovered_columns = 0
        stalled_rays = 0

        def _merged_hits(ray_cast, x_world: float, y_world: float) -> tuple[list[float], bool]:
            nonlocal stalled_rays
            merged, stalled = _column_hits(ray_cast, x_world, y_world, ray_start_z, ray_end_z)
            stalled_rays += int(stalled)
            return merged, stalled

        def _shell_intervals(ray_cast, x_world: float, y_world: float) -> list[tuple[int, int]]:
            """Grid index ranges inside one shell along a column (even/odd)."""
            nonlocal odd_columns, recovered_columns
            merged, stalled = _merged_hits(ray_cast, x_world, y_world)
            if len(merged) % 2 or stalled:
                odd_columns += 1
                empty_recovery = 0
                # Retry edge/vertex-grazing rays with a small deterministic
                # sub-voxel offset. Prefer a nonempty even result; four clean
                # misses also resolve a grazing column to background.
                for x_fraction, y_fraction in (
                    (0.173, 0.271),
                    (-0.173, 0.271),
                    (0.173, -0.271),
                    (-0.173, -0.271),
                ):
                    candidate, retry_stalled = _merged_hits(
                        ray_cast,
                        x_world + x_fraction * vx,
                        y_world + y_fraction * vy,
                    )
                    if retry_stalled or len(candidate) % 2:
                        continue
                    if candidate:
                        merged = candidate
                        recovered_columns += 1
                        break
                    empty_recovery += 1
                else:
                    if empty_recovery == 4:
                        merged = []
                        recovered_columns += 1
            intervals: list[tuple[int, int]] = []
            for start in range(0, len(merged) - 1, 2):
                # A voxel is filled when its centre lies between the entry and
                # exit surfaces, both inclusive (see surface_tolerance()).
                entry_z = merged[start] - surface_tolerance(merged[start])
                exit_z = merged[start + 1] + surface_tolerance(merged[start + 1])
                start_idx = int(math.ceil((entry_z - z0_center) * inv_dz))
                end_idx = int(math.floor((exit_z - z0_center) * inv_dz))
                s_idx = max(0, start_idx)
                e_idx = min(depth - 1, end_idx)
                if e_idx >= s_idx:
                    # Surface tolerances can make consecutive ranges overlap.
                    # A shell contributes at most once to any voxel (dose or winding).
                    if intervals and s_idx <= intervals[-1][1] + 1:
                        intervals[-1] = (intervals[-1][0], max(intervals[-1][1], e_idx))
                    else:
                        intervals.append((s_idx, e_idx))
            return intervals

        single_shell = len(shells) == 1
        shell_casts = [
            (bvh.ray_cast, sign, shell_bounds) for bvh, sign, shell_bounds in shells
        ]

        for ix in range(ix0, ix1 + 1):
            x_world = xs[ix]
            # Shells whose X extent reaches this row of columns (a mesh made of
            # many small pieces would otherwise test every piece per column).
            row_shells = [
                shell for shell in shell_casts
                if shell[2][0] - vx <= x_world <= shell[2][1] + vx
            ]
            for iy in range(iy0, iy1 + 1):
                y_world = ys[iy]
                if single_shell:
                    intervals = _shell_intervals(shell_casts[0][0], x_world, y_world)
                else:
                    # Sum shell windings along the column; filled where > 0.
                    winding = np.zeros(depth + 1, dtype=np.int32)
                    for ray_cast, sign, shell_bounds in row_shells:
                        if not shell_bounds[2] - vy <= y_world <= shell_bounds[3] + vy:
                            continue
                        for s_idx, e_idx in _shell_intervals(ray_cast, x_world, y_world):
                            winding[s_idx] += sign
                            winding[e_idx + 1] -= sign
                    inside = np.cumsum(winding[:-1]) > 0
                    edges = np.flatnonzero(np.diff(np.concatenate(([False], inside, [False])).astype(np.int8)))
                    intervals = [
                        (int(edges[k]), int(edges[k + 1]) - 1) for k in range(0, len(edges), 2)
                    ]

                for s_idx, e_idx in intervals:
                    filled = True
                    if accumulate:
                        grid[ix, iy, s_idx:e_idx + 1] += value
                    else:
                        grid[ix, iy, s_idx:e_idx + 1] = value

                processed += 1
                if processed % _PROGRESS_CHUNK == 0:
                    yield processed, total_columns

        if stalled_rays:
            _skip(
                f"'{object_name}' abandoned {stalled_rays} ray(s) during {label} "
                "voxelization after they stopped advancing past a surface; the "
                "affected columns may be incompletely filled (check for "
                "coincident faces or geometry far from the world origin)"
            )

        if odd_columns:
            unresolved = odd_columns - recovered_columns
            warning = (
                f"'{object_name}' produced {odd_columns} odd ray-intersection "
                f"column(s) during {label} voxelization; {recovered_columns} "
                f"recovered with deterministic sub-voxel rays"
            )
            if unresolved:
                warning += f", {unresolved} remained ambiguous and may need mesh repair"
            _skip(warning)

    if not filled:
        _skip(f"No filled {label} voxels. The grid contains only background.")
    LOGGER.info("Voxelization complete (%s grid)", label)
    yield total_columns, total_columns
    return grid, origin, (width, height, depth)


def prepare_object_geometry_iter(
    objects: Sequence[Object],
    depsgraph: Optional[bpy.types.Depsgraph],
    *,
    apply_modifiers: bool,
) -> Generator[Tuple[int, int], None, dict[str, PreparedGeometry]]:
    """Evaluate each object's world-space BVH and bounds exactly once.

    Yields ``(objects_done, total_objects)`` and returns a dict keyed by
    ``name_full`` (unique even across linked libraries); objects without
    usable geometry are omitted. The cache is only valid for the
    frame/depsgraph it was built with — callers must not reuse it across
    animation frames.
    """
    prepared: dict[str, PreparedGeometry] = {}
    total = max(1, len(objects))
    for index, obj in enumerate(objects, start=1):
        geometry = _object_geometry(obj, depsgraph=depsgraph, apply_modifiers=apply_modifiers)
        if geometry is not None:
            prepared[_geometry_key(obj)] = geometry
        yield index, total
    return prepared


def _drive(generator: VoxelizeGenerator, progress_callback: ProgressCallback) -> VoxelizeResult:
    """Run a voxelize generator to completion, forwarding progress."""
    while True:
        try:
            current, total = next(generator)
        except StopIteration as stop:
            return stop.value
        if progress_callback:
            progress_callback(current, total)


def voxelize_objects_to_hu_iter(
    objects: Sequence[Object],
    voxel_size: VoxelSize | float = 1.0,
    padding: int = 1,
    bbox_override: Optional[Bounds] = None,
    *,
    apply_modifiers: bool = False,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    background_value: float = AIR_DENSITY,
    messages: Optional[list[str]] = None,
    prepared: Optional[dict[str, PreparedGeometry]] = None,
    value_for_object: Optional[Callable[[Object], float]] = None,
    use_object_priority: bool = True,
    allow_empty: bool = False,
) -> VoxelizeGenerator:
    """Generator variant of :func:`voxelize_objects_to_hu`.

    ``background_value`` fills voxels not covered by any mesh. CT exports use
    air (-1000 HU); MR exports should pass 0 (signal void) instead.
    ``messages`` collects skipped-object warnings for the caller's UI;
    ``prepared`` reuses geometry from :func:`prepare_object_geometry_iter`.
    ``value_for_object`` overrides the per-object value (default: the mesh's
    ``dicomator_hu``); results are clamped to the int16 HU range either way.
    ``use_object_priority=False`` ignores stored priorities, resolving overlaps
    by name alone for modes that hide the priority control.
    """
    def hu_for_object(obj: Object) -> float:
        if value_for_object is not None:
            hu_value = float(value_for_object(obj))
        else:
            hu_value = float(getattr(obj, "dicomator_hu", DEFAULT_DENSITY))
        return max(MIN_HU_VALUE, min(MAX_HU_VALUE, hu_value))

    return _voxelize_objects_iter(
        objects,
        voxel_size,
        padding,
        bbox_override,
        apply_modifiers=apply_modifiers,
        depsgraph=depsgraph,
        value_for_object=hu_for_object,
        dtype=np.int16,
        background_value=float(background_value),
        accumulate=False,
        label="HU",
        messages=messages,
        prepared=prepared,
        allow_empty=allow_empty,
        use_object_priority=use_object_priority,
    )


def voxelize_objects_to_hu(
    objects: Sequence[Object],
    voxel_size: VoxelSize | float = 1.0,
    padding: int = 1,
    progress_callback: ProgressCallback = None,
    bbox_override: Optional[Bounds] = None,
    *,
    apply_modifiers: bool = False,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    background_value: float = AIR_DENSITY,
) -> VoxelizeResult:
    """Voxelize multiple objects into a single intensity grid.

    Overlapping solids resolve deterministically: meshes are processed by
    ``dicomator_priority`` and then by name, so the highest-priority mesh wins
    conflicting voxels and names break ties.
    """
    return _drive(
        voxelize_objects_to_hu_iter(
            objects,
            voxel_size,
            padding,
            bbox_override,
            apply_modifiers=apply_modifiers,
            depsgraph=depsgraph,
            background_value=background_value,
        ),
        progress_callback,
    )


def voxelize_objects_to_dose_iter(
    objects: Sequence[Object],
    voxel_size: VoxelSize | float = 1.0,
    padding: int = 1,
    bbox_override: Optional[Bounds] = None,
    *,
    apply_modifiers: bool = False,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    accumulate: bool = True,
    messages: Optional[list[str]] = None,
    prepared: Optional[dict[str, PreparedGeometry]] = None,
    allow_empty: bool = False,
) -> VoxelizeGenerator:
    """Generator variant of :func:`voxelize_objects_to_dose`."""
    def dose_for_object(obj: Object) -> float:
        # Clamp dose to non-negative values; negative dose has no physical meaning.
        return max(0.0, float(getattr(obj, "dicomator_dose", 0.0)))

    return _voxelize_objects_iter(
        objects,
        voxel_size,
        padding,
        bbox_override,
        apply_modifiers=apply_modifiers,
        depsgraph=depsgraph,
        value_for_object=dose_for_object,
        dtype=np.float32,
        background_value=0.0,
        accumulate=accumulate,
        label="dose",
        messages=messages,
        prepared=prepared,
        allow_empty=allow_empty,
    )


def voxelize_objects_to_dose(
    objects: Sequence[Object],
    voxel_size: VoxelSize | float = 1.0,
    padding: int = 1,
    progress_callback: ProgressCallback = None,
    bbox_override: Optional[Bounds] = None,
    *,
    apply_modifiers: bool = False,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    accumulate: bool = True,
) -> VoxelizeResult:
    """Voxelize multiple objects into a dose grid (Gy).

    Reads ``obj.dicomator_dose`` (float, Gy) per object and returns a
    ``float32`` array (background = 0.0 Gy). When ``accumulate`` is True
    (default) overlapping dose volumes sum, which matches how physical dose
    from multiple sources combines; when False the highest-priority mesh
    overwrites earlier assignments wherever voxels overlap, with names used
    to break equal-priority ties.
    """
    return _drive(
        voxelize_objects_to_dose_iter(
            objects,
            voxel_size,
            padding,
            bbox_override,
            apply_modifiers=apply_modifiers,
            depsgraph=depsgraph,
            accumulate=accumulate,
        ),
        progress_callback,
    )


def voxelize_mesh(
    obj: Object,
    voxel_size: VectorLike | float = 1.0,
    padding: int = 1,
) -> VoxelizeResult:
    """Voxelize a single object's base mesh into a binary occupancy grid."""
    return _drive(
        _voxelize_objects_iter(
            [obj],
            voxel_size,
            padding,
            None,
            apply_modifiers=False,
            depsgraph=None,
            value_for_object=lambda _obj: 1.0,
            dtype=np.uint8,
            background_value=0.0,
            accumulate=False,
            label="occupancy",
        ),
        None,
    )


__all__ = [
    "object_fill_test",
    "prepare_object_geometry_iter",
    "restart_z_past_hit",
    "surface_tolerance",
    "voxelize_mesh",
    "voxelize_objects_to_hu",
    "voxelize_objects_to_hu_iter",
    "voxelize_objects_to_dose",
    "voxelize_objects_to_dose_iter",
]
