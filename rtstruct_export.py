"""RT Structure Set DICOM export helper for the DICOMator add-on.

Extracts closed planar contours from selected Blender mesh objects and writes
a DICOM RT Structure Set file (SOP class 1.2.840.10008.5.1.4.1.1.481.3).

Algorithm
---------
For each Z plane in the dose/CT grid, a bmesh copy of each structure mesh is
bisected using ``bmesh.ops.bisect_plane``.  The resulting cut edges are
graph-walked to recover ordered closed loops. A loop is kept only where the
solid actually ends at it, judged with the voxelizer's own fill rule: the
inner loop of a ring, tube or hollow shell is a hole and stays, while the cut
of a part buried inside a larger part of the same mesh is dropped. ROIs that
keep a loop nested inside another use ``CLOSEDPLANAR_XOR`` throughout, so the
hole survives independently of loop winding; all others use ``CLOSED_PLANAR``.

Coordinate convention
---------------------
Blender world-space units are assumed to be metres.  All DICOM spatial
attributes are expressed in millimetres (multiply by 1000).  The voxel Z
positions passed as ``z_positions_m`` are in metres; the contour points
emitted into the DICOM file are in millimetres.

ROI colour
----------
Each ROI's display colour in the structure set is read from the **diffuse
colour** of the first material slot of the corresponding Blender object
(``obj.material_slots[0].material.diffuse_color``), converted from Blender's
linear colour storage to the 8-bit sRGB values shown in the viewport.  If the
object has no material, a deterministic colour is drawn from a clinical-style palette
indexed by the ROI number so that structures remain distinguishable.
"""
from __future__ import annotations

import math
import os
from typing import Generator, Optional, Sequence

import bmesh
import bpy
import numpy as np

from . import constants as shared_constants
from .voxelization import FillTest, object_fill_test
from .constants import (
    RTSTRUCT_SOP_CLASS,
    resolve_positive_voxel_size,
    truncate_dicom_text,
    truncate_lo,
    format_ds,
    truncate_sh,
)
from .dicom_common import (
    StudyDetails,
    new_dicom_dataset,
    resolve_study_details,
    write_patient_and_study,
    write_series,
    write_virtual_equipment,
)

#: Distance tolerance (metres) passed to ``bmesh.ops.bisect_plane``. Vertices
#: within this distance of the cut plane are snapped onto it, so a plane this
#: far outside the mesh can still return cut geometry; the Z-extent test in
#: :func:`_extract_contours_iter` pads the mesh bounds by the same amount.
_BISECT_TOLERANCE_M = 1e-5

# ---------------------------------------------------------------------------
# Default colour palette used when an object has no material assigned.
# Colours are 0-255 RGB tuples loosely inspired by common TPS conventions.
# ---------------------------------------------------------------------------
_DEFAULT_ROI_COLOURS: list[tuple[int, int, int]] = [
    (255, 0, 0),    # red    – GTV
    (255, 165, 0),  # orange – CTV
    (0, 0, 255),    # blue   – PTV
    (0, 200, 0),    # green  – OAR
    (255, 255, 0),  # yellow
    (0, 255, 255),  # cyan
    (255, 0, 255),  # magenta
    (128, 0, 0),    # dark red
    (0, 128, 0),    # dark green
    (0, 0, 128),    # dark blue
]


def _linear_to_srgb_8bit(value: float) -> int:
    """Convert one scene-linear colour channel (0-1) to an 8-bit sRGB value.

    Blender stores material colours as linear light and applies the sRGB
    transfer curve when it draws them, whereas ROI Display Color (3006,002A)
    holds the 0-255 values a viewer puts on screen. Scaling the stored number
    by 255 directly would write every mid-tone darker than the viewport shows
    it: Blender's default grey material (0.8) is displayed as 231, not 204.
    """
    linear = max(0.0, min(1.0, float(value)))
    if linear <= 0.0031308:
        encoded = 12.92 * linear
    else:
        encoded = 1.055 * linear ** (1.0 / 2.4) - 0.055
    return int(round(encoded * 255.0))


def _roi_colour_from_object(obj: bpy.types.Object, fallback_index: int) -> tuple[int, int, int]:
    """Return an RGB 0-255 tuple for ``obj``'s display colour in the RTSTRUCT.

    The colour is taken from the first material's ``diffuse_color`` (converted
    from Blender's linear storage to the sRGB values seen in the viewport) if
    available, otherwise a deterministic palette entry is used.
    """
    if obj.material_slots and obj.material_slots[0].material is not None:
        mat = obj.material_slots[0].material
        r, g, b = mat.diffuse_color[:3]
        return (_linear_to_srgb_8bit(r), _linear_to_srgb_8bit(g), _linear_to_srgb_8bit(b))
    return _DEFAULT_ROI_COLOURS[fallback_index % len(_DEFAULT_ROI_COLOURS)]


def _walk_loops(cut_edges: list) -> tuple[list[list[tuple[float, float, float]]], int]:
    """Convert a set of BMEdge objects from a bisect into ordered closed loops.

    Returns ``(loops, dropped_edge_count)``. Each loop is a list of
    ``(x, y, z)`` float tuples in Blender world-space metres. Every input edge
    is consumed exactly once: it either becomes part of a closed loop or is
    counted in ``dropped_edge_count``. Open chains (from non-watertight
    meshes) and degenerate single-edge intersections are discarded, since
    emitting them as ``CLOSED_PLANAR`` contours would be incorrect.

    Dangling chains are peeled off first (repeatedly removing degree-1
    vertices), so branch points such as a loop with a stray edge attached do
    not derail the loop walk. At crossings where multiple continuations
    remain (e.g. a figure-eight cross-section), the walk closes a loop back
    onto its own path when possible. At a planar pinch it follows the next
    edge in angular order rather than crossing to the opposite edge. Loops joined by a
    bridging edge are each recovered; only the bridge is dropped.

    The walk uses vertex/edge object-identity comparisons, which are valid
    while the bmesh remains alive.
    """
    if not cut_edges:
        return [], 0

    # Incidence map using BMVert objects as keys and edge lists as values.
    incident: dict = {}
    for edge in cut_edges:
        v0, v1 = edge.verts
        incident.setdefault(v0, []).append(edge)
        incident.setdefault(v1, []).append(edge)

    used: set[int] = set()
    dropped = 0

    def _other(edge, vert):
        v0, v1 = edge.verts
        return v1 if vert is v0 else v0

    def _unused(vert) -> list:
        return [edge for edge in incident.get(vert, []) if id(edge) not in used]

    def _direction(a, b) -> tuple[float, float, float]:
        dx = float(b.co.x) - float(a.co.x)
        dy = float(b.co.y) - float(a.co.y)
        dz = float(b.co.z) - float(a.co.z)
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm <= 0.0:
            return (0.0, 0.0, 0.0)
        return (dx / norm, dy / norm, dz / norm)

    # ------------------------------------------------------------------
    # Peel dangling chains: repeatedly consume edges at degree-1 vertices.
    # Whatever remains has minimum degree 2, so the loop walk below cannot
    # be lured into a dead end right next to a branch vertex.
    # ------------------------------------------------------------------
    pending = [vert for vert in incident if len(_unused(vert)) == 1]
    while pending:
        vert = pending.pop()
        chain = _unused(vert)
        if len(chain) != 1:
            continue
        edge = chain[0]
        used.add(id(edge))
        dropped += 1
        neighbor = _other(edge, vert)
        if len(_unused(neighbor)) == 1:
            pending.append(neighbor)

    loops: list[list[tuple[float, float, float]]] = []

    for seed in cut_edges:
        if id(seed) in used:
            continue
        used.add(id(seed))
        # ``path`` is the chain of vertices walked so far. Whenever the walk
        # returns to a vertex already on it, the part walked since that
        # vertex is a closed loop: it is emitted and the walk carries on from
        # what is left. Discarding the whole path instead lost valid contours
        # whenever two loops were joined by a stray edge.
        path: list = list(seed.verts)
        # Keep loop closure linear in the number of contour edges.
        path_indices = {vert: index for index, vert in enumerate(path)}
        while len(path) > 1:
            current = path[-1]
            candidates = _unused(current)
            if not candidates:
                # Dead end: give up this one edge and try another branch.
                dropped += 1
                del path_indices[path.pop()]
                continue

            prev_dir = _direction(path[-2], current)
            best_edge = None
            best_key = (False, -2.0)
            for edge in candidates:
                nxt = _other(edge, current)
                direction = _direction(current, nxt)
                dot = (
                    prev_dir[0] * direction[0]
                    + prev_dir[1] * direction[1]
                    + prev_dir[2] * direction[2]
                )
                if len(incident[current]) >= 4:
                    # At a degree-4 (or higher) pinch, take the next unused
                    # edge clockwise from the reverse incoming direction.
                    # Straight-through pairing can cross the other contour.
                    cross = prev_dir[0] * direction[1] - prev_dir[1] * direction[0]
                    turn = math.atan2(cross, -dot) % (2 * math.pi)
                    key = (False, -turn)
                else:
                    # Preserve bridge and simple closed-loop recovery.
                    key = (path_indices.get(nxt, len(path)) < len(path) - 2, dot)
                if best_edge is None or key > best_key:
                    best_edge, best_key = edge, key

            used.add(id(best_edge))
            nxt = _other(best_edge, current)
            hit = path_indices.get(nxt)
            if hit is None:
                path_indices[nxt] = len(path)
                path.append(nxt)
                continue
            loop = path[hit:]
            if len(loop) >= 3:
                loops.append([(float(v.co.x), float(v.co.y), float(v.co.z)) for v in loop])
            else:
                # Two edges joining the same pair of vertices enclose nothing.
                dropped += len(loop)
            for vert in loop[1:]:
                del path_indices[vert]
            del path[hit + 1:]

    return loops, dropped


def _world_bmesh(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    *,
    apply_modifiers: bool,
) -> bmesh.types.BMesh:
    """Return a new world-space bmesh for ``obj`` (caller must ``free()``)."""
    if apply_modifiers and depsgraph is not None:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh_data = obj_eval.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        world_matrix = obj_eval.matrix_world
    else:
        obj_eval = None
        mesh_data = obj.data
        world_matrix = obj.matrix_world

    bm = bmesh.new()
    try:
        if mesh_data is None:
            return bm
        bm.from_mesh(mesh_data)
        # Imported flat-shaded faces can have separate vertices at the exact
        # same position. Join their open seams on the temporary mesh before
        # cutting, otherwise each face contributes a disconnected open chain.
        boundary_vertices = [vert for vert in bm.verts if vert.is_boundary]
        if boundary_vertices:
            bmesh.ops.remove_doubles(bm, verts=boundary_vertices, dist=0.0)
        bm.transform(world_matrix)
    except Exception:
        bm.free()
        raise
    finally:
        if obj_eval is not None:
            obj_eval.to_mesh_clear()
    return bm


def _bmesh_z_extent(bm: bmesh.types.BMesh) -> tuple[float, float] | None:
    """Return the mesh's world-space Z span, or ``None`` when it has no verts.

    The span is padded by the bisect tolerance so a plane that
    ``bmesh.ops.bisect_plane`` would still snap geometry onto is never
    considered out of range.
    """
    z_values = [float(vert.co.z) for vert in bm.verts]
    if not z_values:
        return None
    return (
        min(z_values) - _BISECT_TOLERANCE_M,
        max(z_values) + _BISECT_TOLERANCE_M,
    )


def _outline_edges(cut_edges: list, z_m: float) -> list:
    """Drop cut edges that lie *inside* a face resting on the slice plane.

    ``bisect_plane`` reports every existing edge that lies in the plane, not
    only new cuts. When a flat face of the mesh sits exactly on a slice (the
    cap of a cylinder, a step in a stepped phantom) its internal edges come
    back too: the diagonals of a triangulated cap, the grid of a subdivided
    one. They join the outline's vertices by shortcuts, and the loop walk
    could then return a triangle of the cap instead of its outline.

    An edge belongs to the cross-section outline only if at least one of its
    faces leaves the plane (a side wall). Edges whose faces all lie in the
    plane, and loose edges with no face, are removed.
    """

    def in_plane(face) -> bool:
        return all(abs(float(vert.co.z) - z_m) <= _BISECT_TOLERANCE_M for vert in face.verts)

    return [
        edge for edge in cut_edges
        if any(not in_plane(face) for face in edge.link_faces)
    ]


def _slice_plane(
    bm_base: bmesh.types.BMesh, z_m: float
) -> tuple[list[list[tuple[float, float, float]]], int]:
    """Bisect ``bm_base`` at ``z_m``; return ``(loops, dropped_edge_count)``."""
    bm_slice = bm_base.copy()
    try:
        bm_slice.verts.ensure_lookup_table()
        bm_slice.edges.ensure_lookup_table()
        bm_slice.faces.ensure_lookup_table()

        geom_all = list(bm_slice.verts) + list(bm_slice.edges) + list(bm_slice.faces)
        result = bmesh.ops.bisect_plane(
            bm_slice,
            geom=geom_all,
            dist=_BISECT_TOLERANCE_M,
            plane_co=(0.0, 0.0, float(z_m)),
            plane_no=(0.0, 0.0, 1.0),
            clear_outer=False,
            clear_inner=False,
        )
        cut_edges = [elem for elem in result["geom_cut"] if isinstance(elem, bmesh.types.BMEdge)]
        return _walk_loops(_outline_edges(cut_edges, float(z_m)))
    finally:
        bm_slice.free()


def _extract_contours_iter(
    obj: bpy.types.Object,
    z_positions_m: Sequence[float],
    depsgraph: bpy.types.Depsgraph,
    *,
    apply_modifiers: bool = True,
) -> Generator[tuple[int, int], None, tuple[dict[float, list[list[tuple[float, float, float]]]], int]]:
    """Generator variant of :func:`extract_contours_from_mesh`.

    Yields ``(planes_done, total_planes)`` after each bisected Z plane and
    returns ``(contours, dropped_edge_count)`` where the count totals the
    open/ambiguous cut edges discarded across all planes.
    """
    bm_base = _world_bmesh(obj, depsgraph, apply_modifiers=apply_modifiers)
    try:
        contours: dict[float, list[list[tuple[float, float, float]]]] = {}
        dropped_total = 0
        # Every bisect copies the whole mesh, so planes that cannot intersect
        # it are skipped outright. A structure occupying a few centimetres of
        # a whole-body grid would otherwise pay for hundreds of full-mesh
        # copies that can only ever return an empty contour.
        z_extent = _bmesh_z_extent(bm_base)
        for index, z_m in enumerate(z_positions_m, start=1):
            if z_extent is None or not (z_extent[0] <= float(z_m) <= z_extent[1]):
                contours[float(z_m)] = []
                yield index, len(z_positions_m)
                continue
            loops, dropped = _slice_plane(bm_base, z_m)
            contours[float(z_m)] = loops
            dropped_total += dropped
            yield index, len(z_positions_m)
    finally:
        bm_base.free()
    return contours, dropped_total


def extract_contours_from_mesh(
    obj: bpy.types.Object,
    z_positions_m: Sequence[float],
    depsgraph: bpy.types.Depsgraph,
    *,
    apply_modifiers: bool = True,
) -> dict[float, list[list[tuple[float, float, float]]]]:
    """Extract closed planar contours at multiple Z positions from ``obj``.

    Parameters
    ----------
    obj:
        A Blender mesh object.  Its world-space transform is applied to all
        vertex positions before slicing.
    z_positions_m:
        Sequence of Z coordinates in Blender world-space **metres** at which
        to extract contour cross-sections.
    depsgraph:
        Evaluated dependency graph used to resolve modifier stacks when
        ``apply_modifiers`` is ``True``.
    apply_modifiers:
        When ``True`` the evaluated (modifier-applied) mesh is used.
        When ``False`` the base mesh data is used instead.

    Returns
    -------
    dict
        Maps each Z position (in metres) to a (possibly empty) list of
        contour loops.  Each loop is an ordered list of
        ``(x_m, y_m, z_m)`` world-space metre tuples.
        The caller is responsible for converting positions to millimetres
        when writing DICOM attributes.
    """
    generator = _extract_contours_iter(
        obj, z_positions_m, depsgraph, apply_modifiers=apply_modifiers
    )
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            contours, _dropped = stop.value
            return contours


#: Plain-data ROI definition consumed by :func:`build_rtstruct_dataset`:
#: ``(roi_name, (r, g, b), roi_interpreted_type, contours_by_z)`` where
#: ``contours_by_z`` maps Z metres to lists of ``(x, y, z)`` metre loops.
RoiDefinition = tuple[
    str,
    tuple[int, int, int],
    str,
    dict[float, list[list[tuple[float, float, float]]]],
]


def _point_in_loop(x: float, y: float, loop_xy: np.ndarray) -> bool:
    """Even-odd (ray crossing) test of point ``(x, y)`` against a closed loop."""
    x0 = loop_xy[:, 0]
    y0 = loop_xy[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)
    straddles = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return bool(np.count_nonzero(straddles & (x < x_cross)) % 2)


#: Vertices of a loop tested against another loop to decide nesting.
_NESTING_SAMPLE_POINTS = 16


def _lies_inside(inner_xy: np.ndarray, outer_xy: np.ndarray) -> bool:
    """Return True when loop ``inner_xy`` lies entirely inside ``outer_xy``.

    Evenly spaced vertices of the inner loop are tested; loops that cross
    have some vertices inside and some outside, so they are not "inside".
    """
    # A tangent vertex is on the boundary, not outside. Require a strict
    # interior sample as well so coincident loops cannot be mistaken for holes.
    tolerance = 1e-8  # metres, consistent with the planar triangulation
    if (np.any(inner_xy.min(axis=0) < outer_xy.min(axis=0) - tolerance)
            or np.any(inner_xy.max(axis=0) > outer_xy.max(axis=0) + tolerance)):
        return False
    segment = np.roll(outer_xy, -1, axis=0) - outer_xy
    squared = np.sum(segment * segment, axis=1)
    step = max(1, len(inner_xy) // _NESTING_SAMPLE_POINTS)
    sample = inner_xy[::step]
    # Midpoints also cover a cavity whose vertices all happen to touch.
    midpoints = (inner_xy + np.roll(inner_xy, -1, axis=0)) * 0.5
    strictly_inside = False
    for point in np.concatenate((sample, midpoints[::step])):
        offset = point - outer_xy
        projection = np.divide(np.sum(offset * segment, axis=1), squared,
                               out=np.zeros_like(squared), where=squared > 0)
        closest = offset - np.clip(projection, 0, 1)[:, None] * segment
        if np.any(np.sum(closest * closest, axis=1) <= tolerance ** 2):
            continue
        if not _point_in_loop(float(point[0]), float(point[1]), outer_xy):
            return False
        strictly_inside = True
    return strictly_inside


def _has_nested_loops(loops: Sequence[Sequence[Sequence[float]]]) -> bool:
    """Return True when one loop on a plane lies entirely inside another.

    Only true nesting (a cavity) counts. Loops cut from two overlapping
    surfaces of one mesh cross each other, with some vertices inside and some
    outside; treating those as XOR would carve their overlap out as a hole.
    """
    polygons = [np.asarray(loop, dtype=np.float64)[:, :2] for loop in loops if len(loop) >= 3]
    return any(
        _lies_inside(inner, outer)
        for index, inner in enumerate(polygons)
        for other_index, outer in enumerate(polygons)
        if other_index != index
    )


#: Edges of a loop probed to decide whether the loop bounds the solid.
_BOUNDARY_SAMPLE_EDGES = 8

#: In-plane distance (metres) a probe point is moved off a contour edge, to
#: either side. Far above single-precision noise in the mesh coordinates and
#: far below the finest voxel spacing the add-on offers (0.1 mm).
_BOUNDARY_PROBE_OFFSET_M = 2e-5


def _loop_bounds_filled_region(
    loop: Sequence[Sequence[float]],
    z_m: float,
    is_filled: FillTest,
) -> Optional[bool]:
    """Does the solid end at this loop (filled on one side, empty on the other)?

    A cut through the mesh surface is a real contour only where it separates
    solid from empty space. Probe points are placed just either side of edges
    spread around the loop and classified with the voxelizer's own fill rule:

    * ``True``  - some probe pair differs: the loop is an outline or a hole.
    * ``False`` - every probe pair agrees: the loop lies inside solid (the cut
      of a part overlapping a larger part) or inside empty space.
    * ``None``  - no probe pair could be classified.
    """
    xy = np.asarray(loop, dtype=np.float64)[:, :2]
    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    # Probe edges spread evenly around the loop, so no stretch of it goes
    # unexamined.
    probe_edges = np.unique(
        np.linspace(0, len(xy), _BOUNDARY_SAMPLE_EDGES, endpoint=False).astype(np.int64)
    )
    agreeing_pairs = 0
    for index in probe_edges.tolist():
        length = float(lengths[index])
        if length <= 4.0 * _BOUNDARY_PROBE_OFFSET_M:
            continue  # Too short to step off reliably.
        mid_x, mid_y = xy[index] + 0.5 * edges[index]
        # Unit normal of the edge within the cutting plane.
        offset_x = -edges[index, 1] / length * _BOUNDARY_PROBE_OFFSET_M
        offset_y = edges[index, 0] / length * _BOUNDARY_PROBE_OFFSET_M
        one_side = is_filled(float(mid_x + offset_x), float(mid_y + offset_y), float(z_m))
        other_side = is_filled(float(mid_x - offset_x), float(mid_y - offset_y), float(z_m))
        if one_side is None or other_side is None:
            continue
        if one_side != other_side:
            return True
        agreeing_pairs += 1
    return False if agreeing_pairs else None


def _triangulate_intersections(loops: list):
    """Return a planar subdivision only when the input constraints intersect."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt

    points = []
    edges = []
    for loop in loops:
        start = len(points)
        points.extend(Vector((x, y)) for x, y, _ in loop)
        edges.extend((start + i, start + (i + 1) % len(loop)) for i in range(len(loop)))

    verts, _, triangles, sources, edge_sources, _ = delaunay_2d_cdt(
        points, edges, [], 1, 1e-8, True
    )
    # Most slices are simple disjoint or nested outlines. Avoid probing
    # every triangle unless constraints were split or coincident.
    if (len(verts) == len(points) and all(len(ids) == 1 for ids in sources)
            and sum(map(len, edge_sources)) == len(edges)):
        return None
    return verts, triangles


#: Interior points of a triangle (corner weights) tried in turn when a fill
#: test is ambiguous: the centroid first, then points nearer each corner.
_TRIANGLE_PROBE_WEIGHTS = (
    (1 / 3, 1 / 3, 1 / 3),
    (0.55, 0.28, 0.17),
    (0.17, 0.55, 0.28),
    (0.28, 0.17, 0.55),
)


def _triangle_is_filled(a, b, c, z_m: float, is_filled: FillTest) -> Optional[bool]:
    """Is this triangle inside the solid? ``None`` when every probe is ambiguous.

    The whole triangle lies in one region, so any interior point gives the same
    answer. Trying another one recovers from a vertical ray that happens to
    graze a mesh edge, as the voxelizer's sub-voxel retries do.
    """
    for wa, wb, wc in _TRIANGLE_PROBE_WEIGHTS:
        inside = is_filled(
            wa * a.x + wb * b.x + wc * c.x,
            wa * a.y + wb * b.y + wc * c.y,
            z_m,
        )
        if inside is not None:
            return inside
    return None


def _resolve_slice_boundaries(loops: list, z_m: float, is_filled: Optional[FillTest]) -> list:
    """Split crossing outlines before encoding a whole ROI with XOR.

    Blender's constrained triangulation divides the slice into regions of
    constant membership. Keep only edges separating filled and empty regions.
    This also handles a cavity partly filled by another solid.

    Raises ``ValueError`` when the filled region cannot be determined.
    """
    if len(loops) < 2 or is_filled is None:
        return loops
    subdivision = _triangulate_intersections(loops)
    if subdivision is None:
        return _keep_boundary_loops(loops, z_m, is_filled)
    verts, triangles = subdivision

    boundary = set()
    for a, b, c in triangles:
        inside = _triangle_is_filled(verts[a], verts[b], verts[c], z_m, is_filled)
        if inside is None:
            raise ValueError(f"Ambiguous RT Structure intersection at Z={z_m * 1000:g} mm")
        if inside:
            for u, v in ((a, b), (b, c), (c, a)):
                edge = (min(u, v), max(u, v))
                if edge in boundary:
                    boundary.remove(edge)
                else:
                    boundary.add(edge)

    bm = bmesh.new()
    try:
        nodes = [bm.verts.new((v.x, v.y, z_m)) for v in verts]
        outline = [bm.edges.new((nodes[a], nodes[b])) for a, b in sorted(boundary)]
        result, dropped = _walk_loops(outline)
        if dropped or not result:
            raise ValueError(f"Could not resolve RT Structure contours at Z={z_m * 1000:g} mm")
        return result
    finally:
        bm.free()


def _keep_boundary_loops(
    loops: Sequence[Sequence[Sequence[float]]],
    z_m: float,
    is_filled: Optional[FillTest],
) -> list:
    """Drop cut loops that do not bound the solid the voxelizer fills.

    Bisecting a mesh returns the cut of *every* surface, including surfaces
    buried inside the solid: an organ joined into a larger body mesh cuts a
    loop inside the body outline although the image is solid right across it.
    A reader's even/odd or XOR rule would carve that loop out as a hole, so
    it is removed. The inner loop of a ring, tube or hollow shell is kept:
    there the solid really does end.

    Only a loop lying entirely inside another loop is examined. Loops that
    cross each other (partly overlapping parts) are kept whole, as are loops
    that stand apart.
    """
    if is_filled is None or len(loops) < 2:
        return list(loops)
    outlines = [
        np.asarray(loop, dtype=np.float64)[:, :2] if len(loop) >= 3 else None for loop in loops
    ]
    kept: list = []
    for index, loop in enumerate(loops):
        xy = outlines[index]
        nested = xy is not None and any(
            other is not None and other_index != index and _lies_inside(xy, other)
            for other_index, other in enumerate(outlines)
        )
        if nested and _loop_bounds_filled_region(loop, z_m, is_filled) is False:
            continue
        kept.append(loop)
    return kept


def build_rtstruct_dataset(
    roi_defs: Sequence[RoiDefinition],
    *,
    series_instance_uid: str,
    sop_instance_uid: str,
    study: Optional[StudyDetails] = None,
    series_description: str = "RT Structure Set from DICOMator",
    series_number: int = 1,
    bbox_min_z_m: float = 0.0,
    vz_m: float = 0.0,
    referenced_ct_series_instance_uid: Optional[str] = None,
    referenced_ct_sop_class_uid: Optional[str] = None,
    referenced_ct_sop_instance_uids: Optional[Sequence[str]] = None,
    derivation_description: Optional[str] = None,
    roi_descriptions: Sequence[str] = (),
    **study_fields,
):
    """Build an RT Structure Set ``FileDataset`` from plain contour data.

    This is the Blender-free half of the RTSTRUCT export: it takes ROI
    definitions already extracted from mesh objects and assembles the pydicom
    dataset, so it can be exercised (and unit-tested) without ``bpy``.
    The caller is responsible for saving the returned dataset.

    ``roi_descriptions`` optionally gives one note per ROI, stored as its ROI
    Description. Fields of ``study`` may also be given as keyword arguments.
    """
    if not shared_constants.ensure_pydicom_available():
        raise RuntimeError("pydicom not available")

    study = resolve_study_details(study, study_fields)
    Dataset = shared_constants.Dataset

    ds = new_dicom_dataset(
        RTSTRUCT_SOP_CLASS,
        sop_instance_uid,
        derivation_description or "Synthetic RT Structure Set contoured from Blender geometry",
        # Implicit VR: explicit VR gives DS elements a 2-byte length field, so
        # a single contour loop with more than ~2,300 points (a finely
        # tessellated body outline) would overflow 64 KB and be re-encoded as
        # UN, which RT readers cannot interpret as ContourData.
        implicit_vr=True,
    )
    write_patient_and_study(ds, study)
    write_series(
        ds,
        study,
        modality="RTSTRUCT",
        series_instance_uid=series_instance_uid,
        series_number=series_number,
        description=truncate_lo(series_description, "RT Structure Set from DICOMator"),
    )
    write_virtual_equipment(ds)
    ds.OperatorsName = ""

    # --- Structure Set Identification ---
    # StructureSetLabel has VR SH (max 16 characters); longer values are
    # non-conformant and trigger pydicom warnings.
    ds.StructureSetLabel = truncate_sh(series_description, "DICOMator")
    ds.StructureSetName = truncate_lo(series_description, "DICOMator")
    ds.StructureSetDate = study.date_str
    ds.StructureSetTime = study.time_str

    # --- Approval ---
    # The Approval module is mandatory in the RT Structure Set IOD (PS3.3
    # A.19.3) and Approval Status is Type 1; strict importers reject a
    # structure set without it. Synthetic contours are never reviewed.
    ds.ApprovalStatus = "UNAPPROVED"

    # --- Referenced Frame of Reference Sequence ---
    ref_for_seq = Dataset()
    ref_for_seq.FrameOfReferenceUID = study.frame_of_reference_uid

    # Reference the co-exported CT series (if provided) so downstream TPS
    # tools can trace the structure set back to the images it was drawn
    # on.  RTReferencedSeriesSequence is Type 1 inside a study item, so
    # when no CT series was co-exported the RTReferencedStudySequence is
    # omitted entirely rather than written with an empty series sequence.
    if (
        referenced_ct_series_instance_uid
        and referenced_ct_sop_instance_uids
        and referenced_ct_sop_class_uid
    ):
        rt_ref_study = Dataset()
        rt_ref_study.ReferencedSOPClassUID = "1.2.840.10008.3.1.2.3.2"  # RT Study
        rt_ref_study.ReferencedSOPInstanceUID = study.study_instance_uid

        rt_ref_series = Dataset()
        rt_ref_series.SeriesInstanceUID = referenced_ct_series_instance_uid
        contour_image_sequence: list = []
        for sop_uid in referenced_ct_sop_instance_uids:
            img_item = Dataset()
            img_item.ReferencedSOPClassUID = referenced_ct_sop_class_uid
            img_item.ReferencedSOPInstanceUID = sop_uid
            contour_image_sequence.append(img_item)
        rt_ref_series.ContourImageSequence = contour_image_sequence
        rt_ref_study.RTReferencedSeriesSequence = [rt_ref_series]
        ref_for_seq.RTReferencedStudySequence = [rt_ref_study]
    ds.ReferencedFrameOfReferenceSequence = [ref_for_seq]

    # --- Structure Set ROI Sequence ---
    roi_sequence = []
    for roi_number, (roi_name, _colour, _roi_type, _contours) in enumerate(roi_defs, start=1):
        roi_item = Dataset()
        roi_item.ROINumber = roi_number
        roi_item.ReferencedFrameOfReferenceUID = study.frame_of_reference_uid
        # ROIName has VR LO (max 64 encoded bytes).
        roi_item.ROIName = truncate_lo(roi_name, f"ROI {roi_number}")
        # Contours are computed by bisecting the mesh, not drawn by a person.
        roi_item.ROIGenerationAlgorithm = "AUTOMATIC"
        if roi_number <= len(roi_descriptions) and roi_descriptions[roi_number - 1]:
            # ROIDescription has VR ST (max 1024 characters).
            roi_item.ROIDescription = truncate_dicom_text(roi_descriptions[roi_number - 1], 1024)
        roi_sequence.append(roi_item)
    ds.StructureSetROISequence = roi_sequence

    # Build a lookup from Z plane → referenced CT SOP Instance UID so we
    # can attach a ContourImageSequence to every emitted contour.
    ct_uids_by_slice: list[str] = (
        list(referenced_ct_sop_instance_uids)
        if referenced_ct_sop_instance_uids is not None
        else []
    )

    def _referenced_ct_sop_uid_for_z(z_m: float) -> Optional[str]:
        if not ct_uids_by_slice or vz_m <= 0.0:
            return None
        idx = int(round((float(z_m) - bbox_min_z_m) / vz_m - 0.5))
        if 0 <= idx < len(ct_uids_by_slice):
            centre = bbox_min_z_m + (idx + 0.5) * vz_m
            if abs(float(z_m) - centre) <= min(1e-6, vz_m * 0.01):
                return ct_uids_by_slice[idx]
        return None

    # --- ROI Contour Sequence ---
    roi_contour_sequence = []
    for roi_number, (_roi_name, colour, _roi_type, contours_by_z) in enumerate(roi_defs, start=1):
        r, g, b = colour

        roi_contour_item = Dataset()
        roi_contour_item.ReferencedROINumber = roi_number
        roi_contour_item.ROIDisplayColor = [int(r), int(g), int(b)]

        # A loop nested inside another (a cavity) needs explicit XOR semantics
        # to preserve the hole. Disjoint loops (two lungs in one mesh) are
        # plain CLOSED_PLANAR: that is what they mean, and several planning
        # systems still reject the newer CLOSEDPLANAR_XOR term. PS3.3
        # C.8.8.6.1 requires every contour of an XOR ROI to use the same type,
        # including slices that contain only one loop.
        geometric_type = (
            "CLOSEDPLANAR_XOR"
            if any(_has_nested_loops(loops) for loops in contours_by_z.values())
            else "CLOSED_PLANAR"
        )
        contour_sequence = []
        for z_m, loops in sorted(contours_by_z.items()):
            ref_sop_uid = _referenced_ct_sop_uid_for_z(z_m)
            for loop in loops:
                if len(loop) < 3:
                    continue
                # Flatten to [x1_mm, y1_mm, z1_mm, x2_mm, ...] in mm.
                contour_data: list[str] = []
                for (x_m, y_m, _z) in loop:
                    contour_data.extend(format_ds(round(value * 1000.0, 4))
                                        for value in (x_m, y_m, z_m))

                contour_item = Dataset()
                contour_item.ContourGeometricType = geometric_type
                contour_item.NumberOfContourPoints = len(loop)
                contour_item.ContourData = contour_data
                if ref_sop_uid and referenced_ct_sop_class_uid:
                    img_ref = Dataset()
                    img_ref.ReferencedSOPClassUID = referenced_ct_sop_class_uid
                    img_ref.ReferencedSOPInstanceUID = ref_sop_uid
                    contour_item.ContourImageSequence = [img_ref]
                contour_sequence.append(contour_item)

        # Contour Sequence is Type 3, but when present it must hold at least
        # one item (PS3.3 C.8.8.6), so an ROI with no cross-sections omits it.
        if contour_sequence:
            roi_contour_item.ContourSequence = contour_sequence
        roi_contour_sequence.append(roi_contour_item)

    ds.ROIContourSequence = roi_contour_sequence

    # --- RT ROI Observations Sequence ---
    observations_sequence = []
    for obs_number, (roi_name, _colour, roi_type, _contours) in enumerate(roi_defs, start=1):
        obs_item = Dataset()
        obs_item.ObservationNumber = obs_number
        obs_item.ReferencedROINumber = obs_number
        # ROIObservationLabel has VR SH (max 16 characters).
        obs_item.ROIObservationLabel = truncate_sh(roi_name, f"ROI{obs_number}")
        obs_item.RTROIInterpretedType = truncate_sh(
            str(roi_type or "OAR").upper(),
            "OAR",
        )
        obs_item.ROIInterpreter = ""
        observations_sequence.append(obs_item)

    ds.RTROIObservationsSequence = observations_sequence

    return ds


def export_rtstruct_to_dicom(
    objects: Sequence[bpy.types.Object],
    bbox_min: "mathutils.Vector",  # noqa: F821 – mathutils present in Blender
    voxel_size: Sequence[float] | float,
    n_slices: int,
    output_dir: str,
    depsgraph: bpy.types.Depsgraph,
    **kwargs,
) -> dict[str, str]:
    """Write an RT Structure Set DICOM file for the supplied mesh objects.

    Blocking wrapper around :func:`export_rtstruct_to_dicom_iter`; see that
    function for parameter documentation.
    """
    generator = export_rtstruct_to_dicom_iter(
        objects, bbox_min, voxel_size, n_slices, output_dir, depsgraph, **kwargs
    )
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            return stop.value


def export_rtstruct_to_dicom_iter(
    objects: Sequence[bpy.types.Object],
    bbox_min: "mathutils.Vector",  # noqa: F821 – mathutils present in Blender
    voxel_size: Sequence[float] | float,
    n_slices: int,
    output_dir: str,
    depsgraph: bpy.types.Depsgraph,
    *,
    study: Optional[StudyDetails] = None,
    series_description: str = "RT Structure Set from DICOMator",
    apply_modifiers: bool = True,
    series_instance_uid: Optional[str] = None,
    series_number: int = 1,
    phase_index: Optional[int] = None,
    referenced_ct_series_instance_uid: Optional[str] = None,
    referenced_ct_sop_class_uid: Optional[str] = None,
    referenced_ct_sop_instance_uids: Optional[Sequence[str]] = None,
    derivation_description: Optional[str] = None,
    **study_fields,
) -> Generator[tuple[int, int], None, dict[str, str]]:
    """Write an RT Structure Set DICOM file for the supplied mesh objects.

    Generator variant: yields ``(planes_done, total_planes)`` while contours
    are extracted, then returns the result dict.

    Parameters
    ----------
    objects:
        Sequence of Blender mesh objects to export as ROIs.  Each object
        yields one ROI in the structure set.
    bbox_min:
        World-space origin of the shared voxel grid in metres.  Used to
        compute the Z positions of contour planes so that the structure set
        aligns with the co-exported CT or dose volume.
    voxel_size:
        Voxel edge lengths in metres; either a scalar or a 3-tuple
        ``(vx_m, vy_m, vz_m)``.
    n_slices:
        Number of axial slices (depth dimension of the voxel grid).  The
        contour planes are placed at the centre of each voxel:
        ``z = bbox_min_z + (i + 0.5) × vz`` for *i* in 0…n_slices-1.
    output_dir:
        Absolute path to the output directory.
    depsgraph:
        Evaluated dependency graph from the current Blender context.
    study:
        Patient, study and frame of reference to share with the co-exported
        volumes. Its fields may also be given as keyword arguments. Patient
        Position is not written: an RT Structure Set uses the RT Series
        module (PS3.3 C.8.8.1), which has no such attribute.
    series_description:
        Human-readable label placed in ``SeriesDescription`` /
        ``StructureSetLabel``.
    apply_modifiers:
        Whether to evaluate modifier stacks when extracting mesh geometry.
    series_instance_uid:
        Series UID. A new one is generated if *None*.
    series_number:
        DICOM series number for the RT Structure Set object.
    phase_index:
        Optional 1-based phase index used in the output filename.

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
    generate_uid = shared_constants.generate_uid

    try:
        _vx_m, _vy_m, vz_m = resolve_positive_voxel_size(voxel_size)
        resolved_slices = int(n_slices)
        if resolved_slices <= 0:
            raise ValueError("n_slices must be greater than zero")
        bbox_min_z_m = float(bbox_min.z)
        if not math.isfinite(bbox_min_z_m):
            raise ValueError("bbox_min.z must be finite")
        os.makedirs(output_dir, exist_ok=True)
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        return {"error": str(exc)}

    # Z positions at the voxel centre for each slice (metres).
    z_positions_m: list[float] = [
        bbox_min_z_m + (i + 0.5) * vz_m for i in range(resolved_slices)
    ]

    series_instance_uid = series_instance_uid or generate_uid()
    sop_instance_uid = generate_uid()

    # Extract contours for every object before building the DICOM dataset so
    # that bmesh operations are completed while we still hold references.
    all_contours: list[dict[float, list[list[tuple[float, float, float]]]]] = []
    warnings: list[str] = []
    roi_descriptions: list[str] = []
    total_planes = max(1, len(objects) * len(z_positions_m))
    planes_done = 0
    for obj in objects:
        subtask = _extract_contours_iter(
            obj, z_positions_m, depsgraph, apply_modifiers=apply_modifiers
        )
        while True:
            try:
                next(subtask)
            except StopIteration as stop:
                contours, dropped = stop.value
                roi_description = ""
                if any(len(loops) > 1 for loops in contours.values()):
                    is_filled = object_fill_test(obj, depsgraph, apply_modifiers=apply_modifiers)
                    omitted_mm: list[str] = []
                    for z_m, loops in contours.items():
                        try:
                            contours[z_m] = _resolve_slice_boundaries(loops, z_m, is_filled)
                        except ValueError:
                            # One unresolvable slice must not discard the whole
                            # export; a missing contour beats a wrong one.
                            contours[z_m] = []
                            omitted_mm.append(f"{z_m * 1000:g}")
                    if omitted_mm:
                        shown = ", ".join(omitted_mm[:5]) + ("..." if len(omitted_mm) > 5 else "")
                        warnings.append(
                            f"ROI '{obj.name}': contours omitted on {len(omitted_mm)} slice(s) where "
                            f"overlapping surfaces could not be resolved (Z = {shown} mm)"
                        )
                        # Recorded in the file too: whoever receives it never
                        # sees Blender's warnings.
                        roi_description = (
                            f"INCOMPLETE: contours omitted on {len(omitted_mm)} slice(s) where overlapping "
                            f"surfaces could not be resolved. Z (mm): {', '.join(omitted_mm)}"
                        )
                all_contours.append(contours)
                roi_descriptions.append(roi_description)
                if dropped:
                    warnings.append(
                        f"{dropped} open/ambiguous cut edge(s) discarded while "
                        f"contouring '{obj.name}' (non-watertight mesh?)"
                    )
                break
            planes_done += 1
            if planes_done % 8 == 0:
                yield planes_done, total_planes
    yield planes_done, total_planes

    roi_defs: list[RoiDefinition] = [
        (
            obj.name,
            _roi_colour_from_object(obj, index),
            str(getattr(obj, "dicomator_roi_type", "OAR")).upper(),
            contours_by_z,
        )
        for index, (obj, contours_by_z) in enumerate(zip(objects, all_contours))
    ]

    try:
        ds = build_rtstruct_dataset(
            roi_defs,
            study=study,
            series_instance_uid=series_instance_uid,
            sop_instance_uid=sop_instance_uid,
            series_description=series_description,
            series_number=series_number,
            bbox_min_z_m=bbox_min_z_m,
            vz_m=vz_m,
            referenced_ct_series_instance_uid=referenced_ct_series_instance_uid,
            referenced_ct_sop_class_uid=referenced_ct_sop_class_uid,
            referenced_ct_sop_instance_uids=referenced_ct_sop_instance_uids,
            derivation_description=derivation_description,
            roi_descriptions=roi_descriptions,
        )

        if phase_index is not None:
            filename = os.path.join(output_dir, f"Phase_{int(phase_index):03d}_RTStruct.dcm")
        else:
            filename = os.path.join(output_dir, "RTStruct.dcm")

        ds.save_as(filename, enforce_file_format=True)

    except Exception as exc:
        return {"error": f"Error saving RT Structure Set DICOM file: {exc}"}

    return {
        "success": f"Successfully exported RT Structure Set to {filename}",
        "warnings": warnings,
    }


__all__ = [
    "build_rtstruct_dataset",
    "extract_contours_from_mesh",
    "export_rtstruct_to_dicom",
    "export_rtstruct_to_dicom_iter",
]
