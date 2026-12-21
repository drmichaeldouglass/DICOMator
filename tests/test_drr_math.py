"""Tests for the pure-NumPy math helpers in drr.py."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import load_module

drr = load_module("drr")

BOX_MIN = np.array([0.0, 0.0, 0.0], dtype=np.float32)
BOX_MAX = np.array([1.0, 1.0, 1.0], dtype=np.float32)


def _intersect(origin, direction):
    origins = np.asarray([origin], dtype=np.float32)
    directions = np.asarray([direction], dtype=np.float32)
    entry, exit_, valid = drr._ray_box_intersections(origins, directions, BOX_MIN, BOX_MAX)
    return float(entry[0]), float(exit_[0]), bool(valid[0])


def test_ray_hits_box():
    entry, exit_, valid = _intersect((-2.0, 0.5, 0.5), (1.0, 0.0, 0.0))
    assert valid
    np.testing.assert_allclose(entry, 2.0, atol=1e-5)
    np.testing.assert_allclose(exit_, 3.0, atol=1e-5)


def test_ray_misses_box():
    entry, exit_, valid = _intersect((-2.0, 5.0, 5.0), (1.0, 0.0, 0.0))
    assert not valid
    assert entry == 0.0
    assert exit_ == 0.0


def test_ray_origin_inside_box_clamps_entry_to_zero():
    entry, exit_, valid = _intersect((0.5, 0.5, 0.5), (1.0, 0.0, 0.0))
    assert valid
    assert entry == 0.0
    np.testing.assert_allclose(exit_, 0.5, atol=1e-5)


def test_axis_parallel_ray_with_zero_components():
    entry, exit_, valid = _intersect((0.5, 0.5, -2.0), (0.0, 0.0, 1.0))
    assert valid
    np.testing.assert_allclose(entry, 2.0, atol=1e-4)
    np.testing.assert_allclose(exit_, 3.0, atol=1e-4)


@pytest.mark.parametrize("x", [0.0, 1.0])
def test_parallel_ray_on_box_face_keeps_its_full_path(x):
    entry, exit_, valid = _intersect((x, 0.5, -2.0), (0.0, 0.0, 1.0))
    assert valid
    np.testing.assert_allclose([entry, exit_], [2.0, 3.0])


def test_parallel_ray_just_outside_box_is_not_tilted_into_it():
    _entry, _exit, valid = _intersect((-1e-9, 0.5, -2.0), (0.0, 0.0, 1.0))
    assert not valid


def test_small_negative_direction_keeps_its_sign():
    origins = np.array([[1e-9, 0.5, 0.0]])
    directions = np.array([[-1e-9, 0.0, 1.0]])
    entry, exit_, valid = drr._ray_box_intersections(
        origins, directions, BOX_MIN, np.array([1.0, 1.0, 10.0])
    )
    assert valid[0]
    np.testing.assert_allclose([entry[0], exit_[0]], [0.0, 1.0])


def test_ray_pointing_away_is_invalid():
    entry, exit_, valid = _intersect((-2.0, 0.5, 0.5), (-1.0, 0.0, 0.0))
    assert not valid


def test_normalize_projection_zeros():
    out = drr._normalize_projection(np.zeros((8, 10), dtype=np.float32))
    assert out.dtype == np.uint16
    assert not np.any(out)


def test_normalize_projection_fixed_is_linear_in_line_integral():
    integrals = np.full((4, 4), 0.25 * drr.FIXED_MAX_LINE_INTEGRAL, dtype=np.float32)
    out = drr._normalize_projection(integrals, fixed=True)
    assert out.dtype == np.uint16
    expected = int(np.round(0.25 * 65535.0))
    assert np.all(np.abs(out.astype(np.int64) - expected) <= 1)


def test_normalize_projection_keeps_bone_contrast_through_a_thick_body():
    """2 cm of extra bone behind 30 cm of water must stay clearly visible.

    The former ``1 - exp(-L)`` mapping saturated at body thicknesses and left
    only ~50 grey levels between these two rays in both modes.
    """

    mu_water = 20.0  # m^-1
    soft = mu_water * 0.30
    bone = soft + 2.0 * mu_water * 0.02  # HU 1000 -> mu = 2 * mu_water
    integrals = np.zeros((10, 10), dtype=np.float32)  # air around the body
    integrals[2:8, 2:8] = soft
    integrals[4:6, 4:6] = bone
    for fixed in (False, True):
        out = drr._normalize_projection(integrals, fixed=fixed).astype(np.int64)
        assert out[4, 4] - out[2, 2] > 500, fixed


def test_normalize_projection_percentile_spans_uint16_range():
    rng = np.random.default_rng(2)
    integrals = rng.uniform(0.05, 4.0, size=(64, 64)).astype(np.float32)
    out = drr._normalize_projection(integrals)
    assert out.dtype == np.uint16
    assert int(out.min()) == 0
    assert int(out.max()) == 65535


def test_hu_to_linear_attenuation_uses_physical_water_scale():
    hu = np.array([-1000.0, 0.0, 1000.0], dtype=np.float32)
    attenuation = drr._hu_to_linear_attenuation(hu, 20.0)
    np.testing.assert_allclose(attenuation, [0.0, 20.0, 40.0], atol=1e-6)
    assert attenuation.dtype == np.float32


def test_hu_to_linear_attenuation_rejects_invalid_water_coefficient():
    hu = np.zeros((2, 2), dtype=np.float32)
    for value in (0.0, -1.0, np.nan, np.inf):
        try:
            drr._hu_to_linear_attenuation(hu, value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid water coefficient {value!r} to fail")


def test_normalize_projection_keeps_contrast_in_a_small_object():
    """An object covering ~1% of the detector must not clip to flat white:
    the upper window limit is measured over attenuated rays, not over air."""
    integrals = np.zeros((200, 200), dtype=np.float32)
    integrals[90:110, 90:110] = 2.0          # soft tissue
    integrals[96:104, 96:104] = np.linspace(4.0, 5.0, 64, dtype=np.float32).reshape(8, 8)  # bone
    out = drr._normalize_projection(integrals)
    assert len(np.unique(out[96:104, 96:104])) > 32
    assert out[0, 0] == 0


def test_detector_size_truncates_like_the_blender_render():
    from types import SimpleNamespace as NS

    scene = NS(render=NS(resolution_x=1923, resolution_y=1081, resolution_percentage=50))
    assert drr.resolve_drr_detector_size(scene) == (961, 540)
    assert drr.resolve_drr_detector_size(scene, resolution_scale=2.0) == (1922, 1080)


def _exact(volume, origins, directions, voxel):
    origins, directions = np.asarray(origins, float), np.asarray(directions, float)
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    low, voxel = np.zeros(3), np.asarray(voxel, float)
    entry, exit_, valid = drr._ray_box_intersections(origins, directions, low, low + volume.shape * voxel)
    result = np.zeros(len(origins))
    result[valid] = drr._exact_line_integrals(
        volume, origins[valid], directions[valid], entry[valid], exit_[valid], low, voxel
    )
    return result


def test_thin_plate_attenuation_is_exact_at_every_angle():
    """A one-voxel plate attenuates by thickness / cos(angle), never by a whole step more or less."""
    volume = np.zeros((60, 60, 20), dtype=np.float32)
    volume[:, :, 10] = 20.0
    voxel = (0.001, 0.001, 0.001)
    angles = np.radians(np.linspace(-60, 60, 97))
    directions = np.stack([np.sin(angles), np.zeros_like(angles), -np.cos(angles)], axis=1)
    origins = np.array([0.0303, 0.0304, 0.0105]) - directions * 0.5
    np.testing.assert_allclose(_exact(volume, origins, directions, voxel), 0.02 / np.cos(angles), rtol=1e-6)


def test_exact_path_matches_an_independent_sorted_plane_calculation():
    rng = np.random.default_rng(1)
    shape, voxel = np.array((9, 7, 5)), np.array((0.002, 0.003, 0.004))
    volume = rng.random(shape).astype(np.float32)
    extent = shape * voxel
    targets = rng.random((300, 3)) * extent
    directions = rng.normal(size=(300, 3))
    directions[:60, 0] = 0  # Include rays parallel to one and two axes.
    directions[:30, 1] = 0
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origins = targets - directions * 0.2
    expected = []
    for origin, direction in zip(origins, directions):
        cuts = [
            (np.arange(n + 1) * v - o) / d
            for n, v, o, d in zip(shape, voxel, origin, direction) if d
        ]
        cuts = np.sort(np.concatenate(cuts))
        middles = origin + direction * ((cuts[1:] + cuts[:-1]) / 2)[:, None]
        index = np.floor(middles / voxel).astype(int)
        inside = np.all((index >= 0) & (index < shape), axis=1)
        expected.append(np.sum(np.diff(cuts)[inside] * volume[tuple(index[inside].T)]))
    np.testing.assert_allclose(_exact(volume, origins, directions, voxel), expected, rtol=1e-6)
