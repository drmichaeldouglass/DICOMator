"""Utilities for adding synthetic CT acquisition artifacts to voxel volumes."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .constants import AIR_DENSITY, MAX_HU_VALUE, MIN_HU_VALUE

GeneratorLike = np.random.Generator | int | None


def _get_generator(rng: GeneratorLike) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` from *rng* or create a new one."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _moving_average_along_axis(array: np.ndarray, kernel_size: int, axis: int) -> np.ndarray:
    """Apply a 1D moving average with ``kernel_size`` along ``axis``.

    Uses edge-padded 1D convolution so the output length along ``axis`` always
    matches the input length and avoids off-by-one bugs.
    """
    if kernel_size <= 1:
        return array
    k = int(kernel_size)
    if k < 1:
        return array

    arr = array.astype(np.float32, copy=False)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return _convolve_along_axis(arr, kernel, axis)


def _convolve_along_axis(array: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve ``array`` with a 1D kernel along one axis using edge padding."""

    arr = array.astype(np.float32, copy=False)
    kernel = kernel.astype(np.float32, copy=False)
    if kernel.size <= 1:
        return arr

    pad = int(kernel.size // 2)
    moved = np.moveaxis(arr, axis, -1)
    pad_widths = [(0, 0)] * (moved.ndim - 1) + [(pad, pad)]
    padded = np.pad(moved, pad_widths, mode="edge")
    # Batched sliding-window dot product: a zero-copy window view plus one
    # matmul replaces np.apply_along_axis (a Python loop over rows). The
    # kernel is flipped because convolution reverses it, whereas a window
    # dot product correlates.
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.size, axis=-1)
    smoothed = (windows @ kernel[::-1].copy()).astype(np.float32, copy=False)
    # Even-sized kernels produce one extra output sample; crop to match the
    # original np.convolve(..., 'valid') + center-crop behaviour.
    smoothed = smoothed[..., : moved.shape[-1]]

    return np.moveaxis(smoothed, -1, axis)


def _gaussian_kernel(kernel_size: int, sigma: float | None = None) -> np.ndarray:
    """Return a normalized odd-length Gaussian kernel."""

    if kernel_size <= 1:
        return np.ones(1, dtype=np.float32)
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer >= 1")

    radius = kernel_size // 2
    if sigma is None:
        sigma = max(0.5, float(kernel_size - 1) / 4.0)
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (coords / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))
    return kernel.astype(np.float32, copy=False)


def _gaussian_blur(array: np.ndarray, kernel_size: int, sigma: float | None = None) -> np.ndarray:
    """Apply a separable Gaussian blur to ``array``."""

    kernel = _gaussian_kernel(kernel_size, sigma=sigma)
    result = array.astype(np.float32, copy=False)
    for axis in range(result.ndim):
        result = _convolve_along_axis(result, kernel, axis)
    return result


def _remap_bilinear(
    image: np.ndarray,
    coord0: np.ndarray,
    coord1: np.ndarray,
    fill: float = 0.0,
) -> np.ndarray:
    """Sample ``image`` at floating-point coordinates using bilinear interpolation.

    ``coord0``/``coord1`` give, for every output pixel, the source position in
    the first/second axis of ``image``. Positions outside the image are set to
    ``fill``; samples on the last row or column use a clamped neighbour. This
    is a lightweight, NumPy-only
    stand-in for ``scipy.ndimage.map_coordinates`` (SciPy is not bundled with
    Blender's Python).
    """

    n0, n1 = image.shape
    if n0 <= 0 or n1 <= 0:
        raise ValueError("image must not be empty")
    x0 = np.floor(coord0).astype(np.int64)
    x1 = np.floor(coord1).astype(np.int64)
    f0 = (coord0 - x0).astype(np.float32)
    f1 = (coord1 - x1).astype(np.float32)

    valid = (coord0 >= 0.0) & (coord0 <= n0 - 1) & (coord1 >= 0.0) & (coord1 <= n1 - 1)
    x0c = np.clip(x0, 0, n0 - 1)
    x1c = np.clip(x1, 0, n1 - 1)
    x0n = np.minimum(x0c + 1, n0 - 1)
    x1n = np.minimum(x1c + 1, n1 - 1)

    img = image.astype(np.float32, copy=False)
    v00 = img[x0c, x1c]
    v01 = img[x0c, x1n]
    v10 = img[x0n, x1c]
    v11 = img[x0n, x1n]
    top = v00 * (1.0 - f1) + v01 * f1
    bot = v10 * (1.0 - f1) + v11 * f1
    out = top * (1.0 - f0) + bot * f0
    return np.where(valid, out, np.float32(fill)).astype(np.float32)


def _rotate_bilinear(image: np.ndarray, angle_rad: float, fill: float = 0.0) -> np.ndarray:
    """Rotate a 2D image about its centre by ``angle_rad`` (bilinear, NumPy-only)."""

    n0, n1 = image.shape
    c0 = (n0 - 1) / 2.0
    c1 = (n1 - 1) / 2.0
    o0, o1 = np.indices((n0, n1), dtype=np.float32)
    r0 = o0 - c0
    r1 = o1 - c1
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    # Inverse map: fetch the source pixel that rotates onto each output pixel.
    src0 = c0 + ca * r0 + sa * r1
    src1 = c1 - sa * r0 + ca * r1
    return _remap_bilinear(image, src0, src1, fill)


def _resize_bilinear(image: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Resample a 2D image to ``out_shape`` using bilinear interpolation.

    Both grids cover the same field of view, so output pixel ``i`` (of ``m``)
    has its centre at source coordinate ``(i + 0.5) * n / m - 0.5``. This is
    the inverse of :func:`_area_resample`, so a field that was reduced with
    one and enlarged with the other lands back where it started. Mapping the
    first and last pixel centres onto each other instead ("align corners")
    stretches the image about its centre: on a 1024-voxel slice worked on at
    256 it moved off-centre metal streaks more than a voxel away from the
    implant that causes them.
    """

    n0, n1 = image.shape
    m0, m1 = out_shape
    if (n0, n1) == (m0, m1):
        return image.astype(np.float32, copy=False)

    def source_coordinates(n: int, m: int) -> np.ndarray:
        centres = (np.arange(m, dtype=np.float64) + 0.5) * (float(n) / float(m)) - 0.5
        # Output pixels beyond the outermost source centres repeat the edge
        # value (this also covers a source axis of length 1).
        return np.clip(centres, 0.0, float(n - 1)).astype(np.float32)

    s0 = source_coordinates(n0, m0)
    s1 = source_coordinates(n1, m1)
    coord0 = np.repeat(s0[:, None], m1, axis=1)
    coord1 = np.repeat(s1[None, :], m0, axis=0)
    return _remap_bilinear(image, coord0, coord1, fill=0.0)


def _axis_spacings(shape: tuple[int, ...], voxel_size: Sequence[float] | None) -> np.ndarray:
    """Return per-axis voxel spacing (any unit; only ratios matter), default 1."""

    if voxel_size is None:
        return np.ones(len(shape), dtype=np.float64)
    spacings = np.asarray([float(v) for v in voxel_size], dtype=np.float64)
    if spacings.shape != (len(shape),) or not np.all(np.isfinite(spacings)) or np.any(spacings <= 0.0):
        raise ValueError("voxel_size must give one positive spacing per axis")
    return spacings


def _largest_extent(shape: tuple[int, ...], spacings: np.ndarray) -> float:
    """Physical extent of the longest axis of a volume (same unit as ``spacings``)."""

    return float(max(n * s for n, s in zip(shape, spacings, strict=True)))


def _area_resample(image: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Resample a 2D image to ``out_shape`` by exact area averaging.

    Each output pixel is the mean of the source area it covers (pixels are
    treated as piecewise constant), so the integral of the image is kept.
    Point-sampling interpolation instead skips whatever falls between sample
    positions: a 2x2-voxel metal seed on a 1024 grid reduced to 256 could
    vanish completely or appear at full strength depending on where it sat.
    """

    result = np.asarray(image, dtype=np.float64)
    for axis, m in enumerate(out_shape):
        n = result.shape[axis]
        if m == n:
            continue
        moved = np.moveaxis(result, axis, -1)
        cumulative = np.concatenate(
            (np.zeros(moved.shape[:-1] + (1,)), np.cumsum(moved, axis=-1)), axis=-1
        )
        # Source coordinates of the output pixel edges; the running integral
        # at a fractional edge adds the covered part of the pixel it splits.
        edges = np.linspace(0.0, float(n), int(m) + 1)
        index = np.minimum(np.floor(edges).astype(np.int64), n - 1)
        integral = cumulative[..., index] + (edges - index) * moved[..., index]
        resampled = np.diff(integral, axis=-1) * (float(m) / float(n))
        result = np.moveaxis(resampled, -1, axis)
    return result.astype(np.float32)


def _centred_coordinates(
    shape: tuple[int, ...],
    voxel_size: Sequence[float] | None = None,
) -> list[np.ndarray]:
    """Per-axis voxel-centre coordinates, centred on the volume.

    Coordinates span about -1 to 1 along the largest physical extent and use
    the same physical unit on every axis, so a thin slab spans only a small
    range around 0 (a single slice sits at 0, not at the edge -1).
    """

    spacings = _axis_spacings(shape, voxel_size)
    half_extent = 0.5 * _largest_extent(shape, spacings)
    return [
        ((np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * spacing / half_extent).astype(np.float32)
        for size, spacing in zip(shape, spacings, strict=True)
    ]


def _box_smooth_along_axis(array: np.ndarray, window: int, axis: int) -> np.ndarray:
    """Edge-padded moving average of odd length ``window`` along ``axis``.

    Gives the same result as :func:`_moving_average_along_axis` but never
    builds the padded array. The window of a smooth field is set by the
    volume's largest extent, so along a short axis (a stack of a few slices)
    it can be thousands of samples long; padding a 2-slice volume to that
    length allocated gigabytes. Here the window sum comes from a running
    (cumulative) sum, and samples beyond either end are counted as copies of
    the edge sample.
    """

    half = int(window) // 2
    moved = np.moveaxis(array, axis, -1)
    n = moved.shape[-1]
    if half < 1 or n == 1:
        # A window of one sample, or an axis whose every padded sample is the
        # same value, leaves the data unchanged.
        return array
    cumulative = np.zeros(moved.shape[:-1] + (n + 1,), dtype=np.float64)
    np.cumsum(moved, axis=-1, dtype=np.float64, out=cumulative[..., 1:])
    index = np.arange(n)
    upper = np.minimum(index + half + 1, n)
    lower = np.maximum(index - half, 0)
    total = cumulative[..., upper]
    total -= cumulative[..., lower]
    del cumulative
    # Window positions that fall off the low / high end of the axis.
    below = np.maximum(half - index, 0).astype(np.float64)
    above = np.maximum(index + half - (n - 1), 0).astype(np.float64)
    total += below * moved[..., :1]
    total += above * moved[..., -1:]
    total /= float(2 * half + 1)
    return np.moveaxis(total.astype(np.float32), -1, axis)


#: Moving-average passes per axis used to build a smooth random field.
_SMOOTHING_PASSES = 3


def _smooth_random_field(
    shape: tuple[int, ...],
    scale: float,
    rng: np.random.Generator,
    voxel_size: Sequence[float] | None = None,
) -> np.ndarray:
    """Return a smooth, zero-centred random field in roughly ``[-1, 1]``.

    Used to model spatially slowly-varying physical quantities such as the
    static-field (B0) inhomogeneity that drives MRI geometric distortion.

    ``scale`` is the correlation length as a fraction of the volume's
    *largest* physical extent, applied identically along every axis. Scaling
    each axis by its own length instead would make a thin stack of slices
    vary as fast across 4 slices as across the whole in-plane field of view.
    """

    spacings = _axis_spacings(shape, voxel_size)
    correlation_length = float(scale) * _largest_extent(shape, spacings)
    field = rng.normal(0.0, 1.0, size=shape).astype(np.float32, copy=False)
    for axis, spacing in enumerate(spacings):
        # Three passes of a moving average approximate a Gaussian. A single
        # pass leaves a field that is continuous but whose *gradient* is still
        # white noise (it is the difference of two noise samples one window
        # apart), and the distortion model multiplies the image by exactly
        # that gradient (the Jacobian), which showed up as line-to-line
        # striping. Dividing the window by sqrt(3) keeps the overall
        # correlation length, because the variances of the passes add.
        window = max(3, int(round(correlation_length / float(spacing) / math.sqrt(_SMOOTHING_PASSES))))
        if window % 2 == 0:
            window += 1
        for _pass in range(_SMOOTHING_PASSES):
            field = _box_smooth_along_axis(field, window, axis)
    field -= float(np.mean(field))
    max_abs = float(np.max(np.abs(field)))
    if max_abs > 0.0:
        field /= max_abs
    return field.astype(np.float32, copy=False)


def add_gaussian_noise(hu_array: np.ndarray, std_hu: float, rng: GeneratorLike = None) -> np.ndarray:
    """Add zero-mean Gaussian noise in HU to ``hu_array``.

    Parameters
    ----------
    hu_array:
        Input HU volume with shape ``(width, height, depth)``.
    std_hu:
        Standard deviation of the Gaussian noise in HU. Values ``<= 0`` return
        the original volume (converted to ``int16`` if necessary).
    rng:
        Optional seed or :class:`numpy.random.Generator` for reproducible noise.

    Returns
    -------
    numpy.ndarray
        The noisy HU volume as ``int16``.
    """

    if std_hu <= 0.0:
        return hu_array.astype(np.int16, copy=False)

    generator = _get_generator(rng)
    noisy = hu_array.astype(np.float32, copy=True)

    # Draw a Gaussian-distributed perturbation for each voxel.
    noise = generator.normal(0.0, float(std_hu), noisy.shape).astype(np.float32, copy=False)

    # Apply the perturbation and clamp to valid HU bounds. Round rather than
    # let the int16 cast truncate: truncation is toward zero, so it would pull
    # every voxel half a HU toward 0 and give nominally zero-mean noise a
    # systematic offset whose sign depends on the tissue's HU.
    noisy += noise
    noisy = np.clip(np.round(noisy), MIN_HU_VALUE, MAX_HU_VALUE)
    return noisy.astype(np.int16, copy=False)


def apply_partial_volume_effect(
    hu_array: np.ndarray,
    kernel_size: int = 3,
    iterations: int = 1,
    mix: float = 1.0,
) -> np.ndarray:
    """Blur sharp object boundaries to approximate scanner partial volume.

    Parameters
    ----------
    hu_array:
        Input HU volume.
    kernel_size:
        Support of the scanner point-spread kernel. Must be an odd integer
        greater than or equal to 1.
    iterations:
        Number of point-spread passes. Higher values produce stronger blending
        between adjacent materials.
    mix:
        Blend factor between the smoothed result and the original volume.
        ``mix=1`` keeps only the smoothed data, while ``mix=0`` returns the
        original array unchanged.

    Returns
    -------
    numpy.ndarray
        Volume with softened boundaries as ``int16``.
    """

    if kernel_size <= 1 or iterations <= 0:
        return hu_array.astype(np.int16, copy=False)
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer >= 1")

    mix = float(np.clip(mix, 0.0, 1.0))
    source = hu_array.astype(np.float32, copy=False)
    result = source.copy()

    # CT/MR partial volume is closer to a scanner point-spread function than a
    # box average. A separable Gaussian is a lightweight approximation.
    for _ in range(iterations):
        result = _gaussian_blur(result, kernel_size)

    if mix < 1.0:
        # Blend with the original data to retain some sharpness if requested.
        result = mix * result + (1.0 - mix) * source

    result = np.clip(np.round(result), MIN_HU_VALUE, MAX_HU_VALUE)
    return result.astype(np.int16, copy=False)


def add_metal_artifacts(
    hu_array: np.ndarray,
    intensity: float = 400.0,
    density_threshold: float = 2000.0,
    num_streaks: int = 60,
    falloff: float = 6.0,
    rng: GeneratorLike = None,
) -> np.ndarray:
    """Inject streak artifacts from high-density voxels using a projection model.

    Rather than drawing streaks at random image-space angles, this generates the
    artifact in the projection (sinogram) domain, which is where CT metal
    artifacts physically originate:

    1. Voxels above ``density_threshold`` form a metal attenuation map.
    2. The map is forward-projected (a discrete Radon transform) over a set of
       view angles, giving the metal path length seen by each detector reading.
    3. Two non-linear detector errors are modelled per view:
       * **Photon starvation** - very few photons survive the long, dense path,
         so the log-converted signal is dominated by noise. Modelled as a
         path-length-weighted random error that grows super-linearly with path.
       * **Beam hardening** - the polychromatic beam is preferentially hardened
         along dense paths, so the reconstructed value is under-estimated. This
         produces the dark bands that connect pairs of dense objects.
    4. The zero-mean view errors are unfiltered back-projected, which smears each
       inconsistent view across the image as a streak. Superimposing the views
       reproduces the classic star pattern that is tangent to the metal and the
       dark bands between separate implants.

    Parameters
    ----------
    hu_array:
        Input HU volume with shape ``(width, height, depth)``.
    intensity:
        Target amplitude of the streaks in HU: the robust (99.5th percentile)
        peak of the artifact in the most affected slice. Other slices scale
        with the amount and density of metal they contain.
    density_threshold:
        Voxels with HU above this value are treated as metal sources.
    num_streaks:
        Number of projection view angles distributed over 180 degrees. More
        views produce a denser, finer star pattern; at most 360 are used.
        Values ``<= 0`` fall back to an automatic count of 60. (Kept named ``num_streaks`` for backward
        compatibility with existing callers/UI.)
    falloff:
        Controls how quickly streaks decay with distance from the metal. Higher
        values localise the artifact closer to the dense object.
    rng:
        Optional seed or generator for deterministic results.

    Returns
    -------
    numpy.ndarray
        Volume containing the simulated metal artifacts as ``int16``.
    """

    generator = _get_generator(rng)
    result = hu_array.astype(np.float32, copy=True)
    width, height, depth = result.shape

    # Cap the working resolution of the (relatively expensive) rotation-based
    # projection so large grids stay responsive; the artifact is resampled back
    # to full resolution afterwards. Streaks are low-frequency, so this is a
    # good approximation.
    work_cap = 256
    num_views = int(num_streaks) if int(num_streaks) > 0 else 60
    num_views = int(np.clip(num_views, 1, 360))
    # ``falloff`` sharpens the radial decay of the back-projected streaks.
    decay = float(np.clip(falloff, 0.1, 24.0)) / 6.0

    # Slice-invariant quantities hoisted out of the per-slice loop: the
    # working resolution, projection angles, coordinate grids, and halo
    # kernel depend only on the volume's in-plane shape.
    scale = 1.0
    if max(width, height) > work_cap:
        scale = work_cap / float(max(width, height))
    w0 = max(1, int(round(width * scale)))
    h0 = max(1, int(round(height * scale)))
    # Use the common scale, not an axis-specific rounded extent.
    path_scale = 1.0 / scale
    angles = np.linspace(0.0, math.pi, num_views, endpoint=False)
    g0, g1 = np.indices((w0, h0), dtype=np.float32)
    half_diag = 0.5 * float(math.hypot(w0, h0)) + 1e-3
    halo_kernel = max(3, min(21, (min(width, height) // 10) * 2 + 1))

    # The projections are taken on a canvas padded to (at least) the slice
    # diagonal in both directions. Rotating inside a canvas the size of the
    # slice would push the corners out of view, so metal away from the centre
    # (or anywhere across a non-square slice) would vanish from some views
    # and the back-projection would leave uncovered wedges.
    diag = int(math.ceil(math.hypot(w0, h0)))
    pad0 = max(0, (diag - w0 + 1) // 2)
    pad1 = max(0, (diag - h0 + 1) // 2)
    canvas_shape = (w0 + 2 * pad0, h0 + 2 * pad1)

    # One fixed normalisation for the whole volume, so the streak strength
    # follows how dense the metal is and how much of it each slice cuts
    # through: a voxel barely above the threshold contributes almost nothing,
    # while a titanium implant at the top of the HU range contributes ~1 per
    # voxel of path.
    attn_reference = max(1.0, float(MAX_HU_VALUE) - float(density_threshold))

    # Pass 1: back-project the view errors of every slice containing metal.
    # The working-resolution fields are kept so pass 2 can scale them with a
    # single volume-wide factor (at most one float32 slice per metal slice,
    # well inside the stage's measured memory budget).
    slice_fields: list[tuple[int, np.ndarray, np.ndarray, float]] = []
    global_peak = 0.0
    for iz in range(depth):
        source_slice = hu_array[:, :, iz].astype(np.float32, copy=False)
        source_mask = source_slice > density_threshold
        if not np.any(source_mask):
            continue

        metal_excess = np.clip(source_slice - float(density_threshold), 0.0, None)
        attn = (metal_excess / attn_reference).astype(np.float32, copy=False)

        # Optionally downsample the attenuation map for the projection loop.
        # Area averaging keeps the metal's integrated attenuation, so a small
        # seed cannot fall between sample points and lose its streaks.
        attn_small = _area_resample(attn, (w0, h0)) if (w0, h0) != (width, height) else attn
        attn_canvas = np.zeros(canvas_shape, dtype=np.float32)
        attn_canvas[pad0:pad0 + w0, pad1:pad1 + h0] = attn_small

        back_proj_canvas = np.zeros(canvas_shape, dtype=np.float32)
        for angle in angles:
            rotated = _rotate_bilinear(attn_canvas, float(angle))
            # Line integral of metal along the rotated projection direction.
            # Expressed in full-resolution voxels, so the balance between the
            # path-squared and starvation terms does not depend on the
            # working-grid downsampling.
            path = rotated.sum(axis=0) * path_scale

            # Beam hardening: dark (negative) error growing with path length.
            beam_hardening = -(path ** 2)
            # Photon starvation: log-domain noise amplified along dense paths.
            starvation = generator.normal(0.0, 1.0, size=path.shape).astype(np.float32)
            starvation *= path * np.sqrt(1.0 + path)
            view_error = beam_hardening + 0.6 * starvation

            # Remove the DC term so the streaks are signed and do not bias HU.
            view_error -= float(np.mean(view_error))

            smear = np.broadcast_to(view_error, canvas_shape)
            back_proj_canvas += _rotate_bilinear(smear, -float(angle))

        back_proj = back_proj_canvas[pad0:pad0 + w0, pad1:pad1 + h0] / float(num_views)

        # Radial decay away from the metal so distant streaks fade, controlled by
        # ``falloff``. Distance is measured from the metal centroid. Axis 0 of
        # the working slice is the volume's X/width axis, axis 1 is Y/height.
        mask_small = _area_resample(source_mask.astype(np.float32), (w0, h0)) > 0.0
        if np.any(mask_small):
            c0 = float(np.mean(g0[mask_small]))
            c1 = float(np.mean(g1[mask_small]))
        else:
            c0, c1 = (w0 - 1) / 2.0, (h0 - 1) / 2.0
        rad = np.sqrt((g0 - c0) ** 2 + (g1 - c1) ** 2)
        rad_norm = rad / half_diag
        back_proj *= np.exp(-decay * rad_norm).astype(np.float32)

        # The peak is measured outside the metal: the back-projection is
        # strongest inside it, but those voxels are left untouched below, so
        # including them made a large implant's visible streaks far weaker
        # than the requested intensity.
        streak_voxels = np.abs(back_proj[~mask_small]) if not np.all(mask_small) else np.abs(back_proj)
        slice_peak = float(np.percentile(streak_voxels, 99.5))
        global_peak = max(global_peak, slice_peak)
        slice_fields.append((iz, back_proj, source_mask, slice_peak))

    if global_peak <= 0.0:
        return np.round(result).astype(np.int16, copy=False)

    # Pass 2: one scale factor for the whole volume, so the robust streak peak
    # of the most affected slice reaches ``intensity`` HU and slices cutting
    # through less (or less dense) metal get proportionally weaker streaks.
    intensity_scale = float(intensity) / global_peak
    for iz, back_proj, source_mask, slice_peak in slice_fields:
        slice_artifact = intensity_scale * back_proj

        if (w0, h0) != (width, height):
            slice_artifact = _resize_bilinear(slice_artifact, (width, height))

        # Broad beam-hardening shading immediately around the dense object,
        # weighted like the streaks by how strongly this slice hardens the beam.
        halo = _gaussian_blur(source_mask.astype(np.float32), halo_kernel)
        halo_max = float(np.max(halo))
        if halo_max > 0.0:
            halo /= halo_max
            slice_artifact -= 0.15 * float(intensity) * (slice_peak / global_peak) * halo

        # Do not let streaks corrupt the metal voxels themselves.
        slice_artifact[source_mask] = 0.0

        result[:, :, iz] = np.clip(result[:, :, iz] + slice_artifact, MIN_HU_VALUE, MAX_HU_VALUE)

    # Round rather than truncate toward zero on the int16 cast, so the streak
    # field stays zero-mean instead of biasing each voxel half a HU toward 0.
    return np.round(result).astype(np.int16, copy=False)


def add_ring_artifacts(
    hu_array: np.ndarray,
    ring_intensity: float = 80.0,
    ring_radius: float | None = None,
    thickness: float = 0.02,
    jitter: float = 0.02,
    rng: GeneratorLike = None,
) -> np.ndarray:
    """Add circular banding artifacts similar to detector gain errors.

    Parameters
    ----------
    hu_array:
        Input HU volume.
    ring_intensity:
        Maximum amplitude in HU applied to the generated rings.
    ring_radius:
        Relative radius of the ring (0 = center, 1 = edge). When ``None``, a
        small random cluster of detector-channel rings is generated.
    thickness:
        Relative radial thickness of each ring (Gaussian width before the
        per-ring random variation). Must be strictly positive.
    jitter:
        Standard deviation of a low-amplitude speckle field mixed with the
        rings to avoid perfectly smooth structures.
    rng:
        Optional seed or generator for deterministic behaviour.

    Returns
    -------
    numpy.ndarray
        Volume containing ring artifacts as ``int16``.
    """

    # Validate user-provided ring parameters.
    if not np.isfinite(thickness) or thickness <= 0.0:
        raise ValueError("thickness must be a positive number")
    if ring_radius is not None and not (0.0 <= ring_radius <= 1.0):
        raise ValueError("ring_radius must be between 0.0 and 1.0 (relative radius) or None")

    generator = _get_generator(rng)
    result = hu_array.astype(np.float32, copy=True)

    # Use explicit first-two axes from the volume to derive slice dimensions.
    # The volume is ordered (X, Y, Z), so axis 0 is the image X/width axis and
    # axis 1 is Y/height; the radial pattern is symmetric, so only the shape
    # match with result[:, :, iz] matters.
    if result.ndim < 3 or result.shape[2] == 0:
        return result.astype(np.int16, copy=False)
    size0 = int(result.shape[0])
    size1 = int(result.shape[1])
    depth = int(result.shape[2])

    idx0, idx1 = np.indices((size0, size1), dtype=np.float32)
    # In-plane pixels are square (one lateral voxel size), so both axes share
    # one normalisation: rings from a rotating detector are circles about the
    # centre, not ellipses stretched to each axis. Relative radius 1 reaches
    # the edge of the longer axis.
    half_extent = max(1.0, (max(size0, size1) - 1) / 2.0)
    norm0 = (idx0 - (size0 - 1) / 2.0) / half_extent
    norm1 = (idx1 - (size1 - 1) / 2.0) / half_extent

    # A persistent detector-channel calibration error reconstructs as a signed
    # ring. When no radius is specified, synthesize a small cluster of rings.
    ring_specs: list[tuple[float, float]] = []
    if ring_radius is None:
        for _ in range(int(generator.integers(2, 5))):
            ring_specs.append((float(generator.uniform(0.08, 0.95)), float(generator.choice([-1.0, 1.0]))))
    else:
        ring_specs.append((float(ring_radius), float(generator.choice([-1.0, 1.0]))))

    center1 = float(generator.normal(0.0, 0.015))
    center0 = float(generator.normal(0.0, 0.015))
    radius = np.sqrt((norm1 - center1) ** 2 + (norm0 - center0) ** 2)

    base_pattern = np.zeros((size0, size1), dtype=np.float32)
    t = float(thickness)
    for r0, sign in ring_specs:
        channel_width = t * float(generator.uniform(0.75, 1.35))
        amplitude = sign * float(ring_intensity) * float(generator.uniform(0.55, 1.0))
        ring = np.exp(-0.5 * ((radius - r0) / channel_width) ** 2).astype(np.float32, copy=False)
        base_pattern += amplitude * ring

    # Rings weaken near the edge because fewer reconstructed pixels sample the
    # same faulty detector channel across the rotation.
    base_pattern *= np.exp(-0.35 * radius**2)

    if jitter > 0.0:
        jitter_field = generator.normal(0.0, jitter, size=radius.shape).astype(np.float32, copy=False)
    else:
        jitter_field = 0.0

    # Apply the same base pattern to every slice, allowing small per-slice
    # scale/offset variations so the effect isn't perfectly identical
    # slice-to-slice. Slow axial modulation mimics channel drift while
    # preserving continuity; the per-slice factors are drawn as batches and
    # broadcast over the plane instead of looping slice by slice.
    scales = generator.uniform(0.97, 1.03, size=depth).astype(np.float32)
    offsets = generator.normal(0.0, abs(ring_intensity) * 0.01, size=depth).astype(np.float32)
    pattern = scales[None, None, :] * base_pattern[:, :, None] + offsets[None, None, :]
    if isinstance(jitter_field, np.ndarray):
        pattern += (abs(ring_intensity) * 0.1) * jitter_field[:, :, None]
    result += pattern
    # Round rather than truncate toward zero on the int16 cast, so the signed
    # ring pattern stays zero-mean instead of biasing each voxel toward 0.
    np.round(result, out=result)
    np.clip(result, MIN_HU_VALUE, MAX_HU_VALUE, out=result)

    return result.astype(np.int16, copy=False)


def add_motion_artifact(
    hu_array: np.ndarray,
    blur_size: int = 9,
    severity: float = 0.5,
    axis: int = 0,
    rng: GeneratorLike = None,
    fill_value: float = AIR_DENSITY,
) -> np.ndarray:
    """Simulate in-plane patient motion as directional blurring and ghosting.

    Parameters
    ----------
    hu_array:
        Input HU volume.
    blur_size:
        Length of the motion blur kernel (must be odd). Larger values smear the
        image more strongly along the selected axis.
    severity:
        Blend factor between the original slice and the blurred/ghosted version.
        ``0`` disables the artifact, while ``1`` keeps only the motion-blurred
        slice.
    axis:
        Axis within each slice along which the motion blur is applied. ``0``
        blurs along the x-axis (first dimension), ``1`` along the y-axis.
    rng:
        Optional seed or generator for deterministic ghost strength variation.
    fill_value:
        Signal used where motion shifts pixels beyond the field of view. Use
        air for CT and zero signal for MR; values never wrap across an edge.

    Returns
    -------
    numpy.ndarray
        Volume with simulated motion artifacts as ``int16``.
    """

    if blur_size <= 1 or severity <= 0.0:
        return hu_array.astype(np.int16, copy=False)
    if blur_size % 2 == 0:
        raise ValueError("blur_size must be an odd integer >= 1")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (x) or 1 (y) for in-plane motion blur")

    severity = float(np.clip(severity, 0.0, 1.0))

    generator = _get_generator(rng)
    result = hu_array.astype(np.float32, copy=True)
    depth = result.shape[2]
    half_width = blur_size // 2
    offsets = np.arange(-half_width, half_width + 1, dtype=np.int32)
    sigma = max(1.0, float(blur_size) / 4.0)
    weights = np.exp(-0.5 * (offsets.astype(np.float32) / sigma) ** 2)
    weights /= float(np.sum(weights))
    ghost_shift = max(1, blur_size // 3)

    def _shift_without_wrap(volume: np.ndarray, offset: int) -> np.ndarray:
        shifted = np.full_like(volume, float(fill_value), dtype=np.float32)
        if offset == 0:
            shifted[...] = volume
            return shifted
        amount = abs(int(offset))
        if amount >= volume.shape[axis]:
            return shifted
        source = [slice(None)] * volume.ndim
        target = [slice(None)] * volume.ndim
        if offset > 0:
            source[axis] = slice(0, -amount)
            target[axis] = slice(amount, None)
        else:
            source[axis] = slice(amount, None)
            target[axis] = slice(0, -amount)
        shifted[tuple(target)] = volume[tuple(source)]
        return shifted

    # Average displaced positions using physical padding. Circular wrapping
    # would make anatomy leaving one edge reappear at the opposite edge.
    blurred = np.zeros_like(result, dtype=np.float32)
    for offset, weight in zip(offsets, weights, strict=False):
        blurred += float(weight) * _shift_without_wrap(result, int(offset))

    # Residual ghost edges approximate projection inconsistency.
    ghost = 0.5 * _shift_without_wrap(result, ghost_shift)
    ghost += 0.5 * _shift_without_wrap(result, -ghost_shift)

    # Per-slice ghost strength, drawn in slice order (matches the previous
    # scalar-per-slice draws for a given seed) and broadcast over the plane.
    ghost_weight = generator.uniform(0.15, 0.35, size=depth).astype(np.float32)[None, None, :]

    result = (1.0 - severity) * result + severity * ((1.0 - ghost_weight) * blurred + ghost_weight * ghost)

    result = np.clip(np.round(result), MIN_HU_VALUE, MAX_HU_VALUE)
    return result.astype(np.int16, copy=False)


def add_poisson_noise(hu_array: np.ndarray, scale: float = 150.0, rng: GeneratorLike = None) -> np.ndarray:
    """Approximate CT quantum noise from transmitted photon statistics.

    Parameters
    ----------
    hu_array:
        Input HU volume.
    scale:
        Relative incident photon fluence. Larger values reduce the amount of
        noise. ``scale <= 0`` disables the artifact.
    rng:
        Optional seed or generator for deterministic noise.

    Returns
    -------
    numpy.ndarray
        Volume with Poisson-distributed fluctuations as ``int16``.
    """

    if not np.isfinite(scale):
        raise ValueError("scale must be finite")
    if scale <= 0.0:
        return hu_array.astype(np.int16, copy=False)

    generator = _get_generator(rng)
    source = hu_array.astype(np.float32, copy=True)

    # Convert HU to an approximate attenuation scale: air ~ 0, water ~ 1,
    # cortical bone > 1. The exact path length is unknown post-reconstruction,
    # so this models the local noise trend rather than a full projection.
    relative_attenuation = np.clip((source + 1000.0) / 1000.0, 0.0, 4.0)
    attenuation_coefficient = 0.35
    incident_photons = max(1.0, float(scale)) * 100.0
    expected_counts = incident_photons * np.exp(-attenuation_coefficient * relative_attenuation)
    expected_counts = np.clip(expected_counts, 1.0, None)

    measured_counts = generator.poisson(expected_counts).astype(np.float32, copy=False)
    measured_counts = np.clip(measured_counts, 1.0, None)
    log_error = -np.log(measured_counts / expected_counts)
    # -log(N / lambda) of a Poisson count is biased high by
    # 1/(2 lambda) + 5/(12 lambda^2) (second-order expansion of E[log N]), which
    # would brighten every voxel by ~20 HU at the lowest photon scale. Remove
    # it so the quantum noise stays zero-mean like the Gaussian option.
    inverse_counts = 1.0 / expected_counts
    log_error -= 0.5 * inverse_counts + (5.0 / 12.0) * inverse_counts * inverse_counts
    noise_hu = (1000.0 / attenuation_coefficient) * log_error
    noisy = source + noise_hu

    noisy = np.clip(np.round(noisy), MIN_HU_VALUE, MAX_HU_VALUE)
    return noisy.astype(np.int16, copy=False)


def add_bias_field_shading(
    intensity_array: np.ndarray,
    strength: float = 0.25,
    scale: float = 0.3,
    rng: GeneratorLike = None,
    voxel_size: Sequence[float] | None = None,
) -> np.ndarray:
    """Apply a smooth intensity bias field to mimic MRI coil shading.

    Parameters
    ----------
    intensity_array:
        Input volume whose intensities should be modulated.
    strength:
        Fractional amplitude of the multiplicative bias (0 disables the effect).
    scale:
        Relative smoothing window (0-1) controlling how quickly the bias varies.
        Larger values produce slower spatial variation.
    rng:
        Optional seed or :class:`numpy.random.Generator` for deterministic bias.
    voxel_size:
        Optional per-axis voxel spacing (any unit). Distances are measured
        physically, relative to the volume's largest extent, so a thin slab
        or anisotropic voxels do not compress the coil profile along one axis.

    Returns
    -------
    numpy.ndarray
        Volume with low-frequency multiplicative shading, preserving dtype.
    """

    if strength <= 0.0:
        return intensity_array

    generator = _get_generator(rng)
    source = intensity_array.astype(np.float32, copy=False)

    if source.size == 0:
        return intensity_array

    axes = _centred_coordinates(source.shape, voxel_size)
    # ``sparse=True`` returns broadcastable (W,1,1)/(1,H,1)/(1,1,D) views rather
    # than three dense coordinate volumes. The accumulation below broadcasts
    # identically, so the result is unchanged while the coil-field setup drops
    # from six volume-sized float32 arrays to none.
    coords = np.meshgrid(*axes, indexing="ij", sparse=True)
    center = [float(generator.normal(0.0, 0.25)) for _ in source.shape]
    coil_width = max(0.35, float(scale) * 1.5)
    radius_sq = np.zeros(source.shape, dtype=np.float32)
    for coord, center_value in zip(coords, center, strict=False):
        radius_sq += (coord - center_value) ** 2
    coil_field = np.exp(-0.5 * radius_sq / (coil_width**2)).astype(np.float32, copy=False)

    # Rescaled to the same [-1, 1] span as the coil term so its 25% weight is real.
    random_field = _smooth_random_field(source.shape, float(scale), generator, voxel_size)

    field = 0.75 * coil_field + 0.25 * random_field
    field -= float(np.mean(field))
    max_abs = float(np.max(np.abs(field)))
    if max_abs > 0.0:
        field /= max_abs
    bias = np.clip(1.0 + float(strength) * field, 0.05, None)

    biased = source * bias
    if np.issubdtype(intensity_array.dtype, np.integer):
        info = np.iinfo(intensity_array.dtype)
        biased = np.clip(np.round(biased), info.min, info.max)
    return biased.astype(intensity_array.dtype, copy=False)


def add_rician_noise(
    intensity_array: np.ndarray,
    sigma: float,
    rng: GeneratorLike = None,
) -> np.ndarray:
    """Add Rician-distributed noise appropriate for MR magnitude images.

    An MR magnitude image is the modulus of a complex signal whose real and
    imaginary channels each carry independent zero-mean Gaussian noise of
    standard deviation ``sigma``. The magnitude therefore follows a Rician
    distribution: at high signal it looks Gaussian, but as the true signal
    approaches zero the noise mean rises to ``sigma * sqrt(pi/2)`` and the
    background never reaches zero. This elevated noise floor is the reason plain
    additive Gaussian noise is unphysical for MR, especially in dark regions.

    Parameters
    ----------
    intensity_array:
        Input magnitude volume. Values are treated as non-negative signal.
    sigma:
        Standard deviation of the underlying complex-channel Gaussian noise, in
        image-intensity units. ``sigma <= 0`` returns the input unchanged.
    rng:
        Optional seed or :class:`numpy.random.Generator` for reproducibility.

    Returns
    -------
    numpy.ndarray
        Noisy magnitude volume, preserving the input dtype.
    """

    if sigma <= 0.0:
        return intensity_array

    generator = _get_generator(rng)
    signal = np.clip(intensity_array.astype(np.float32, copy=False), 0.0, None)

    real = signal + generator.normal(0.0, float(sigma), signal.shape).astype(np.float32, copy=False)
    imag = generator.normal(0.0, float(sigma), signal.shape).astype(np.float32, copy=False)
    magnitude = np.sqrt(real * real + imag * imag)

    if np.issubdtype(intensity_array.dtype, np.integer):
        info = np.iinfo(intensity_array.dtype)
        magnitude = np.clip(np.round(magnitude), max(0, info.min), info.max)
    return magnitude.astype(intensity_array.dtype, copy=False)


#: Upper bound on the intensity pile-up factor applied where a distortion
#: compresses the image. Real pile-ups are bright but finite (voxel averaging
#: and T2* blurring cap them); the bound keeps a near-folding field from
#: producing isolated extreme voxels.
_MAX_DISTORTION_JACOBIAN = 8.0


def _inverse_map_jacobian(coord0: np.ndarray, coord1: np.ndarray) -> np.ndarray:
    """Return |det J| of an in-plane inverse sampling map ``(coord0, coord1)``.

    Signal is conserved by a geometric distortion: when the output pixel at
    ``x`` gathers the source at ``f(x)``, its intensity is scaled by
    ``|det Df(x)|``. Compressed regions (several source voxels squeezed into
    one) brighten and stretched regions dim, which is the characteristic
    pile-up seen with off-resonance distortion.
    """

    def derivative(values: np.ndarray, axis: int, identity: bool) -> np.ndarray:
        if values.shape[axis] < 2:
            # A single-sample axis cannot move, so the map is the identity there.
            return np.full(values.shape, 1.0 if identity else 0.0, dtype=np.float32)
        return np.gradient(values, axis=axis).astype(np.float32, copy=False)

    d00 = derivative(coord0, 0, True)
    d01 = derivative(coord0, 1, False)
    d10 = derivative(coord1, 0, False)
    d11 = derivative(coord1, 1, True)
    jacobian = np.abs(d00 * d11 - d01 * d10)
    return np.minimum(jacobian, np.float32(_MAX_DISTORTION_JACOBIAN)).astype(np.float32, copy=False)


def add_mri_geometric_distortion(
    intensity_array: np.ndarray,
    gradient_strength: float = 0.05,
    b0_strength: float = 3.0,
    b0_scale: float = 0.35,
    readout_axis: int = 1,
    rng: GeneratorLike = None,
    voxel_size: Sequence[float] | None = None,
) -> np.ndarray:
    """Warp an MR volume to mimic geometric distortion.

    Two dominant, physically distinct mechanisms are modelled, both applied
    in-plane (per axial slice) where their clinical effect is greatest:

    * **Gradient non-linearity** - the spatial encoding gradients are only
      linear near iso-centre, so voxels are increasingly mis-mapped towards the
      edges of the field of view. This is modelled as a radial polynomial
      displacement (barrel/pincushion warp) that grows with the square of the
      distance from the image centre.
    * **B0 (static field) inhomogeneity** - off-resonance spins are mis-assigned
      along the frequency-encode (readout) direction by an amount proportional
      to the local field offset divided by the receiver bandwidth. This is
      modelled as a smooth off-resonance field that shifts voxels only along the
      readout axis, reproducing the characteristic local stretching/compression
      near air-tissue interfaces.

    Both warps conserve signal: intensities are scaled by the Jacobian of the
    mapping, so compressed regions brighten (pile-up) and stretched ones dim.

    Parameters
    ----------
    intensity_array:
        Input volume with shape ``(width, height, depth)``.
    gradient_strength:
        Radial gradient-non-linearity coefficient. Positive values push the
        periphery outward (pincushion), negative inward (barrel). Roughly the
        fractional displacement at the FOV corner. ``0`` disables it.
    b0_strength:
        Peak B0 off-resonance displacement in **voxels** along the readout axis.
        ``0`` disables it.
    b0_scale:
        Relative spatial smoothness of the off-resonance field (0-1); larger
        values vary more slowly across the volume.
    readout_axis:
        In-plane axis of the frequency-encode direction: ``0`` (x) or ``1`` (y).
    rng:
        Optional seed or generator for the off-resonance field.
    voxel_size:
        Optional per-axis voxel spacing (any unit) so the off-resonance field
        has the same physical smoothness along every axis.

    Returns
    -------
    numpy.ndarray
        Geometrically distorted volume, preserving the input dtype.
    """

    if not np.isfinite(gradient_strength) or not -0.5 <= gradient_strength <= 0.5:
        raise ValueError("gradient_strength must be finite and between -0.5 and 0.5")
    if intensity_array.ndim != 3:
        return intensity_array
    if abs(gradient_strength) <= 0.0 and b0_strength <= 0.0:
        return intensity_array
    if readout_axis not in (0, 1):
        raise ValueError("readout_axis must be 0 (x) or 1 (y)")

    generator = _get_generator(rng)
    source = intensity_array.astype(np.float32, copy=False)
    width, height, depth = source.shape

    c0 = (width - 1) / 2.0
    c1 = (height - 1) / 2.0
    o0, o1 = np.indices((width, height), dtype=np.float32)
    rel0 = o0 - c0
    rel1 = o1 - c1
    r_max_sq = (c0 * c0 + c1 * c1) + 1e-3
    rho_sq = (rel0 * rel0 + rel1 * rel1) / r_max_sq

    # A monotonic positive-strength inverse map, preserving the specified
    # fractional corner displacement. Its radial derivative is strictly
    # positive, unlike the cubic map which folds for strengths above 1/3.
    k = float(gradient_strength)
    if k > 0:
        coefficient = (1.0 - k) ** -2 - 1.0
        grad_factor = 1.0 / np.sqrt(1.0 + coefficient * rho_sq)
    else:
        # Negative strength is already monotonic with the original cubic map.
        grad_factor = 1.0 - k * rho_sq
    grad_factor = grad_factor.astype(np.float32)
    base0 = c0 + grad_factor * rel0
    base1 = c1 + grad_factor * rel1

    if b0_strength > 0.0:
        b0_field = _smooth_random_field((width, height, depth), float(b0_scale), generator, voxel_size)
    else:
        b0_field = None

    result = np.empty_like(source)
    if b0_field is None:
        # The gradient-only warp is identical for every slice, so the
        # sampling grid is computed once and all slices are gathered with
        # fancy indexing. Slabs of slices bound the float32 temporaries
        # (~4 volume-sized gathers) to roughly 256 MB.
        x0 = np.floor(base0).astype(np.int64)
        x1 = np.floor(base1).astype(np.int64)
        f0 = (base0 - x0).astype(np.float32)[:, :, None]
        f1 = (base1 - x1).astype(np.float32)[:, :, None]
        valid = (
            (base0 >= 0.0)
            & (base0 <= width - 1)
            & (base1 >= 0.0)
            & (base1 <= height - 1)
        )[:, :, None]
        x0c = np.clip(x0, 0, width - 1)
        x1c = np.clip(x1, 0, height - 1)
        x0n = np.minimum(x0c + 1, width - 1)
        x1n = np.minimum(x1c + 1, height - 1)
        jacobian = _inverse_map_jacobian(base0, base1)[:, :, None]
        slice_bytes = width * height * 4
        slab = max(1, min(depth, int(67_108_864 // max(1, slice_bytes))))
        for z0 in range(0, depth, slab):
            z1 = min(depth, z0 + slab)
            block = source[:, :, z0:z1]
            v00 = block[x0c, x1c, :]
            v01 = block[x0c, x1n, :]
            v10 = block[x0n, x1c, :]
            v11 = block[x0n, x1n, :]
            top = v00 * (1.0 - f1) + v01 * f1
            bot = v10 * (1.0 - f1) + v11 * f1
            out = (top * (1.0 - f0) + bot * f0) * jacobian
            result[:, :, z0:z1] = np.where(valid, out, np.float32(0.0))
    else:
        # B0 off-resonance shifts differ per slice, so each slice keeps its
        # own (already fully vectorized) bilinear remap.
        for iz in range(depth):
            shift = float(b0_strength) * b0_field[:, :, iz]
            if readout_axis == 0:
                coord0, coord1 = base0 + shift, base1
            else:
                coord0, coord1 = base0, base1 + shift
            result[:, :, iz] = (
                _remap_bilinear(source[:, :, iz], coord0, coord1, fill=0.0)
                * _inverse_map_jacobian(coord0, coord1)
            )

    if np.issubdtype(intensity_array.dtype, np.integer):
        info = np.iinfo(intensity_array.dtype)
        result = np.clip(np.round(result), info.min, info.max)
    return result.astype(intensity_array.dtype, copy=False)


def add_gibbs_ringing(
    intensity_array: np.ndarray,
    strength: float = 0.6,
    truncation: float = 0.2,
) -> np.ndarray:
    """Add Gibbs (truncation) ringing from finite k-space sampling.

    MR images are reconstructed from a finite region of k-space, so sharp edges
    are effectively convolved with a sinc, producing parallel bright/dark ripples
    that run alongside high-contrast boundaries (e.g. skull/CSF, fat/muscle).
    This is reproduced faithfully by transforming each slice to the frequency
    domain, discarding the outer fraction of k-space, and transforming back.

    Parameters
    ----------
    intensity_array:
        Input volume with shape ``(width, height, depth)``.
    strength:
        Blend factor (0-1) between the original slice and the truncated
        reconstruction. ``0`` disables the effect.
    truncation:
        Fraction of the k-space extent removed from each in-plane edge
        (0-0.49). Larger values give coarser, stronger ringing.

    Returns
    -------
    numpy.ndarray
        Volume with truncation ringing, preserving the input dtype.
    """

    if strength <= 0.0 or truncation <= 0.0:
        return intensity_array
    if intensity_array.ndim != 3:
        return intensity_array

    strength = float(np.clip(strength, 0.0, 1.0))
    truncation = float(np.clip(truncation, 0.0, 0.49))
    source = intensity_array.astype(np.float32, copy=False)
    width, height, depth = source.shape

    # Build a centred rectangular k-space mask keeping the inner (1-2*trunc) band
    # along each in-plane axis. The hard edge is what generates the ringing.
    keep0 = max(1, int(round(width * (1.0 - 2.0 * truncation))))
    keep1 = max(1, int(round(height * (1.0 - 2.0 * truncation))))
    # An even, truncated band would retain only one of a conjugate pair.
    # Keep an odd number centred at DC (or the entire axis, including Nyquist).
    if keep0 < width and keep0 % 2 == 0:
        keep0 -= 1
    if keep1 < height and keep1 % 2 == 0:
        keep1 -= 1
    mask = np.zeros((width, height), dtype=np.float32)
    # After fftshift the DC term sits at index n // 2, so centre the kept band
    # there. (n - keep) // 2 is one bin low when n is even and keep is odd, and
    # drops DC altogether when keep == 1.
    lo0 = width // 2 - keep0 // 2
    lo1 = height // 2 - keep1 // 2
    mask[lo0:lo0 + keep0, lo1:lo1 + keep1] = 1.0

    result = source.copy()
    # Batch the 2D FFTs over slabs of slices (axes 0/1 are the in-plane
    # axes). NumPy computes FFTs in complex128, so the slab size is capped to
    # keep the complex temporaries bounded (~256 MB) on large volumes while
    # still amortizing the per-call overhead; the math is identical to a
    # slice-at-a-time transform.
    slice_complex_bytes = width * height * 16
    slab = max(1, min(depth, int(268_435_456 // max(1, slice_complex_bytes))))
    mask3 = mask[:, :, None]
    for z0 in range(0, depth, slab):
        z1 = min(depth, z0 + slab)
        block = source[:, :, z0:z1]
        spectrum = np.fft.fftshift(np.fft.fft2(block, axes=(0, 1)), axes=(0, 1))
        truncated = np.fft.ifft2(np.fft.ifftshift(spectrum * mask3, axes=(0, 1)), axes=(0, 1))
        # MR images are magnitude data, so take the modulus of the result.
        truncated = np.abs(truncated).astype(np.float32)
        result[:, :, z0:z1] = (1.0 - strength) * block + strength * truncated

    if np.issubdtype(intensity_array.dtype, np.integer):
        info = np.iinfo(intensity_array.dtype)
        result = np.clip(np.round(result), info.min, info.max)
    return result.astype(intensity_array.dtype, copy=False)


__all__ = [
    "add_gaussian_noise",
    "apply_partial_volume_effect",
    "add_metal_artifacts",
    "add_ring_artifacts",
    "add_motion_artifact",
    "add_poisson_noise",
    "add_bias_field_shading",
    "add_rician_noise",
    "add_mri_geometric_distortion",
    "add_gibbs_ringing",
]
