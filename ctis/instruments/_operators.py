"""
An instrument as a pair of sparse matrices which act on plain arrays.
"""

from typing import Any, ClassVar
import dataclasses
import math
import numpy as np
import numba
import astropy.units as u
import named_arrays as na
import regridding

__all__ = [
    "Operators",
    "aligned",
    "dimensionless",
    "framed",
    "frames",
    "piece",
    "unaligned",
    "unit_weights",
    "vertices",
]


def aligned(
    a: Any,
    shape: dict[str, int],
    unit: u.UnitBase,
    dtype: type = np.float64,
) -> None | np.ndarray:
    """
    The values of a named array as a plain array which broadcasts against
    arrays of a given shape.

    The result has the axes of `shape`, in order, each with the length it has
    in `a`, or a length of one if `a` does not vary along it.
    It shares the memory of `a` if `a` is already in `unit` and in `dtype`,
    so it is not to be overwritten.

    It is :obj:`None` if `a` cannot be expressed this way: if it is not an
    array of scalars, if it has an axis which `shape` does not have or one of
    another length, or if it cannot be converted to `unit`, and
    :func:`unaligned`, which makes those checks, says which.
    The caller is expected to fall back on the named arrays themselves, which
    then handle `a` or raise the error it deserves.

    Parameters
    ----------
    a
        The array, or anything which can be converted to one.
    shape
        The axes of the result and the lengths `a` can have along them.
    unit
        The unit of the result.
    dtype
        The precision of the result.
    """
    a = na.as_named_array(a)

    if unaligned(a, shape=shape, unit=unit) is not None:
        return None

    # a view of the values, where the unit and the precision allow one
    result = a.explicit.ndarray_aligned(tuple(shape))
    if not isinstance(result, u.Quantity):
        result = result << u.dimensionless_unscaled

    return np.asarray(result.to_value(unit), dtype=dtype)


def unaligned(
    a: Any,
    shape: dict[str, int],
    unit: u.UnitBase,
) -> None | str:
    """
    Why :func:`aligned` cannot express a named array as a plain array,
    or :obj:`None` if it can.

    These are the checks of :func:`aligned`, which makes them here.

    The reason is what is said of the array, such as
    ``"has the axis 'time', which is not one of ('channel', 'x')"``,
    for the caller to name the array in front of.

    Parameters
    ----------
    a
        The array, or anything which can be converted to one.
    shape
        The axes that the array can have and the lengths it can have along
        them.
    unit
        The unit that the array has to be convertible to.
    """
    a = na.as_named_array(a)

    if not isinstance(a, na.AbstractScalarArray):
        return f"is a `{type(a).__name__}`, and not an array of scalars"

    a = a.explicit

    for ax, num in a.shape.items():
        if ax not in shape:
            return f"has the axis {ax!r}, which is not one of {tuple(shape)}"
        if num not in (1, shape[ax]):
            return f"has {num} elements along {ax!r}, and not {shape[ax]}"

    unit_a = na.unit_normalized(a)
    if not unit_a.is_equivalent(unit):
        name_a = f"in units of `{unit_a}`" if str(unit_a) else "dimensionless"
        name = f"`{unit}`" if str(unit) else "a dimensionless number"
        return f"is {name_a}, which cannot be converted to {name}"

    return None


def framed(
    a: Any,
    shape: dict[str, int],
    shape_frames: dict[str, int],
    unit: u.UnitBase,
    dtype: type = np.float64,
) -> None | np.ndarray:
    """
    The values of a named array as a plain, contiguous array of a given
    shape, followed by one axis for the frames.

    It is :obj:`None` if `a` cannot be expressed this way, see
    :func:`aligned`.
    The result can share the memory of `a`, so it is not to be overwritten.

    Parameters
    ----------
    a
        The array, or anything which can be converted to one.
    shape
        The axes which come first in the result and their lengths.
        If `a` does not vary along one of them, it is broadcast along it.
    shape_frames
        The axes of the frames and their lengths, which are merged into the
        last axis of the result.
    unit
        The unit of the result.
    dtype
        The precision of the result.
    """
    result = aligned(a, shape=shape | shape_frames, unit=unit, dtype=dtype)
    if result is None:
        return None

    shape_result = tuple(shape.values())
    result = np.broadcast_to(result, shape_result + tuple(shape_frames.values()))
    result = np.ascontiguousarray(result, dtype=dtype)

    return result.reshape(shape_result + (math.prod(shape_frames.values()),))


def frames(
    shape: dict[str, int],
    shape_own: dict[str, int],
    shape_other: dict[str, int],
) -> None | dict[str, int]:
    """
    The axes of the frames of a scene or of images, and their lengths: every
    axis of the array beyond its own.

    It is :obj:`None` if one of them is an axis of the other kind of array,
    since a scene with an axis of the images, or images with an axis of a
    scene, are not a stack of frames.
    The caller is expected to fall back on the named arrays themselves.

    Parameters
    ----------
    shape
        The axes of the array and their lengths.
    shape_own
        The axes that one frame of the array has: those of a scene, or those
        of the images.
    shape_other
        The axes of the other kind of array, which no axis of the frames can
        be named after.
    """
    result = {ax: num for ax, num in shape.items() if ax not in shape_own}

    if not result.keys().isdisjoint(shape_other):
        return None

    return result


def vertices(
    coordinates: na.AbstractVectorArray,
    shape: dict[str, int],
    unit: u.UnitBase,
) -> str | tuple[np.ndarray, ...]:
    """
    The components of the vertices of a grid as plain arrays of a given
    shape, or the reason that one of them cannot be expressed that way,
    such as ``"their component 'x' has the axis 'time', which is not one
    of ('x', 'y')"``, see :func:`aligned` and :func:`unaligned`.

    Parameters
    ----------
    coordinates
        The vertices of the grid.
    shape
        The axes of the result and their lengths.
    unit
        The unit of the result.
    """
    result = []
    for name, component in coordinates.components.items():
        values = aligned(component, shape=shape, unit=unit)
        if values is None:
            reason = unaligned(component, shape=shape, unit=unit)
            return f"their component {name!r} {reason}"
        result.append(np.broadcast_to(values, tuple(shape.values())))
    return tuple(result)


def piece(
    weights: tuple[na.AbstractScalarArray, dict[str, int], dict[str, int]],
    shape_input: dict[str, int],
    shape_output: dict[str, int],
    shape_weights: dict[str, int],
    index: dict[str, slice],
) -> tuple[tuple[np.ndarray, tuple[int, ...], tuple[int, ...]], tuple[int, ...]]:
    """
    A block of weights computed by :func:`named_arrays.regridding.weights` as
    a piece which :class:`regridding.RegridderBuilder` takes, with the index
    of its first element.

    Parameters
    ----------
    weights
        The weights of the block, with the shapes of the grids they were
        computed for.
        The axes they are an array over are the orthogonal axes, and the
        other axes of the grids are the resampled axes.
    shape_input
        The shape of the arrays the matrix is applied to: the orthogonal
        axes, followed by the resampled axes of the input grid in the order
        the grid has them.
        An orthogonal axis can have a length of one, which applies every
        element of the weights along it to the same input.
    shape_output
        The shape of the arrays the matrix returns: the orthogonal axes, in
        the same order as in `shape_input`, followed by the resampled axes of
        the output grid.
        An orthogonal axis can have a length of one, which sums what the
        elements of the weights along it give.
    shape_weights
        The orthogonal axes, in the same order as in `shape_input`, and the
        length of all the weights along each, which is that of `shape_input`
        or `shape_output`, or one if the weights do not vary along it.
    index
        The elements of the weights which the block holds, as a slice along
        each orthogonal axis that it does not hold whole.
    """
    array, shape_grid_input, shape_grid_output = weights

    axis_input = tuple(ax for ax in shape_grid_input if ax not in array.shape)
    axis_output = tuple(ax for ax in shape_grid_output if ax not in array.shape)
    axis_orthogonal = tuple(shape_weights)

    if tuple(shape_input) != axis_orthogonal + axis_input:
        raise ValueError(
            f"the input should have the orthogonal axes {axis_orthogonal}, "
            f"followed by the resampled axes of its grid, {axis_input}, but its "
            f"axes are {tuple(shape_input)}"
        )
    if tuple(shape_output) != axis_orthogonal + axis_output:
        raise ValueError(
            f"the output should have the axes {axis_orthogonal + axis_output}, "
            f"but its axes are {tuple(shape_output)}"
        )

    array = array.ndarray_aligned(axis_orthogonal)

    result = (
        array,
        array.shape + tuple(shape_grid_input[ax] for ax in axis_input),
        array.shape + tuple(shape_grid_output[ax] for ax in axis_output),
    )
    start = tuple(
        range(num)[index[ax]].start if ax in index else 0
        for ax, num in shape_weights.items()
    )

    return result, start


def add_flux(
    flux: np.ndarray,
    weights: tuple[na.AbstractScalarArray, dict[str, int], dict[str, int]],
    index: dict[str, slice],
    axis_line: str,
) -> None:
    """
    Add what each spectral line of a block of weights brings to the sensors,
    the sum of its entries over every channel, wavelength, voxel and pixel,
    to the element of `flux` for the line.

    Parameters
    ----------
    flux
        The sum for each line of the instrument so far, which is added to in
        place.
    weights
        The weights of the block, with the shapes of the grids they were
        computed for.
    index
        The elements of the weights which the block holds, see
        :func:`piece`.
    axis_line
        The axis of the spectral lines.
    """
    array, _, _ = weights

    start = 0
    if axis_line in index:
        start = range(flux.size)[index[axis_line]].start

    num = array.shape.get(axis_line, 1)
    for k in range(num):
        element = array[{axis_line: k}] if axis_line in array.shape else array

        # one element of the weights is the triple itself, which is not
        # flattened along with the others
        elements = element.ndarray
        if isinstance(elements, np.ndarray):
            elements = np.ravel(elements)
        else:
            elements = [elements]

        total = 0.0
        for _, _, values in elements:
            if getattr(values, "unit", None) is not None:
                values = values.to_value(u.dimensionless_unscaled)
            total += float(np.sum(values))
        flux[start + k] += total


def blend_lines(
    flux: np.ndarray,
    index_ion: np.ndarray,
    ratio: np.ndarray,
) -> np.ndarray:
    r"""
    The weight of each spectral line in the backprojection of its ion, see
    :attr:`Operators.blend`: its share of the photons of the ion which reach
    the sensors, :math:`\alpha_l = r_l \Phi_l / \sum_m r_m \Phi_m`.

    An ion none of whose lines reach the sensors gives each line its share
    of the ratios instead.

    Parameters
    ----------
    flux
        What each line brings to the sensors, :math:`\Phi_l`, see
        :func:`add_flux`.
    index_ion
        The ion which emits each line.
    ratio
        The photons which each line emits for each photon of its ion,
        :math:`r_l`.
    """
    num_ion = int(np.max(index_ion)) + 1

    weight = ratio * flux
    total = np.zeros(num_ion)
    np.add.at(total, index_ion, weight)
    total_ratio = np.zeros(num_ion)
    np.add.at(total_ratio, index_ion, ratio)

    total = total[index_ion]
    reached = total > 0
    shares = weight / np.where(reached, total, 1)

    return np.where(reached, shares, ratio / total_ratio[index_ion])


def unit_weights(
    weights: tuple[na.AbstractScalarArray, dict[str, int], dict[str, int]],
) -> None | u.UnitBase:
    """
    The unit of the values of weights computed by
    :func:`named_arrays.regridding.weights`, or :obj:`None` if they have none.

    The values of every element are in the same unit, as
    :class:`regridding.RegridderBuilder` requires of the weights it takes,
    so this is the unit of the first.

    Parameters
    ----------
    weights
        The weights, with the shapes of the grids they were computed for.
    """
    array, _, _ = weights

    for _, _, values in np.ravel(array.ndarray):
        return getattr(values, "unit", None)

    return None


def dimensionless(
    matrix: regridding.Regridder,
) -> regridding.Regridder:
    """
    A matrix assembled from weights which have a dimensionless unit, as those
    weighted by a vignetting model have, as the matrix without a unit, so that
    its products are the plain arrays which the compiled code takes.

    Parameters
    ----------
    matrix
        The matrix, which is changed in place.

    Raises
    ------
    astropy.units.UnitConversionError
        If the weights are in a unit which is not dimensionless, such as an
        area, which a matrix that acts on plain arrays cannot carry.
        The caller is expected to tell this from :func:`unit_weights` before
        assembling the matrix, and to fall back on the named arrays.
    """
    unit = matrix.unit
    if unit is None:
        return matrix

    factor = unit.to(u.dimensionless_unscaled)

    # only a unit such as a percentage changes the entries
    if factor != 1:
        matrix.data *= factor
    matrix.unit = None

    return matrix


@numba.njit(cache=True, parallel=True)
def _multiply(
    scene: np.ndarray,
    scale: np.ndarray,
    rows: np.ndarray,
    result: np.ndarray,
) -> None:
    """
    Multiply the scene of each frame by a factor for each channel and each
    voxel.

    This is one pass of :func:`numpy.multiply`, shared between the threads.

    Parameters
    ----------
    scene
        The scenes, an array with an axis for the wavelengths, two for the
        positions and one for the frames.
    scale
        The factors, an array with an axis for the channels followed by
        those of `result` without the frames, which need not be contiguous:
        a factor which does not vary along an axis can be broadcast along it.
    rows
        For each element of `result` along its wavelengths, the element of
        `scene` which it is the product of, along the wavelengths of the
        scene, which can repeat.
    result
        An array with an axis for the channels, one for the wavelengths, two
        for the positions and one for the frames, which is overwritten with
        the products.
    """
    num_channel, num_wavelength, num_x, num_y, num_frame = result.shape

    for k in numba.prange(num_channel * num_wavelength):
        c = k // num_wavelength
        w = k % num_wavelength
        row = rows[w]
        for x in range(num_x):
            for y in range(num_y):
                factor = scale[c, w, x, y]
                for f in range(num_frame):
                    result[c, w, x, y, f] = scene[row, x, y, f] * factor


@numba.njit(cache=True, parallel=True)
def _combine(
    photons: np.ndarray,
    gain: np.ndarray,
    gain_variance: np.ndarray,
    variance_read: np.ndarray,
    images: np.ndarray,
    variance: np.ndarray,
) -> None:
    """
    Sum what the forward matrix brings to every pixel from each spectral
    line into the signal of the pixel and the variance of its noise.

    This is one pass over the lines, shared between the threads, with every
    sum accumulated in double precision.
    The signal and the variance of the shot noise are kept from being
    negative once they are summed over the lines.

    Parameters
    ----------
    photons
        What the matrix brings to every pixel, an array with an axis for the
        channels, one for the lines, one for the pixels and one for the
        frames.
    gain
        The signal for each unit of `photons`, for each channel and each
        line.
    gain_variance
        The variance of the shot noise for each unit of `photons`, for each
        channel and each line.
    variance_read
        The variance of the read noise, for each channel and each pixel.
    images
        The signal, an array with an axis for the channels, one for the
        pixels and one for the frames, which is overwritten.
    variance
        The variance of the noise, an array like `images`, which is
        overwritten.
    """
    num_channel, num_line, num_pixel, num_frame = photons.shape

    for k in numba.prange(num_channel * num_pixel):
        c = k // num_pixel
        n = k % num_pixel
        for f in range(num_frame):
            signal = 0.0
            shot = 0.0
            for line in range(num_line):
                p = photons[c, line, n, f]
                signal += gain[c, line] * p
                shot += gain_variance[c, line] * p
            images[c, n, f] = max(signal, 0.0)
            variance[c, n, f] = max(shot, 0.0) + variance_read[c, n]


@numba.njit(cache=True, parallel=True)
def _blur(
    values: np.ndarray,
    kernel: np.ndarray,
    num_y: int,
    transpose: bool,
    result: np.ndarray,
) -> None:
    """
    Spread what every pixel of a sensor holds over the pixels around it, as
    the sensor does, or apply the transpose of that.

    The blur gives a pixel what each pixel around it sends there: a sum over
    the offsets of the kernel, of the share for that offset times what the
    pixel that far behind holds.
    Its transpose takes the same shares from the pixels ahead instead.
    What is spread past the edge of the sensor is lost, and nothing comes in
    from beyond it.

    This is one pass over the pixels, shared between the threads, in which
    every pixel sums its neighbors in the same order, in double precision,
    so it repeats exactly.

    Parameters
    ----------
    values
        What every pixel holds, an array with an axis for the channels, one
        for the spectral lines, one for the pixels and one for the frames.
        It can have a single line, which is then blurred with the kernel of
        each line of `result`.
    kernel
        The share of what a pixel holds which goes to the pixel at each
        offset from it, an array with an axis for the channels, one for the
        lines and one for the offsets along each spatial axis of the sensor,
        which are of odd length, with no offset in the middle.
    num_y
        The number of pixels along the second spatial axis of the sensor,
        which varies fastest along the pixels.
    transpose
        Whether to apply the transpose of the blur.
    result
        An array with an axis for the channels, one for the lines, one for
        the pixels and one for the frames, which is overwritten.
    """
    num_channel, num_line, num_pixel, num_frame = result.shape
    num_source = values.shape[1]
    num_x = num_pixel // num_y
    num_i, num_j = kernel.shape[2:]
    half_i = num_i // 2
    half_j = num_j // 2

    for k in numba.prange(num_channel * num_line * num_x):
        c = k // (num_line * num_x)
        line = (k // num_x) % num_line
        x = k % num_x
        source = line if num_source > 1 else 0

        total = np.zeros((num_y, num_frame))

        for i in range(num_i):
            dx = half_i - i if transpose else i - half_i
            x_source = x - dx
            if x_source < 0 or x_source >= num_x:
                continue
            for j in range(num_j):
                share = kernel[c, line, i, j]
                if share == 0:
                    continue
                dy = half_j - j if transpose else j - half_j
                for y in range(max(0, dy), min(num_y, num_y + dy)):
                    n = x_source * num_y + y - dy
                    for f in range(num_frame):
                        total[y, f] += share * values[c, source, n, f]

        for y in range(num_y):
            for f in range(num_frame):
                result[c, line, x * num_y + y, f] = total[y, f]


@numba.njit(cache=True, parallel=True)
def _snr_squared(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    leaving: np.ndarray,
    gain: np.ndarray,
    gain_variance: np.ndarray,
    variance_read: np.ndarray,
    where: np.ndarray,
    kernel: np.ndarray,
    num_y: int,
    result: np.ndarray,
) -> None:
    """
    Add, to the square of the signal-to-noise ratio of every pixel of the
    scene, what each channel measures of that pixel alone.

    A row of the forward matrix holds what every voxel brings to one pixel
    of the sensor from one spectral line.
    Summed over the voxels of one pixel of the scene, it is the signal which
    that pixel of the scene gives the pixel of the sensor when the rest of
    the scene is dark, and the square of that signal over the variance of
    its noise is what the pixel of the sensor adds to the ratio.
    A sensor which blurs its images measures, in each pixel, a share of the
    rows of the pixels around it, see :func:`_blur`.
    A pixel of the sensor which the instrument does not model adds nothing,
    though what the scene brings to it is still spread into the pixels
    around it.

    This is one pass over the entries of the matrix, with the channels
    shared between the threads, and every sum accumulated in double
    precision.

    Parameters
    ----------
    indptr
        Where each row of the forward matrix starts in `indices` and `data`.
        The rows are the pixels of the sensor, for each channel and each
        line.
    indices
        The voxel of each entry of the matrix, as an index into the first
        axis of `leaving`, which has the two spatial axes of a scene last.
    data
        The value of each entry of the matrix.
    leaving
        What leaves every voxel toward each channel, an array with an axis
        for the voxels of every channel and one for the frames.
    gain
        The signal for each unit of what the matrix brings to a pixel, for
        each channel and each line.
    gain_variance
        The variance of the shot noise for each unit of what the matrix
        brings to a pixel, for each channel and each line.
    variance_read
        The variance of the read noise, for each channel and each pixel.
    where
        Whether the instrument models each pixel, for each channel.
    kernel
        The blur of the sensor, as :func:`_blur` takes it: a single share of
        one for a sensor which does not blur.
    num_y
        The number of pixels along the second spatial axis of the sensor,
        which varies fastest along the pixels.
    result
        An array with an axis for the channels, one for the lines, one for
        the pixels of the scene and one for the frames, which is added to.
    """
    num_channel, num_line, num_xy, num_frame = result.shape
    num_pixel = variance_read.shape[1]
    num_x = num_pixel // num_y
    num_i, num_j = kernel.shape[2:]
    half_i = num_i // 2
    half_j = num_j // 2

    for c in numba.prange(num_channel):

        # what each pixel of the scene brings to one pixel of the sensor,
        # the pixels of the scene which bring something to it, and the pixel
        # of the sensor, of one line, which each pixel of the scene was last
        # met in
        alone = np.empty((num_xy, num_frame))
        met = np.empty(num_xy, dtype=np.int64)
        seen_last = np.full(num_xy, -1)

        for line in range(num_line):
            for n in range(num_pixel):
                if not where[c, n]:
                    continue

                seen = line * num_pixel + n
                x = n // num_y
                y = n % num_y

                # the rows of the pixels which the sensor spreads into this
                # one, each times the share which it spreads here
                num_met = 0
                for i in range(num_i):
                    x_source = x - (i - half_i)
                    if x_source < 0 or x_source >= num_x:
                        continue
                    for j in range(num_j):
                        y_source = y - (j - half_j)
                        if y_source < 0 or y_source >= num_y:
                            continue
                        share = kernel[c, line, i, j]
                        if share == 0:
                            continue

                        row = (c * num_line + line) * num_pixel
                        row = row + x_source * num_y + y_source

                        for k in range(indptr[row], indptr[row + 1]):
                            voxel = indices[k]
                            xy = voxel % num_xy
                            if seen_last[xy] != seen:
                                seen_last[xy] = seen
                                met[num_met] = xy
                                num_met += 1
                                for f in range(num_frame):
                                    alone[xy, f] = 0.0
                            weight = share * data[k]
                            for f in range(num_frame):
                                alone[xy, f] += weight * leaving[voxel, f]

                for m in range(num_met):
                    xy = met[m]
                    for f in range(num_frame):
                        brought = alone[xy, f]
                        if brought > 0:
                            signal = gain[c, line] * brought
                            variance = gain_variance[c, line] * brought
                            variance = variance + variance_read[c, n]
                            if variance > 0:
                                result[c, line, xy, f] += signal * signal / variance


@dataclasses.dataclass(eq=False)
class Operators:
    """
    An instrument as a pair of sparse matrices, one for its forward model and
    one for its backprojection, which act on plain arrays with neither named
    axes nor units.

    These reproduce the :meth:`~ctis.instruments.AbstractInstrument.image`
    and :meth:`~ctis.instruments.AbstractInstrument.backproject` methods of
    the instrument they came from, without the cost of the named arrays, and
    are what the inverters iterate on if the instrument provides them.

    The two matrices are assembled together, from the weights of the
    instrument a block at a time, with :class:`regridding.RegridderBuilder`,
    so that the weights of the whole instrument are never held at once.

    A scene is an array of shape :attr:`shape_scene` in units of
    :attr:`unit_scene`, and the images are an array of shape
    :attr:`shape_images` in units of :attr:`unit_images`.

    Both are followed by one more axis for the frames, the independent sets
    of images of one instrument which are computed together.
    The matrices are applied along that axis in a single pass, in which each
    frame gets the result it would have alone, bit for bit.
    The frames come last because that is how the matrices store them, so
    that no array is rearranged on its way in or out.

    If the scene has several spectral lines, :attr:`shape_line`, the matrix
    of the forward model keeps what each line brings to a pixel apart, so
    that each line can have a gain and a variance-to-mean ratio of its own,
    which are applied as the lines are summed into the images.
    A line is an ion of the scene, or one of the lines which an ion emits,
    see :attr:`index_line`: a scene has a voxel for each ion, and the
    matrices for each line.

    If the instrument does not model every pixel of its sensor, see
    :attr:`where`, the images of the others are zero, with no noise, and the
    backprojection takes nothing from them, as the matrices would give if
    their entries for those pixels were removed.
    The matrices keep those entries, so that the pixels can change without
    assembling them again.

    If the sensor blurs its images, as one whose charge diffuses into the
    pixels around the one which a photon is absorbed in does, see
    :attr:`kernel`, the blur is applied beside the matrices, and not in
    them: what :attr:`forward` brings to the pixels from each line is
    blurred before the lines are summed into the images, and the
    backprojection starts with the transpose of the blur.
    Folding the blur into the matrices would multiply their entries by
    about the number of pixels of the kernel.

    The matrices, the factors around them and the arrays they act on are all
    in one precision, :attr:`dtype`.
    """

    forward: regridding.Regridder
    """
    The matrix which takes the photons leaving every voxel of the scene
    toward each channel to the photons landing in every pixel of that
    channel, summed over wavelength, for each spectral line.
    """

    backward: regridding.Regridder
    """
    The matrix which spreads the signal in every pixel of every channel
    over the voxels which could have contributed to it, for each channel.

    It is the transpose of :attr:`forward`, normalized to conserve flux, as
    :meth:`regridding.Regridder.transpose_conservative` computes it from the
    vertices of the cells of the scene where each channel puts them on the
    sensor at each wavelength, from those of the pixels of the sensor, and
    from the weight :attr:`forward` gives each voxel beyond the fraction of
    it which lands in each pixel, such as the effective area of the
    instrument there, which it inverts.
    """

    scale: np.ndarray
    """
    The photons leaving each voxel of each line toward each channel for every
    unit of the scene of its ion there, before the :attr:`ratio` of the line,
    which broadcasts against the channels, the voxels of the lines and the
    frames: what :attr:`forward` takes.
    """

    scale_backproject: np.ndarray
    """
    The factor, for each channel and each voxel of each line, between the
    backprojection of that line alone and the backprojection of the
    instrument in units of :attr:`unit_scene`, as if the line were the whole
    of its ion, which broadcasts against the channels, the voxels of the
    lines and the frames.

    That of each voxel of the scene, which :meth:`backproject` is divided
    by, is :attr:`scale_backproject_scene`.
    """

    gain: np.ndarray
    """
    The signal measured for each unit of what :attr:`forward` brings to a
    pixel, for each channel and each spectral line: an array with the axes
    of the channels, followed by that of the lines if the scene has several,
    each of length one if the gain does not vary along it.
    """

    vmr: np.ndarray
    """
    The variance of the shot noise of a pixel for each unit of its signal,
    the variance-to-mean ratio, in units of :attr:`unit_images`, for each
    channel and each spectral line: an array like :attr:`gain`.
    """

    variance_read: np.ndarray
    """
    The variance of the read noise, in units of :attr:`unit_images` squared:
    an array with the axes of the images, each of length one if the read
    noise does not vary along it.
    """

    shape_channel: dict[str, int]
    """The axes of the channels of the instrument and their lengths."""

    shape_scene: dict[str, int]
    """
    The axes of a scene and their lengths: the axis of the ions, if the
    scene has several, followed by the wavelength axis and the two spatial
    axes.
    """

    shape_sensor: dict[str, int]
    """The two spatial axes of an image and their lengths."""

    unit_scene: u.UnitBase
    """The unit of a scene."""

    unit_images: u.UnitBase
    """The unit of the images."""

    shape_line: dict[str, int] = dataclasses.field(default_factory=dict)
    """
    The axis of the spectral lines of the matrices and its length, which is
    that of the ions of a scene if each ion is one line, or an empty
    dictionary if the scene is one band of wavelengths.
    """

    energy: None | np.ndarray = None
    """
    The energy of one photon of each voxel, in units of :attr:`unit_energy`,
    for an instrument which takes a scene in units of energy as well as in
    :attr:`unit_scene`, which is then in photons.

    A scene in units of energy is divided by it before it is given to these
    operators, and a scene they give back is multiplied by it.

    It is :obj:`None` if a scene in units of energy cannot be given to
    these operators that way: if the instrument takes a scene in
    :attr:`unit_scene` alone, or divides one in units of energy by
    something else.
    Such a scene is left to the methods of the instrument.

    It broadcasts against the scene and the frames: it has the axes of the
    scene, each of length one if the energy does not vary along it, followed
    by one for the frames.
    """

    where: None | np.ndarray = None
    """
    The pixels of the sensor which the instrument models, as booleans which
    are true for each of them, or :obj:`None` for every pixel: an array with
    the axes of the images, each of length one if it does not vary along it.

    The images of every other pixel are zero, and so is the variance of
    their noise, and :meth:`backproject` takes nothing from them, whatever
    they hold.
    """

    index_line: None | np.ndarray = None
    """
    The ion of the scene which emits each spectral line of :attr:`forward`,
    as its index along the axis of the ions, or :obj:`None` if each ion is
    one line.

    The matrices keep the lines apart, as the voxels of :attr:`forward`
    and of :attr:`backward`, so that each line can have a gain and a
    variance-to-mean ratio of its own, while a scene has a voxel for each
    ion: what leaves the voxels of a line is the scene of its ion, and the
    backprojection of an ion blends those of its lines, see
    :attr:`blend`.
    """

    ratio: None | np.ndarray = None
    """
    The photons which each spectral line emits for each photon of the scene
    of its ion, or :obj:`None` for one, as an array with an element for
    each line.

    :attr:`scale` does not include it: it is applied on top, so that the
    factors around the matrices can be computed again without it.
    """

    blend: None | np.ndarray = None
    r"""
    The weight of each spectral line in the backprojection of its ion, or
    :obj:`None` for one, as an array with an element for each line.

    It is the share of the photons of the ion which the line brings to the
    sensors, :math:`\alpha_l = r_l \Phi_l / \sum_m r_m \Phi_m`, summed over
    the lines :math:`m` of the ion, where :math:`r_l` is the :attr:`ratio`
    of the line and :math:`\Phi_l` the sum of the entries of :attr:`forward`
    for the line before any factor is applied: every channel, wavelength,
    voxel and pixel.
    The backprojection of the ion is the sum of those of its lines, each
    times its weight, before the factors which turn the signal of a pixel
    into photons are applied.
    """

    kernel: None | np.ndarray = None
    """
    The blur of the sensor: the share of what :attr:`forward` brings to a
    pixel which is measured in the pixel at each offset from it, for each
    channel and each spectral line, or :obj:`None` if the sensor does not
    blur its images.

    It is an array with the axes of the channels, followed by that of the
    lines if the scene has several, each of length one if the blur does not
    vary along it, and then one axis for the offsets along each of the two
    spatial axes of the sensor, which are of odd length, with no offset in
    the middle.
    The shares of a pixel sum to one: the signal for each unit of what
    :attr:`forward` brings to a pixel is :attr:`gain`, which the blur
    spreads without changing its total.

    The images are what :attr:`forward` brings to every pixel from each
    line, blurred, and the variance of their shot noise is blurred the same
    way, so the noise of a pixel is that of the signal measured there.
    :meth:`backproject` starts with the transpose of the blur.
    What is spread past the edge of the sensor is lost, and nothing comes in
    from beyond it.

    The pixels which the instrument does not model, :attr:`where`, are left
    out after the blur, and before its transpose: they have no signal of
    their own, but what the scene brings to them is still spread into the
    pixels around them, as it is on the sensor.
    """

    unit_energy: ClassVar[u.UnitBase] = u.erg / u.photon
    """The unit of :attr:`energy`."""

    _scale: np.ndarray = dataclasses.field(init=False, repr=False)
    """
    :attr:`scale` as :meth:`image` applies it: a view with one axis for the
    channels, one for the lines and the wavelengths, and two for the
    positions.
    """

    _gain: np.ndarray = dataclasses.field(init=False, repr=False)
    """:attr:`gain` for each channel and each line, as the compiled code takes it."""

    _gain_variance: np.ndarray = dataclasses.field(init=False, repr=False)
    """
    The variance of the shot noise for each unit of what :attr:`forward`
    brings to a pixel, :attr:`gain` times :attr:`vmr`, for each channel and
    each line.
    """

    _variance_read: np.ndarray = dataclasses.field(init=False, repr=False)
    """
    :attr:`variance_read` for each channel and each pixel, which is zero in
    every pixel that the instrument does not model.
    """

    _where: np.ndarray = dataclasses.field(init=False, repr=False)
    """
    :attr:`where` for each channel and each pixel, which is true for every
    pixel if :attr:`where` is :obj:`None`: a writable copy of its own, as the
    compiled code takes it.
    """

    _rows: np.ndarray = dataclasses.field(init=False, repr=False)
    """
    For each line and each wavelength of the voxels of :attr:`forward`, in
    order, the index of the ion and the wavelength of the voxel of a scene
    which it comes from, with the ions and the wavelengths merged into one
    axis, as the compiled code takes it.
    """

    _scale_backproject_scene: np.ndarray = dataclasses.field(init=False, repr=False)
    """:attr:`scale_backproject_scene`, computed once."""

    _kernel: None | np.ndarray = dataclasses.field(init=False, repr=False)
    """
    :attr:`kernel` for each channel and each line, in double precision, as
    the compiled code takes it, or :obj:`None` if the sensor does not blur
    its images.
    """

    def __post_init__(self) -> None:

        num_axis_channel = len(self.shape_channel)
        shape_channel = self.forward.shape_input[:num_axis_channel]
        shape_spectral = self.forward.shape_input[num_axis_channel:~1]
        shape_xy = self.forward.shape_input[~1:]
        num_wavelength = shape_spectral[~0]

        self._check_lines()

        # the channels are merged into one axis, and the lines and the
        # wavelengths into another, before the factor is broadcast along
        # the positions, so that merging them copies as little as it can
        scale = self.scale[..., 0]
        shape_factor = scale.shape[~1:]
        scale = np.broadcast_to(scale, shape_channel + shape_spectral + shape_factor)
        scale = scale.reshape(
            (math.prod(shape_channel), math.prod(shape_spectral)) + shape_factor
        )

        # the photons which each line emits for each photon of its ion
        if self.ratio is not None:
            ratio = np.repeat(np.asarray(self.ratio, dtype=scale.dtype), num_wavelength)
            scale = scale * ratio.reshape((1, -1) + (1,) * len(shape_factor))

        self._scale = np.broadcast_to(scale, scale.shape[:2] + shape_xy)

        # the voxel of the scene which each voxel of a line comes from
        rows = np.arange(math.prod(shape_spectral))
        if self.index_line is not None:
            line, wavelength = np.divmod(rows, num_wavelength)
            rows = np.asarray(self.index_line)[line] * num_wavelength + wavelength
        self._rows = np.ascontiguousarray(rows, dtype=np.int64)

        self._scale_backproject_scene = self._scale_backproject_ions(
            shape_channel=shape_channel,
            shape_spectral=shape_spectral,
        )

        # the factors of each line, and the read noise of each pixel, as
        # the arrays which the compiled code takes
        shape_lines = shape_channel + shape_spectral[:~0]
        gain = np.broadcast_to(self.gain, shape_lines)
        gain = gain.reshape(self.num_channel, self.num_line)
        vmr = np.broadcast_to(self.vmr, shape_lines)
        vmr = vmr.reshape(self.num_channel, self.num_line)

        self._gain = np.ascontiguousarray(gain, dtype=np.float64)
        self._gain_variance = np.ascontiguousarray(gain * vmr, dtype=np.float64)

        dims_images = tuple(self.shape_images.values())

        variance_read = np.broadcast_to(self.variance_read, dims_images)
        variance_read = np.ascontiguousarray(variance_read, dtype=np.float64)
        variance_read = variance_read.reshape(self.num_channel, -1)

        # a copy, which is writable whether it is broadcast or not, so that
        # the compiled code is compiled for one kind of array of pixels
        where = True if self.where is None else self.where
        where = np.array(np.broadcast_to(where, dims_images), dtype=bool, order="C")
        where = where.reshape(self.num_channel, -1)

        # a pixel which the instrument does not model has no noise either
        if self.where is not None:
            variance_read = np.where(where, variance_read, 0.0)

        self._variance_read = variance_read
        self._where = where

        # the blur of each line, as the array which the compiled code takes
        kernel = self.kernel
        if kernel is not None:
            shape_offsets = np.shape(kernel)[~1:]
            if len(shape_offsets) != 2 or any(n % 2 != 1 for n in shape_offsets):
                raise ValueError(
                    f"`kernel` should end with an axis of odd length for the "
                    f"offsets along each of the two spatial axes of the "
                    f"sensor, but its shape is {np.shape(kernel)}."
                )
            kernel = np.broadcast_to(kernel, shape_lines + shape_offsets)
            kernel = kernel.reshape((self.num_channel, self.num_line) + shape_offsets)
            kernel = np.ascontiguousarray(kernel, dtype=np.float64)
        self._kernel = kernel

    def _check_lines(self) -> None:
        """
        Raise an error if :attr:`index_line`, :attr:`ratio` or :attr:`blend`
        does not have an element for each line, or if a line is given an ion
        which a scene does not have.
        """
        num_line = self.num_line
        num_ion = self.num_ion
        for name in ("index_line", "ratio", "blend"):
            value = getattr(self, name)
            if value is not None and np.shape(value) != (num_line,):
                raise ValueError(
                    f"`{name}` should have an element for each of the {num_line} "
                    f"lines, but its shape is {np.shape(value)}."
                )
        index = self.index_line
        if index is None:
            if num_line != num_ion:
                raise ValueError(
                    f"Without `index_line`, each ion is one line, but the scene "
                    f"has {num_ion} ions and the matrices {num_line} lines."
                )
        elif np.any((index < 0) | (index >= num_ion)):
            raise ValueError(
                f"`index_line` gives each line one of the {num_ion} ions of a "
                f"scene, but it is {index}."
            )

    def _scale_backproject_ions(
        self,
        shape_channel: tuple[int, ...],
        shape_spectral: tuple[int, ...],
    ) -> np.ndarray:
        r"""
        :attr:`scale_backproject_scene`, from :attr:`scale_backproject`.

        If each ion is one line, the two are the same.
        Otherwise the backprojection of an ion is
        :math:`\sum_l \alpha_l B_l`, the sum of those of its lines, each
        times its weight in :attr:`blend`, before the factor :math:`s_l` of
        each line, :attr:`scale_backproject`, turns it into the scene.
        A scene of :math:`P` photons in a voxel gives a line about
        :math:`r_l P / s_l` there, which :math:`r_l` is the :attr:`ratio` of
        the line, so the factor of the voxel of the ion is
        :math:`1 / \sum_l \alpha_l r_l / s_l`, which gives the scene back.

        Parameters
        ----------
        shape_channel
            The lengths of the axes of the channels of :attr:`forward`.
        shape_spectral
            The lengths of the axes of the lines, if there are several, and of
            the wavelengths of :attr:`forward`.
        """
        if self.index_line is None:
            return self.scale_backproject

        num_line = shape_spectral[0]
        num_ion = self.num_ion

        factor = self.scale_backproject[..., 0]
        shape_factor = factor.shape[~1:]
        factor = np.broadcast_to(factor, shape_channel + shape_spectral + shape_factor)
        factor = factor.reshape((math.prod(shape_channel),) + factor.shape[~3:])

        ratio = np.ones(num_line) if self.ratio is None else self.ratio
        blend = np.ones(num_line) if self.blend is None else self.blend
        weight = np.asarray(blend * ratio, dtype=np.float64)
        weight = weight.reshape((1, -1) + (1,) * (factor.ndim - 2))

        # summed over the lines of each ion
        terms = weight / factor
        sums = np.zeros((factor.shape[0], num_ion) + factor.shape[2:])
        np.add.at(sums, (slice(None), np.asarray(self.index_line)), terms)

        result = (1 / sums).astype(self.scale_backproject.dtype)
        result = result.reshape(shape_channel + (num_ion,) + factor.shape[2:])

        return result[..., np.newaxis]

    @property
    def scale_backproject_scene(self) -> np.ndarray:
        """
        The factor, for each channel and each voxel of the scene, between what
        :meth:`backproject` returns and the backprojection of the instrument
        in units of :attr:`unit_scene`, which broadcasts against the
        channels, the scene and the frames.

        It is :attr:`scale_backproject` if each ion is one line.
        """
        return self._scale_backproject_scene

    @property
    def num_ion(self) -> int:
        """The number of ions of a scene, one if it is one band."""
        return math.prod(list(self.shape_scene.values())[:~2])

    @property
    def where_pixel(self) -> np.ndarray:
        """
        Whether the instrument models each pixel, for each channel: an array
        of booleans with an axis for the channels and one for the pixels,
        which is true for every pixel if :attr:`where` is :obj:`None`, as the
        compiled code takes it.
        """
        return self._where

    @property
    def shape_images(self) -> dict[str, int]:
        """
        The axes of the images and their lengths: the axes of the channels,
        followed by the two spatial axes.
        """
        return self.shape_channel | self.shape_sensor

    @property
    def num_channel(self) -> int:
        """The total number of channels."""
        return math.prod(self.shape_channel.values())

    @property
    def num_line(self) -> int:
        """The number of spectral lines of a scene, one if it is one band."""
        return math.prod(self.shape_line.values())

    @property
    def dtype(self) -> np.dtype:
        """
        The precision of the matrices, which the arrays they act on are
        expected in, and their results are given in.
        """
        return np.dtype(self.forward.data.dtype)

    def _leaving(
        self,
        scene: np.ndarray,
        buffer: None | np.ndarray = None,
    ) -> np.ndarray:
        """
        What leaves every voxel toward each channel, for the scene of each
        frame: an array of the shape that :attr:`forward` takes, followed by
        an axis for the frames.

        Parameters
        ----------
        scene
            The scenes, of shape :attr:`shape_scene` followed by an axis for
            the frames.
        buffer
            An array to overwrite with the result, see :meth:`photons`.
            If :obj:`None`, a new array is allocated.
        """
        shape_scene = tuple(self.shape_scene.values())
        if scene.shape[:~0] != shape_scene:
            raise ValueError(
                f"the scenes should have a shape of {shape_scene} followed by "
                f"an axis for the frames, but their shape is {scene.shape}"
            )

        num_frame = scene.shape[~0]

        # the photons which leave every voxel, written straight into an
        # array of the shape the matrix takes, which can have a scene for
        # each channel, rather than broadcast to it by the matrix afterward
        shape = self.forward.shape_input + (num_frame,)
        if buffer is None:
            buffer = np.empty(shape, dtype=self.dtype)
        elif (
            buffer.shape != shape
            or buffer.dtype != self.dtype
            or not buffer.flags.c_contiguous
        ):
            raise ValueError(
                f"the buffer should be a contiguous array of shape {shape} "
                f"and type {self.dtype}, but it is one of shape {buffer.shape} "
                f"and type {buffer.dtype}"
            )
        _multiply(
            scene=scene.reshape((-1,) + scene.shape[~2:]),
            scale=self._scale,
            rows=self._rows,
            result=buffer.reshape(self._scale.shape + (num_frame,)),
        )

        return buffer

    def _products(
        self,
        scene: np.ndarray,
        buffer: None | np.ndarray = None,
    ) -> np.ndarray:
        """
        What :attr:`forward` brings to every pixel from each spectral line,
        summed over wavelength, for the scene of each frame, blurred as the
        sensor blurs it, see :attr:`kernel`, which is zero in every pixel
        that the instrument does not model.

        The result is a new array with an axis for the channels, one for the
        lines, one for the pixels and one for the frames, which the caller is
        free to overwrite, and which is negative wherever the scene makes it
        so.

        Parameters
        ----------
        scene
            The scenes, of shape :attr:`shape_scene` followed by an axis for
            the frames.
        buffer
            An array to overwrite with the photons leaving every voxel, see
            :meth:`photons`.
        """
        leaving = self._leaving(scene, buffer=buffer)

        result = self._apply(self.forward, leaving)

        result = result.reshape(self.num_channel, self.num_line, -1, scene.shape[~0])

        # the sensor spreads what each line brings to a pixel over the pixels
        # around it, those which the instrument does not model included
        if self._kernel is not None:
            result = self._blurred(result, transpose=False)

        # whatever the scene, not a number included
        if self.where is not None:
            where = self._where[:, np.newaxis, :, np.newaxis]
            np.copyto(result, 0, where=~where)

        return result

    def _blurred(self, values: np.ndarray, transpose: bool) -> np.ndarray:
        """
        What every pixel holds, blurred as the sensor blurs it, see
        :attr:`kernel`, or the transpose of that blur: a new array with an
        axis for the channels, one for the lines, one for the pixels and one
        for the frames.

        Parameters
        ----------
        values
            What every pixel holds, an array with an axis for the channels,
            one for the lines, one for the pixels and one for the frames.
            It can have a single line, which is then blurred with the kernel
            of every line.
        transpose
            Whether to apply the transpose of the blur.
        """
        num_pixel, num_frame = values.shape[~1:]
        shape = (self.num_channel, self.num_line, num_pixel, num_frame)
        result = np.empty(shape, dtype=self.dtype)

        _blur(
            values=values,
            kernel=self._kernel,
            num_y=tuple(self.shape_sensor.values())[~0],
            transpose=transpose,
            result=result,
        )

        return result

    def photons(
        self,
        scene: np.ndarray,
        buffer: None | np.ndarray = None,
    ) -> np.ndarray:
        """
        The photons expected in every pixel of the images of the scene of
        each frame, from each spectral line, summed over wavelength, without
        noise, which are zero in every pixel that the instrument does not
        model.
        A sensor which blurs its images has blurred them, see
        :attr:`kernel`.

        The photons of a line are summed over wavelength before those of a
        pixel are kept from being negative, so that the forward model is
        linear up to the point where the photons are counted.

        The result is a new array with the axes of the channels, that of the
        lines if the scene has several, the two spatial axes of the images
        and an axis for the frames, which the caller is free to overwrite.

        Parameters
        ----------
        scene
            The scenes, of shape :attr:`shape_scene` followed by an axis for
            the frames.
        buffer
            An array to overwrite with the photons leaving every voxel
            toward each channel: a contiguous array of the shape that
            :attr:`forward` takes followed by an axis for the frames, in the
            precision of the matrices.
            An iteration gives every call the same one, which is faster than
            allocating it again.
            If :obj:`None`, a new array is allocated.
        """
        photons = self._products(scene, buffer=buffer)
        np.maximum(photons, 0, out=photons)

        shape = self.shape_channel | self.shape_line | self.shape_sensor

        return photons.reshape(tuple(shape.values()) + photons.shape[~0:])

    def image(
        self,
        scene: np.ndarray,
        buffer: None | np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The images expected of the scene of each frame, without noise, and
        the variance of their noise.

        The signal of a pixel is summed over wavelength, and over the
        spectral lines of the scene, before it is kept from being negative,
        and so is the variance of its shot noise.
        Both are zero in every pixel which the instrument does not model,
        see :attr:`where`.

        Parameters
        ----------
        scene
            The scenes, of shape :attr:`shape_scene` followed by an axis for
            the frames.
        buffer
            An array to overwrite with the photons leaving every voxel, see
            :meth:`photons`.
        """
        photons = self._products(scene, buffer=buffer)

        shape = (photons.shape[0],) + photons.shape[2:]
        images = np.empty(shape, dtype=self.dtype)
        variance = np.empty(shape, dtype=self.dtype)

        _combine(
            photons=photons,
            gain=self._gain,
            gain_variance=self._gain_variance,
            variance_read=self._variance_read,
            images=images,
            variance=variance,
        )

        shape_images = tuple(self.shape_images.values()) + photons.shape[~0:]

        return images.reshape(shape_images), variance.reshape(shape_images)

    def snr(self, scene: np.ndarray) -> np.ndarray:
        """
        The signal-to-noise ratio of every pixel of the scene of each frame,
        as if that pixel were alone in the scene, for each ion.

        It is that of the images which the pixel would give if the rest of
        the scene were dark: the square of the signal of every pixel of the
        sensor over the variance of its noise, summed over the pixels of
        every channel which the light of that pixel of the scene lands on,
        and which the instrument models.
        The lines of an ion which emits several are summed as if each landed
        on pixels of its own, as lines far enough apart to be told from one
        another do.
        The images are those of a sensor which blurs them, if it does, see
        :attr:`kernel`.

        The result is a new array with the axis of the ions, if the scene
        has several, the two spatial axes of a scene and an axis for the
        frames.
        It is not a number for an ion of a pixel which has a voxel that is
        not one.

        Parameters
        ----------
        scene
            The scenes, of shape :attr:`shape_scene` followed by an axis for
            the frames, none of which is negative.
        """
        leaving = self._leaving(scene)

        num_frame = scene.shape[~0]
        shape_xy = self.forward.shape_input[~1:]

        shape = (self.num_channel, self.num_line, math.prod(shape_xy), num_frame)
        result = np.zeros(shape)

        # a sensor which does not blur measures all of a pixel where it lands
        kernel = self._kernel
        if kernel is None:
            kernel = np.ones((self.num_channel, self.num_line, 1, 1))

        _snr_squared(
            indptr=self.forward.indptr,
            indices=self.forward.indices,
            data=self.forward.data,
            leaving=leaving.reshape(-1, num_frame),
            gain=self._gain,
            gain_variance=self._gain_variance,
            variance_read=self._variance_read,
            where=self._where,
            kernel=kernel,
            num_y=tuple(self.shape_sensor.values())[~0],
            result=result,
        )

        result = result.sum(0)

        # the lines of each ion
        if self.index_line is not None:
            squared = np.zeros((self.num_ion,) + result.shape[1:])
            np.add.at(squared, np.asarray(self.index_line), result)
            result = squared

        result = np.sqrt(result)

        shape_ion = tuple(self.shape_scene.values())[:~2]
        result = result.reshape(shape_ion + shape_xy + (num_frame,))

        # the pass above skips what is not a number, which would leave a
        # pixel with such a voxel the ratio of its other voxels
        axis_wavelength = len(shape_ion)
        result[np.isnan(scene).any(axis_wavelength)] = np.nan

        return result

    def backproject(self, images: np.ndarray) -> np.ndarray:
        """
        Spread the images of each frame evenly over the voxels which could
        have contributed to them, giving a scene for each channel.

        If the scene has several spectral lines, the images are spread over
        the voxels of every line, since any of the lines could have
        contributed to them.

        The result is the backprojection of the instrument divided, for each
        channel and each voxel, by :attr:`scale_backproject`.
        The ratio of two backprojections, which is all that an algorithm such
        as MART needs, is the same either way.

        The pixels which the instrument does not model are taken to hold
        nothing, whatever they hold, not a number included.

        If the sensor blurs its images, see :attr:`kernel`, the images of
        each line are first spread back with the transpose of its blur,
        over the pixels which the signal of each pixel could have been
        absorbed in.

        Parameters
        ----------
        images
            The images, of shape :attr:`shape_images` followed by an axis for
            the frames.
        """
        shape_input = self.backward.shape_input
        num_axis_channel = len(self.shape_channel)
        num_frame = images.shape[~0]

        # images of another size cannot be given the shape the matrix takes,
        # so they raise an error here
        shape = shape_input[:num_axis_channel]
        shape = shape + (1,) * (len(shape_input) - num_axis_channel - 2)
        shape = shape + shape_input[~1:]
        images = images.reshape(shape + (num_frame,))

        # a new array, so that the images of the caller are left as they are
        if self.where is not None:
            images = np.where(self._where.reshape(shape + (1,)), images, 0)

        if self._kernel is not None:
            # the images of each line, spread back with the transpose of
            # its blur
            images = images.reshape(self.num_channel, 1, -1, num_frame)
            images = self._blurred(images, transpose=True)
            images = images.reshape(shape_input + (num_frame,))
        elif shape != shape_input:
            # the same images for every line
            images = np.broadcast_to(images, shape_input + (num_frame,))
            images = np.ascontiguousarray(images)

        result = self._apply(self.backward, images)

        if self.index_line is None:
            return result

        # the backprojection of each ion, the sum of those of its lines, each
        # times its weight
        shape_channel = result.shape[:num_axis_channel]
        shape_voxel = result.shape[num_axis_channel + 1 :]
        result = result.reshape((math.prod(shape_channel), self.num_line) + shape_voxel)

        blend = np.ones(self.num_line) if self.blend is None else self.blend
        blend = np.asarray(blend, dtype=result.dtype)

        combined = np.zeros(
            (result.shape[0], self.num_ion) + shape_voxel,
            dtype=result.dtype,
        )
        for line, ion in enumerate(self.index_line):
            combined[:, ion] += blend[line] * result[:, line]

        return combined.reshape(shape_channel + (self.num_ion,) + shape_voxel)

    @staticmethod
    def _apply(matrix: regridding.Regridder, values: np.ndarray) -> np.ndarray:
        """
        Apply a matrix to values with the frames along their last axis, and
        return the result with the frames along its last axis.

        The matrix takes the frames along a leading axis, and stores them
        along the last, so a view of the values goes in, and a view of the
        result comes out, without either being copied.

        Parameters
        ----------
        matrix
            The matrix to apply.
        values
            The values, of the shape the matrix takes followed by an axis
            for the frames.
        """
        result = matrix(np.moveaxis(values, ~0, 0))
        return np.moveaxis(result, 0, ~0)
