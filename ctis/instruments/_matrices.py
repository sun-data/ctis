"""
A linear instrument as a pair of sparse matrices, which can be saved to a
file that codes other than :mod:`ctis` can read.
"""

from typing import Any, ClassVar
import os
import json
import math
import uuid
import dataclasses
import importlib.metadata
import numpy as np
import scipy.sparse
import h5py
import astropy.units as u
import named_arrays as na
from ._operators import Operators

__all__ = [
    "InstrumentMatrices",
    "blur_backward",
    "blur_forward",
    "fold_backward",
    "fold_forward",
    "package_version",
    "transposed",
]


def package_version(package: str) -> str:
    """
    The version of an installed package, as its metadata gives it, for the
    record of what computed a set of matrices.

    The version of a package installed in editable mode is that of the code
    when it was installed, which can have changed since, so it is followed
    by ``", editable"``.
    A package which is not installed, such as one imported from a directory
    on the path, has the version ``"not installed"``.

    Parameters
    ----------
    package
        The name of the package, as it is installed, such as
        ``"named-arrays"``.
    """
    try:
        distribution = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"

    result = distribution.version

    # an editable install says so in the record of where it came from
    direct_url = distribution.read_text("direct_url.json")
    if direct_url is not None:
        dir_info = json.loads(direct_url).get("dir_info", dict())
        if dir_info.get("editable", False):
            result = f"{result}, editable"

    return result


def _gather(
    a: np.ndarray,
    shape: tuple[int, ...],
    index: np.ndarray,
) -> np.ndarray:
    """
    The elements of an array, broadcast to a shape, at flat indices into
    that shape, without the broadcast array being made.

    Parameters
    ----------
    a
        The array, which broadcasts against `shape`.
    shape
        The shape that the indices are flat indices into.
    index
        The flat indices, in row-major order.
    """
    return np.broadcast_to(a, shape)[np.unravel_index(index, shape)]


def _rows(indptr: np.ndarray) -> np.ndarray:
    """
    The row of every entry of a matrix in compressed sparse row form.

    Parameters
    ----------
    indptr
        Where each row of the matrix starts among its entries.
    """
    counts = np.diff(indptr)
    return np.repeat(np.arange(counts.size), counts)


def _pixel(
    index: np.ndarray,
    num_line: int,
    num_pixel: int,
) -> np.ndarray:
    """
    The pixel of each channel which flat indices into the images of each
    line of the operators of an instrument point to, as flat indices into
    the images of the channels.

    Parameters
    ----------
    index
        Flat indices into an array with an axis for the channels, one for
        the lines and one for the pixels.
    num_line
        The number of lines.
    num_pixel
        The number of pixels of each channel.
    """
    return (index // (num_line * num_pixel)) * num_pixel + index % num_pixel


def _reordered(
    index: np.ndarray,
    shape: dict[str, int],
    axes: tuple[str, ...],
) -> np.ndarray:
    """
    Flat indices into an array, as flat indices into the same array with its
    axes in another order, both in row-major order.

    Parameters
    ----------
    index
        Flat indices into an array with the axes of `shape`, in order.
    shape
        The axes of the array and their lengths.
    axes
        The same axes, in the order of the array that the result indexes.
    """
    if tuple(shape) == axes:
        return index

    coordinates = np.unravel_index(index, tuple(shape.values()))
    coordinates = dict(zip(shape, coordinates))

    return np.ravel_multi_index(
        tuple(coordinates[ax] for ax in axes),
        tuple(shape[ax] for ax in axes),
    )


def transposed(
    a: np.ndarray,
    shape: dict[str, int],
    axes: tuple[str, ...],
) -> np.ndarray:
    """
    A copy of an array with its axes in another order.

    Parameters
    ----------
    a
        The array, with an axis for each of the axes of `shape`, in order,
        of the length given there or of length one.
    shape
        The axes of the array and their lengths.
    axes
        The same axes, in the order of the result.
    """
    order = tuple(shape)
    return np.transpose(a, [order.index(ax) for ax in axes]).copy()


def _spread(
    kernel: np.ndarray,
    shape_sensor: tuple[int, int],
    pixels: np.ndarray,
    dtype: np.dtype,
) -> scipy.sparse.csr_array:
    """
    The blur of a sensor as a matrix, which takes what each of some pixels
    holds to what every pixel measures of it.

    Its columns are the pixels of the sensor which hold something, and its
    rows are the pixels which measure it: an entry is the share of what the
    pixel of its column holds which is measured in the pixel of its row.
    What is spread past the edge of the sensor has no entry.

    Parameters
    ----------
    kernel
        The share of what a pixel holds which goes to the pixel at each
        offset from it, an array with one axis for the offsets along each
        spatial axis of the sensor, each of odd length, with no offset in
        the middle.
    shape_sensor
        The number of pixels along each spatial axis of the sensor, the last
        of which varies fastest along the pixels.
    pixels
        The pixels which hold something, as flat indices into the sensor.
        The others have empty columns.
    dtype
        The precision of the entries.
    """
    num_x, num_y = shape_sensor
    num_pixel = num_x * num_y

    i, j = np.indices(kernel.shape)
    dx = (i - kernel.shape[0] // 2).reshape(-1)
    dy = (j - kernel.shape[1] // 2).reshape(-1)
    share = kernel.reshape(-1)

    # the pixel at each offset from each of the pixels, if the sensor has one
    x, y = np.divmod(pixels[:, np.newaxis], num_y)
    x = x + dx
    y = y + dy
    kept = (0 <= x) & (x < num_x) & (0 <= y) & (y < num_y) & (share != 0)

    rows = (x * num_y + y)[kept]
    columns = np.broadcast_to(pixels[:, np.newaxis], kept.shape)[kept]
    data = np.broadcast_to(share, kept.shape)[kept].astype(dtype)

    return scipy.sparse.csr_array(
        (data, (rows, columns)),
        shape=(num_pixel, num_pixel),
    )


def _kernels(operators: Operators) -> np.ndarray:
    """
    The blur of the sensor of an instrument for each channel and each
    spectral line: its :attr:`~ctis.instruments._operators.Operators.kernel`
    with one axis for the channels, one for the lines and one for the
    offsets along each spatial axis of the sensor.

    Parameters
    ----------
    operators
        The operators of the instrument, whose sensor blurs its images.
    """
    kernel = operators.kernel
    shape_offsets = kernel.shape[~1:]
    dims_channel = tuple(operators.shape_channel.values())
    dims_line = tuple(operators.shape_line.values())
    kernel = np.broadcast_to(kernel, dims_channel + dims_line + shape_offsets)
    return kernel.reshape((operators.num_channel, operators.num_line) + shape_offsets)


def blur_forward(operators: Operators) -> scipy.sparse.csr_array:
    """
    The matrix of the forward model of the operators of an instrument whose
    sensor blurs its images, with the blur folded into its entries.

    Its rows are those of the matrix of the operators, the pixels of each
    channel and each spectral line, and each is the sum of the rows of the
    pixels around it, each times the share which the sensor spreads from
    there, see :attr:`~ctis.instruments._operators.Operators.kernel`.
    A voxel therefore has an entry for every pixel which the blur spreads
    its light into, which is why this matrix has many times the entries of
    that of the operators: about as many times as the kernel has pixels,
    less where the pixels which a voxel lands on are neighbors.

    Parameters
    ----------
    operators
        The operators of the instrument, whose sensor blurs its images.
    """
    forward = operators.forward
    matrix = scipy.sparse.csr_array(
        (forward.data, forward.indices, forward.indptr),
        shape=forward.shape_matrix,
    )

    kernels = _kernels(operators)
    shape_sensor = tuple(operators.shape_sensor.values())
    num_line = operators.num_line
    num_pixel = math.prod(shape_sensor)

    # the pixels of one channel and one line at a time, which are blurred
    # with one kernel
    blocks = []
    for block in range(operators.num_channel * num_line):
        rows = matrix[block * num_pixel : (block + 1) * num_pixel]
        spread = _spread(
            kernel=kernels[block // num_line, block % num_line],
            shape_sensor=shape_sensor,
            pixels=np.flatnonzero(np.diff(rows.indptr)),
            dtype=matrix.dtype,
        )
        blocks.append(spread @ rows)

    return scipy.sparse.vstack(blocks, format="csr")


def blur_backward(operators: Operators) -> scipy.sparse.csr_array:
    """
    The matrix of the backprojection of the operators of an instrument whose
    sensor blurs its images, with the transpose of the blur folded into its
    entries.

    Its columns are those of the matrix of the operators, the pixels of each
    channel and each spectral line, and each takes from a pixel what the
    backprojection of the operators takes from it once the transpose of the
    blur has spread it back over the pixels around it, see
    :attr:`~ctis.instruments._operators.Operators.kernel`.
    It has many times the entries of the matrix of the operators, as
    :func:`blur_forward` has.

    Parameters
    ----------
    operators
        The operators of the instrument, whose sensor blurs its images.
    """
    backward = operators.backward
    matrix = scipy.sparse.csr_array(
        (backward.data, backward.indices, backward.indptr),
        shape=backward.shape_matrix,
    )

    kernels = _kernels(operators)
    shape_sensor = tuple(operators.shape_sensor.values())
    num_line = operators.num_line
    num_pixel = math.prod(shape_sensor)

    # the pixels which the backprojection takes something from
    taken = np.zeros(matrix.shape[1], dtype=bool)
    taken[matrix.indices] = True

    # the transpose of the blur of the pixels of each channel and each line,
    # which takes what a pixel holds to the pixels it could have come from
    blocks = []
    for block in range(operators.num_channel * num_line):
        spread = _spread(
            kernel=kernels[block // num_line, block % num_line],
            shape_sensor=shape_sensor,
            pixels=np.flatnonzero(taken[block * num_pixel : (block + 1) * num_pixel]),
            dtype=matrix.dtype,
        )
        blocks.append(spread.T)

    result = matrix @ scipy.sparse.block_diag(blocks, format="csr")

    return scipy.sparse.csr_array(result)


def fold_forward(
    operators: Operators,
    axes_scene: tuple[str, ...],
    axes_sensor: tuple[str, ...],
) -> scipy.sparse.csr_array:
    """
    The matrix of the forward model of an instrument, with the factors
    around it folded into its entries, which takes a scene to the signal of
    every pixel of every channel.

    The matrix of the operators takes a scene for each channel, and keeps
    what each spectral line brings to a pixel apart, so that each line can
    have a gain of its own.
    This one takes one scene, which the channels share, and sums the lines
    into the signal, each with its gain.
    If the sensor blurs its images, the blur of each line is folded into
    the entries as well, see :func:`blur_forward`, before the pixels which
    the instrument does not model are left out.
    It has no entries for the pixels which the instrument does not model.

    Parameters
    ----------
    operators
        The operators of the instrument.
    axes_scene
        The axes of the scene of the operators, in the order of the columns
        of the result.
    axes_sensor
        The axes of the sensor of the operators, in the order of the rows of
        the result, after those of the channels.
    """
    matrix = operators.forward
    if operators.kernel is not None:
        matrix = blur_forward(operators)

    dims_channel = tuple(operators.shape_channel.values())
    dims_line = tuple(operators.shape_line.values())
    dims_scene = tuple(operators.shape_scene.values())
    dims_images = tuple(operators.shape_images.values())

    num_line = operators.num_line
    num_pixel = math.prod(operators.shape_sensor.values())
    num_voxel = math.prod(dims_scene)

    # the rows of the matrix are the pixels of each channel and each line,
    # and its columns are the voxels of each channel
    rows = _rows(matrix.indptr)
    columns = matrix.indices
    pixel = _pixel(rows, num_line=num_line, num_pixel=num_pixel)

    gain = _gather(operators.gain, dims_channel + dims_line, rows // num_pixel)
    scale = _gather(operators.scale[..., 0], dims_channel + dims_scene, columns)
    data = matrix.data * gain * scale

    kept = slice(None)
    if operators.where is not None:
        kept = _gather(operators.where, dims_images, pixel)

    # the pixels and the voxels, in the order of the result
    pixel = _reordered(
        index=pixel[kept],
        shape=operators.shape_images,
        axes=tuple(operators.shape_channel) + axes_sensor,
    )
    voxel = _reordered(
        index=columns[kept] % num_voxel,
        shape=operators.shape_scene,
        axes=axes_scene,
    )

    result = scipy.sparse.coo_array(
        (data[kept], (pixel, voxel)),
        shape=(math.prod(dims_images), num_voxel),
    )
    result = result.tocsr()
    result.eliminate_zeros()

    return result


def fold_backward(
    operators: Operators,
    axes_scene: tuple[str, ...],
    axes_sensor: tuple[str, ...],
) -> scipy.sparse.csr_array:
    """
    The matrix of the backprojection of an instrument, with the factors
    around it folded into its entries, which takes the images of every
    channel to a scene for each channel.

    The matrix of the operators takes the images for each spectral line,
    which are the same for every line.
    This one takes them once.
    If the sensor blurs its images, the transpose of the blur of each line
    is folded into the entries as well, see :func:`blur_backward`, after
    the pixels which the instrument does not model are left out.
    It takes nothing from the pixels which the instrument does not model.

    Parameters
    ----------
    operators
        The operators of the instrument.
    axes_scene
        The axes of the scene of the operators, in the order of the rows of
        the result, after those of the channels.
    axes_sensor
        The axes of the sensor of the operators, in the order of the columns
        of the result, after those of the channels.
    """
    matrix = operators.backward
    if operators.kernel is not None:
        matrix = blur_backward(operators)

    dims_channel = tuple(operators.shape_channel.values())
    dims_scene = tuple(operators.shape_scene.values())
    dims_images = tuple(operators.shape_images.values())

    num_line = operators.num_line
    num_pixel = math.prod(operators.shape_sensor.values())

    # the rows of the matrix are the voxels of each channel, and its columns
    # are the pixels of each channel and each line
    rows = _rows(matrix.indptr)
    pixel = _pixel(matrix.indices, num_line=num_line, num_pixel=num_pixel)

    scale = operators.scale_backproject[..., 0]
    scale = _gather(scale, dims_channel + dims_scene, rows)
    data = matrix.data * scale

    kept = slice(None)
    if operators.where is not None:
        kept = _gather(operators.where, dims_images, pixel)

    # the voxels and the pixels, in the order of the result
    axes_channel = tuple(operators.shape_channel)
    voxel = _reordered(
        index=rows[kept],
        shape=operators.shape_channel | operators.shape_scene,
        axes=axes_channel + axes_scene,
    )
    pixel = _reordered(
        index=pixel[kept],
        shape=operators.shape_images,
        axes=axes_channel + axes_sensor,
    )

    result = scipy.sparse.coo_array(
        (data[kept], (voxel, pixel)),
        shape=(matrix.indptr.size - 1, math.prod(dims_images)),
    )
    result = result.tocsr()
    result.eliminate_zeros()

    return result


def _strings(values: Any) -> np.ndarray:
    """
    Strings as an array of the variable-length strings of HDF5.

    Parameters
    ----------
    values
        A string, or an array of them.
    """
    return np.asarray(values, dtype=object).astype(h5py.string_dtype())


def _write(
    group: h5py.Group,
    name: str,
    values: Any,
    axes: tuple[str, ...],
    unit: None | u.UnitBase = None,
) -> h5py.Dataset:
    """
    Write an array to a dataset of an HDF5 file, with the names of its axes
    and its unit as attributes of the dataset.

    Parameters
    ----------
    group
        The group to write the dataset to.
    name
        The name of the dataset.
    values
        The values of the array, without a unit.
    axes
        The names of the axes of the array.
    unit
        The unit of the array, or :obj:`None` for a dimensionless one.
    """
    values = np.asarray(values)
    if values.dtype.kind in "OSU":
        values = _strings(values)

    # an array of any size is compressed, which a scalar cannot be
    kwargs = dict()
    if values.size > 1:
        kwargs = dict(compression="gzip", shuffle=True)

    result = group.create_dataset(name, data=values, **kwargs)
    result.attrs["axes"] = _strings(axes)
    result.attrs["unit"] = "" if unit is None else unit.to_string()

    return result


def _read(dataset: h5py.Dataset) -> tuple[np.ndarray, tuple[str, ...], u.UnitBase]:
    """
    An array written by :func:`_write`, with the names of its axes and its
    unit.

    Parameters
    ----------
    dataset
        The dataset which holds the array.
    """
    if h5py.check_string_dtype(dataset.dtype) is not None:
        values = np.asarray(dataset.asstr()[()], dtype=str)
    else:
        values = dataset[()]

    axes = tuple(str(ax) for ax in dataset.attrs["axes"])
    unit = u.Unit(dataset.attrs["unit"])

    return values, axes, unit


def _aligned_named(
    a: Any,
    axes: tuple[str, ...],
    name: str,
) -> tuple[np.ndarray, None | u.UnitBase]:
    """
    The values of a named array of scalars, with every one of a given set of
    axes, in order, each of length one if the array does not vary along it,
    as the arrays of a file which :meth:`InstrumentMatrices.save` writes
    have them, and the unit of the array.

    Parameters
    ----------
    a
        The array, or anything which can be converted to one, such as a
        string.
    axes
        The axes of the result.
    name
        What the errors call the array.

    Raises
    ------
    TypeError
        If the array is not an array of scalars or of strings.
    ValueError
        If the array has an axis which is not one of `axes`.
    """
    a = na.as_named_array(a)
    if not isinstance(a, na.AbstractScalarArray):
        raise TypeError(
            f"`{name}` should be an array of scalars or strings, but it is a "
            f"`{type(a).__name__}`."
        )

    a = a.explicit

    others = tuple(ax for ax in a.axes if ax not in axes)
    if others:
        raise ValueError(
            f"`{name}` has the axes {others}, which are not among the axes "
            f"it can be saved with, {axes}."
        )

    values = a.ndarray_aligned(axes)

    unit = None
    if isinstance(values, u.Quantity):
        unit = values.unit
        values = values.value

    return np.asarray(values), unit


def _read_named(dataset: h5py.Dataset) -> na.ScalarArray:
    """
    A named array of scalars which :func:`_write` wrote, with the values,
    the axes and the unit which :func:`_aligned_named` gave.

    Parameters
    ----------
    dataset
        The dataset which holds the array.
    """
    values, axes, unit = _read(dataset)

    if values.dtype.kind != "U" and unit != u.dimensionless_unscaled:
        values = values << unit

    return na.ScalarArray(values, axes=axes)


def _write_matrix(
    group: h5py.Group,
    name: str,
    matrix: scipy.sparse.csr_array,
    axes_rows: tuple[str, ...],
    axes_columns: tuple[str, ...],
    unit: u.UnitBase,
) -> None:
    """
    Write a matrix in compressed sparse row form to a group of an HDF5
    file, as its three arrays.

    Parameters
    ----------
    group
        The group to write the matrix to.
    name
        The name of the group of the matrix.
    matrix
        The matrix.
    axes_rows
        The axes which the rows of the matrix are flattened from.
    axes_columns
        The axes which the columns of the matrix are flattened from.
    unit
        The unit of the entries of the matrix.
    """
    result = group.create_group(name)
    result.attrs["shape"] = np.array(matrix.shape, dtype=np.int64)
    result.attrs["axes_rows"] = _strings(axes_rows)
    result.attrs["axes_columns"] = _strings(axes_columns)
    result.attrs["unit"] = unit.to_string()

    kwargs = dict(compression="gzip", shuffle=True)
    result.create_dataset("indptr", data=matrix.indptr, **kwargs)
    result.create_dataset("indices", data=matrix.indices, **kwargs)
    result.create_dataset("data", data=matrix.data, **kwargs)


def _read_matrix(group: h5py.Group) -> scipy.sparse.csr_array:
    """
    A matrix written by :func:`_write_matrix`.

    Parameters
    ----------
    group
        The group which holds the matrix.
    """
    shape = tuple(int(num) for num in group.attrs["shape"])
    return scipy.sparse.csr_array(
        (group["data"][()], group["indices"][()], group["indptr"][()]),
        shape=shape,
    )


def _shape(attrs: h5py.AttributeManager, name: str) -> dict[str, int]:
    """
    The axes and the lengths along them which the attributes of an HDF5
    file give as ``axes_<name>`` and ``shape_<name>``.

    Parameters
    ----------
    attrs
        The attributes.
    name
        What the attributes are named after.
    """
    axes = attrs[f"axes_{name}"]
    shape = attrs[f"shape_{name}"]
    return {str(ax): int(num) for ax, num in zip(axes, shape)}


@dataclasses.dataclass(eq=False)
class InstrumentMatrices:
    r"""
    A linear instrument as a pair of sparse matrices, one for its forward
    model and one for its backprojection, with its noise model and its
    grids, which can be used without :mod:`ctis`.

    These are made by
    :meth:`~ctis.instruments.AbstractLinearInstrument.matrices`, and are
    saved to a file by :meth:`save`, which any language with a library for
    HDF5 can read.
    :doc:`/formats/instrument-matrices` describes the file.

    The forward model is the matrix :attr:`forward`, :math:`A`, which takes
    the spectral radiance :math:`x` of every voxel of a scene to the signal
    :math:`y` of every pixel of every channel,

    .. math::

        y = A x,

    for a scene which is nowhere negative.
    :meth:`image` keeps the signal of a pixel from being negative, as the
    instrument does, so the two differ for a scene which is negative
    somewhere.

    The variance of the noise of the pixel :math:`i` of the channel
    :math:`c` is

    .. math::

        \sigma_{ci}^2 = \sum_l F_{cl} \, (A_l x_l)_{ci} + R_{ci},

    where :math:`A_l` is the columns of :math:`A` for the voxels of the
    spectral line :math:`l`, :math:`x_l` is the radiance of those voxels,
    :math:`F` is :attr:`vmr`, the variance of the shot noise of a channel
    for each unit of the signal of each line, and :math:`R` is
    :attr:`variance_read`.
    For a scene of one line, it is :math:`F_c y_{ci} + R_{ci}`.

    The pixels which the instrument does not model, where :attr:`where` is
    false, have neither signal nor noise: :math:`A` has no entries for
    them, and their variance is zero.

    The backprojection is the matrix :attr:`backward`, :math:`B`, which
    spreads the signal of every pixel of each channel evenly over the voxels
    which could have contributed to it, and gives a scene for each channel,

    .. math::

        b = B y.

    It is the transpose of :math:`A` normalized to conserve flux, which is
    what :class:`~ctis.inverters.MartInverter` iterates on, and not the
    exact transpose, :math:`A^T`, which gradient methods need, and which is
    ``forward.T``.
    It takes nothing from the pixels which the instrument does not model.

    If the sensor of the instrument blurs its images, as one whose charge
    diffuses into the pixels around the one which absorbs a photon does,
    both matrices hold the blur: :math:`A x` is the blurred signal, and
    :math:`B` first spreads the signal of every pixel back over the pixels
    which its charge could have come from.
    The inverters of :mod:`ctis` apply the blur beside their matrices
    instead, since a voxel has an entry here for every pixel which the blur
    spreads its light into: these matrices have several times the entries of
    those, and up to as many times as the kernel of the blur has pixels.

    Every array is flattened in row-major order, the last axis varying
    fastest: a scene from the axes of :attr:`shape_scene`, the images from
    those of :attr:`shape_images`, and the scene of each channel from those
    of :attr:`shape_channel` followed by those of :attr:`shape_scene`.
    """

    format: ClassVar[str] = "ctis.instruments.InstrumentMatrices"
    """The name of the format of the files which :meth:`save` writes."""

    format_version: ClassVar[int] = 1
    """
    The version of the format of the files which :meth:`save` writes, which
    changes whenever they change in a way that a reader would notice.
    """

    forward: scipy.sparse.csr_array
    """
    The matrix of the forward model, :math:`A`, which takes a scene in
    units of :attr:`unit_scene` to the signal of the images in units of
    :attr:`unit_images`.

    Its rows are the pixels of every channel, flattened from the axes of
    :attr:`shape_images`, and its columns are the voxels of the scene,
    flattened from the axes of :attr:`shape_scene`.
    """

    backward: None | scipy.sparse.csr_array
    """
    The matrix of the backprojection, :math:`B`, which takes the images in
    units of :attr:`unit_images` to a scene for each channel in units of
    :attr:`unit_scene`, or :obj:`None` if it was left out.

    Its rows are the voxels of the scene of every channel, flattened from
    the axes of :attr:`shape_channel` followed by those of
    :attr:`shape_scene`, and its columns are the pixels of every channel,
    flattened from the axes of :attr:`shape_images`.
    """

    vmr: np.ndarray
    """
    The variance of the shot noise of a pixel for each unit of the signal
    which each spectral line brings to it, the variance-to-mean ratio, in
    units of :attr:`unit_images`, for each channel and each line.

    It has the axes of :attr:`shape_channel` followed by that of
    :attr:`shape_line`, each of length one if it does not vary along it.
    """

    variance_read: np.ndarray
    """
    The variance of the read noise of every pixel, in units of
    :attr:`unit_images` squared.

    It has the axes of :attr:`shape_images`, each of length one if it does
    not vary along it.
    """

    where: np.ndarray
    """
    Whether the instrument models each pixel, as booleans.

    It has the axes of :attr:`shape_images`, each of length one if it does
    not vary along it.
    """

    shape_channel: dict[str, int]
    """The axes of the channels of the instrument and their lengths."""

    shape_scene: dict[str, int]
    """
    The axes of a scene and their lengths, in the order of the flattened
    scene: the axis of the spectral lines, if the scene has several,
    followed by the wavelength axis and the two spatial axes, in the order
    which :meth:`~ctis.instruments.AbstractLinearInstrument.matrices` was
    given.
    """

    shape_sensor: dict[str, int]
    """
    The two spatial axes of an image and their lengths, in the order of the
    flattened images, which
    :meth:`~ctis.instruments.AbstractLinearInstrument.matrices` was given.
    """

    unit_scene: u.UnitBase
    """The unit of a scene."""

    unit_images: u.UnitBase
    """The unit of the images."""

    coordinates_scene: na.SpectralPositionalVectorArray
    """
    The vertices of the voxels of the scene: their wavelengths and their
    positions on the sky, with one more vertex than there are voxels along
    the wavelength axis and the two spatial axes.
    """

    position_sensor: na.Cartesian2dVectorArray
    """
    The vertices of the pixels of the sensor, with one more vertex than
    there are pixels along each of the two spatial axes.
    """

    channel: na.AbstractScalar | str
    """The name of each channel."""

    shape_line: dict[str, int] = dataclasses.field(default_factory=dict)
    """
    The axis of the spectral lines of a scene and its length, or an empty
    dictionary if the scene is one band of wavelengths.

    It is the axis of the ions of the instrument,
    :attr:`~ctis.instruments.AbstractInstrument.axis_ion`, each of which is
    one spectral line.
    """

    energy: None | np.ndarray = None
    """
    The energy of one photon of each voxel, in units of
    :attr:`unit_energy`, if :attr:`unit_scene` is in photons and the
    instrument takes a scene in units of energy as well, or :obj:`None`.

    A scene in units of energy is divided by it before it is given to
    :attr:`forward`, and a scene which :attr:`backward` gives is multiplied
    by it to express it in units of energy.

    It has the axes of :attr:`shape_scene`, each of length one if it does
    not vary along it.
    """

    metadata: dict[str, str] = dataclasses.field(default_factory=dict)
    """
    What the matrices were computed from: the class of the instrument, when
    they were computed, and the version of :mod:`ctis` and of each package
    it computed them with, see :func:`package_version`.

    Anything added here, such as the version of a model of the instrument,
    is saved with the matrices.
    """

    ion: None | na.AbstractScalar = None
    """
    The name of each ion of the scene, along the axis of
    :attr:`shape_line`, or :obj:`None` if the ions are not named.
    """

    unit_energy: ClassVar[u.UnitBase] = Operators.unit_energy
    """The unit of :attr:`energy`."""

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

    def _framed(
        self,
        values: np.ndarray | u.Quantity,
        shape: dict[str, int],
        unit: u.UnitBase,
        name: str,
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """
        The values of a scene or of images as a plain array with one axis for
        the elements of a frame and one for the frames, and the shape of the
        frames.

        Parameters
        ----------
        values
            The values, with the axes of `shape` first, and the frames after,
            as a plain array in `unit`, or as a quantity in any unit which
            can be converted to it.
        shape
            The axes of one frame and their lengths.
        unit
            The unit of the result.
        name
            What the errors call the values.

        Raises
        ------
        TypeError
            If the values are a named array, whose axes may be in any order.
        astropy.units.UnitConversionError
            If the values are a quantity in a unit which cannot be converted
            to `unit`.
        ValueError
            If the values have another shape.
        """
        if isinstance(values, na.AbstractArray):
            raise TypeError(
                f"the {name} should be a plain array, with its axes in the order "
                f"of {tuple(shape)}, but it is a `{type(values).__name__}`, "
                f"which `ndarray_aligned` gives in that order."
            )

        if isinstance(values, u.Quantity):
            values = values.to_value(unit)

        values = np.asarray(values)
        dims = tuple(shape.values())
        dims_frames = values.shape[len(dims) :]

        if values.shape[: len(dims)] != dims:
            raise ValueError(
                f"the {name} should have a shape of {dims}, for the axes "
                f"{tuple(shape)}, followed by any axes for its frames, but its "
                f"shape is {values.shape}"
            )

        return values.reshape(math.prod(dims), -1), dims_frames

    def image(self, scene: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        The images expected of a scene, without noise, and the variance of
        their noise.

        The signal of a pixel, and the variance of its shot noise, are kept
        from being negative once they are summed over the spectral lines,
        as the instrument keeps them.
        Both are zero in every pixel which the instrument does not model.

        Parameters
        ----------
        scene
            The spectral radiance of the scene: an array of the shape of
            :attr:`shape_scene`, followed by any axes for its frames, which
            are imaged independently.
            A plain array is taken to be in units of :attr:`unit_scene`, and
            a quantity is converted to them.

        Returns
        -------
        images
            The signal of every pixel, in units of :attr:`unit_images`, an
            array of the shape of :attr:`shape_images` followed by the axes
            of the frames.
        variance
            The variance of the noise of every pixel, in units of
            :attr:`unit_images` squared, an array like `images`.
        """
        values, dims_frames = self._framed(
            values=scene,
            shape=self.shape_scene,
            unit=self.unit_scene,
            name="scene",
        )
        num_channel = self.num_channel
        num_line = self.num_line

        dims_channel = tuple(self.shape_channel.values())
        dims_images = tuple(self.shape_images.values())
        dims_line = tuple(self.shape_line.values())

        vmr = np.broadcast_to(self.vmr, dims_channel + dims_line)
        vmr = vmr.reshape(num_channel, num_line, 1, 1)

        # what each line brings to every pixel, from its own voxels, which
        # are a block of the columns of the matrix, all of them for a scene
        # of one line, which is not copied
        num_frame = values.shape[~0]
        num_voxel = values.shape[0] // num_line
        signal = 0
        shot = 0
        for line in range(num_line):
            voxels = slice(line * num_voxel, (line + 1) * num_voxel)
            forward = self.forward if num_line == 1 else self.forward[:, voxels]
            brought = forward @ values[voxels]
            signal = signal + brought
            brought = brought.reshape(num_channel, -1, num_frame)
            shot = shot + vmr[:, line] * brought

        shape = dims_images + dims_frames
        signal = np.maximum(signal, 0).reshape(shape)
        shot = np.maximum(shot, 0).reshape(shape)

        index = (...,) + (np.newaxis,) * len(dims_frames)
        variance_read = np.broadcast_to(self.variance_read, dims_images)[index]
        where = np.broadcast_to(self.where, dims_images)[index]

        images = np.where(where, signal, 0)
        variance = np.where(where, shot + variance_read, 0)

        return images, variance

    def backproject(self, images: np.ndarray) -> np.ndarray:
        """
        Spread the images evenly over the voxels which could have contributed
        to them, giving a scene for each channel.

        The pixels which the instrument does not model are taken to hold
        nothing, whatever they hold, not a number included.

        Parameters
        ----------
        images
            The images: an array of the shape of :attr:`shape_images`,
            followed by any axes for their frames, which are backprojected
            independently.
            A plain array is taken to be in units of :attr:`unit_images`,
            and a quantity is converted to them.

        Returns
        -------
        :
            The scene of each channel, in units of :attr:`unit_scene`, an
            array of the shape of :attr:`shape_channel` followed by that of
            :attr:`shape_scene` and by the axes of the frames.

        Raises
        ------
        ValueError
            If the matrix of the backprojection was left out.
        """
        if self.backward is None:
            raise ValueError(
                "These matrices have no backprojection, which was left out "
                "when they were computed."
            )

        values, dims_frames = self._framed(
            values=images,
            shape=self.shape_images,
            unit=self.unit_images,
            name="images",
        )

        result = self.backward @ values

        shape = self.shape_channel | self.shape_scene
        return result.reshape(tuple(shape.values()) + dims_frames)

    def save(self, path: str | os.PathLike) -> None:
        """
        Save these matrices to an HDF5 file, replacing any file at `path`.

        :doc:`/formats/instrument-matrices` describes the file, which any
        language with a library for HDF5 can read, and :meth:`load` reads
        it back.

        The file is written beside `path` under another name, and moved to
        `path` once it is whole, so a save which fails leaves any file
        which was at `path` as it was.
        It gets the permissions of any new file, whatever those of a file
        it replaces were.
        If `path` is a symbolic link, the file which it links to is replaced,
        and the link is kept.

        Parameters
        ----------
        path
            Where to save the file.

        Raises
        ------
        TypeError
            If the coordinates, the names of the channels or the names of
            the ions are not arrays of scalars or of strings.
        ValueError
            If they have an axis which is not one of those of the channels
            and of the scene, for the coordinates of the scene, of those of
            the images, for those of the sensor, of those of the channels,
            for their names, or the axis of the spectral lines, for the
            names of the ions.
        """
        shape_channel = self.shape_channel
        shape_scene = self.shape_scene

        axes_channel = tuple(shape_channel)
        axes_images = tuple(self.shape_images)
        axes_voxels = tuple(shape_channel | shape_scene)

        # the coordinates and the names of the channels and of the ions are
        # converted, and checked, before anything is written
        coordinates = self.coordinates_scene
        sensor = self.position_sensor
        named = {
            "scene/wavelength": (coordinates.wavelength, axes_voxels),
            "scene/x": (coordinates.position.x, axes_voxels),
            "scene/y": (coordinates.position.y, axes_voxels),
            "sensor/x": (sensor.x, axes_images),
            "sensor/y": (sensor.y, axes_images),
            "channel": (self.channel, axes_channel),
        }
        if self.ion is not None:
            named["ion"] = (self.ion, tuple(self.shape_line))
        named = {
            key: (*_aligned_named(a, axes=axes, name=key), axes)
            for key, (a, axes) in named.items()
        }

        # through a link, the file it links to is replaced, beside itself
        path = os.path.realpath(path)
        directory, name = os.path.split(path)

        # h5py makes the file, and not tempfile, which would make it
        # readable by its owner alone
        temporary = os.path.join(directory, f".{name}.{uuid.uuid4().hex}.tmp")
        try:
            self._write_file(
                path=temporary,
                named=named,
                axes_images=axes_images,
                axes_voxels=axes_voxels,
            )
            os.replace(temporary, path)
        except BaseException:
            if os.path.exists(temporary):
                os.remove(temporary)
            raise

    def _write_file(
        self,
        path: str,
        named: dict[str, tuple[np.ndarray, None | u.UnitBase, tuple[str, ...]]],
        axes_images: tuple[str, ...],
        axes_voxels: tuple[str, ...],
    ) -> None:
        """
        Write these matrices to a new HDF5 file, see :meth:`save`.

        Parameters
        ----------
        path
            The file, which is replaced.
        named
            The values, the unit and the axes of each of the coordinates and
            of the names of the channels and of the ions, by their path in
            the group ``coordinates``.
        axes_images
            The axes of the images.
        axes_voxels
            The axes of the scene of every channel.
        """
        shape_channel = self.shape_channel
        shape_line = self.shape_line
        shape_scene = self.shape_scene
        shape_sensor = self.shape_sensor

        with h5py.File(path, "w-") as file:
            attrs = file.attrs
            attrs["format"] = self.format
            attrs["format_version"] = self.format_version
            for name, shape in dict(
                channel=shape_channel,
                line=shape_line,
                scene=shape_scene,
                sensor=shape_sensor,
            ).items():
                attrs[f"axes_{name}"] = _strings(tuple(shape))
                attrs[f"shape_{name}"] = np.array(
                    tuple(shape.values()),
                    dtype=np.int64,
                )
            attrs["unit_scene"] = self.unit_scene.to_string()
            attrs["unit_images"] = self.unit_images.to_string()

            _write_matrix(
                group=file,
                name="forward",
                matrix=self.forward,
                axes_rows=axes_images,
                axes_columns=tuple(shape_scene),
                unit=self.unit_images / self.unit_scene,
            )
            if self.backward is not None:
                _write_matrix(
                    group=file,
                    name="backward",
                    matrix=self.backward,
                    axes_rows=axes_voxels,
                    axes_columns=axes_images,
                    unit=self.unit_scene / self.unit_images,
                )

            _write(
                group=file,
                name="vmr",
                values=self.vmr,
                axes=tuple(shape_channel | shape_line),
                unit=self.unit_images,
            )
            _write(
                group=file,
                name="variance_read",
                values=self.variance_read,
                axes=axes_images,
                unit=self.unit_images**2,
            )
            _write(
                group=file,
                name="where",
                values=self.where.astype(np.uint8),
                axes=axes_images,
            )
            if self.energy is not None:
                _write(
                    group=file,
                    name="energy",
                    values=self.energy,
                    axes=tuple(shape_scene),
                    unit=self.unit_energy,
                )

            coordinates = file.create_group("coordinates")
            for key, (values, unit, axes) in named.items():
                _write(coordinates, key, values=values, axes=axes, unit=unit)

            metadata = file.create_group("metadata")
            for key, value in self.metadata.items():
                metadata.attrs[key] = str(value)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "InstrumentMatrices":
        """
        Load matrices which :meth:`save` saved to an HDF5 file.

        Parameters
        ----------
        path
            The file.

        Raises
        ------
        ValueError
            If the file is not one which :meth:`save` writes, or was written
            in another version of its format.
        """
        with h5py.File(path, "r") as file:
            attrs = file.attrs

            name = attrs.get("format")
            version = attrs.get("format_version")
            if name != cls.format or version != cls.format_version:
                raise ValueError(
                    f"{os.fspath(path)!r} is not a file of the format "
                    f"{cls.format!r}, version {cls.format_version}: its format "
                    f"is {name!r}, version {version}."
                )

            backward = None
            if "backward" in file:
                backward = _read_matrix(file["backward"])

            energy = None
            if "energy" in file:
                energy, _, _ = _read(file["energy"])

            ion = None
            if "coordinates/ion" in file:
                ion = _read_named(file["coordinates/ion"])

            scene = file["coordinates/scene"]
            sensor = file["coordinates/sensor"]

            return cls(
                forward=_read_matrix(file["forward"]),
                backward=backward,
                vmr=_read(file["vmr"])[0],
                variance_read=_read(file["variance_read"])[0],
                where=_read(file["where"])[0].astype(bool),
                shape_channel=_shape(attrs, "channel"),
                shape_scene=_shape(attrs, "scene"),
                shape_sensor=_shape(attrs, "sensor"),
                unit_scene=u.Unit(attrs["unit_scene"]),
                unit_images=u.Unit(attrs["unit_images"]),
                coordinates_scene=na.SpectralPositionalVectorArray(
                    wavelength=_read_named(scene["wavelength"]),
                    position=na.Cartesian2dVectorArray(
                        x=_read_named(scene["x"]),
                        y=_read_named(scene["y"]),
                    ),
                ),
                position_sensor=na.Cartesian2dVectorArray(
                    x=_read_named(sensor["x"]),
                    y=_read_named(sensor["y"]),
                ),
                channel=_read_named(file["coordinates/channel"]),
                shape_line=_shape(attrs, "line"),
                energy=energy,
                metadata={k: str(v) for k, v in file["metadata"].attrs.items()},
                ion=ion,
            )
