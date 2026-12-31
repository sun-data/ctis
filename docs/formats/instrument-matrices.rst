Instrument Matrices
===================

:meth:`~ctis.instruments.AbstractLinearInstrument.matrices` gives a linear
instrument as a pair of sparse matrices, with its noise model and its grids,
and :meth:`~ctis.instruments.InstrumentMatrices.save` saves them to an HDF5
file, so that codes other than :mod:`ctis` can image a scene, and invert
images, with the same model of the instrument.

.. code-block:: python

    matrices = instrument.matrices()
    matrices.metadata["model"] = "the version of the model of the instrument"
    matrices.save("instrument.h5")

This page describes the file, for anyone who reads it without :mod:`ctis`.
With :mod:`ctis`, :meth:`~ctis.instruments.InstrumentMatrices.load` reads it
back, and :doc:`../tutorials/export` uses it with :mod:`numpy`, :mod:`scipy`
and :mod:`h5py` alone.

The model
---------

The matrix of the forward model, :math:`A`, takes the spectral radiance
:math:`x` of every voxel of a scene to the signal :math:`y` of every pixel of
every channel,

.. math::

    y = A x,

for a scene which is nowhere negative.
The instrument keeps the signal of a pixel from being negative, so for a
scene which is negative somewhere, its images are :math:`\max(A x, 0)`.

The variance of the noise of the pixel :math:`i` of the channel :math:`c` is

.. math::

    \sigma_{ci}^2 = \sum_l F_{cl} \, (A_l x_l)_{ci} + R_{ci},

where :math:`A_l` is the columns of :math:`A` for the voxels of the spectral
line :math:`l`, :math:`x_l` is the radiance of those voxels, :math:`F` is the
variance-to-mean ratio of the shot noise, ``vmr``, and :math:`R` is the
variance of the read noise, ``variance_read``.
For a scene of one spectral line, it is :math:`F_c y_{ci} + R_{ci}`.

The pixels which the instrument does not model, where ``where`` is zero, have
neither signal nor noise: :math:`A` has no entries for them, and their
variance is zero.
They are left out of an inversion.

The matrix of the backprojection, :math:`B`, spreads the signal of every
pixel of each channel evenly over the voxels which could have contributed to
it, and gives a scene for each channel,

.. math::

    b = B y.

It is the transpose of :math:`A` normalized to conserve flux, which is what
the multiplicative algebraic reconstruction technique (MART) iterates on.
It is not the exact transpose, :math:`A^T`, which methods such as gradient
descent need, and which is the transpose of the forward matrix.
It takes nothing from the pixels which the instrument does not model.
A file can leave it out, see ``matrices(backward=False)``.

A sensor whose charge diffuses blurs its images: the signal of a photon is
shared between the pixel which absorbs it and the pixels around it.
Both matrices hold that blur, so nothing else has to be applied.
:math:`A x` is the blurred signal, and :math:`B` first spreads the signal of
every pixel back over the pixels which its charge could have come from.
A voxel then has an entry for every pixel which the blur spreads its light
into, so the matrices of such an instrument have several times the entries
of those of the same instrument without the blur, and up to as many times as
the kernel of the blur has pixels, 81 for a kernel of 9 by 9.
:mod:`ctis` itself applies the blur beside smaller matrices, which is why an
instrument that it can invert may be too large to save this way.

Flattening
----------

Every array is flattened in row-major order, in which the last axis varies
fastest:

- a scene and the columns of :math:`A`, from the axes
  ``axes_scene``: the axis of the spectral lines, if the scene has several,
  followed by the wavelength axis and the two spatial axes;
  the axis of the lines is the axis of the ions of the instrument,
  ``axis_ion``, each of which is one line;
- the images, the rows of :math:`A` and the columns of :math:`B`, from the
  axes ``axes_channel`` followed by ``axes_sensor``, the two spatial axes;
- the scene of each channel, the rows of :math:`B`, from the axes
  ``axes_channel`` followed by ``axes_scene``.

So the images of each channel are a contiguous block of the rows of
:math:`A`, and the voxels of each spectral line a contiguous block of its
columns.
The order of the wavelength axis and the two spatial axes of a scene, and of
the two spatial axes of the images, is chosen when the matrices are
computed, with the arguments ``axes_scene`` and ``axes_sensor`` of
:meth:`~ctis.instruments.AbstractLinearInstrument.matrices`, so a reader
takes it from the attributes ``axes_scene`` and ``axes_sensor`` of the file.
The lengths of the axes are in ``shape_scene``, ``shape_channel`` and
``shape_sensor``.

Libraries for languages whose arrays are in column-major order, such as
MATLAB and IDL, give an array read from the file with its axes in reverse
order.
Flattened as it is, such an array is in the order above.
So code which indexes a scene ``[x, y, wavelength]`` and the images
``[x, y, channel]``, with :math:`x` varying fastest, needs matrices computed
with the wavelength axis first in ``axes_scene`` and the axes of :math:`y`
before those of :math:`x`.

Contents of the file
--------------------

The file is HDF5.
Each matrix is a group which holds the three arrays of its compressed sparse
row (CSR) form, with indices which count from zero.
The other arrays are datasets, with two attributes:

``axes``
    The names of the axes of the array, in order.
    An array has every axis that it can vary along, with a length of one
    along those it does not vary along, so it broadcasts against the arrays
    it applies to, as :mod:`numpy` broadcasts arrays.

``unit``
    The unit of the array, as :mod:`astropy.units` writes it, such as
    ``erg / (Angstrom s arcsec2 cm2)``, or an empty string for none.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Path
      - Contents
    * - ``/``
      - Attributes:

        - ``format``, ``"ctis.instruments.InstrumentMatrices"``,
          and ``format_version``, ``1``, which changes whenever the file
          changes in a way that a reader would notice;
        - ``axes_channel`` and ``shape_channel``, the axes of the channels
          and their lengths;
        - ``axes_line`` and ``shape_line``, the axis of the spectral lines
          and its length, both empty for a scene of one band of wavelengths;
        - ``axes_scene`` and ``shape_scene``, the axes of a scene and their
          lengths, in the order it is flattened in;
        - ``axes_sensor`` and ``shape_sensor``, the two spatial axes of an
          image and their lengths, in the order it is flattened in;
        - ``unit_scene`` and ``unit_images``, the units of a scene and of the
          images.
    * - ``/forward``
      - The matrix of the forward model, :math:`A`, as the datasets
        ``indptr``, ``indices`` and ``data``, with the attributes
        ``shape``, the number of rows and of columns, ``axes_rows`` and
        ``axes_columns``, the axes they are flattened from, and ``unit``.
    * - ``/backward``
      - The matrix of the backprojection, :math:`B`, like ``/forward``.
        A file can leave it out.
    * - ``/vmr``
      - The variance-to-mean ratio of the shot noise, :math:`F`, the
        variance for each unit of the signal which a spectral line brings
        to a pixel, in units of the images, with the axes of the channels and
        of the lines.
    * - ``/variance_read``
      - The variance of the read noise, :math:`R`, in units of the images
        squared, with the axes of the images.
    * - ``/where``
      - Whether the instrument models each pixel, one if it does and zero if
        it does not, with the axes of the images.
    * - ``/energy``
      - The energy of one photon of each voxel, with the axes of the scene,
        if the scene is in photons and the instrument takes a scene in units
        of energy as well.
        A scene in units of energy is divided by it before it is multiplied
        by :math:`A`.
        A file can leave it out.
    * - ``/coordinates/scene``
      - The vertices of the voxels of the scene, ``wavelength``, ``x`` and
        ``y``, with the axes of the channels followed by those of the scene,
        and one more vertex than there are voxels along the wavelength axis
        and the two spatial axes.
    * - ``/coordinates/sensor``
      - The vertices of the pixels of the sensor, ``x`` and ``y``, with the
        axes of the images, and one more vertex than there are pixels along
        the two spatial axes.
    * - ``/coordinates/channel``
      - The name of each channel, as strings or numbers, with the axes of
        the channels.
    * - ``/coordinates/ion``
      - The name of each ion of the scene, as strings or numbers, with the
        axis of the spectral lines, if the instrument names its ions.
        A file can leave it out.
    * - ``/metadata``
      - Attributes which say what the matrices were computed from: the class
        of the instrument, when they were computed, the version of
        :mod:`ctis` and of each package it computed them with, and anything
        the person who saved them added.

Reading the file
----------------

In Python, with :mod:`h5py` and :mod:`scipy`:

.. code-block:: python

    import h5py
    import numpy as np
    import scipy.sparse

    def read_matrix(group: h5py.Group) -> scipy.sparse.csr_array:
        return scipy.sparse.csr_array(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=tuple(group.attrs["shape"]),
        )

    with h5py.File("instrument.h5", "r") as file:
        A = read_matrix(file["forward"])
        # a file can leave the backprojection out
        B = read_matrix(file["backward"]) if "backward" in file else None
        vmr = file["vmr"][:]
        variance_read = file["variance_read"][:]
        where = file["where"][:].astype(bool)
        shape_channel = tuple(file.attrs["shape_channel"])
        shape_line = tuple(file.attrs["shape_line"])
        shape_sensor = tuple(file.attrs["shape_sensor"])

    shape_images = shape_channel + shape_sensor
    num_channel = int(np.prod(shape_channel))
    num_line = int(np.prod(shape_line))

    # the images of a scene, an array of the shape `shape_scene`
    x = scene.reshape(-1)
    y = A @ x

    # the variance of their noise, from the shot noise of each line
    vmr = np.broadcast_to(vmr, shape_channel + shape_line)
    vmr = vmr.reshape(num_channel, num_line)
    num_voxel = x.size // num_line
    shot = 0
    for line in range(num_line):
        voxels = slice(line * num_voxel, (line + 1) * num_voxel)
        brought = (A[:, voxels] @ x[voxels]).reshape(num_channel, -1)
        shot = shot + vmr[:, line, np.newaxis] * brought
    variance = shot.reshape(shape_images) + variance_read
    variance = np.where(where, variance, 0)

    # the backprojection of the images, a scene for each channel
    if B is not None:
        b = B @ y

In MATLAB, whose indices count from one:

.. code-block:: matlab

    file = "instrument.h5";
    indptr = double(h5read(file, "/forward/indptr"));
    indices = double(h5read(file, "/forward/indices"));
    data = double(h5read(file, "/forward/data"));
    shape = double(h5readatt(file, "/forward", "shape"));
    rows = repelem((1:shape(1))', diff(indptr));
    A = sparse(rows, indices + 1, data, shape(1), shape(2));

    % the images of a scene, read from a file or given its axes in reverse
    % order, as arrays read from the file are
    y = A * scene(:);

In IDL, with the sum of each row taken from a running total, in double
precision:

.. code-block:: idl

    file = H5F_OPEN('instrument.h5')
    indptr = H5D_READ(H5D_OPEN(file, '/forward/indptr'))
    indices = H5D_READ(H5D_OPEN(file, '/forward/indices'))
    data = H5D_READ(H5D_OPEN(file, '/forward/data'))
    H5F_CLOSE, file

    ; the images of a scene, given its axes in reverse order, as arrays
    ; read from the file are
    total = [0d, TOTAL(data * scene[indices], /CUMULATIVE, /DOUBLE)]
    y = total[indptr[1:*]] - total[indptr[0:-2]]
