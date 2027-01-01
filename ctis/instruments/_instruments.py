import numpy as np
from typing import Any, Callable, ClassVar
import abc
import math
import datetime
import functools
import dataclasses
import astropy.units as u
import astropy.constants
import named_arrays as na
import optika
import regridding
from ._operators import (
    Operators,
    add_flux,
    aligned,
    blend_lines,
    dimensionless,
    framed,
    frames,
    piece,
    unaligned,
    unit_weights,
    vertices,
)
from ._matrices import (
    InstrumentMatrices,
    fold_backward,
    fold_forward,
    package_version,
    transposed,
)

__all__ = [
    "AbstractInstrument",
    "AbstractLinearInstrument",
    "IdealInstrument",
    "OptikaInstrument",
]


ProjectionCallable = Callable[
    [na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray]],
    na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
]


@dataclasses.dataclass(frozen=True)
class _Lines:
    """
    The spectral lines that the ions of the scene of an instrument emit, as
    the instrument checks them from its fields, see
    :attr:`AbstractInstrument._lines`.
    """

    index_ion: np.ndarray
    """The index of the ion which emits each line, along the axis of the ions."""

    ratio: np.ndarray
    """The photons which each line emits for each photon of the scene of its ion."""

    wavelength: na.AbstractScalar
    """The rest wavelength of each line, along the axis of the lines."""


def _incomplete(a: Any) -> bool:
    """
    Whether a coordinate, or a component of one which is a vector, is
    missing.

    Parameters
    ----------
    a
        The coordinate, which can be anything.
    """
    if isinstance(a, na.AbstractVectorArray):
        return any(_incomplete(component) for component in a.components.values())

    return a is None


def _sliced(a: na.AbstractArray, index: dict[str, slice]) -> na.AbstractArray:
    """
    The part of an array which a block of the weights of an instrument is
    computed from, see :meth:`AbstractLinearInstrument._blocks`.

    The array is sliced along each axis of the block along which it has more
    than one element.
    Along an axis with one element it is kept whole, since that element
    broadcasts against every block, as it does against the whole instrument.
    A vector with a component that has one element along an axis along which
    another has more is broadcast to its own shape first, so that the
    component is not sliced past its end.

    Parameters
    ----------
    a
        The array.
    index
        The elements of the block, see
        :meth:`AbstractLinearInstrument._weights_block`.
    """
    shape = na.shape(a)
    index = {ax: index[ax] for ax in index if shape.get(ax, 1) > 1}
    if not index:
        return a

    if isinstance(a, na.AbstractVectorArray):
        components = a.cartesian_nd.components.values()
        if any(na.shape(c).get(ax) == 1 for c in components for ax in index):
            a = na.broadcast_to(a, shape)

    return a[index]


def _check_coordinates(
    a: Any,
    b: (
        na.AbstractSpectralPositionalVectorArray
        | na.AbstractDopplerPositionalVectorArray
    ),
    tolerance: float,
    name: str,
    grid: str,
    wavelengths: bool = True,
) -> None:
    """
    Check that coordinates are a given grid of wavelengths and positions.

    The two can be different kinds of vector, such as one which knows the
    rest wavelength of its Doppler shifts and one which does not.
    Each is read through its ``spectral_positional``, as an instrument reads
    its own grid, so their wavelengths and their positions are compared.
    So are the rest wavelengths of two vectors which both have one.
    Without `wavelengths`, the positions alone are compared, in any vector
    which has positions, as they are for images which are integrated along
    wavelength, whose wavelengths are the edges of their band and not those
    of the sensor.

    Two wavelengths, two positions or two rest wavelengths are the same if
    they are equal, or no further apart than `tolerance` times the largest
    of those of the grid.
    So a grid which has been through another unit and back is the same grid,
    and one which is displaced by more than a thousandth of a pixel is not,
    for a grid which is within a million pixels of its origin.
    A grid with a vertex which is not finite has no largest, and is only the
    same as coordinates which are equal to it.

    Parameters
    ----------
    a
        The coordinates to check, which can be anything.
    b
        The grid to compare them with.
    tolerance
        The largest distance between two coordinates which are the same,
        as a fraction of the largest magnitude of that coordinate in `b`.
    name
        What the error calls `a`.
    grid
        What the error calls `b`.
    wavelengths
        Whether to compare the wavelengths, and the rest wavelengths, or the
        positions alone.

    Raises
    ------
    ValueError
        If `a` is not the grid, with what sets the two apart.
    """
    # the grid itself, as the solutions of an inversion are given with
    if a is b:
        return

    message = f"{name} and the {grid} of the instrument are not equal"

    spectral = na.AbstractSpectralPositionalVectorArray
    doppler = na.AbstractDopplerPositionalVectorArray

    if wavelengths:
        if not isinstance(a, (spectral, doppler)):
            raise ValueError(
                f"{message}: {name} is a `{type(a).__name__}`, which is neither "
                f"a spectral nor a Doppler vector of wavelengths and positions."
            )

        # a grid which is not explicit is evaluated once
        a = a.explicit
        b = b.explicit

        grid_a = a.spectral_positional
        grid_b = b.spectral_positional

        components = {
            "wavelengths": (grid_a.wavelength, grid_b.wavelength),
            "positions": (grid_a.position, grid_b.position),
        }

        # two Doppler vectors each have a rest wavelength to compare as well
        if isinstance(a, doppler) and isinstance(b, doppler):
            components["rest wavelengths"] = (a.wavelength_rest, b.wavelength_rest)

    else:
        if not isinstance(a, na.AbstractPositionalVectorArray):
            raise ValueError(
                f"{message}: {name} is a `{type(a).__name__}`, which is not a "
                f"vector with a `position` component, such as a "
                f"`SpectralPositionalVectorArray`."
            )

        # the positions alone, without evaluating the other components
        components = {"positions": (a.position, b.position)}

    for component, (x, y) in components.items():
        if x is y:
            continue

        if _incomplete(x) or _incomplete(y):
            raise ValueError(f"{message}: one of them has no {component}.")

        try:
            close = bool(np.all(x == y))
            if not close:
                # a vertex which is not finite has no distance to itself
                with np.errstate(invalid="ignore"):
                    distance = na.as_named_array(x - y).length
                    scale = na.as_named_array(y).length.max()
                    close = np.isfinite(scale) and np.all(distance <= tolerance * scale)
        except (TypeError, ValueError) as e:
            # another kind of position, other units, or other axes
            raise ValueError(f"{message}: their {component} cannot be compared.") from e

        if not close:
            raise ValueError(
                f"{message}: their {component} are further apart than "
                f"{tolerance:g} of the largest of the grid."
            )


@dataclasses.dataclass
class AbstractInstrument(
    abc.ABC,
):
    """
    An interface describing a general CTIS instrument.

    The most important method of this interface is :meth:`image`,
    which represents the forward model of the instrument and maps the
    spectral radiance of the skyplane to detector counts.

    The other important method of this interface is :meth:`deproject`,
    which is the transpose of image and maps detector counts from an
    observed image to the corresponding spectral radiance on the skyplane.
    """

    _tolerance_coordinates: ClassVar[float] = 1e-9
    """
    The furthest that the wavelengths and the positions which a scene is
    given with can be from those of :attr:`coordinates_scene`, as a fraction
    of the largest of them, for the scene to be on the grid of this
    instrument.
    It is also the furthest that the coordinates which images are given
    with can be from those of :attr:`coordinates_sensor`.

    It is far above the rounding which another unit and back leaves in
    double precision, and, since it is a fraction of the largest
    coordinate, no more than a thousandth of a pixel of a grid which is
    within a million pixels of its origin.
    Coordinates in single precision are rounded more coarsely than this, so
    a scene or images which are given with them are only on the grid if
    they are equal to it, unless a subclass raises this.
    """

    @abc.abstractmethod
    def image(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        noise: bool = True,
        uncertainty: bool = False,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        r"""
        The forward model of this CTIS instrument, which maps spectral radiance
        on the skyplane to the electrons measured by the instrument's sensor.

        Parameters
        ----------
        scene
            The spectral radiance of an observed scene,
            evaluated on :attr:`coordinates_scene`,
            in units equivalent to
            :math:`\text{erg} \, \text{cm}^{-2} \, \text{sr}^{-1} \, \AA^{-1} \, \text{s}^{-1}`.
            If it is given with its coordinates, they should be the
            wavelengths and the positions of :attr:`coordinates_scene`,
            to within the rounding of double precision.
        integrate
            Whether to integrate along the wavelength axis.
            A real CTIS instrument integrates along wavelength,
            but sometimes it's useful to keep the wavelengths separate
            for demonstration purposes.
        noise
            Whether to include the effect of noise in the final image.
        uncertainty
            Whether to attach the standard deviation of the measurement noise
            to the result, as a
            :class:`~named_arrays.NormalUncertainScalarArray`.
            The variance is computed for each wavelength *before* the
            integration along the wavelength axis and summed in quadrature, so
            it is exact even for the integrated image.
        """

    @abc.abstractmethod
    def backproject(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        unit: None | u.UnitBase = None,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The backward model of this CTIS instrument, which maps photons measured
        by the sensor to spectral radiance on the skyplane.

        This is the complementary operation to :meth:`image`, but it is not
        an inverse of :meth:`image`, this method will spread out the photons
        from each pixel evenly across the voxels in the scene that `could` have
        contributed to the measured signal.

        Parameters
        ----------
        image
            A series of images captured by a CTIS instrument,
            evaluated on :attr:`coordinates_sensor`,
            in units of photons.
            If they are given with their coordinates, the positions
            should be those of :attr:`coordinates_sensor`, to within the
            rounding of double precision, and so should the wavelengths
            of images which are not integrated along wavelength.
            Those of integrated images are the edges of their band, and
            are not compared.
        integrate
            Complement of the `integrate` keyword of :meth:`image`.
        unit
            The unit of the backprojected spectral radiance.
            The forward model, :meth:`image`, accepts a scene in either photon
            or energy units, so the backprojection is expressed in whichever the
            caller requests, converting between photon and energy units using
            the energy per photon.
            If :obj:`None` (the default), the radiance is left in the natural
            units of the backprojection and is not converted.
        """

    @abc.abstractmethod
    def snr(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
    ) -> na.AbstractScalar:
        r"""
        The signal-to-noise ratio of the spectral line profile in every pixel
        of a scene, as if that pixel were alone in the scene.

        It is that of the images which the pixel would give if the rest of
        the scene were dark: the signal :math:`s` of every pixel of the
        sensor which its light lands on, against the shot noise of that
        signal and the read noise of that pixel, :math:`\sigma`,
        summed in quadrature over the pixels :math:`i` of every channel
        :math:`c`,

        .. math::

            \text{SNR}^2 = \sum_{c, i}
            \frac{s_{c i}^2}{F_c \, s_{c i} + \sigma_{c i}^2},

        where :math:`F_c` is the variance of the shot noise of a channel for
        each unit of its signal.

        The light which the rest of the scene sends to the same pixels of the
        sensor is left out, so this ratio is an upper limit to how well the
        line profile of a pixel can be measured, and how far below it an
        inversion lands depends on the scene.
        Light which misses the sensor adds nothing to it, and neither does
        light which lands on a pixel that the instrument does not model, see
        :attr:`where_sensor`.

        If the scene has several spectral lines, the ratio is that of each
        line of a pixel alone.

        The result has the two spatial axes of the scene, the axis of its
        spectral lines, if it has several, and any axis that the scene has
        beyond those of :attr:`coordinates_scene`.

        The images of every pixel alone are read off the sparse matrix of the
        forward model, which :class:`~ctis.inverters.MartInverter` describes.
        If nothing has assembled the matrices of this instrument yet, this
        does, as an inversion would, and they are kept for the next one.
        An instrument which computes :meth:`image` from weights releases
        those when its matrices are assembled, and computes them again the
        next time it needs them.

        Parameters
        ----------
        scene
            The spectral radiance of the scene,
            evaluated on :attr:`coordinates_scene`,
            in the units that the matrices of this instrument take a scene
            in, which are those that :meth:`image` takes but for the
            exception below.
            A negative radiance is taken to be zero, and a pixel with a
            radiance which is not a number has a ratio which is not a number
            either.
            If it is given with its coordinates, they should be the
            wavelengths and the positions of :attr:`coordinates_scene`,
            to within the rounding of double precision.

        Raises
        ------
        ValueError
            If this instrument cannot be expressed as a pair of sparse
            matrices, since the images of every pixel alone are read off the
            matrix of the forward model.

            If the scene is in units which the matrices cannot take.
            Those of an :class:`OptikaInstrument` take a scene in photons,
            and one in units of energy only if they hold the energy of the
            photons of each voxel.
            They hold none if the wavelengths of the scene are given for
            each channel, or if the sensor does not divide a scene in units
            of energy by the energy of a photon at each wavelength, so such
            an instrument takes a scene in photons here, whichever
            :meth:`image` takes.
        """

    @property
    @abc.abstractmethod
    def coordinates_scene(self) -> na.AbstractSpectralPositionalVectorArray:
        """
        A grid of wavelength and position coordinates on the skyplane
        which will be used to construct the inverted scene.

        Normally the pitch of this grid is chosen to be the average
        plate scale of the instrument.
        """

    @property
    @abc.abstractmethod
    def coordinates_sensor(self) -> na.AbstractSpectralPositionalVectorArray:
        """
        A grid of wavelength and position coordinates on the detector plane.
        """

    @property
    @abc.abstractmethod
    def channel(self):
        """
        Human-readable name of each independent CTIS channel.
        """

    @property
    @abc.abstractmethod
    def axis_channel(self) -> str | tuple[str, ...]:
        """
        The logical axis or axes of this instrument corresponding to
        the different CTIS channels.
        """

    @property
    @abc.abstractmethod
    def axis_wavelength(self) -> str:
        """
        The logical axis of :attr:`coordinates_scene` and :attr:`coordinates_sensor`
        that corresponds to changing wavelength coordinate.
        """

    @property
    @abc.abstractmethod
    def axis_ion(self) -> None | str:
        """
        The logical axis of :attr:`coordinates_scene` and
        :attr:`coordinates_sensor` which separates the ions of the scene, or
        :obj:`None` if the scene is one band of wavelengths.

        Each ion has its own wavelengths along :attr:`axis_wavelength`, the
        same number for every ion, and all the ions are imaged onto the
        same sensors.
        An image which is integrated along wavelength is therefore summed
        over the ions too, and the backprojection of one is spread over the
        wavelengths of every ion.
        """

    @property
    @abc.abstractmethod
    def ion(self) -> None | na.AbstractScalar:
        """
        Human-readable name of each ion of the scene, along
        :attr:`axis_ion`, or :obj:`None` if the ions are not named.

        The names change nothing which the instrument computes.
        They say which ion each element of a scene is along
        :attr:`axis_ion`, so no two ions have the same name.
        """

    @property
    @abc.abstractmethod
    def axis_line(self) -> None | str:
        """
        The logical axis of :attr:`wavelength_line` and :attr:`ratio_line`
        which separates the spectral lines that the ions of the scene emit,
        or :obj:`None` if each ion is one line, at the wavelengths of the
        scene.
        """

    @property
    @abc.abstractmethod
    def wavelength_line(self) -> None | u.Quantity | na.AbstractScalar:
        """
        The rest wavelength of each spectral line that the ions of the scene
        emit, along :attr:`axis_line`, or :obj:`None` if each ion is one
        line, at the wavelengths of the scene.

        The wavelengths of a line are its rest wavelength shifted by the
        velocities of its ion, so a scene whose ions emit lines is given on a
        grid of velocities, as a
        :class:`~named_arrays.AbstractDopplerPositionalVectorArray`.
        """

    @property
    @abc.abstractmethod
    def ratio_line(self) -> None | na.AbstractScalar:
        """
        The photons which each spectral line emits for each photon of the
        scene of each ion, with the axes :attr:`axis_ion` and
        :attr:`axis_line`, or :obj:`None` if each ion is one line.

        A line belongs to the one ion for which its ratio is not zero.
        """

    @property
    @abc.abstractmethod
    def axis_scene_xy(self) -> tuple[str, str]:
        """
        The logical axes of :attr:`coordinates_scene` corresponding to
        changing position coordinate.
        """

    @property
    @abc.abstractmethod
    def axis_sensor_xy(self) -> tuple[str, str]:
        """
        The logical axes of :attr:`coordinates_sensor` corresponding to
        changing position coordinate.
        """

    @property
    @abc.abstractmethod
    def where_sensor(self) -> None | na.AbstractScalarArray:
        r"""
        The pixels of the sensor which this instrument models, as an array of
        booleans which is true for each of them, or :obj:`None` for every
        pixel.

        A pixel which it does not model, such as one which something outside
        the model shades, has no part in an inversion.
        :meth:`image` gives it no light and no noise, so the images are zero
        there, with an uncertainty of zero, and :meth:`backproject` takes
        nothing from it, whatever the images hold there, not a number
        included.
        So :class:`~ctis.inverters.MartInverter` leaves it out of the mean
        :math:`\chi^2`, as it leaves out any pixel without noise, and out of
        the correlation of the residual.

        It has the two axes of :attr:`axis_sensor_xy`, and those of
        :attr:`axis_channel` if it differs from one channel to another, and
        it is the same along any of those which it does not have.
        It can have no other axis: an image is summed over the wavelengths
        and the spectral lines of the scene, and every frame of an inversion
        is imaged by the same instrument.

        It cannot leave out every pixel of a channel, where an inversion
        would have nothing to fit: a channel without data is left out of the
        instrument instead.
        """

    @property
    @abc.abstractmethod
    def num_channel(self) -> int:
        """
        The total number of dispersion magnitudes/angles observed by this
        instrument.
        """

    @property
    def _axis_channel(self) -> tuple[str, ...]:
        """
        :attr:`axis_channel` as a tuple of axes, whether it names one axis
        or several.
        """
        axis_channel = self.axis_channel
        if isinstance(axis_channel, str):
            axis_channel = (axis_channel,)
        return tuple(axis_channel)

    @property
    def _shape_ion(self) -> dict[str, int]:
        """
        The axis of the ions of the scene and its length, or an empty
        dictionary if the scene is one band of wavelengths.

        Every method which treats the ions of a scene reads this, so an
        instrument whose :attr:`axis_ion` is not an axis of the wavelengths
        of its scene, or of those of its sensor, raises the same error from
        each of them.
        """
        axis_ion = self.axis_ion
        if axis_ion is None:
            return dict()

        shape = na.shape(self.coordinates_scene.wavelength)
        shape_sensor = na.shape(self.coordinates_sensor.wavelength)

        for name, axes in (
            ("coordinates_scene", shape),
            ("coordinates_sensor", shape_sensor),
        ):
            if axis_ion not in axes:
                raise ValueError(
                    f"`axis_ion` is {axis_ion!r}, which is not an axis of the "
                    f"wavelengths of `{name}`, whose axes are {tuple(axes)}."
                )

        return {axis_ion: shape[axis_ion]}

    @property
    def _lines(self) -> None | _Lines:
        """
        The spectral lines that the ions of the scene emit, as given by
        :attr:`axis_line`, :attr:`wavelength_line` and :attr:`ratio_line`,
        once they are checked, or :obj:`None` if each ion is one line.

        Every method which treats the lines reads this, so lines which cannot
        be imaged raise the same error from each of them.

        Raises
        ------
        TypeError
            If the scene is not given on a grid of velocities, or if the
            wavelengths or the ratios are not named arrays in the units
            they should be in.
        ValueError
            If only some of the three fields are given, if the scene has no
            axis of ions, or if the wavelengths or the ratios do not describe
            lines which each belong to one ion, with no ion left without a
            line.
        """
        axis_line = self.axis_line
        wavelength = self.wavelength_line
        ratio = self.ratio_line

        given = dict(
            axis_line=axis_line,
            wavelength_line=wavelength,
            ratio_line=ratio,
        )
        if all(value is None for value in given.values()):
            return None
        missing = [f"`{name}`" for name, value in given.items() if value is None]
        if missing:
            raise ValueError(
                f"The spectral lines of the ions are given by `axis_line`, "
                f"`wavelength_line` and `ratio_line` together, but "
                f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
                f"not given."
            )

        axis_ion = self.axis_ion
        if axis_ion is None:
            raise ValueError(
                "The spectral lines are emitted by the ions of the scene, but "
                "`axis_ion` is not given."
            )
        shape_ion = self._shape_ion

        coordinates = self.coordinates_scene
        if not isinstance(coordinates, na.AbstractDopplerPositionalVectorArray):
            raise TypeError(
                f"The wavelengths of a spectral line are its rest wavelength "
                f"shifted by the velocities of its ion, so `coordinates_scene` "
                f"should be a grid of velocities, a "
                f"`named_arrays.AbstractDopplerPositionalVectorArray`, but it "
                f"is a `{type(coordinates).__name__}`."
            )

        for name, value in (("wavelength_line", wavelength), ("ratio_line", ratio)):
            if not isinstance(value, na.AbstractScalar):
                raise TypeError(
                    f"`{name}` should be a named array, whose axes say which "
                    f"line and ion each element is for, but it is a "
                    f"`{type(value).__name__}`."
                )

        wavelength = wavelength.explicit
        ratio = ratio.explicit

        unit_wavelength = na.unit_normalized(wavelength)
        if not unit_wavelength.is_equivalent(u.AA):
            raise TypeError(
                f"`wavelength_line` should be in units of length, but it is in "
                f"units of {unit_wavelength}."
            )
        unit_ratio = na.unit_normalized(ratio)
        if not unit_ratio.is_equivalent(u.dimensionless_unscaled):
            raise TypeError(
                f"`ratio_line` should be dimensionless, but it is in units of "
                f"{unit_ratio}."
            )

        shape_wavelength = na.shape(wavelength)
        shape_ratio = na.shape(ratio)
        axes = {
            "wavelength_line": (shape_wavelength, (axis_line,)),
            "ratio_line": (shape_ratio, (axis_ion, axis_line)),
        }
        for name, (shape, axes_expected) in axes.items():
            if set(shape) != set(axes_expected):
                raise ValueError(
                    f"`{name}` should have the axes {axes_expected}, but its "
                    f"axes are {tuple(shape)}."
                )

        num_line = shape_wavelength[axis_line]
        num_ion = shape_ion[axis_ion]
        lengths = {axis_ion: num_ion, axis_line: num_line}
        if shape_ratio != shape_ratio | lengths:
            raise ValueError(
                f"`ratio_line` should have {num_ion} elements along "
                f"{axis_ion!r}, one for each ion of the scene, and {num_line} "
                f"along {axis_line!r}, one for each line of `wavelength_line`, "
                f"but its shape is {shape_ratio}."
            )

        values_wavelength = wavelength.ndarray.to_value(u.AA)
        if not np.all(np.isfinite(values_wavelength) & (values_wavelength > 0)):
            raise ValueError("`wavelength_line` should be finite and positive.")

        values = ratio.ndarray_aligned((axis_ion, axis_line))
        values = u.Quantity(values, u.dimensionless_unscaled).value
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError("`ratio_line` should be finite, and nowhere negative.")

        # each line belongs to the one ion which it has a ratio for, and
        # every ion emits at least one line
        emits = values > 0
        count = emits.sum(axis=0)
        for line, num in enumerate(count):
            if num != 1:
                raise ValueError(
                    f"Each spectral line belongs to the one ion for which its "
                    f"ratio is not zero, but line {line} of `ratio_line` has "
                    f"{num} such ions."
                )
        silent = np.flatnonzero(~emits.any(axis=1))
        if silent.size:
            raise ValueError(
                f"Every ion of the scene emits at least one spectral line, but "
                f"ion {silent[0]} has no ratio which is not zero in `ratio_line`."
            )

        index_ion = np.argmax(emits, axis=0)

        return _Lines(
            index_ion=index_ion,
            ratio=values[index_ion, np.arange(num_line)],
            wavelength=wavelength,
        )

    @property
    def _shape_line(self) -> dict[str, int]:
        """
        The axis of the spectral lines which the instrument images, and its
        length, or an empty dictionary if the scene is one band of
        wavelengths.

        It is :attr:`axis_line` if the ions of the scene emit lines of their
        own, and otherwise :attr:`axis_ion`, since each ion is then one line.
        """
        lines = self._lines
        if lines is None:
            return self._shape_ion
        return {self.axis_line: lines.index_ion.size}

    def _per_line(self, a: Any) -> Any:
        """
        An array along the ions of the scene given to each of the spectral
        lines that they emit: the element of its ion for each line, which
        replaces the axis of the ions with that of the lines.

        An array which does not vary along the ions, and every array if each
        ion is one line, is returned as it is.

        Parameters
        ----------
        a
            The array, which can have the axis of the ions.
        """
        lines = self._lines
        if lines is None or self.axis_ion not in na.shape(a):
            return a
        index = na.ScalarArray(lines.index_ion, axes=self.axis_line)
        return a[{self.axis_ion: index}]

    def _per_ion(self, a: Any, weights: Any) -> Any:
        """
        An array along the spectral lines summed over the lines of each ion,
        each weighted, which replaces the axis of the lines with that of the
        ions.

        If each ion is one line, the array is returned as it is.

        Parameters
        ----------
        a
            The array, which has the axis of the lines.
        weights
            The weight of each line, along the axis of the lines, or one
            weight for every line.
        """
        lines = self._lines
        if lines is None:
            return a
        axis_line = self.axis_line
        result = []
        for ion in range(self._shape_ion[self.axis_ion]):
            index = np.flatnonzero(lines.index_ion == ion)
            index = na.ScalarArray(index, axes=axis_line)
            weight = weights
            if axis_line in na.shape(weights):
                weight = weights[{axis_line: index}]
            weighted = a[{axis_line: index}] * weight
            result.append(weighted.sum(axis_line))
        return na.stack(result, axis=self.axis_ion)

    @property
    def _ratio_lines(self) -> float | na.AbstractScalar:
        """
        The photons which each spectral line emits for each photon of the
        scene of its ion, along the axis of the lines, or one if each ion is
        one line.
        """
        lines = self._lines
        if lines is None:
            return 1
        return na.ScalarArray(lines.ratio, axes=self.axis_line)

    @property
    def _coordinates_lines(self) -> na.AbstractSpectralPositionalVectorArray:
        """
        The coordinates of the voxels of each spectral line: the rest
        wavelength of the line, shifted by each velocity of the scene of its
        ion, and the positions of that scene.

        If each ion is one line, these are :attr:`coordinates_scene`.
        """
        lines = self._lines
        coordinates = self.coordinates_scene
        if lines is None:
            return coordinates

        velocity = self._per_line(coordinates.velocity)
        shift = 1 + velocity / astropy.constants.c
        wavelength = shift.to(u.dimensionless_unscaled) * lines.wavelength

        return na.SpectralPositionalVectorArray(
            wavelength=wavelength,
            position=self._per_line(coordinates.position),
        )

    @property
    def _coordinates_sensor_lines(self) -> na.AbstractSpectralPositionalVectorArray:
        """
        The coordinates of the pixels of the sensor for each spectral line:
        those of :attr:`coordinates_sensor`, at the wavelengths of the line.

        If each ion is one line, these are :attr:`coordinates_sensor`.
        """
        coordinates = self.coordinates_sensor
        if self._lines is None:
            return coordinates
        return na.SpectralPositionalVectorArray(
            wavelength=self._coordinates_lines.wavelength,
            position=self._per_line(coordinates.position),
        )

    @property
    def _axis_spectral(self) -> tuple[str, ...]:
        """
        The axes that an image which is integrated along wavelength is summed
        over: that of the lines, if the scene has several, and
        :attr:`axis_wavelength`.
        """
        return (*self._shape_line, self.axis_wavelength)

    def _check_axes(self) -> None:
        """
        Check the axes which this instrument names: :attr:`axis_wavelength`
        should be the name of an axis of the wavelengths of
        :attr:`coordinates_scene` and of those of :attr:`coordinates_sensor`,
        :attr:`axis_scene_xy` the names of two axes of the positions of
        :attr:`coordinates_scene`, and :attr:`axis_sensor_xy` the names of
        two axes of the positions of :attr:`coordinates_sensor`.

        A sensor whose wavelengths are those of the scene, the same array, as
        those of :class:`OptikaInstrument` are, is not checked again, so that
        a wrong :attr:`axis_wavelength` is reported once, of the scene.

        Every method which takes a scene or images reads them through
        :meth:`_values_scene` or :meth:`_values_image`, and the matrices are
        assembled by :meth:`_operators_new`, which all call this first, so an
        instrument which names an axis wrongly raises the same error from
        each of them, which names the axis, before anything is computed
        along it.

        The names of the ions, :attr:`ion`, are checked here as well, by
        :meth:`_check_ion`, once the axes are known to be right.

        Raises
        ------
        ValueError
            If any of those is not the name of one axis, or of two, or is not
            an axis of its grid, with every one which is not.
        """
        scene = self.coordinates_scene
        sensor = self.coordinates_sensor

        wavelengths = {"coordinates_scene": scene.wavelength}
        if sensor.wavelength is not scene.wavelength:
            wavelengths["coordinates_sensor"] = sensor.wavelength

        # each field, the number of axes which it names, and the coordinates
        # of each grid which should have them
        cases = (
            ("axis_wavelength", 1, "wavelengths", wavelengths),
            ("axis_scene_xy", 2, "positions", dict(coordinates_scene=scene.position)),
            (
                "axis_sensor_xy",
                2,
                "positions",
                dict(coordinates_sensor=sensor.position),
            ),
        )

        messages = []
        for name, num, component, grids in cases:
            axis = getattr(self, name)

            named = (axis,) if num == 1 else axis
            if not (
                isinstance(named, (tuple, list))
                and len(named) == num
                and all(isinstance(ax, str) for ax in named)
            ):
                kind = "the name of an axis" if num == 1 else "the names of two axes"
                messages.append(f"`{name}` is {axis!r}, but it should be {kind}.")
                continue

            for grid, coordinates in grids.items():
                axes = tuple(na.shape(coordinates))
                missing = " or ".join(repr(ax) for ax in named if ax not in axes)
                if missing:
                    messages.append(
                        f"`{name}` is {axis!r}, but the {component} of `{grid}` "
                        f"have no axis {missing}: their axes are {axes}."
                    )

        if messages:
            raise ValueError(" ".join(messages))

        self._check_ion()

    def _check_ion(self) -> None:
        """
        Check the names of the ions of the scene, :attr:`ion`, if they are
        given: one name for each ion, along :attr:`axis_ion`, and no name
        given to two ions.

        :meth:`_check_axes` calls this, so an instrument whose ions are
        named wrongly says so from every method which takes a scene or
        images, and when its matrices are assembled.
        Assigning the names keeps the matrices, so
        :meth:`AbstractLinearInstrument._operators` calls it as well,
        whenever the matrices are asked for.

        Raises
        ------
        TypeError
            If the names are not a named array.
        ValueError
            If the scene has no axis of ions, if the names are not along
            that axis alone, one for each ion, or if two ions have the same
            name.
        """
        ion = self.ion
        if ion is None:
            return

        axis_ion = self.axis_ion
        if axis_ion is None:
            raise ValueError(
                "`ion` names the ions of the scene, but `axis_ion` is not given."
            )

        if not isinstance(ion, na.AbstractScalar):
            raise TypeError(
                f"`ion` should be a named array, whose axis says which ion "
                f"each name is for, but it is a `{type(ion).__name__}`."
            )

        shape = na.shape(ion)
        shape_ion = self._shape_ion
        if shape != shape_ion:
            raise ValueError(
                f"`ion` should have the one axis {axis_ion!r}, with "
                f"{shape_ion[axis_ion]} elements, one for each ion of the "
                f"scene, but its shape is {shape}."
            )

        # the names can be numbers with a unit, such as the rest wavelengths
        # of the ions, which are compared without it
        names = ion.explicit.ndarray
        if isinstance(names, u.Quantity):
            names = names.value
        names = names.tolist()
        repeated = sorted({repr(name) for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"`ion` should give each ion of the scene a name of its own, "
                f"but it gives {', '.join(repeated)} to more than one."
            )

    def _values_scene(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        name: str = "scene",
    ) -> na.AbstractScalar:
        """
        The values of a scene, which can be given with its coordinates.

        The coordinates of such a scene are checked here, for every method
        which takes a scene: they should be the wavelengths and the
        positions of :attr:`coordinates_scene`, to within
        :attr:`_tolerance_coordinates`, in a spectral or a Doppler vector.
        So are the axes which this instrument names, see :meth:`_check_axes`,
        whether the scene is given with its coordinates or not.

        Parameters
        ----------
        scene
            The scene, as an array of its values, or as a function of its
            coordinates.
        name
            What the error calls the scene, for a caller which knows it by
            another name.

        Raises
        ------
        ValueError
            If this instrument names an axis wrongly, see :meth:`_check_axes`,
            or if the scene is given with other coordinates than
            :attr:`coordinates_scene`.
        """
        self._check_axes()

        if not isinstance(scene, na.AbstractFunctionArray):
            return scene

        _check_coordinates(
            a=scene.inputs,
            b=self.coordinates_scene,
            tolerance=self._tolerance_coordinates,
            name=f"`{name}.inputs`",
            grid="`coordinates_scene`",
        )

        return scene.outputs

    def _values_image(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool,
        name: str = "image",
    ) -> na.AbstractScalar:
        """
        The values of images, which can be given with their coordinates.

        The coordinates of such images are checked here, for every method
        which takes images: their positions should be those of
        :attr:`coordinates_sensor`, to within :attr:`_tolerance_coordinates`.
        So should the wavelengths of images which are not integrated along
        wavelength, in a spectral or a Doppler vector.
        The wavelengths of integrated images are the edges of their band,
        and are not compared, so their coordinates can be any vector which
        has positions.
        The axes which this instrument names are checked here too, see
        :meth:`_check_axes`, whether the images are given with their
        coordinates or not.

        Parameters
        ----------
        image
            The images, as an array of their values, or as a function of
            their coordinates.
        integrate
            Whether the images are integrated along wavelength.
        name
            What the error calls the images, for a caller which knows them
            by another name.

        Raises
        ------
        ValueError
            If this instrument names an axis wrongly, see :meth:`_check_axes`,
            or if the images are given with other coordinates than those of
            :attr:`coordinates_sensor`.
        """
        self._check_axes()

        if not isinstance(image, na.AbstractFunctionArray):
            return image

        _check_coordinates(
            a=image.inputs,
            b=self.coordinates_sensor,
            tolerance=self._tolerance_coordinates,
            name=f"`{name}.inputs`",
            grid="`coordinates_sensor`",
            wavelengths=not integrate,
        )

        return image.outputs

    def _where_sensor_checked(
        self,
        shape: dict[str, int],
    ) -> None | na.AbstractScalarArray:
        """
        :attr:`where_sensor` as an explicit array, checked against the images
        that it applies to, or :obj:`None` if this instrument models every
        pixel.

        Parameters
        ----------
        shape
            The axes of the images and their lengths.

        Raises
        ------
        TypeError
            If it is not a named array of booleans.
        ValueError
            If it has an axis which is not one of the channels or of the
            sensor, or a number of elements along an axis of the images
            which is neither one nor the number that the images have, or if
            it leaves out every pixel of a channel.
        """
        where = self.where_sensor
        if where is None:
            return None

        # a plain array has no names for its axes, which say which of them
        # are those of the channels and which those of the sensor
        if not isinstance(where, na.AbstractArray) and np.ndim(where) > 0:
            raise TypeError(
                f"`where_sensor` should be a named array of booleans, which are "
                f"true for each pixel that the instrument models, but it is a "
                f"`{type(where).__name__}`, whose axes have no names."
            )

        where = na.as_named_array(where)
        if isinstance(where, na.AbstractScalarArray):
            where = where.explicit

        dtype = None
        if isinstance(where, na.AbstractScalarArray):
            dtype = np.asarray(where.ndarray).dtype
        if dtype is None or dtype.kind != "b":
            kind = f"of type `{dtype}`" if dtype is not None else "of something else"
            raise TypeError(
                f"`where_sensor` should be an array of booleans, which are true "
                f"for each pixel that the instrument models, but it is a "
                f"`{type(where).__name__}` {kind}."
            )

        axes = (*self._axis_channel, *self.axis_sensor_xy)
        for ax, num in where.shape.items():
            if ax not in axes:
                raise ValueError(
                    f"`where_sensor` has the axis {ax!r}, which is not one of the "
                    f"axes of the channels or of the sensor, {axes}."
                )
            if num not in (1, shape.get(ax, num)):
                raise ValueError(
                    f"`where_sensor` has {num} elements along {ax!r}, where the "
                    f"images have {shape[ax]}."
                )

        # a channel without a pixel to fit would have no merit, so an
        # inversion could never converge
        axis = tuple(ax for ax in self.axis_sensor_xy if ax in where.shape)
        modeled = np.any(where, axis=axis) if axis else where
        if not np.all(modeled):
            index = dict()
            if modeled.shape:
                first = np.argmax(~modeled)
                index = {ax: i.ndarray.item() for ax, i in first.items()}
            channel = f"the channel at {index}" if index else "every channel"
            raise ValueError(
                f"`where_sensor` leaves out every pixel of {channel}, where an "
                f"inversion would have nothing to fit. A channel without data "
                f"is left out of the instrument instead."
            )

        return where

    def _masked(
        self,
        a: na.AbstractScalar,
    ) -> na.AbstractScalar:
        """
        Images, or anything else with the axes of images, with zero in every
        pixel which this instrument does not model, whatever they hold there,
        and what they hold in every other pixel, see :attr:`where_sensor`.

        Images with a normal uncertainty have an uncertainty of zero in
        those pixels too.

        Parameters
        ----------
        a
            The images.
        """
        where = self._where_sensor_checked(na.shape(a))
        if where is None:
            return a

        if isinstance(a, na.NormalUncertainScalarArray):
            return dataclasses.replace(
                a,
                nominal=np.where(where, a.nominal, 0),
                width=np.where(where, a.width, 0),
            )

        return np.where(where, a, 0)

    def _operators(
        self,
        dtype: None | type = np.float64,
    ) -> None | Operators:
        """
        This instrument as a pair of sparse matrices which act on plain
        arrays, or :obj:`None` if it does not provide them.

        The inverters iterate on these, in place of :meth:`image` and
        :meth:`backproject`, if they are provided.
        If they are not, :meth:`_operators_reason` says why.

        Parameters
        ----------
        dtype
            The precision of the matrices and of the arrays they act on,
            :obj:`numpy.float64` or :obj:`numpy.float32`, or :obj:`None` for
            the precision that the matrices are kept in, which is
            :obj:`numpy.float64` if none are kept.
        """
        return None

    def _operators_reason(self, dtype: None | type = np.float64) -> None | str:
        """
        Why this instrument does not provide :meth:`_operators`,
        or :obj:`None` if it provides them.

        The reason is what is said of the instrument, such as
        ``"its sensor responds differently from pixel to pixel"``,
        for an inverter to tell why it iterates on :meth:`image` and
        :meth:`backproject` instead.

        Parameters
        ----------
        dtype
            The precision of the matrices and of the arrays they act on,
            :obj:`numpy.float64` or :obj:`numpy.float32`, or :obj:`None` for
            the precision that they are kept in, as for :meth:`_operators`.
        """
        if self._operators(dtype) is not None:
            return None

        return "it does not define any"


@dataclasses.dataclass
class AbstractLinearInstrument(
    AbstractInstrument,
):
    """
    An instrument where the forward model can be represented using
    matrix multiplication.
    """

    _operators_kept: None | tuple[np.dtype, tuple, Operators | str] = dataclasses.field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    """
    The operators of this instrument as :meth:`_operators` last assembled
    them, or the reason that it could not, with the precision they are in
    and the fields of this instrument that their factors were computed from.
    """

    @property
    @abc.abstractmethod
    def weights(
        self,
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        """
        The contribution of each voxel on the skyplane to each pixel on the
        detector.
        """

    @property
    @abc.abstractmethod
    def weights_transpose(
        self,
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        """
        The contribution of each pixel on the detector to each voxel on the
        skyplane.
        """

    @property
    def num_channel(self) -> int:

        # operators which have been assembled hold the count, and have
        # released the weights, which counting on them would compute again
        kept = self._operators_kept
        if kept is not None and isinstance(kept[2], Operators):
            return kept[2].num_channel

        shape = self.weights[0].shape

        num_channels = 1
        for ax in self._axis_channel:
            num_channels = num_channels * shape[ax]

        return num_channels

    @property
    def _fields_factors(self) -> tuple:
        """
        The fields of this instrument which the factors around the matrices
        of its operators are computed from.

        If any of them is assigned, the factors are computed again, on the
        same matrices, which are kept even if they depend on it too.
        """
        return ()

    @classmethod
    def _overridden(cls) -> bool:
        """
        Whether this class replaces any of the methods which its operators
        stand in for.

        The operators are the forward model, the noise model and the
        backprojection of the class which defines their factors,
        :meth:`_factors`, so a subclass of that class which defines any of
        those otherwise does not provide them, and is imaged, backprojected
        and inverted with its own methods.
        """
        owner = next(c for c in cls.__mro__ if "_factors" in vars(c))
        names = (
            "image",
            "backproject",
            "_image_expected",
            "_image_matrices",
            "_image_weights",
            "_backproject_matrices",
            "_backproject_weights",
            "_shot_noise",
            "weights",
            "weights_transpose",
        )
        return any(
            getattr(cls, name, None) is not getattr(owner, name, None) for name in names
        )

    def _operators(
        self,
        dtype: None | type = np.float64,
    ) -> None | Operators:
        """
        This instrument as a pair of sparse matrices which act on plain
        arrays, or :obj:`None` if it cannot be expressed as one.

        The matrices are kept, in the precision they were last asked for in,
        so they are assembled once for any number of inversions in that
        precision, and again if another is asked for.

        The matrices hold what :attr:`weights` and :attr:`weights_transpose`
        hold, in another form, and an instrument large enough for it to
        matter cannot afford both.
        They are therefore assembled from the weights a block at a time, see
        :meth:`_blocks`, without the weights of the whole instrument, and
        assembling them releases those weights if they were computed before,
        once the first block has shown that the matrices can be assembled,
        so an instrument which cannot be expressed as them keeps its weights.
        Weights which were released are computed again if they are needed.

        The factors around the matrices follow the fields of this instrument
        that they are computed from, :attr:`_fields_factors`: if any of those
        has been assigned since the operators were assembled, the factors are
        computed again, on the same matrices.
        The operators follow the pixels that it models too,
        :attr:`where_sensor`, and if those are all that has been assigned,
        they keep their factors as well as their matrices.
        The matrices themselves are kept for as long as :attr:`weights` would
        be.
        They do not depend on the names of the ions, :attr:`ion`, which are
        checked each time, see :meth:`_check_ion`, so wrong names are refused
        while the matrices which are kept stay as they are.

        A subclass which replaces a method that the operators stand in for
        does not provide them, see :meth:`_overridden`.

        If the instrument cannot be expressed as one, the reason is kept in
        place of the operators, for :meth:`_operators_reason` to give.

        Parameters
        ----------
        dtype
            The precision of the matrices and of the arrays they act on,
            :obj:`numpy.float64` or :obj:`numpy.float32`, or :obj:`None` for
            the precision that the matrices are kept in, which is
            :obj:`numpy.float64` if none are kept.
        """
        if dtype is None:
            kept = self._operators_kept
            dtype = np.float64 if kept is None else kept[0]
        dtype = np.dtype(dtype)

        if self._overridden():
            return None

        # the matrices do not depend on the names of the ions, so assigning
        # the names keeps them, and the names are checked here: before
        # matrices which are kept are given, to be exported with names which
        # nothing has checked, and before any are released
        self._check_ion()

        # the pixels which the instrument models are applied around the
        # matrices, as the factors are, for every instrument
        fields = (*self._fields_factors, self.where_sensor)

        kept = self._operators_kept
        if kept is not None and kept[0] == dtype:
            _, fields_kept, operators = kept

            if all(a is b for a, b in zip(fields, fields_kept)):
                return operators if isinstance(operators, Operators) else None

            # only the factors depend on those fields, so the matrices,
            # which are the expensive part, are kept, and so are the factors
            # if only the pixels which the instrument models have changed
            if isinstance(operators, Operators):
                pairs = zip(fields[:~0], fields_kept[:~0])
                factors = any(a is not b for a, b in pairs)
                operators = self._operators_refreshed(operators, factors=factors)
                self._operators_kept = (dtype, fields, operators)
                return operators if isinstance(operators, Operators) else None

        # matrices kept in another precision are released first, so that the
        # two never have to fit in memory together
        del kept
        self._operators_kept = None

        operators = self._operators_new(dtype)

        self._operators_kept = (dtype, fields, operators)

        return operators if isinstance(operators, Operators) else None

    def _operators_reason(self, dtype: None | type = np.float64) -> None | str:
        if self._operators(dtype) is not None:
            return None

        if self._overridden():
            name = type(self).__name__
            return f"its class, `{name}`, replaces a method which they stand in for"

        # the reason which was kept in place of the operators, in the
        # precision asked for, or in the one kept if none is
        kept = self._operators_kept
        if kept is not None and (dtype is None or kept[0] == np.dtype(dtype)):
            if isinstance(kept[2], str):
                return kept[2]

        return super()._operators_reason(dtype)

    def _operators_refreshed(
        self,
        operators: Operators,
        factors: bool,
    ) -> Operators | str:
        """
        Operators on the same matrices, with the pixels that this instrument
        models taken again from :attr:`where_sensor`, and the factors around
        the matrices computed again from the fields of this instrument if
        asked for, or the reason that the fields can no longer be expressed
        as those factors.

        Parameters
        ----------
        operators
            The operators whose matrices to keep.
        factors
            Whether to compute the factors again, or to keep those of
            `operators`, which are still those of this instrument if only the
            pixels that it models have changed.
        """
        computed = dict()
        if factors:
            computed = self._factors(
                shape_channel=operators.shape_channel,
                shape_line=operators.shape_line,
                shape_scene=operators.shape_scene,
                shape_sensor=operators.shape_sensor,
                dtype=operators.dtype,
            )
            if isinstance(computed, str):
                return computed

        where = self._where_pixels(operators.shape_images)

        return dataclasses.replace(operators, where=where, **computed)

    def _where_pixels(
        self,
        shape_images: dict[str, int],
    ) -> None | np.ndarray:
        """
        :attr:`where_sensor` as a plain array of booleans with the axes of the
        images, in order, each of length one if it does not vary along it, or
        :obj:`None` if this instrument models every pixel, which is how the
        operators of this instrument take it.

        The array is a copy, so that operators made from it do not change if
        :attr:`where_sensor` is changed in place.

        Parameters
        ----------
        shape_images
            The axes of the images and their lengths: those of the channels,
            followed by the two spatial axes of the sensor.
        """
        where = self._where_sensor_checked(shape_images)
        if where is None:
            return None

        return np.array(where.ndarray_aligned(tuple(shape_images)), dtype=bool)

    def _factors(
        self,
        shape_channel: dict[str, int],
        shape_line: dict[str, int],
        shape_scene: dict[str, int],
        shape_sensor: dict[str, int],
        dtype: np.dtype,
    ) -> str | dict[str, np.ndarray | u.UnitBase]:
        """
        The factors around the matrices of the operators of this instrument,
        and the units of the arrays they act on, as the fields of
        :class:`~ctis.instruments._operators.Operators` of the same names,
        or the reason that this instrument cannot be expressed as those
        factors, see :meth:`_operators_reason`.

        An instrument provides operators by defining this method,
        :meth:`_weights_block`, :meth:`_grids_weights` and, if
        :attr:`weights` weighs the cells of the scene, :meth:`_weights_input`.
        By default it provides none.

        Parameters
        ----------
        shape_channel
            The axes of the channels and their lengths.
        shape_line
            The axis of the spectral lines and its length, if the scene has
            several.
        shape_scene
            The axes of a scene and their lengths.
        shape_sensor
            The two spatial axes of an image and their lengths.
        dtype
            The precision of the factors.
        """
        return "it does not define any"

    def _blocks(self) -> list[dict[str, slice]]:
        """
        The blocks of :attr:`weights` which the operators of this instrument
        are assembled from, one at a time, each as the elements it holds: a
        slice along each orthogonal axis of the weights which it does not
        hold whole.

        There is one block for each wavelength of each spectral line of the
        scene, see :attr:`axis_ion`, so that the weights of every line,
        which can take as much memory again as the matrices, are never held
        at once, nor those of every wavelength of a scene of one band.
        Every block holds whole any of those axes along which this instrument
        cannot compute part of its weights without the rest, see
        :attr:`_axes_whole`.
        """
        axes_whole = self._axes_whole
        shape = self._shape_line | self._shape_wavelength
        shape = {ax: num for ax, num in shape.items() if ax not in axes_whole}
        return [
            {ax: slice(i, i + 1) for ax, i in index.items()}
            for index in na.ndindex(shape)
        ]

    @property
    def _axes_whole(self) -> tuple[str, ...]:
        """
        The axes which every block of :attr:`weights` holds whole, see
        :meth:`_blocks`, since this instrument cannot compute the part of its
        weights along them without the rest.

        Only the axes of the spectral lines and of the wavelengths of the
        scene are split into blocks, so any other axis named here changes
        nothing.
        By default there are none.
        """
        return ()

    @property
    def _shape_wavelength(self) -> dict[str, int]:
        """
        The wavelength axis of the scene and the number of its cells along
        it, which is the length of :attr:`weights` along it.
        """
        ax = self.axis_wavelength
        return {ax: na.shape(self.coordinates_scene.wavelength)[ax] - 1}

    def _weights_block(
        self,
        index: dict[str, slice],
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        """
        The elements of :attr:`weights` which a block holds, see
        :meth:`_blocks`, computed without the others.

        Parameters
        ----------
        index
            The elements of the block: a slice along each orthogonal axis of
            the weights which it does not hold whole.
        """
        raise NotImplementedError

    def _grids_weights(
        self,
        index: dict[str, slice],
    ) -> tuple[na.AbstractCartesian2dVectorArray, na.AbstractCartesian2dVectorArray]:
        """
        The vertices of the cells of the scene and of the pixels of the
        sensor which a block of :attr:`weights` was computed from, both on
        the plane of the sensor.

        Parameters
        ----------
        index
            The elements of the block, see :meth:`_weights_block`.
        """
        raise NotImplementedError

    def _weights_input(
        self,
        index: dict[str, slice],
    ) -> None | na.AbstractScalar:
        """
        The weight which a block of :attr:`weights` gives every cell of the
        scene, for each channel and each wavelength, beyond the fraction of
        the cell which lands in each pixel, or :obj:`None` if it gives none.

        The backprojection inverts this weight, as
        :func:`regridding.transpose_weights_conservative` does.

        Parameters
        ----------
        index
            The elements of the block, see :meth:`_weights_block`.
        """
        return None

    def _grids_block(
        self,
        index: dict[str, slice],
        shape_block: dict[str, int],
        shape_scene_xy: dict[str, int],
        shape_sensor: dict[str, int],
    ) -> str | tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], None | np.ndarray]:
        """
        The vertices of the cells of the scene and of the pixels of the
        sensor of a block of :attr:`weights`, and the weight which the block
        gives every cell of the scene, as the plain arrays which the
        conservative transpose of its entries is scaled by, or the reason
        that one of them cannot be expressed that way.

        Parameters
        ----------
        index
            The elements of the block, see :meth:`_weights_block`.
        shape_block
            The orthogonal axes of the weights and the length of the block
            along each.
        shape_scene_xy
            The two spatial axes of the scene and the number of cells along
            each.
        shape_sensor
            The two spatial axes of the sensor and the number of pixels
            along each.
        """
        position_scene, position_sensor = self._grids_weights(index)
        unit_position = na.unit_normalized(position_sensor.x)

        vertices_scene = vertices(
            coordinates=position_scene,
            shape=shape_block | {ax: num + 1 for ax, num in shape_scene_xy.items()},
            unit=unit_position,
        )
        vertices_sensor = vertices(
            coordinates=position_sensor,
            shape=shape_block | {ax: num + 1 for ax, num in shape_sensor.items()},
            unit=unit_position,
        )

        # grids which cannot be expressed as plain arrays of positions on the
        # sensor, such as those with an axis of their own, are left to the
        # named arrays
        for name, values in (("scene", vertices_scene), ("sensor", vertices_sensor)):
            if isinstance(values, str):
                return f"the vertices of its {name} cannot be plain arrays: {values}"

        # the weight of every cell of the scene, if the weights have one,
        # kept as it broadcasts against the voxels of the block, which is all
        # that the matrix of the backprojection needs of it
        weights_scene = self._weights_input(index)
        if weights_scene is not None:
            kwargs_weight = dict(
                a=weights_scene,
                shape=shape_block | shape_scene_xy,
                unit=u.dimensionless_unscaled,
            )
            weights_scene = aligned(**kwargs_weight)

            # and so is a weight which cannot be expressed as a plain array
            if weights_scene is None:
                reason = unaligned(**kwargs_weight)
                return f"the weight of the cells of its scene {reason}"

        return vertices_scene, vertices_sensor, weights_scene

    def _operators_new(self, dtype: np.dtype) -> Operators | str:
        """
        Assemble the operators of this instrument, see :meth:`_operators`,
        or give the reason that it cannot be expressed as them,
        see :meth:`_operators_reason`.

        Parameters
        ----------
        dtype
            The precision of the matrices and of the arrays they act on.
        """
        self._check_axes()

        axis_channel = self._axis_channel
        axis_wavelength = self.axis_wavelength
        shape_ion = self._shape_ion
        shape_line = self._shape_line
        lines = self._lines

        # the operators are assembled from weights and grids computed a block
        # at a time, and an instrument which defines the factors around them,
        # but does not compute those, is left to the named arrays
        missing = dict(
            _weights_block="it does not compute its weights a block at a time",
            _grids_weights="it does not give the grids of its weights",
        )
        for name, reason in missing.items():
            if getattr(type(self), name) is getattr(AbstractLinearInstrument, name):
                return reason

        # the first block says which axes the weights have, and how long the
        # grids they were computed from are, and it is counted below as it is
        blocks = self._blocks()
        first = self._weights_block(blocks[0])
        array, shape_grid_scene, shape_grid_sensor = first

        # an instrument which varies along any other axis, such as time,
        # is left to the named arrays
        axes = (*axis_channel, *shape_line, axis_wavelength)
        if set(array.shape) != set(axes):
            return (
                f"its weights have the axes {tuple(array.shape)}, and not those "
                f"of its channels and its wavelengths alone, {axes}"
            )

        # and so are weights in a unit of their own, which a matrix that acts
        # on plain arrays cannot carry, as the first block is enough to tell
        unit_values = unit_weights(first)
        if unit_values is not None and not unit_values.is_equivalent(
            u.dimensionless_unscaled
        ):
            return (
                "its weights are in a unit of their own, which a matrix that "
                "acts on plain arrays cannot carry"
            )

        shape_channel = {ax: array.shape[ax] for ax in axis_channel}
        shape_wavelength = self._shape_wavelength
        shape_scene_xy = {
            ax: shape_grid_scene[ax] for ax in shape_grid_scene if ax not in array.shape
        }
        shape_sensor = {
            ax: shape_grid_sensor[ax]
            for ax in shape_grid_sensor
            if ax not in array.shape
        }
        # a scene has a voxel for each ion, and the matrices one for each of
        # the lines which the ions emit
        shape_scene = shape_ion | shape_wavelength | shape_scene_xy
        shape_voxels = shape_channel | shape_line | shape_wavelength | shape_scene_xy
        shape_weights = shape_channel | shape_line | shape_wavelength
        del array

        factors = self._factors(
            shape_channel=shape_channel,
            shape_line=shape_line,
            shape_scene=shape_scene,
            shape_sensor=shape_sensor,
            dtype=dtype,
        )
        if isinstance(factors, str):
            return factors

        # checked here, before the matrices are assembled, which takes far
        # longer
        where = self._where_pixels(shape_channel | shape_sensor)

        def shape_block(index: dict[str, slice]) -> dict[str, int]:
            """
            The orthogonal axes of the weights and the length of a block
            along each.
            """
            return {
                ax: len(range(num)[index[ax]]) if ax in index else num
                for ax, num in shape_weights.items()
            }

        def grids(
            index: dict[str, slice],
        ) -> (
            str
            | tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], None | np.ndarray]
        ):
            """The grids of a block, see :meth:`_grids_block`."""
            return self._grids_block(
                index=index,
                shape_block=shape_block(index),
                shape_scene_xy=shape_scene_xy,
                shape_sensor=shape_sensor,
            )

        # the grids of the first block say whether those of every block can
        # be expressed as plain arrays, before any block is counted
        reason = grids(blocks[0])
        if isinstance(reason, str):
            return reason
        del reason

        # weights computed before, for the named arrays, are released only
        # now that the operators can be assembled, so that the matrices do not
        # have to fit in memory beside them, and an instrument which cannot
        # provide operators keeps them for the named arrays
        vars(self).pop("weights", None)
        vars(self).pop("weights_transpose", None)

        # the matrix takes a scene for each channel, rather than one shared
        # by the channels, so that its transpose gives a backprojection
        # for each channel, and it sums the images over wavelength, but not
        # over the lines, which can each have a response of their own
        shape_output = shape_channel | shape_line | {axis_wavelength: 1} | shape_sensor
        kwargs_piece = dict(
            shape_input=shape_voxels,
            shape_output=shape_output,
            shape_weights=shape_weights,
        )
        num_orthogonal = len(shape_weights)
        builder = regridding.RegridderBuilder(
            shape_input=tuple(shape_voxels.values()),
            shape_output=tuple(shape_output.values()),
            axis_input=tuple(range(num_orthogonal, len(shape_voxels))),
            axis_output=tuple(range(num_orthogonal, len(shape_output))),
            shape_weights=tuple(shape_weights.values()),
            conservative=True,
            dtype=dtype,
        )

        # the first pass counts the entries of every block, and the second
        # computes each block again, with its grids, and places them, so
        # that the weights of no more than one block are held at once.
        # The first also sums what each line brings to the sensors, which
        # weighs the lines of an ion against each other in its backprojection
        flux = np.zeros(math.prod(shape_line.values()))
        for index in blocks:
            weights = self._weights_block(index) if first is None else first
            first = None
            builder.count(*piece(weights, index=index, **kwargs_piece))
            if lines is not None:
                add_flux(flux, weights, index=index, axis_line=self.axis_line)
            del weights

        for index in blocks:
            weights = self._weights_block(index)
            grids_block = grids(index)
            if isinstance(grids_block, str):
                raise ValueError(
                    f"the block {index} of the weights cannot be assembled, "
                    f"though the first block could: {grids_block}"
                )
            vertices_scene, vertices_sensor, weights_scene = grids_block
            builder.place(
                *piece(weights, index=index, **kwargs_piece),
                coordinates_input=vertices_scene,
                coordinates_output=vertices_sensor,
                weights_input=weights_scene,
            )
            del weights, grids_block, vertices_scene, vertices_sensor, weights_scene

        forward, backward = builder.build()

        # a dimensionless unit of the weights, such as a percentage, is folded
        # into the entries of the matrix, which acts on plain arrays
        forward = dimensionless(forward)

        kwargs_lines = dict()
        if lines is not None:
            kwargs_lines = dict(
                index_line=lines.index_ion,
                ratio=lines.ratio,
                blend=blend_lines(flux, lines.index_ion, lines.ratio),
            )

        return Operators(
            forward=forward,
            backward=backward,
            shape_channel=shape_channel,
            shape_scene=shape_scene,
            shape_sensor=shape_sensor,
            shape_line=shape_line,
            where=where,
            **kwargs_lines,
            **factors,
        )

    @property
    def _volume_scene(self) -> na.AbstractScalar:
        """
        The volume of each voxel in :attr:`coordinates_scene`.
        """
        # `.spectral_positional` accepts a Doppler scene (as used by
        # `IdealInstrument`), which does not implement `volume_cell` directly.
        coords = self.coordinates_scene.spectral_positional

        return coords.volume_cell((self.axis_wavelength, *self.axis_scene_xy))

    @property
    def _volume_lines(self) -> na.AbstractScalar:
        """
        The volume of each voxel of each line of the scene, which is
        :attr:`_volume_scene` if each ion is one line.
        """
        coords = self._coordinates_lines.spectral_positional

        return coords.volume_cell((self.axis_wavelength, *self.axis_scene_xy))

    def _summed_lines(self, a: na.AbstractScalar) -> na.AbstractScalar:
        """
        Images of each spectral line summed into those of each ion, with the
        variances of an uncertain image added.

        Parameters
        ----------
        a
            The images of each line, along the axis of the lines.
        """
        if isinstance(a, na.AbstractUncertainScalarArray):
            nominal = self._per_ion(a.nominal, weights=1)
            width = np.sqrt(self._per_ion(np.square(a.width), weights=1))
            return na.NormalUncertainScalarArray(nominal=nominal, width=width)
        return self._per_ion(a, weights=1)

    @property
    def _energy_per_photon(self) -> u.Quantity | na.AbstractScalar:
        """
        The energy per photon for each wavelength of the scene.

        If the ions of the scene emit lines of their own, it is the energy
        which the lines of an ion emit for each photon of its scene.
        """

        h = astropy.constants.h
        c = astropy.constants.c

        if self._lines is None:
            w = self.coordinates_scene.wavelength.cell_centers(self.axis_wavelength)
            return h * c / w / u.photon

        w = self._coordinates_lines.wavelength.cell_centers(self.axis_wavelength)
        energy = h * c / w / u.photon

        return self._per_ion(energy, weights=self._ratio_lines)

    def _collapse_wavelength(
        self,
        coordinates: na.AbstractSpectralPositionalVectorArray,
    ) -> na.AbstractSpectralPositionalVectorArray:
        """
        Collapse the wavelength coordinates of an image to the band edges,
        which are the coordinates of an image integrated along the wavelength
        axis, and over the ions and the lines of the scene, whichever of
        those the coordinates have.

        Parameters
        ----------
        coordinates
            The coordinates of the image before it is integrated.
        """
        shape = na.shape(coordinates.wavelength)
        axes = (self.axis_ion, self.axis_line, self.axis_wavelength)
        axis = tuple(ax for ax in axes if ax is not None and ax in shape)

        return coordinates.replace(
            wavelength=na.stack(
                arrays=[
                    coordinates.wavelength.min(axis),
                    coordinates.wavelength.max(axis),
                ],
                axis=self.axis_wavelength,
            )
        )

    def _image_expected(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The photons that a scene sends to every pixel at each wavelength,
        before they are counted: without noise, and negative wherever the
        scene makes them so.

        The forward model is linear up to this point.

        Parameters
        ----------
        scene
            The spectral radiance of the observed scene.
        """

        scene = self._values_scene(scene)

        values_input = scene * self._volume_scene

        values_input = values_input / self._energy_per_photon

        values_input = values_input.to(u.photon)

        # the photons which each line of each ion emits
        if self._lines is not None:
            values_input = self._per_line(values_input) * self._ratio_lines

        values_output = na.regridding.regrid_from_weights(
            *self.weights,
            values_input=values_input,
        )

        return na.FunctionArray(
            inputs=self._coordinates_sensor_lines,
            outputs=values_output,
        )

    @property
    def _blend(self) -> na.AbstractScalar:
        """
        The weight of each spectral line in the backprojection of its ion,
        along the axis of the lines, see
        :attr:`~ctis.instruments._operators.Operators.blend`, from
        :attr:`weights`.
        """
        lines = self._lines
        flux = np.zeros(lines.index_ion.size)
        add_flux(flux, self.weights, index=dict(), axis_line=self.axis_line)
        blend = blend_lines(flux, lines.index_ion, lines.ratio)
        return na.ScalarArray(blend, axes=self.axis_line)

    def _blended(
        self,
        values: na.AbstractScalar,
        gain: float | na.AbstractScalar = 1,
    ) -> na.AbstractScalar:
        r"""
        The backprojections of the spectral lines of the scene blended into
        those of their ions, in photons of the scene.

        The backprojection of an ion is :math:`\sum_l \alpha_l B_l`, the sum
        of those of its lines, each times its weight, see :attr:`_blend`,
        divided by :math:`\sum_l \alpha_l r_l g_l`, so that a scene of
        :math:`P` photons gives :math:`P` back, which :math:`r_l` is the
        ratio of the line and :math:`g_l` the signal of each of its photons.

        Parameters
        ----------
        values
            The backprojection of each line, in units of the signal, along
            the axis of the lines.
        gain
            The signal of each photon of each line, along the axis of the
            lines if it differs between them.
        """
        blend = self._blend
        ratio = self._ratio_lines
        summed = self._per_ion(values, weights=blend)
        normal = self._per_ion(ratio * gain, weights=blend)
        return summed / normal

    def image(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        noise: bool = True,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        # this low-level forward model always returns the per-wavelength photons;
        # integration over wavelength (and any conversion to electrons) is done
        # by the concrete subclass's `image`.

        result = self._image_expected(scene)

        # the photons counted at a wavelength cannot be negative
        values_output = np.maximum(result.outputs, 0)

        if noise:
            values_output = na.random.poisson(values_output)

        return na.FunctionArray(
            inputs=result.inputs,
            outputs=values_output,
        )

    def backproject(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:

        return self._backproject_photons(image, integrate=integrate)

    def _backproject_photons(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        gain: float | na.AbstractScalar = 1,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The backprojection of :meth:`backproject`, from images of each
        line which are counted in units of `gain` for each photon.

        Parameters
        ----------
        image
            The images captured by this instrument.
        integrate
            Whether the image is integrated along the wavelength axis.
        gain
            The signal of each photon of each line, if the ions of the scene
            emit lines of their own, see :meth:`_blended`, by which those
            images are divided, after the lines of each ion are blended.
        """
        image = self._values_image(image, integrate=integrate)

        coordinates = self.coordinates_scene
        lines = self._lines

        # an integrated image is spread evenly over the wavelengths of every
        # ion, so that the backprojection conserves its total
        num_wavelength = coordinates.wavelength.shape[self.axis_wavelength] - 1
        num_wavelength = num_wavelength * math.prod(self._shape_ion.values())

        values_input = image

        if integrate:
            values_input = values_input / num_wavelength
        elif lines is not None:
            # the image of each wavelength of an ion is that of each of its
            # lines at that wavelength
            values_input = self._per_line(values_input)

        values_output = na.regridding.regrid_from_weights(
            *self.weights_transpose,
            values_input=values_input,
        )

        if lines is not None:
            values_output = self._blended(values_output, gain=gain)

        values_output = values_output * self._energy_per_photon

        values_output = values_output.to(u.erg)

        values_output = values_output / self._volume_scene

        return na.FunctionArray(
            inputs=coordinates,
            outputs=values_output,
        )

    def snr(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
    ) -> na.AbstractScalar:

        # the images of every pixel of the scene alone are read off the
        # matrix of the forward model, in whichever precision the matrices
        # are kept in, since another precision would assemble them again
        operators = self._operators(None)
        if operators is None:
            raise ValueError(
                "The signal-to-noise ratio is computed from the instrument as "
                "a pair of sparse matrices, which this instrument does not "
                "provide."
            )

        scene = self._values_scene(scene)

        scene = na.as_named_array(scene)
        if not isinstance(scene, na.AbstractScalarArray):
            raise ValueError(
                f"The scene should be an array of scalars, but it is a "
                f"`{type(scene).__name__}`."
            )

        # a scene in units of energy, for operators which take a scene in
        # photons, is divided by the energy of the photons of each voxel,
        # if the operators have it, as an inversion divides its first guess
        unit = na.unit_normalized(scene)
        unit_scene = operators.unit_scene
        units = f"{unit_scene}"
        energy = None
        if not unit.is_equivalent(unit_scene):
            energy = operators.energy
            if energy is not None:
                unit_scene = unit_scene * operators.unit_energy
                units = f"{units}, or of {unit_scene}"
        if not unit.is_equivalent(unit_scene):
            raise ValueError(
                f"The scene is in units of {unit}, but the sparse matrices of "
                f"this instrument take a scene in units of {units}."
            )

        # every other axis of the scene is an axis of the frames
        shape_scene = operators.shape_scene
        shape_frames = frames(
            shape=na.shape(scene),
            shape_own=shape_scene,
            shape_other=operators.shape_images,
        )
        values = None
        if shape_frames is not None:
            values = framed(
                a=scene,
                shape=shape_scene,
                shape_frames=shape_frames,
                unit=unit_scene,
                dtype=operators.dtype,
            )
        if values is None:
            raise ValueError(
                f"The scene should have the axes of `coordinates_scene`, "
                f"{shape_scene}, and any axes of its own beyond those which "
                f"are not axes of the images, but its axes are "
                f"{na.shape(scene)}."
            )
        if energy is not None:
            values = values / energy

        # a voxel cannot send less than no light
        result = operators.snr(np.maximum(values, 0))

        axes = tuple(ax for ax in shape_scene if ax != self.axis_wavelength)
        result = result.reshape(result.shape[:~0] + tuple(shape_frames.values()))

        return na.ScalarArray(result, axes=(*axes, *shape_frames))

    def matrices(
        self,
        dtype: type = np.float64,
        backward: bool = True,
        axes_scene: None | tuple[str, ...] = None,
        axes_sensor: None | tuple[str, str] = None,
    ) -> InstrumentMatrices:
        """
        This instrument as a pair of sparse matrices, with its noise model
        and its grids, for codes other than :mod:`ctis` to use.

        The matrices are those which the inverters iterate on, with the
        factors around them folded into their entries, as :mod:`scipy`
        arrays in compressed sparse row form, see
        :class:`~ctis.instruments.InstrumentMatrices`.
        Their images are those of :meth:`image` for a scene which is nowhere
        negative, and their backprojection is that of :meth:`backproject`.
        :meth:`~ctis.instruments.InstrumentMatrices.save` saves them to a
        file which any language with a library for HDF5 can read.

        A scene and the images are flattened in row-major order, the last
        axis varying fastest.
        The axes of the channels come first in the images, in the order of
        :attr:`axis_channel`, and the axis of the ions first in a scene, so
        that the images of each channel, and the voxels of each ion, are
        contiguous.

        Each ion is one spectral line in the matrices.
        An instrument whose ions emit lines of their own, see
        :attr:`axis_line`, cannot be expressed this way yet.
        `axes_sensor` and `axes_scene` give the order of the axes after
        them, for code which flattens its own arrays in another order.

        If the sensor of this instrument blurs its images, as that of an
        :class:`OptikaInstrument` whose charge diffuses does, the blur is
        folded into both matrices, so that they are the whole model and
        another code has nothing to apply beside them.
        The inverters apply the blur beside their matrices instead, since a
        voxel has an entry here for every pixel which the blur spreads its
        light into: these matrices have several times the entries of those
        which the inverters iterate on, and up to as many times as the
        kernel of the blur has pixels, 81 for a kernel of 9 by 9.
        An instrument which is inverted here can therefore be too large to
        be expressed this way.

        If nothing has assembled the matrices of this instrument in `dtype`
        yet, this does, as an inversion would, and they are kept for the
        next one, in place of any kept in the other precision.

        Parameters
        ----------
        dtype
            The precision of the entries of the matrices,
            :obj:`numpy.float64` or :obj:`numpy.float32`.
        backward
            Whether to include the matrix of the backprojection, which has
            as many entries as that of the forward model.
            An inversion which only needs the forward model and its exact
            transpose, such as one by gradient descent, can leave it out.
        axes_scene
            The order of the axes of a scene after the axis of its ions, if
            it has several: :attr:`axis_wavelength` and the two
            axes of :attr:`axis_scene_xy`, each once, in any order.
            It orders the columns of the forward matrix, and the rows of the
            backprojection after the axes of the channels.
            If :obj:`None`, they are in that order.
        axes_sensor
            The order of the axes of the images after those of the channels:
            the two axes of :attr:`axis_sensor_xy`, in either order.
            It orders the rows of the forward matrix and the columns of the
            backprojection.
            If :obj:`None`, they are in the order of :attr:`axis_sensor_xy`.

        Raises
        ------
        ValueError
            If `axes_scene` or `axes_sensor` does not hold each of the axes
            it orders once.
        ValueError
            If the ions of this instrument emit spectral lines of their own,
            see :attr:`axis_line`.
        ValueError
            If this instrument cannot be expressed as a pair of sparse
            matrices.

        Examples
        --------

        Express a small ideal instrument as a pair of :mod:`scipy` sparse
        matrices.

        .. jupyter-execute::

            import numpy as np
            import scipy.io
            import scipy.sparse
            import astropy.units as u
            import named_arrays as na
            import ctis

            # Define a small ideal instrument with two channels.
            wavelength_rest = 171 * u.AA
            velocity = na.linspace(-100, 100, axis="wavelength", num=5) * u.km / u.s
            coordinates_scene = na.DopplerPositionalVectorArray.from_velocity(
                velocity=velocity,
                wavelength_rest=wavelength_rest,
                position=na.Cartesian2dVectorLinearSpace(
                    start=-8 * u.arcsec,
                    stop=8 * u.arcsec,
                    axis=na.Cartesian2dVectorArray("scene_x", "scene_y"),
                    num=17,
                ),
            )
            coordinates_sensor = na.DopplerPositionalVectorArray.from_velocity(
                velocity=velocity,
                wavelength_rest=wavelength_rest,
                position=na.Cartesian2dVectorArray(
                    x=na.arange(0, 25, axis="sensor_x") * u.pix,
                    y=na.arange(0, 17, axis="sensor_y") * u.pix,
                ),
            )
            angle = na.linspace(0, 180, axis="channel", num=2, endpoint=False) * u.deg
            instrument = ctis.instruments.IdealInstrument(
                area_effective=1 * u.cm**2,
                timedelta_exposure=1 * u.s,
                plate_scale=1 * u.arcsec / u.pix,
                dispersion=50 * u.mAA / u.pix,
                angle=angle,
                wavelength_ref=wavelength_rest,
                position_ref=na.Cartesian2dVectorArray(12, 8) * u.pix,
                coordinates_scene=coordinates_scene,
                coordinates_sensor=coordinates_sensor,
                channel=angle,
                axis_channel="channel",
                axis_wavelength="wavelength",
                axis_scene_xy=("scene_x", "scene_y"),
                axis_sensor_xy=("sensor_x", "sensor_y"),
            )

            # Express the instrument as a pair of sparse matrices.
            matrices = instrument.matrices()

            # The matrix of the forward model is a scipy sparse array.
            matrices.forward

        Flatten a scene into a vector, in the unit of the scene of the
        matrices and with its axes in the order of
        :attr:`~ctis.instruments.InstrumentMatrices.shape_scene`, and image it
        with the matrix of the forward model.
        These are the images which :meth:`image` computes, flattened, to
        within rounding.

        .. jupyter-execute::

            scene = ctis.scenes.gaussians(instrument.coordinates_scene)

            x = scene.outputs.ndarray_aligned(tuple(matrices.shape_scene))
            x = x.to_value(matrices.unit_scene).reshape(-1)

            y = matrices.forward @ x

            images = instrument.image(scene, noise=False)
            images = images.outputs.ndarray_aligned(tuple(matrices.shape_images))
            images = images.to_value(matrices.unit_images).reshape(-1)

            np.abs(y - images).max() / images.max()

        Code which flattens its arrays with :math:`x` varying fastest, as
        IDL and MATLAB flatten an array indexed ``[x, y, wavelength]``,
        gives the axes in the reverse of that order.

        .. jupyter-execute::

            matrices_yx = instrument.matrices(
                axes_scene=("wavelength", "scene_y", "scene_x"),
                axes_sensor=("sensor_y", "sensor_x"),
            )

            x = scene.outputs.ndarray_aligned(tuple(matrices_yx.shape_scene))
            x = x.to_value(matrices_yx.unit_scene).reshape(-1)

            y = matrices_yx.forward @ x

            images = instrument.image(scene, noise=False)
            images = images.outputs.ndarray_aligned(tuple(matrices_yx.shape_images))
            images = images.to_value(matrices_yx.unit_images).reshape(-1)

            np.abs(y - images).max() / images.max()

        Save each matrix to a file of :mod:`scipy`'s own, which
        :func:`scipy.sparse.load_npz` reads back.
        Such a file holds the matrix alone, without the noise model, the grids
        or the units.

        .. jupyter-execute::

            scipy.sparse.save_npz("forward.npz", matrices.forward)
            scipy.sparse.save_npz("backward.npz", matrices.backward)

            scipy.sparse.load_npz("forward.npz")

        Save both matrices to a MATLAB file with :func:`scipy.io.savemat`,
        which MATLAB loads as sparse matrices.
        The version of the format which it writes holds no variable larger than
        2 GB.

        .. jupyter-execute::

            scipy.io.savemat(
                "instrument.mat",
                dict(A=matrices.forward, B=matrices.backward),
            )

        To keep the noise model, the grids and the units with the matrices,
        save them all to one HDF5 file with
        :meth:`~ctis.instruments.InstrumentMatrices.save`, which
        :doc:`/formats/instrument-matrices` describes, and which
        :doc:`/tutorials/export` reads with :mod:`h5py` and :mod:`scipy`
        alone.

        .. jupyter-execute::

            matrices.save("instrument.h5")

        .. jupyter-execute::
            :hide-code:
            :hide-output:

            import pathlib

            for path in ["forward.npz", "backward.npz", "instrument.mat", "instrument.h5"]:
                pathlib.Path(path).unlink()
        """
        # the order of the axes is checked before anything is assembled
        axes_scene_default = (self.axis_wavelength, *self.axis_scene_xy)
        axes_sensor_default = tuple(self.axis_sensor_xy)
        if axes_scene is None:
            axes_scene = axes_scene_default
        if axes_sensor is None:
            axes_sensor = axes_sensor_default
        for name, axes, axes_default in (
            ("axes_scene", axes_scene, axes_scene_default),
            ("axes_sensor", axes_sensor, axes_sensor_default),
        ):
            if isinstance(axes, str) or sorted(axes) != sorted(axes_default):
                raise ValueError(
                    f"`{name}` should hold each of the axes {axes_default} once, "
                    f"in any order, but it is {axes!r}."
                )
        axes_scene = tuple(axes_scene)
        axes_sensor = tuple(axes_sensor)

        # the matrices keep the lines of an ion apart, each with its own
        # ratio, which the format of the matrices has no place for
        if self._lines is not None:
            raise ValueError(
                f"An instrument whose ions emit spectral lines of their own, "
                f"along `axis_line` ({self.axis_line!r}), cannot be expressed "
                f"as a pair of sparse matrices for other codes yet: the "
                f"columns of the forward matrix would be the voxels of the "
                f"lines, not those of the ions of a scene."
            )

        operators = self._operators(dtype)
        if operators is None:
            reason = self._operators_reason(dtype)
            raise ValueError(
                f"This instrument cannot be expressed as a pair of sparse "
                f"matrices: {reason}."
            )

        # the axes of the channels and of the ions stay first
        shape_channel = operators.shape_channel
        shape_scene = operators.shape_scene
        shape_images = operators.shape_images
        axes_scene = tuple(operators.shape_line) + axes_scene
        axes_images = tuple(shape_channel) + axes_sensor

        # copies of the factors of the operators, which are kept for the
        # inverters, so that changing the matrices in place leaves them be,
        # with their axes in the order of the matrices, and the pixels which
        # the instrument models, for every pixel if it models them all
        where = operators.where
        if where is None:
            where = np.ones((1,) * len(shape_images), dtype=bool)
        where = transposed(where, shape_images, axes_images)

        variance_read = operators.variance_read
        variance_read = transposed(variance_read, shape_images, axes_images)

        energy = operators.energy
        if energy is not None:
            energy = transposed(energy[..., 0], shape_scene, axes_scene)

        # what the matrices were computed from, which is saved with them
        created = datetime.datetime.now(datetime.timezone.utc)
        metadata = dict(
            instrument=f"{type(self).__module__}.{type(self).__qualname__}",
            created=created.isoformat(timespec="seconds"),
        )
        for package in ("ctis", "named-arrays", "optika", "regridding"):
            metadata[package] = package_version(package)

        matrix_backward = None
        if backward:
            matrix_backward = fold_backward(operators, axes_scene, axes_sensor)

        return InstrumentMatrices(
            forward=fold_forward(operators, axes_scene, axes_sensor),
            backward=matrix_backward,
            vmr=operators.vmr.copy(),
            variance_read=variance_read,
            where=where,
            shape_channel=dict(shape_channel),
            shape_scene={ax: shape_scene[ax] for ax in axes_scene},
            shape_sensor={ax: operators.shape_sensor[ax] for ax in axes_sensor},
            unit_scene=operators.unit_scene,
            unit_images=operators.unit_images,
            coordinates_scene=self.coordinates_scene.spectral_positional,
            position_sensor=self.coordinates_sensor.position,
            channel=self.channel,
            shape_line=dict(operators.shape_line),
            energy=energy,
            metadata=metadata,
            ion=self.ion,
        )


@dataclasses.dataclass
class IdealInstrument(
    AbstractLinearInstrument,
):
    """
    An idealized CTIS instrument model.

    This ideal instrument is characterized by an effective area,
    exposure time, plate scale and dispersion magnitude/angle.

    It has no distortion or vignetting, and it considers only photon shot
    noise and read noise.  It may have a point-spread function, :attr:`psf`.

    The images and the backprojections which are integrated along the
    wavelength axis are computed with a pair of sparse matrices, which are
    assembled from :attr:`weights` the first time they are needed, one
    wavelength at a time, and which are the matrices that the inverters
    iterate on.
    The matrix of the forward model sums the photons over wavelength, so the
    shot noise of an image is drawn once for each pixel, from the photons
    expected there at all wavelengths together.
    A sum of independent Poisson variables is itself a Poisson variable, so
    this is the distribution that a draw for each wavelength would have.

    With `integrate` set to :obj:`False`, or if the instrument cannot be
    expressed as a pair of matrices, the images and the backprojections are
    computed from :attr:`weights` and :attr:`weights_transpose` instead, one
    wavelength at a time, with the shot noise drawn for each wavelength,
    which is slower.
    An instrument cannot be expressed as a pair of matrices if its
    :attr:`quantum_yield` varies along :attr:`axis_wavelength` or across the
    sensor, or if it varies along an axis of its own, such as time.
    The quantum yield can be different for each channel, and for each
    ion of a scene which has several, :attr:`axis_ion`.
    Neither can a subclass which replaces :meth:`image`, :meth:`backproject`
    or one of the methods they are built from, which is left to its own
    methods.

    The photons expected in a pixel are kept from being negative once they
    are summed over wavelength, so the forward model is linear up to the
    point where the photons are counted, and a scene which is negative
    somewhere can cancel the light of one wavelength with that of another.
    The exception is an image with noise which is computed from
    :attr:`weights`: its photons are drawn for each wavelength, and each
    wavelength is kept from being negative before it is drawn.
    """

    area_effective: u.Quantity | na.AbstractScalar
    r"""
    The effective area of the instrument aperture in units equivalent to
    :math:`\text{cm}^2`.
    """

    timedelta_exposure: u.Quantity | na.AbstractScalar
    r"""
    The exposure time of the instrument in units equivalent to :math:`\text{s}`.
    """

    plate_scale: u.Quantity | na.AbstractScalar | na.Cartesian2dVectorArray
    r"""
    The spatial scale of the image on the sensor in units equivalent to
    :math:`\text{arcsec} \,\text{pix}^-1`
    """

    dispersion: u.Quantity | na.AbstractScalar
    r"""
    The magnitude of the spectral dispersion in units equivalent to 
    :math:`\text{m \AA} \,\text{pix}^-1`.
    """

    angle: u.Quantity | na.AbstractScalar
    """
    The angle of the dispersion direction with respect to the scene.
    """

    wavelength_ref: u.Quantity | na.AbstractScalar
    """
    The reference wavelength at which the center of the FOV lands at :attr:`position_ref`
    """

    position_ref: u.Quantity | na.AbstractScalar | na.Cartesian2dVectorArray
    """
    The position on the sensor where center of the FOV lands at the reference
    wavelength.
    """

    coordinates_scene: na.AbstractSpectralPositionalVectorArray = dataclasses.MISSING
    """
    A grid of wavelength and position coordinates on the skyplane
    which will be used to construct the inverted scene.

    Normally the pitch of this grid is chosen to be the average
    plate scale of the instrument.
    """

    coordinates_sensor: na.AbstractSpectralPositionalVectorArray = dataclasses.MISSING
    """
    A grid of wavelength and position coordinates on the sensor plane.
    """

    channel: str | na.AbstractScalar = dataclasses.MISSING
    """
    Human-readable name of each independent CTIS channel.
    """

    axis_channel: str | tuple[str, ...] = dataclasses.MISSING
    """
    The logical axis or axes of this instrument corresponding to
    the different dispersion magnitudes and angles.
    """

    axis_wavelength: str = dataclasses.MISSING
    """
    The logical axis of :attr:`coordinates_scene` and :attr:`coordinates_sensor`
    that corresponds to changing wavelength coordinate.
    """

    axis_scene_xy: tuple[str, str] = dataclasses.MISSING
    """
    The logical axes of :attr:`coordinates_scene` corresponding to
    changing position coordinate.
    """

    axis_sensor_xy: tuple[str, str] = dataclasses.MISSING
    """
    The logical axes of :attr:`coordinates_sensor` corresponding to
    changing position coordinate.
    """

    quantum_yield: u.Quantity | na.AbstractScalar = 1 * u.electron / u.photon
    r"""
    The number of electrons generated in the sensor per incident photon, in
    units equivalent to :math:`\text{electron} \, \text{photon}^{-1}`.

    For this idealized instrument the quantum yield is a constant, so it can be
    applied after integrating over wavelength.
    """

    read_noise: u.Quantity | na.AbstractScalar = 0 * u.electron
    """
    The standard deviation of the Gaussian read noise added to each pixel
    once per readout (after integrating over wavelength), in electrons.
    """

    psf: None | na.AbstractScalar = None
    r"""
    The point-spread function of the instrument on the sensor, or :obj:`None`
    (the default) for none.

    It is the fraction of the light landing in a pixel which reaches each of
    the pixels around it, so it is the point-spread function convolved with a
    pixel twice, once for the pixel the light lands in and once for the pixel
    it is collected in.
    Its axes :attr:`axis_psf_xy` run along :attr:`axis_sensor_xy`, and are
    centered on the element at index :math:`\lfloor n / 2 \rfloor`.
    Any other axis is broadcast by name: :attr:`axis_channel` or
    :attr:`axis_wavelength` give a point-spread function for each channel or
    wavelength, and :attr:`axis_sensor_xy` one which varies across the sensor.

    The point-spread function is folded into :attr:`weights` with
    :func:`named_arrays.regridding.convolve_weights`, so :meth:`image` blurs the
    scene by it and :meth:`backproject`, the transpose, accounts for it too.
    """

    axis_psf_xy: tuple[str, str] = ("psf_x", "psf_y")
    """
    The logical axes of :attr:`psf` which run along :attr:`axis_sensor_xy`.
    """

    axis_ion: None | str = None
    """
    The logical axis of :attr:`coordinates_scene` and
    :attr:`coordinates_sensor` which separates the ions of the scene, or
    :obj:`None` (the default) if the scene is one band of wavelengths.

    Each ion has its own wavelengths along :attr:`axis_wavelength`, the same
    number for every ion, and all the ions are imaged onto the same
    sensors.
    An image which is integrated along wavelength is therefore summed over
    the ions too, and the backprojection of one is spread over the
    wavelengths of every ion.
    The :attr:`quantum_yield` can be different for each ion.
    """

    axis_line: None | str = None
    """
    The logical axis of :attr:`wavelength_line` and :attr:`ratio_line` which
    separates the spectral lines that the ions of the scene emit, or
    :obj:`None` (the default) if each ion is one line, at the wavelengths of
    the scene.

    The three are given together.
    The :attr:`quantum_yield` can then be different for each line.
    """

    wavelength_line: None | u.Quantity | na.AbstractScalar = None
    r"""
    The rest wavelength of each spectral line that the ions of the scene
    emit, along :attr:`axis_line`, or :obj:`None` (the default) if each ion
    is one line, at the wavelengths of the scene.

    The scene of an ion is then the spectrum of its velocities, and each of
    its lines images that spectrum at its own wavelengths: the rest
    wavelength of the line shifted by each velocity, :math:`(1 + v / c)
    \lambda_0`.
    So the scene is given on a grid of velocities, as a
    :class:`~named_arrays.AbstractDopplerPositionalVectorArray`, and the
    lines of an ion have the same intensity ratio at every velocity, which
    those of one ion, whose ratio does not depend on the plasma, have.
    """

    ratio_line: None | na.AbstractScalar = None
    r"""
    The photons which each spectral line emits for each photon of the scene
    of each ion, with the axes :attr:`axis_ion` and :attr:`axis_line`, or
    :obj:`None` (the default) if each ion is one line.

    A line belongs to the one ion for which its ratio is not zero, and every
    ion emits at least one line.
    The scene of an ion is in the units of the photons of a line whose ratio
    is one, or of the photons of all its lines together if its ratios sum to
    one, and a photon of the scene has the energy which its lines emit for
    it.

    :meth:`image` sums the images of the lines of each ion.
    :meth:`backproject` blends the backprojections of the lines of an ion
    as the matrices do, see
    :attr:`~ctis.instruments._operators.Operators.blend`: each line is
    weighted by its share of the photons of the ion which reach the sensors,
    :math:`\alpha_l = r_l \Phi_l / \sum_m r_m \Phi_m`, where :math:`r_l` is
    its ratio and :math:`\Phi_l` the sum of its weights, before the signal
    is turned into photons.

    The matrices and the factors around them are those of the ratios when
    they were assembled, and a new instrument, such as one which
    :func:`dataclasses.replace` makes, assembles its own.
    """

    where_sensor: None | na.AbstractScalarArray = None
    r"""
    The pixels of the sensor which this instrument models, as an array of
    booleans which is true for each of them, or :obj:`None` (the default)
    for every pixel.

    A pixel which it does not model, such as one which something outside the
    model shades, has no part in an inversion.
    :meth:`image` gives it no light and no noise, so the images are zero
    there, with an uncertainty of zero, and :meth:`backproject` takes
    nothing from it, whatever the images hold there, not a number included.
    So :class:`~ctis.inverters.MartInverter` leaves it out of the mean
    :math:`\chi^2`, as it leaves out any pixel without noise, and out of the
    correlation of the residual.

    It has the two axes of :attr:`axis_sensor_xy`, and those of
    :attr:`axis_channel` if it differs from one channel to another, and it
    is the same along any of those which it does not have.
    It can have no other axis: an image is summed over the wavelengths and
    the spectral lines of the scene, and every frame of an inversion is
    imaged by the same instrument.

    It cannot leave out every pixel of a channel, where an inversion would
    have nothing to fit: a channel without data is left out of the
    instrument instead.

    Assigning it keeps the matrices which this instrument has assembled, and
    the factors around them, but a new instrument, such as one which
    :func:`dataclasses.replace` makes, assembles its own.
    """

    ion: None | na.AbstractScalar = None
    """
    Human-readable name of each ion of the scene, along :attr:`axis_ion`,
    or :obj:`None` (the default) if the ions are not named.

    The names change nothing which this instrument computes.
    They say which ion each element of a scene is along :attr:`axis_ion`,
    such as each element of the solution of an inversion, so no two ions
    have the same name.

    Assigning them keeps the matrices which this instrument has assembled.
    """

    @property
    def _fields_factors(self) -> tuple:
        """
        The fields of this instrument which the factors around the matrices
        of its operators are computed from, and which the matrices do not
        depend on.
        """
        return (
            self.area_effective,
            self.timedelta_exposure,
            self.quantum_yield,
            self.read_noise,
        )

    def _shot_noise(self, image: na.ScalarArray) -> na.ScalarArray:
        """
        The width of the photon shot noise of an image of each line, in the
        electrons of the image.

        Parameters
        ----------
        image
            The electrons expected of each line.
        """
        quantum_yield = self._per_line(self.quantum_yield)
        photons = image / quantum_yield
        uncertainty = np.sqrt(photons.to_value(u.ph)) * u.ph
        return uncertainty * quantum_yield

    def distortion(self, coordinates: na.SpectralPositionalVectorArray):
        """
        A linear mapping between skyplane coordinates and sensor coordinates.

        Parameters
        ----------
        coordinates
            Grid of spatial/spectral coordinates on the skyplane.
        """
        unit_wavelength = coordinates.wavelength.unit
        rot = na.Cartesian2dRotationMatrixArray(self.angle)
        rot_grid = na.SpectralPositionalVectorArray(
            wavelength=coordinates.wavelength - self.wavelength_ref,
            position=rot @ coordinates.position,
        )
        disperse = na.SpectralPositionalMatrixArray(
            wavelength=na.SpectralPositionalVectorArray(
                wavelength=1,
                position=na.Cartesian2dVectorArray(
                    x=0 * unit_wavelength / u.arcsec,
                    y=0 * unit_wavelength / u.arcsec,
                ),
            ),
            position=na.Cartesian2dMatrixArray(
                x=na.SpectralPositionalVectorArray(
                    wavelength=1 / self.dispersion,
                    position=na.Cartesian2dVectorArray(
                        x=1 / self.plate_scale,
                        y=0 * u.pix / u.arcsec,
                    ),
                ),
                y=na.SpectralPositionalVectorArray(
                    wavelength=0 * u.pix / unit_wavelength,
                    position=na.Cartesian2dVectorArray(
                        x=0 * u.pix / u.arcsec,
                        y=1 / self.plate_scale,
                    ),
                ),
            ),
        )
        projected_grid = disperse @ rot_grid
        return na.SpectralPositionalVectorArray(
            wavelength=coordinates.wavelength,
            position=projected_grid.position + self.position_ref,
        )

    @functools.cached_property
    def _coordinates_input(self) -> na.AbstractSpectralPositionalVectorArray:
        """
        The coordinates of the lines of the scene mapped onto the sensor
        plane and transformed onto cell centers along the wavelength axis.

        The coordinates of the lines are :attr:`coordinates_scene` if each
        ion is one line.
        """

        coordinates_input = self.distortion(self._coordinates_lines)

        coordinates_input = coordinates_input.cell_centers(self.axis_wavelength)

        return coordinates_input

    @functools.cached_property
    def _coordinates_output(self) -> na.AbstractSpectralPositionalVectorArray:
        """
        The coordinates of the sensor for each line of the scene, transformed
        onto cell centers along the wavelength axis.

        They are :attr:`coordinates_sensor` if each ion is one line.
        """

        coordinates_output = self._coordinates_sensor_lines

        coordinates_output = coordinates_output.cell_centers(self.axis_wavelength)

        return coordinates_output

    @functools.cached_property
    def weights(self) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        return self._weights_block(dict())

    def _weights_block(
        self,
        index: dict[str, slice],
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:

        coordinates_input = _sliced(self._coordinates_input, index)
        coordinates_output = _sliced(self._coordinates_output, index)

        weights = na.regridding.weights(
            coordinates_input=coordinates_input.position,
            coordinates_output=coordinates_output.position,
            axis_input=self.axis_scene_xy,
            axis_output=self.axis_sensor_xy,
            method="conservative",
        )

        psf = self.psf
        if psf is not None:
            weights = na.regridding.convolve_weights(
                weights=weights,
                kernel=_sliced(psf, index),
                axis=dict(zip(self.axis_sensor_xy, self.axis_psf_xy)),
            )

        return weights

    @functools.cached_property
    def weights_transpose(self):

        coordinates_input = self._coordinates_input
        coordinates_output = self._coordinates_output

        return na.regridding.transpose_weights_conservative(
            weights=self.weights,
            coordinates_input=coordinates_input.position,
            coordinates_output=coordinates_output.position,
            axis_input=self.axis_scene_xy,
            axis_output=self.axis_sensor_xy,
        )

    @property
    def num_channel(self) -> int:

        # the channels are counted on the grids that the weights are computed
        # from, so that counting them does not compute the weights.
        # Only the axes of the channels are compared, since along those of
        # the sensor the grids hold vertices where a point-spread function
        # holds cells.
        arrays = (
            self._coordinates_input.position,
            self._coordinates_output.position,
            self.psf,
        )

        shape = dict()
        for a in arrays:
            for ax, num in na.shape(a).items():
                shape[ax] = max(num, shape.get(ax, 1))

        return math.prod(shape[ax] for ax in self._axis_channel)

    def _factors(
        self,
        shape_channel: dict[str, int],
        shape_line: dict[str, int],
        shape_scene: dict[str, int],
        shape_sensor: dict[str, int],
        dtype: np.dtype,
    ) -> str | dict[str, np.ndarray | u.UnitBase]:
        """
        The factors around the matrices of the operators of this instrument,
        and the units of the arrays they act on, as the fields of
        :class:`~ctis.instruments._operators.Operators` of the same names,
        or the reason that the fields of this instrument cannot be
        expressed as those factors, see :meth:`_operators_reason`.

        Parameters
        ----------
        shape_channel
            The axes of the channels and their lengths.
        shape_line
            The axis of the spectral lines and its length, if the scene has
            several.
        shape_scene
            The axes of a scene and their lengths.
        shape_sensor
            The two spatial axes of an image and their lengths.
        dtype
            The precision of the factors.
        """
        # the factors are those of the voxels of each line, which are those
        # of the scene if each ion is one line
        shape_ion = self._shape_ion
        shape_spatial = {ax: n for ax, n in shape_scene.items() if ax not in shape_ion}
        shape_voxels = shape_channel | shape_line | shape_spatial
        shape_pixels = shape_channel | shape_sensor

        # the volume of the voxel of the scene which each voxel of a line
        # comes from, and the energy of a photon of that scene
        exposure = self.area_effective * self.timedelta_exposure
        volume = self._per_line(self._volume_scene)
        energy = self._per_line(self._energy_per_photon)
        quantum_yield = self._per_line(self.quantum_yield)

        # an image is spread over the wavelengths of every ion
        num_wavelength = shape_scene[self.axis_wavelength]
        num_wavelength = num_wavelength * math.prod(shape_ion.values())

        # the units that `image` and `backproject` give their results in
        unit_images = u.photon * na.unit_normalized(quantum_yield)
        unit_scene = u.erg / na.unit_normalized(volume) / na.unit_normalized(exposure)

        # the factors that `image` applies to the scene before resampling it,
        # and those that `backproject` applies around its resampling
        scale = (1 * unit_scene) * exposure * volume / energy
        scale_backproject = (1 * unit_images) / quantum_yield / num_wavelength
        scale_backproject = scale_backproject * energy / volume / exposure

        kwargs_scale = dict(a=scale, shape=shape_voxels, unit=u.photon)
        kwargs_scale_backproject = dict(
            a=scale_backproject,
            shape=shape_voxels,
            unit=unit_scene,
        )
        kwargs_gain = dict(
            a=quantum_yield,
            shape=shape_channel | shape_line,
            unit=unit_images / u.photon,
        )
        kwargs_read_noise = dict(
            a=self.read_noise,
            shape=shape_pixels,
            unit=unit_images,
        )

        scale = aligned(**kwargs_scale)
        scale_backproject = aligned(**kwargs_scale_backproject)
        gain = aligned(**kwargs_gain)
        read_noise = aligned(**kwargs_read_noise)

        # a quantum yield which varies with wavelength or across the sensor
        # cannot be applied after the sum over wavelength, and anything
        # with other axes or units is left to the named arrays
        if gain is None:
            reason = unaligned(**kwargs_gain)
            return (
                f"its quantum yield {reason}, where the matrices apply one "
                f"for each channel and each line, after the sum over wavelength"
            )
        if read_noise is None:
            reason = unaligned(**kwargs_read_noise)
            return f"its read noise {reason}"
        if scale is None or scale_backproject is None:
            reason = unaligned(**kwargs_scale)
            reason = reason or unaligned(**kwargs_scale_backproject)
            return (
                f"the product of its effective area, its exposure time and "
                f"the volume of its voxels {reason}"
            )

        # the factors of the voxels are given one more axis, which the
        # frames are broadcast along, and every factor the precision of the
        # matrices.
        # The variance of the shot noise of the photons, in units of the
        # images, is their signal times the quantum yield
        return dict(
            scale=scale[..., np.newaxis].astype(dtype),
            scale_backproject=scale_backproject[..., np.newaxis].astype(dtype),
            gain=gain.astype(dtype),
            vmr=gain.astype(dtype),
            variance_read=np.square(read_noise).astype(dtype),
            unit_scene=unit_scene,
            unit_images=unit_images,
        )

    def _grids_weights(
        self,
        index: dict[str, slice],
    ) -> tuple[na.AbstractCartesian2dVectorArray, na.AbstractCartesian2dVectorArray]:
        return (
            _sliced(self._coordinates_input, index).position,
            _sliced(self._coordinates_output, index).position,
        )

    def image(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        noise: bool = True,
        uncertainty: bool = False,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:

        # a scene which is given with its coordinates has them checked
        # here, once, whichever of the computations below images it
        scene = self._values_scene(scene)

        # the matrices sum over wavelength, so they only give the image
        # which is integrated along it
        if integrate:
            result = self._image_matrices(
                scene=scene,
                noise=noise,
                uncertainty=uncertainty,
            )
            if result is not None:
                return result

        return self._image_weights(
            scene=scene,
            integrate=integrate,
            noise=noise,
            uncertainty=uncertainty,
        )

    def _image_matrices(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        noise: bool,
        uncertainty: bool,
    ) -> None | na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The image of a scene, integrated along the wavelength axis, computed
        with the sparse matrices of this instrument, or :obj:`None` if the
        instrument or the scene cannot be expressed as plain arrays, which
        leaves the image to :meth:`_image_weights`.

        Any axes of the scene beyond its own are those of independent frames,
        which are imaged in the same pass over the matrix.

        The shot noise is drawn once for each pixel, from the photons
        expected there at all wavelengths together, where
        :meth:`_image_weights` draws it for each wavelength.
        The two have the same distribution, since a sum of independent
        Poisson variables is itself a Poisson variable, but not the same
        values for a given seed.

        Parameters
        ----------
        scene
            The spectral radiance of the observed scene.
        noise
            Whether to include the effect of noise in the image.
        uncertainty
            Whether to attach the standard deviation of the noise to the
            image.
        """
        operators = self._operators()
        if operators is None:
            return None

        scene = self._values_scene(scene)

        shape_images = operators.shape_images

        # every other axis of the scene is an axis of the frames, unless it
        # is one of those of the images, which the named arrays are left to
        shape_frames = frames(
            shape=na.shape(scene),
            shape_own=operators.shape_scene,
            shape_other=shape_images,
        )
        if shape_frames is None:
            return None

        values = framed(
            a=scene,
            shape=operators.shape_scene,
            shape_frames=shape_frames,
            unit=operators.unit_scene,
        )
        if values is None:
            return None

        shape_line = operators.shape_line
        shape_photons = operators.shape_channel | shape_line | operators.shape_sensor
        dims_frames = tuple(shape_frames.values())
        quantum_yield = self._per_line(self.quantum_yield)

        if noise:
            # the photons expected in every pixel at all the wavelengths of
            # each line together, which are drawn for each line, since
            # each line can have a quantum yield of its own
            expected = operators.photons(values)
            expected = expected.reshape(expected.shape[:~0] + dims_frames)
            expected = na.ScalarArray(
                ndarray=expected << u.photon,
                axes=(*shape_photons, *shape_frames),
            )
            photons = na.random.poisson(expected)

            # convert the measured photons into electrons
            electrons = photons * quantum_yield
            if shape_line:
                electrons = electrons.sum(tuple(shape_line))

            # add read noise once, at the readout
            electrons = na.random.normal(loc=electrons, scale=self.read_noise)

            if uncertainty:
                # the width of the shot noise is that of the photons
                # expected, whatever the noise drawn above
                width = self._shot_noise(expected * quantum_yield)
                variance = np.square(width)
                if shape_line:
                    variance = variance.sum(tuple(shape_line))
                width = np.sqrt(variance + np.square(self.read_noise))

        else:
            # the images expected, and the variance of their noise
            images, variance = operators.image(values)

            images = images.reshape(images.shape[:~0] + dims_frames)
            electrons = na.ScalarArray(
                ndarray=images << operators.unit_images,
                axes=(*shape_images, *shape_frames),
            )

            if uncertainty:
                variance = variance.reshape(variance.shape[:~0] + dims_frames)
                width = na.ScalarArray(
                    ndarray=np.sqrt(variance) << operators.unit_images,
                    axes=(*shape_images, *shape_frames),
                )

        if uncertainty:
            electrons = na.NormalUncertainScalarArray(nominal=electrons, width=width)

        # the read noise above, and its width, are those of every pixel, and
        # a pixel which the instrument does not model has neither
        return na.FunctionArray(
            inputs=self._collapse_wavelength(self.coordinates_sensor),
            outputs=self._masked(electrons),
        )

    def _image_weights(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool,
        noise: bool,
        uncertainty: bool,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The image of a scene, computed from :attr:`weights`, one wavelength
        at a time, as named arrays.

        This is the image of any instrument and any scene, and the only one
        which keeps the wavelengths separate.

        The photons of a pixel are kept from being negative where they are
        counted: once they are summed over wavelength, if the image is
        integrated along it, as :meth:`_image_matrices` does, and for each
        wavelength otherwise.
        With noise, the photons of each wavelength are drawn on their own,
        and a draw needs an expectation which is not negative, so there each
        wavelength is kept from being negative before the sum.
        The difference only shows for a scene which is negative somewhere.

        Parameters
        ----------
        scene
            The spectral radiance of the observed scene.
        integrate
            Whether to integrate along the wavelength axis.
        noise
            Whether to include the effect of noise in the image.
        uncertainty
            Whether to attach the standard deviation of the noise to the
            image.
        """

        scene = scene * self.area_effective * self.timedelta_exposure

        # an integrated image is summed over wavelength, and over the lines
        # of the scene if it has several
        axis = self._axis_spectral

        # keep the wavelength axis so the uncertainty can be computed for each
        # wavelength before integrating.
        if integrate and not noise:
            result = self._image_expected(scene)
        else:
            result = super().image(
                scene=scene,
                noise=noise,
            )

        # convert the measured photons of each line into electrons
        quantum_yield = self._per_line(self.quantum_yield)
        electrons = result.outputs * quantum_yield
        coordinates = result.inputs

        if uncertainty:
            # the shot-noise width uses the *expected* electrons; recompute the
            # noiseless image when `noise` replaced them with a realization.
            if not noise:
                expected = electrons
            elif integrate:
                expected = self._image_expected(scene).outputs * quantum_yield
            else:
                expected = super().image(scene=scene, noise=False).outputs
                expected = expected * quantum_yield

            if integrate:
                # the variance of each wavelength is given the sign of the
                # electrons expected there, so that the variances are summed
                # the way the electrons are, and kept from being negative
                # afterward
                variance = np.square(self._shot_noise(np.abs(expected)))
                variance = (np.sign(expected) * variance).sum(axis)
                variance = np.maximum(variance, 0)

                # add read noise once, at the integrated readout
                width = np.sqrt(variance + np.square(self.read_noise))
            else:
                width = self._shot_noise(expected)

        if integrate:
            electrons = electrons.sum(axis)
            coordinates = self._collapse_wavelength(coordinates)

            if noise:
                # add read noise once, at the integrated readout
                electrons = na.random.normal(loc=electrons, scale=self.read_noise)
            else:
                # the electrons counted in a pixel cannot be negative
                electrons = np.maximum(electrons, 0)

        elif self._lines is not None:
            # the image of each wavelength of an ion is the sum of those of
            # its lines there, whose noise is independent
            electrons = self._per_ion(electrons, weights=1)
            coordinates = self.coordinates_sensor
            if uncertainty:
                width = np.sqrt(self._per_ion(np.square(width), weights=1))

        if uncertainty:
            electrons = na.NormalUncertainScalarArray(nominal=electrons, width=width)

        # a pixel which the instrument does not model has neither light nor
        # noise
        return na.FunctionArray(
            inputs=coordinates,
            outputs=self._masked(electrons),
        )

    def _to_unit(
        self,
        radiance: na.AbstractScalar,
        unit: None | u.UnitBase,
    ) -> na.AbstractScalar:
        """
        Express the (energy) backprojected radiance in `unit`, dividing by the
        energy per photon (:attr:`_energy_per_photon`) when `unit` is a photon
        rather than an energy unit. A `unit` compatible with neither raises a
        :class:`~astropy.units.UnitConversionError`.
        """
        if unit is None:
            return radiance

        if unit.is_equivalent(na.unit_normalized(radiance)):
            return radiance.to(unit)

        # the natural (energy) radiance is divided by the energy per photon to
        # express it in photon units.
        return (radiance / self._energy_per_photon).to(unit)

    def backproject(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        unit: None | u.UnitBase = None,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:

        # images which are given with their coordinates have them checked
        # here, once, whichever of the computations below backprojects them
        image = self._values_image(image, integrate=integrate)

        # the matrices spread an image over every wavelength, so they only
        # give the backprojection of an image integrated along wavelength
        result = None
        if integrate:
            result = self._backproject_matrices(image)

        if result is None:
            result = self._backproject_weights(image, integrate=integrate)

        # the backprojection is in energy units; express it in the
        # requested unit, converting to photons if necessary.
        return result.replace(outputs=self._to_unit(result.outputs, unit))

    def _backproject_matrices(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
    ) -> None | na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The backprojection of an image integrated along the wavelength axis,
        in energy units, computed with the sparse matrices of this
        instrument, or :obj:`None` if the instrument or the image cannot be
        expressed as plain arrays, which leaves the backprojection to
        :meth:`_backproject_weights`.

        Any axes of the image beyond those of the channels and the sensor
        are those of independent frames, which are backprojected in the
        same pass over the matrix.

        Parameters
        ----------
        image
            The images captured by this instrument.
        """
        operators = self._operators()
        if operators is None:
            return None

        image = self._values_image(image, integrate=True)

        shape_voxels = operators.shape_channel | operators.shape_scene

        # every other axis of the image is an axis of the frames, unless it
        # is one of those of the scene, which the named arrays are left to
        shape_frames = frames(
            shape=na.shape(image),
            shape_own=operators.shape_images,
            shape_other=shape_voxels,
        )
        if shape_frames is None:
            return None

        values = framed(
            a=image,
            shape=operators.shape_images,
            shape_frames=shape_frames,
            unit=operators.unit_images,
        )
        if values is None:
            return None

        result = operators.backproject(values)
        result *= operators.scale_backproject_scene
        result = result.reshape(result.shape[:~0] + tuple(shape_frames.values()))

        return na.FunctionArray(
            inputs=self.coordinates_scene,
            outputs=na.ScalarArray(
                ndarray=result << operators.unit_scene,
                axes=(*shape_voxels, *shape_frames),
            ),
        )

    def _backproject_weights(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The backprojection of an image, in energy units, computed from
        :attr:`weights_transpose`, one wavelength at a time, as named arrays.

        This is the backprojection of any instrument and any image, and the
        only one of an image which keeps the wavelengths separate.

        Parameters
        ----------
        image
            The images captured by this instrument.
        integrate
            Whether the image is integrated along the wavelength axis.
        """

        # the measured electrons, with none in the pixels which the
        # instrument does not model, whatever they hold
        if isinstance(image, na.AbstractFunctionArray):
            image = image.replace(outputs=self._masked(image.outputs))
        else:
            image = self._masked(image)

        exposure = self.area_effective * self.timedelta_exposure

        # the backprojections of the lines of an ion are blended before
        # their electrons are turned into photons, as the matrices blend them
        if self._lines is not None:
            result = self._backproject_photons(
                image=image,
                integrate=integrate,
                gain=self._per_line(self.quantum_yield),
            )
            return result / exposure

        # converted back into photons
        if isinstance(image, na.AbstractFunctionArray):
            image = image.replace(outputs=image.outputs / self.quantum_yield)
        else:
            image = image / self.quantum_yield

        result = super().backproject(
            image=image,
            integrate=integrate,
        )

        return result / exposure


@dataclasses.dataclass
class OptikaInstrument(
    AbstractLinearInstrument,
):
    """
    A CTIS instrument whose forward model is an :mod:`optika`
    :class:`~optika.systems.AbstractLinearSystem`.

    The optika system supplies the distortion, effective area, and vignetting;
    this class adapts its regridding forward model to the
    :class:`AbstractLinearInstrument` interface and adds the transpose
    (:meth:`backproject`) used during inversion. The system may be
    *channel-aware*: its component models can vary along :attr:`axis_channel`
    to represent the different CTIS projections.

    The inverters iterate on a pair of sparse matrices which this instrument
    assembles from :attr:`weights`, one wavelength at a time, with the
    response of its sensor at each wavelength folded into them, so their
    images are those of :meth:`image` for a scene which is nowhere negative.
    The matrices keep the signal of a pixel from being negative once it is
    summed over wavelength, where :meth:`image` keeps the light of each
    wavelength from being negative before it is summed, so the two differ
    for a scene which is negative somewhere.
    The variance of the noise of those images is taken from one
    variance-to-mean ratio of the sensor for all the wavelengths of a
    spectral line, the middle of its range, so a scene of several ions
    names the axis which separates them, :attr:`axis_ion`.
    If the ratio strays from the middle of its range by more than two parts
    in a thousand within a line, if the sensor does not respond to one of
    the wavelengths, if its signal or the variance of its noise is not
    proportional to the light, or if its response differs from pixel to
    pixel, the instrument does not provide the matrices, and the inverters
    iterate on :meth:`image` and :meth:`backproject`, which is slower.

    A sensor whose charge diffuses blurs its images: the signal of a photon
    is shared between the pixel which absorbs it and the pixels around it.
    The matrices do not hold that blur, which would multiply their entries
    by about the number of pixels it reaches.
    It is applied beside them instead: what the matrix of the forward model
    brings to the pixels from each spectral line is blurred with one kernel
    for the line, the mean over its wavelengths of the kernels which the
    sensor gives, and the backprojection starts with the transpose of that
    blur, so an inversion undoes the blur as far as the noise allows.
    If the kernel of any wavelength of a line moves more than two parts in a
    thousand of the signal of a pixel to other pixels than the kernel of the
    line does, as the kernel of a wide band of visible light can, the
    instrument does not provide the matrices either.
    :meth:`~AbstractLinearInstrument.matrices` folds the blur into the
    matrices which it gives other codes, which are that much larger.

    The matrices take a scene in photons, the unit that :meth:`backproject`
    gives by default.
    A first guess in units of energy, which :meth:`image` takes as well, is
    inverted on them too: it is divided by the energy of a photon at each
    wavelength, as the sensor divides a scene in units of energy, and the
    solution is given in the units of the guess.
    The sensor is asked whether it divides it so, and if it does not, or if
    the wavelengths of the scene are given for each channel, such a guess
    is inverted on :meth:`image` and :meth:`backproject` instead.

    The matrices follow the sensor: if :attr:`system`, or the sensor of the
    system, is assigned after they were assembled, the response of the
    sensor is folded into them again.
    The rest of the system is kept in them for as long as it is kept in
    :attr:`weights`, which is not computed again if the system is assigned.

    Assembling the matrices releases :attr:`weights`, which holds the same
    numbers in another form.
    :meth:`image` and :meth:`backproject` are computed from :attr:`weights`
    and :attr:`weights_transpose`, not from the matrices, so calling either
    once the matrices are assembled computes the weights again, and keeps
    them beside the matrices.
    """

    _tolerance_vmr: ClassVar[float] = 2e-3
    """
    The furthest that the variance-to-mean ratio of the sensor can stray
    from the middle of its range, within the wavelengths of a spectral line
    and as a fraction of that middle, for this instrument to provide
    operators.

    The operators take the middle of the range for every wavelength of the
    line, so this is the largest relative error of the variance they give,
    and a ratio which changes by up to twice as much across a line is within
    it.
    """

    _tolerance_response: ClassVar[float] = 1e-10
    """
    The furthest that the signal of the sensor for each photon, and the
    variance-to-mean ratio of that signal, can change with the brightness of
    the light, as a fraction of themselves, for this instrument to provide
    operators.

    The operators take both to be the same whatever the light, which they
    are, to within rounding, for a sensor whose signal and the variance of
    its noise are proportional to the light.

    It is also the furthest that the signal of the sensor for the energy of
    one photon can be from its signal for the photon, as a fraction of that
    signal, for the operators to take a scene in units of energy.
    """

    _tolerance_kernel: ClassVar[float] = 2e-3
    """
    The largest share of the signal of a pixel which the blur of the sensor
    at any wavelength of a spectral line can put in other pixels than the
    blur of the line does, for this instrument to provide operators.

    The operators blur every wavelength of a line with one kernel, the mean
    of the kernels of its wavelengths, so this is the largest share of the
    light of a wavelength which they can misplace.
    """

    system: optika.systems.AbstractLinearSystem = dataclasses.MISSING
    """A :mod:`optika` representation of a linear optical system."""

    coordinates_scene: na.AbstractSpectralPositionalVectorArray = dataclasses.MISSING
    """
    A grid of wavelength and position coordinates on the skyplane
    which will be used to construct the inverted scene.

    Normally the pitch of this grid is chosen to be the average
    plate scale of the instrument.
    """

    channel: str | na.AbstractScalar = dataclasses.MISSING
    """
    Human-readable name of each independent CTIS channel.
    """

    axis_channel: str | tuple[str, ...] = dataclasses.MISSING
    """
    The logical axis or axes of :attr:`system` corresponding to the different
    CTIS channels.
    """

    axis_wavelength: str = dataclasses.MISSING
    """
    The logical axis of :attr:`coordinates_scene` corresponding to changing
    wavelength coordinate.
    """

    axis_scene_xy: tuple[str, str] = dataclasses.MISSING
    """
    The logical axes of :attr:`coordinates_scene` corresponding to changing
    position coordinate.
    """

    axis_ion: None | str = None
    """
    The logical axis of :attr:`coordinates_scene` which separates the
    ions of the scene, or :obj:`None` (the default) if the scene is one band
    of wavelengths.

    Each ion has its own wavelengths along :attr:`axis_wavelength`, the same
    number for every ion, and all the ions are imaged onto the same
    sensors.
    An image which is integrated along wavelength is therefore summed over
    the ions too, and the backprojection of one is spread over the
    wavelengths of every ion.
    """

    axis_line: None | str = None
    """
    The logical axis of :attr:`wavelength_line` and :attr:`ratio_line` which
    separates the spectral lines that the ions of the scene emit, or
    :obj:`None` (the default) if each ion is one line, at the wavelengths of
    the scene.

    The three are given together.
    The response of the sensor is then that of each line, at its own
    wavelengths.
    """

    wavelength_line: None | u.Quantity | na.AbstractScalar = None
    r"""
    The rest wavelength of each spectral line that the ions of the scene
    emit, along :attr:`axis_line`, or :obj:`None` (the default) if each ion
    is one line, at the wavelengths of the scene.

    The scene of an ion is then the spectrum of its velocities, and each of
    its lines images that spectrum at its own wavelengths: the rest
    wavelength of the line shifted by each velocity, :math:`(1 + v / c)
    \lambda_0`.
    So the scene is given on a grid of velocities, as a
    :class:`~named_arrays.AbstractDopplerPositionalVectorArray`, and the
    lines of an ion have the same intensity ratio at every velocity, which
    those of one ion, whose ratio does not depend on the plasma, have.
    """

    ratio_line: None | na.AbstractScalar = None
    r"""
    The photons which each spectral line emits for each photon of the scene
    of each ion, with the axes :attr:`axis_ion` and :attr:`axis_line`, or
    :obj:`None` (the default) if each ion is one line.

    A line belongs to the one ion for which its ratio is not zero, and every
    ion emits at least one line.
    The scene of an ion is in the units of the photons of a line whose ratio
    is one, or of the photons of all its lines together if its ratios sum to
    one, and a photon of the scene has the energy which its lines emit for
    it.

    :meth:`image` sums the images of the lines of each ion.
    :meth:`backproject` blends the backprojections of the lines of an ion
    as the matrices do, see
    :attr:`~ctis.instruments._operators.Operators.blend`: each line is
    weighted by its share of the photons of the ion which reach the sensors,
    :math:`\alpha_l = r_l \Phi_l / \sum_m r_m \Phi_m`, where :math:`r_l` is
    its ratio and :math:`\Phi_l` the sum of its weights, before the signal
    is turned into photons.

    The matrices and the factors around them are those of the ratios when
    they were assembled, and a new instrument, such as one which
    :func:`dataclasses.replace` makes, assembles its own.
    """

    where_sensor: None | na.AbstractScalarArray = None
    r"""
    The pixels of the sensor which this instrument models, as an array of
    booleans which is true for each of them, or :obj:`None` (the default)
    for every pixel.

    A pixel which it does not model, such as one which something outside the
    model shades, has no part in an inversion.
    :meth:`image` gives it no light and no noise, so the images are zero
    there, with an uncertainty of zero, and :meth:`backproject` takes
    nothing from it, whatever the images hold there, not a number included.
    So :class:`~ctis.inverters.MartInverter` leaves it out of the mean
    :math:`\chi^2`, as it leaves out any pixel without noise, and out of the
    correlation of the residual.

    A sensor which blurs its images still spreads what the scene brings to
    such a pixel into the pixels around it, as the sensor itself would:
    the pixel is left out of the images after the blur, and of the
    backprojection before the transpose of the blur.
    Around pixels which are left out because no light reaches them, the
    model therefore still has the light which it brings to them, and a
    pixel or two more can be left out to keep that from the fit.

    It has the two axes of :attr:`axis_sensor_xy`, and those of
    :attr:`axis_channel` if it differs from one channel to another, and it
    is the same along any of those which it does not have.
    It can have no other axis: an image is summed over the wavelengths and
    the spectral lines of the scene, and every frame of an inversion is
    imaged by the same instrument.

    It cannot leave out every pixel of a channel, where an inversion would
    have nothing to fit: a channel without data is left out of the
    instrument instead.

    Assigning it keeps the matrices which this instrument has assembled, and
    the factors around them, but a new instrument, such as one which
    :func:`dataclasses.replace` makes, assembles its own.
    """

    ion: None | na.AbstractScalar = None
    """
    Human-readable name of each ion of the scene, along :attr:`axis_ion`,
    or :obj:`None` (the default) if the ions are not named.

    The names change nothing which this instrument computes.
    They say which ion each element of a scene is along :attr:`axis_ion`,
    such as each element of the solution of an inversion, so no two ions
    have the same name.

    Assigning them keeps the matrices which this instrument has assembled.
    """

    @property
    def _fields_factors(self) -> tuple:
        """
        The system of this instrument and the sensor of the system, which
        the factors around the matrices of its operators are computed from.

        The matrices depend on the system as well, as :attr:`weights` does,
        and like :attr:`weights` they are kept if the system is assigned:
        only the response of the sensor is computed again.
        A sensor which is modified in place, rather than assigned, is not
        noticed.
        """
        system = self.system
        return (system, system.sensor)

    @property
    def axis_sensor_xy(self) -> tuple[str, str]:
        axis_pixel = self.system.sensor.axis_pixel
        return (axis_pixel.x, axis_pixel.y)

    @property
    def _axis_kernel(self) -> tuple[str, str]:
        """
        The names which the axes of the blur of the sensor are asked for
        under: the offsets along each of :attr:`axis_sensor_xy`, in order,
        named after them so that they are no axes of anything else.
        """
        x, y = self.axis_sensor_xy
        return (f"{x}_kernel", f"{y}_kernel")

    @property
    def coordinates_sensor(self) -> na.AbstractSpectralPositionalVectorArray:
        return na.SpectralPositionalVectorArray(
            wavelength=self.coordinates_scene.wavelength,
            position=self.system.coordinates_sensor,
        )

    @functools.cached_property
    def weights(self) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        return self._weights_block(dict())

    def _weights_block(
        self,
        index: dict[str, slice],
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        return self.system.weights(
            coordinates=self._scene_block(index),
            axis_wavelength=self.axis_wavelength,
            axis_field=self.axis_scene_xy,
        )

    @property
    def _axes_whole(self) -> tuple[str, ...]:
        """
        The axes along which :attr:`system` varies, which every block of
        :attr:`weights` holds whole, see :meth:`_blocks`.

        A block is computed from the whole system and the part of the scene
        which the block holds, so the scene is not split along an axis of the
        system, such as the spectral lines of a system with a model for each.
        """
        return tuple(self.system.shape)

    def _scene_block(
        self,
        index: dict[str, slice],
    ) -> na.AbstractSpectralPositionalVectorArray:
        """
        The part of the coordinates of the lines of the scene which a block
        of :attr:`weights` is computed from: the vertices of the cells it
        holds, which are one more than the cells along the wavelength axis.

        The coordinates of the lines are :attr:`coordinates_scene` if each
        ion is one line.

        Parameters
        ----------
        index
            The elements of the block, see :meth:`_weights_block`.
        """
        index = dict(index)
        ax = self.axis_wavelength
        if ax in index:
            cells = range(self._shape_wavelength[ax])[index[ax]]
            index[ax] = slice(cells.start, cells.stop + 1)
        return _sliced(self._coordinates_lines, index)

    @functools.cached_property
    def weights_transpose(
        self,
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        return self.system.weights_transposed(
            weights=self.weights,
            coordinates=self._coordinates_lines,
            axis_wavelength=self.axis_wavelength,
            axis_field=self.axis_scene_xy,
        )

    def _factors(
        self,
        shape_channel: dict[str, int],
        shape_line: dict[str, int],
        shape_scene: dict[str, int],
        shape_sensor: dict[str, int],
        dtype: np.dtype,
    ) -> str | dict[str, np.ndarray | u.UnitBase]:
        """
        The factors around the matrices of the operators of this instrument,
        and the units of the arrays they act on, as the fields of
        :class:`~ctis.instruments._operators.Operators` of the same names,
        or the reason that this instrument cannot be expressed as those
        factors, see :meth:`_operators_reason`.

        The response of the sensor is not derived here: the sensor is asked
        for it, by exposing one pixel to one photon a second at each
        wavelength, without noise.
        The electrons this gives at each wavelength are folded into the
        factor of every voxel, ahead of the sum over wavelength, so the
        images are those of :meth:`image`.
        The variance of their noise is the images of each spectral line
        times one variance-to-mean ratio for all the wavelengths of the
        line, the middle of its range, which is why an instrument whose
        ratio strays from that middle by more than :attr:`_tolerance_vmr`
        does not provide operators.

        Neither does one whose sensor does not respond to one of the
        wavelengths, which has no inverse there, nor one whose sensor gives
        another signal for each photon, or another ratio, once the pixel is
        exposed to a thousand photons a second: the factors only express a
        signal, and a variance of its noise, which are proportional to the
        light.
        A response which only bends for light brighter than that is not
        noticed.
        Nor does one whose sensor responds differently from pixel to pixel,
        as one whose exposure time varies over it does, since the one pixel
        which is exposed then stands for no other.

        The one pixel is taken to be lit like every pixel around it, so its
        signal is that of a photon wherever the charge of the photon ends
        up.
        Where it ends up, the blur of the sensor, is asked of the sensor as
        well: the kernel of each wavelength, which is divided by its sum,
        since the signal of a photon is already in the factor of its voxel.
        Along an axis which the sensor has a single pixel along, the one
        pixel has no neighbors to be lit like, and its signal is what stays
        in it, so the kernel keeps that pixel alone along that axis.
        The kernel is asked only once the sensor is known to respond the
        same in every pixel, since that of a sensor which does not is a
        kernel for each of its pixels.
        The operators blur each spectral line with one kernel, the mean of
        those of its wavelengths, which is why an instrument whose kernel
        strays further than :attr:`_tolerance_kernel` from that mean within
        a line does not provide operators.
        A sensor whose kernel is a single pixel does not blur, and its
        factors have no kernel.

        The spatial axes of the scene can be named like the pixels of the
        sensor, as those of a scene on the grid of another instrument can,
        so the axes of the one pixel are dropped from its response before
        the response meets the scene.

        The scene of the factors is in photons, the unit that
        :meth:`backproject` gives by default.
        :meth:`image` takes a scene in units of energy as well, which the
        sensor divides by the energy of a photon at each wavelength, so the
        factors include that energy, for such a scene to be given to the
        operators the same way.
        The sensor is asked whether it does divide it so, by exposing the
        one pixel to the energy of one photon a second at each wavelength:
        if that gives another signal than one photon a second does, or if
        the sensor takes no light in units of energy, the factors include
        no energy.
        Nor do they if the energy cannot be expressed for each voxel of the
        scene, as that of a scene whose wavelengths are given for each
        channel cannot.
        The operators are provided all the same, and a scene in units of
        energy is then left to :meth:`image`.

        Parameters
        ----------
        shape_channel
            The axes of the channels and their lengths.
        shape_line
            The axis of the spectral lines and its length, if the scene has
            several.
        shape_scene
            The axes of a scene and their lengths.
        shape_sensor
            The two spatial axes of an image and their lengths.
        dtype
            The precision of the factors.
        """
        system = self.system
        sensor = system.sensor
        direction = system.direction

        axis_wavelength = self.axis_wavelength
        axis_pixel = self.axis_sensor_xy
        num_wavelength = shape_scene[axis_wavelength]

        # the factors are those of the voxels of each line, which are those
        # of the scene if each ion is one line
        shape_ion = self._shape_ion
        shape_spatial = {ax: n for ax, n in shape_scene.items() if ax not in shape_ion}
        shape_voxels = shape_channel | shape_line | shape_spatial
        shape_pixels = shape_channel | shape_sensor
        shape_response = shape_channel | shape_line
        shape_response = shape_response | {axis_wavelength: num_wavelength}

        # one pixel, since the response of the sensor is that of any of them,
        # at the wavelengths of each line
        inputs = na.SpectralPositionalVectorArray(
            wavelength=self._coordinates_lines.spectral_positional.wavelength,
            position=na.Cartesian2dVectorArray(0, 0) * u.pix,
        )
        ones = na.ScalarArray(
            ndarray=np.ones((num_wavelength, 1, 1)),
            axes=(axis_wavelength, *axis_pixel),
        )

        # the signal, and the width of its noise, which one photon a second
        # at each wavelength gives, and which a thousand give
        rate = 1 * u.photon / u.s
        rate_bright = 1000 * rate
        exposed, exposed_bright = (
            sensor.expose(
                image=na.FunctionArray(inputs=inputs, outputs=ones * r),
                direction=direction,
                axis_wavelength=axis_wavelength,
                noise=False,
                integrate=False,
                uncertainty=True,
            ).outputs
            for r in (rate, rate_bright)
        )

        # a sensor which does not respond to one of the wavelengths, or
        # which was not exposed, has neither a ratio nor an inverse there,
        # and is left to the named arrays
        if not np.all(exposed.nominal > 0):
            return (
                "its sensor does not respond to one of the wavelengths of its "
                "scene, or was not exposed"
            )

        gain = exposed.nominal / rate
        vmr = np.square(exposed.width) / exposed.nominal

        # the factors only express a signal, and a variance of its noise,
        # which are proportional to the light, so a sensor which gives
        # another gain or another ratio for the brighter light is left to
        # the named arrays too
        tolerance = self._tolerance_response

        gain_bright = exposed_bright.nominal / rate_bright
        if not np.all(np.abs(gain_bright - gain) <= tolerance * gain):
            return "the signal of its sensor is not proportional to the light"

        vmr_bright = np.square(exposed_bright.width) / exposed_bright.nominal
        if not np.all(np.abs(vmr_bright - vmr) <= tolerance * vmr):
            return (
                "the variance of the noise of its sensor is not proportional "
                "to the light"
            )

        # the energy of the photons of each voxel, which a scene in units of
        # energy is divided by on its way to the matrices.
        # The sensor is asked whether it takes the light of such a scene the
        # same way: exposed to the energy of one photon a second, it then
        # gives the signal of one photon a second.
        # If it gives another, or takes no light in units of energy, the
        # factors have no such energy, and a scene in units of energy is
        # left to the named arrays.
        # The ions of a scene which emit lines of their own are not asked,
        # since this instrument divides such a scene by the energy which
        # the lines emit for each of its photons before the sensor sees it
        energy = self._energy_per_photon
        if self._lines is None:
            try:
                exposed_energy = sensor.expose(
                    image=na.FunctionArray(
                        inputs=inputs,
                        outputs=ones * rate * energy,
                    ),
                    direction=direction,
                    axis_wavelength=axis_wavelength,
                    noise=False,
                    integrate=False,
                ).outputs
                error = np.abs(exposed_energy - exposed.nominal)
                if not np.all(error <= tolerance * exposed.nominal):
                    energy = None
            except u.UnitsError:
                energy = None

        unit_images = na.unit_normalized(exposed.nominal)

        # the photons a second, at each wavelength, which one unit of signal
        # in a pixel is taken for
        absorbed = sensor.backproject(
            image=na.FunctionArray(
                inputs=inputs,
                outputs=ones[{axis_wavelength: 0}] * unit_images,
            ),
            direction=direction,
            axis_wavelength=axis_wavelength,
            integrate=True,
        ).outputs

        # a sensor which responds differently from pixel to pixel is left to
        # the named arrays as well, since the one pixel then stands for no
        # other
        shape_exposed = na.shape_broadcasted(gain, vmr, absorbed)
        if any(shape_exposed[ax] != 1 for ax in axis_pixel):
            return "its sensor responds differently from pixel to pixel"

        # the axes of the one pixel are dropped, since they can be named like
        # the spatial axes of the scene, which the factors of the voxels
        # vary along
        index_pixel = {ax: 0 for ax in axis_pixel}
        gain = gain[index_pixel]
        vmr = vmr[index_pixel]
        absorbed = absorbed[index_pixel]

        # the blur of the sensor at each wavelength: the share of the signal
        # of a photon which is measured in the pixel at each offset from the
        # one which absorbs it.
        # It is asked only of a sensor which responds the same in every
        # pixel, since that of any other is a kernel for each pixel
        axis_kernel = self._axis_kernel
        kernel = sensor.kernel(
            wavelength=inputs.wavelength.cell_centers(axis_wavelength),
            axis_x=axis_kernel[0],
            axis_y=axis_kernel[1],
            direction=direction,
        ).outputs

        # along an axis which the sensor has a single pixel along, the one
        # pixel was not taken to be lit like its neighbors, of which it has
        # none: its signal lacks what the blur spreads past those two edges,
        # which no pixel measures, so only the share which stays is kept
        for axis_offset, axis in zip(axis_kernel, axis_pixel):
            if shape_sensor[axis] == 1:
                middle = kernel.shape[axis_offset] // 2
                kernel = kernel[{axis_offset: slice(middle, middle + 1)}]

        kernel = kernel / kernel.sum(axis_kernel)

        # the volume of the voxel of the scene which each voxel of a line
        # comes from
        volume = self._per_line(self._volume_scene)
        area = 1 * system.weights_unit

        # the unit that `backproject` gives its result in
        unit_scene = u.photon / u.s / system.weights_unit
        unit_scene = unit_scene / na.unit_normalized(volume)

        # the factors that `image` applies to the scene around its
        # resampling, and those that `backproject` applies around its own
        # The sensor spreads an image over the wavelengths of one line, and
        # the backprojection spreads it over those of every ion
        scale = (1 * unit_scene) * volume * area * gain
        scale_backproject = absorbed / area / volume
        scale_backproject = scale_backproject / math.prod(shape_ion.values())

        kwargs_scale = dict(a=scale, shape=shape_voxels, unit=unit_images)
        kwargs_scale_backproject = dict(
            a=scale_backproject,
            shape=shape_voxels,
            unit=unit_scene,
        )
        kwargs_vmr = dict(a=vmr, shape=shape_response, unit=unit_images)
        kwargs_read_noise = dict(
            a=sensor.read_noise,
            shape=shape_pixels,
            unit=unit_images,
        )
        kwargs_kernel = dict(
            a=kernel,
            shape=shape_response | {ax: kernel.shape[ax] for ax in axis_kernel},
            unit=u.dimensionless_unscaled,
        )

        scale = aligned(**kwargs_scale)
        scale_backproject = aligned(**kwargs_scale_backproject)
        vmr = aligned(**kwargs_vmr)
        read_noise = aligned(**kwargs_read_noise)
        kernel = aligned(**kwargs_kernel)

        # anything with other axes or units is left to the named arrays
        if read_noise is None:
            reason = unaligned(**kwargs_read_noise)
            return f"the read noise of its sensor {reason}"
        if kernel is None:
            reason = unaligned(**kwargs_kernel)
            return f"the blur of its sensor {reason}"
        if scale is None or scale_backproject is None or vmr is None:
            reason = unaligned(**kwargs_scale)
            reason = reason or unaligned(**kwargs_scale_backproject)
            reason = reason or unaligned(**kwargs_vmr)
            return f"the response of its sensor to the voxels of its scene {reason}"

        # so is a scene in units of energy, if the energy of its photons
        # cannot be expressed for each voxel, as that of a scene whose
        # wavelengths are given for each channel cannot.
        # The matrices are provided all the same
        if energy is not None:
            energy = aligned(energy, shape=shape_scene, unit=Operators.unit_energy)
        if energy is not None:
            energy = energy[..., np.newaxis].astype(dtype)

        # one ratio for all the wavelengths of a line, the middle of its
        # range, which is that of each of them to within the tolerance
        axis = len(shape_channel) + len(shape_line)
        middle = (vmr.max(axis, keepdims=True) + vmr.min(axis, keepdims=True)) / 2
        if not np.all(np.abs(vmr - middle) <= self._tolerance_vmr * middle):
            return (
                f"the ratio of the variance of the noise of its sensor to its "
                f"signal strays further than {100 * self._tolerance_vmr:.2g}% from "
                f"the middle of its range across the wavelengths of a line"
            )

        vmr = middle.reshape(middle.shape[:axis])

        # one blur for all the wavelengths of a line, the mean of theirs,
        # which is that of each of them to within the tolerance, or none for
        # a sensor which measures the signal of a photon in one pixel
        blur = kernel.mean(axis, keepdims=True)
        moved = np.abs(kernel - blur).sum((~1, ~0)) / 2
        if not np.all(moved <= self._tolerance_kernel):
            return (
                f"the blur of its sensor moves more than "
                f"{100 * self._tolerance_kernel:.2g}% of the signal of a pixel to "
                f"other pixels across the wavelengths of a line"
            )

        kernel = None
        if blur.shape[~1:] != (1, 1):
            kernel = blur.reshape(blur.shape[:axis] + blur.shape[~1:])

        # the response of the sensor is in the factor of every voxel
        gain = np.ones((1,) * axis)

        # the factors of the voxels are given one more axis, which the
        # frames are broadcast along, and every factor the precision of the
        # matrices
        return dict(
            scale=scale[..., np.newaxis].astype(dtype),
            scale_backproject=scale_backproject[..., np.newaxis].astype(dtype),
            gain=gain.astype(dtype),
            vmr=vmr.astype(dtype),
            variance_read=np.square(read_noise).astype(dtype),
            energy=energy,
            kernel=kernel,
            unit_scene=unit_scene,
            unit_images=unit_images,
        )

    def _grids_weights(
        self,
        index: dict[str, slice],
    ) -> tuple[na.AbstractCartesian2dVectorArray, na.AbstractCartesian2dVectorArray]:
        system = self.system

        coordinates = self._scene_block(index).spectral_positional
        coordinates = coordinates.cell_centers(self.axis_wavelength)

        return (
            system.distortion.distort(coordinates).position,
            system.coordinates_sensor,
        )

    def _weights_input(
        self,
        index: dict[str, slice],
    ) -> na.AbstractScalar:
        system = self.system

        coordinates = self._scene_block(index).spectral_positional
        coordinates = coordinates.cell_centers(self.axis_wavelength)
        coordinates = coordinates.cell_centers(self.axis_scene_xy)

        # the effective area and the vignetting of every cell are what the
        # transposed weights of optika invert, and its field stop is not
        result = system.area_effective(coordinates.wavelength)
        result = result.to_value(system.weights_unit)

        vignetting = system.vignetting
        if vignetting is not None:
            result = result * vignetting(coordinates)

        return result

    def image(
        self,
        scene: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        noise: bool = True,
        uncertainty: bool = False,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:

        # optika takes a scene with its coordinates, which are those of this
        # instrument, whichever the scene was given with, or the scene of
        # each line of each ion, if the ions emit lines of their own
        values = self._values_scene(scene)
        if self._lines is None:
            scene = na.FunctionArray(inputs=self.coordinates_scene, outputs=values)
        else:
            scene = self._scene_lines(values)

        # optika integrates an image over the wavelengths of one line, and
        # adds the read noise of the sensor to it, so the lines of a scene
        # which has several are summed here instead, and the read noise is
        # added once
        shape_line = self._shape_line
        summed = integrate and bool(shape_line)

        # optika applies the effective area, vignetting, and sensor response
        # (including the integration over wavelength and read noise) using the
        # cached regridding weights.
        result = self.system.image_from_weights(
            self.weights,
            scene,
            axis_wavelength=self.axis_wavelength,
            axis_field=self.axis_scene_xy,
            noise=noise,
            uncertainty=uncertainty,
            integrate=integrate and not summed,
        )

        # optika images every pixel, and adds read noise to each, and a pixel
        # which this instrument does not model has neither light nor noise.
        # The image of each wavelength of an ion is the sum of those of its
        # lines there
        if not summed:
            if self._lines is not None:
                result = na.FunctionArray(
                    inputs=self.coordinates_sensor,
                    outputs=self._summed_lines(result.outputs),
                )
            return result.replace(outputs=self._masked(result.outputs))

        axis = self._axis_spectral
        read_noise = self.system.sensor.read_noise

        electrons = result.outputs

        if uncertainty:
            # the variances of the wavelengths of every line add
            variance = np.square(electrons.width).sum(axis)
            width = np.sqrt(variance + np.square(read_noise))
            electrons = electrons.nominal

        electrons = electrons.sum(axis)

        if noise:
            electrons = na.random.normal(loc=electrons, scale=read_noise)

        if uncertainty:
            electrons = na.NormalUncertainScalarArray(nominal=electrons, width=width)

        return na.FunctionArray(
            inputs=self._collapse_wavelength(result.inputs),
            outputs=self._masked(electrons),
        )

    def backproject(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        unit: None | u.UnitBase = None,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:

        values = self._values_image(image, integrate=integrate)

        # the pixels which this instrument does not model hold nothing,
        # whatever they hold
        values = self._masked(values)

        # read ahead of the backprojection, so that an instrument whose
        # `axis_ion` is not an axis of its scene says so before the work
        shape_line = self._shape_line

        if self._lines is not None:
            return self._backproject_lines(values, integrate=integrate, unit=unit)

        # rebuild the detector image over the full sensor wavelength grid; optika
        # spreads the integrated readout back over wavelength and inverts the
        # sensor response with the cached transpose weights.
        image = na.FunctionArray(
            inputs=self.coordinates_sensor,
            outputs=values,
        )

        # the energy/photon conversion is handled by optika's backproject.
        result = self.system.backproject_from_weights(
            self.weights_transpose,
            image,
            coordinates=self.coordinates_scene,
            axis_wavelength=self.axis_wavelength,
            axis_field=self.axis_scene_xy,
            integrate=integrate,
            unit=unit,
        )

        # optika spreads an integrated image over the wavelengths of one
        # line, and the backprojection spreads it over those of every line,
        # so that it conserves the total of the image
        if integrate and shape_line:
            num_line = math.prod(shape_line.values())
            result = result.replace(outputs=result.outputs / num_line)

        return result

    def _scene_lines(
        self,
        values: na.AbstractScalar,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        The scene of each spectral line of each ion, as optika images it:
        the photons which the line emits from each voxel of the scene of its
        ion, as the radiance of the voxels of the line, on their coordinates.

        A scene in units of energy is divided by the energy which the lines
        emit for each of its photons first.

        Parameters
        ----------
        values
            The scene of each ion.
        """
        volume = self._volume_scene
        unit_photons = u.photon / u.s / self.system.weights_unit
        unit_photons = unit_photons / na.unit_normalized(volume)
        if not na.unit_normalized(values).is_equivalent(unit_photons):
            values = values / self._energy_per_photon

        photons = self._per_line(values * volume) * self._ratio_lines

        return na.FunctionArray(
            inputs=self._coordinates_lines,
            outputs=photons / self._volume_lines,
        )

    def _photons_per_signal(self, integrate: bool) -> na.AbstractScalar:
        """
        The photons at each wavelength of each spectral line which one unit
        of the signal of a pixel is taken for, as the sensor inverts its
        response for :meth:`backproject`, for an image which is integrated
        along wavelength or one of each wavelength.

        Parameters
        ----------
        integrate
            Whether the signal is integrated along wavelength, and so spread
            over the wavelengths of a line.
        """
        system = self.system
        sensor = system.sensor
        axis_wavelength = self.axis_wavelength
        axis_pixel = self.axis_sensor_xy
        num_wavelength = self._shape_wavelength[axis_wavelength]

        # one pixel, since the response of the sensor is that of any of them
        inputs = na.SpectralPositionalVectorArray(
            wavelength=self._coordinates_lines.spectral_positional.wavelength,
            position=na.Cartesian2dVectorArray(0, 0) * u.pix,
        )
        ones = na.ScalarArray(
            ndarray=np.ones((num_wavelength, 1, 1)),
            axes=(axis_wavelength, *axis_pixel),
        )

        # the unit of the signal of the sensor
        exposed = sensor.expose(
            image=na.FunctionArray(inputs=inputs, outputs=ones * u.photon / u.s),
            direction=system.direction,
            axis_wavelength=axis_wavelength,
            noise=False,
            integrate=False,
        ).outputs
        unit_images = na.unit_normalized(exposed)

        signal = ones[{axis_wavelength: 0}] if integrate else ones
        absorbed = sensor.backproject(
            image=na.FunctionArray(inputs=inputs, outputs=signal * unit_images),
            direction=system.direction,
            axis_wavelength=axis_wavelength,
            integrate=integrate,
        ).outputs

        index_pixel = {ax: 0 for ax in axis_pixel if ax in na.shape(absorbed)}
        return absorbed[index_pixel]

    def _backproject_lines(
        self,
        values: na.AbstractScalar,
        integrate: bool,
        unit: None | u.UnitBase,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        r"""
        The backprojection of images of a scene whose ions emit lines of
        their own, which blends the backprojections of the lines of each
        ion as the matrices do.

        optika backprojects each line with its own response of the sensor,
        :math:`a_l`, the photons which one unit of the signal is taken for:
        :math:`a_l T_l y / (A V_l)`, from the conservative transpose
        :math:`T_l` of the line, the area :math:`A` of the weights and the
        volume :math:`V_l` of its voxels.
        The backprojection of an ion is :math:`\sum_l \alpha_l T_l y`, which
        the response of each line then turns into photons of the scene, see
        :attr:`~ctis.instruments._operators.Operators.scale_backproject_scene`.

        Parameters
        ----------
        values
            The images, with none in the pixels which the instrument does not
            model.
        integrate
            Whether the images are integrated along the wavelength axis.
        unit
            The unit of the result, see :meth:`backproject`.
        """
        # the image of each wavelength of an ion is that of each of its lines
        # at that wavelength
        if not integrate:
            values = self._per_line(values)

        image = na.FunctionArray(
            inputs=self._coordinates_sensor_lines,
            outputs=values,
        )

        backprojected = self.system.backproject_from_weights(
            self.weights_transpose,
            image,
            coordinates=self._coordinates_lines,
            axis_wavelength=self.axis_wavelength,
            axis_field=self.axis_scene_xy,
            integrate=integrate,
        ).outputs

        # what the matrices give each line, times the area of the weights
        absorbed = self._photons_per_signal(integrate=integrate)
        transposed = backprojected * self._volume_lines / absorbed

        blend = self._blend
        summed = self._per_ion(transposed, weights=blend)
        normal = self._per_ion(self._ratio_lines / absorbed, weights=blend)

        result = summed / normal / self._volume_scene

        # spread over the wavelengths of every ion, as the matrices spread it
        if integrate:
            result = result / math.prod(self._shape_ion.values())

        if unit is not None:
            if not unit.is_equivalent(na.unit_normalized(result)):
                result = result * self._energy_per_photon
            result = result.to(unit)

        return na.FunctionArray(
            inputs=self.coordinates_scene,
            outputs=result,
        )
