import abc
import math
import warnings
import dataclasses
import numpy as np
import astropy.units as u
import named_arrays as na
import ctis
from ctis.instruments import InstrumentMatrices
from ctis.instruments._operators import aligned, unaligned
from .._iterative import AbstractIterativeInverter, IterativeInversionResult

__all__ = [
    "AbstractRegressionInverter",
    "ElasticNetInverter",
    "RidgeInverter",
    "LassoInverter",
    "RegressionInversionResult",
]


def _sum(a: np.ndarray) -> float:
    """
    Sum every element of an array in double precision.

    The merit function and the duality gap are differences of large sums,
    which lose most of their significant figures if accumulated in single
    precision.
    """
    return float(np.sum(a, dtype=np.float64))


def _pearsonr(
    a: np.ndarray,
    b: np.ndarray,
    where: np.ndarray,
) -> np.ndarray:
    """
    Pearson's correlation coefficient of two arrays along their last axis,
    over the elements where `where` is true.

    It is not a number where either array is constant.
    """
    count = np.maximum(np.count_nonzero(where, axis=~0, keepdims=True), 1)
    a = np.where(where, a, 0)
    b = np.where(where, b, 0)
    a = np.where(where, a - a.sum(~0, keepdims=True, dtype=np.float64) / count, 0)
    b = np.where(where, b - b.sum(~0, keepdims=True, dtype=np.float64) / count, 0)
    norm = np.sqrt((a * a).sum(~0) * (b * b).sum(~0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a * b).sum(~0) / norm


@dataclasses.dataclass
class AbstractRegressionInverter(
    AbstractIterativeInverter,
):
    """
    An abstract inversion algorithm which reconstructs an observed scene
    using penalized linear regression.

    Since the forward model of a
    :class:`~ctis.instruments.AbstractLinearInstrument` is a matrix
    multiplication, reconstructing the scene is a linear regression in which
    every voxel of the scene is a coefficient and every pixel of the sensors is
    a sample.
    There are many more voxels than pixels, so the regression is
    underdetermined, and these algorithms choose among the scenes which are
    consistent with the measurement by penalizing the radiance of the scene.

    Unlike :class:`~ctis.inverters.MartInverter`, where the initial guess
    determines which of the consistent scenes is found, the answer found by
    these algorithms does not depend on where the iteration starts.
    Any prior information must be supplied explicitly.
    """

    @property
    @abc.abstractmethod
    def alpha(self) -> float:
        """The overall strength of the penalty."""

    @property
    @abc.abstractmethod
    def l1_ratio(self) -> float:
        r"""
        The fraction of the penalty which is :math:`\ell_1`,
        the remainder being :math:`\ell_2`.
        """


@dataclasses.dataclass
class ElasticNetInverter(
    AbstractRegressionInverter,
):
    r"""
    Reconstruct a scene using nonnegative elastic-net regression
    :cite:p:`Zou2005`, solved using the fast iterative shrinkage-thresholding
    algorithm (FISTA) :cite:p:`Beck2009`.

    The reconstruction, :math:`\hat{x}`, minimizes the merit function

    .. math::

        F(x) = \frac{1}{2} \left\langle
            \left( \frac{d - A x}{\sigma} \right)^2
        \right\rangle
        + \alpha \left[
            \rho \left\langle c \, \frac{x}{s} \right\rangle
            + \frac{1 - \rho}{2} \left\langle
                \left( \frac{x - x_0}{s} \right)^2
            \right\rangle
        \right],
        \quad x \geq 0,

    where :math:`d` are the measured electrons,
    :math:`A` is the forward model of :attr:`instrument`,
    :math:`\sigma` is the standard deviation of the measurement noise,
    :math:`\alpha` is :attr:`alpha`,
    :math:`\rho` is :attr:`l1_ratio`,
    :math:`c` are the :attr:`penalty_weights`,
    and :math:`x_0` is the :attr:`prior`.
    The first average is over the pixels of the sensors and is half of the
    mean chi squared.
    The other two averages are over the voxels of the scene.
    The reference radiance, :math:`s`, is the uniform scene which reproduces
    the total measured signal.
    It makes the penalty dimensionless, so that the same :math:`\alpha`
    means the same thing for any instrument, exposure time, or grid.

    Every term of the merit function is convex,
    and if :math:`\rho < 1` it has exactly one minimum,
    which is found regardless of the initial guess.

    The forward model of :attr:`instrument` is the sparse matrix that
    :meth:`~ctis.instruments.AbstractLinearInstrument.matrices` gives,
    and the iteration runs on it and on its exact transpose,
    as :mod:`scipy` arrays.
    Each iteration applies the forward model once and its exact transpose once.
    :meth:`~ctis.instruments.AbstractInstrument.backproject` is never used.

    The pixels which the instrument does not model, see
    :attr:`~ctis.instruments.AbstractInstrument.where_sensor`, have no part
    in the inversion, whatever the images hold there.

    The step taken by each voxel is set by a separable quadratic surrogate of
    the first term of the merit function :cite:p:`Erdogan1999`,
    so there is no step size to tune, and the merit function never increases.
    The number of iterations needed grows as :math:`\alpha` shrinks and as
    the signal-to-noise ratio of the measurement grows.

    Notes
    -----
    Since the radiance is nonnegative, the :math:`\ell_1` norm is just a sum,
    and the :math:`\ell_1` penalty is equivalent to shifting the prior of the
    :math:`\ell_2` penalty downward by :math:`\rho c s / (1 - \rho)`.
    It is the constraint :math:`x \geq 0` which then sets voxels to exactly
    zero.

    If the solution is expressed in units of :math:`s`, there is no prior,
    and the penalty weights are unity, this merit function is the same as the
    one minimized by :class:`sklearn.linear_model.ElasticNet` with
    ``positive=True``, ``sample_weight`` :math:`\propto 1 / \sigma^2`,
    ``l1_ratio`` :math:`= \rho`, and ``alpha`` :math:`= \alpha / N`,
    where :math:`N` is the number of voxels in the scene.

    Examples
    --------

    Reconstruct a scene of randomly-placed Gaussians observed by an idealized
    CTIS instrument.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import ctis

        # Define the grid of velocities and positions on the skyplane.
        wavelength_rest = 630 * u.AA
        velocity = na.linspace(-250, 250, axis="wavelength", num=11) * u.km / u.s
        coordinates_scene = na.DopplerPositionalVectorArray.from_velocity(
            velocity=velocity,
            wavelength_rest=wavelength_rest,
            position=na.Cartesian2dVectorLinearSpace(
                start=-10 * u.arcsec,
                stop=10 * u.arcsec,
                axis=na.Cartesian2dVectorArray("scene_x", "scene_y"),
                num=33,
            ),
        )

        # Define the grid of positions on the sensor.
        coordinates_sensor = na.DopplerPositionalVectorArray.from_velocity(
            velocity=velocity,
            wavelength_rest=wavelength_rest,
            position=na.Cartesian2dVectorArray(
                x=na.arange(0, 65, axis="sensor_x") * u.pix,
                y=na.arange(0, 65, axis="sensor_y") * u.pix,
            ),
        )

        # Define an idealized CTIS instrument with four channels.
        angle = na.linspace(0, 360, num=4, axis="channel", endpoint=False) * u.deg
        instrument = ctis.instruments.IdealInstrument(
            area_effective=1 * u.cm**2,
            timedelta_exposure=20 * u.s,
            plate_scale=0.625 * u.arcsec / u.pix,
            dispersion=0.105 * u.AA / u.pix,
            angle=angle,
            wavelength_ref=wavelength_rest,
            position_ref=32 * u.pix,
            coordinates_scene=coordinates_scene,
            coordinates_sensor=coordinates_sensor,
            channel=angle,
            axis_channel="channel",
            axis_wavelength="wavelength",
            axis_scene_xy=("scene_x", "scene_y"),
            axis_sensor_xy=("sensor_x", "sensor_y"),
        )

        # Observe a scene of randomly-placed Gaussians.
        scene = ctis.scenes.gaussians(coordinates_scene)
        images = instrument.image(scene)

        # Reconstruct the scene.
        inverter = ctis.inverters.ElasticNetInverter(
            instrument=instrument,
            alpha=1e-2,
            l1_ratio=0.5,
            num_iteration=2000,
        )
        result = inverter(images)

        # Compare the true and reconstructed radiance,
        # integrated over wavelength.
        axis = "wavelength"
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(
                ncols=2,
                sharex=True,
                sharey=True,
                constrained_layout=True,
            )
            na.plt.pcolormesh(
                scene.inputs.position,
                C=na.value(scene.outputs.sum(axis)),
                ax=ax[0],
            )
            na.plt.pcolormesh(
                result.solution.inputs.position,
                C=na.value(result.solution.outputs.sum(axis)),
                ax=ax[1],
            )
            ax[0].set_title("truth")
            ax[1].set_title("reconstruction")
    """

    instrument: ctis.instruments.AbstractLinearInstrument = dataclasses.MISSING
    """
    A model of a CTIS instrument which transforms the radiance of an observed
    scene to electrons measured by the sensors.
    """

    alpha: float = 1e-2
    r"""
    The overall strength of the penalty, :math:`\alpha`.

    This is dimensionless, and is the price of the penalty in units of the
    mean chi squared: the reconstruction is allowed to fit the measurement
    worse by about this much in exchange for a smaller penalty.
    If zero, the reconstruction is a nonnegative least-squares fit.
    """

    l1_ratio: float = 0.5
    r"""
    The fraction of the penalty which is :math:`\ell_1`, :math:`\rho`.

    If zero the penalty is purely :math:`\ell_2` (ridge regression),
    which spreads the radiance over all of the voxels consistent with the
    measurement, and if one it is purely :math:`\ell_1` (lasso regression),
    which concentrates the radiance into as few voxels as possible.
    """

    prior: None | u.Quantity | na.AbstractScalar | na.AbstractFunctionArray = None
    r"""
    The scene toward which the :math:`\ell_2` penalty pulls the
    reconstruction, :math:`x_0`.

    This must be broadcastable to the voxels of
    :attr:`~ctis.instruments.AbstractInstrument.coordinates_scene`
    and convertible to :attr:`unit_scene`, or to a unit of energy for an
    instrument whose matrices take a scene in photons and can take one in
    units of energy, see :attr:`~ctis.instruments.InstrumentMatrices.energy`.
    It can be given with its coordinates, which must then be those of the
    instrument.

    The prior only chooses among the scenes which fit the measurement
    comparably well.
    As :math:`\alpha` goes to zero, the reconstruction approaches the scene
    closest to the prior out of those which best fit the measurement.

    If :obj:`None` (the default), the prior is zero.
    """

    penalty_weights: None | na.AbstractScalar = None
    r"""
    The relative cost of radiance in each voxel under the :math:`\ell_1`
    penalty, :math:`c`.

    This must be nonnegative, dimensionless, and broadcastable to the voxels of
    :attr:`~ctis.instruments.AbstractInstrument.coordinates_scene`.
    A voxel with a larger weight is more expensive to fill,
    which can be used to suggest `where` the radiance is without suggesting
    `how much` of it there is, for example using the reciprocal of a context
    image :cite:p:`Zou2006`.

    If :obj:`None` (the default), every voxel has unit weight.
    """

    threshold_convergence: float = 1e-4
    r"""
    The convergence threshold, :math:`T`, which halts the iteration.

    The iteration is converged once the duality gap,
    an upper bound on the difference between the current merit function
    and its minimum, is smaller than :math:`T` times the merit function.

    If :math:`\rho = 1` the duality gap is only a tight bound very close to
    the minimum, so the iteration is also considered converged once the merit
    function decreases by less than :math:`T` times its value between
    evaluations of the duality gap.

    The iteration is also converged once the duality gap is within the
    rounding error of its own computation, as it is when the merit function
    is as small as rounding allows, such as for a measurement which the
    :attr:`prior` fits to within rounding, since no iteration can make it
    smaller.
    """

    unit: None | u.UnitBase = None
    """
    The unit of the reconstructed scene.

    If :obj:`None` (the default), :attr:`unit_scene` is used.
    """

    num_iteration: int = dataclasses.field(default=1000, kw_only=True)
    """
    The maximum number of iterations to perform.

    If convergence is not reached before this number is exceeded,
    a warning is raised and an unsuccessful result is returned.
    """

    num_iteration_check: int = dataclasses.field(default=10, kw_only=True)
    """
    The number of iterations between evaluations of the duality gap.

    Each evaluation costs an extra application of the transpose of the forward
    model.
    """

    uncertainty: None | na.AbstractScalar = dataclasses.field(
        default=None,
        kw_only=True,
    )
    r"""
    The standard deviation of the measurement noise, :math:`\sigma`,
    in electrons.

    If :obj:`None` (the default) and `images` carries an uncertainty, as
    produced by ``instrument.image(uncertainty=True)``, that uncertainty is
    used.
    Otherwise the instrument's own noise model is evaluated on the `measured`
    signal: the variance is taken to be the read noise plus a term
    proportional to the measurement, with both coefficients taken from the
    noise model of the sparse matrices of the instrument, see
    :class:`~ctis.instruments.InstrumentMatrices`.
    If the scene has several spectral lines, the term proportional to the
    measurement weighs the lines by what a uniform scene brings from each.
    A pixel which measured less than one photon is assigned the variance of
    one photon, otherwise empty pixels would carry no weight at all.

    The uncertainty is held fixed during the iteration.
    To use the uncertainty predicted by a previous reconstruction instead,
    which is less biased for faint signals, evaluate
    ``instrument.image(result.solution, noise=False, uncertainty=True)``
    and provide its width here.
    """

    variance_min: float = dataclasses.field(default=0, kw_only=True)
    """
    A lower bound on the variance, in electrons squared.

    A pixel whose variance is zero is ignored.
    """

    dtype: type = dataclasses.field(default=np.float64, kw_only=True)
    """
    The precision of the iteration,
    :obj:`numpy.float64` or :obj:`numpy.float32`.

    In single precision, the scenes, the images and the sparse matrix of the
    instrument take half the memory, which the largest problems need,
    and the solution is given in single precision.
    The merit function and the duality gap are still accumulated in double
    precision.
    """

    def __post_init__(self):

        if self.alpha < 0:
            raise ValueError(f"`alpha` must be nonnegative, got {self.alpha!r}.")

        if not (0 <= self.l1_ratio <= 1):
            raise ValueError(
                f"`l1_ratio` must be between 0 and 1, got {self.l1_ratio!r}."
            )

        # `None` is not a precision, though `numpy.dtype` takes it for one
        if self.dtype is None or np.dtype(self.dtype) not in (np.float32, np.float64):
            raise ValueError(
                f"`dtype` must be `numpy.float32` or `numpy.float64`, "
                f"got {self.dtype}."
            )

        instrument = self.instrument
        if not isinstance(instrument, ctis.instruments.AbstractLinearInstrument):
            raise ValueError(
                f"{type(instrument)=} is not supported, the forward model must "
                f"be a `ctis.instruments.AbstractLinearInstrument`."
            )

    @property
    def unit_scene(self) -> u.UnitBase:
        """
        The natural unit of the reconstructed scene, a spectral radiance.

        This is the unit of a scene of the sparse matrices of
        :attr:`instrument`, see
        :attr:`~ctis.instruments.InstrumentMatrices.unit_scene`, so an
        instrument whose matrices take a photon radiance yields a photon
        radiance, and one whose matrices take an energy radiance yields an
        energy radiance.

        Raises
        ------
        ValueError
            If :attr:`instrument` cannot be expressed as a pair of sparse
            matrices.
        """
        instrument = self.instrument

        operators = instrument._operators(self.dtype)
        if operators is None:
            reason = instrument._operators_reason(self.dtype)
            raise ValueError(
                f"This instrument cannot be expressed as a pair of sparse "
                f"matrices: {reason}."
            )

        return operators.unit_scene

    @staticmethod
    def _unit_energy(matrices: InstrumentMatrices) -> None | u.UnitBase:
        """
        The unit of a scene in units of energy, which is divided by the
        energy of the photons of each voxel before it is given to the
        matrices, or :obj:`None` if the matrices do not take a scene that
        way, see :attr:`~ctis.instruments.InstrumentMatrices.energy`.

        Parameters
        ----------
        matrices
            The sparse matrices of the instrument.
        """
        if matrices.energy is None:
            return None
        return matrices.unit_scene * matrices.unit_energy

    def _array_scene(
        self,
        matrices: InstrumentMatrices,
        a: u.Quantity | na.AbstractScalar | na.AbstractFunctionArray,
        name: str,
        dimensionless: bool = False,
    ) -> np.ndarray:
        """
        Broadcast a quantity defined on the voxels of the scene into a plain
        array with one axis, the voxels in the order of the columns of the
        matrix of the forward model, in units of the scene of the matrices.

        A quantity in units of energy, for matrices which take a scene in
        photons, is divided by the energy of the photons of each voxel, as
        the instrument itself takes such a scene.

        Parameters
        ----------
        matrices
            The sparse matrices of the instrument.
        a
            The quantity, as an array, or as a function of the coordinates
            of the scene, which are then checked against those of
            :attr:`instrument`.
        name
            What an error calls the quantity.
        dimensionless
            Whether the quantity is a dimensionless number rather than a
            scene.
        """
        instrument = self.instrument

        if isinstance(a, na.AbstractFunctionArray):
            a = instrument._values_scene(a, name=name)

        shape = matrices.shape_scene
        dims = tuple(shape.values())

        unit = u.dimensionless_unscaled if dimensionless else matrices.unit_scene
        unit_energy = None if dimensionless else self._unit_energy(matrices)

        result = aligned(a, shape=shape, unit=unit, dtype=np.float64)
        energy = None
        if result is None and unit_energy is not None:
            result = aligned(a, shape=shape, unit=unit_energy, dtype=np.float64)
            energy = matrices.energy

        if result is None:
            reason = unaligned(a, shape=shape, unit=unit)
            raise ValueError(f"`{name}` {reason}.")

        result = np.broadcast_to(result, dims)
        if energy is not None:
            result = result / energy

        return np.array(result, dtype=self.dtype).reshape(-1)

    def _factor_unit(
        self,
        matrices: InstrumentMatrices,
    ) -> tuple[u.UnitBase, float, None | np.ndarray]:
        """
        The unit of the reconstructed scene, and what to multiply a scene in
        units of the scene of the matrices by to express it in that unit:
        a number, and the energy of the photons of each voxel, as an array
        with one axis like the voxels, if the unit is one of energy and the
        matrices take a scene in photons, or :obj:`None` otherwise.

        Parameters
        ----------
        matrices
            The sparse matrices of the instrument.
        """
        unit_scene = matrices.unit_scene

        unit = unit_scene if self.unit is None else self.unit

        if unit.is_equivalent(unit_scene):
            return unit, unit_scene.to(unit), None

        unit_energy = self._unit_energy(matrices)
        if unit_energy is not None and unit.is_equivalent(unit_energy):
            dims = tuple(matrices.shape_scene.values())
            energy = np.broadcast_to(matrices.energy, dims).reshape(-1)
            return unit, unit_energy.to(unit), energy

        units = f"`{unit_scene}`"
        if unit_energy is not None:
            units = f"{units} or `{unit_energy}`"
        raise ValueError(
            f"`unit` is `{unit}`, which cannot be converted to the unit of a "
            f"scene of the instrument, {units}."
        )

    def _variance(
        self,
        outputs: na.AbstractScalar,
        matrices: InstrumentMatrices,
        data: np.ndarray,
        where: np.ndarray,
    ) -> np.ndarray:
        """
        The variance of every measurement, in units of the images of the
        matrices squared, as an array with an axis for the channels and one
        for the pixels of each channel, which is zero in every pixel that the
        instrument does not model.

        Parameters
        ----------
        outputs
            The values of the observed images.
        matrices
            The sparse matrices of the instrument.
        data
            The nominal value of the observed images, as an array with an
            axis for the channels and one for the pixels of each channel.
        where
            Whether the instrument models each pixel, as an array like
            `data`.
        """
        shape_images = matrices.shape_images
        dims_images = tuple(shape_images.values())
        unit_images = matrices.unit_images

        num_channel, num_pixel = data.shape

        width = None
        name = "uncertainty"
        if self.uncertainty is not None:
            width = self.uncertainty
        elif isinstance(outputs, na.AbstractUncertainScalarArray):
            width = outputs.width
            name = "uncertainty of the images"

        if width is not None:
            result = aligned(width, shape=shape_images, unit=unit_images)
            if result is None:
                reason = unaligned(width, shape=shape_images, unit=unit_images)
                raise ValueError(f"The {name} {reason}.")
            result = np.broadcast_to(result, dims_images)
            variance = np.square(result).reshape(num_channel, num_pixel)

        else:
            variance_read = np.broadcast_to(matrices.variance_read, dims_images)
            variance_read = variance_read.reshape(num_channel, num_pixel)

            num_line = matrices.num_line
            vmr = np.broadcast_to(
                matrices.vmr,
                tuple(matrices.shape_channel.values())
                + tuple(matrices.shape_line.values()),
            )
            vmr = vmr.reshape(num_channel, num_line)

            if num_line == 1:
                slope = np.broadcast_to(vmr, (num_channel, num_pixel))
            else:
                # the shot noise of a pixel depends on how much of its signal
                # each spectral line brings, which the measurement does not
                # say, so the lines are weighed by what a uniform scene
                # brings from each of them
                matrix = matrices.forward
                num_voxel = matrix.shape[1]
                num_voxel_line = num_voxel // num_line
                signal = np.empty((num_line, num_channel, num_pixel))
                for index_line in range(num_line):
                    indicator = np.zeros(num_voxel)
                    index = slice(
                        index_line * num_voxel_line,
                        (index_line + 1) * num_voxel_line,
                    )
                    indicator[index] = 1
                    signal[index_line] = (matrix @ indicator).reshape(
                        num_channel, num_pixel
                    )
                total = signal.sum(0)
                weighted = np.einsum("lcp,cl->cp", signal, vmr)
                lit = total > 0
                slope = np.divide(
                    weighted,
                    total,
                    out=np.zeros_like(total),
                    where=lit,
                )
                slope = np.where(lit, slope, np.max(slope, initial=0))

            # the slope is also the signal of a single photon, which is the
            # smallest signal the shot noise can be estimated from.
            variance = variance_read + slope * np.maximum(data, slope)

        variance = np.maximum(variance, self.variance_min)

        # a pixel which the instrument does not model has no part in the
        # inversion, whatever the images hold there
        return np.where(where, variance, 0)

    def __call__(
        self,
        images: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
        guess: None | na.AbstractScalar | na.AbstractFunctionArray = None,
        verbose: bool = False,
    ) -> "RegressionInversionResult":
        """
        Reconstruct a scene using the observed images.

        Parameters
        ----------
        images
            The observed images used to calculate the reconstruction,
            as a function of their coordinates.
            Must be evaluated on the same position coordinates as
            :attr:`~ctis.instruments.AbstractInstrument.coordinates_sensor`
            attribute of :attr:`instrument`, to within the rounding of
            double precision.
            They can have no axes beyond those of the channels and the
            sensor.
        guess
            The scene from which to start the iteration.
            This only affects how many iterations are needed, not the result,
            so it is useful for continuing from a previous reconstruction.
            If :obj:`None` (the default), the iteration starts from
            :attr:`prior`, or from a uniform scene if there is no prior.
        verbose
            Whether to print the merit function at every iteration.
        """
        instrument = self.instrument

        # the images are given with their coordinates, which are checked
        # here, once, and the iteration takes their values alone
        if not isinstance(images, na.AbstractFunctionArray):
            raise TypeError(
                f"The images should be given with their coordinates, as a "
                f"`FunctionArray`, but they are a `{type(images).__name__}`."
            )
        outputs = instrument._values_image(images, integrate=True, name="images")

        matrices = instrument.matrices(dtype=self.dtype, backward=False)

        shape_scene = matrices.shape_scene
        shape_channel = matrices.shape_channel
        shape_images = matrices.shape_images

        for ax in na.shape(outputs):
            if ax not in shape_images:
                raise ValueError(
                    f"`images` has an axis, {ax!r}, which is not one of the "
                    f"axes of the instrument, {tuple(shape_images)}."
                )

        unit, factor_unit, energy = self._factor_unit(matrices)

        dtype = np.dtype(self.dtype)

        # the exact transpose of the forward model, which is a view of it
        matrix = matrices.forward
        matrix_transpose = matrix.T

        dims_images = tuple(shape_images.values())
        num_channel = math.prod(shape_channel.values())

        where = np.broadcast_to(matrices.where, dims_images)
        where = where.reshape(num_channel, -1)

        unit_images = matrices.unit_images
        data = aligned(na.nominal(outputs), shape=shape_images, unit=unit_images)
        if data is None:
            reason = unaligned(na.nominal(outputs), shape_images, unit_images)
            raise ValueError(f"The array of the images {reason}.")
        data = np.broadcast_to(data, dims_images).reshape(num_channel, -1)
        data = np.where(where, data, 0)

        num_voxel = matrix.shape[1]

        # the uniform scene which reproduces the total measured signal sets
        # the scale of the problem, so the penalty is dimensionless and the
        # iteration works with numbers of order unity.
        ones = np.ones(num_voxel, dtype=dtype)
        total_ones = _sum(matrix @ ones)
        total_data = _sum(data)
        if (total_ones > 0) and (total_data > 0):
            scale = total_data / total_ones
        else:
            scale = 1.0

        # from here on the scene is expressed in units of the reference
        # radiance.
        def forward(scene: np.ndarray) -> np.ndarray:
            return (matrix @ scene) * dtype.type(scale)

        def transpose(images: np.ndarray) -> np.ndarray:
            return (matrix_transpose @ images) * dtype.type(scale)

        variance = self._variance(
            outputs=outputs,
            matrices=matrices,
            data=data,
            where=where,
        )
        weight = np.divide(
            1,
            variance,
            out=np.zeros(variance.shape),
            where=variance > 0,
        )

        d = np.asarray(data, dtype=dtype).reshape(-1)
        w = np.asarray(weight, dtype=dtype).reshape(-1)
        weighted = weight > 0
        num_sample = max(int(np.count_nonzero(weighted)), 1)
        num_sample_channel = np.maximum(np.count_nonzero(weighted, axis=~0), 1)

        alpha = self.alpha
        l1_ratio = self.l1_ratio
        l1 = alpha * l1_ratio / num_voxel
        l2 = alpha * (1 - l1_ratio) / num_voxel

        if self.prior is not None:
            x0 = self._array_scene(matrices, self.prior, "prior") / dtype.type(scale)
        else:
            x0 = np.zeros(num_voxel, dtype=dtype)

        if self.penalty_weights is not None:
            c = self._array_scene(
                matrices,
                self.penalty_weights,
                "penalty_weights",
                dimensionless=True,
            )
            if np.any(c < 0):
                raise ValueError("`penalty_weights` must be nonnegative.")
        else:
            c = ones

        # the linear part of the penalty
        q = l1 * c - l2 * x0

        if guess is not None:
            x = self._array_scene(matrices, guess, "guess") / dtype.type(scale)
            x = np.maximum(x, 0)
        else:
            # every step of the iteration is driven by the measurement, so
            # starting from the prior leaves it in place wherever the
            # measurement has nothing to say.
            x = np.maximum(x0, 0)

        def gradient(image: np.ndarray) -> np.ndarray:
            # the gradient of the first term of the merit function, in terms
            # of the image predicted by the current scene
            return transpose(w * (image - d)) / dtype.type(num_sample)

        def merit(x: np.ndarray, image: np.ndarray) -> float:
            result = _sum(w * np.square(image - d)) / (2 * num_sample)
            result = result + l1 * _sum(c * x)
            result = result + l2 * _sum(np.square(x - x0)) / 2
            return result

        def gap(x: np.ndarray, image: np.ndarray, f: float) -> tuple[float, float]:
            # an upper bound on the difference between the merit function and
            # its minimum, found by evaluating the dual of the merit function,
            # and the sum of the magnitudes of the terms it is the sum of,
            # which sets the rounding error of the gap itself.
            g = gradient(image)
            if l2 > 0:
                v = -(g + q)
                primal = l2 * np.square(x) / 2
                cross = -x * v
                dual = np.square(np.maximum(v, 0)) / (2 * l2)
                result = _sum(primal + cross + dual)
                magnitude = _sum(primal + np.abs(cross) + dual)
                return result, magnitude
            # without the l2 penalty the dual is constrained, and the residual
            # must be scaled until it is feasible.
            negative = g < 0
            if np.any(negative):
                ratio = np.divide(q, -g, out=np.ones_like(g), where=negative)
                factor = min(1.0, float(ratio.min()))
            else:
                factor = 1.0
            residual = image - d
            square = factor * factor * _sum(w * np.square(residual)) / 2
            product = w * residual * d
            dual = -square - factor * _sum(product)
            magnitude = f + (square + factor * _sum(np.abs(product))) / num_sample
            return f - dual / num_sample, magnitude

        # Since the forward model has no negative elements, the first term of
        # the merit function is bounded from above by a paraboloid which is
        # separable in the voxels, with these curvatures. Each voxel then
        # takes a step of its own size, which is much faster than a single
        # step size when the weights of the pixels span orders of magnitude.
        curvature = transpose(w * forward(ones)) / dtype.type(num_sample)

        tolerance = 10 * np.finfo(dtype).eps

        image = forward(x)
        f = merit(x, image)

        x_old = x
        image_old = image
        momentum = 1.0

        solutions = []
        chi2 = []
        correlation = []
        objective = []

        gap_relative = np.inf
        f_check = np.inf

        message = f"Max number of iterations ({self.num_iteration}) exceeded."
        success = False
        num_iteration = self.num_iteration

        for i in range(self.num_iteration):

            residual = (d - image).reshape(num_channel, -1)
            chi2_i = (w.reshape(num_channel, -1) * np.square(residual)).sum(
                axis=~0,
                dtype=np.float64,
            )
            chi2.append(chi2_i / num_sample_channel)
            correlation.append(
                _pearsonr(image.reshape(num_channel, -1), residual, where)
            )
            objective.append(f)

            if self.intermediate:
                solutions.append(x * dtype.type(scale))

            if verbose:  # pragma: nocover
                print(f"{i=}, merit={f}, chi2={chi2[~0].mean()}, {momentum=}")

            if (i % self.num_iteration_check == 0) and (i > 0):
                value_gap, magnitude_gap = gap(x, image, f)
                rounding_gap = tolerance * magnitude_gap
                gap_relative = value_gap / max(f, np.finfo(float).tiny)
                if abs(value_gap) <= rounding_gap:
                    # a merit function which is as small as rounding allows,
                    # as it is if the measurement is fit to within rounding,
                    # has a gap which is rounding error alone, of either
                    # sign, which no iteration can make smaller.
                    message = (
                        f"The duality gap, {value_gap:.3g}, is within the "
                        f"rounding error of its computation, {rounding_gap:.3g}."
                    )
                    success = True
                elif gap_relative <= self.threshold_convergence:
                    message = (
                        f"The relative duality gap is {gap_relative:.3g}, less "
                        f"than {self.threshold_convergence}."
                    )
                    success = True
                elif (l2 == 0) and (f_check - f) <= self.threshold_convergence * f:
                    # without the l2 penalty the dual is only a tight bound
                    # very close to the minimum, so also accept a merit
                    # function which has stopped decreasing.
                    message = (
                        f"The merit function decreased by less than "
                        f"{self.threshold_convergence} of its value over the "
                        f"last {self.num_iteration_check} iterations."
                    )
                    success = True
                f_check = f
                if success:
                    num_iteration = i + 1
                    break

            momentum_new = (1 + np.sqrt(1 + 4 * momentum * momentum)) / 2
            beta = dtype.type((momentum - 1) / momentum_new)

            # extrapolate the scene, and the image by linearity
            z = x + beta * (x - x_old)
            image_z = image + beta * (image - image_old)

            # minimize the paraboloid plus the penalty, which has a closed
            # form in every voxel
            x_new = curvature * z - (gradient(image_z) + q)
            x_new = x_new / np.maximum(curvature + l2, 1e-30)
            x_new = np.maximum(x_new, 0).astype(dtype, copy=False)
            image_new = forward(x_new)
            f_new = merit(x_new, image_new)

            if f_new > f * (1 + tolerance):
                if beta > 0:
                    # the momentum overshot, restart from the current scene
                    x_old = x
                    image_old = image
                    momentum = 1.0
                else:
                    # a step without momentum can only increase the merit
                    # function through rounding errors, so be more cautious
                    curvature = 2 * curvature
                continue

            x_old = x
            image_old = image
            x = x_new
            image = image_new
            f = f_new
            momentum = momentum_new

        else:
            warnings.warn(message)

        solution = x * dtype.type(scale)

        if self.intermediate:
            solutions = np.stack(solutions[:num_iteration])
        else:
            solutions = solution[np.newaxis]

        # the solutions in the unit asked for
        if energy is not None:
            solutions = solutions * energy
        solutions = (solutions * dtype.type(factor_unit)).astype(dtype, copy=False)

        dims_scene = tuple(shape_scene.values())
        solutions = solutions.reshape((len(solutions),) + dims_scene)

        axis_iteration = self.axis_iteration

        solutions = na.FunctionArray(
            inputs=instrument.coordinates_scene,
            outputs=na.ScalarArray(
                ndarray=solutions << unit,
                axes=(axis_iteration, *shape_scene),
            ),
        )

        dims_merit = (num_iteration,) + tuple(shape_channel.values())
        axes_merit = (axis_iteration, *shape_channel)

        mean_chi_squared = na.ScalarArray(
            ndarray=np.stack(chi2[:num_iteration]).reshape(dims_merit),
            axes=axes_merit,
        )
        correlation_residual = na.ScalarArray(
            ndarray=np.stack(correlation[:num_iteration]).reshape(dims_merit),
            axes=axes_merit,
        )
        objective = na.ScalarArray(
            ndarray=np.array(objective[:num_iteration]),
            axes=(axis_iteration,),
        )

        return RegressionInversionResult(
            solutions=solutions,
            success=success,
            images=images,
            inverter=self,
            message=message,
            num_iteration=num_iteration,
            mean_chi_squared=mean_chi_squared,
            correlation_residual=correlation_residual,
            objective=objective,
            duality_gap=gap_relative,
            scale=scale << matrices.unit_scene,
        )


@dataclasses.dataclass
class RidgeInverter(
    ElasticNetInverter,
):
    r"""
    Reconstruct a scene using nonnegative ridge regression,
    an :class:`ElasticNetInverter` where the penalty is purely :math:`\ell_2`.

    This spreads the radiance over all of the voxels consistent with the
    measurement, as close to :attr:`prior` as the measurement allows.
    """

    l1_ratio: float = dataclasses.field(default=0, init=False)
    r"""
    The fraction of the penalty which is :math:`\ell_1`,
    which is zero for ridge regression.
    """


@dataclasses.dataclass
class LassoInverter(
    ElasticNetInverter,
):
    r"""
    Reconstruct a scene using nonnegative lasso regression,
    an :class:`ElasticNetInverter` where the penalty is purely :math:`\ell_1`.

    This concentrates the radiance into as few voxels as possible.
    Since there are many more voxels than pixels, the reconstruction is
    generally not unique, and :attr:`prior` is ignored.
    """

    l1_ratio: float = dataclasses.field(default=1, init=False)
    r"""
    The fraction of the penalty which is :math:`\ell_1`,
    which is one for lasso regression.
    """


@dataclasses.dataclass
class RegressionInversionResult(
    IterativeInversionResult,
):
    """The results of a regression inversion attempt."""

    objective: na.ScalarArray = dataclasses.MISSING
    """
    The merit function at each iteration.

    This never increases from one iteration to the next.
    """

    duality_gap: float = dataclasses.MISSING
    """
    The last evaluation of the duality gap, as a fraction of the merit
    function.

    This is an upper bound on how far the merit function of :attr:`solution`
    is above its minimum.
    """

    scale: u.Quantity = dataclasses.MISSING
    """
    The reference radiance used to make the penalty dimensionless,
    the uniform scene which reproduces the total measured signal.
    """
