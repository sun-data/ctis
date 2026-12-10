import warnings
import dataclasses
import pytest
import numpy as np
import scipy.optimize
import astropy.units as u
import astropy.constants
import named_arrays as na
import ctis
from ctis.instruments._instruments_test import _instrument_optika
from .._iterative._iterative_test import AbstractTestAbstractIterativeInverter

wavelength_rest = 630 * u.AA


def _instrument(
    num_velocity: int,
    num_scene: int,
    num_sensor: int,
    num_channel: int,
    dispersion: u.Quantity,
) -> ctis.instruments.IdealInstrument:
    """An ideal instrument of the given size."""
    velocity = na.linspace(-200, 200, axis="wavelength", num=num_velocity + 1)
    velocity = velocity * u.km / u.s
    coordinates_scene = na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=na.Cartesian2dVectorLinearSpace(
            start=-4 * u.arcsec,
            stop=+4 * u.arcsec,
            axis=na.Cartesian2dVectorArray("scene_x", "scene_y"),
            num=num_scene + 1,
        ),
    )
    coordinates_sensor = na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=na.Cartesian2dVectorArray(
            x=na.arange(0, num_sensor + 1, axis="sensor_x") * u.pix,
            y=na.arange(0, num_sensor + 1, axis="sensor_y") * u.pix,
        ),
    )
    angle = na.linspace(0, 360, num=num_channel, axis="channel", endpoint=False)
    angle = angle * u.deg
    return ctis.instruments.IdealInstrument(
        area_effective=1 * u.cm**2,
        timedelta_exposure=20 * u.s,
        plate_scale=8 / num_scene * u.arcsec / u.pix,
        dispersion=dispersion,
        angle=angle,
        wavelength_ref=wavelength_rest,
        position_ref=num_sensor / 2 * u.pix,
        coordinates_scene=coordinates_scene,
        coordinates_sensor=coordinates_sensor,
        channel=angle,
        axis_channel="channel",
        axis_wavelength="wavelength",
        axis_scene_xy=("scene_x", "scene_y"),
        axis_sensor_xy=("sensor_x", "sensor_y"),
    )


#: an underdetermined instrument, with more voxels than pixels
instrument = _instrument(
    num_velocity=12,
    num_scene=16,
    num_sensor=24,
    num_channel=3,
    dispersion=0.105 * u.AA / u.pix,
)

axes_scene = ("wavelength", "scene_x", "scene_y")
axes_images = ("channel", "sensor_x", "sensor_y")

scene = ctis.scenes.gaussians(instrument.coordinates_scene)
scene = scene.replace(outputs=scene.outputs.to(u.erg / (u.cm**2 * u.sr * u.s * u.AA)))
images = instrument.image(scene, noise=False)
images_uncertain = instrument.image(scene, noise=False, uncertainty=True)
images_noisy = images.replace(
    outputs=na.ScalarArray(
        ndarray=np.random.default_rng(0).poisson(images.outputs.ndarray.value)
        << u.electron,
        axes=images.outputs.axes,
    ),
)

unit = ctis.inverters.ElasticNetInverter(instrument=instrument).unit_scene

#: the radiance per steradian, in which the brightness of the random scenes
#: below is given
factor_steradian = (u.erg / (u.cm**2 * u.sr * u.s * u.AA)).to(unit)

prior = scene.outputs.mean(("scene_x", "scene_y"))
penalty_weights = na.ScalarArray(
    ndarray=1 + np.arange(16 * 16).reshape(16, 16) / 100,
    axes=("scene_x", "scene_y"),
)


class AbstractTestAbstractRegressionInverter(
    AbstractTestAbstractIterativeInverter,
):

    def test_alpha(self, a: ctis.inverters.AbstractRegressionInverter):
        assert a.alpha >= 0

    def test_l1_ratio(self, a: ctis.inverters.AbstractRegressionInverter):
        assert 0 <= a.l1_ratio <= 1


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        ctis.inverters.ElasticNetInverter(
            instrument=instrument,
        ),
        ctis.inverters.ElasticNetInverter(
            instrument=instrument,
            dtype=np.float32,
        ),
        ctis.inverters.ElasticNetInverter(
            instrument=instrument,
            alpha=1e-3,
            l1_ratio=0.2,
            prior=prior,
            penalty_weights=penalty_weights,
        ),
        ctis.inverters.ElasticNetInverter(
            instrument=instrument,
            num_iteration=25,
            intermediate=True,
        ),
        ctis.inverters.ElasticNetInverter(
            instrument=instrument,
            alpha=0,
        ),
        ctis.inverters.RidgeInverter(
            instrument=instrument,
        ),
        ctis.inverters.LassoInverter(
            instrument=instrument,
        ),
    ],
)
class TestElasticNetInverter(
    AbstractTestAbstractRegressionInverter,
):

    @pytest.mark.parametrize("images", [images, images_uncertain])
    @pytest.mark.parametrize("guess", [None, scene])
    def test__call__(
        self,
        a: ctis.inverters.ElasticNetInverter,
        images: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
        guess: None | na.AbstractFunctionArray,
    ):
        # whether the iteration converges within its cap depends on the
        # configuration, so the warning is neither required nor forbidden here
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = super().test__call__(a=a, images=images, guess=guess)

        assert isinstance(result, ctis.inverters.RegressionInversionResult)

        axis_iteration = a.axis_iteration

        solution = result.solution.outputs
        assert np.all(solution >= 0)
        assert solution.unit.is_equivalent(a.unit_scene)
        assert solution.ndarray.dtype == a.dtype

        assert result.solutions.outputs.shape[axis_iteration] == (
            result.num_iteration if a.intermediate else 1
        )

        # the merit function never increases
        objective = result.objective.ndarray
        assert objective.size == result.num_iteration
        assert np.all(np.diff(objective) <= 1e-5 * objective[:-1])

        assert result.scale > 0
        assert result.duality_gap >= -1e-6

    def test_unit_scene(self, a: ctis.inverters.ElasticNetInverter):
        assert a.unit_scene.is_equivalent(u.erg / (u.cm**2 * u.sr * u.s * u.AA))


#: an instrument small enough that the forward model can be written as a
#: dense matrix
instrument_small = _instrument(
    num_velocity=4,
    num_scene=6,
    num_sensor=12,
    num_channel=3,
    dispersion=0.2 * u.AA / u.pix,
)


def _problem_small() -> tuple[
    na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
    na.ScalarArray,
    np.ndarray,
    tuple[int, ...],
]:
    """
    A random sparse scene observed by the small instrument,
    the standard deviation of its noise, the forward model as a dense matrix,
    and the shape of the scene.
    """
    matrices = instrument_small.matrices(backward=False)

    shape = tuple(matrices.shape_scene.values())
    shape_images = tuple(matrices.shape_images.values())

    rng = np.random.default_rng(1)
    truth = np.where(rng.random(shape) < 0.3, rng.random(shape), 0)
    truth = truth * 3e3 * factor_steradian

    matrix = matrices.forward.toarray()

    image = matrix @ truth.ravel()
    data = rng.poisson(image).astype(float)
    sigma = np.sqrt(np.maximum(data, 1) + np.square(4.0))

    images = na.FunctionArray(
        inputs=instrument_small.coordinates_sensor,
        outputs=na.ScalarArray(
            ndarray=data.reshape(shape_images) << u.electron,
            axes=tuple(matrices.shape_images),
        ),
    )
    uncertainty = na.ScalarArray(
        ndarray=sigma.reshape(shape_images) << u.electron,
        axes=tuple(matrices.shape_images),
    )

    return images, uncertainty, matrix, shape


@pytest.mark.parametrize(
    argnames="alpha,l1_ratio,has_prior,has_weights",
    argvalues=[
        (1, 0.5, False, False),
        (10, 0.0, True, False),
        (1, 0.7, True, True),
        (0.3, 0.5, False, True),
    ],
)
def test__call__nnls(
    alpha: float,
    l1_ratio: float,
    has_prior: bool,
    has_weights: bool,
):
    r"""
    A nonnegative elastic net is a nonnegative least-squares problem in
    disguise: the :math:`\ell_2` penalty appends one row per voxel to the
    matrix, and the :math:`\ell_1` penalty shifts the prior of those rows.
    The reconstruction must match an independent solution of that problem.
    """
    images, uncertainty, matrix, shape = _problem_small()
    num_sample, num_voxel = matrix.shape

    rng = np.random.default_rng(2)
    x0 = rng.random(shape) * 2e3 * factor_steradian if has_prior else np.zeros(shape)
    c = 0.2 + 2 * rng.random(shape) if has_weights else np.ones(shape)

    inverter = ctis.inverters.ElasticNetInverter(
        instrument=instrument_small,
        alpha=alpha,
        l1_ratio=l1_ratio,
        prior=na.ScalarArray(x0 << unit, axes=axes_scene) if has_prior else None,
        penalty_weights=na.ScalarArray(c, axes=axes_scene) if has_weights else None,
        uncertainty=uncertainty,
        threshold_convergence=1e-10,
        num_iteration=20000,
    )
    result = inverter(images)

    assert result.success
    assert result.duality_gap <= 1e-10

    scale = result.scale.to_value(unit)
    data = images.outputs.ndarray.to_value(u.electron).ravel()
    w = 1 / np.square(uncertainty.ndarray.to_value(u.electron).ravel())

    l1 = alpha * l1_ratio / num_voxel
    l2 = alpha * (1 - l1_ratio) / num_voxel
    shift = x0.ravel() / scale - l1 * c.ravel() / l2

    matrix_augmented = np.concatenate(
        [
            np.sqrt(w / num_sample)[:, np.newaxis] * matrix * scale,
            np.sqrt(l2) * np.eye(num_voxel),
        ]
    )
    data_augmented = np.concatenate(
        [
            np.sqrt(w / num_sample) * data,
            np.sqrt(l2) * shift,
        ]
    )
    expected, _ = scipy.optimize.nnls(matrix_augmented, data_augmented)
    expected = expected * scale

    solution = result.solution.outputs.ndarray.to_value(unit).ravel()

    assert np.allclose(solution, expected, atol=1e-4 * expected.max())

    # the scene is sparse, and the constraint finds the empty voxels exactly
    assert np.any(solution == 0)


def test__call__lasso():
    """
    Without an :math:`\\ell_2` penalty there is no closed form to compare to,
    so check the optimality conditions directly: the gradient of the merit
    function must vanish in every voxel which is filled, and must not be
    negative in any voxel which is empty.
    """
    images, uncertainty, matrix, shape = _problem_small()
    num_sample, num_voxel = matrix.shape

    alpha = 1

    inverter = ctis.inverters.LassoInverter(
        instrument=instrument_small,
        alpha=alpha,
        uncertainty=uncertainty,
        threshold_convergence=1e-10,
        num_iteration=20000,
    )
    result = inverter(images)

    assert result.success

    scale = result.scale.to_value(unit)
    data = images.outputs.ndarray.to_value(u.electron).ravel()
    w = 1 / np.square(uncertainty.ndarray.to_value(u.electron).ravel())

    solution = result.solution.outputs.ndarray.to_value(unit).ravel() / scale

    matrix = matrix * scale
    gradient = matrix.T @ (w * (matrix @ solution - data)) / num_sample
    gradient = gradient + alpha / num_voxel

    filled = solution > 0
    tolerance = 1e-4 * np.abs(gradient).max()

    assert np.any(filled)
    assert np.any(~filled)
    assert np.all(np.abs(gradient[filled]) < tolerance)
    assert np.all(gradient[~filled] > -tolerance)


def test__call__guess():
    """
    The merit function has a single minimum,
    so the reconstruction must not depend on where the iteration starts.
    """
    inverter = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        alpha=1,
        threshold_convergence=1e-8,
        num_iteration=20000,
    )

    result_a = inverter(images_noisy)
    result_b = inverter(images_noisy, guess=10 * scene)

    assert result_a.success
    assert result_b.success

    solution_a = result_a.solution.outputs.ndarray
    solution_b = result_b.solution.outputs.ndarray

    assert np.abs(solution_a - solution_b).max() < 1e-3 * solution_a.max()


def test__call__prior():
    """
    As the penalty becomes very strong, ridge regression must return the prior.

    The prior fits the noiseless measurement to within rounding, so the
    merit function starts as small as rounding allows, and the iteration
    stops once the duality gap is within its own rounding error.
    """
    inverter = ctis.inverters.RidgeInverter(
        instrument=instrument,
        alpha=1e12,
        prior=scene,
    )
    result = inverter(images)

    assert np.allclose(result.solution.outputs, scene.outputs)

    assert result.success
    assert result.num_iteration == inverter.num_iteration_check + 1
    assert "rounding error" in result.message


def test__call__penalty_weights():
    """
    A large weight on some of the voxels must push the radiance out of them.
    """
    kwargs = dict(
        instrument=instrument,
        alpha=1e-1,
        l1_ratio=0.9,
    )

    where = instrument.coordinates_scene.position.x.cell_centers() > 0 * u.arcsec
    weights = np.where(where, 1e6, 1)

    result = ctis.inverters.ElasticNetInverter(**kwargs)(images)
    result_weighted = ctis.inverters.ElasticNetInverter(
        penalty_weights=weights,
        **kwargs,
    )(images)

    total = result.solution.outputs.sum(where=where)
    total_weighted = result_weighted.solution.outputs.sum(where=where)

    assert total > 0
    assert total_weighted < 1e-3 * total


def test__call__uncertainty():
    """
    For an ideal instrument without read noise, the default uncertainty is the
    shot noise of the measured signal, floored at one photon.
    """
    kwargs = dict(
        instrument=instrument,
        num_iteration=50,
    )

    width = np.sqrt(np.maximum(images.outputs.to_value(u.electron), 1)) * u.electron

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ctis.inverters.ElasticNetInverter(**kwargs)(images)
        result_explicit = ctis.inverters.ElasticNetInverter(
            uncertainty=width,
            **kwargs,
        )(images)

    assert np.allclose(result.solution.outputs, result_explicit.solution.outputs)

    # a pixel whose variance is zero is ignored instead of dividing by zero
    inverter_zero = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        uncertainty=np.where(images.outputs > 0 * u.electron, width, 0 * u.electron),
        num_iteration=20,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result_zero = inverter_zero(images)

    assert np.all(np.isfinite(result_zero.solution.outputs))


def _noise_model(
    a: ctis.instruments.AbstractLinearInstrument,
    data: na.AbstractScalar,
) -> na.AbstractScalar:
    """
    The standard deviation of the noise which the inverters assume of
    measured images by default, found from the noise model of the instrument
    itself: the read noise plus a term proportional to the measurement, with
    both coefficients found by asking the instrument for the uncertainty of
    an empty and of a uniform scene, floored at the signal of one photon.
    """
    unit_scene = ctis.inverters.ElasticNetInverter(instrument=a).unit_scene
    matrices = a.matrices(backward=False)
    shape_scene = matrices.shape_scene
    axes = tuple(matrices.shape_images)

    def _noise(value: float) -> tuple[np.ndarray, np.ndarray]:
        uniform = na.ScalarArray.ones(shape_scene) * value * unit_scene
        result = a.image(uniform, noise=False, uncertainty=True).outputs
        nominal = result.nominal.ndarray_aligned(axes).to_value(u.electron)
        width = result.width.ndarray_aligned(axes).to_value(u.electron)
        return nominal, width

    _, width_empty = _noise(0)
    nominal, width = _noise(1)

    # a pixel which a uniform scene does not reach is given the largest
    # variance-to-mean ratio of any other
    variance_read = np.square(width_empty)
    lit = nominal > 0
    slope = np.divide(
        np.square(width) - variance_read,
        nominal,
        out=np.zeros_like(nominal),
        where=lit,
    )
    slope = np.where(lit, slope, slope.max())

    data = data.ndarray_aligned(axes).to_value(u.electron)
    result = np.sqrt(variance_read + slope * np.maximum(data, slope))

    return na.ScalarArray(result << u.electron, axes=axes)


def test__call__lines():
    """
    A scene of two spectral lines, which overlap on the sensors and each have
    a quantum yield of their own, is reconstructed with an axis for the
    lines, and with the noise that the instrument's own noise model gives,
    which weighs the variance-to-mean ratio of each line by what a uniform
    scene brings from it.
    """
    wavelength_lines = na.ScalarArray([630.0, 630.1] * u.AA, axes="line")
    velocity = na.linspace(-200, 200, axis="wavelength", num=13) * u.km / u.s
    wavelength_lines = wavelength_lines * (1 + velocity / astropy.constants.c)
    wavelength_lines = wavelength_lines.to(u.AA)

    instrument_lines = dataclasses.replace(
        instrument,
        coordinates_scene=na.SpectralPositionalVectorArray(
            wavelength=wavelength_lines,
            position=instrument.coordinates_scene.position,
        ),
        coordinates_sensor=na.SpectralPositionalVectorArray(
            wavelength=wavelength_lines,
            position=instrument.coordinates_sensor.position,
        ),
        axis_line="line",
        quantum_yield=na.ScalarArray(np.array([3.75, 2.99]), axes="line")
        * u.electron
        / u.photon,
    )

    scene_lines = na.stack(
        arrays=[
            scene.outputs,
            scene.outputs[dict(wavelength=slice(None, None, -1))] / 2,
        ],
        axis="line",
    )
    images_lines = instrument_lines.image(scene_lines, noise=False)

    kwargs = dict(
        instrument=instrument_lines,
        num_iteration=30,
    )

    width = _noise_model(instrument_lines, images_lines.outputs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ctis.inverters.ElasticNetInverter(**kwargs)(images_lines)
        result_explicit = ctis.inverters.ElasticNetInverter(
            uncertainty=width,
            **kwargs,
        )(images_lines)

    solution = result.solution.outputs
    assert solution.shape["line"] == 2
    assert np.all(solution >= 0)

    assert np.allclose(solution, result_explicit.solution.outputs, rtol=1e-8)


def test__call__where_sensor():
    """
    The pixels which the instrument does not model have no part in the
    inversion, whatever the images hold there.
    """
    where = na.ScalarArray.ones(
        shape=dict(channel=3, sensor_x=24, sensor_y=24),
        dtype=bool,
    )
    where[dict(channel=0, sensor_x=slice(8, 12))] = False
    instrument_where = dataclasses.replace(instrument, where_sensor=where)

    inverter = ctis.inverters.ElasticNetInverter(
        instrument=instrument_where,
        num_iteration=30,
    )

    outputs = images.outputs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = inverter(images.replace(outputs=np.where(where, outputs, 0)))
        result_nan = inverter(images.replace(outputs=np.where(where, outputs, np.nan)))
        result_all = ctis.inverters.ElasticNetInverter(
            instrument=instrument,
            num_iteration=30,
        )(images)

    solution = result.solution.outputs
    assert np.all(solution == result_nan.solution.outputs)
    assert np.all(np.isfinite(result.mean_chi_squared))
    assert np.any(solution != result_all.solution.outputs)

    # the iteration starts from an empty scene, whose images are constant
    # and have no correlation with anything, and those of every iteration
    # after it are not
    correlation = result.correlation_residual
    assert np.all(np.isnan(correlation[{inverter.axis_iteration: 0}]))
    assert np.all(np.isfinite(correlation[{inverter.axis_iteration: slice(1, None)}]))


#: a small instrument on a linear system of :mod:`optika`, whose matrices
#: take a scene in photons, and can take one in units of energy
instrument_optika = _instrument_optika()

unit_energy = u.erg / (u.cm**2 * u.s * u.sr * u.AA)


def _scene_optika() -> na.ScalarArray:
    """A scene which fills the field of view of :data:`instrument_optika`."""
    matrices = instrument_optika.matrices(backward=False)
    result = na.random.uniform(
        low=1,
        high=2,
        shape_random=matrices.shape_scene,
        seed=0,
    )
    return result * 1e3 * matrices.unit_scene


def test__call__energy():
    """
    An instrument whose matrices take a scene in photons reconstructs one in
    units of energy if asked to, the reconstruction in photons times the
    energy of the photons of each voxel, and takes a prior in units of energy.
    """
    matrices = instrument_optika.matrices(backward=False)
    assert matrices.energy is not None

    images_optika = instrument_optika.image(_scene_optika(), noise=False)

    energy = matrices.energy * matrices.unit_energy
    energy = na.ScalarArray(energy, axes=tuple(matrices.shape_scene))

    kwargs = dict(
        instrument=instrument_optika,
        prior=(_scene_optika().mean() * energy.mean()).to(unit_energy),
        num_iteration=20,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ctis.inverters.RidgeInverter(**kwargs)(images_optika)
        result_energy = ctis.inverters.RidgeInverter(unit=unit_energy, **kwargs)(
            images_optika
        )

    solution = result.solution.outputs
    solution_energy = result_energy.solution.outputs

    assert solution.unit == matrices.unit_scene
    assert solution_energy.unit == unit_energy
    assert np.allclose(solution_energy, solution * energy, rtol=1e-10)


def test_unit_scene_without_matrices():
    """
    An instrument which cannot be expressed as a pair of sparse matrices has
    no unit of a scene that the inverter can give, and cannot be inverted.
    """
    instrument_wavelength = dataclasses.replace(
        instrument,
        quantum_yield=na.ScalarArray(np.ones(12), axes="wavelength")
        * u.electron
        / u.photon,
    )
    inverter = ctis.inverters.ElasticNetInverter(instrument=instrument_wavelength)

    with pytest.raises(ValueError, match="cannot be expressed as a pair of sparse"):
        inverter.unit_scene

    with pytest.raises(ValueError, match="cannot be expressed as a pair of sparse"):
        inverter(images)


@pytest.mark.parametrize(
    argnames="inverter",
    argvalues=[
        ctis.inverters.ElasticNetInverter(instrument=instrument),
        ctis.inverters.LassoInverter(instrument=instrument),
    ],
)
def test__call__empty(inverter: ctis.inverters.ElasticNetInverter):
    """An observation of nothing must be reconstructed as nothing."""
    result = inverter(images.replace(outputs=0 * images.outputs))

    assert result.success
    assert np.all(result.solution.outputs == 0)


def test__call__unweighted():
    """If every pixel is ignored, only the penalty remains."""
    inverter = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        uncertainty=0 * u.electron,
    )
    result = inverter(images)

    assert result.success
    assert np.all(result.solution.outputs == 0)


def test__call__recovery():
    """
    A noiseless observation must be reproduced by the reconstruction.
    """
    inverter = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        alpha=1e-4,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = inverter(images)

    assert np.all(result.mean_chi_squared[{inverter.axis_iteration: ~0}] < 1)

    axis = "wavelength"
    r = na.stats.pearsonr(
        scene.outputs.sum(axis),
        result.solution.outputs.sum(axis),
        axis=("scene_x", "scene_y"),
    )
    assert r > 0.9


def test__call__unit():
    unit_new = u.W / (u.m**2 * u.sr * u.nm)
    kwargs = dict(
        instrument=instrument,
        num_iteration=20,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ctis.inverters.ElasticNetInverter(**kwargs)(images)
        result_new = ctis.inverters.ElasticNetInverter(unit=unit_new, **kwargs)(images)

    solution = result.solution.outputs.ndarray
    solution_new = result_new.solution.outputs.ndarray

    assert solution_new.unit == unit_new
    assert np.abs(solution_new - solution).max() < 1e-3 * solution.max()


@pytest.mark.parametrize(
    argnames="kwargs",
    argvalues=[
        dict(alpha=-1),
        dict(l1_ratio=-0.1),
        dict(l1_ratio=1.1),
        dict(dtype=None),
        dict(dtype=np.int64),
    ],
)
def test__post_init__invalid(kwargs: dict):
    with pytest.raises(ValueError):
        ctis.inverters.ElasticNetInverter(instrument=instrument, **kwargs)


def test__post_init__invalid_instrument():
    with pytest.raises(ValueError, match="AbstractLinearInstrument"):
        ctis.inverters.ElasticNetInverter(instrument=None)


def test__call__invalid():
    inverter = ctis.inverters.ElasticNetInverter(instrument=instrument)

    with pytest.raises(TypeError, match="with their coordinates"):
        inverter(images.outputs)

    images_shifted = images.replace(
        inputs=images.inputs.replace(position=images.inputs.position + 1 * u.pix),
    )
    with pytest.raises(ValueError, match="are not equal"):
        inverter(images_shifted)

    images_stacked = images.replace(
        outputs=na.stack([images.outputs, images.outputs], axis="time"),
    )
    with pytest.raises(ValueError, match="not one of the axes"):
        inverter(images_stacked)

    images_photons = images.replace(
        outputs=na.ScalarArray(
            ndarray=images.outputs.ndarray.value << u.photon,
            axes=images.outputs.axes,
        ),
    )
    with pytest.raises(ValueError, match="The array of the images is in units of"):
        inverter(images_photons)

    inverter_negative = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        penalty_weights=-1,
    )
    with pytest.raises(ValueError, match="nonnegative"):
        inverter_negative(images)

    inverter_prior = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        prior=1 * u.s,
    )
    with pytest.raises(ValueError, match="`prior` is in units of"):
        inverter_prior(images)

    inverter_uncertainty = ctis.inverters.ElasticNetInverter(
        instrument=instrument,
        uncertainty=1 * u.s,
    )
    with pytest.raises(ValueError, match="The uncertainty is in units of"):
        inverter_uncertainty(images)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[instrument, instrument_optika],
)
def test__call__invalid_unit(a: ctis.instruments.AbstractLinearInstrument):
    """A unit which a scene of the instrument cannot be expressed in is refused."""
    inverter = ctis.inverters.ElasticNetInverter(instrument=a, unit=u.s)
    with pytest.raises(ValueError, match="`unit` is `s`, which cannot be converted"):
        inverter(a.image(_scene_optika() if a is instrument_optika else scene))
