from typing import Any, ClassVar
import pytest
import abc
import math
import pathlib
import weakref
import warnings
import dataclasses
import importlib.metadata
import numpy as np
import scipy.ndimage
import scipy.sparse
import h5py
import astropy.units as u
import astropy.constants
import named_arrays as na
import optika
import regridding
import ctis
from ctis.instruments import _operators
from ctis.instruments import _matrices
from ctis.instruments._operators import Operators


def _scene(
    a: ctis.instruments.AbstractInstrument,
) -> na.FunctionArray[na.AbstractSpectralPositionalVectorArray, na.AbstractScalar]:
    """
    A compact spectral radiance defined on the scene grid of `a`.

    The signal occupies a single central field cell, so its dispersed image is
    contained within the sensor and the backprojection is contained within the
    scene grid. This lets the forward model conserve flux exactly through a
    round trip.
    """
    coordinates = a.coordinates_scene
    axis_x, axis_y = a.axis_scene_xy
    shape = na.shape(coordinates.position)

    values = np.zeros((shape[axis_x] - 1, shape[axis_y] - 1))
    values[values.shape[0] // 2, values.shape[1] // 2] = 1.0

    radiance = 1e-11 * u.erg / u.s / u.cm**2 / u.arcsec**2 / u.nm
    outputs = na.ScalarArray(values, axes=(axis_x, axis_y)) * radiance
    return na.FunctionArray(inputs=coordinates, outputs=outputs)


def _scene_frames(
    a: ctis.instruments.IdealInstrument,
    shape_frames: dict[str, int],
) -> na.FunctionArray[na.AbstractSpectralPositionalVectorArray, na.ScalarArray]:
    """
    A different random scene for each of several frames, defined on the scene
    grid of `a`, which fills the field of view.
    """
    operators = a._operators()
    values = na.random.uniform(
        low=1,
        high=2,
        shape_random=operators.shape_scene | shape_frames,
        seed=0,
    )
    return na.FunctionArray(
        inputs=a.coordinates_scene,
        outputs=values * operators.unit_scene,
    )


def _where_sensor(
    a: ctis.instruments.AbstractInstrument,
) -> na.ScalarArray:
    """
    The pixels of the sensor of `a` which an instrument models if it leaves
    out those which the light of the scene of :func:`_scene` lands on in the
    first channel, and a border of one pixel around every sensor.
    """
    image = a.image(_scene(a).outputs, noise=False).outputs
    axes = (*a._axis_channel, *a.axis_sensor_xy)

    lit = na.value(image) > 0

    result = na.ScalarArray.ones({ax: image.shape[ax] for ax in axes}, dtype=bool)
    first = {ax: 0 for ax in a._axis_channel}
    result[first] = ~lit[first]
    for ax in a.axis_sensor_xy:
        result[{ax: 0}] = False
        result[{ax: ~0}] = False

    return result


def _coordinates_kind(
    c: (
        na.AbstractSpectralPositionalVectorArray
        | na.AbstractDopplerPositionalVectorArray
    ),
) -> na.AbstractSpectralPositionalVectorArray | na.AbstractDopplerPositionalVectorArray:
    """
    The coordinates `c` in the other kind of vector: a spectral one for a
    Doppler one, and the reverse.
    """
    if isinstance(c, na.AbstractDopplerPositionalVectorArray):
        return na.SpectralPositionalVectorArray(
            wavelength=c.wavelength,
            position=c.position,
        )

    return na.DopplerPositionalVectorArray(
        wavelength=c.wavelength,
        wavelength_rest=c.wavelength.mean(),
        position=c.position,
    )


def _coordinates_same(
    a: ctis.instruments.AbstractInstrument,
) -> dict[
    str,
    na.AbstractSpectralPositionalVectorArray | na.AbstractDopplerPositionalVectorArray,
]:
    """
    The grid of the scene of `a`, written in other ways which leave it the
    same grid.
    """
    c = a.coordinates_scene
    position = c.position.explicit
    unit = position.x.unit

    # another unit and back leaves the rounding which the check is for
    position_back = position.to(u.rad).to(unit)
    assert not np.all(position_back == position)

    result = {
        "another kind of vector": _coordinates_kind(c),
        "through another unit and back": c.replace(position=position_back),
        "in other units": c.replace(
            wavelength=c.wavelength.to(u.m),
            position=position.to(u.deg),
        ),
        "off by the rounding of its arithmetic": c.replace(
            wavelength=c.wavelength * (1 - 1e-12),
            position=position * (1 + 1e-12),
        ),
    }

    # the rest wavelength of a Doppler grid is part of it
    if isinstance(c, na.AbstractDopplerPositionalVectorArray):
        result["a rest wavelength in other units"] = c.replace(
            wavelength_rest=c.wavelength_rest.to(u.nm),
        )

    return result


def _coordinates_other(
    c: (
        na.AbstractSpectralPositionalVectorArray
        | na.AbstractDopplerPositionalVectorArray
    ),
    axis: str,
    wavelengths: bool = True,
) -> dict[str, Any]:
    """
    Coordinates which are not the grid `c`: whose positions are not those of
    `c`, and, if `wavelengths`, those whose wavelengths are not its own
    either.

    Parameters
    ----------
    c
        The grid.
    axis
        An axis of the positions of `c`.
    wavelengths
        Whether the wavelengths are compared too, as they are for a scene and
        for images which are not integrated along wavelength.
    """
    position = c.position.explicit

    result = {
        "twice the size": c.replace(position=2 * position),
        "positions off by a millionth": c.replace(
            position=position * (1 + 1e-6),
        ),
        "fewer positions": c.replace(
            position=position[{axis: slice(None, -1)}],
        ),
        "positions in other units": c.replace(position=position * u.s),
        "no positions": c.replace(position=None),
        "one component of the positions": c.replace(
            position=na.Cartesian2dVectorArray(x=position.x, y=None),
        ),
        "positions alone": c.position,
        "no coordinates": None,
    }

    if wavelengths:
        result |= {
            "wavelengths off by a millionth": c.replace(
                wavelength=c.wavelength * (1 + 1e-6),
            ),
            "wavelengths in other units": c.replace(wavelength=c.wavelength * u.s),
            "no wavelengths": c.replace(wavelength=None),
        }

        # the rest wavelength of a Doppler grid is part of it
        if isinstance(c, na.AbstractDopplerPositionalVectorArray):
            result["another rest wavelength"] = c.replace(
                wavelength_rest=2 * c.wavelength_rest,
            )

    return result


def _coordinates_image_same(
    c: (
        na.AbstractSpectralPositionalVectorArray
        | na.AbstractDopplerPositionalVectorArray
    ),
    integrate: bool,
) -> dict[str, na.AbstractPositionalVectorArray]:
    """
    The coordinates `c` of images, written in other ways which leave them
    those of the same images: in the other kind of vector, and off by the
    rounding of their arithmetic.
    The wavelengths of images which are integrated along wavelength are the
    edges of their band, and are not compared, so for those any wavelengths
    leave them the same, or none.

    Parameters
    ----------
    c
        The coordinates of the images.
    integrate
        Whether the images are integrated along wavelength.
    """
    position = c.position.explicit

    result = {
        "another kind of vector": _coordinates_kind(c),
        "positions off by the rounding of their arithmetic": c.replace(
            position=position * (1 + 1e-12),
        ),
    }

    if integrate:
        result |= {
            "other wavelengths": c.replace(wavelength=2 * c.wavelength),
            "positions without wavelengths": na.PositionalVectorArray(
                position=c.position,
            ),
        }
    else:
        result["wavelengths off by the rounding of their arithmetic"] = c.replace(
            wavelength=c.wavelength * (1 - 1e-12),
        )

    return result


def _count_checks(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """
    Count the checks of the coordinates of scenes and of images, from here
    to the end of the test, as the `num` of the result.
    """
    count = dict(num=0)
    check = ctis.instruments._instruments._check_coordinates

    def counted(*args: Any, **kwargs: Any) -> None:
        count["num"] += 1
        check(*args, **kwargs)

    monkeypatch.setattr(
        "ctis.instruments._instruments._check_coordinates",
        counted,
    )

    return count


def _assert_close(result: na.AbstractScalar, expected: na.AbstractScalar) -> None:
    """
    Assert that two named arrays have the same axes, the same unit, and the
    same values to within the rounding of their arithmetic.
    """
    assert result.shape == expected.shape
    assert na.unit_normalized(result) == na.unit_normalized(expected)

    result = na.value(result).ndarray_aligned(expected.axes)
    expected = na.value(expected).ndarray

    assert np.allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-10 * np.abs(expected).max(),
    )


def _assert_image_matrices(
    a: ctis.instruments.IdealInstrument,
    shape_frames: dict[str, int],
    function: bool = False,
) -> None:
    """
    Assert that the image integrated along wavelength, which `a` computes
    with its matrices, is the one it computes from its weights, with the same
    uncertainty, for the scene of every frame.

    Parameters
    ----------
    a
        The instrument to image the scenes with.
    shape_frames
        The axes of the frames and their lengths.
    function
        Whether to give the scenes with their coordinates, as a function,
        or as their values alone.
    """
    scene = _scene_frames(a, shape_frames)
    if not function:
        scene = scene.outputs

    kwargs = dict(noise=False, uncertainty=True)

    assert a._image_matrices(scene, **kwargs) is not None

    result = a.image(scene, **kwargs)
    expected = a._image_weights(scene, integrate=True, **kwargs)

    assert isinstance(result, na.FunctionArray)
    assert np.all(result.inputs == expected.inputs)
    assert isinstance(result.outputs, na.NormalUncertainScalarArray)
    assert result.outputs.nominal.shape == a._operators().shape_images | shape_frames
    assert result.outputs.nominal.sum() > 0
    _assert_close(result.outputs.nominal, expected.outputs.nominal)
    _assert_close(result.outputs.width, expected.outputs.width)

    result = a.image(scene, noise=False)

    assert isinstance(result.outputs, na.ScalarArray)
    _assert_close(result.outputs, expected.outputs.nominal)


def _assert_backproject_matrices(
    a: ctis.instruments.IdealInstrument,
    shape_frames: dict[str, int],
    function: bool = False,
) -> None:
    """
    Assert that the backprojection of images integrated along wavelength,
    which `a` computes with its matrices, is the one it computes from its
    weights, for the images of every frame.

    Parameters
    ----------
    a
        The instrument to backproject the images with.
    shape_frames
        The axes of the frames and their lengths.
    function
        Whether to give the images with their coordinates, as a function,
        or as their values alone.
    """
    image = a.image(_scene_frames(a, shape_frames), noise=False)
    if not function:
        image = image.outputs

    assert a._backproject_matrices(image) is not None

    result = a.backproject(image)
    expected = a._backproject_weights(image, integrate=True)

    operators = a._operators()
    shape = operators.shape_channel | operators.shape_scene | shape_frames

    assert isinstance(result, na.FunctionArray)
    assert np.all(result.inputs == expected.inputs)
    assert result.outputs.shape == shape
    assert result.outputs.sum() > 0
    _assert_close(result.outputs, expected.outputs)


class AbstractTestAbstractInstrument(
    abc.ABC,
):

    def test_image(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        scene = _scene(a)
        result = a.image(scene.outputs, noise=False)
        assert isinstance(result, na.FunctionArray)
        assert np.all(result.inputs.position == a.coordinates_sensor.position)
        assert result.outputs.sum() > 0

    @pytest.mark.parametrize("integrate", [False, True])
    def test_image_coordinates(
        self,
        a: ctis.instruments.AbstractInstrument,
        integrate: bool,
    ) -> None:
        """
        A scene which is given with the grid of the instrument, however
        the grid is written, is imaged exactly as its values alone are,
        and a scene which is given with any other coordinates is refused.
        """
        scene = _scene(a)
        kwargs = dict(integrate=integrate, noise=False)

        expected = a.image(scene.outputs, **kwargs)

        for name, inputs in _coordinates_same(a).items():
            result = a.image(scene.replace(inputs=inputs), **kwargs)

            assert np.all(result.inputs == expected.inputs), name
            assert np.all(result.outputs == expected.outputs), name

        others = _coordinates_other(a.coordinates_scene, a.axis_scene_xy[0])
        for name, inputs in others.items():
            with pytest.raises(ValueError, match="are not equal"):
                a.image(scene.replace(inputs=inputs), **kwargs)
                pytest.fail(f"imaged a scene with {name}")  # pragma: nocover

    def test_backproject(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        scene = _scene(a)
        image = a.image(scene.outputs, noise=False)
        result = a.backproject(image)

        assert isinstance(result, na.FunctionArray)
        assert np.all(result.inputs == a.coordinates_scene)
        assert np.all(np.isfinite(na.as_named_array(result.outputs).value))
        assert result.outputs.sum() > 0

    @pytest.mark.parametrize("integrate", [False, True])
    def test_backproject_coordinates(
        self,
        a: ctis.instruments.AbstractInstrument,
        integrate: bool,
    ) -> None:
        """
        Images which are given with the coordinates of the sensor, however
        they are written, are backprojected exactly as their values alone
        are, and images which are given with any other coordinates are
        refused.
        The wavelengths of images which are integrated along wavelength are
        the edges of their band, and are not compared.
        """
        scene = _scene(a)
        kwargs = dict(integrate=integrate)
        image = a.image(scene.outputs, noise=False, **kwargs)
        axis, _ = a.axis_sensor_xy

        expected = a.backproject(image.outputs, **kwargs)

        for name, inputs in _coordinates_image_same(image.inputs, integrate).items():
            result = a.backproject(image.replace(inputs=inputs), **kwargs)

            assert np.all(result.inputs == expected.inputs), name
            assert np.all(result.outputs == expected.outputs), name

        others = _coordinates_other(image.inputs, axis, wavelengths=not integrate)
        for name, inputs in others.items():
            with pytest.raises(ValueError, match="are not equal"):
                a.backproject(image.replace(inputs=inputs), **kwargs)
                pytest.fail(f"backprojected images with {name}")  # pragma: nocover

    def test_backproject_scalar(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        # backproject also accepts the bare image outputs, not just a
        # `FunctionArray`
        scene = _scene(a)
        image = a.image(scene.outputs, noise=False)
        result = a.backproject(image.outputs)

        assert isinstance(result, na.FunctionArray)
        assert np.all(np.isfinite(na.as_named_array(result.outputs).value))

    def test_backproject_unit(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        scene = _scene(a)
        image = a.image(scene.outputs, noise=False)

        # the backprojection can be expressed in the (energy) units of the
        # input scene, or in photon units, to match the forward model.
        unit_energy = na.unit_normalized(scene.outputs)
        unit_photon = u.photon / u.s / u.cm**2 / u.arcsec**2 / u.nm

        result_energy = a.backproject(image, unit=unit_energy)
        result_photon = a.backproject(image, unit=unit_photon)

        assert na.unit_normalized(result_energy.outputs).is_equivalent(unit_energy)
        assert na.unit_normalized(result_photon.outputs).is_equivalent(unit_photon)

        # the two expressions differ only by the energy per photon
        wavelength = a.coordinates_scene.wavelength.cell_centers(a.axis_wavelength)
        energy_per_photon = (
            astropy.constants.h * astropy.constants.c / wavelength / u.photon
        )
        expected_energy = (result_photon.outputs * energy_per_photon).to(unit_energy)
        assert np.allclose(result_energy.outputs, expected_energy)

        # a unit compatible with neither photon nor energy radiance is rejected
        with pytest.raises(u.UnitConversionError):
            a.backproject(image, unit=u.s)

    def test_backproject_conserves_flux(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        # backproject is the adjoint of the forward model, so for a scene
        # contained within the field of view, re-imaging a backprojection
        # preserves the total number of measured electrons.
        scene = _scene(a)
        image = a.image(scene.outputs, noise=False)
        result = a.backproject(image)
        image_check = a.image(result, noise=False)
        assert np.allclose(
            image.outputs.sum().ndarray.value,
            image_check.outputs.sum().ndarray.value,
        )

    def test_num_channel(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        result = a.num_channel

        assert isinstance(result, int)

    def test_axis_sensor_xy(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        result = a.axis_sensor_xy

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(ax, str) for ax in result)

    @pytest.mark.parametrize("integrate", [False, True])
    def test_image_uncertainty(
        self,
        a: ctis.instruments.AbstractInstrument,
        integrate: bool,
    ):
        scene = _scene(a)
        result = a.image(
            scene.outputs,
            integrate=integrate,
            noise=False,
            uncertainty=True,
        )

        # the measurement noise is attached as a normal uncertain array
        assert isinstance(result.outputs, na.NormalUncertainScalarArray)
        assert result.outputs.width.unit.is_equivalent(u.electron)
        assert np.all(result.outputs.width >= 0 * u.electron)

        # the width is deterministic: it is computed from the expected signal,
        # so drawing a noise realization must not change it.
        result_noisy = a.image(
            scene.outputs,
            integrate=integrate,
            noise=True,
            uncertainty=True,
        )
        assert np.allclose(
            result_noisy.outputs.width.to_value(u.electron),
            result.outputs.width.to_value(u.electron),
        )

    def test__operators(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # the operators of an instrument reproduce its `image` and
        # `backproject` methods on plain arrays
        operators = a._operators()

        # an instrument which provides its operators gives no reason that it
        # does not
        assert a._operators_reason() is None
        assert ctis.instruments.AbstractInstrument._operators_reason(a) is None

        # an instrument provides none unless its class says how
        assert ctis.instruments.AbstractInstrument._operators(a) is None
        assert (
            ctis.instruments.AbstractLinearInstrument._factors(
                a,
                shape_channel=operators.shape_channel,
                shape_line=operators.shape_line,
                shape_scene=operators.shape_scene,
                shape_sensor=operators.shape_sensor,
                dtype=operators.dtype,
            )
            == "it does not define any"
        )
        assert ctis.instruments.AbstractLinearInstrument._weights_input(a, {}) is None
        assert ctis.instruments.AbstractLinearInstrument._fields_factors.fget(a) == ()

        shape_scene = operators.shape_scene
        shape_images = operators.shape_images
        shape_voxels = operators.shape_channel | shape_scene

        assert operators.num_channel == a.num_channel

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))

        expected = a.image(
            scene=na.ScalarArray(
                ndarray=scene << operators.unit_scene,
                axes=tuple(shape_scene),
            ),
            noise=False,
            uncertainty=True,
        ).outputs
        nominal = expected.nominal.ndarray_aligned(tuple(shape_images))
        nominal = nominal.to_value(operators.unit_images)
        variance_expected = np.square(expected.width)
        variance_expected = variance_expected.ndarray_aligned(tuple(shape_images))
        variance_expected = variance_expected.to_value(operators.unit_images**2)

        # the operators take the frames along a last axis
        images, variance = operators.image(scene[..., np.newaxis])

        assert images.shape == tuple(shape_images.values()) + (1,)
        assert variance.shape == tuple(shape_images.values()) + (1,)

        images = images[..., 0]
        variance = variance[..., 0]

        assert images.sum() > 0
        assert np.allclose(images, nominal, rtol=1e-10, atol=1e-10 * nominal.max())
        assert np.allclose(
            variance,
            variance_expected,
            rtol=1e-10,
            atol=1e-10 * variance_expected.max(),
        )

        expected = a.backproject(
            image=na.ScalarArray(
                ndarray=images << operators.unit_images,
                axes=tuple(shape_images),
            ),
        ).outputs
        expected = expected.ndarray_aligned(tuple(shape_voxels))
        expected = expected.to_value(operators.unit_scene)

        result = operators.backproject(images[..., np.newaxis])

        assert result.shape == tuple(shape_voxels.values()) + (1,)
        assert result.sum() > 0
        assert np.allclose(
            (result * operators.scale_backproject)[..., 0],
            expected,
            rtol=1e-10,
            atol=1e-10 * expected.max(),
        )

        # each frame of several gets the result it would have alone
        num_frame = 3
        scenes = rng.uniform(1, 2, size=tuple(shape_scene.values()) + (num_frame,))
        images, variance = operators.image(scenes)
        result = operators.backproject(images)
        for f in range(num_frame):
            images_f, variance_f = operators.image(scenes[..., f : f + 1])
            result_f = operators.backproject(images_f)
            assert np.array_equal(images[..., f : f + 1], images_f)
            assert np.array_equal(variance[..., f : f + 1], variance_f)
            assert np.array_equal(result[..., f : f + 1], result_f)

    @abc.abstractmethod
    def _with_read_noise(
        self,
        a: ctis.instruments.AbstractInstrument,
        read_noise: u.Quantity,
    ) -> ctis.instruments.AbstractInstrument:
        """Return a copy of `a` with the given per-readout read noise."""

    def test_read_noise(
        self,
        a: ctis.instruments.AbstractInstrument,
    ):
        # read noise is added once per readout, so it raises the integrated
        # uncertainty by exactly `read_noise` in quadrature (not by
        # sqrt(num_wavelength) * read_noise)
        scene = _scene(a)
        a_rn = self._with_read_noise(a, 10 * u.electron)
        width_0 = a.image(scene.outputs, noise=False, uncertainty=True).outputs.width
        width_1 = a_rn.image(scene.outputs, noise=False, uncertainty=True).outputs.width
        contribution = np.sqrt(np.square(width_1) - np.square(width_0))
        assert np.allclose(contribution.to_value(u.electron), 10)

    @pytest.mark.parametrize("read_noise", [0, 5])
    @pytest.mark.parametrize("corner", [False, True])
    def test_snr(
        self,
        a: ctis.instruments.AbstractInstrument,
        read_noise: float,
        corner: bool,
    ) -> None:
        # the ratio of a pixel is that of the images of that pixel alone:
        # the signal of every pixel of the sensor which its light lands on,
        # against the shot noise of that signal and the read noise of the
        # pixel, summed in quadrature over the pixels of every channel.
        # A pixel in a corner of the scene can miss the sensor
        shape = na.shape(a.coordinates_scene.position)
        axis_x, axis_y = a.axis_scene_xy
        index = {ax: (shape[ax] - 1) // 2 for ax in a.axis_scene_xy}
        if corner:
            index = {axis_x: 1, axis_y: shape[axis_y] - 3}

        scene = _scene(a)
        outputs = 0 * scene.outputs
        outputs[index] = scene.outputs.max()
        scene = scene.replace(outputs=outputs)

        # the images of each line of the pixel, and the variance of their
        # shot noise, which are those of its wavelengths summed
        a = self._with_read_noise(a, 0 * u.electron)
        images = a.image(
            scene,
            integrate=False,
            noise=False,
            uncertainty=True,
        ).outputs
        signal = images.nominal.sum(a.axis_wavelength).to(u.electron).value
        variance = np.square(images.width).sum(a.axis_wavelength)
        variance = variance.to(u.electron**2).value + read_noise**2

        # a pixel of the sensor which the light misses has no ratio if there
        # is no read noise
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = np.nan_to_num(np.square(signal) / variance)
        expected = np.sqrt(expected.sum((*a._axis_channel, *a.axis_sensor_xy)))

        a = self._with_read_noise(a, read_noise * u.electron)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = a.snr(scene)

        # one ratio for each pixel of the scene, and each of its lines
        assert na.unit(result) is None
        assert result.shape == a._shape_line | {
            ax: shape[ax] - 1 for ax in a.axis_scene_xy
        }
        assert np.allclose(
            result[index].ndarray,
            expected.ndarray,
            rtol=1e-12,
            atol=0,
        )
        if not corner:
            assert np.all(result[index] > 0)

        # the pixels which emit nothing have a ratio of zero
        rest = result.copy()
        rest[index] = 0
        assert np.all(rest == 0)

        # the outputs of a scene alone are taken to be on the grid of the
        # instrument
        assert np.all(a.snr(scene.outputs) == result)

    def test_snr_alone(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # the ratio of a pixel does not depend on the rest of the scene
        shape = na.shape(a.coordinates_scene.position)
        index = {ax: (shape[ax] - 1) // 2 for ax in a.axis_scene_xy}

        scene = _scene_frames(a, shape_frames=dict())
        outputs = 0 * scene.outputs
        outputs[index] = scene.outputs[index]

        result = a.snr(scene)
        result_alone = a.snr(scene.replace(outputs=outputs))

        assert np.all(result[index] > 0)
        assert np.allclose(
            result[index].ndarray,
            result_alone[index].ndarray,
            rtol=1e-12,
            atol=0,
        )

    def test_snr_frames(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # any other axis of the scene is an axis of the result
        scene = _scene(a)
        factor = na.ScalarArray(np.array([1, 3, 0]), axes="time")

        result = a.snr(scene.outputs * factor)

        assert result.shape["time"] == factor.shape["time"]
        for i in range(factor.shape["time"]):
            index = dict(time=i)
            assert np.allclose(
                result[index].ndarray,
                a.snr(scene.outputs * factor[index]).ndarray,
                rtol=1e-12,
                atol=0,
            )

    def test_snr_axes(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # a scene which is not on the grid of the instrument, or which has
        # an axis of the images, has no ratio
        scene = _scene(a).outputs
        axis_x, axis_y = a.axis_scene_xy

        with pytest.raises(ValueError, match="have the axes of"):
            a.snr(scene[{axis_x: slice(None, ~0)}])

        ones = na.ScalarArray(np.ones(2), axes=a._axis_channel[0])
        with pytest.raises(ValueError, match="have the axes of"):
            a.snr(scene * ones)

    def test_snr_unit(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # a scene which is not a radiance has no ratio
        scene = _scene(a).outputs

        with pytest.raises(ValueError, match="take a scene in units of"):
            a.snr(scene.value * u.s)

    def test_snr_scalar(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # a scene which is not an array of scalars has no ratio, and the
        # error says so, not that its unit or its axes are wrong
        scene = _scene(a).outputs
        scene = na.NormalUncertainScalarArray(scene, width=0.1 * scene)

        with pytest.raises(ValueError, match="array of scalars"):
            a.snr(scene)

    def test_snr_nan(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # a pixel with a voxel which is not a number has a ratio which is
        # not a number either, for the line of that voxel, and every other
        # pixel has the ratio it had
        scene = _scene_frames(a, shape_frames=dict())
        shape = na.shape(a.coordinates_scene.position)
        index = {ax: (shape[ax] - 1) // 2 for ax in a.axis_scene_xy}

        outputs = scene.outputs.copy()
        first = {ax: 0 for ax in outputs.shape if ax not in a.axis_scene_xy}
        outputs[index | first] = np.nan

        result = a.snr(scene)
        result_nan = a.snr(scene.replace(outputs=outputs))

        expected = result.copy()
        expected[index | {ax: 0 for ax in a._shape_line}] = np.nan

        assert np.all(np.isfinite(result))
        assert np.isnan(expected).sum() == 1
        assert np.array_equal(
            result_nan.ndarray_aligned(expected.axes),
            expected.ndarray,
            equal_nan=True,
        )

    def test_snr_negative(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # a negative radiance, which an inversion can leave, is no light
        scene = _scene(a)
        shape = na.shape(a.coordinates_scene.position)
        index = {ax: (shape[ax] - 1) // 2 for ax in a.axis_scene_xy}

        assert np.all(a.snr(-scene.outputs) == 0)
        assert np.all(a.snr(scene)[index] > 0)

    def test_snr_grid(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        # a scene which is given with the grid of the instrument, however
        # the grid is written, has the ratio of its values alone
        scene = _scene(a)
        expected = a.snr(scene.outputs)

        for name, inputs in _coordinates_same(a).items():
            assert np.all(a.snr(scene.replace(inputs=inputs)) == expected), name

        # a scene on another grid than that of the instrument has no ratio
        others = _coordinates_other(a.coordinates_scene, a.axis_scene_xy[0])
        for name, inputs in others.items():
            with pytest.raises(ValueError, match="are not equal"):
                a.snr(scene.replace(inputs=inputs))
                pytest.fail(f"gave a ratio to a scene with {name}")  # pragma: nocover

    @pytest.mark.parametrize("noise", [False, True])
    @pytest.mark.parametrize("integrate", [False, True])
    def test_image_where_sensor(
        self,
        a: ctis.instruments.AbstractInstrument,
        integrate: bool,
        noise: bool,
    ) -> None:
        """
        The images of an instrument which does not model some pixels of its
        sensor are zero there, with an uncertainty of zero, with or without
        noise, and elsewhere they are those of the instrument which models
        every pixel.
        """
        where = _where_sensor(a)
        b = dataclasses.replace(a, where_sensor=where)
        scene = _scene(a).outputs
        kwargs = dict(integrate=integrate, noise=noise, uncertainty=True)

        result = b.image(scene, **kwargs).outputs
        expected = a.image(scene, **kwargs).outputs

        assert isinstance(result, na.NormalUncertainScalarArray)
        assert np.all(np.where(where, 0, result.nominal) == 0)
        assert np.all(np.where(where, 0, result.width) == 0)
        assert np.all(result.width == np.where(where, expected.width, 0))

        # the noise drawn is that of each image, and the light of this scene
        # is too faint for a draw to light every pixel which it lands on
        if not noise:
            assert np.all(result.nominal == np.where(where, expected.nominal, 0))

            # the pixels left out are lit in the images of every pixel
            assert np.any(np.where(where, 0, expected.nominal) > 0)

    @pytest.mark.parametrize("integrate", [False, True])
    def test_backproject_where_sensor(
        self,
        a: ctis.instruments.AbstractInstrument,
        integrate: bool,
    ) -> None:
        """
        An instrument which does not model some pixels of its sensor takes
        nothing from them, whatever the images hold there: its backprojection
        of images which are not a number there is that of the instrument
        which models every pixel of images which are zero there.
        """
        where = _where_sensor(a)
        b = dataclasses.replace(a, where_sensor=where)
        scene = _scene_frames(a, shape_frames=dict())
        image = a.image(scene, integrate=integrate, noise=False).outputs

        result = b.backproject(np.where(where, image, np.nan), integrate=integrate)
        expected = a.backproject(np.where(where, image, 0), integrate=integrate)

        assert np.all(np.isfinite(na.value(result.outputs)))
        assert np.all(result.outputs == expected.outputs)
        assert not np.all(
            result.outputs == a.backproject(image, integrate=integrate).outputs
        )

    def test_snr_where_sensor(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        """
        The ratio of a pixel of the scene of an instrument which does not
        model some pixels of its sensor leaves those out: it is that of the
        images of the instrument which models every pixel, summed over the
        others.
        """
        shape = na.shape(a.coordinates_scene.position)
        index = {ax: (shape[ax] - 1) // 2 for ax in a.axis_scene_xy}
        scene = _scene(a)
        where = _where_sensor(a)
        read_noise = 5

        images = (
            self._with_read_noise(a, 0 * u.electron)
            .image(
                scene,
                integrate=False,
                noise=False,
                uncertainty=True,
            )
            .outputs
        )
        signal = images.nominal.sum(a.axis_wavelength).to(u.electron).value
        variance = np.square(images.width).sum(a.axis_wavelength)
        variance = variance.to(u.electron**2).value + read_noise**2
        expected = np.where(where, np.square(signal) / variance, 0)
        expected = np.sqrt(expected.sum((*a._axis_channel, *a.axis_sensor_xy)))

        b = dataclasses.replace(a, where_sensor=where)
        b = self._with_read_noise(b, read_noise * u.electron)
        result = b.snr(scene)

        assert np.allclose(
            result[index].ndarray,
            expected.ndarray,
            rtol=1e-12,
            atol=0,
        )

        # the light which lands on the pixels left out is no longer measured
        a = self._with_read_noise(a, read_noise * u.electron)
        assert np.all(result[index] < a.snr(scene)[index])

    def test_where_sensor_every_pixel(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        """
        An instrument which models every pixel of its sensor, whether it
        names them or not, gives the images, the backprojection and the
        ratios of one which leaves the pixels unnamed, bit for bit.
        """
        where = _where_sensor(a)
        scene = _scene_frames(a, shape_frames=dict())
        image = a.image(scene, noise=False, uncertainty=True).outputs

        named = na.ScalarArray.ones(where.shape, dtype=bool)
        for every in (named, na.ScalarArray(np.True_)):
            b = dataclasses.replace(a, where_sensor=every)
            result = b.image(scene, noise=False, uncertainty=True).outputs

            assert np.all(result.nominal == image.nominal)
            assert np.all(result.width == image.width)
            assert np.all(
                b.backproject(image.nominal).outputs
                == a.backproject(image.nominal).outputs
            )
            assert np.all(b.snr(scene) == a.snr(scene))

    def test_where_sensor_invalid(
        self,
        a: ctis.instruments.AbstractInstrument,
    ) -> None:
        """
        The pixels which an instrument models are refused if they are not
        given as a named array of booleans, if they have an axis other than
        those of the channels and of the sensor, if they have another number
        of elements than the images along one of those, or if they leave out
        every pixel of a channel, by every method which takes them.
        """
        where = _where_sensor(a)
        axis_x, _ = a.axis_sensor_xy
        scene = _scene(a).outputs
        image = a.image(scene, noise=False).outputs
        wavelength = na.ScalarArray(np.array([True, False]), axes=a.axis_wavelength)

        # every pixel of the first channel left out
        dead = where.copy()
        dead[{ax: 0 for ax in a._axis_channel}] = False

        cases = [
            (TypeError, "should be an array of booleans", where * 1.0),
            (TypeError, "whose axes have no names", where.ndarray),
            (ValueError, "which is not one of the axes", where & wavelength),
            (ValueError, "elements along", where[{axis_x: slice(1, None)}]),
            (ValueError, "every pixel of the channel at", dead),
            (ValueError, "every pixel of every channel", na.ScalarArray(np.False_)),
        ]
        for error, message, invalid in cases:
            b = dataclasses.replace(a, where_sensor=invalid)
            with pytest.raises(error, match=message):
                b.image(scene, noise=False)
            with pytest.raises(error, match=message):
                b.backproject(image)
            with pytest.raises(error, match=message):
                b.snr(scene)


def _psf(a: ctis.instruments.IdealInstrument) -> na.ScalarArray:
    """
    A different, asymmetric point-spread function for each channel of `a`,
    each normalized to a total of one.
    """
    axis_x, axis_y = a.axis_psf_xy
    result = na.random.uniform(
        low=0,
        high=1,
        shape_random={a.axis_channel: a.num_channel, axis_x: 3, axis_y: 5},
        seed=0,
    )
    return result / result.sum((axis_x, axis_y))


def _matrices_at_once(
    a: ctis.instruments.AbstractLinearInstrument,
    dtype: type,
) -> tuple[regridding.Regridder, regridding.Regridder]:
    """
    The matrices of the operators of an instrument as they were assembled
    before they were assembled a block at a time: that of the forward model
    from all of its weights at once, with their exact zeros dropped, which
    the blocks drop too, and its conservative transpose from the grids and
    the weight of the cells of the whole scene.

    Parameters
    ----------
    a
        The instrument, which provides operators.
    dtype
        The precision of the matrices.
    """
    operators = a._operators(dtype)
    shape_channel = operators.shape_channel
    shape_line = operators.shape_line
    shape_scene = operators.shape_scene
    shape_sensor = operators.shape_sensor
    axis_wavelength = a.axis_wavelength
    shape_wavelength = {axis_wavelength: shape_scene[axis_wavelength]}
    shape_scene_xy = {
        ax: num
        for ax, num in shape_scene.items()
        if ax not in shape_line | shape_wavelength
    }
    shape_weights = shape_channel | shape_line | shape_wavelength
    shape_input = shape_channel | shape_scene
    shape_output = shape_channel | shape_line | {axis_wavelength: 1} | shape_sensor

    array, shape_grid_input, shape_grid_output = a.weights
    elements = array.ndarray_aligned(tuple(shape_weights))
    kept = np.empty_like(elements)
    for index in np.ndindex(*elements.shape):
        indices_input, indices_output, values = elements[index]
        nonzero = values != 0
        kept[index] = (
            indices_input[nonzero],
            indices_output[nonzero],
            values[nonzero],
        )

    num_orthogonal = len(shape_weights)
    forward = regridding.Regridder.from_weights(
        weights=(
            kept,
            kept.shape + tuple(shape_grid_input[ax] for ax in shape_scene_xy),
            kept.shape + tuple(shape_grid_output[ax] for ax in shape_sensor),
        ),
        axis_input=tuple(range(num_orthogonal, len(shape_input))),
        axis_output=tuple(range(num_orthogonal, len(shape_output))),
        shape_input=tuple(shape_input.values()),
        shape_output=tuple(shape_output.values()),
        dtype=dtype,
    )
    forward = _operators.dimensionless(forward)

    position_scene, position_sensor = a._grids_weights(dict())
    unit = na.unit_normalized(position_sensor.x)
    vertices_scene = _operators.vertices(
        coordinates=position_scene,
        shape=shape_weights | {ax: num + 1 for ax, num in shape_scene_xy.items()},
        unit=unit,
    )
    vertices_sensor = _operators.vertices(
        coordinates=position_sensor,
        shape=shape_weights | {ax: num + 1 for ax, num in shape_sensor.items()},
        unit=unit,
    )
    weights_scene = a._weights_input(dict())
    if weights_scene is not None:
        weights_scene = _operators.aligned(
            a=weights_scene,
            shape=shape_input,
            unit=u.dimensionless_unscaled,
        )

    backward = forward.transpose_conservative(
        coordinates_input=vertices_scene,
        coordinates_output=vertices_sensor,
        weights_input=weights_scene,
    )

    return forward, backward


def _assert_same_matrix(
    result: regridding.Regridder,
    expected: regridding.Regridder,
) -> None:
    """
    Assert that two matrices have the same shapes, the same entries in the
    same places, and the same unit, bit for bit.
    """
    assert result.shape_input == expected.shape_input
    assert result.shape_output == expected.shape_output
    assert result.unit == expected.unit
    assert result.data.dtype == expected.data.dtype
    assert result.data.size > 0
    assert np.array_equal(result.indptr, expected.indptr)
    assert np.array_equal(result.indices, expected.indices)
    assert np.array_equal(result.data, expected.data)


def _assert_allclose(result: np.ndarray, expected: np.ndarray, rtol: float) -> None:
    """
    Assert that two plain arrays have the same shape and the same values,
    to within `rtol` of each value or of the largest of `expected`.
    """
    assert result.shape == expected.shape
    assert np.allclose(
        result,
        expected,
        rtol=rtol,
        atol=rtol * np.abs(expected).max(),
    )


def _read_plain(path: pathlib.Path) -> dict[str, Any]:
    """
    The contents of a file which
    :meth:`ctis.instruments.InstrumentMatrices.save` wrote, read with
    :mod:`h5py` and :mod:`scipy` alone, as the documentation of its format
    says that a code without :mod:`ctis` reads it.
    """

    def matrix(group: h5py.Group) -> scipy.sparse.csr_array:
        """A matrix in compressed sparse row form, from its three arrays."""
        return scipy.sparse.csr_array(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=tuple(group.attrs["shape"]),
        )

    with h5py.File(path, "r") as file:
        attrs = file.attrs
        return dict(
            forward=matrix(file["forward"]),
            backward=matrix(file["backward"]) if "backward" in file else None,
            vmr=file["vmr"][()],
            variance_read=file["variance_read"][()],
            where=file["where"][()].astype(bool),
            shape_channel=tuple(attrs["shape_channel"]),
            shape_line=tuple(attrs["shape_line"]),
            shape_scene=tuple(attrs["shape_scene"]),
            shape_sensor=tuple(attrs["shape_sensor"]),
            unit_scene=attrs["unit_scene"],
            unit_images=attrs["unit_images"],
        )


def _image_plain(
    contents: dict[str, Any],
    scene: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The images of a scene which is nowhere negative, and the variance of
    their noise, computed from the contents of a file which
    :meth:`ctis.instruments.InstrumentMatrices.save` wrote, as the
    documentation of its format says, with :mod:`numpy` and :mod:`scipy`
    alone.

    Parameters
    ----------
    contents
        The contents of the file, as :func:`_read_plain` reads them.
    scene
        The scene, an array of the shape of the scene.
    """
    forward = contents["forward"]
    shape_channel = contents["shape_channel"]
    shape_line = contents["shape_line"]
    shape_images = shape_channel + contents["shape_sensor"]
    num_channel = math.prod(shape_channel)
    num_line = math.prod(shape_line)

    x = scene.reshape(-1)
    images = forward @ x

    # the shot noise of each line, from the columns of its voxels
    vmr = np.broadcast_to(contents["vmr"], shape_channel + shape_line)
    vmr = vmr.reshape(num_channel, num_line)
    num_voxel = x.size // num_line
    shot = 0
    for line in range(num_line):
        voxels = slice(line * num_voxel, (line + 1) * num_voxel)
        brought = forward[:, voxels] @ x[voxels]
        shot = shot + vmr[:, line, np.newaxis] * brought.reshape(num_channel, -1)

    variance = shot.reshape(shape_images) + contents["variance_read"]
    where = np.broadcast_to(contents["where"], shape_images)

    return images.reshape(shape_images), np.where(where, variance, 0)


def _assert_same_matrices(
    result: ctis.instruments.InstrumentMatrices,
    expected: ctis.instruments.InstrumentMatrices,
) -> None:
    """
    Assert that two sets of matrices hold the same values in every field, in
    the same precision.
    """
    for field in dataclasses.fields(expected):
        value = getattr(result, field.name)
        value_expected = getattr(expected, field.name)

        if isinstance(value_expected, scipy.sparse.csr_array):
            assert isinstance(value, scipy.sparse.csr_array), field.name
            assert value.shape == value_expected.shape, field.name
            assert value.dtype == value_expected.dtype, field.name
            assert (value != value_expected).nnz == 0, field.name
        elif isinstance(value_expected, np.ndarray):
            assert value.dtype == value_expected.dtype, field.name
            assert np.array_equal(value, value_expected), field.name
        elif isinstance(value_expected, (na.AbstractArray, str)):
            value_expected = na.as_named_array(value_expected)
            assert np.all(value == value_expected), field.name
        else:
            assert value == value_expected, field.name


class AbstractTestAbstractLinearInstrument(
    AbstractTestAbstractInstrument,
):
    def test_num_channel(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
    ) -> None:
        super().test_num_channel(a)

        # the channels are those that the weights are an array over
        axis_channel = a.axis_channel
        if isinstance(axis_channel, str):
            axis_channel = (axis_channel,)
        shape = a.weights[0].shape

        assert a.num_channel == math.prod(shape[ax] for ax in axis_channel)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test__operators_at_once(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
        dtype: type,
    ) -> None:
        """
        The matrices assembled a block at a time are those assembled from all
        of the weights at once, and its conservative transpose, bit for bit,
        once the exact zeros are dropped from both.
        """
        a = dataclasses.replace(a)
        operators = a._operators(dtype)
        forward, backward = _matrices_at_once(a, dtype)

        _assert_same_matrix(operators.forward, forward)
        _assert_same_matrix(operators.backward, backward)

    def test__operators_where_sensor(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
    ) -> None:
        """
        The operators of an instrument which does not model some pixels of
        its sensor give images which are zero there, with no noise, and take
        nothing from those pixels, whatever they hold, around the matrices
        of the instrument which models every pixel.
        Assigning the pixels keeps the matrices and the factors around them,
        and the operators keep a copy of the pixels, which does not change if
        they are changed in place.
        """
        a = self._with_read_noise(a, 5 * u.electron)
        operators = a._operators()
        shape_scene = operators.shape_scene
        shape_images = operators.shape_images

        where = _where_sensor(a)
        a.where_sensor = where
        result = a._operators()

        assert result is not operators
        for field in dataclasses.fields(operators):
            if field.init and field.name != "where":
                value = getattr(result, field.name)
                assert value is getattr(operators, field.name), field.name
        assert np.array_equal(result.where, where.ndarray_aligned(tuple(shape_images)))
        assert np.array_equal(
            result.where_pixel, result.where.reshape(a.num_channel, -1)
        )

        # a copy of their own, and writable, as the compiled code takes the
        # pixels of operators which model every pixel
        assert not np.shares_memory(result.where, where.ndarray)
        assert not np.shares_memory(result.where_pixel, where.ndarray)
        assert result.where_pixel.flags.writeable

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(shape_scene.values()) + (2,))
        modeled = result.where[..., np.newaxis]

        images, variance = result.image(scene)
        images_every, variance_every = operators.image(scene)

        assert np.all(variance_every > 0)
        assert np.array_equal(images, np.where(modeled, images_every, 0))
        assert np.array_equal(variance, np.where(modeled, variance_every, 0))

        # the photons of each line, which noise is drawn from
        dims_line = (1,) * len(operators.shape_line)
        modeled_line = result.where.reshape(
            tuple(operators.shape_channel.values())
            + dims_line
            + tuple(operators.shape_sensor.values())
            + (1,)
        )
        assert np.array_equal(
            result.photons(scene),
            np.where(modeled_line, operators.photons(scene), 0),
        )

        backprojected = result.backproject(np.where(modeled, images_every, np.nan))
        expected = operators.backproject(images)

        assert np.all(np.isfinite(backprojected))
        assert np.array_equal(backprojected, expected)

        # every pixel again, on the same matrices
        a.where_sensor = None
        result = a._operators()

        assert result.where is None
        assert result.forward is operators.forward
        assert np.array_equal(result.image(scene)[0], images_every)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_matrices(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
        dtype: type,
    ) -> None:
        """
        The matrices of an instrument give the images of :meth:`image`, with
        the variance of their noise, and the backprojection of
        :meth:`backproject`, for the scene of each of several frames, and
        hold the grids of the instrument and what they were computed from.
        """
        # matrices in another precision replace those kept by the instrument
        # which the other tests share
        if dtype != np.float64:
            a = dataclasses.replace(a)

        result = a.matrices(dtype)
        operators = a._operators(dtype)

        # in the order of the matrices, which the operators need not share
        shape_scene = result.shape_scene
        shape_images = result.shape_images
        shape_voxels = result.shape_channel | shape_scene
        num_scene = math.prod(shape_scene.values())
        num_images = math.prod(shape_images.values())
        num_voxels = math.prod(shape_voxels.values())

        assert isinstance(result, ctis.instruments.InstrumentMatrices)
        for matrix, shape in (
            (result.forward, (num_images, num_scene)),
            (result.backward, (num_voxels, num_images)),
        ):
            assert isinstance(matrix, scipy.sparse.csr_array)
            assert matrix.shape == shape
            assert matrix.dtype == dtype
            assert matrix.has_canonical_format
            assert matrix.nnz > 0
            assert np.all(matrix.data != 0)

        assert result.shape_channel == operators.shape_channel
        assert result.shape_line == operators.shape_line
        assert result.shape_scene == operators.shape_scene
        assert result.shape_sensor == operators.shape_sensor
        assert result.shape_images == operators.shape_images
        assert result.num_channel == a.num_channel
        assert result.num_line == operators.num_line
        assert result.unit_scene == operators.unit_scene
        assert result.unit_images == operators.unit_images
        assert np.all(
            result.coordinates_scene == a.coordinates_scene.spectral_positional
        )
        assert np.all(result.position_sensor == a.coordinates_sensor.position)
        assert result.channel is a.channel

        metadata = result.metadata
        assert metadata["instrument"].endswith(f".{type(a).__qualname__}")
        assert metadata["created"]
        for package in ("ctis", "named-arrays", "optika", "regridding"):
            assert metadata[package] == _matrices.package_version(package)
            assert metadata[package].startswith(importlib.metadata.version(package))

        # copies of their own, which leave the operators that the inverters
        # iterate on be if they are changed in place
        assert np.array_equal(result.vmr, operators.vmr)
        assert np.array_equal(result.variance_read, operators.variance_read)
        assert not np.shares_memory(result.vmr, operators.vmr)
        assert not np.shares_memory(result.variance_read, operators.variance_read)
        for name in ("shape_channel", "shape_line", "shape_scene", "shape_sensor"):
            assert getattr(result, name) is not getattr(operators, name)

        rtol = 1e-10 if dtype == np.float64 else 1e-5

        num_frame = 2
        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(shape_scene.values()) + (num_frame,))

        expected = a.image(
            scene=na.ScalarArray(
                ndarray=scene << result.unit_scene,
                axes=(*shape_scene, "frame"),
            ),
            noise=False,
            uncertainty=True,
        ).outputs
        axes_images = (*shape_images, "frame")
        nominal = expected.nominal.ndarray_aligned(axes_images)
        nominal = nominal.to_value(result.unit_images)
        variance_expected = np.square(expected.width).ndarray_aligned(axes_images)
        variance_expected = variance_expected.to_value(result.unit_images**2)

        images, variance = result.image(scene)

        assert images.sum() > 0
        _assert_allclose(images, nominal, rtol=rtol)
        _assert_allclose(variance, variance_expected, rtol=rtol)

        expected = a.backproject(
            image=na.ScalarArray(
                ndarray=images << result.unit_images,
                axes=axes_images,
            ),
        ).outputs
        expected = expected.ndarray_aligned((*shape_voxels, "frame"))
        expected = expected.to_value(result.unit_scene)

        backprojected = result.backproject(images)

        assert backprojected.sum() > 0
        _assert_allclose(backprojected, expected, rtol=rtol)

        # a single frame needs no axis of its own
        images_single, variance_single = result.image(scene[..., 0])
        backprojected_single = result.backproject(images[..., 0])

        assert np.array_equal(images_single, images[..., 0])
        assert np.array_equal(variance_single, variance[..., 0])
        assert np.array_equal(backprojected_single, backprojected[..., 0])

    def test_matrices_negative(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
    ) -> None:
        """
        The images of a scene which is negative somewhere are those of the
        operators which the inverters iterate on: the signal of a pixel, and
        the variance of its shot noise, are kept from being negative once
        they are summed over the spectral lines.
        """
        result = a.matrices()
        operators = a._operators()

        rng = np.random.default_rng(0)
        size = tuple(operators.shape_scene.values()) + (2,)
        scene = rng.uniform(-2, 1, size=size)

        images, variance = result.image(scene)
        expected, variance_expected = operators.image(scene)

        products = result.forward @ scene.reshape(-1, 2)

        assert products.min() < 0
        assert images.min() == 0
        assert images.max() > 0
        _assert_allclose(images, expected, rtol=1e-10)
        _assert_allclose(variance, variance_expected, rtol=1e-10)

    def test_matrices_where_sensor(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
    ) -> None:
        """
        The matrices of an instrument which does not model some pixels of its
        sensor have no entries for them, so the images there are zero, with
        no noise, and the backprojection takes nothing from them, not a
        number included.
        """
        a = self._with_read_noise(a, 5 * u.electron)
        a.where_sensor = _where_sensor(a)

        result = a.matrices()

        shape_scene = result.shape_scene
        shape_images = result.shape_images
        dims_images = tuple(shape_images.values())

        where = np.broadcast_to(result.where, dims_images)
        where_expected = na.broadcast_to(a.where_sensor, shape_images)
        where_expected = where_expected.ndarray_aligned(tuple(shape_images))

        assert result.where.dtype == bool
        assert np.array_equal(where, where_expected)
        assert np.any(where)
        assert not np.all(where)
        assert not np.shares_memory(result.where, a._operators().where)

        entries = np.diff(result.forward.indptr).reshape(dims_images)
        columns = np.unique(result.backward.indices)

        assert np.all(entries[~where] == 0)
        assert np.any(entries[where] > 0)
        assert not np.any(np.isin(np.flatnonzero(~where), columns))

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))

        expected = a.image(
            scene=na.ScalarArray(scene << result.unit_scene, axes=tuple(shape_scene)),
            noise=False,
            uncertainty=True,
        ).outputs
        nominal = expected.nominal.ndarray_aligned(tuple(shape_images))
        nominal = nominal.to_value(result.unit_images)
        variance_expected = np.square(expected.width)
        variance_expected = variance_expected.ndarray_aligned(tuple(shape_images))
        variance_expected = variance_expected.to_value(result.unit_images**2)

        images, variance = result.image(scene)

        assert np.all(images[~where] == 0)
        assert np.all(variance[~where] == 0)
        assert np.all(variance[where] > 0)
        _assert_allclose(images, nominal, rtol=1e-10)
        _assert_allclose(variance, variance_expected, rtol=1e-10)

        backprojected = result.backproject(np.where(where, images, np.nan))

        assert np.all(np.isfinite(backprojected))
        assert np.array_equal(backprojected, result.backproject(images))

    def test_matrices_save(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
        tmp_path: pathlib.Path,
    ) -> None:
        """
        Matrices saved to a file are read back as they were saved, and a code
        without :mod:`ctis` reads from the file, with :mod:`h5py` and
        :mod:`scipy` alone, the images and the backprojection which the
        matrices give.
        """
        a = self._with_read_noise(a, 5 * u.electron)
        a.where_sensor = _where_sensor(a)

        result = a.matrices()
        result.metadata["model"] = "a model of the instrument"

        path = tmp_path / "instrument.h5"
        result.save(path)

        loaded = ctis.instruments.InstrumentMatrices.load(path)

        _assert_same_matrices(loaded, result)

        contents = _read_plain(path)

        assert contents["unit_scene"] == result.unit_scene.to_string()
        assert contents["unit_images"] == result.unit_images.to_string()

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=contents["shape_scene"])

        images, variance = _image_plain(contents, scene)
        images_expected, variance_expected = result.image(scene)

        assert images.sum() > 0
        _assert_allclose(images, images_expected, rtol=1e-12)
        _assert_allclose(variance, variance_expected, rtol=1e-12)

        backprojected = contents["backward"] @ images.reshape(-1)
        backprojected_expected = result.backproject(images).reshape(-1)

        assert backprojected.sum() > 0
        _assert_allclose(backprojected, backprojected_expected, rtol=1e-12)

        # saving again replaces the file
        result.metadata["model"] = "another model of the instrument"
        result.save(path)
        loaded = ctis.instruments.InstrumentMatrices.load(path)

        assert loaded.metadata["model"] == "another model of the instrument"

    def test_matrices_backward(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
        tmp_path: pathlib.Path,
    ) -> None:
        """
        Matrices without the backprojection have no matrix for it, in memory
        or in a file, and cannot backproject.
        """
        result = a.matrices(backward=False)

        assert result.backward is None
        assert result.forward.nnz == a.matrices().forward.nnz

        images, _ = result.image(np.ones(tuple(result.shape_scene.values())))

        with pytest.raises(ValueError, match="no backprojection"):
            result.backproject(images)

        path = tmp_path / "instrument.h5"
        result.save(path)

        with h5py.File(path, "r") as file:
            assert "forward" in file
            assert "backward" not in file

        assert ctis.instruments.InstrumentMatrices.load(path).backward is None

    def test_matrices_axes(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
        tmp_path: pathlib.Path,
    ) -> None:
        """
        Matrices whose scene and images have their axes in another order,
        after those of the lines and of the channels, are those in the
        default order with their axes transposed, and keep that order in a
        file.
        """
        expected = a.matrices()

        axis_x, axis_y = a.axis_scene_xy
        axes_scene = (axis_y, axis_x, a.axis_wavelength)
        axes_sensor = tuple(reversed(a.axis_sensor_xy))
        result = a.matrices(axes_scene=axes_scene, axes_sensor=axes_sensor)

        axes_line = tuple(expected.shape_line)
        axes_channel = tuple(expected.shape_channel)
        assert tuple(result.shape_scene) == axes_line + axes_scene
        assert tuple(result.shape_sensor) == axes_sensor
        assert result.shape_channel == expected.shape_channel

        def transpose(
            values: np.ndarray,
            shape: dict[str, int],
            axes: tuple[str, ...],
        ) -> np.ndarray:
            """`values`, with the axes of `shape`, with them in another order."""
            order = tuple(shape)
            return np.transpose(values, [order.index(ax) for ax in axes])

        shape_scene = expected.shape_scene
        shape_images = expected.shape_images
        shape_voxels = expected.shape_channel | shape_scene
        axes_scene = tuple(result.shape_scene)
        axes_images = tuple(result.shape_images)
        axes_voxels = axes_channel + axes_scene

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))
        images, variance = expected.image(scene)

        scene_result = transpose(scene, shape_scene, axes_scene)
        images_result, variance_result = result.image(scene_result)

        rtol = 1e-10
        _assert_allclose(
            images_result, transpose(images, shape_images, axes_images), rtol
        )
        _assert_allclose(
            variance_result, transpose(variance, shape_images, axes_images), rtol
        )
        _assert_allclose(
            result.backproject(images_result),
            transpose(expected.backproject(images), shape_voxels, axes_voxels),
            rtol,
        )

        for name in ("where", "variance_read"):
            assert np.array_equal(
                getattr(result, name),
                transpose(getattr(expected, name), shape_images, axes_images),
            )
        if expected.energy is not None:
            assert np.array_equal(
                result.energy,
                transpose(expected.energy, shape_scene, axes_scene),
            )

        # a file keeps the order, for ctis and for a code without it
        path = tmp_path / "instrument.h5"
        result.save(path)
        _assert_same_matrices(ctis.instruments.InstrumentMatrices.load(path), result)

        contents = _read_plain(path)
        images_plain, variance_plain = _image_plain(contents, scene_result)
        _assert_allclose(images_plain, images_result, rtol)
        _assert_allclose(variance_plain, variance_result, rtol)

    def test_matrices_axes_default(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
    ) -> None:
        """
        By default, the axes of a scene and of the images are in the order of
        the axes which the instrument names.
        """
        result = a.matrices(backward=False)

        assert tuple(result.shape_scene) == (
            *result.shape_line,
            a.axis_wavelength,
            *a.axis_scene_xy,
        )
        assert tuple(result.shape_images) == (*a._axis_channel, *a.axis_sensor_xy)

    def test_matrices_axes_invalid(
        self,
        a: ctis.instruments.AbstractLinearInstrument,
    ) -> None:
        """
        An order which leaves out an axis, repeats one, has one which it does
        not order, such as that of the ions, or is a string, is refused.
        """
        axis_x, axis_y = a.axis_scene_xy
        sensor_x, sensor_y = a.axis_sensor_xy
        cases = [
            dict(axes_scene=(a.axis_wavelength, axis_x)),
            dict(axes_scene=(a.axis_wavelength, axis_x, axis_x)),
            dict(axes_scene=(a.axis_wavelength, axis_x, axis_y, "time")),
            dict(axes_scene=a.axis_wavelength),
            dict(axes_sensor=(sensor_y,)),
            dict(axes_sensor=(sensor_x, sensor_x)),
            dict(axes_sensor=sensor_x + sensor_y),
        ]
        if a.axis_ion is not None:
            axes = (a.axis_ion, a.axis_wavelength, axis_x, axis_y)
            cases.append(dict(axes_scene=axes))

        for kwargs in cases:
            with pytest.raises(ValueError, match="should hold each of the axes"):
                a.matrices(**kwargs)


velocity = na.linspace(-500, 500, axis="wavelength", num=21) * u.km / u.s

wavelength_rest = 171 * u.AA

position_scene = na.Cartesian2dVectorLinearSpace(
    start=-20 * u.arcsec,
    stop=20 * u.arcsec,
    axis=na.Cartesian2dVectorArray("scene_x", "scene_y"),
    num=na.Cartesian2dVectorArray(64, 64),
)

position_sensor = na.Cartesian2dVectorArray(
    x=na.arange(0, 64, axis="sensor_x") * u.pix,
    y=na.arange(0, 64, axis="sensor_y") * u.pix,
)

coordinates_scene = na.DopplerPositionalVectorArray.from_velocity(
    velocity=velocity,
    wavelength_rest=wavelength_rest,
    position=position_scene,
)
coordinates_sensor = na.DopplerPositionalVectorArray.from_velocity(
    velocity=velocity,
    wavelength_rest=wavelength_rest,
    position=position_sensor,
)

AA = dict(
    unit=u.AA,
    equivalencies=u.doppler_optical(wavelength_rest),
)

coordinates_scene.wavelength = coordinates_scene.wavelength.to(**AA)
coordinates_sensor.wavelength = coordinates_sensor.wavelength.to(**AA)

dispersion = 200 * u.km / u.s
dispersion = (dispersion.to(**AA) - wavelength_rest) / u.pix

angle = na.linspace(0, 360, axis="channel", num=3, endpoint=False)

instrument_ideal = ctis.instruments.IdealInstrument(
    area_effective=1 * u.cm**2,
    timedelta_exposure=10 * u.s,
    plate_scale=2 * u.arcsec / u.pix,
    dispersion=dispersion,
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


# two spectral lines which overlap on the sensors, each with a quantum yield
# of its own
wavelength_ions = na.ScalarArray([171.0, 171.3] * u.AA, axes="ion")
wavelength_ions = wavelength_ions * (1 + velocity / astropy.constants.c)
wavelength_ions = wavelength_ions.to(u.AA)

instrument_ions = dataclasses.replace(
    instrument_ideal,
    coordinates_scene=na.SpectralPositionalVectorArray(
        wavelength=wavelength_ions,
        position=position_scene,
    ),
    coordinates_sensor=na.SpectralPositionalVectorArray(
        wavelength=wavelength_ions,
        position=position_sensor,
    ),
    axis_ion="ion",
    quantum_yield=na.ScalarArray(np.array([3.75, 2.99]), axes="ion")
    * u.electron
    / u.photon,
)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        instrument_ideal,
        dataclasses.replace(instrument_ideal, psf=_psf(instrument_ideal)),
        instrument_ions,
    ],
    ids=["no psf", "psf", "two ions"],
)
class TestIdealInstrument(
    AbstractTestAbstractLinearInstrument,
):
    def _with_read_noise(self, a, read_noise):
        return dataclasses.replace(a, read_noise=read_noise)

    def test__operators(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        assert a._operators() is not None
        super().test__operators(a)

    def test__operators_energy(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The operators take a scene in units of energy, the only unit that
        the instrument takes one in, so they hold no energy of a photon to
        convert a scene by.
        """
        operators = a._operators()
        scene = _scene(a).outputs

        assert operators.unit_scene.is_equivalent(scene.unit)
        assert operators.energy is None

        with pytest.raises(u.UnitConversionError):
            a.image(scene / a._energy_per_photon, noise=False)

    @pytest.mark.parametrize(
        argnames="kwargs",
        argvalues=[
            dict(
                area_effective=na.linspace(1, 2, axis="channel", num=3) * u.cm**2,
                timedelta_exposure=na.linspace(10, 20, axis="channel", num=3) * u.s,
            ),
            dict(
                quantum_yield=na.linspace(2, 3, axis="channel", num=3)
                * u.electron
                / u.photon,
            ),
            dict(
                read_noise=na.random.uniform(
                    low=1 * u.electron,
                    high=2 * u.electron,
                    shape_random=dict(channel=3, sensor_x=63, sensor_y=63),
                    seed=0,
                ),
            ),
            dict(quantum_yield=2, read_noise=3 * u.photon),
            dict(quantum_yield=2 * u.DN / u.photon, read_noise=3 * u.DN),
        ],
        ids=[
            "exposure for each channel",
            "quantum yield for each channel",
            "read noise for each pixel",
            "images in photons",
            "images in DN",
        ],
    )
    def test__operators_varying(
        self,
        a: ctis.instruments.IdealInstrument,
        kwargs: dict,
    ) -> None:
        """
        The operators reproduce an instrument whose exposure, quantum yield
        or read noise vary along the axes that the operators can express,
        and one whose images are not in electrons.
        """
        a = dataclasses.replace(a, **kwargs)

        assert a._operators() is not None
        super().test__operators(a)

        # and its `image` and `backproject` methods, which are computed with
        # the matrices, are those computed from its weights
        _assert_image_matrices(a, shape_frames=dict(time=2))
        _assert_backproject_matrices(a, shape_frames=dict(time=2))

    @pytest.mark.parametrize(
        argnames="kwargs,reason",
        argvalues=[
            (
                dict(
                    quantum_yield=na.ScalarArray(np.ones(20), axes="wavelength")
                    * u.electron
                    / u.photon,
                ),
                "its quantum yield has the axis 'wavelength'",
            ),
            (
                dict(
                    plate_scale=na.linspace(2, 2.1, axis="time", num=2)
                    * u.arcsec
                    / u.pix,
                ),
                "its weights have the axes",
            ),
            (
                dict(read_noise=0),
                "its read noise is dimensionless, which cannot be converted to",
            ),
        ],
        ids=[
            "quantum yield for each wavelength",
            "plate scale for each time",
            "read noise without a unit",
        ],
    )
    def test__operators_unsupported(
        self,
        a: ctis.instruments.IdealInstrument,
        kwargs: dict,
        reason: str,
    ) -> None:
        """
        An instrument which the operators cannot express does not provide
        them, and gives the reason, which leaves its images and
        backprojections to its weights.
        """
        a = dataclasses.replace(a, **kwargs)

        assert a._operators() is None
        assert reason in a._operators_reason()

        scene = _scene(a)

        assert a._image_matrices(scene, noise=False, uncertainty=False) is None

        image = a.image(scene, noise=False)

        assert image.outputs.sum() > 0
        assert a._backproject_matrices(image) is None
        assert a.backproject(image).outputs.sum() > 0

    def test__operators_weights(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        Assembling the operators releases the weights, which hold the same
        matrices in another form, and which are computed again if needed.
        """
        a = dataclasses.replace(a)

        shape = a.weights[0].shape
        a.weights_transpose
        assert "weights" in vars(a)
        assert "weights_transpose" in vars(a)

        assert a._operators() is not None
        assert "weights" not in vars(a)
        assert "weights_transpose" not in vars(a)

        assert a.weights[0].shape == shape
        assert "weights" in vars(a)

    def test__operators_blocks(
        self,
        a: ctis.instruments.IdealInstrument,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        The two matrices are assembled together, from the weights of one
        block at a time, each computed once to count its entries and once
        more to place them, and never from the weights of the whole
        instrument.
        """
        a = dataclasses.replace(a)
        blocks = a._blocks()
        computed = []
        weights_block = a._weights_block

        def spy(
            index: dict[str, slice],
        ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
            computed.append(index)
            return weights_block(index)

        monkeypatch.setattr(a, "_weights_block", spy)

        operators = a._operators()

        # a block for each wavelength of each spectral line
        shape = a._shape_line | a._shape_wavelength
        assert len(blocks) == math.prod(shape.values())
        assert all(set(index) == set(shape) for index in blocks)
        assert computed == blocks + blocks
        assert isinstance(operators.backward, regridding.Regridder)
        assert "weights" not in vars(a)
        assert "weights_transpose" not in vars(a)

    def test__operators_singleton(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        A point-spread function with one element along the wavelengths, and
        along the spectral lines if the scene has several, broadcasts against
        every block, as it does against the whole instrument, so the matrices
        are those assembled from all of the weights at once.
        """
        axes = (a.axis_wavelength, *a._shape_line)
        b = dataclasses.replace(a, psf=_psf(a).add_axes(axes))

        operators = b._operators()
        forward, backward = _matrices_at_once(b, np.float64)

        _assert_same_matrix(operators.forward, forward)
        _assert_same_matrix(operators.backward, backward)

    def test__operators_photons(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The photons leaving every voxel are written into the buffer that a
        call is given, which gives the photons that a call without one does,
        and the operators keep no array of their own between calls.
        """
        a = dataclasses.replace(a)
        operators = a._operators()

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(operators.shape_scene.values()) + (2,))

        photons = operators.photons(scene)

        buffer = np.zeros(operators.forward.shape_input + (2,))
        photons_buffer = operators.photons(scene, buffer=buffer)

        assert np.array_equal(photons_buffer, photons)
        assert np.all(buffer.reshape(operators._scale.shape + (2,)) > 0)

        images, variance = operators.image(scene, buffer=buffer)

        # the lines, if the scene has several, are summed into the images,
        # each with its own gain
        shape_lines = operators.shape_channel | operators.shape_line
        gain = operators._gain.reshape(tuple(shape_lines.values()) + (1, 1, 1))
        expected = photons * gain
        if operators.shape_line:
            expected = expected.sum(axis=len(operators.shape_channel))

        assert photons.shape[: len(shape_lines)] == tuple(shape_lines.values())
        assert np.allclose(images, expected, rtol=1e-12, atol=0)
        assert not any(
            isinstance(value, np.ndarray) and value.size == buffer.size
            for value in vars(operators).values()
        )

        # a buffer of another shape, of another precision or which is not
        # contiguous would be read or written out of step
        for wrong in (
            np.zeros(operators.forward.shape_input + (1,)),
            buffer.astype(np.float32),
            np.zeros(operators.forward.shape_input + (4,))[..., ::2],
        ):
            with pytest.raises(ValueError, match="the buffer should be"):
                operators.photons(scene, buffer=wrong)

    def test__operators_shape(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The operators refuse scenes and images of the wrong shape, which
        their compiled code would otherwise read out of bounds.
        """
        operators = a._operators()

        shape_scene = tuple(operators.shape_scene.values())
        shape_images = tuple(operators.shape_images.values())

        with pytest.raises(ValueError, match="the scenes should have a shape of"):
            operators.photons(np.ones(shape_scene[1:] + (1,)))

        with pytest.raises(ValueError, match="the scenes should have a shape of"):
            operators.image(np.ones(shape_scene))

        with pytest.raises(ValueError, match="the scenes should have a shape of"):
            operators.snr(np.ones(shape_scene))

        with pytest.raises(ValueError, match="cannot reshape array"):
            operators.backproject(np.ones(shape_images[1:] + (1,)))

    @pytest.mark.parametrize(
        argnames="shape_frames",
        argvalues=[dict(), dict(time=2), dict(time=2, repeat=3)],
        ids=["one frame", "an axis of frames", "two axes of frames"],
    )
    @pytest.mark.parametrize(
        argnames="function",
        argvalues=[False, True],
        ids=["values", "function"],
    )
    def test_image_matrices(
        self,
        a: ctis.instruments.IdealInstrument,
        shape_frames: dict[str, int],
        function: bool,
    ) -> None:
        """
        The image integrated along wavelength is computed with the matrices,
        and is the one computed from the weights.
        """
        _assert_image_matrices(a, shape_frames=shape_frames, function=function)

    @pytest.mark.parametrize(
        argnames="shape_frames",
        argvalues=[dict(), dict(time=2), dict(time=2, repeat=3)],
        ids=["one frame", "an axis of frames", "two axes of frames"],
    )
    @pytest.mark.parametrize(
        argnames="function",
        argvalues=[False, True],
        ids=["values", "function"],
    )
    def test_backproject_matrices(
        self,
        a: ctis.instruments.IdealInstrument,
        shape_frames: dict[str, int],
        function: bool,
    ) -> None:
        """
        The backprojection of images integrated along wavelength is computed
        with the matrices, and is the one computed from the weights.
        """
        _assert_backproject_matrices(a, shape_frames=shape_frames, function=function)

    @pytest.mark.parametrize(
        argnames="matrices",
        argvalues=[True, False],
        ids=["matrices", "weights"],
    )
    def test_image_noise(
        self,
        a: ctis.instruments.IdealInstrument,
        matrices: bool,
    ) -> None:
        """
        The noise of an image has the mean and the variance that its
        uncertainty says, whether it is drawn once for each pixel, as it is
        with the matrices, or for each wavelength, as it is from the weights,
        and it is drawn independently for each frame.
        """
        quantum_yield = 3 * u.electron / u.photon
        a = dataclasses.replace(
            a,
            quantum_yield=quantum_yield,
            read_noise=5 * u.electron,
        )

        # the same scene in every frame, dim enough for its shot noise to
        # be skewed, and bright enough to outweigh the read noise
        scene = _scene_frames(a, shape_frames=dict()).outputs
        brightest = a.image(scene, noise=False).outputs.max() / quantum_yield
        scene = scene * (30 / brightest.ndarray.to_value(u.photon))
        scene = na.broadcast_to(scene, scene.shape | dict(repeat=20))

        kwargs = dict(noise=True, uncertainty=True)

        state = np.random.get_state()
        np.random.seed(0)
        try:
            if matrices:
                result = a.image(scene, **kwargs).outputs
            else:
                result = a._image_weights(scene, integrate=True, **kwargs).outputs
        finally:
            np.random.set_state(state)

        expected = a.image(scene, noise=False, uncertainty=True).outputs

        _assert_close(result.width, expected.width)

        residual = (result.nominal - expected.nominal) / expected.width
        residual = residual.ndarray
        num = residual.size

        # the frames are separate realizations of the noise
        axes = tuple(ax for ax in result.nominal.axes if ax != "repeat")
        frames = na.value(result.nominal).ndarray_aligned(("repeat",) + axes)
        assert not np.any(np.all(frames[0] == frames[1:], axis=(1, 2, 3)))

        # the mean and the variance of the residuals are within five standard
        # errors of zero and of one, the kurtosis of the residuals being
        # under four
        assert np.abs(residual.mean()) < 5 / np.sqrt(num)
        assert np.abs(residual.var() - 1) < 5 * np.sqrt(3 / num)

    @pytest.mark.parametrize(
        argnames="matrices",
        argvalues=[True, False],
        ids=["matrices", "weights"],
    )
    def test_image_noise_photons(
        self,
        a: ctis.instruments.IdealInstrument,
        matrices: bool,
    ) -> None:
        """
        Without read noise, the image is a whole number of photons in every
        pixel, each converted into the electrons of the quantum yield,
        whether it is computed with the matrices or from the weights.
        """
        quantum_yield = 3 * u.electron / u.photon
        a = dataclasses.replace(a, quantum_yield=quantum_yield)

        scene = _scene_frames(a, shape_frames=dict()).outputs
        brightest = a.image(scene, noise=False).outputs.max() / quantum_yield
        scene = scene * (30 / brightest.ndarray.to_value(u.photon))

        if matrices:
            result = a.image(scene).outputs
        else:
            result = a._image_weights(
                scene=scene,
                integrate=True,
                noise=True,
                uncertainty=False,
            ).outputs
        photons = (result / quantum_yield).ndarray.to_value(u.photon)

        assert result.unit == u.electron
        assert photons.sum() > 0
        assert np.array_equal(photons, np.round(photons))

    def test_image_matrices_unsupported(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        A scene which the matrices cannot take is left to the weights, which
        image it, or raise the error they always have.
        """
        operators = a._operators()
        kwargs = dict(noise=False, uncertainty=False)

        # a scene for each channel
        scene = _scene_frames(a, shape_frames=operators.shape_channel)

        assert a._image_matrices(scene, **kwargs) is None
        assert a.image(scene, noise=False).outputs.sum() > 0

        # a scene which is not in units of energy
        scene = _scene(a).outputs / u.erg

        assert a._image_matrices(scene, **kwargs) is None
        with pytest.raises(u.UnitConversionError):
            a.image(scene, noise=False)

        # a scene on another grid
        scene = _scene(a)
        scene = scene.replace(
            inputs=scene.inputs.replace(position=2 * scene.inputs.position)
        )

        with pytest.raises(ValueError, match="coordinates_scene"):
            a.image(scene, noise=False)

    def test_backproject_matrices_unsupported(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        An image which the matrices cannot take is left to the weights, which
        backproject it, or raise the error they always have.
        """
        scene = _scene(a)

        # an image of each wavelength
        image = a.image(scene, integrate=False, noise=False)

        assert a._backproject_matrices(image.outputs) is None
        assert a.backproject(image.outputs, integrate=False).outputs.sum() > 0

        # an image without a unit
        image = a.image(scene, noise=False)

        assert a._backproject_matrices(na.value(image.outputs)) is None
        with pytest.raises(u.UnitConversionError):
            a.backproject(na.value(image.outputs))

        # an image on another grid
        image = image.replace(
            inputs=image.inputs.replace(position=2 * image.inputs.position)
        )

        with pytest.raises(ValueError, match="coordinates_sensor"):
            a.backproject(image)

    def test_image_separate(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        With the wavelengths kept separate, the images and the
        backprojections are computed from the weights, and the matrices are
        not assembled.
        """
        a = dataclasses.replace(a)
        scene = _scene(a)

        image = a.image(scene, integrate=False, noise=False)
        result = a.backproject(image, integrate=False)

        assert a.axis_wavelength in image.outputs.shape
        assert result.outputs.sum() > 0
        assert a._operators_kept is None
        assert "weights" in vars(a)
        assert "weights_transpose" in vars(a)

    def test__operators_single(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The operators are assembled in the precision asked for, and kept in
        the precision they were last asked for in.
        """
        a = dataclasses.replace(a)

        double = a._operators()
        assert double.dtype == np.float64
        assert a._operators() is double

        single = a._operators(np.float32)
        assert single.dtype == np.float32
        assert a._operators(np.float32) is single
        for array in (
            single.forward.data,
            single.backward.data,
            single.scale,
            single.scale_backproject,
            single.gain,
            single.variance_read,
        ):
            assert array.dtype == np.float32

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(single.shape_scene.values()) + (2,))

        images, variance = single.image(scene.astype(np.float32))
        images_expected, variance_expected = double.image(scene)
        result = single.backproject(images)
        result_expected = double.backproject(images_expected)

        for array, expected in (
            (images, images_expected),
            (variance, variance_expected),
            (result, result_expected),
        ):
            assert array.dtype == np.float32
            assert np.allclose(array, expected, rtol=1e-5, atol=1e-5 * expected.max())

        # the operators in double precision were released for those in single
        assert a._operators() is not double

    def test__operators_released(
        self,
        a: ctis.instruments.IdealInstrument,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        The operators kept in one precision are released before those of
        another precision are assembled, so that the two never have to fit
        in memory together.
        """
        a = dataclasses.replace(a)

        kept = weakref.ref(a._operators())
        assert kept() is not None

        released = []
        operators_new = a._operators_new

        def spy(dtype: np.dtype) -> None | Operators:
            released.append(kept() is None)
            return operators_new(dtype)

        monkeypatch.setattr(a, "_operators_new", spy)

        assert a._operators(np.float32).dtype == np.float32
        assert released == [True]

    @pytest.mark.parametrize(
        argnames="name,value",
        argvalues=[
            ("area_effective", 3 * u.cm**2),
            ("timedelta_exposure", 40 * u.s),
            ("quantum_yield", 2.5 * u.electron / u.photon),
            ("read_noise", 4 * u.electron),
        ],
        ids=["effective area", "exposure time", "quantum yield", "read noise"],
    )
    def test__operators_assigned(
        self,
        a: ctis.instruments.IdealInstrument,
        name: str,
        value: u.Quantity,
    ) -> None:
        """
        A field which is assigned after the operators were assembled takes
        effect: the factors around the matrices are computed again, on the
        same matrices, and the images and the backprojections are those of
        an instrument which had the value from the start.
        """
        a = dataclasses.replace(a)
        scene = _scene_frames(a, shape_frames=dict())

        operators = a._operators()
        a.backproject(a.image(scene, noise=False))
        backward = operators.backward

        assert backward is not None
        assert a._operators() is operators

        setattr(a, name, value)

        operators_new = a._operators()

        assert operators_new is not operators
        assert operators_new.forward is operators.forward
        assert operators_new.backward is backward
        assert a._operators() is operators_new
        assert "weights" not in vars(a)

        # the weights of an instrument which never had another value
        expected = dataclasses.replace(a)
        kwargs = dict(noise=False, uncertainty=True)

        image = a.image(scene, **kwargs).outputs
        image_expected = expected._image_weights(scene, integrate=True, **kwargs)
        image_expected = image_expected.outputs

        assert a._operators() is operators_new
        _assert_close(image.nominal, image_expected.nominal)
        _assert_close(image.width, image_expected.width)

        _assert_close(
            a.backproject(image.nominal).outputs,
            expected._backproject_weights(image.nominal, integrate=True).outputs,
        )

    def test__operators_assigned_unsupported(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        An instrument stops providing its operators once a field is assigned
        a value which they cannot express, and provides them again once it
        is assigned one which they can.
        """
        a = dataclasses.replace(a)
        quantum_yield = a.quantum_yield

        assert a._operators() is not None

        a.quantum_yield = (
            na.ScalarArray(np.ones(20), axes="wavelength") * u.electron / u.photon
        )

        assert a._operators() is None
        assert a._operators() is None
        assert "its quantum yield has the axis 'wavelength'" in a._operators_reason()

        # without a precision, the reason is that of the precision kept
        assert a._operators(np.float32) is None
        assert a._operators_reason(None) == a._operators_reason(np.float32)

        a.quantum_yield = quantum_yield

        assert a._operators() is not None
        assert a._operators_reason() is None

    def test__operators_subclass(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        A subclass which replaces a method that the operators stand in for
        does not provide them, so that it is imaged and inverted with its own
        methods, and a subclass which replaces none of them still does.
        """

        @dataclasses.dataclass
        class Dimmed(ctis.instruments.IdealInstrument):
            """An ideal instrument which measures half of the signal."""

            def image(
                self,
                scene: na.AbstractScalar | na.AbstractFunctionArray,
                integrate: bool = True,
                noise: bool = True,
                uncertainty: bool = False,
            ) -> na.FunctionArray:
                result = super().image(
                    scene=scene,
                    integrate=integrate,
                    noise=noise,
                    uncertainty=uncertainty,
                )
                return result.replace(outputs=result.outputs / 2)

        @dataclasses.dataclass
        class Renamed(ctis.instruments.IdealInstrument):
            """An ideal instrument by another name."""

        kwargs = {
            field.name: getattr(a, field.name)
            for field in dataclasses.fields(a)
            if field.init
        }
        scene = _scene(a)
        image = a.image(scene, noise=False).outputs

        dimmed = Dimmed(**kwargs)

        assert Dimmed._overridden()
        assert dimmed._operators() is None
        assert dimmed._operators(np.float32) is None
        assert "its class, `Dimmed`, replaces" in dimmed._operators_reason()
        _assert_close(dimmed.image(scene, noise=False).outputs, image / 2)

        renamed = Renamed(**kwargs)

        assert not Renamed._overridden()
        assert renamed._operators() is not None
        _assert_close(renamed.image(scene, noise=False).outputs, image)

    def test__operators_subclass_unsupported(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        A subclass whose grids, or whose weight of the scene, cannot be
        expressed as plain arrays does not provide operators, which leaves
        its images and its backprojections to its weights.
        """

        @dataclasses.dataclass
        class Scene(ctis.instruments.IdealInstrument):
            """An instrument whose scene is not in units of the sensor."""

            def _grids_weights(
                self,
                index: dict[str, slice],
            ) -> tuple[
                na.AbstractCartesian2dVectorArray,
                na.AbstractCartesian2dVectorArray,
            ]:
                scene, sensor = super()._grids_weights(index)
                return scene.value * u.s, sensor

        @dataclasses.dataclass
        class Sensor(ctis.instruments.IdealInstrument):
            """An instrument whose sensor has an axis of its own."""

            def _grids_weights(
                self,
                index: dict[str, slice],
            ) -> tuple[
                na.AbstractCartesian2dVectorArray,
                na.AbstractCartesian2dVectorArray,
            ]:
                scene, sensor = super()._grids_weights(index)
                return scene, sensor + na.ScalarArray(np.zeros(2), axes="time") * u.pix

        @dataclasses.dataclass
        class Weight(ctis.instruments.IdealInstrument):
            """An instrument whose weight of the scene has an axis of its own."""

            def _weights_input(self, index: dict[str, slice]) -> na.AbstractScalar:
                return na.ScalarArray(np.ones(2), axes="time")

        kwargs = {
            field.name: getattr(a, field.name)
            for field in dataclasses.fields(a)
            if field.init
        }
        scene = _scene(a)
        image = a.image(scene, noise=False)
        backprojected = a.backproject(image).outputs

        reasons = {
            Scene: "the vertices of its scene cannot be plain arrays: their",
            Sensor: "the vertices of its sensor cannot be plain arrays: their",
            Weight: "the weight of the cells of its scene has the axis 'time'",
        }

        for cls in (Scene, Sensor, Weight):
            b = cls(**kwargs)

            assert not cls._overridden()
            assert b._operators() is None
            assert b._operators(np.float32) is None
            assert reasons[cls] in b._operators_reason()

            # which the first block alone was enough to tell, without the
            # weights of the whole instrument
            assert "weights" not in vars(b)

            assert b._image_matrices(scene, noise=False, uncertainty=False) is None
            assert b._backproject_matrices(image) is None
            _assert_close(b.image(scene, noise=False).outputs, image.outputs)
            _assert_close(b.backproject(image).outputs, backprojected)

    def test_num_channel_psf_sensor(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The channels are counted, without computing the weights, on an
        instrument whose point-spread function varies across the sensor,
        along which the grids hold vertices where it holds cells.
        """
        axis_x, axis_y = a.axis_psf_xy
        shape_sensor = a._operators().shape_sensor

        psf = na.random.uniform(
            low=0,
            high=1,
            shape_random=shape_sensor | {axis_x: 3, axis_y: 3},
            seed=0,
        )
        a = dataclasses.replace(a, psf=psf / psf.sum((axis_x, axis_y)))

        num_channel = a.num_channel

        assert "weights" not in vars(a)
        assert num_channel == a.weights[0].shape[a.axis_channel]

    def test_image_negative(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The photons of a pixel are kept from being negative once they are
        summed over wavelength, with the matrices and without them, so a
        scene which is negative at some wavelengths has the same image and
        the same uncertainty either way, which are not those of each
        wavelength kept from being negative on its own.
        """
        axis = a.axis_wavelength
        num_wavelength = a._operators().shape_scene[axis]

        sign = np.where(np.arange(num_wavelength) < num_wavelength // 2, -3.0, 1.0)
        scene = _scene(a).outputs * na.ScalarArray(sign, axes=axis)

        kwargs = dict(noise=False, uncertainty=True)

        assert a._image_matrices(scene, **kwargs) is not None

        result = a.image(scene, **kwargs).outputs
        expected = a._image_weights(scene, integrate=True, **kwargs).outputs

        assert np.all(result.nominal >= 0)
        assert result.nominal.sum() > 0
        _assert_close(result.nominal, expected.nominal)
        _assert_close(result.width, expected.width)

        # without the sum, every wavelength is an image of its own
        separate = a.image(scene, integrate=False, noise=False).outputs

        assert np.all(separate >= 0)

        difference = np.abs(separate.sum(axis) - expected.nominal)

        assert difference.max() > 0.1 * expected.nominal.max()

        # with noise, each wavelength is drawn on its own, from an
        # expectation which is not negative, and the width is unchanged
        noisy = a._image_weights(scene, integrate=True, noise=True, uncertainty=True)

        assert np.all(np.isfinite(na.value(noisy.outputs.nominal)))
        assert np.all(noisy.outputs.nominal >= 0)
        _assert_close(noisy.outputs.width, expected.width)

    def test_psf(
        self,
        a: ctis.instruments.IdealInstrument,
    ):
        """
        The image of each wavelength with a point-spread function is the image
        without one, convolved with the point-spread function of its channel.
        """
        psf = _psf(a)
        a_psf = dataclasses.replace(a, psf=psf)
        a_none = dataclasses.replace(a, psf=None)

        scene = _scene(a)
        axes = (a.axis_channel, *a._axis_spectral, *a.axis_sensor_xy)
        actual = a_psf.image(scene.outputs, integrate=False, noise=False).outputs
        image = a_none.image(scene.outputs, integrate=False, noise=False).outputs

        actual = na.value(actual).ndarray_aligned(axes)
        image = na.value(image).ndarray_aligned(axes)
        kernel = psf.ndarray_aligned((a.axis_channel, *a.axis_psf_xy))
        expected = np.stack(
            [
                scipy.ndimage.convolve(
                    input=image[c],
                    weights=kernel[c].reshape(
                        (1,) * (image.ndim - 3) + kernel[c].shape
                    ),
                    mode="constant",
                )
                for c in range(a.num_channel)
            ]
        )

        assert actual.sum() > 0
        assert np.allclose(actual, expected, rtol=1e-10, atol=1e-10 * expected.max())

    def test_snr_spread(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        A pixel whose light is spread over more pixels of the sensor has a
        lower ratio if the sensor has read noise, since each of those pixels
        adds its own, and the same ratio if it has none, since the ratio is
        then the square root of its photons.
        """
        scene = _scene(a)
        shape = na.shape(a.coordinates_scene.position)
        index = {ax: (shape[ax] - 1) // 2 for ax in a.axis_scene_xy}
        blurred = dataclasses.replace(a, psf=_psf(a))

        # the electrons of each line of the pixel, in every channel, over
        # the variance of the shot noise of each, are its photons
        electrons = a.image(scene, integrate=False, noise=False).outputs
        electrons = electrons.sum((*a._axis_channel, *a.axis_sensor_xy))
        electrons = electrons.sum(a.axis_wavelength)
        photons = na.as_named_array(electrons / a.quantum_yield)
        expected = np.sqrt(photons.to(u.photon).value)

        for b in (a, blurred):
            result = b.snr(scene)[index]
            assert np.allclose(
                result.ndarray,
                expected.ndarray,
                rtol=1e-12,
                atol=0,
            )

        if a.psf is None:
            sharp = dataclasses.replace(a, read_noise=5 * u.electron)
            blurred = dataclasses.replace(blurred, read_noise=5 * u.electron)
            assert np.all(blurred.snr(scene)[index] < sharp.snr(scene)[index])

    def test_snr_precision(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The ratio is computed from the operators in the precision they are
        kept in, so that it does not assemble them again.
        """
        a = dataclasses.replace(a)
        scene = _scene(a)

        operators = a._operators(np.float32)
        result = a.snr(scene)

        assert a._operators(None) is operators
        assert a._operators(np.float32) is operators
        assert np.allclose(
            result.ndarray,
            dataclasses.replace(a).snr(scene).ndarray_aligned(result.axes),
            rtol=1e-6,
            atol=0,
        )

    def test_snr_unsupported(
        self,
        a: ctis.instruments.IdealInstrument,
    ) -> None:
        """
        The ratio is computed from the operators of the instrument, so an
        instrument which does not provide them has none, and says so.
        """

        @dataclasses.dataclass
        class Imaged(ctis.instruments.IdealInstrument):
            """An ideal instrument with a forward model of its own."""

            def image(
                self,
                scene: na.AbstractScalar | na.AbstractFunctionArray,
                integrate: bool = True,
                noise: bool = True,
                uncertainty: bool = False,
            ) -> na.FunctionArray:
                return super().image(
                    scene=scene,
                    integrate=integrate,
                    noise=noise,
                    uncertainty=uncertainty,
                )

        imaged = Imaged(
            **{
                field.name: getattr(a, field.name)
                for field in dataclasses.fields(a)
                if field.init
            }
        )

        scene = _scene(imaged)

        # it is still imaged, with its own method
        _assert_close(
            imaged.image(scene, noise=False).outputs,
            a.image(scene, noise=False).outputs,
        )

        assert imaged._operators(None) is None
        with pytest.raises(ValueError, match="pair of sparse matrices"):
            imaged.snr(scene)


def test_image_coordinates_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The coordinates which a scene is given with are checked once for each
    image, whichever computations image it: here the matrices, which leave
    a scene with an axis of the images to the weights, and the weights,
    which image it a second time for its uncertainty.
    """
    a = instrument_ideal
    scene = _scene(a)
    scene = scene.replace(
        outputs=scene.outputs * na.ScalarArray.ones(dict(channel=a.num_channel)),
    )

    count = _count_checks(monkeypatch)

    assert a._image_matrices(scene.outputs, noise=True, uncertainty=True) is None

    a.image(scene, noise=True, uncertainty=True)

    assert count["num"] == 1


def test_backproject_coordinates_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The coordinates which images are given with are checked once for each
    backprojection, whichever computations backproject them: here the
    matrices, which leave images with an axis of the scene to the weights.
    """
    a = instrument_ideal
    image = a.image(_scene(a).outputs, noise=False)
    image = image.replace(outputs=image.outputs.add_axes(a.axis_wavelength))

    count = _count_checks(monkeypatch)

    assert a._backproject_matrices(image.outputs) is None

    a.backproject(image)

    assert count["num"] == 1


def test_check_coordinates_not_finite() -> None:
    """
    A grid with a vertex which is not finite is the same as coordinates
    which are equal to it, and as no others, since it has no largest for a
    tolerance to be a fraction of.
    Neither gives a warning, for the difference of two infinities.
    """
    check = ctis.instruments._instruments._check_coordinates
    kwargs = dict(
        tolerance=1e-9,
        name="`scene.inputs`",
        grid="`coordinates_scene`",
    )

    c = instrument_ideal.coordinates_scene
    axis = instrument_ideal.axis_wavelength

    wavelength = c.wavelength.explicit.copy()
    wavelength[{axis: ~0}] = np.inf * wavelength.unit
    grid = c.replace(wavelength=wavelength)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        check(c.replace(wavelength=wavelength.copy()), grid, **kwargs)

        with pytest.raises(ValueError, match="their wavelengths are further apart"):
            check(c.replace(wavelength=wavelength * (1 + 1e-12)), grid, **kwargs)

        with pytest.raises(ValueError, match="their wavelengths are further apart"):
            check(c, grid, **kwargs)


@dataclasses.dataclass
class _IdealInstrumentSingle(
    ctis.instruments.IdealInstrument,
):
    """
    An ideal instrument which takes a scene to be on its grid to within the
    rounding of single precision.
    """

    _tolerance_coordinates: ClassVar[float] = 1e-6


def test_tolerance_coordinates() -> None:
    """
    Coordinates in single precision are further from the grid than the
    rounding of double precision, so a scene which is given with them is
    refused, unless the instrument has a tolerance for them.
    """
    a = instrument_ideal
    scene = _scene(a)

    c = a.coordinates_scene
    inputs = c.replace(
        wavelength=c.wavelength.astype(np.float32),
        position=c.position.explicit.astype(np.float32),
    )
    scene_single = scene.replace(inputs=inputs)

    with pytest.raises(ValueError, match="are further apart than 1e-09"):
        a.image(scene_single, noise=False)

    kwargs = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.init}
    b = _IdealInstrumentSingle(**kwargs)

    result = b.image(scene_single, noise=False)
    expected = b.image(scene.outputs, noise=False)

    assert np.all(result.outputs == expected.outputs)


def test_num_channel_axes_shared() -> None:
    """
    The channels are counted, without computing the weights, on an
    instrument whose scene and sensor have axes of the same names, along
    which their grids have different lengths.
    """
    axis_xy = ("x", "y")

    scene = na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=na.Cartesian2dVectorLinearSpace(
            start=-20 * u.arcsec,
            stop=20 * u.arcsec,
            axis=na.Cartesian2dVectorArray(*axis_xy),
            num=na.Cartesian2dVectorArray(24, 24),
        ),
    )
    sensor = na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=na.Cartesian2dVectorArray(
            x=na.arange(0, 49, axis="x") * u.pix,
            y=na.arange(0, 33, axis="y") * u.pix,
        ),
    )
    scene.wavelength = scene.wavelength.to(**AA)
    sensor.wavelength = sensor.wavelength.to(**AA)

    a = dataclasses.replace(
        instrument_ideal,
        coordinates_scene=scene,
        coordinates_sensor=sensor,
        axis_scene_xy=axis_xy,
        axis_sensor_xy=axis_xy,
    )

    num_channel = a.num_channel

    assert "weights" not in vars(a)
    assert num_channel == a.weights[0].shape[a.axis_channel]


def test_operators_weights_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    An instrument whose weights are in a unit of their own, which a matrix
    that acts on plain arrays cannot carry, does not provide operators, and
    leaves its images to its weights.
    The first block is enough to tell, and weights which were computed
    before are kept for the named arrays.
    """

    @dataclasses.dataclass
    class Area(ctis.instruments.IdealInstrument):
        """An instrument whose weights are in units of area."""

        def _weights_block(
            self,
            index: dict[str, slice],
        ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
            return na.regridding.weights(
                coordinates_input=self._coordinates_input[index].position,
                coordinates_output=self._coordinates_output[index].position,
                axis_input=self.axis_scene_xy,
                axis_output=self.axis_sensor_xy,
                weights_input=na.ScalarArray(2 * u.cm**2),
                method="conservative",
            )

    a = instrument_ideal
    kwargs = {
        field.name: getattr(a, field.name)
        for field in dataclasses.fields(a)
        if field.init
    }
    scene = _scene(a)

    b = Area(**kwargs)
    weights = b.weights
    computed = []
    weights_block = b._weights_block

    def spy(
        index: dict[str, slice],
    ) -> tuple[na.AbstractScalar, dict[str, int], dict[str, int]]:
        computed.append(index)
        return weights_block(index)

    monkeypatch.setattr(b, "_weights_block", spy)

    assert not Area._overridden()
    assert b._operators() is None
    assert computed == b._blocks()[:1]
    assert vars(b)["weights"] is weights
    assert "its weights are in a unit of their own" in b._operators_reason()
    assert b._image_matrices(scene, noise=False, uncertainty=False) is None
    _assert_close(
        b.image(scene, noise=False).outputs,
        a.image(scene, noise=False).outputs * (2 * u.cm**2),
    )


def test_operators_singleton_vector() -> None:
    """
    A vector with a component which has one element along the spectral
    lines, where another has one for each line, is broadcast before it is
    sliced into blocks, so that the component is not sliced past its end,
    and the matrices are those assembled from all of the weights at once.
    """
    position_ref = na.Cartesian2dVectorArray(
        x=32 * u.pix,
        y=na.ScalarArray(32 * u.pix).add_axes("ion"),
    )
    a = dataclasses.replace(instrument_ions, position_ref=position_ref)

    operators = a._operators()
    forward, backward = _matrices_at_once(a, np.float64)

    _assert_same_matrix(operators.forward, forward)
    _assert_same_matrix(operators.backward, backward)


@pytest.mark.parametrize(
    argnames="name,reason",
    argvalues=[
        ("_weights_block", "it does not compute its weights a block at a time"),
        ("_grids_weights", "it does not give the grids of its weights"),
    ],
)
def test_operators_hooks(name: str, reason: str) -> None:
    """
    A subclass which defines the factors around the operators, but not one
    of the methods which compute the weights and the grids they are
    assembled from, a block at a time, does not provide them, and says why
    rather than raising.
    """

    @dataclasses.dataclass
    class Partial(ctis.instruments.IdealInstrument):
        """An instrument which defines its factors, but not all it needs."""

        def _factors(
            self,
            shape_channel: dict[str, int],
            shape_line: dict[str, int],
            shape_scene: dict[str, int],
            shape_sensor: dict[str, int],
            dtype: np.dtype,
        ) -> str | dict[str, np.ndarray | u.UnitBase]:
            return super()._factors(  # pragma: nocover
                shape_channel=shape_channel,
                shape_line=shape_line,
                shape_scene=shape_scene,
                shape_sensor=shape_sensor,
                dtype=dtype,
            )

    setattr(Partial, name, getattr(ctis.instruments.AbstractLinearInstrument, name))

    a = instrument_ideal
    kwargs = {
        field.name: getattr(a, field.name)
        for field in dataclasses.fields(a)
        if field.init
    }
    b = Partial(**kwargs)

    assert not Partial._overridden()
    assert b._operators() is None
    assert reason in b._operators_reason()


def test_matrices_unsupported() -> None:
    """
    An instrument which cannot be expressed as a pair of sparse matrices,
    here one whose quantum yield varies with wavelength, has no matrices to
    give, and says why.
    """
    quantum_yield = na.ScalarArray(np.ones(20), axes="wavelength")
    a = dataclasses.replace(
        instrument_ideal,
        quantum_yield=quantum_yield * u.electron / u.photon,
    )

    message = (
        "cannot be expressed as a pair of sparse matrices: its quantum yield "
        "has the axis 'wavelength'"
    )

    with pytest.raises(ValueError, match=message):
        a.matrices()


def test_matrices_axes_grid() -> None:
    """
    By default, the axes of a scene are in the order of the axes which the
    instrument names, even if the arrays of its grid have them in another
    order, and the matrices have entries at the same places as those of the
    same grid with its arrays in that order.
    """
    position = instrument_ideal.coordinates_scene.position
    shape = na.shape(position)
    shape_xy = dict(scene_y=shape["scene_y"], scene_x=shape["scene_x"])
    position = na.Cartesian2dVectorArray(
        x=na.broadcast_to(position.x, shape_xy),
        y=na.broadcast_to(position.y, shape_xy),
    )
    a = dataclasses.replace(
        instrument_ideal,
        coordinates_scene=dataclasses.replace(
            instrument_ideal.coordinates_scene,
            position=position,
        ),
    )
    assert tuple(a._operators().shape_scene) == ("wavelength", "scene_y", "scene_x")

    result = a.matrices()
    expected = instrument_ideal.matrices()

    assert tuple(result.shape_scene) == ("wavelength", "scene_x", "scene_y")
    assert tuple(result.shape_scene) == tuple(expected.shape_scene)
    for name in ("forward", "backward"):
        matrix = getattr(result, name)
        matrix_expected = getattr(expected, name)
        assert matrix.shape == matrix_expected.shape
        assert np.array_equal(matrix.indptr, matrix_expected.indptr)
        assert np.array_equal(matrix.indices, matrix_expected.indices)


def _ccd97(
    diffusion: bool = False,
) -> optika.sensors.materials.AbstractSensorMaterial:
    """
    The e2v CCD97 of :mod:`optika`, a real sensor, whose signal for each
    photon varies with wavelength.

    Parameters
    ----------
    diffusion
        Whether its charge diffuses into the pixels around the one which
        absorbs a photon, as it does in :mod:`optika`, which blurs its
        images with a kernel that varies with wavelength too.
    """
    material = optika.sensors.materials.e2v_ccd97()
    if not diffusion:
        material = dataclasses.replace(material, diffusion=None)
    return material


def _instrument_optika(
    wavelength: u.Quantity = [530, 570] * u.nm,
    material: None | optika.sensors.materials.AbstractSensorMaterial = None,
    vignetted: bool = False,
    ions: None | u.Quantity = None,
    axis_field: tuple[str, str] = ("scene_x", "scene_y"),
    stretched: bool = False,
    num_wavelength: int = 3,
) -> ctis.instruments.OptikaInstrument:
    """
    A small instrument on a linear system of :mod:`optika`, with three
    channels and three wavelengths.

    Parameters
    ----------
    wavelength
        The two ends of the band of the scene.
    material
        The material of the sensor, or :obj:`None` for the ideal one, which
        responds to every wavelength in the same way.
    vignetted
        Whether to give the system a vignetting model and a field stop.
    ions
        The shift of each spectral line from the band, if the scene has
        several: each line then covers a band as wide as `wavelength`,
        shifted by its own amount.
    axis_field
        The two spatial axes of the scene, which can be named like the
        pixels of the sensor, ``sensor_x`` and ``sensor_y``.
    stretched
        Whether the cells of the scene grow across the field, so that
        their volumes differ, as those of an observation can.
    num_wavelength
        The number of wavelengths of the band, or of each spectral line.
        The matrices of an instrument blur every wavelength of a line with
        one kernel, so they give the images of a sensor which blurs to
        within rounding only if the line has one wavelength.
    """
    wavelength_min, wavelength_max = wavelength

    # the wavelengths of the scene, and the band which holds all of them
    band = na.linspace(
        start=wavelength_min,
        stop=wavelength_max,
        axis="wavelength",
        num=num_wavelength + 1,
    )
    axis_ion = None
    if ions is not None:
        axis_ion = "ion"
        band = band + na.ScalarArray(ions, axes=axis_ion)
    low = band.min().ndarray
    high = band.max().ndarray
    width = high - low

    kwargs_system = dict()
    if vignetted:
        cells = na.SpectralPositionalVectorArray(
            wavelength=na.linspace(low, high, axis="wavelength", num=3),
            position=na.Cartesian2dVectorLinearSpace(
                start=-25 * u.arcsec,
                stop=+25 * u.arcsec,
                axis=na.Cartesian2dVectorArray(*axis_field),
                num=6,
            ),
        )
        position = cells.cell_centers(axis_field).position
        kwargs_system = dict(
            vignetting=optika.radiometry.PolynomialVignettingModel(
                coordinates_scene=cells,
                illumination=1 - 0.2 * position.x / (25 * u.arcsec),
                axis_wavelength="wavelength",
                axis_field=axis_field,
                degree=1,
            ),
            field_stop=optika.apertures.CircularAperture(radius=15 * u.arcsec),
        )

    kwargs_sensor = dict()
    if material is not None:
        kwargs_sensor = dict(material=material)

    channel = na.linspace(0, 360, axis="channel", num=3, endpoint=False) * u.deg
    system = optika.systems.LinearSystem(
        area_effective=optika.radiometry.InterpolatedEffectiveAreaModel(
            wavelength=na.linspace(
                start=low - width,
                stop=high + width,
                axis="wavelength",
                num=10,
            ),
            area=na.linspace(1, 2, axis="wavelength", num=10) * u.cm**2,
            axis_wavelength="wavelength",
        ),
        distortion=optika.distortion.SimpleDistortionModel(
            plate_scale=0.75 * u.arcsec / u.pix,
            dispersion=3 * width / (32 * u.pix),
            angle=channel,
            reference=na.SpectralPositionalVectorArray(
                wavelength=(low + high) / 2,
                position=na.Cartesian2dVectorArray(16, 16) * u.pix,
            ),
        ),
        sensor=optika.sensors.ImagingSensor(
            width_pixel=15 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("sensor_x", "sensor_y"),
            timedelta_exposure=1 * u.s,
            num_pixel=na.Cartesian2dVectorArray(32, 32),
            **kwargs_sensor,
        ),
        **kwargs_system,
    )
    # the scene grid spans the field of view so the backprojection of a
    # contained source is not clipped
    position = na.Cartesian2dVectorLinearSpace(
        start=-20 * u.arcsec,
        stop=+20 * u.arcsec,
        axis=na.Cartesian2dVectorArray(*axis_field),
        num=21,
    )
    if stretched:
        position = position.explicit
        position = position * (1 + position / (100 * u.arcsec))
    coordinates_scene = na.SpectralPositionalVectorArray(
        wavelength=band,
        position=position,
    )
    return ctis.instruments.OptikaInstrument(
        system=system,
        coordinates_scene=coordinates_scene,
        channel=channel,
        axis_channel="channel",
        axis_wavelength="wavelength",
        axis_scene_xy=axis_field,
        axis_ion=axis_ion,
    )


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        _instrument_optika(),
        _instrument_optika(material=_ccd97()),
        _instrument_optika(
            material=_ccd97(),
            ions=[0, 60] * u.nm,
        ),
        _instrument_optika(
            material=_ccd97(),
            axis_field=("sensor_x", "sensor_y"),
            stretched=True,
        ),
        _instrument_optika(
            material=_ccd97(diffusion=True),
            num_wavelength=1,
        ),
        _instrument_optika(
            material=_ccd97(diffusion=True),
            ions=[0, 60] * u.nm,
            vignetted=True,
            num_wavelength=1,
        ),
    ],
    ids=[
        "ideal sensor",
        "sensor whose gain varies",
        "two ions",
        "scene named like the pixels",
        "sensor which blurs",
        "two ions, sensor which blurs",
    ],
)
class TestOptikaInstrument(
    AbstractTestAbstractLinearInstrument,
):
    def test__operators(
        self,
        a: ctis.instruments.OptikaInstrument,
    ) -> None:
        operators = a._operators()

        assert operators is not None

        # the operators blur their images if the charge of the sensor
        # diffuses, with a kernel for each line which spreads the signal of
        # a pixel without changing its total
        material = a.system.sensor.material
        kernel = operators.kernel
        if getattr(material, "diffusion", None) is None:
            assert kernel is None
        else:
            num_axis = len(operators.shape_channel) + len(operators.shape_line)
            assert kernel.ndim == num_axis + 2
            assert kernel.shape[~1] * kernel.shape[~0] > 1
            assert kernel.shape[~1] % 2 == 1
            assert kernel.shape[~0] % 2 == 1
            assert np.all(kernel >= 0)
            assert np.allclose(kernel.sum((~1, ~0)), 1, rtol=1e-12, atol=0)

        super().test__operators(a)

    def test__operators_energy(
        self,
        a: ctis.instruments.OptikaInstrument,
    ) -> None:
        """
        The operators take a scene in photons, and hold the energy of a
        photon of each voxel, which a scene in units of energy is divided
        by: the images of the quotient are those which the instrument
        itself gives of the scene in units of energy.
        """
        operators = a._operators()
        energy = operators.energy

        shape_scene = operators.shape_scene
        shape_images = operators.shape_images
        dims_scene = tuple(shape_scene.values())

        # one energy for each wavelength of each line, which broadcasts
        # against the scene and the frames
        dims_energy = tuple(
            num if ax in a._axis_spectral else 1 for ax, num in shape_scene.items()
        )

        assert energy.shape == dims_energy + (1,)
        assert energy.dtype == operators.dtype
        assert energy.size == 1 or np.ptp(energy) > 0

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=dims_scene)

        expected = a.image(
            scene=na.ScalarArray(
                ndarray=scene << operators.unit_scene * operators.unit_energy,
                axes=tuple(shape_scene),
            ),
            noise=False,
        ).outputs
        expected = expected.ndarray_aligned(tuple(shape_images))
        expected = expected.to_value(operators.unit_images)

        images, _ = operators.image(scene[..., np.newaxis] / energy)
        images = images[..., 0]

        assert images.sum() > 0
        assert np.allclose(images, expected, rtol=1e-10, atol=1e-10 * expected.max())

    def test_matrices_energy(
        self,
        a: ctis.instruments.OptikaInstrument,
    ) -> None:
        """
        The matrices take a scene in photons, and hold the energy of a photon
        of each voxel, which a scene in units of energy is divided by: the
        images of the quotient are those which the instrument itself gives
        of the scene in units of energy.
        """
        result = a.matrices()
        energy = result.energy

        shape_scene = result.shape_scene
        shape_images = result.shape_images

        dims_energy = tuple(
            num if ax in a._axis_spectral else 1 for ax, num in shape_scene.items()
        )

        assert energy.shape == dims_energy
        assert np.array_equal(energy, a._operators().energy[..., 0])
        assert not np.shares_memory(energy, a._operators().energy)

        rng = np.random.default_rng(0)
        scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))

        expected = a.image(
            scene=na.ScalarArray(
                ndarray=scene << result.unit_scene * result.unit_energy,
                axes=tuple(shape_scene),
            ),
            noise=False,
        ).outputs
        expected = expected.ndarray_aligned(tuple(shape_images))
        expected = expected.to_value(result.unit_images)

        images, _ = result.image(scene / energy)

        assert images.sum() > 0
        _assert_allclose(images, expected, rtol=1e-10)

    def _with_read_noise(self, a, read_noise):
        sensor = dataclasses.replace(a.system.sensor, read_noise=read_noise)
        return dataclasses.replace(
            a,
            system=dataclasses.replace(a.system, sensor=sensor),
        )

    def test_snr_photons(
        self,
        a: ctis.instruments.OptikaInstrument,
    ) -> None:
        # a scene in photons has the ratio of the same scene in units of
        # energy
        scene = _scene(a)
        photons = scene.outputs / a._energy_per_photon
        photons = photons.to(a._operators().unit_scene)

        result = a.snr(photons)

        assert np.any(result > 0)
        assert np.allclose(
            result.ndarray,
            a.snr(scene).ndarray_aligned(result.axes),
            rtol=1e-12,
            atol=0,
        )


def test_optika_operators_vignetted() -> None:
    """
    The operators reproduce an instrument with vignetting and a field stop:
    their backprojection inverts the first and keeps the second, as that of
    :mod:`optika` does.
    """
    a = _instrument_optika(vignetted=True)
    operators = a._operators()

    # the vignetting weighs the cells of the scene unevenly
    assert operators is not None
    assert np.ptp(a._weights_input(dict()).ndarray) > 0

    # the field stop leaves some of the scene out of every image
    image = np.ones(tuple(operators.shape_images.values()) + (1,))
    backprojected = operators.backproject(image)

    assert np.any(backprojected == 0)
    assert np.any(backprojected > 0)

    TestOptikaInstrument().test__operators(a)


def test_optika_operators_line() -> None:
    """
    Across one spectral line in the extreme ultraviolet, the
    variance-to-mean ratio of a real sensor changes by about three parts in
    a thousand, more than the tolerance, but strays from the middle of its
    range by half of that, which is within it.
    The operators take the middle for the whole line: their images are
    those of the instrument, to within what one blur of the sensor for the
    line misplaces, see :func:`test_optika_operators_blur_line`, and their
    variance is within the tolerance of its own.
    """
    a = _instrument_optika(
        wavelength=[62.9, 63.1] * u.nm,
        material=_ccd97(diffusion=True),
    )
    operators = a._operators()

    assert operators is not None

    shape_scene = operators.shape_scene
    shape_images = operators.shape_images

    rng = np.random.default_rng(0)
    scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))
    scene_named = na.ScalarArray(
        ndarray=scene << operators.unit_scene,
        axes=tuple(shape_scene),
    )

    # the ratio of each wavelength, from the images which keep them apart
    kwargs = dict(noise=False, uncertainty=True)
    separate = a.image(scene_named, integrate=False, **kwargs).outputs
    ratio = np.square(separate.width).sum(tuple(shape_images))
    ratio = (ratio / separate.nominal.sum(tuple(shape_images))).ndarray.value
    middle = (ratio.max() + ratio.min()) / 2

    assert ratio.shape == (shape_scene["wavelength"],)
    assert np.ptp(ratio) > a._tolerance_vmr * middle
    assert np.abs(ratio - middle).max() < a._tolerance_vmr * middle

    expected = a.image(scene_named, **kwargs).outputs
    nominal = expected.nominal.ndarray_aligned(tuple(shape_images))
    nominal = nominal.to_value(operators.unit_images)
    variance_expected = np.square(expected.width)
    variance_expected = variance_expected.ndarray_aligned(tuple(shape_images))
    variance_expected = variance_expected.to_value(operators.unit_images**2)

    images, variance = operators.image(scene[..., np.newaxis])
    images = images[..., 0]
    variance = variance[..., 0]

    assert images.sum() > 0
    assert np.allclose(images, nominal, rtol=1e-6, atol=1e-6 * nominal.max())

    lit = nominal > 1e-3 * nominal.max()
    error = np.abs(variance[lit] / variance_expected[lit] - 1)

    assert error.max() < a._tolerance_vmr
    assert error.max() > 1e-6


def test_optika_operators_band() -> None:
    """
    Across a band which the variance-to-mean ratio of the sensor changes by
    several percent over, the instrument provides no operators, and is left
    to its own methods.
    """
    a = _instrument_optika(
        wavelength=[58, 63] * u.nm,
        material=_ccd97(),
    )

    assert a._operators() is None
    assert a._operators(np.float32) is None
    assert "strays further than 0.2% from the middle" in a._operators_reason()


def test_optika_operators_blur_band() -> None:
    """
    Across a band of visible light, photons are absorbed at depths which
    change with their wavelength, and so does how far their charge
    diffuses: the blur of the sensor changes by more than the operators can
    express with one kernel, so the instrument provides none, and is left to
    its own methods.
    """
    a = _instrument_optika(material=_ccd97(diffusion=True))

    reason = (
        "the blur of its sensor moves more than 0.2% of the signal of a pixel to "
        "other pixels across the wavelengths of a line"
    )

    assert a._operators() is None
    assert a._operators(np.float32) is None
    assert a._operators_reason() == reason

    # its methods blur each wavelength with its own kernel
    image = a.image(_scene(a), noise=False).outputs
    sharp = dataclasses.replace(
        a,
        system=dataclasses.replace(
            a.system,
            sensor=dataclasses.replace(a.system.sensor, material=_ccd97()),
        ),
    )
    image_sharp = sharp.image(_scene(sharp), noise=False).outputs

    assert sharp._operators() is not None
    assert np.isclose(image.sum().ndarray, image_sharp.sum().ndarray, rtol=1e-5)
    assert image.max() < 0.95 * image_sharp.max()


def test_optika_operators_blur_line() -> None:
    """
    Across one spectral line in the extreme ultraviolet, every photon is
    absorbed at the surface of the sensor, so its blur hardly changes.
    The operators blur the line with one kernel, the mean of those of its
    wavelengths, each divided by its sum, and their images are those of the
    instrument to within the share of the signal which that misplaces.
    """
    a = _instrument_optika(
        wavelength=[62.9, 63.1] * u.nm,
        material=_ccd97(diffusion=True),
    )
    operators = a._operators()

    assert operators is not None

    # the kernel of each wavelength, as the sensor gives it
    axis_kernel = ("kernel_x", "kernel_y")
    wavelength = a.coordinates_scene.wavelength.cell_centers("wavelength")
    kernel = a.system.sensor.kernel(
        wavelength=wavelength,
        axis_x=axis_kernel[0],
        axis_y=axis_kernel[1],
        direction=a.system.direction,
    ).outputs
    kernel = kernel / kernel.sum(axis_kernel)
    kernel = kernel.ndarray_aligned(("wavelength",) + axis_kernel)
    kernel = kernel.to_value(u.dimensionless_unscaled)

    mean = kernel.mean(0)
    moved = np.abs(kernel - mean).sum((1, 2)) / 2

    assert kernel.shape[0] == operators.shape_scene["wavelength"]
    assert operators.kernel.shape == (1,) + mean.shape
    assert np.allclose(operators.kernel[0], mean, rtol=1e-12, atol=0)
    assert 0 < moved.max() < a._tolerance_kernel

    shape_scene = operators.shape_scene
    shape_images = operators.shape_images

    rng = np.random.default_rng(0)
    scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))

    expected = a.image(
        scene=na.ScalarArray(scene << operators.unit_scene, axes=tuple(shape_scene)),
        noise=False,
    ).outputs
    expected = expected.ndarray_aligned(tuple(shape_images))
    expected = expected.to_value(operators.unit_images)

    images, _ = operators.image(scene[..., np.newaxis])
    images = images[..., 0]

    error = np.abs(images - expected).max() / expected.max()

    assert images.sum() > 0
    assert error < 2 * moved.max()
    assert error > 1e-12


def test_optika_operators_blur_axis() -> None:
    """
    An instrument whose sensor has a blur with an axis of its own, here a
    depletion region for each of two times, provides no operators, and
    names the axis.
    """
    material = _ccd97(diffusion=True)
    diffusion = material.diffusion
    diffusion = dataclasses.replace(
        diffusion,
        thickness_depletion=diffusion.thickness_depletion
        * na.ScalarArray(np.array([1.0, 1.1]), axes="time"),
    )
    a = _instrument_optika(
        material=dataclasses.replace(material, diffusion=diffusion),
        num_wavelength=1,
    )

    assert a._operators() is None
    assert "the blur of its sensor has the axis 'time'" in a._operators_reason()


@pytest.mark.parametrize(
    argnames="axis",
    argvalues=[0, 1],
    ids=["one column", "one row"],
)
def test_optika_operators_blur_single(axis: int) -> None:
    """
    A sensor with a single pixel along one of its axes loses what its blur
    spreads past the two edges there, and :mod:`optika` does not take the
    one pixel which the instrument exposes to be lit like neighbors which
    it does not have: its signal for a photon is what stays in it.
    The operators blur such a sensor along its other axis alone, so that
    the loss is counted once, and their images are those of the instrument.
    """
    a = _instrument_optika(
        wavelength=[62.9, 63.1] * u.nm,
        material=_ccd97(diffusion=True),
        num_wavelength=1,
    )
    num_pixel = [32, 32]
    num_pixel[axis] = 1
    sensor = dataclasses.replace(
        a.system.sensor,
        num_pixel=na.Cartesian2dVectorArray(*num_pixel),
    )
    b = dataclasses.replace(a, system=dataclasses.replace(a.system, sensor=sensor))

    kernel = a._operators().kernel
    kernel_single = b._operators().kernel

    # the middle of the kernel of the whole sensor along that axis, which
    # holds less than the whole signal, divided by its sum
    index = [slice(None)] * kernel.ndim
    index[kernel.ndim - 2 + axis] = slice(
        kernel.shape[~1] // 2, kernel.shape[~1] // 2 + 1
    )
    middle = kernel[tuple(index)]

    assert kernel_single.shape == middle.shape
    assert middle.sum() < 0.9
    assert np.allclose(kernel_single, middle / middle.sum(), rtol=1e-12, atol=0)

    TestOptikaInstrument().test__operators(b)


def test_optika_operators_blur_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    An instrument whose sensor responds differently from pixel to pixel,
    here one which the light reaches at an angle for each pixel, provides no
    operators, and does not ask the sensor for its blur before it finds that
    out: the blur of such a sensor is a kernel for each of its pixels, which
    takes far more memory than anything else the instrument asks for.
    """
    a = _instrument_optika(material=_ccd97(diffusion=True), num_wavelength=1)
    sensor = a.system.sensor

    assert a._operators() is not None

    calls = []
    kernel = type(sensor).kernel

    def counted(self: object, *args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return kernel(self, *args, **kwargs)

    monkeypatch.setattr(type(sensor), "kernel", counted)

    # the blur is asked for, once, if the sensor responds the same everywhere
    b = dataclasses.replace(a, system=dataclasses.replace(a.system, direction=0.9))

    assert b._operators() is not None
    assert len(calls) == 1

    axis_x, axis_y = a.axis_sensor_xy
    shape_sensor = a._operators().shape_sensor
    direction = na.linspace(0.9, 1, axis=axis_x, num=shape_sensor[axis_x])
    direction = direction * na.linspace(0.9, 1, axis=axis_y, num=shape_sensor[axis_y])
    c = dataclasses.replace(
        a,
        system=dataclasses.replace(a.system, direction=direction),
    )

    assert c._operators() is None
    assert "differently from pixel to pixel" in c._operators_reason()
    assert len(calls) == 1


def test_optika_operators_blur_assigned() -> None:
    """
    The blur follows the sensor: an instrument which is assigned a sensor
    whose charge diffuses blurs with the kernel of that sensor from then on,
    on the matrices which it had, and one which is assigned a sensor whose
    charge does not diffuse stops blurring.
    """
    a = _instrument_optika(material=_ccd97(), num_wavelength=1)
    system = a.system

    operators = a._operators()

    assert operators.kernel is None

    sensor = dataclasses.replace(system.sensor, material=_ccd97(diffusion=True))
    a.system = dataclasses.replace(system, sensor=sensor)

    operators_new = a._operators()

    assert operators_new is not operators
    assert operators_new.forward is operators.forward
    assert operators_new.backward is operators.backward
    assert operators_new.kernel is not None
    TestOptikaInstrument().test__operators(a)

    a.system = system

    assert a._operators().forward is operators.forward
    assert a._operators().kernel is None
    TestOptikaInstrument().test__operators(a)


def test_operators_blur() -> None:
    """
    Operators which are given a blur apply it beside their matrices: what
    the matrix of the forward model brings to the pixels from each line is
    convolved with the kernel of that channel and line, before the pixels
    which the instrument does not model are left out, and the
    backprojection starts with the correlation of the images with each
    kernel, after those pixels are left out.
    The matrices which other codes are given hold the same blur, and the
    signal-to-noise ratio is that of the blurred images of each pixel of
    the scene alone.

    The blur here is not symmetric, reaches further along one axis of the
    sensor than along the other, and differs for every channel and line, so
    that a kernel which is flipped, turned or given to another line is
    told from the right one.
    """
    a = _instrument_optika(ions=[0, 60] * u.nm)
    sharp = a._operators()

    rng = np.random.default_rng(0)

    dims_channel = tuple(sharp.shape_channel.values())
    dims_line = tuple(sharp.shape_line.values())
    dims_scene = tuple(sharp.shape_scene.values())
    dims_sensor = tuple(sharp.shape_sensor.values())
    dims_images = dims_channel + dims_sensor
    num_frame = 2

    kernel = rng.uniform(0, 1, size=dims_channel + dims_line + (3, 5))
    kernel[0, 0, 0, 0] = 0
    kernel = kernel / kernel.sum((~1, ~0), keepdims=True)

    # factors of the lines and of the pixels which all differ, and a fifth
    # of the pixels left out
    gain = rng.uniform(1, 2, size=dims_channel + dims_line)
    vmr = rng.uniform(1, 2, size=dims_channel + dims_line)
    variance_read = rng.uniform(1, 2, size=dims_images)
    where = rng.uniform(size=dims_images) > 0.2

    factors = dict(gain=gain, vmr=vmr, variance_read=variance_read)
    plain = dataclasses.replace(sharp, **factors)
    blurred = dataclasses.replace(plain, kernel=kernel, where=where)

    def filtered(values: np.ndarray, transpose: bool) -> np.ndarray:
        """
        The images of each channel, line and frame, convolved with the
        kernel of that channel and line, or correlated with it.
        """
        function = scipy.ndimage.correlate if transpose else scipy.ndimage.convolve
        result = np.empty_like(values)
        for index in np.ndindex(dims_channel + dims_line):
            for f in range(values.shape[~0]):
                result[index + (..., f)] = function(
                    values[index + (..., f)],
                    kernel[index],
                    mode="constant",
                    cval=0,
                )
        return result

    modeled = where[:, np.newaxis, ..., np.newaxis]

    # the forward model
    scene = rng.uniform(1, 2, size=dims_scene + (num_frame,))

    brought = np.where(modeled, filtered(plain.photons(scene), transpose=False), 0)
    signal = (gain[..., np.newaxis, np.newaxis, np.newaxis] * brought).sum(1)
    shot = ((gain * vmr)[..., np.newaxis, np.newaxis, np.newaxis] * brought).sum(1)
    noise = np.where(where[..., np.newaxis], shot + variance_read[..., np.newaxis], 0)

    images, variance = blurred.image(scene)

    assert np.any(brought[~np.broadcast_to(modeled, brought.shape)] == 0)
    assert np.allclose(blurred.photons(scene), brought, rtol=1e-12, atol=0)
    assert np.allclose(images, signal, rtol=1e-12, atol=0)
    assert np.allclose(variance, noise, rtol=1e-12, atol=0)

    # the backprojection, of images which are not a number in the pixels
    # that the instrument does not model
    observed = rng.uniform(1, 2, size=dims_images + (num_frame,))
    observed[~where] = np.nan

    lines = np.where(where[..., np.newaxis], observed, 0)
    lines = np.broadcast_to(lines[:, np.newaxis], brought.shape)
    lines = filtered(lines, transpose=True)
    lines = lines.reshape(plain.backward.shape_input + (num_frame,))
    backprojected = plain._apply(plain.backward, lines)

    result = blurred.backproject(observed)

    assert result.shape == backprojected.shape
    assert np.allclose(result, backprojected, rtol=1e-12, atol=0)
    assert not np.allclose(result, plain.backproject(lines[:, :1, 0]), rtol=1e-3)

    # the matrices which other codes are given
    axes_scene = tuple(blurred.shape_scene)
    axes_sensor = tuple(blurred.shape_sensor)
    forward = _matrices.fold_forward(blurred, axes_scene, axes_sensor)
    backward = _matrices.fold_backward(blurred, axes_scene, axes_sensor)

    assert forward.nnz > 2 * sharp.forward.num_entries
    _assert_allclose(
        forward @ scene[..., 0].reshape(-1),
        images[..., 0].reshape(-1),
        rtol=1e-12,
    )
    _assert_allclose(
        backward @ observed[..., 0].reshape(-1),
        (result * blurred.scale_backproject)[..., 0].reshape(-1),
        rtol=1e-12,
    )

    # the signal-to-noise ratio of every pixel of the scene alone, from the
    # images of a scene for each ion and each pixel, in which it is alone
    num_ion = dims_scene[0]
    num_xy = math.prod(dims_scene[~1:])
    alone = np.zeros((num_ion, dims_scene[1], num_xy, num_ion, num_xy))
    for ion in range(num_ion):
        for xy in range(num_xy):
            alone[ion, :, xy, ion, xy] = scene[ion, ..., 0].reshape(-1, num_xy)[:, xy]
    alone = alone.reshape(dims_scene + (num_ion * num_xy,))

    brought = blurred.photons(alone)
    signal = gain[..., np.newaxis, np.newaxis, np.newaxis] * brought
    noise = (gain * vmr)[..., np.newaxis, np.newaxis, np.newaxis] * brought
    noise = noise + variance_read[:, np.newaxis, ..., np.newaxis]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(brought > 0, np.square(signal) / noise, 0)
    ratio = np.sqrt(ratio.sum((0, 1, 2, 3))).reshape((num_ion,) + dims_scene[~1:])

    result = blurred.snr(scene[..., :1])[..., 0]

    assert np.allclose(result, ratio, rtol=1e-10, atol=0)
    assert not np.allclose(result, plain.snr(scene[..., :1])[..., 0], rtol=1e-3)


@pytest.mark.parametrize(
    argnames="shape",
    argvalues=[(3, 4), (2, 2), (3,)],
)
def test_operators_blur_invalid(shape: tuple[int, ...]) -> None:
    """
    A blur without an axis of odd length for the offsets along each spatial
    axis of the sensor has no pixel in its middle, and is refused.
    """
    operators = _instrument_optika()._operators()

    with pytest.raises(ValueError, match="an axis of odd length for the offsets"):
        dataclasses.replace(operators, kernel=np.ones(shape))


def test_optika_num_channel() -> None:
    """
    Once the operators are assembled, the channels are counted on them, so
    that counting them does not compute again the weights which the
    operators released.
    """
    a = _instrument_optika()

    num_channel = a.num_channel

    assert "weights" in vars(a)
    assert a._operators() is not None
    assert "weights" not in vars(a)

    assert a.num_channel == num_channel
    assert "weights" not in vars(a)


def test_optika_operators_subclass() -> None:
    """
    A subclass of the instrument which replaces its image does not provide
    operators, so that it is inverted with its own methods.
    """

    @dataclasses.dataclass
    class Dimmed(ctis.instruments.OptikaInstrument):
        """An instrument which measures half of the signal."""

        def image(
            self,
            scene: na.AbstractScalar | na.AbstractFunctionArray,
            integrate: bool = True,
            noise: bool = True,
            uncertainty: bool = False,
        ) -> na.FunctionArray:
            result = super().image(
                scene=scene,
                integrate=integrate,
                noise=noise,
                uncertainty=uncertainty,
            )
            return result.replace(outputs=result.outputs / 2)

    a = _instrument_optika()
    kwargs = {
        field.name: getattr(a, field.name)
        for field in dataclasses.fields(a)
        if field.init
    }
    dimmed = Dimmed(**kwargs)
    scene = _scene(a)

    assert Dimmed._overridden()
    assert not ctis.instruments.OptikaInstrument._overridden()
    assert dimmed._operators() is None
    assert "its class, `Dimmed`, replaces" in dimmed._operators_reason()
    _assert_close(
        dimmed.image(scene, noise=False).outputs,
        a.image(scene, noise=False).outputs / 2,
    )


def test_optika_operators_unsupported() -> None:
    """
    An instrument whose sensor cannot be expressed as the factors of the
    operators, here one whose read noise has no unit, provides none, and
    keeps the weights it computed before for the named arrays.
    """
    a = _instrument_optika()
    sensor = dataclasses.replace(a.system.sensor, read_noise=0)
    a = dataclasses.replace(
        a,
        system=dataclasses.replace(a.system, sensor=sensor),
    )
    weights = a.weights

    assert a._operators() is None
    assert "the read noise of its sensor is dimensionless" in a._operators_reason()
    assert vars(a)["weights"] is weights


@pytest.mark.parametrize("model", ["distortion", "field_stop"])
def test_optika_operators_system_ions(model: str) -> None:
    """
    A system with a model for each spectral line is evaluated for every line
    at once, so every block holds the lines whole, and the matrices are
    those assembled from all of the weights at once.
    """
    a = _instrument_optika(ions=[0, 60] * u.nm)
    system = a.system
    if model == "distortion":
        plate_scale = na.ScalarArray([0.75, 0.76] * u.arcsec / u.pix, axes="ion")
        distortion = dataclasses.replace(system.distortion, plate_scale=plate_scale)
        system = dataclasses.replace(system, distortion=distortion)
    else:
        radius = na.ScalarArray([15, 16] * u.arcsec, axes="ion")
        field_stop = optika.apertures.CircularAperture(radius=radius)
        system = dataclasses.replace(system, field_stop=field_stop)
    a = dataclasses.replace(a, system=system)

    blocks = a._blocks()

    assert "ion" in a._axes_whole
    assert len(blocks) == a._shape_wavelength["wavelength"]
    assert all(set(index) == {"wavelength"} for index in blocks)

    operators = a._operators()
    forward, backward = _matrices_at_once(a, np.float64)

    _assert_same_matrix(operators.forward, forward)
    _assert_same_matrix(operators.backward, backward)


@pytest.mark.parametrize(
    argnames="cells,vertices",
    argvalues=[
        (slice(1, 2), slice(1, 3)),
        (slice(1, None), slice(1, None)),
        (slice(-2, -1), slice(-3, -1)),
    ],
    ids=["one", "open", "from the end"],
)
def test_optika_scene_block(cells: slice, vertices: slice) -> None:
    """
    The part of the scene which a block is computed from is the vertices of
    the cells it holds, also for a slice which is open or counts from the
    end.
    """
    a = _instrument_optika()

    result = a._scene_block(dict(wavelength=cells)).wavelength
    expected = a.coordinates_scene[dict(wavelength=vertices)].wavelength

    assert result.shape == expected.shape
    assert np.all((result == expected).ndarray)


def test_optika_operators_response_axis() -> None:
    """
    An instrument whose sensor has a response with an axis of its own,
    here an exposure time for each of two times, provides no operators,
    and names the axis.
    """
    a = _instrument_optika()
    sensor = a.system.sensor
    sensor = dataclasses.replace(
        sensor,
        timedelta_exposure=sensor.timedelta_exposure
        * na.ScalarArray(np.ones(2), axes="time"),
    )
    a = dataclasses.replace(
        a,
        system=dataclasses.replace(a.system, sensor=sensor),
    )

    reason = "the response of its sensor to the voxels of its scene has the axis 'time'"

    assert a._operators() is None
    assert reason in a._operators_reason()


@pytest.mark.parametrize(
    argnames="kwargs",
    argvalues=[
        dict(),
        dict(
            wavelength=[62.9, 63.1] * u.nm,
            material=_ccd97(diffusion=True),
        ),
    ],
    ids=["ideal sensor", "real sensor"],
)
def test_optika_operators_unexposed(kwargs: dict) -> None:
    """
    An instrument whose sensor does not respond to the light, here one with
    no exposure time, which is the default of :mod:`optika`, provides no
    operators, and warns of nothing as it finds that out: such a sensor
    has neither a variance-to-mean ratio nor an inverse.
    """
    a = _instrument_optika(**kwargs)

    assert a._operators() is not None

    sensor = dataclasses.replace(a.system.sensor, timedelta_exposure=0 * u.s)
    a = dataclasses.replace(
        a,
        system=dataclasses.replace(a.system, sensor=sensor),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert a._operators() is None

    assert "or was not exposed" in a._operators_reason()


class _MaterialOffset(
    optika.sensors.materials.IdealSensorMaterial,
):
    """A sensor material which measures a few electrons where there is no light."""

    def signal(
        self,
        photons: u.Quantity | na.AbstractScalar,
        **kwargs: Any,
    ) -> na.AbstractScalar:
        return super().signal(photons, **kwargs) + 5 * u.electron


class _MaterialFloor(
    optika.sensors.materials.IdealSensorMaterial,
):
    """A sensor material whose noise has a part which the signal does not set."""

    def uncertainty(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        **kwargs: Any,
    ) -> na.AbstractScalar:
        variance = np.square(super().uncertainty(electrons, **kwargs))
        return np.sqrt(variance + np.square(3 * u.electron))


@pytest.mark.parametrize(
    argnames="material,reason",
    argvalues=[
        (_MaterialOffset(), "the signal of its sensor is not proportional"),
        (
            _MaterialFloor(),
            "the variance of the noise of its sensor is not proportional",
        ),
    ],
    ids=["signal with an offset", "noise with a floor"],
)
def test_optika_operators_proportional(
    material: optika.sensors.materials.AbstractSensorMaterial,
    reason: str,
) -> None:
    """
    An instrument whose sensor gives a signal, or a variance of its noise,
    which is not proportional to the light provides no operators, since
    their factors would only hold for the light they were measured with.
    """
    a = _instrument_optika(material=material)

    assert a._operators() is None
    assert reason in a._operators_reason()
    assert a.image(_scene(a), noise=False).outputs.sum() > 0


class _MaterialPhotons(
    optika.sensors.materials.IdealSensorMaterial,
):
    """A sensor material which takes light in photons alone."""

    def signal(
        self,
        photons: u.Quantity | na.AbstractScalar,
        **kwargs: Any,
    ) -> na.AbstractScalar:
        return super().signal(photons.to(u.photon), **kwargs)


class _MaterialShifted(
    optika.sensors.materials.IdealSensorMaterial,
):
    """
    A sensor material which takes light in units of energy for photons of a
    wavelength one part in a hundred shorter than theirs.
    """

    def signal(
        self,
        photons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        **kwargs: Any,
    ) -> na.AbstractScalar:
        if not photons.unit.is_equivalent(u.photon):
            wavelength = 0.99 * wavelength
        return super().signal(photons, wavelength, **kwargs)


@pytest.mark.parametrize(
    argnames="material",
    argvalues=[_MaterialPhotons(), _MaterialShifted()],
    ids=["photons alone", "energy of another wavelength"],
)
def test_optika_operators_energy_unsupported(
    material: optika.sensors.materials.AbstractSensorMaterial,
) -> None:
    """
    An instrument whose sensor takes no light in units of energy, or takes
    it for photons of another energy than the operators would divide it by,
    provides operators which hold no energy of a photon, so that a scene in
    units of energy is left to its own methods.
    The operators still reproduce the instrument for a scene in photons.
    """
    a = _instrument_optika(material=material)
    operators = a._operators()

    assert operators is not None
    assert operators.energy is None

    TestOptikaInstrument().test__operators(a)

    # a scene in units of energy has no ratio on them, and one in photons
    # does
    scene = _scene(a).outputs
    with pytest.raises(ValueError, match="take a scene in units of"):
        a.snr(scene)
    assert np.any(a.snr((scene / a._energy_per_photon).to(operators.unit_scene)) > 0)


def test_optika_operators_wavelength_channel() -> None:
    """
    An instrument whose scene has its wavelengths given for each channel,
    the same for all of them, provides its operators, which reproduce it.
    The energy of a photon then has the axis of the channels, which a scene
    does not have, so the operators hold none, and a scene in units of
    energy is left to the methods of the instrument.
    """
    a = _instrument_optika()
    coordinates = a.coordinates_scene

    zero = na.ScalarArray.zeros(a.channel.shape) * coordinates.wavelength.unit
    a = dataclasses.replace(
        a,
        coordinates_scene=coordinates.replace(wavelength=coordinates.wavelength + zero),
    )
    operators = a._operators()

    assert a.channel.axes[0] in a._energy_per_photon.shape
    assert operators is not None
    assert operators.energy is None

    TestOptikaInstrument().test__operators(a)

    # a scene in units of energy has no ratio on them
    with pytest.raises(ValueError, match="take a scene in units of"):
        a.snr(_scene(a))


@pytest.mark.parametrize(
    argnames="kwargs",
    argvalues=[
        dict(),
        dict(axis_field=("sensor_x", "sensor_y"), stretched=True),
    ],
    ids=["scene with axes of its own", "scene named like the pixels"],
)
def test_optika_operators_pixels(kwargs: dict) -> None:
    """
    An instrument whose sensor responds differently from pixel to pixel,
    here one whose exposure time varies over it, provides no operators,
    whatever the axes of its scene are named: their factors would hold
    the response of one pixel for all of them.
    Its own methods give every pixel the response it has.
    """
    a = _instrument_optika(**kwargs)
    operators = a._operators()

    assert operators is not None

    axis_x = a.axis_sensor_xy[0]
    ramp = na.linspace(1, 2, axis=axis_x, num=operators.shape_sensor[axis_x])

    sensor = a.system.sensor
    sensor = dataclasses.replace(
        sensor,
        timedelta_exposure=ramp * sensor.timedelta_exposure,
    )
    b = dataclasses.replace(
        a,
        system=dataclasses.replace(a.system, sensor=sensor),
    )

    assert b._operators() is None
    assert "differently from pixel to pixel" in b._operators_reason()

    expected = a.image(_scene(a), noise=False).outputs * ramp

    assert expected.sum() > 0
    _assert_close(b.image(_scene(b), noise=False).outputs, expected)


@pytest.mark.parametrize(
    argnames="nested",
    argvalues=[False, True],
    ids=["system", "sensor of the system"],
)
def test_optika_operators_assigned(nested: bool) -> None:
    """
    A system which is assigned after the operators were assembled takes
    effect, and so does a sensor which the system is assigned: the response
    of the sensor is folded into the same matrices again, and the operators
    are those of the instrument as it is now.
    """
    a = _instrument_optika()

    operators = a._operators()
    backward = operators.backward

    assert a._operators() is operators

    sensor = dataclasses.replace(
        a.system.sensor,
        timedelta_exposure=10 * u.s,
        read_noise=7 * u.electron,
        material=_ccd97(),
    )
    if nested:
        a.system.sensor = sensor
    else:
        a.system = dataclasses.replace(a.system, sensor=sensor)

    operators_new = a._operators()

    assert operators_new is not operators
    assert operators_new.forward is operators.forward
    assert operators_new.backward is backward
    assert a._operators() is operators_new
    assert "weights" not in vars(a)

    assert np.all(operators_new.scale != operators.scale)
    assert np.all(operators_new.variance_read == 49)

    TestOptikaInstrument().test__operators(a)

    assert a._operators() is operators_new


def test_optika_operators_assigned_unsupported() -> None:
    """
    An instrument stops providing its operators once it is assigned a system
    whose sensor they cannot express, and provides them again once it is
    assigned one whose sensor they can.
    """
    a = _instrument_optika()
    system = a.system

    assert a._operators() is not None

    sensor = dataclasses.replace(system.sensor, read_noise=0)
    a.system = dataclasses.replace(system, sensor=sensor)

    assert a._operators() is None
    assert a._operators() is None
    assert "the read noise of its sensor is dimensionless" in a._operators_reason()

    a.system = system

    assert a._operators() is not None
    assert a._operators_reason() is None
    TestOptikaInstrument().test__operators(a)


@pytest.mark.parametrize("vignetted", [False, True])
def test_optika_operators_weights_scene(vignetted: bool) -> None:
    """
    The weight of the cells of the scene is given to the matrix of the
    backprojection as it broadcasts against the voxels of each block, with a
    length of one along the axes it does not vary along, and gives the
    matrix which the weight of every voxel of the whole scene gives.
    """
    a = _instrument_optika(vignetted=vignetted)
    operators = a._operators()

    shape = operators.shape_channel | operators.shape_scene
    shape_scene_xy = {ax: shape[ax] for ax in a.axis_scene_xy}
    shape_block = {ax: num for ax, num in shape.items() if ax not in shape_scene_xy}

    _, _, weight = a._grids_block(
        index=dict(),
        shape_block=shape_block,
        shape_scene_xy=shape_scene_xy,
        shape_sensor=operators.shape_sensor,
    )

    if vignetted:
        assert weight.shape == (1,) + tuple(shape.values())[1:]
    else:
        assert weight.shape == (1, shape[a.axis_wavelength], 1, 1)

    forward, backward = _matrices_at_once(a, np.float64)

    _assert_same_matrix(operators.forward, forward)
    _assert_same_matrix(operators.backward, backward)


@pytest.mark.parametrize(
    argnames="a,kwargs",
    argvalues=[
        (instrument_ideal, dict(axis_ion="ion")),
        (_instrument_optika(), dict(axis_ion="ion")),
        (
            instrument_ions,
            dict(coordinates_sensor=instrument_ideal.coordinates_sensor),
        ),
    ],
    ids=["ideal, scene", "optika, scene", "ideal, sensor"],
)
@pytest.mark.parametrize("integrate", [True, False])
def test_axis_ion_unknown(
    a: ctis.instruments.AbstractLinearInstrument,
    kwargs: dict,
    integrate: bool,
) -> None:
    """
    An instrument whose `axis_ion` is not an axis of the wavelengths of its
    scene, or of those of its sensor, says so, whichever of its methods is
    called.
    """
    scene = _scene(a)
    image = a.image(scene, integrate=integrate, noise=False)

    a = dataclasses.replace(a, **kwargs)

    with pytest.raises(ValueError, match="`axis_ion` is 'ion'"):
        a.image(scene, integrate=integrate, noise=False)

    # the values of the images, whose coordinates can be those of a sensor
    # which the instrument no longer has
    with pytest.raises(ValueError, match="`axis_ion` is 'ion'"):
        a.backproject(image.outputs, integrate=integrate)

    with pytest.raises(ValueError, match="`axis_ion` is 'ion'"):
        a._operators()


@pytest.mark.parametrize(
    argnames="a,kwargs,messages",
    argvalues=[
        (
            instrument_ideal,
            dict(axis_wavelength="velocity"),
            [
                "the wavelengths of `coordinates_scene` have no axis 'velocity'",
                "the wavelengths of `coordinates_sensor` have no axis 'velocity'",
            ],
        ),
        (
            instrument_ideal,
            dict(
                coordinates_sensor=na.DopplerPositionalVectorArray.from_velocity(
                    velocity=na.linspace(-500, 500, axis="velocity", num=21)
                    * u.km
                    / u.s,
                    wavelength_rest=wavelength_rest,
                    position=position_sensor,
                ),
            ),
            ["the wavelengths of `coordinates_sensor` have no axis 'wavelength'"],
        ),
        (
            instrument_ideal,
            dict(axis_scene_xy=("scene_x", "y")),
            ["the positions of `coordinates_scene` have no axis 'y'"],
        ),
        (
            instrument_ideal,
            dict(axis_sensor_xy=("x", "y")),
            ["the positions of `coordinates_sensor` have no axis 'x' or 'y'"],
        ),
        (
            instrument_ideal,
            dict(axis_wavelength="velocity", axis_scene_xy=("x", "y")),
            [
                "the wavelengths of `coordinates_scene` have no axis 'velocity'",
                "the wavelengths of `coordinates_sensor` have no axis 'velocity'",
                "the positions of `coordinates_scene` have no axis 'x' or 'y'",
            ],
        ),
        (
            instrument_ideal,
            dict(axis_wavelength=("wavelength",)),
            ["`axis_wavelength` is ('wavelength',), but it should be the name of"],
        ),
        (
            instrument_ideal,
            dict(axis_scene_xy="scene_x", axis_sensor_xy=("sensor_x",)),
            [
                "`axis_scene_xy` is 'scene_x', but it should be the names of two",
                "`axis_sensor_xy` is ('sensor_x',), but it should be the names of",
            ],
        ),
        # the wavelengths of the sensor are those of the scene, and are not
        # reported again
        (
            _instrument_optika(),
            dict(axis_wavelength="velocity"),
            ["the wavelengths of `coordinates_scene` have no axis 'velocity'"],
        ),
        (
            _instrument_optika(),
            dict(axis_scene_xy=("x", "y")),
            ["the positions of `coordinates_scene` have no axis 'x' or 'y'"],
        ),
    ],
    ids=[
        "ideal, wavelength",
        "ideal, wavelength of the sensor",
        "ideal, scene",
        "ideal, sensor",
        "ideal, several",
        "ideal, wavelength not a name",
        "ideal, not pairs",
        "optika, wavelength",
        "optika, scene",
    ],
)
@pytest.mark.parametrize("integrate", [True, False])
def test_axes_unknown(
    a: ctis.instruments.AbstractLinearInstrument,
    kwargs: dict,
    messages: list[str],
    integrate: bool,
) -> None:
    """
    An instrument which names an axis wrongly, as something other than an
    axis name or a pair of them, or as an axis that its grids do not have,
    says which axis, and which grid, whichever of its methods is called, and
    says so of every such axis at once, and of no other.
    """
    scene = _scene(a)
    image = a.image(scene, integrate=integrate, noise=False)

    a = dataclasses.replace(a, **kwargs)

    errors = []

    # the scene and the images with their coordinates, which are those of
    # grids which the instrument may no longer have, and without them
    for given_scene, given_image in ((scene, image), (scene.outputs, image.outputs)):
        with pytest.raises(ValueError) as error:
            a.image(given_scene, integrate=integrate, noise=False)
        errors.append(error.value)

        with pytest.raises(ValueError) as error:
            a.backproject(given_image, integrate=integrate)
        errors.append(error.value)

    with pytest.raises(ValueError) as error:
        a._operators()
    errors.append(error.value)

    for error in errors:
        for message in messages:
            assert message in str(error)
        assert str(error).count("`axis_") == len(messages)


def test_image_ions() -> None:
    """
    The image of a scene of several spectral lines is the sum of the images
    of its lines, which the instrument gives one at a time if it is not told
    that they are lines.
    The variances of the lines add, and the read noise is added once.
    """
    a = dataclasses.replace(instrument_ions, read_noise=5 * u.electron)
    separate = dataclasses.replace(a, axis_ion=None)

    assert a._operators() is not None
    assert separate._operators() is None
    assert "its weights have the axes" in separate._operators_reason()

    # a scene which is dim enough for its noise to be drawn
    scene = _scene_frames(a, shape_frames=dict()).outputs
    brightest = a.image(scene, noise=False).outputs.max()
    scene = scene * (100 / brightest.ndarray.to_value(u.electron))
    axis = ("ion", "wavelength")

    expected = separate.image(scene, integrate=False, noise=False, uncertainty=True)
    expected = expected.outputs
    nominal = expected.nominal.sum(axis)
    variance = np.square(expected.width).sum(axis) + np.square(a.read_noise)

    assert expected.nominal.shape["ion"] == 2

    kwargs = dict(noise=False, uncertainty=True)

    for result in (
        a.image(scene, **kwargs),
        a._image_weights(scene, integrate=True, **kwargs),
    ):
        assert "ion" not in result.outputs.shape
        assert "ion" not in result.inputs.wavelength.shape
        _assert_close(result.outputs.nominal, nominal)
        _assert_close(np.square(result.outputs.width), variance)

    # with noise, each line is drawn on its own, and the width is unchanged
    noisy = a.image(scene, noise=True, uncertainty=True).outputs

    assert "ion" not in noisy.shape
    assert np.all(noisy.nominal != nominal)
    _assert_close(np.square(noisy.width), variance)

    # the wavelengths of an integrated image are the ends of the whole band
    wavelength = a.coordinates_sensor.wavelength
    edges = result.inputs.wavelength

    assert np.all(edges.min() == wavelength.min())
    assert np.all(edges.max() == wavelength.max())


def test_backproject_ions() -> None:
    """
    The backprojection of an image is spread evenly over the wavelengths of
    every spectral line, since any of them could have contributed to it, so
    each line gets its share of what it would get alone, and the total of
    the image is conserved.
    """
    a = instrument_ions
    separate = dataclasses.replace(a, axis_ion=None)

    image = a.image(_scene_frames(a, shape_frames=dict()), noise=False).outputs

    expected = separate.backproject(image).outputs / 2

    for result in (
        a.backproject(image),
        a._backproject_weights(image, integrate=True),
    ):
        assert result.outputs.shape["ion"] == 2
        _assert_close(result.outputs, expected)


def _instrument_optika_ions(
    num_wavelength: int = 3,
) -> ctis.instruments.OptikaInstrument:
    """
    An instrument on a linear system of :mod:`optika` with a scene of two
    spectral lines in the extreme ultraviolet, which overlap on its sensors,
    and a sensor which responds to each of them in its own way, and blurs
    each with its own kernel.

    Parameters
    ----------
    num_wavelength
        The number of wavelengths of each line.
        The matrices take one variance-to-mean ratio and one blur of the
        sensor for a line, so they give the images of the instrument and
        the variance of their noise to within rounding only if the line has
        one wavelength, and to within a tolerance otherwise.
    """
    return _instrument_optika(
        wavelength=[62.9, 63.1] * u.nm,
        material=_ccd97(diffusion=True),
        ions=[0, -4.6] * u.nm,
        num_wavelength=num_wavelength,
    )


def test_optika_image_ions() -> None:
    """
    The image of a scene of several spectral lines is the sum of the images
    of its lines, which the instrument gives one at a time if it is not told
    that they are lines.
    The variances of the lines add, and the read noise is added once.
    """
    a = _instrument_optika_ions()
    sensor = dataclasses.replace(a.system.sensor, read_noise=5 * u.electron)
    a = dataclasses.replace(
        a,
        system=dataclasses.replace(a.system, sensor=sensor),
    )
    separate = dataclasses.replace(a, axis_ion=None)

    operators = a._operators()

    assert operators is not None
    assert operators.shape_line == dict(ion=2)
    assert separate._operators() is None
    assert "its weights have the axes" in separate._operators_reason()

    # a scene which is dim enough for its noise to be drawn
    scene = _scene_frames(a, shape_frames=dict()).outputs
    brightest = a.image(scene, noise=False).outputs.max()
    scene = scene * (100 / brightest.ndarray.to_value(u.electron))
    axis = ("ion", "wavelength")

    expected = separate.image(scene, integrate=False, noise=False, uncertainty=True)
    expected = expected.outputs
    nominal = expected.nominal.sum(axis)
    variance = np.square(expected.width).sum(axis) + np.square(sensor.read_noise)

    assert expected.nominal.shape["ion"] == 2

    result = a.image(scene, noise=False, uncertainty=True)

    assert "ion" not in result.outputs.shape
    assert "ion" not in result.inputs.wavelength.shape
    _assert_close(result.outputs.nominal, nominal)
    _assert_close(np.square(result.outputs.width), variance)

    # with noise, the read noise is drawn once, and the width is unchanged
    noisy = a.image(scene, noise=True, uncertainty=True).outputs

    assert "ion" not in noisy.shape
    assert np.all(noisy.nominal != nominal)
    _assert_close(np.square(noisy.width), variance)

    # and each line keeps its wavelengths if the image is not integrated
    assert a.image(scene, integrate=False, noise=False).outputs.shape["ion"] == 2


def test_optika_backproject_ions() -> None:
    """
    The backprojection of an image is spread evenly over the wavelengths of
    every spectral line, so each line gets its share of what it would get
    alone.
    """
    a = _instrument_optika_ions()
    separate = dataclasses.replace(a, axis_ion=None)

    image = a.image(_scene_frames(a, shape_frames=dict()), noise=False).outputs

    result = a.backproject(image).outputs

    assert result.shape["ion"] == 2
    _assert_close(result, separate.backproject(image).outputs / 2)


@pytest.mark.parametrize("num_wavelength", [3, 1])
def test_optika_operators_ions(num_wavelength: int) -> None:
    """
    The operators of a scene of several spectral lines take one
    variance-to-mean ratio of the sensor for each line, and blur each line
    with its own kernel: their images and their backprojections are those of
    the instrument, and their variance is within the tolerance of its own,
    where one ratio for both lines would be several percent off.

    The images of a line of one wavelength, and their variance, are those of
    the instrument to within rounding.
    Those of a line of several are its own to within what one blur for the
    line misplaces, which is far less than the tolerance in the extreme
    ultraviolet.
    """
    a = _instrument_optika_ions(num_wavelength=num_wavelength)
    operators = a._operators()

    assert operators is not None
    assert operators.vmr.shape[~0] == 2
    assert np.ptp(operators.vmr) > 0.05 * operators.vmr.mean()
    assert operators.kernel.shape[~2] == 2
    assert np.ptp(operators.kernel, axis=~2).max() > 0

    rtol = 1e-10 if num_wavelength == 1 else 1e-6

    shape_scene = operators.shape_scene
    shape_images = operators.shape_images
    shape_voxels = operators.shape_channel | shape_scene

    rng = np.random.default_rng(0)
    scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))

    expected = a.image(
        scene=na.ScalarArray(
            ndarray=scene << operators.unit_scene,
            axes=tuple(shape_scene),
        ),
        noise=False,
        uncertainty=True,
    ).outputs
    nominal = expected.nominal.ndarray_aligned(tuple(shape_images))
    nominal = nominal.to_value(operators.unit_images)
    variance_expected = np.square(expected.width)
    variance_expected = variance_expected.ndarray_aligned(tuple(shape_images))
    variance_expected = variance_expected.to_value(operators.unit_images**2)

    images, variance = operators.image(scene[..., np.newaxis])
    images = images[..., 0]
    variance = variance[..., 0]

    assert images.sum() > 0
    assert np.allclose(images, nominal, rtol=rtol, atol=rtol * nominal.max())

    lit = nominal > 1e-3 * nominal.max()
    error = np.abs(variance[lit] / variance_expected[lit] - 1)

    # a line of one wavelength has the ratio of that wavelength
    assert error.max() < a._tolerance_vmr
    if num_wavelength == 1:
        assert error.max() < 1e-10
    else:
        assert error.max() > 1e-6

    expected = a.backproject(
        image=na.ScalarArray(
            ndarray=images << operators.unit_images,
            axes=tuple(shape_images),
        ),
    ).outputs
    expected = expected.ndarray_aligned(tuple(shape_voxels))
    expected = expected.to_value(operators.unit_scene)

    result = operators.backproject(images[..., np.newaxis])
    result = (result * operators.scale_backproject)[..., 0]

    assert result.sum() > 0
    assert np.allclose(result, expected, rtol=rtol, atol=rtol * expected.max())


# two ions on a grid of velocities, the second of which emits two spectral
# lines, the second of them with half the photons of the first, and each
# line with a quantum yield of its own
wavelength_rest_tied = na.ScalarArray([171.0, 171.3] * u.AA, axes="ion")

instrument_tied = dataclasses.replace(
    instrument_ideal,
    coordinates_scene=na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest_tied,
        position=position_scene,
    ),
    coordinates_sensor=na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest_tied,
        position=position_sensor,
    ),
    axis_ion="ion",
    axis_line="line",
    wavelength_line=na.ScalarArray([171.0, 171.3, 171.6] * u.AA, axes="line"),
    ratio_line=na.ScalarArray(
        ndarray=np.array([[1, 0, 0], [0, 1, 0.5]]),
        axes=("ion", "line"),
    ),
    quantum_yield=na.ScalarArray(np.array([3.75, 2.99, 3.2]), axes="line")
    * u.electron
    / u.photon,
    read_noise=5 * u.electron,
)


def _instrument_optika_tied(
    num_wavelength: int = 3,
) -> ctis.instruments.OptikaInstrument:
    """
    An instrument on a linear system of :mod:`optika` with a scene of two
    ions in the extreme ultraviolet on a grid of velocities, the second of
    which emits two spectral lines, and a sensor which responds to each line
    in its own way, and blurs each with its own kernel.

    Parameters
    ----------
    num_wavelength
        The number of velocities of each line, see
        :func:`_instrument_optika_ions`.
    """
    a = _instrument_optika(
        wavelength=[62.9, 63.1] * u.nm,
        material=_ccd97(diffusion=True),
        ions=[0, -4.6, -2.0] * u.nm,
        num_wavelength=num_wavelength,
    )
    velocity_tied = na.linspace(-476, 476, axis="wavelength", num=num_wavelength + 1)
    velocity_tied = velocity_tied * u.km / u.s
    return dataclasses.replace(
        a,
        coordinates_scene=na.DopplerPositionalVectorArray.from_velocity(
            velocity=velocity_tied,
            wavelength_rest=na.ScalarArray([63.0, 58.4] * u.nm, axes="ion"),
            position=a.coordinates_scene.position,
        ),
        axis_ion="ion",
        axis_line="line",
        wavelength_line=na.ScalarArray([63.0, 58.4, 61.0] * u.nm, axes="line"),
        ratio_line=na.ScalarArray(
            ndarray=np.array([[1, 0, 0], [0, 1, 0.5]]),
            axes=("ion", "line"),
        ),
    )


def _ratio_tied(ratio: list[list[float]]) -> na.ScalarArray:
    """Ratios of the lines of the ions of :data:`instrument_tied`, given as rows."""
    return na.ScalarArray(np.array(ratio), axes=("ion", "line"))


def _flux_lines(a: ctis.instruments.AbstractLinearInstrument) -> np.ndarray:
    """The sum of the weights of each spectral line of `a`, every element of them."""
    array, _, _ = a.weights
    num = array.shape["line"]
    flux = np.zeros(num)
    for line in range(num):
        for _, _, values in np.ravel(array[dict(line=line)].ndarray):
            flux[line] += np.sum(na.value(values))
    return flux


def _blend_expected(flux: np.ndarray) -> np.ndarray:
    r"""
    The weight of each line of the tied instruments in the backprojection of
    its ion, :math:`r_l \Phi_l / \sum_m r_m \Phi_m`, from the sum of the
    weights of each line, :math:`\Phi_l`, the first line the only one of the
    first ion, and the other two those of the second.
    """
    weight = np.array([1, 1, 0.5]) * flux
    total = np.array([weight[0], weight[1] + weight[2], weight[1] + weight[2]])
    return weight / total


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[instrument_tied, _instrument_optika_tied()],
    ids=["ideal", "optika"],
)
def test_lines_one_each(a: ctis.instruments.AbstractLinearInstrument) -> None:
    """
    Ions which each emit one line, at their rest wavelength and with a
    ratio of one, are imaged and backprojected as ions which are told
    nothing of lines are, on the matrices and on the methods.
    """
    rest = a.coordinates_scene.wavelength_rest
    num = rest.shape["ion"]
    kwargs = dict()
    if isinstance(a, ctis.instruments.IdealInstrument):
        kwargs = dict(quantum_yield=3 * u.electron / u.photon)

    one = dataclasses.replace(
        a,
        wavelength_line=na.ScalarArray(rest.ndarray, axes="line"),
        ratio_line=na.ScalarArray(np.eye(num), axes=("ion", "line")),
        **kwargs,
    )
    told_nothing = dataclasses.replace(
        one,
        coordinates_scene=a.coordinates_scene.spectral_positional,
        axis_line=None,
        wavelength_line=None,
        ratio_line=None,
    )

    assert one._operators() is not None
    assert told_nothing._operators() is not None

    scene = _scene(one).outputs
    image = told_nothing.image(scene, noise=False).outputs

    _assert_close(one.image(scene, noise=False).outputs, image)
    _assert_close(
        one.backproject(image).outputs, told_nothing.backproject(image).outputs
    )


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[instrument_tied, _instrument_optika_tied()],
    ids=["ideal", "optika"],
)
def test_matrices_lines(a: ctis.instruments.AbstractLinearInstrument) -> None:
    """
    An instrument whose ions emit spectral lines of their own cannot be
    expressed as matrices for other codes, whose columns are the voxels of
    the ions, and says so before it assembles anything, even if each ion
    emits one line.
    """
    rest = a.coordinates_scene.wavelength_rest
    one = dataclasses.replace(
        a,
        wavelength_line=na.ScalarArray(rest.ndarray, axes="line"),
        ratio_line=na.ScalarArray(
            ndarray=0.5 * np.eye(rest.shape["ion"]),
            axes=("ion", "line"),
        ),
    )
    # copies, which have assembled nothing
    for b in (dataclasses.replace(a), one):
        with pytest.raises(ValueError, match="emit spectral lines of their own"):
            b.matrices()
        assert b._operators_kept is None


def test_image_lines() -> None:
    """
    The image of a scene whose ions emit lines of their own is the sum of
    the images of the lines: the photons of the scene of each ion times the
    ratio of each of its lines, as an instrument whose ions are those lines
    gives them.
    The matrices give the image which the methods of the instrument give,
    and the variances of the lines add.
    """
    a = instrument_tied

    assert a._shape_line == dict(line=3)
    assert a._operators() is not None

    scene = _scene_frames(a, shape_frames=dict()).outputs

    matrices = a._image_matrices(scene, noise=False, uncertainty=True).outputs
    weights = a._image_weights(scene, integrate=True, noise=False, uncertainty=True)
    weights = weights.outputs

    _assert_close(matrices.nominal, weights.nominal)
    _assert_close(np.square(matrices.width), np.square(weights.width))

    lines, scene_lines = _as_ions(a, scene)
    expected = lines.image(scene_lines, noise=False, uncertainty=True).outputs

    _assert_close(weights.nominal, expected.nominal)
    _assert_close(np.square(weights.width), np.square(expected.width))

    # an image which is not integrated has a voxel for each ion, whose
    # variance adds those of its lines, before the read noise of the sum
    result = a.image(scene, integrate=False, noise=False, uncertainty=True).outputs
    assert result.nominal.shape["ion"] == 2
    assert "line" not in result.nominal.shape
    _assert_close(result.nominal.sum(("ion", "wavelength")), weights.nominal)

    variance = np.square(result.width).sum(("ion", "wavelength"))
    _assert_close(variance + np.square(a.read_noise), np.square(weights.width))


def _as_ions(
    a: ctis.instruments.IdealInstrument,
    scene: na.AbstractScalar,
) -> tuple[ctis.instruments.IdealInstrument, na.AbstractScalar]:
    """
    The instrument whose ions are the lines of those of `a`, each one line,
    and the scene of each of those lines: the photons of the scene of its
    ion times its ratio, as the radiance of its own voxels.

    Parameters
    ----------
    a
        The instrument whose ions emit lines of their own.
    scene
        A scene of the ions of `a`.
    """
    lines = dataclasses.replace(
        a,
        coordinates_scene=a._coordinates_lines,
        coordinates_sensor=a._coordinates_sensor_lines,
        axis_ion="line",
        axis_line=None,
        wavelength_line=None,
        ratio_line=None,
    )
    photons = scene * a._volume_scene / a._energy_per_photon
    photons = a._per_line(photons) * a._ratio_lines
    scene_lines = photons * lines._energy_per_photon / lines._volume_scene

    return lines, scene_lines


def test_lines_none() -> None:
    """
    Ions which are told nothing of lines are each one line, at the
    wavelengths of the scene, with a ratio of one, and an array along the
    ions is the same along the lines.
    """
    a = instrument_ions
    x = na.ScalarArray(np.arange(2.0), axes="ion")

    assert a._lines is None
    assert a._shape_line == a._shape_ion == dict(ion=2)
    assert a._ratio_lines == 1
    assert a._coordinates_lines is a.coordinates_scene
    assert a._per_line(x) is x
    assert a._per_ion(x, weights=1) is x


def test_snr_lines() -> None:
    """
    The signal-to-noise ratio of each pixel of each ion adds those of its
    lines in quadrature, as an instrument whose ions are those lines gives
    them.
    """
    a = instrument_tied
    scene = _scene_frames(a, shape_frames=dict()).outputs

    result = a.snr(scene)

    assert result.shape["ion"] == 2
    assert "line" not in result.shape

    lines, scene_lines = _as_ions(a, scene)
    squared = np.square(lines.snr(scene_lines))
    expected = np.sqrt(
        na.stack(
            arrays=[
                squared[dict(line=0)],
                squared[dict(line=1)] + squared[dict(line=2)],
            ],
            axis="ion",
        )
    )

    _assert_close(result, expected)


def test_backproject_lines() -> None:
    """
    The backprojection of the image of an ion blends those of its lines,
    each weighted by its share of the photons of the ion which reach the
    sensors, on the matrices as on the methods of the instrument.
    """
    a = instrument_tied
    operators = a._operators()

    blend = _blend_expected(_flux_lines(a))

    assert np.allclose(operators.blend, blend, rtol=1e-12)
    assert np.allclose(a._blend.ndarray, blend, rtol=1e-12)

    image = a.image(_scene_frames(a, shape_frames=dict()), noise=False).outputs

    result = a._backproject_matrices(image).outputs
    expected = a._backproject_weights(image, integrate=True).outputs

    assert result.shape["ion"] == 2
    assert "line" not in result.shape
    _assert_close(result, expected)

    # the image of each wavelength of each ion is backprojected too
    image = a.image(_scene(a), integrate=False, noise=False)
    result = a.backproject(image, integrate=False).outputs
    assert result.shape["ion"] == 2
    assert "line" not in result.shape


def test_optika_image_lines() -> None:
    """
    On an instrument on a linear system of :mod:`optika`, the image of each
    wavelength of each ion is the sum of those of its lines, with their
    variances added, and is backprojected to each ion, and a backprojection
    asked for in units of energy is that in photons times the energy which
    the lines of an ion emit for each of its photons.
    """
    a = _instrument_optika_tied()
    scene = _scene_frames(a, shape_frames=dict())

    integrated = a.image(scene, noise=False).outputs
    result = a.image(scene, integrate=False, noise=False, uncertainty=True).outputs

    assert result.nominal.shape["ion"] == 2
    assert "line" not in result.nominal.shape
    assert np.all(result.width >= 0)
    _assert_close(result.nominal.sum(("ion", "wavelength")), integrated)

    nominal = a.image(scene, integrate=False, noise=False).outputs
    _assert_close(nominal, result.nominal)

    backprojected = a.backproject(result.nominal, integrate=False).outputs
    assert backprojected.shape["ion"] == 2
    assert "line" not in backprojected.shape

    photons = a.backproject(integrated).outputs
    unit_photons = na.unit_normalized(photons)
    unit_energy = unit_photons * u.erg / u.photon

    _assert_close(a.backproject(integrated, unit=unit_photons).outputs, photons)
    _assert_close(
        a.backproject(integrated, unit=unit_energy).outputs,
        (photons * a._energy_per_photon).to(unit_energy),
    )


@pytest.mark.parametrize("num_wavelength", [3, 1])
def test_optika_operators_lines(num_wavelength: int) -> None:
    """
    The operators of a scene whose ions emit lines of their own give the
    images and the backprojections of the methods of the instrument, with a
    variance-to-mean ratio of the sensor for each line, and blend the
    backprojections of the lines of an ion as the methods do.
    They blur each line with its own kernel, and spread the images back
    with the transpose of that of each line before the lines of an ion are
    blended: to within rounding for lines of one velocity, and to within
    what one blur for a line misplaces for lines of several.
    """
    a = _instrument_optika_tied(num_wavelength=num_wavelength)
    operators = a._operators()

    assert operators is not None
    assert operators.shape_line == dict(line=3)
    assert operators.shape_scene["ion"] == 2
    assert operators.vmr.shape[~0] == 3
    assert operators.kernel.shape[~2] == 3
    assert np.ptp(operators.kernel, axis=~2).max() > 0

    rtol = 1e-10 if num_wavelength == 1 else 1e-6
    assert np.allclose(a._blend.ndarray, operators.blend, rtol=1e-12)
    assert np.allclose(operators.blend, _blend_expected(_flux_lines(a)), rtol=1e-12)

    # the lines of the second ion do not reach the sensors alike, so their
    # weights are not the shares of their ratios
    assert not np.allclose(operators.blend[1:], [2 / 3, 1 / 3], rtol=1e-3)

    shape_scene = operators.shape_scene
    shape_images = operators.shape_images
    shape_voxels = operators.shape_channel | shape_scene

    rng = np.random.default_rng(0)
    scene = rng.uniform(1, 2, size=tuple(shape_scene.values()))

    expected = a.image(
        scene=na.ScalarArray(scene << operators.unit_scene, axes=tuple(shape_scene)),
        noise=False,
        uncertainty=True,
    ).outputs
    nominal = expected.nominal.ndarray_aligned(tuple(shape_images))
    nominal = nominal.to_value(operators.unit_images)
    variance_expected = np.square(expected.width)
    variance_expected = variance_expected.ndarray_aligned(tuple(shape_images))
    variance_expected = variance_expected.to_value(operators.unit_images**2)

    images, variance = operators.image(scene[..., np.newaxis])
    images = images[..., 0]
    variance = variance[..., 0]

    assert images.sum() > 0
    assert np.allclose(images, nominal, rtol=rtol, atol=rtol * nominal.max())

    lit = nominal > 1e-3 * nominal.max()
    error = np.abs(variance[lit] / variance_expected[lit] - 1)

    assert error.max() < a._tolerance_vmr

    expected = a.backproject(
        image=na.ScalarArray(images << operators.unit_images, axes=tuple(shape_images)),
    ).outputs
    expected = expected.ndarray_aligned(tuple(shape_voxels))
    expected = expected.to_value(operators.unit_scene)

    result = operators.backproject(images[..., np.newaxis])
    result = (result * operators.scale_backproject_scene)[..., 0]

    assert result.sum() > 0
    assert np.allclose(result, expected, rtol=rtol, atol=rtol * expected.max())


@pytest.mark.parametrize(
    argnames="kwargs,error,match",
    argvalues=[
        (dict(wavelength_line=None), ValueError, "are given by `axis_line`"),
        (dict(axis_ion=None), ValueError, "`axis_ion` is not given"),
        (
            dict(
                coordinates_scene=instrument_tied.coordinates_scene.spectral_positional
            ),
            TypeError,
            "should be a grid of velocities",
        ),
        (
            dict(wavelength_line=[171.0, 171.3, 171.6] * u.AA),
            TypeError,
            "`wavelength_line` should be a named array",
        ),
        (
            dict(wavelength_line=na.ScalarArray([1, 2, 3] * u.s, axes="line")),
            TypeError,
            "in units of length",
        ),
        (
            dict(ratio_line=instrument_tied.ratio_line * u.cm),
            TypeError,
            "should be dimensionless",
        ),
        (
            dict(
                wavelength_line=na.ScalarArray(
                    ndarray=[[171.0, 171.3, 171.6]] * u.AA,
                    axes=("other", "line"),
                )
            ),
            ValueError,
            "`wavelength_line` should have the axes",
        ),
        (
            dict(ratio_line=na.ScalarArray(np.eye(3), axes=("ion", "line"))),
            ValueError,
            "should have 2 elements along 'ion'",
        ),
        (
            dict(ratio_line=-instrument_tied.ratio_line),
            ValueError,
            "nowhere negative",
        ),
        (
            dict(ratio_line=instrument_tied.ratio_line * np.nan),
            ValueError,
            "nowhere negative",
        ),
        (
            dict(ratio_line=_ratio_tied([[1, 1, 0], [0, 1, 0.5]])),
            ValueError,
            "line 1 of `ratio_line` has 2 such ions",
        ),
        (
            dict(ratio_line=_ratio_tied([[1, 0, 0], [0, 1, 0]])),
            ValueError,
            "line 2 of `ratio_line` has 0 such ions",
        ),
        (
            dict(ratio_line=_ratio_tied([[1, 1, 0.5], [0, 0, 0]])),
            ValueError,
            "ion 1 has no ratio",
        ),
    ],
)
def test_lines_invalid(kwargs: dict, error: type, match: str) -> None:
    """
    Lines which cannot be imaged are refused, by every method which treats
    them, with an error which says why.
    """
    a = dataclasses.replace(instrument_tied, **kwargs)

    with pytest.raises(error, match=match):
        a._lines
    with pytest.raises(error, match=match):
        a._operators()


names_ion = na.ScalarArray(np.array(["O 5", "Mg 10"]), axes="ion")
"""A name for each of the two ions of the instruments of these tests."""


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        instrument_ions,
        _instrument_optika_ions(),
        instrument_tied,
        _instrument_optika_tied(),
    ],
    ids=["ideal, ions", "optika, ions", "ideal, lines", "optika, lines"],
)
def test_ion(a: ctis.instruments.AbstractLinearInstrument) -> None:
    """
    The names of the ions are kept by the instrument, which computes the
    same with them as without, and an ion is found by its name.
    """
    assert a.ion is None

    named = dataclasses.replace(a, ion=names_ion)

    assert named.ion is names_ion

    scene = _scene(a)
    image = a.image(scene, noise=False).outputs
    backprojected = a.backproject(image).outputs

    assert np.all(named.image(scene, noise=False).outputs == image)
    assert np.all(named.backproject(image).outputs == backprojected)
    assert named._operators() is not None

    index = np.argmax(named.ion == "Mg 10", axis=named.axis_ion)

    assert index["ion"].ndarray == 1
    assert backprojected[index].shape == {
        ax: num for ax, num in backprojected.shape.items() if ax != "ion"
    }


@pytest.mark.parametrize(
    argnames="a,ion,error,match",
    argvalues=[
        (
            instrument_ideal,
            na.ScalarArray(np.array(["O 5"]), axes="ion"),
            ValueError,
            "`axis_ion` is not given",
        ),
        (
            instrument_ions,
            ["O 5", "Mg 10"],
            TypeError,
            "`ion` should be a named array",
        ),
        (
            instrument_ions,
            na.ScalarArray(np.array(["O 5", "Mg 10"]), axes="line"),
            ValueError,
            "`ion` should have the one axis 'ion', with 2 elements",
        ),
        (
            instrument_ions,
            na.ScalarArray(np.array(["O 5", "Mg 10", "He 1"]), axes="ion"),
            ValueError,
            "`ion` should have the one axis 'ion', with 2 elements",
        ),
        (
            instrument_ions,
            na.ScalarArray(np.array(["O 5", "O 5"]), axes="ion"),
            ValueError,
            "gives 'O 5' to more than one",
        ),
        (
            _instrument_optika_tied(),
            na.ScalarArray(np.array(["O 5", "O 5"]), axes="ion"),
            ValueError,
            "gives 'O 5' to more than one",
        ),
        (
            instrument_ions,
            na.ScalarArray([629.7, 629.7] * u.AA, axes="ion"),
            ValueError,
            "gives 629.7 to more than one",
        ),
    ],
    ids=[
        "no axis of ions",
        "not a named array",
        "another axis",
        "another length",
        "a name twice",
        "a name twice, optika",
        "a quantity twice",
    ],
)
def test_ion_invalid(
    a: ctis.instruments.AbstractLinearInstrument,
    ion: Any,
    error: type,
    match: str,
) -> None:
    """
    Names which do not name each ion of the scene once are refused, with an
    error which says why, whichever method of the instrument is called.
    """
    scene = _scene(a)
    image = a.image(scene, noise=False)

    a = dataclasses.replace(a, ion=ion)

    with pytest.raises(error, match=match):
        a.image(scene, noise=False)
    with pytest.raises(error, match=match):
        a.backproject(image.outputs)
    with pytest.raises(error, match=match):
        a._operators()


def test_matrices_ion(tmp_path: pathlib.Path) -> None:
    """
    The names of the ions are exported with the matrices, saved with them,
    and read back as the named array they were, and an instrument which
    names no ion saves a file without them.
    """
    path = tmp_path / "instrument.h5"

    result = dataclasses.replace(instrument_ions, ion=names_ion).matrices()

    assert result.ion is names_ion

    result.save(path)

    with h5py.File(path, "r") as file:
        dataset = file["coordinates/ion"]
        assert h5py.check_string_dtype(dataset.dtype) is not None
        assert list(dataset.attrs["axes"]) == list(result.shape_line)

    loaded = ctis.instruments.InstrumentMatrices.load(path)

    assert isinstance(loaded.ion, na.ScalarArray)
    assert loaded.ion.axes == ("ion",)
    assert np.all(loaded.ion == names_ion)

    result = instrument_ions.matrices()

    assert result.ion is None

    result.save(path)

    with h5py.File(path, "r") as file:
        assert "coordinates/ion" not in file

    assert ctis.instruments.InstrumentMatrices.load(path).ion is None


@pytest.mark.parametrize(
    argnames="ion",
    argvalues=[
        na.ScalarArray([629.7, 609.8] * u.AA, axes="ion"),
        na.ScalarArray(np.array([8, 12]), axes="ion"),
    ],
    ids=["quantities", "numbers"],
)
def test_ion_numbers(tmp_path: pathlib.Path, ion: na.ScalarArray) -> None:
    """
    Names which are numbers, with a unit or without, as those of the
    channels can be, are taken as strings are: an ion is found by its name,
    and the names are saved with the matrices and read back.
    """
    a = dataclasses.replace(instrument_ions, ion=ion)

    scene = _scene(a)
    image = instrument_ions.image(scene, noise=False).outputs

    assert np.all(a.image(scene, noise=False).outputs == image)

    index = np.argmax(a.ion == ion[dict(ion=1)], axis="ion")

    assert index["ion"].ndarray == 1

    path = tmp_path / "instrument.h5"
    a.matrices().save(path)
    loaded = ctis.instruments.InstrumentMatrices.load(path)

    assert np.all(loaded.ion == ion)


def test_ion_assigned() -> None:
    """
    Names assigned to an instrument which has assembled its matrices keep
    the matrices, and are checked all the same: wrong names are refused
    whenever the matrices are asked for, in either precision, without
    releasing those which are kept.
    """
    a = dataclasses.replace(instrument_ions)
    operators = a._operators()

    a.ion = names_ion

    assert a._operators() is operators
    assert a.matrices().ion is names_ion

    a.ion = na.ScalarArray(np.array(["O 5", "O 5"]), axes="ion")

    for dtype in (np.float64, np.float32):
        with pytest.raises(ValueError, match="gives 'O 5' to more than one"):
            a._operators(dtype)
        with pytest.raises(ValueError, match="gives 'O 5' to more than one"):
            a.matrices(dtype=dtype)

    a.ion = names_ion

    assert a._operators() is operators
