import sys
import pathlib
import subprocess
import dataclasses
import warnings
import numpy as np
import pytest
import astropy.units as u
import named_arrays as na
import ctis
from ctis.instruments._instruments_test import (
    _instrument_optika,
    _instrument_optika_tied,
    _scene_frames,
    instrument_tied,
)
from .._inverters_test import AbstractTestAbstractInverter

torch = pytest.importorskip("torch")

from . import _network, _training  # noqa: E402

devices = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(),
            reason="needs a CUDA device",
        ),
    ),
]

wavelength_rest = 171 * u.AA


def _instrument(num_channel: int) -> ctis.instruments.IdealInstrument:
    """
    A small ideal instrument, which a network is quick to train for.

    Parameters
    ----------
    num_channel
        The number of channels, whose dispersion angles are evenly spaced.
    """
    velocity = na.linspace(-200, 200, axis="wavelength", num=9) * u.km / u.s
    position_scene = na.Cartesian2dVectorLinearSpace(
        start=-5 * u.arcsec,
        stop=5 * u.arcsec,
        axis=na.Cartesian2dVectorArray("scene_x", "scene_y"),
        num=17,
    )
    position_sensor = na.Cartesian2dVectorArray(
        x=na.arange(0, 32 + 1, axis="sensor_x") * u.pix,
        y=na.arange(0, 32 + 1, axis="sensor_y") * u.pix,
    )
    angle = na.linspace(0, 360, num=num_channel, axis="channel", endpoint=False)
    angle = angle * u.deg
    return ctis.instruments.IdealInstrument(
        area_effective=1 * u.cm**2,
        timedelta_exposure=20 * u.s,
        plate_scale=0.625 * u.arcsec / u.pix,
        dispersion=0.03 * u.AA / u.pix,
        angle=angle,
        wavelength_ref=wavelength_rest,
        position_ref=na.Cartesian2dVectorArray(16, 16) * u.pix,
        coordinates_scene=na.DopplerPositionalVectorArray.from_velocity(
            velocity=velocity,
            wavelength_rest=wavelength_rest,
            position=position_scene,
        ),
        coordinates_sensor=na.DopplerPositionalVectorArray.from_velocity(
            velocity=velocity,
            wavelength_rest=wavelength_rest,
            position=position_sensor,
        ),
        channel=angle,
        axis_channel="channel",
        axis_wavelength="wavelength",
        axis_scene_xy=("scene_x", "scene_y"),
        axis_sensor_xy=("sensor_x", "sensor_y"),
    )


instrument = _instrument(num_channel=4)

scene = ctis.scenes.gaussians(instrument.coordinates_scene)
scene = scene + scene.max() / 100

# the same scene, brighter or dimmer in each frame
factor = na.random.uniform(0.5, 2, shape_random=dict(sample=10), seed=0)
scenes = dataclasses.replace(scene, outputs=scene.outputs * factor)

# the images of the frames of training have no noise, which is drawn anew in
# every epoch, and those of validation keep the noise they are given with
images_training = instrument.image(scenes, noise=False)

factor_validation = na.random.uniform(0.5, 2, shape_random=dict(sample=3), seed=1)
scenes_validation = dataclasses.replace(
    scene,
    outputs=scene.outputs * factor_validation,
)
images_validation = instrument.image(scenes_validation)

kwargs_frames = dict(
    instrument=instrument,
    scenes=scenes,
    images=images_training,
    scenes_validation=scenes_validation,
    images_validation=images_validation,
)

kwargs_train = dict(
    num_epoch=4,
    size_batch=4,
    window=5,
    num_filter=4,
    num_layer=3,
    seed=1,
)

inverter = ctis.inverters.NeuralNetworkInverter.train(
    **kwargs_frames,
    **kwargs_train,
)

images = instrument.image(scene)

# the same scene in three frames, along an axis other than that of training
images_frames = instrument.image(
    dataclasses.replace(
        scene,
        outputs=scene.outputs * na.ScalarArray(np.array([0.5, 1, 2]), "time"),
    )
)


def _values(
    result: ctis.inverters.AbstractInversionResult,
) -> np.ndarray:
    """
    The values of the solution of an inversion, in the unit of the inverter,
    with the axes of the scene in a fixed order after any others.

    Parameters
    ----------
    result
        The result of an inversion.
    """
    instrument = result.inverter.instrument
    axis = (*instrument.axis_scene_xy, instrument.axis_wavelength)
    outputs = result.solution.outputs
    axis = tuple(ax for ax in outputs.axes if ax not in axis) + axis
    return outputs.ndarray_aligned(axis).to_value(result.inverter.unit)


@pytest.mark.parametrize("a", [inverter])
class TestNeuralNetworkInverter(
    AbstractTestAbstractInverter,
):
    @pytest.mark.parametrize("images", [images, images_frames])
    def test__call__(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        images: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
    ):
        result = super().test__call__(a, images)

        assert isinstance(result, ctis.inverters.InversionResult)
        assert result.success
        assert result.message == ""
        assert result.solution.outputs.unit.is_equivalent(scene.outputs.unit)
        assert np.all(result.solution.outputs >= 0)

        shape = na.shape(result.solution.outputs)
        shape_scene = na.shape(scene.outputs)
        shape_frames = {
            ax: n
            for ax, n in na.shape(images.outputs).items()
            if ax not in instrument._axis_channel
            and ax not in instrument.axis_sensor_xy
        }
        assert shape == shape_frames | shape_scene

    def test_train(self, a: ctis.inverters.NeuralNetworkInverter):
        assert a.unit == scene.outputs.unit
        assert a.size_batch == kwargs_train["size_batch"]

        num_epoch = kwargs_train["num_epoch"]
        for loss in (a.loss_training, a.loss_validation):
            assert loss.shape == {a.axis_epoch: num_epoch}
            assert np.all(np.isfinite(loss))
            assert np.all(loss > 0)

        # the network learns something about these scenes
        loss = a.loss_validation
        assert loss[{a.axis_epoch: -1}] < loss[{a.axis_epoch: 0}]

        assert isinstance(a.network, _network.WindowNetwork)
        assert a.network.window == kwargs_train["window"]
        assert len(a.network.dilations) == kwargs_train["num_layer"]
        assert a.network.num_filter == kwargs_train["num_filter"]

        metadata = a.metadata
        assert metadata["torch"] == torch.__version__
        assert metadata["num_frame_training"] == "10"
        assert metadata["num_frame_validation"] == "3"
        assert metadata["seed"] == str(kwargs_train["seed"])
        assert all(isinstance(v, str) for v in metadata.values())

    def test_frames(self, a: ctis.inverters.NeuralNetworkInverter):
        """
        Each frame is reconstructed as it would be alone.
        """
        result = _values(a(images_frames))
        for i in range(images_frames.outputs.shape["time"]):
            expected = _values(a(images_frames[dict(time=i)]))
            atol = 1e-5 * expected.max()
            assert np.allclose(result[i], expected, rtol=1e-5, atol=atol)

    def test_scale(self, a: ctis.inverters.NeuralNetworkInverter):
        """
        Images which are brighter by some factor give a scene which is
        brighter by the same factor.
        """
        result = _values(a(2 * images))
        expected = 2 * _values(a(images))
        assert np.allclose(result, expected, rtol=1e-5, atol=1e-5 * expected.max())

    def test_save_load(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        path = tmp_path / "network.pt"
        a = dataclasses.replace(a, metadata=a.metadata | dict(scenes="gaussians"))
        a.save(path)

        b = ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

        assert b.instrument is instrument
        assert b.unit == a.unit
        assert b.metadata == a.metadata
        assert all(type(v) is str for v in b.metadata.values())
        assert b.size_batch == a.size_batch
        assert np.all(b.loss_training == a.loss_training)
        assert np.all(b.loss_validation == a.loss_validation)
        assert np.array_equal(_values(b(images)), _values(a(images)))

    def test_save_load_losses(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        """
        An inverter without a record of its training can be saved and loaded.
        """
        path = tmp_path / "network.pt"
        a = dataclasses.replace(a, loss_training=None, loss_validation=None)
        a.save(path)

        b = ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

        assert b.loss_training is None
        assert b.loss_validation is None

    def test_save_metadata(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        """
        Metadata which is not made of strings is refused, since it could not
        be loaded without running code from the file.
        """
        a = dataclasses.replace(a, metadata=a.metadata | dict(seed=1))
        with pytest.raises(TypeError, match="must be strings"):
            a.save(tmp_path / "network.pt")

    def test_save_network(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        """
        Only a network of this package can be saved.
        """
        a = dataclasses.replace(a, network=torch.nn.Identity())
        with pytest.raises(TypeError, match="only a network of this package"):
            a.save(tmp_path / "network.pt")

    def test_load_instrument(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        """
        A network cannot be loaded for an instrument with another number of
        channels.
        """
        path = tmp_path / "network.pt"
        a.save(path)
        with pytest.raises(ValueError, match="the network takes 4 cubes"):
            ctis.inverters.NeuralNetworkInverter.load(path, instrument=_instrument(3))

    def test_load_version(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        """
        A file in another version of the format is refused.
        """
        path = tmp_path / "network.pt"
        a.save(path)
        saved = torch.load(path, weights_only=True)
        saved["version_format"] = 3
        torch.save(saved, path)
        with pytest.raises(ValueError, match="version 3 of the format"):
            ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

    def test_load_architecture(
        self,
        a: ctis.inverters.NeuralNetworkInverter,
        tmp_path: pathlib.Path,
    ):
        """
        A file which holds a kind of network that this version does not know
        is refused.
        """
        path = tmp_path / "network.pt"
        a.save(path)
        saved = torch.load(path, weights_only=True)
        saved["architecture"] = "transformer"
        torch.save(saved, path)
        with pytest.raises(ValueError, match="of the kind 'transformer'"):
            ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

    def test_call_position(self, a: ctis.inverters.NeuralNetworkInverter):
        """
        Images on another grid of the sensor are refused.
        """
        position = images.inputs.position + 1 * u.pix
        images_shifted = dataclasses.replace(
            images,
            inputs=dataclasses.replace(images.inputs, position=position),
        )
        with pytest.raises(ValueError, match="are not equal"):
            a(images_shifted)

    def test_call_dark(self, a: ctis.inverters.NeuralNetworkInverter):
        """
        A frame whose backprojection has no positive mean cannot be scaled
        for the network.
        """
        with pytest.raises(ValueError, match="positive mean"):
            a(0 * images)


@pytest.mark.parametrize("size_chunk", [1, 2])
def test_backprojections_chunks(size_chunk: int):
    """
    Images backprojected a few at a time along their first axis of frames
    give the same cubes, in the same order, as all at once.
    """
    a = ctis.inverters.NeuralNetworkInverter
    factor_time = na.ScalarArray(np.array([0.5, 1, 2]), "time")
    factor_sample = na.ScalarArray(np.array([1, 3]), "sample")
    images_2d = instrument.image(
        dataclasses.replace(
            scene,
            outputs=scene.outputs * factor_time * factor_sample,
        )
    )
    unit = scene.outputs.unit

    axes, x, scale = a._backprojections(instrument, images_2d, unit, size_chunk)
    axes_all, x_all, scale_all = a._backprojections(instrument, images_2d, unit, 100)

    assert axes.batch == dict(time=3, sample=2)
    assert axes == axes_all
    assert np.array_equal(x, x_all)
    assert np.array_equal(scale, scale_all)

    # the flattened batch is in the order of the axes of the batch
    for i, j in np.ndindex(3, 2):
        frame = images_2d[dict(time=i, sample=j)]
        _, x_frame, _ = a._backprojections(instrument, frame, unit, 100)
        assert np.array_equal(x[2 * i + j], x_frame[0])


@pytest.mark.parametrize(
    argnames="window,num_layer",
    argvalues=[
        (1, 1),
        (3, 1),
        (5, 3),
        (9, 3),
        (27, 3),
        (11, 9),
        (19, 9),
        (27, 9),
        (37, 9),
        (45, 9),
        (37, 19),
    ],
)
def test_dilations(window: int, num_layer: int) -> None:
    """
    The dilations of the layers add up to the reach of the window, and no
    layer reaches further than the layers before it see.
    """
    result = _network.dilations(window, num_layer)

    assert len(result) == num_layer
    assert 1 + 2 * sum(result) == window

    seen = 1
    for dilation in result:
        assert 0 <= dilation <= seen
        seen += 2 * dilation

    # the reach is shared evenly, as far as the first layers allow
    assert list(result) == sorted(result)


@pytest.mark.parametrize(
    argnames="window,num_layer,match",
    argvalues=[
        (29, 3, "too wide for 3 layers, which see 27 pixels"),
        (4, 3, "`window` must be odd"),
        (0, 3, "`window` must be odd"),
        (5, 2, "`num_layer` must be odd"),
        (5, 0, "`num_layer` must be odd"),
    ],
)
def test_dilations_invalid(window: int, num_layer: int, match: str) -> None:
    """
    A window which the layers cannot make, or which has no middle, is
    refused.
    """
    with pytest.raises(ValueError, match=match):
        _network.dilations(window, num_layer)


@pytest.mark.parametrize(
    argnames="window,num_layer",
    argvalues=[(1, 1), (5, 3), (9, 3), (11, 5), (15, 5)],
)
def test_window_network(window: int, num_layer: int) -> None:
    """
    Each pixel of the output of the network depends on every pixel of a
    window of the given width around it, and on no other.
    """
    num_input, num_output, num_wavelength = 3, 2, 4
    a = _network.WindowNetwork(
        num_input=num_input,
        num_output=num_output,
        num_wavelength=num_wavelength,
        dilations=_network.dilations(window, num_layer),
        num_filter=5,
    )

    assert a.window == window
    assert a.config == _network.WindowNetwork(**a.config).config

    # the blocks start as the identity, which hides how far they reach
    for parameter in a.parameters():
        torch.nn.init.uniform_(parameter, 0.01, 0.02)

    size = window + 6
    middle = size // 2
    x = torch.rand(2, num_input, size, size + 1, num_wavelength, requires_grad=True)
    y = a(x)

    assert y.shape == (2, num_output, size, size + 1, num_wavelength)
    assert torch.all(y > 0)

    y[1, :, middle, middle].sum().backward()
    used = (x.grad.abs().sum(dim=(1, 4)) > 0).numpy()

    half = window // 2
    expected = np.zeros((size, size + 1), dtype=bool)
    expected[middle - half : middle + half + 1, middle - half : middle + half + 1] = (
        True
    )

    assert not used[0].any()
    assert np.array_equal(used[1], expected)


def test_window_network_invalid() -> None:
    """
    The network needs a dilation for its first layer and two for each
    block, and only takes cubes of the size it was built for.
    """
    kwargs = dict(num_input=3, num_output=1, num_wavelength=4, num_filter=2)

    with pytest.raises(ValueError, match="two for each block"):
        _network.WindowNetwork(dilations=(1, 1), **kwargs)

    a = _network.WindowNetwork(dilations=(1, 1, 1), **kwargs)
    for shape in [(1, 2, 8, 8, 4), (1, 3, 8, 8, 5)]:
        with pytest.raises(ValueError, match="the network takes 3 cubes of 4"):
            a(torch.zeros(shape))


def _images_plain(
    a: ctis.instruments.AbstractInstrument,
    images: na.AbstractScalar,
    shape_frames: dict[str, int],
) -> "torch.Tensor":
    """
    The values of images as the tensor which the training gives to the
    backprojection: the frames first, and then the axes of the images.

    Parameters
    ----------
    a
        The instrument which the images are of.
    images
        The images.
    shape_frames
        The axes of the frames of the images and their lengths.
    """
    operators = a._operators(None)
    values = ctis.inverters.NeuralNetworkInverter._cubes(
        a=images,
        batch=shape_frames,
        cubes=dict(),
        cube=operators.shape_images,
        unit=operators.unit_images,
    )
    return torch.from_numpy(values[:, 0])


def _instrument_where() -> ctis.instruments.IdealInstrument:
    """An instrument which does not model a part of its sensor."""
    where = np.ones((32, 32), dtype=bool)
    where[:9] = False
    return dataclasses.replace(
        _instrument(num_channel=3),
        where_sensor=na.ScalarArray(where, axes=("sensor_x", "sensor_y")),
    )


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        instrument,
        _instrument_where(),
        _instrument_optika(ions=[0, 60] * u.nm),
        instrument_tied,
        _instrument_optika_tied(),
    ],
    ids=[
        "ideal",
        "some pixels left out",
        "two ions",
        "ions which emit lines",
        "ions which emit lines, on optika",
    ],
)
def test_backprojector(a: ctis.instruments.AbstractInstrument, device: str) -> None:
    """
    The backprojection of the training, from the sparse matrices of the
    instrument, gives the cubes which the backprojection of the instrument
    itself gives the trained inverter, on the host and on a device.
    """
    cls = ctis.inverters.NeuralNetworkInverter
    shape_frames = dict(sample=3)

    scenes_a = _scene_frames(a, shape_frames=shape_frames)
    images_a = a.image(scenes_a, noise=False)
    unit = na.unit(scenes_a.outputs)

    axes, expected, scale_expected = cls._backprojections(a, images_a, unit, 100)

    backprojector = _training.Backprojector(
        instrument=a,
        unit=unit,
        axes_input=tuple(axes.input),
        axes_cube=tuple(axes.cube),
        device=device,
    )
    values = _images_plain(a, images_a.outputs, shape_frames).to(device)
    result, scale = backprojector(values)
    result = result.cpu().numpy()
    scale = scale.cpu().numpy()

    assert result.shape == expected.shape
    assert expected.max() > 0
    assert np.allclose(result, expected, rtol=1e-5, atol=1e-5 * expected.max())
    assert np.allclose(scale, scale_expected, rtol=1e-5, atol=0)

    with pytest.raises(ValueError, match="positive mean"):
        backprojector(0 * values)


@dataclasses.dataclass
class _IdealInstrumentOther(ctis.instruments.IdealInstrument):
    """An instrument which replaces its backprojection, and so has no matrices."""

    def backproject(
        self,
        image: na.AbstractScalar | na.AbstractFunctionArray,
        integrate: bool = True,
        unit: None | u.UnitBase = None,
    ) -> na.FunctionArray:
        return super().backproject(image=image, integrate=integrate, unit=unit)


def _instrument_other() -> _IdealInstrumentOther:
    """An instrument which does not provide its sparse matrices."""
    kwargs = {
        field.name: getattr(instrument, field.name)
        for field in dataclasses.fields(instrument)
        if field.init
    }
    return _IdealInstrumentOther(**kwargs)


def test_train_operators() -> None:
    """
    A network cannot be trained on an instrument which does not provide its
    sparse matrices.
    """
    a = _instrument_other()
    assert a._operators(None) is None

    # it still backprojects, with its own method
    result = a.backproject(images).outputs
    expected = instrument.backproject(images).outputs
    assert np.abs(result - expected).max() <= 1e-6 * expected.max()

    with pytest.raises(ValueError, match="which this instrument does not provide"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(kwargs_frames | dict(instrument=a)),
            **kwargs_train,
        )


instrument_noisy = dataclasses.replace(
    _instrument(num_channel=2),
    quantum_yield=3.75 * u.electron / u.photon,
    read_noise=5 * u.electron,
)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize(
    argnames="a",
    argvalues=[instrument_noisy, _instrument_where()],
    ids=["shot and read noise", "some pixels left out"],
)
def test_noise(a: ctis.instruments.IdealInstrument, device: str) -> None:
    """
    The noise drawn on images without noise has their mean, and the variance
    which the sparse matrices of the instrument give it, and none in the
    pixels which the instrument does not model.
    """
    operators = a._operators(None)
    shape_scene = operators.shape_scene

    values = ctis.scenes.gaussians(a.coordinates_scene).outputs
    values = values.ndarray_aligned(tuple(shape_scene)).to_value(operators.unit_scene)
    values = np.ascontiguousarray(values[..., np.newaxis], dtype=operators.dtype)

    # dim enough for the read noise to matter
    brightest = operators.image(values)[0].max()
    expected, variance = operators.image(values * (100 / brightest))
    expected = expected[..., 0].astype(np.float32)
    variance = variance[..., 0]

    noise = _training.Noise(a, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(0)

    num = 4000
    frames = torch.from_numpy(expected).to(device).expand(num, *expected.shape)
    result = noise(frames, generator)
    mean = result.mean(0).cpu().numpy()
    spread = result.var(0).cpu().numpy()

    modeled = np.broadcast_to(operators.where_pixel.reshape(expected.shape), mean.shape)
    assert np.all(result.cpu().numpy()[:, ~modeled] == 0)
    assert np.all(variance[~modeled] == 0)

    # the mean of each pixel to within five of its standard errors, and the
    # variance to within five of those of a normal variable
    assert np.all(np.abs(mean - expected) <= 5 * np.sqrt(variance / num) + 1e-6)
    lit = modeled & (expected > 30)
    assert lit.sum() > 10
    assert np.all(np.abs(spread[lit] / variance[lit] - 1) < 5 * np.sqrt(2 / num) + 0.01)

    # where the scene sends no light there is only the read noise
    dark = modeled & (expected == 0)
    if dark.any():
        read = np.broadcast_to(operators.variance_read, expected.shape)[dark]
        assert np.allclose(spread[dark].mean(), read.mean(), rtol=0.05, atol=1e-12)

    # and another realization is another image
    assert not torch.equal(noise(frames[:1], generator), noise(frames[:1], generator))


def test_noise_lines() -> None:
    """
    The noise of an instrument whose spectral lines have different
    variance-to-mean ratios cannot be drawn from the sum of their images.
    """
    with pytest.raises(ValueError, match="the same variance-to-mean ratio"):
        _training.Noise(instrument_tied, "cpu")


def test_loss_squared() -> None:
    """
    The squared error is the mean over the voxels whose truth is known,
    whatever the others hold.
    """
    rng = np.random.default_rng(0)
    prediction = torch.from_numpy(rng.uniform(size=(2, 1, 3, 4, 5)))
    truth = torch.from_numpy(rng.uniform(size=(2, 1, 3, 4, 5)))
    mask = torch.from_numpy(rng.uniform(size=(2, 1, 3, 4, 5)) > 0.3)

    result = _training.loss_squared(prediction, truth, mask)
    expected = ((prediction - truth)[mask] ** 2).mean()

    assert torch.isclose(result, expected)

    other = torch.where(mask, truth, 1e6)
    assert torch.equal(_training.loss_squared(prediction, other, mask), result)

    empty = _training.loss_squared(prediction, truth, torch.zeros_like(mask))
    assert empty == 0


def test_totals() -> None:
    """
    A pixel is trusted if some of its truth is known, its radiance is
    positive, and its running sum stays near the range from nothing to all
    of it.
    """
    truth = torch.tensor(
        [
            [1.0, 2.0, 1.0, 0.0],
            [1.0, 2.0, 1.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [-1.0, -2.0, 1.0, 1.0],
            [3.0, -2.5, 0.0, 0.5],
            [-1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    mask = torch.ones_like(truth, dtype=torch.bool)
    mask[1, 3] = False
    mask[6] = False

    total, trusted = _training.totals(truth, mask)

    assert total.tolist() == [4, 4, 0, -1, 1, 2, 0]
    assert trusted.tolist() == [True, True, False, False, False, True, False]


def test_loss_profile() -> None:
    """
    The distance between two spectra is the shift of a line which only
    moved, in units of the spacing it is given, whatever the radiance of
    either, and the pixels with no weight do not count.
    """
    num = 6
    spacing = torch.full((1, 1, 1, num - 1), 2.0)

    def line(*index: int) -> "torch.Tensor":
        """
        Pixels along one axis of position, each with a line in one cell.

        Parameters
        ----------
        index
            The cell of the line of each pixel.
        """
        result = torch.zeros(1, 1, len(index), 1, num)
        for i, j in enumerate(index):
            result[0, 0, i, 0, j] = 1
        return result

    truth = line(2, 2, 2)
    mask = torch.ones_like(truth, dtype=torch.bool)
    weight = torch.ones(1, 1, 3, 1)

    def loss(prediction: "torch.Tensor", weight: "torch.Tensor" = weight) -> float:
        """
        The loss of a prediction of the three lines.

        Parameters
        ----------
        prediction
            The reconstructed spectra.
        weight
            The weight of each pixel.
        """
        return _training.loss_profile(prediction, truth, mask, weight, spacing).item()

    assert loss(truth) == 0
    assert loss(5 * truth) == pytest.approx(0, abs=1e-12)

    # shifts of one, two and three cells, each two units wide
    assert loss(line(3, 3, 3)) == pytest.approx(2**2)
    assert loss(7 * line(3, 0, 5)) == pytest.approx((2**2 + 4**2 + 6**2) / 3)

    # the pixels without weight do not count, and those with less count less
    assert loss(line(3, 0, 5), torch.tensor([1.0, 0, 0]).reshape(1, 1, 3, 1)) == (
        pytest.approx(2**2)
    )
    assert loss(line(3, 0, 5), torch.tensor([1.0, 3, 0]).reshape(1, 1, 3, 1)) == (
        pytest.approx((2**2 + 3 * 4**2) / 4)
    )
    assert loss(line(3, 0, 5), torch.zeros(1, 1, 3, 1)) == 0

    # a cell whose truth is not known is left out of both spectra
    prediction = line(3, 3, 3)
    prediction[..., 0] = 100
    masked = mask.clone()
    masked[..., 0] = False
    result = _training.loss_profile(prediction, truth, masked, weight, spacing)
    assert result.item() == pytest.approx(2**2)


def test_train_noise() -> None:
    """
    A network which does not learn has the same error on the frames of
    validation after every epoch, since their noise is fixed, and another
    error on the frames of training in every epoch, since their noise is
    drawn anew.
    """
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        **(kwargs_train | dict(learning_rate=0)),
    )
    loss = a.loss_training.ndarray
    loss_validation = a.loss_validation.ndarray

    assert np.all(loss_validation == loss_validation[0])
    assert len(np.unique(loss)) == len(loss)
    assert np.allclose(loss, loss[0], rtol=0.2)


def test_train_mask() -> None:
    """
    The voxels of a scene which are not a number are left out of the error,
    and the scenes are left as they were given.
    """
    outputs = scenes.outputs.copy()
    outputs[dict(scene_x=slice(0, 6))] = np.nan
    outputs_validation = scenes_validation.outputs.copy()
    outputs_validation[dict(wavelength=0)] = np.nan
    kwargs = kwargs_frames | dict(
        scenes=dataclasses.replace(scenes, outputs=outputs),
        scenes_validation=dataclasses.replace(
            scenes_validation,
            outputs=outputs_validation,
        ),
    )

    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs,
        **(kwargs_train | dict(learning_rate=0)),
    )

    assert np.all(np.isfinite(a.loss_training))
    assert np.all(np.isfinite(a.loss_validation))
    assert np.all(np.isnan(outputs[dict(scene_x=slice(0, 6))]))
    assert np.all(np.isfinite(outputs[dict(scene_x=slice(6, None))]))

    # the same network has another error on the voxels which are left
    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        **(kwargs_train | dict(learning_rate=0)),
    )
    assert not np.allclose(a.loss_validation, b.loss_validation, rtol=1e-3)

    # and the error is that of those voxels alone: the same frames with
    # anything else in the voxels left out give the same error
    outputs_other = outputs_validation.copy()
    outputs_other[dict(wavelength=0)] = np.nan
    outputs_other[dict(wavelength=1)] = scenes_validation.outputs[dict(wavelength=1)]
    c = ctis.inverters.NeuralNetworkInverter.train(
        **(
            kwargs
            | dict(
                scenes_validation=dataclasses.replace(
                    scenes_validation,
                    outputs=outputs_other,
                ),
            )
        ),
        **(kwargs_train | dict(learning_rate=0)),
    )
    assert np.allclose(c.loss_validation, a.loss_validation, rtol=1e-6)


def test_train_readonly() -> None:
    """
    Frames which cannot be written to, such as those of a file mapped into
    memory, are trained on as any others, and left as they were.
    """

    def readonly(a: na.FunctionArray, dtype: type) -> na.FunctionArray:
        """
        A copy of some frames which cannot be written to, with the frames
        first.

        Parameters
        ----------
        a
            The frames.
        dtype
            The precision of the copy.
        """
        outputs = a.outputs
        axes = ("sample",) + tuple(ax for ax in outputs.axes if ax != "sample")
        ndarray = outputs.ndarray_aligned(axes).astype(dtype, order="C")
        ndarray.setflags(write=False)
        return dataclasses.replace(a, outputs=na.ScalarArray(ndarray, axes=axes))

    kwargs = dict(
        instrument=instrument,
        scenes=readonly(scenes, np.float32),
        images=readonly(images_training, np.float32),
        scenes_validation=readonly(scenes_validation, np.float32),
        images_validation=readonly(images_validation, np.float32),
    )
    expected = {
        name: kwargs[name].outputs.ndarray.copy()
        for name in kwargs
        if name != "instrument"
    }

    # the images are not copied, so the training has them as they are
    operators = instrument._operators(None)
    plain = ctis.inverters.NeuralNetworkInverter._cubes(
        a=kwargs["images_validation"].outputs,
        batch=dict(sample=3),
        cubes=dict(),
        cube=operators.shape_images,
        unit=operators.unit_images,
    )
    assert np.shares_memory(plain, kwargs["images_validation"].outputs.ndarray)
    assert not plain.flags.writeable

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = ctis.inverters.NeuralNetworkInverter.train(**kwargs, **kwargs_train)

    for name in expected:
        assert np.array_equal(kwargs[name].outputs.ndarray, expected[name])

    # single precision gives the same training to within its rounding
    for name in ("loss_training", "loss_validation"):
        loss = getattr(a, name).ndarray
        loss_expected = getattr(inverter, name).ndarray
        assert np.allclose(loss, loss_expected, rtol=1e-4, atol=0)


def test_train_norm_gradient() -> None:
    """
    A gradient which is scaled down to a tiny norm barely trains the network,
    so its error stays near where it began, unlike that of the same training
    with the gradient as it is.
    """
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        norm_gradient=1e-12,
        **kwargs_train,
    )
    loss = a.loss_validation.ndarray
    loss_free = inverter.loss_validation.ndarray

    # the other network has already learned a little after its first epoch
    assert a.metadata["norm_gradient"] == "1e-12"
    assert np.isclose(loss[0], loss_free[0], rtol=2e-2)
    assert np.allclose(loss, loss[0], rtol=1e-3)
    assert loss_free[-1] < 0.99 * loss[-1]


def test_train_patience() -> None:
    """
    The training stops once the error on the frames of validation has gone
    a given number of epochs without a new minimum, which a network that
    does not learn does at once.
    """
    kwargs = kwargs_train | dict(num_epoch=20)
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        learning_rate=0,
        patience=2,
        **kwargs,
    )
    assert a.loss_validation.shape == {a.axis_epoch: 3}
    assert a.metadata["epoch_best"] == "0"
    assert a.metadata["patience"] == "2"


def test_train_seed() -> None:
    """
    The same seed trains the same network on the same noise, to within the
    rounding of the convolutions, whose order of summation a CPU need not
    repeat exactly, and another seed trains another.
    """
    a = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs_train)

    for name in ("loss_training", "loss_validation"):
        loss = getattr(a, name).ndarray
        loss_expected = getattr(inverter, name).ndarray
        assert np.allclose(loss, loss_expected, rtol=1e-5, atol=0)

    result = _values(a(images))
    expected = _values(inverter(images))
    assert np.allclose(result, expected, rtol=1e-4, atol=1e-4 * expected.max())

    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        **(kwargs_train | dict(seed=2)),
    )
    assert not np.allclose(b.loss_training.ndarray, loss_expected, rtol=1e-5, atol=0)

    # and no seed trains another each time
    kwargs = kwargs_train | dict(seed=None, num_epoch=1)
    c = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)
    d = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)
    assert c.metadata["seed"] == "None"
    assert not np.allclose(c.loss_training.ndarray, d.loss_training.ndarray, rtol=1e-5)


def test_train_learning_rate_final() -> None:
    """
    A learning rate which falls to itself is one which stays the same, and
    one which falls to nothing learns less.
    """
    learning_rate = 1e-3
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        learning_rate=learning_rate,
        learning_rate_final=learning_rate,
        **kwargs_train,
    )
    loss = a.loss_validation.ndarray
    loss_expected = inverter.loss_validation.ndarray

    assert a.metadata["learning_rate_final"] == str(learning_rate)
    assert np.allclose(loss, loss_expected, rtol=1e-5, atol=0)

    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        learning_rate=learning_rate,
        learning_rate_final=0,
        **kwargs_train,
    )
    loss = b.loss_validation.ndarray

    assert np.isclose(loss[0], loss_expected[0], rtol=1e-2)
    assert loss[-1] > loss_expected[-1]


def test_train_weight_decay() -> None:
    """
    Weights which decay are smaller at the end of the same training.
    """
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        weight_decay=10,
        **kwargs_train,
    )

    def norm(b: ctis.inverters.NeuralNetworkInverter) -> float:
        """
        The norm of the weights of the kernels of a network.

        Parameters
        ----------
        b
            The inverter of the network.
        """
        weights = [p for name, p in b.network.named_parameters() if "weight" in name]
        return float(sum(p.detach().square().sum() for p in weights).sqrt())

    assert a.metadata["weight_decay"] == "10"
    assert norm(a) < 0.99 * norm(inverter)


def test_train_brightness() -> None:
    """
    Frames which are made brighter or fainter at random have other errors
    in training, and the same error on the frames of validation if the
    network does not learn.
    """
    kwargs = kwargs_train | dict(learning_rate=0)
    a = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)
    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        brightness=4,
        **kwargs,
    )

    assert b.metadata["brightness"] == "4"
    assert np.all(np.isfinite(b.loss_training))
    assert not np.allclose(b.loss_training, a.loss_training, rtol=1e-3)
    assert np.all(b.loss_validation == a.loss_validation)

    with pytest.raises(ValueError, match="`brightness` must be at least one"):
        ctis.inverters.NeuralNetworkInverter.train(
            **kwargs_frames,
            brightness=0.5,
            **kwargs_train,
        )


def test_train_crop() -> None:
    """
    A network can be trained on windows of the field of view, which the
    frames of validation are not cut to, and a window which is not one of
    the scene is refused.
    """
    kwargs = kwargs_train | dict(learning_rate=0)
    a = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)
    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        shape_crop=dict(scene_y=7, scene_x=9),
        **kwargs,
    )

    assert b.metadata["shape_crop"] == str(dict(scene_y=7, scene_x=9))
    assert np.all(np.isfinite(b.loss_training))
    assert not np.allclose(b.loss_training, a.loss_training, rtol=1e-3)
    assert np.all(b.loss_validation == a.loss_validation)

    # the whole field is a window too
    c = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        shape_crop=dict(scene_x=16, scene_y=16),
        **kwargs,
    )
    assert np.allclose(c.loss_training, a.loss_training, rtol=1e-5)

    # and so it is for the distance between the spectra
    kwargs = kwargs | dict(weight_profile=1, scale_profile=20 * u.km / u.s)
    d = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)
    e = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        shape_crop=dict(scene_x=16, scene_y=16),
        **kwargs,
    )
    assert np.all(d.loss_training > a.loss_training)
    assert np.allclose(e.loss_training, d.loss_training, rtol=1e-5)

    for shape_crop, match in [
        (dict(scene_x=8), "the two axes of position"),
        (dict(scene_x=8, wavelength=4), "the two axes of position"),
        (dict(scene_x=8, scene_y=17), "between one and the 16"),
        (dict(scene_x=0, scene_y=8), "between one and the 16"),
    ]:
        with pytest.raises(ValueError, match=match):
            ctis.inverters.NeuralNetworkInverter.train(
                **kwargs_frames,
                shape_crop=shape_crop,
                **kwargs_train,
            )


@pytest.mark.parametrize(
    argnames="scale_profile",
    argvalues=[20 * u.km / u.s, 0.02 * u.AA],
)
def test_train_profile(scale_profile: u.Quantity) -> None:
    """
    The distance between the spectra adds to the error, less if a larger
    distance counts as one unit of it.
    """
    kwargs = kwargs_train | dict(learning_rate=0)
    a = ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)
    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        weight_profile=1,
        scale_profile=scale_profile,
        **kwargs,
    )
    c = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        weight_profile=3,
        scale_profile=2 * scale_profile,
        **kwargs,
    )

    assert b.metadata["weight_profile"] == "1"
    assert b.metadata["scale_profile"] == str(scale_profile)

    loss = a.loss_validation.ndarray
    profile = b.loss_validation.ndarray - loss
    profile_other = c.loss_validation.ndarray - loss

    assert np.all(profile > 0)
    assert np.allclose(profile_other, 3 * profile / 4, rtol=1e-4)


def test_train_profile_velocity() -> None:
    """
    The same distance, given along wavelength or along velocity, is the same
    part of the error.
    """
    kwargs = kwargs_train | dict(learning_rate=0, weight_profile=1)
    velocity = 20 * u.km / u.s
    wavelength = (velocity / u.Quantity(299792.458, u.km / u.s)).to_value(
        u.dimensionless_unscaled
    )
    wavelength = wavelength * wavelength_rest
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        scale_profile=velocity,
        **kwargs,
    )
    b = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        scale_profile=wavelength,
        **kwargs,
    )
    assert np.allclose(a.loss_validation, b.loss_validation, rtol=1e-3)


def test_train_profile_invalid() -> None:
    """
    The distance between the spectra needs the distance which counts as one
    unit of the error, in a unit of the wavelengths of the scene, or of its
    velocities if it has them, and needs some pixel to measure it on.
    """
    kwargs = kwargs_train | dict(weight_profile=1)

    with pytest.raises(ValueError, match="`scale_profile` must be given"):
        ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs)

    with pytest.raises(ValueError, match="`scale_profile` must be in the unit"):
        ctis.inverters.NeuralNetworkInverter.train(
            **kwargs_frames,
            scale_profile=1 * u.s,
            **kwargs,
        )

    with pytest.raises(ValueError, match="No pixel of `scenes`"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(
                kwargs_frames
                | dict(scenes=dataclasses.replace(scenes, outputs=0 * scenes.outputs))
            ),
            scale_profile=20 * u.km / u.s,
            **kwargs,
        )

    # a scene on a grid of wavelengths has no velocities
    a = _instrument_optika()
    scenes_a = _scene_frames(a, shape_frames=dict(sample=2))
    images_a = a.image(scenes_a, noise=False)
    with pytest.raises(ValueError, match="`scale_profile` must be in the unit"):
        ctis.inverters.NeuralNetworkInverter.train(
            instrument=a,
            scenes=scenes_a,
            images=images_a,
            scenes_validation=scenes_a,
            images_validation=images_a,
            scale_profile=20 * u.km / u.s,
            **kwargs,
        )


def test_train_path(tmp_path: pathlib.Path) -> None:
    """
    The inverter saved while it is trained is the one which is returned.
    """
    path = tmp_path / "network.pt"
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        path=path,
        **kwargs_train,
    )
    b = ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

    epoch_best = int(a.metadata["epoch_best"])
    assert b.metadata == a.metadata
    assert b.loss_validation.shape == {a.axis_epoch: epoch_best + 1}
    assert np.all(
        b.loss_validation == a.loss_validation[{a.axis_epoch: slice(epoch_best + 1)}]
    )
    assert np.array_equal(_values(b(images)), _values(a(images)))


class _Brightness(torch.nn.Module):
    """A network which gives the mean of the backprojections, scaled."""

    def __init__(self) -> None:
        super().__init__()
        self.factor = torch.nn.Parameter(torch.ones(()))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        The mean of the cubes of each frame, times the factor.

        Parameters
        ----------
        x
            The backprojections.
        """
        return self.factor * x.mean(dim=1, keepdim=True)


def test_train_network(tmp_path: pathlib.Path) -> None:
    """
    A network which is given is the one which is trained, and one of this
    package can be saved and loaded as what it is.
    """
    network = _network.UNet(num_input=4, num_output=1, num_filter=2, num_level=1)
    path = tmp_path / "network.pt"
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        network=network,
        path=path,
        **kwargs_train,
    )

    assert a.network is network

    b = ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

    assert isinstance(b.network, _network.UNet)
    assert np.array_equal(_values(b(images)), _values(a(images)))

    # any other network can be trained, though not saved
    network = _Brightness()
    c = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        network=network,
        **(kwargs_train | dict(learning_rate=1e-2)),
    )
    loss = c.loss_validation

    assert c.network is network
    assert float(network.factor.detach()) != 1
    assert loss[{c.axis_epoch: -1}] < loss[{c.axis_epoch: 0}]

    with pytest.raises(TypeError, match="only a network of this package"):
        ctis.inverters.NeuralNetworkInverter.train(
            **kwargs_frames,
            network=_Brightness(),
            path=path,
            **kwargs_train,
        )


def test_load_version_first(tmp_path: pathlib.Path) -> None:
    """
    A file in the first version of the format, which only held U-Nets and
    did not say so, is loaded as one.
    """
    network = _network.UNet(num_input=4, num_output=1, num_filter=2, num_level=1)
    a = dataclasses.replace(inverter, network=network.eval())
    path = tmp_path / "network.pt"
    a.save(path)

    saved = torch.load(path, weights_only=True)
    assert saved.pop("architecture") == "unet"
    saved["version_format"] = 1
    torch.save(saved, path)

    b = ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

    assert isinstance(b.network, _network.UNet)
    assert np.array_equal(_values(b(images)), _values(a(images)))


def test_train_frames() -> None:
    """
    There must be a frame of training and one of validation, the images must
    be those of the sensor, and an axis of their frames cannot be an axis of
    the scene.
    """
    empty = dict(sample=slice(0, 0))
    with pytest.raises(ValueError, match="at least one frame"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(
                kwargs_frames
                | dict(
                    scenes_validation=scenes_validation[empty],
                    images_validation=images_validation[empty],
                )
            ),
            **kwargs_train,
        )

    with pytest.raises(ValueError, match="`images` must vary along 'sensor_x'"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(kwargs_frames | dict(images=images_training.outputs.sum("sensor_x"))),
            **kwargs_train,
        )

    outputs = images_validation.outputs
    renamed = na.ScalarArray(
        ndarray=outputs.ndarray,
        axes=tuple("scene_x" if ax == "sample" else ax for ax in outputs.axes),
    )
    with pytest.raises(ValueError, match="cannot be axes of the scene"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(kwargs_frames | dict(images_validation=renamed)),
            **kwargs_train,
        )


def test_train_scenes_position() -> None:
    """
    Scenes on another grid of the sky are refused.
    """
    position = scenes.inputs.position + 1 * u.arcsec
    scenes_shifted = dataclasses.replace(
        scenes,
        inputs=dataclasses.replace(scenes.inputs, position=position),
    )
    with pytest.raises(ValueError, match="`scenes.inputs` and .* are not equal"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(kwargs_frames | dict(scenes=scenes_shifted)),
            **kwargs_train,
        )


def test_train_scenes_axes() -> None:
    """
    Scenes with an axis which the images do not have are refused, since the
    images of those frames are missing.
    """
    scenes_other = dataclasses.replace(
        scenes,
        outputs=scenes.outputs.add_axes("other"),
    )
    with pytest.raises(ValueError, match="must be among those of the backprojection"):
        ctis.inverters.NeuralNetworkInverter.train(
            **(kwargs_frames | dict(scenes=scenes_other)),
            **kwargs_train,
        )


def test_ions() -> None:
    """
    An instrument whose scene has several ions gives the network one cube
    for each channel and ion, and gets back one for each ion.
    """
    a = _instrument_optika(ions=[0, 60] * u.nm)
    scenes_ions = _scene_frames(a, shape_frames=dict(sample=4))
    images_ions = a.image(scenes_ions, noise=False)
    frames_validation = dict(sample=slice(0, 2))

    b = ctis.inverters.NeuralNetworkInverter.train(
        instrument=a,
        scenes=scenes_ions,
        images=images_ions,
        scenes_validation=scenes_ions[frames_validation],
        images_validation=images_ions[frames_validation],
        num_epoch=1,
        size_batch=2,
        window=3,
        num_filter=2,
        num_layer=1,
        weight_profile=1,
        scale_profile=1 * u.nm,
        seed=0,
    )

    num_ion = a._shape_ion[a.axis_ion]
    assert b.network.num_input == a.num_channel * num_ion
    assert b.network.num_output == num_ion
    assert np.all(np.isfinite(b.loss_validation))

    result = b(images_ions)

    assert na.shape(result.solution.outputs) == na.shape(scenes_ions.outputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda(tmp_path: pathlib.Path) -> None:  # pragma: nocover
    """
    A network trained on a GPU learns as one trained on the host does, and
    gives the same scenes there as on the host after it is saved and loaded
    onto the host, to within the precision of the convolutions of a GPU,
    which can multiply with fewer digits than single precision has.
    """
    a = ctis.inverters.NeuralNetworkInverter.train(
        **kwargs_frames,
        device="cuda",
        **kwargs_train,
    )
    assert next(a.network.parameters()).device.type == "cuda"

    # the noise of the two is drawn by different generators
    loss = a.loss_validation.ndarray
    loss_expected = inverter.loss_validation.ndarray
    assert np.allclose(loss, loss_expected, rtol=1e-2)

    path = tmp_path / "network.pt"
    a.save(path)
    b = ctis.inverters.NeuralNetworkInverter.load(path, instrument=instrument)

    assert next(b.network.parameters()).device.type == "cpu"

    result = _values(b(images))
    expected = _values(a(images))
    assert np.allclose(result, expected, rtol=2e-3, atol=2e-3 * expected.max())


def test_import() -> None:
    """
    :mod:`ctis` can be imported without importing :mod:`torch`, which is an
    optional dependency.
    """
    code = "import sys, ctis; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_torch_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Training without :mod:`torch` says how to install it.
    """
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"pip install ctis\[torch\]"):
        ctis.inverters.NeuralNetworkInverter.train(**kwargs_frames, **kwargs_train)
