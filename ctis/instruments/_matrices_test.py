from typing import Any
import stat
import pathlib
import dataclasses
import pytest
import numpy as np
import scipy.ndimage
import h5py
import astropy.units as u
import named_arrays as na
import ctis
from ctis.instruments import _matrices


def _matrices_small() -> ctis.instruments.InstrumentMatrices:
    """
    The matrices of a small ideal instrument with two channels, whose names
    are strings.
    """
    wavelength_rest = 171 * u.AA
    velocity = na.linspace(-100, 100, axis="wavelength", num=4) * u.km / u.s
    coordinates_scene = na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=na.Cartesian2dVectorLinearSpace(
            start=-4 * u.arcsec,
            stop=4 * u.arcsec,
            axis=na.Cartesian2dVectorArray("scene_x", "scene_y"),
            num=9,
        ),
    )
    coordinates_sensor = na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=na.Cartesian2dVectorArray(
            x=na.arange(0, 13, axis="sensor_x") * u.pix,
            y=na.arange(0, 11, axis="sensor_y") * u.pix,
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
        position_ref=na.Cartesian2dVectorArray(6, 5) * u.pix,
        coordinates_scene=coordinates_scene,
        coordinates_sensor=coordinates_sensor,
        channel="angle = " + angle.to_string_array("%03d"),
        axis_channel="channel",
        axis_wavelength="wavelength",
        axis_scene_xy=("scene_x", "scene_y"),
        axis_sensor_xy=("sensor_x", "sensor_y"),
    )
    return instrument.matrices()


def test_gather() -> None:
    """
    The elements of an array, broadcast to a shape, at flat indices into
    that shape.
    """
    a = np.arange(3.0)[:, np.newaxis]
    shape = (3, 4)
    index = np.array([0, 5, 11, 4])

    result = _matrices._gather(a, shape=shape, index=index)

    assert np.array_equal(result, np.broadcast_to(a, shape).reshape(-1)[index])


def test_rows() -> None:
    """The row of every entry of a matrix, with a row which has none."""
    indptr = np.array([0, 2, 2, 5])

    assert np.array_equal(_matrices._rows(indptr), [0, 0, 2, 2, 2])


def test_pixel() -> None:
    """
    Flat indices into the images of each line are the pixels of each
    channel, whatever the line.
    """
    shape = (2, 3, 5)
    index = np.arange(np.prod(shape))
    channel, _, pixel = np.unravel_index(index, shape)

    result = _matrices._pixel(index, num_line=shape[1], num_pixel=shape[2])

    assert np.array_equal(result, channel * shape[2] + pixel)


def test_reordered() -> None:
    """
    Flat indices into an array point to the same elements of the array with
    its axes in another order, and are left as they are for the same order.
    """
    shape = dict(a=2, b=3, c=5)
    values = np.arange(30).reshape(2, 3, 5)
    index = np.array([0, 7, 29, 13])

    result = _matrices._reordered(index, shape=shape, axes=("c", "a", "b"))

    assert np.array_equal(
        np.transpose(values, (2, 0, 1)).reshape(-1)[result],
        values.reshape(-1)[index],
    )
    assert _matrices._reordered(index, shape=shape, axes=tuple(shape)) is index


def test_transposed() -> None:
    """
    A copy of an array with its axes in another order, which keeps the axes
    of length one which it broadcasts along.
    """
    shape = dict(a=2, b=3, c=5)
    a = np.arange(10.0).reshape(2, 1, 5)

    result = _matrices.transposed(a, shape=shape, axes=("c", "a", "b"))

    assert np.array_equal(result, np.transpose(a, (2, 0, 1)))
    assert result.flags.c_contiguous
    assert not np.shares_memory(
        _matrices.transposed(a, shape=shape, axes=tuple(shape)),
        a,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spread(dtype: type) -> None:
    """
    The blur of a sensor as a matrix has a column for each pixel which holds
    something: what a sensor that holds one unit in that pixel alone
    measures in every pixel, which is its kernel around that pixel, less
    what falls past the edges of the sensor.
    The other pixels have empty columns.

    The kernel here is not symmetric, reaches further along one axis of the
    sensor than along the other, and sends nothing to one of its offsets.
    """
    rng = np.random.default_rng(0)
    shape_sensor = (4, 6)
    num_pixel = shape_sensor[0] * shape_sensor[1]

    kernel = rng.uniform(0, 1, size=(3, 5))
    kernel[0, 0] = 0

    # every pixel but a few, among them a corner and its neighbor
    pixels = np.setdiff1d(np.arange(num_pixel), [0, 1, 10])

    result = _matrices._spread(kernel, shape_sensor, pixels, np.dtype(dtype))

    expected = np.zeros((num_pixel, num_pixel))
    for pixel in pixels:
        alone = np.zeros(num_pixel)
        alone[pixel] = 1
        measured = scipy.ndimage.convolve(
            alone.reshape(shape_sensor),
            kernel,
            mode="constant",
            cval=0,
        )
        expected[:, pixel] = measured.reshape(-1)

    assert result.shape == (num_pixel, num_pixel)
    assert result.dtype == dtype
    assert result.nnz == np.count_nonzero(expected)
    assert np.allclose(result.toarray(), expected, rtol=1e-6, atol=0)
    assert not np.allclose(result.toarray(), expected.T, rtol=1e-3, atol=0)

    # what is spread past the edges is lost, and the rest is kept
    inside = np.zeros(shape_sensor, dtype=bool)
    inside[1:-1, 2:-2] = True
    total = result.sum(axis=0)
    assert np.allclose(total[inside.reshape(-1)], kernel.sum(), rtol=1e-6)
    assert np.all(total[[0, 1, 10]] == 0)
    assert total[num_pixel - 1] < 0.9 * kernel.sum()


def test_save_channel(tmp_path: pathlib.Path) -> None:
    """
    The names of the channels are saved as strings, and read back as the
    named array they were.
    """
    result = _matrices_small()
    path = tmp_path / "instrument.h5"
    result.save(path)

    with h5py.File(path, "r") as file:
        dataset = file["coordinates/channel"]
        assert h5py.check_string_dtype(dataset.dtype) is not None
        assert list(dataset.attrs["axes"]) == ["channel"]
        assert dataset.attrs["unit"] == ""

    loaded = ctis.instruments.InstrumentMatrices.load(path)

    assert isinstance(loaded.channel, na.ScalarArray)
    assert loaded.channel.axes == ("channel",)
    assert loaded.channel.ndarray.dtype.kind == "U"
    assert np.all(loaded.channel == result.channel)


def test_save_channel_string(tmp_path: pathlib.Path) -> None:
    """
    A single name, which is a plain string, is saved with a length of one
    along the axis of the channels, as every channel is named.
    """
    result = dataclasses.replace(_matrices_small(), channel="one channel")
    path = tmp_path / "instrument.h5"
    result.save(path)

    loaded = ctis.instruments.InstrumentMatrices.load(path)

    assert loaded.channel.axes == ("channel",)
    assert loaded.channel.ndarray.tolist() == ["one channel"]


@pytest.mark.parametrize(
    argnames="channel,error,match",
    argvalues=[
        (
            na.Cartesian2dVectorArray(1, 2),
            TypeError,
            "`channel` should be an array of scalars",
        ),
        (
            na.ScalarArray(np.array(["a", "b"]), axes="time"),
            ValueError,
            r"`channel` has the axes \('time',\)",
        ),
    ],
    ids=["vector", "another axis"],
)
def test_save_channel_unsupported(
    tmp_path: pathlib.Path,
    channel: na.AbstractArray,
    error: type,
    match: str,
) -> None:
    """
    Names of the channels which are not scalars, or which have an axis other
    than those of the channels, cannot be saved, and leave nothing behind.
    """
    result = dataclasses.replace(_matrices_small(), channel=channel)

    with pytest.raises(error, match=match):
        result.save(tmp_path / "instrument.h5")

    assert list(tmp_path.iterdir()) == []


def test_save_ion_unsupported(tmp_path: pathlib.Path) -> None:
    """
    Names of the ions of a scene which has no axis of spectral lines cannot
    be saved, and leave nothing behind.
    """
    ion = na.ScalarArray(np.array(["O 5", "Mg 10"]), axes="ion")
    result = dataclasses.replace(_matrices_small(), ion=ion)

    with pytest.raises(ValueError, match=r"`ion` has the axes \('ion',\)"):
        result.save(tmp_path / "instrument.h5")

    assert list(tmp_path.iterdir()) == []


def test_save_coordinates(tmp_path: pathlib.Path) -> None:
    """
    The coordinates are saved with every axis that they can vary along, each
    of length one if they do not vary along it, so that they broadcast
    against each other as :mod:`numpy` broadcasts arrays.
    """
    result = _matrices_small()
    path = tmp_path / "instrument.h5"
    result.save(path)

    axes_voxels = ["channel", "wavelength", "scene_x", "scene_y"]
    axes_images = ["channel", "sensor_x", "sensor_y"]

    with h5py.File(path, "r") as file:
        scene = file["coordinates/scene"]
        sensor = file["coordinates/sensor"]
        for dataset, axes, shape in (
            (scene["wavelength"], axes_voxels, (1, 4, 1, 1)),
            (scene["x"], axes_voxels, (1, 1, 9, 1)),
            (scene["y"], axes_voxels, (1, 1, 1, 9)),
            (sensor["x"], axes_images, (1, 13, 1)),
            (sensor["y"], axes_images, (1, 1, 11)),
        ):
            assert list(dataset.attrs["axes"]) == axes
            assert dataset.shape == shape

        x, y = np.broadcast_arrays(scene["x"][()], scene["y"][()])

    # every vertex of the grid, and not only its diagonal
    assert x.shape == (1, 1, 9, 9)
    assert np.unique(np.stack([x.ravel(), y.ravel()]), axis=1).shape == (2, 81)


def test_save_replaces_whole(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A save which fails while the file is written leaves the file which was
    at its path as it was, and no other file behind.
    """
    result = _matrices_small()
    path = tmp_path / "instrument.h5"
    result.save(path)
    contents = path.read_bytes()

    def broken(*args: Any, **kwargs: Any) -> None:
        """A write which fails, as one to a full disk does."""
        raise OSError("no space left on the device")

    monkeypatch.setattr(_matrices, "_write_matrix", broken)

    with pytest.raises(OSError, match="no space left"):
        result.save(path)

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == contents


def test_save_missing_directory(tmp_path: pathlib.Path) -> None:
    """
    A save into a directory which does not exist fails, and leaves no file
    behind.
    """
    result = _matrices_small()

    with pytest.raises(OSError):
        result.save(tmp_path / "missing" / "instrument.h5")

    assert list(tmp_path.iterdir()) == []


def test_save_permissions(tmp_path: pathlib.Path) -> None:
    """
    A saved file gets the permissions of any new file, both when it is new
    and when it replaces another, so it can be read by whoever can read a
    new file.
    """
    result = _matrices_small()

    plain = tmp_path / "plain"
    plain.touch()
    mode = stat.S_IMODE(plain.stat().st_mode)

    path = tmp_path / "instrument.h5"
    for _ in range(2):
        result.save(path)
        assert stat.S_IMODE(path.stat().st_mode) == mode


def test_save_symlink(tmp_path: pathlib.Path) -> None:
    """
    A save through a symbolic link replaces the file which it links to, and
    keeps the link.
    """
    result = _matrices_small()

    directory = tmp_path / "release"
    directory.mkdir()
    target = directory / "instrument.h5"
    target.write_bytes(b"an older file")

    link = tmp_path / "instrument.h5"
    try:
        link.symlink_to(target)
    except OSError:  # pragma: no cover
        pytest.skip("this account cannot make symbolic links")

    result.save(link)

    assert link.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["instrument.h5", "release"]
    assert list(directory.iterdir()) == [target]

    loaded = ctis.instruments.InstrumentMatrices.load(target)
    assert (loaded.forward != result.forward).nnz == 0


def test_save_units(tmp_path: pathlib.Path) -> None:
    """
    The matrices and the arrays of the noise model are saved with their
    units, and the names of the axes that they are flattened from.
    """
    result = _matrices_small()
    path = tmp_path / "instrument.h5"
    result.save(path)

    unit_scene = result.unit_scene
    unit_images = result.unit_images

    with h5py.File(path, "r") as file:
        attrs = file.attrs
        assert attrs["format"] == "ctis.instruments.InstrumentMatrices"
        assert attrs["format_version"] == 1
        assert list(attrs["axes_line"]) == []
        assert list(attrs["shape_line"]) == []

        forward = file["forward"].attrs
        assert u.Unit(forward["unit"]) == unit_images / unit_scene
        assert list(forward["axes_rows"]) == ["channel", "sensor_x", "sensor_y"]
        assert list(forward["axes_columns"]) == ["wavelength", "scene_x", "scene_y"]

        backward = file["backward"].attrs
        assert u.Unit(backward["unit"]) == unit_scene / unit_images
        assert list(backward["axes_rows"]) == [
            "channel",
            "wavelength",
            "scene_x",
            "scene_y",
        ]

        assert u.Unit(file["vmr"].attrs["unit"]) == unit_images
        assert u.Unit(file["variance_read"].attrs["unit"]) == unit_images**2
        assert file["where"].dtype == np.uint8
        assert "energy" not in file

        wavelength = file["coordinates/scene/wavelength"]
        assert u.Unit(wavelength.attrs["unit"]) == u.AA


@pytest.mark.parametrize(
    argnames="attrs,match",
    argvalues=[
        (dict(format="another format"), "its format is 'another format'"),
        (dict(format_version=2), "version 2"),
    ],
    ids=["another format", "another version"],
)
def test_load_format(
    tmp_path: pathlib.Path,
    attrs: dict,
    match: str,
) -> None:
    """
    A file of another format, or of another version of the format, is not
    read.
    """
    path = tmp_path / "instrument.h5"
    _matrices_small().save(path)

    with h5py.File(path, "a") as file:
        file.attrs.update(attrs)

    with pytest.raises(ValueError, match=match):
        ctis.instruments.InstrumentMatrices.load(path)


def test_image_shape() -> None:
    """A scene of another shape is not imaged."""
    result = _matrices_small()

    with pytest.raises(ValueError, match="the scene should have a shape of"):
        result.image(np.ones((2, 3)))


def test_backproject_shape() -> None:
    """Images of another shape are not backprojected."""
    result = _matrices_small()

    with pytest.raises(ValueError, match="the images should have a shape of"):
        result.backproject(np.ones((2, 3)))


def test_units() -> None:
    """
    A scene, or images, given as a quantity are converted to the unit of the
    matrices, and refused in a unit which cannot be converted to it, where a
    plain array is taken to be in that unit already.
    """
    result = _matrices_small()

    rng = np.random.default_rng(0)
    scene = rng.uniform(1, 2, size=tuple(result.shape_scene.values()))
    scene_milli = (1000 * scene) << (result.unit_scene / 1000)

    images, variance = result.image(scene)
    images_milli, variance_milli = result.image(scene_milli)

    assert images.sum() > 0
    assert np.allclose(images_milli, images, rtol=1e-12, atol=0)
    assert np.allclose(variance_milli, variance, rtol=1e-12, atol=0)

    images_milli = (1000 * images) << (result.unit_images / 1000)
    backprojected = result.backproject(images)

    assert np.allclose(
        result.backproject(images_milli),
        backprojected,
        rtol=1e-12,
        atol=0,
    )

    with pytest.raises(u.UnitConversionError):
        result.image(scene << u.m)
    with pytest.raises(u.UnitConversionError):
        result.backproject(images << u.m)


def test_named_arrays() -> None:
    """
    A scene, or images, given as a named array are refused, since their axes
    can be in any order.
    """
    result = _matrices_small()

    scene = na.ScalarArray.zeros(result.shape_scene)
    images = na.ScalarArray.zeros(result.shape_images)

    with pytest.raises(TypeError, match="the scene should be a plain array"):
        result.image(scene)
    with pytest.raises(TypeError, match="the images should be a plain array"):
        result.backproject(images)


class _Distribution:
    """The metadata of an installed package, as much as is read of it."""

    def __init__(self, version: str, direct_url: None | str) -> None:
        self.version = version
        self._direct_url = direct_url

    def read_text(self, filename: str) -> None | str:
        """The record of where the package was installed from, if any."""
        assert filename == "direct_url.json"
        return self._direct_url


@pytest.mark.parametrize(
    argnames="direct_url,expected",
    argvalues=[
        (None, "1.2.3"),
        ('{"url": "file:///ctis", "dir_info": {}}', "1.2.3"),
        ('{"url": "file:///ctis", "dir_info": {"editable": true}}', "1.2.3, editable"),
    ],
    ids=["from an index", "from a directory", "editable"],
)
def test_package_version(
    monkeypatch: pytest.MonkeyPatch,
    direct_url: None | str,
    expected: str,
) -> None:
    """
    The version of a package installed in editable mode says so, since its
    code can have changed since it was installed.
    """

    def distribution(package: str) -> _Distribution:
        """The metadata of the package, which is any package."""
        return _Distribution(version="1.2.3", direct_url=direct_url)

    monkeypatch.setattr(_matrices.importlib.metadata, "distribution", distribution)

    assert _matrices.package_version("ctis") == expected


def test_package_version_not_installed() -> None:
    """A package which is not installed has no version, and says so."""
    result = _matrices.package_version("a-package-which-is-not-installed")

    assert result == "not installed"
