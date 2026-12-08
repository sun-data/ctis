import pathlib
import dataclasses
import pytest
import numpy as np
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
    """A single name, which is a plain string, is read back as a scalar."""
    result = dataclasses.replace(_matrices_small(), channel="one channel")
    path = tmp_path / "instrument.h5"
    result.save(path)

    loaded = ctis.instruments.InstrumentMatrices.load(path)

    assert loaded.channel.axes == ()
    assert loaded.channel.ndarray == "one channel"


def test_save_channel_unsupported(tmp_path: pathlib.Path) -> None:
    """Names of the channels which are not scalars cannot be saved."""
    result = dataclasses.replace(
        _matrices_small(),
        channel=na.Cartesian2dVectorArray(1, 2),
    )

    with pytest.raises(TypeError, match="`channel` should be an array of scalars"):
        result.save(tmp_path / "instrument.h5")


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
        assert list(wavelength.attrs["axes"]) == ["wavelength"]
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
