from typing import ClassVar, Self, TYPE_CHECKING
import dataclasses
import datetime
import importlib.metadata
import math
import pathlib
import numpy as np
import astropy.units as u
import named_arrays as na
import ctis
from .._inverters import AbstractInverter
from .._results import InversionResult

if TYPE_CHECKING:
    import torch

__all__ = [
    "NeuralNetworkInverter",
]


def _torch():
    """
    Import :mod:`torch`, which is an optional dependency of :mod:`ctis`,
    with a hint on how to install it if it is missing.
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "`NeuralNetworkInverter` needs PyTorch, "
            "which can be installed with `pip install ctis[torch]`."
        ) from e
    return torch


@dataclasses.dataclass
class _Axes:
    """
    The roles which the axes of a backprojection, or of a scene, play for
    the network of a :class:`NeuralNetworkInverter`.
    """

    batch: dict[str, int]
    """
    The axes of the independent frames, and their lengths, which are
    flattened into the batch of the network.
    """

    input: dict[str, int]
    """
    The axes of the channels and of the ions of the scene, and their
    lengths, which are flattened into the cubes which the network takes.
    """

    output: dict[str, int]
    """
    The axis of the ions of the scene and its length, if the scene has one,
    which is flattened into the cubes which the network gives.
    """

    cube: dict[str, int]
    """
    The axes of each cube, and their lengths: the two axes of position and
    the axis of wavelength of the scene.
    """


@dataclasses.dataclass
class NeuralNetworkInverter(
    AbstractInverter,
):
    """
    An inversion routine which reconstructs a scene with a convolutional
    neural network, trained on scenes whose truth is known.

    The network takes the backprojection of the images through each channel
    of the instrument, :meth:`~ctis.instruments.AbstractInstrument.backproject`,
    which lies on the same grid as the scene, and gives the scene itself.
    Unless another is given to :meth:`train`, it convolves along the two axes
    of position of the scene alone, with the wavelengths of every
    backprojection as the features of a pixel, and gives the spectrum of each
    pixel from a window of the backprojections around it, about as wide as
    a channel spreads the light of that pixel.

    Each frame is divided by the mean of its backprojection before it is
    given to the network, and the scene which the network gives is multiplied
    by the same mean, so that a scene which is brighter by some factor is
    reconstructed brighter by the same factor.
    The network still learns the noise of the scenes it was trained on, so
    it is only expected to work on images of similar brightness.

    The network is trained with :meth:`train`, saved with :meth:`save`,
    and loaded again with :meth:`load`.
    It needs :mod:`torch`, which is an optional dependency of :mod:`ctis`,
    and can be installed with ``pip install ctis[torch]``.
    """

    instrument: ctis.instruments.AbstractInstrument = dataclasses.MISSING
    """
    A model of a CTIS instrument which transforms the radiance of an observed
    scene to photons measured by the sensors.
    The network only works for the instrument it was trained on.
    """

    network: "torch.nn.Module" = dataclasses.MISSING
    """
    The trained network, which maps a batch of backprojections onto a batch
    of scenes, each divided by the mean of its backprojection.
    """

    unit: u.UnitBase = dataclasses.MISSING
    """
    The unit of the scenes which the network was trained on, which is the
    unit of the reconstructed scene.
    """

    loss_training: None | na.AbstractScalar = None
    """
    The mean squared error of the scenes which the network was trained on,
    after each epoch of training, along :attr:`axis_epoch`.
    """

    loss_validation: None | na.AbstractScalar = None
    """
    The mean squared error of the scenes which were set aside to validate
    the network, after each epoch of training, along :attr:`axis_epoch`.
    The network kept is the one after the epoch with the least error.
    """

    metadata: dict[str, str] = dataclasses.field(default_factory=dict)
    """
    A record of how the network was made, such as the versions of the
    packages it was trained with, which is saved along with it by
    :meth:`save`.
    """

    size_batch: int = dataclasses.field(default=8, kw_only=True)
    """
    The number of frames which are given to the network at once when a
    scene is reconstructed, and the number of elements along the first axis
    of frames of the images which are backprojected at once, which bounds
    the memory that the backprojection takes.
    """

    axis_epoch: ClassVar[str] = "epoch"
    """
    The axis of :attr:`loss_training` and :attr:`loss_validation`.
    """

    version_format: ClassVar[int] = 2
    """
    The version of the format of the files written by :meth:`save`.
    """

    @classmethod
    def _axes(
        cls,
        instrument: ctis.instruments.AbstractInstrument,
        shape: dict[str, int],
        axis_frames: tuple[str, ...] = (),
    ) -> _Axes:
        """
        The roles which the axes of the backprojection of some images play
        for the network, which the scenes of those images share.

        Parameters
        ----------
        instrument
            The instrument which the network is trained for.
        shape
            The axes of the backprojection and their lengths.
        axis_frames
            The axes of the frames of the images, which come first among
            the axes of the batch, in this order.
        """
        shape_ion = instrument._shape_ion

        axis_input = (*instrument._axis_channel, *shape_ion)
        axis_cube = (*instrument.axis_scene_xy, instrument.axis_wavelength)

        for ax in (*axis_input, *axis_cube):
            if ax not in shape:
                raise ValueError(
                    f"the backprojection must vary along {ax!r}, "
                    f"but it only has the axes {tuple(shape)}."
                )

        axis_batch = [ax for ax in axis_frames if ax in shape]
        axis_batch += [
            ax
            for ax in shape
            if ax not in axis_input and ax not in axis_cube and ax not in axis_batch
        ]

        return _Axes(
            batch={ax: shape[ax] for ax in axis_batch},
            input={ax: shape[ax] for ax in axis_input},
            output={ax: shape_ion[ax] for ax in shape_ion},
            cube={ax: shape[ax] for ax in axis_cube},
        )

    @classmethod
    def _cubes(
        cls,
        a: na.AbstractScalar,
        batch: dict[str, int],
        cubes: dict[str, int],
        cube: dict[str, int],
        unit: u.UnitBase,
    ) -> np.ndarray:
        """
        The values of a stack of spectral cubes as the plain array that the
        network takes or gives: the axes of the batch, the cubes, and the
        three axes of each cube.

        Parameters
        ----------
        a
            The values of the cubes.
        batch
            The axes which are flattened into the batch, and their lengths.
        cubes
            The axes which are flattened into the cubes, and their lengths.
        cube
            The axes of each cube, and their lengths.
        unit
            The unit which the values are given in.
        """
        shape = batch | cubes | cube

        a = na.as_named_array(a).broadcast_to(shape)
        a = a.ndarray_aligned(tuple(shape))
        a = u.Quantity(a, copy=False).to_value(unit)

        num_batch = math.prod(batch.values())
        num_cubes = math.prod(cubes.values())

        return np.ascontiguousarray(
            a.reshape(num_batch, num_cubes, *cube.values()),
            dtype=np.float32,
        )

    @classmethod
    def _backprojections(
        cls,
        instrument: ctis.instruments.AbstractInstrument,
        images: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
        unit: u.UnitBase,
        size_chunk: int,
    ) -> tuple[_Axes, np.ndarray, np.ndarray]:
        """
        The backprojections of some images, as the network takes them.

        The results are the roles of the axes of the backprojections, the
        backprojections, each divided by its mean, and those means, which
        the scene of each frame is divided by for the network.

        The images are backprojected a few at a time along their first axis
        of frames, since the backprojection of an instrument can take far
        more memory than its result, such as that of an
        :class:`~ctis.instruments.OptikaInstrument`, which spreads each image
        over every wavelength of its sensor.

        Parameters
        ----------
        instrument
            The instrument which the network is trained for.
        images
            The images to backproject.
        unit
            The unit of the scenes.
        size_chunk
            The number of elements along the first axis of frames of the
            images which are backprojected at once.
        """
        position_images = images.inputs.position
        position_sensor = instrument.coordinates_sensor.position
        if not np.all(position_images == position_sensor):
            raise ValueError(
                "`images.inputs.position` and "
                "`instrument.coordinates_sensor.position` are not equal."
            )

        # the axes of the images beyond those of the channels and the sensor
        axis_own = (*instrument._axis_channel, *instrument.axis_sensor_xy)
        axis_frames = tuple(ax for ax in na.shape(images.outputs) if ax not in axis_own)

        # since the batch is flattened with its first axis outermost, the
        # backprojections of consecutive slices along that axis follow each
        # other in the flattened batch
        if axis_frames:
            axis_chunk = axis_frames[0]
            num_chunk = na.shape(images.outputs)[axis_chunk]
            chunks = [
                images[{axis_chunk: slice(i, i + size_chunk)}]
                for i in range(0, num_chunk, size_chunk)
            ]
        else:
            chunks = [images]

        x = []
        for chunk in chunks:
            backprojected = instrument.backproject(chunk, unit=unit).outputs
            axes = cls._axes(instrument, na.shape(backprojected), axis_frames)
            x.append(
                cls._cubes(
                    a=backprojected,
                    batch=axes.batch,
                    cubes=axes.input,
                    cube=axes.cube,
                    unit=unit,
                )
            )
        x = np.concatenate(x)

        if axis_frames:
            axes.batch[axis_chunk] = num_chunk

        scale = x.mean(axis=(1, 2, 3, 4), keepdims=True, dtype=np.float64)

        if np.any(~(scale > 0)):
            raise ValueError(
                "the backprojection of every frame of the images must have a "
                "positive mean, which the network is given each frame "
                "divided by."
            )

        x = (x / scale).astype(np.float32)

        return axes, x, scale

    @classmethod
    def train(
        cls,
        instrument: ctis.instruments.AbstractInstrument,
        scenes: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
        images: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
        scenes_validation: na.FunctionArray[
            na.SpectralPositionalVectorArray, na.ScalarArray
        ],
        images_validation: na.FunctionArray[
            na.SpectralPositionalVectorArray, na.ScalarArray
        ],
        num_epoch: int = 100,
        size_batch: int = 8,
        learning_rate: float = 1e-3,
        learning_rate_final: None | float = None,
        weight_decay: float = 0,
        norm_gradient: None | float = None,
        patience: None | int = None,
        window: int = 37,
        num_filter: int = 128,
        num_layer: int = 9,
        network: "None | torch.nn.Module" = None,
        shape_crop: None | dict[str, int] = None,
        brightness: float = 1,
        weight_profile: float = 0,
        scale_profile: None | u.Quantity = None,
        path: None | str | pathlib.Path = None,
        seed: None | int = None,
        device: str = "cpu",
        verbose: bool = False,
    ) -> Self:
        """
        Train a network to reconstruct the given scenes from their images.

        The images of the scenes are given without noise, and new noise is
        drawn on them in every epoch, from the variance-to-mean ratio of the
        shot noise and the read noise of the sensor of the instrument, so
        that the network never sees the same noise twice.
        The spectral lines of an instrument which images several must share
        one variance-to-mean ratio in each channel, since the noise is drawn
        on the sum of their images.
        The noise of each pixel is drawn on its own.
        A sensor which spreads the charge of a photon over neighboring pixels
        blurs the image and correlates the noise of neighboring pixels.
        The images given here should hold that blur, since a network trained
        on sharper images than it is used on reconstructs the spectra worse.
        The correlation is not drawn, so a sum of pixels has less noise here
        than on such a sensor.
        The noisy images are backprojected with the sparse matrices of the
        instrument, on `device`.

        The network is validated after each epoch on frames which the caller
        sets aside, with noise that stays the same, and the network kept is
        the one after the epoch whose error on those frames is the least.
        Frames cut from the same observation resemble each other, so the
        frames of validation should come from other observations than
        those of training.

        The error is the mean squared error of the voxels whose truth is
        known: a voxel of a scene which is not a number, such as one which
        was not observed, is left out.
        To it can be added, with `weight_profile`, the squared distance
        between the true and the reconstructed spectrum of each pixel,
        which follows the shift and the width of a spectral line however
        faint the pixel is.

        Parameters
        ----------
        instrument
            The instrument which the network is trained for, which must
            provide its sparse matrices, as the linear instruments do.
        scenes
            The true scenes, evaluated on the coordinates
            :attr:`~ctis.instruments.AbstractInstrument.coordinates_scene`
            of the instrument, with one or more axes of independent frames.
            A voxel whose truth is not known is not a number.
        images
            The images of `scenes` without noise, for example from the
            :meth:`~ctis.instruments.AbstractInstrument.image` method of
            a model of the instrument, with ``noise=False``.
            If the sensor spreads charge over neighboring pixels, they should
            be blurred as the sensor blurs them.
            Must be evaluated on the coordinates
            :attr:`~ctis.instruments.AbstractInstrument.coordinates_sensor`
            of the instrument.
            They are copied unless they are in single precision, in the unit
            of the images of the instrument, with the axes of the frames
            first.
        scenes_validation
            The true scenes of the frames set aside to validate the network,
            like `scenes`.
        images_validation
            The images of `scenes_validation` with noise, as the instrument
            would observe them.
        num_epoch
            The number of passes over the frames of training.
        size_batch
            The number of frames in each step of the optimizer, and in each
            reconstruction by the trained inverter.
        learning_rate
            The learning rate of the Adam optimizer :cite:p:`Kingma2014`.
        learning_rate_final
            The learning rate at the end of the training, which it falls to
            along half a cosine :cite:p:`Loshchilov2016`.
            If :obj:`None`, the learning rate stays the same.
        weight_decay
            The fraction of each weight of the network which a step of the
            optimizer removes for each unit of the learning rate, decoupled
            from the gradient :cite:p:`Loshchilov2017`.
        norm_gradient
            The largest norm that the gradient of the error can have in a
            step of the optimizer, beyond which it is scaled down to this
            norm, which keeps one bad step from undoing the training.
            If :obj:`None`, the gradient is used as it is.
        patience
            The number of epochs in a row without a new least error on the
            frames of validation after which the training stops early.
            If :obj:`None`, the training runs for `num_epoch` epochs.
        window
            The width, in pixels of the scene, of the window of the
            backprojections which the spectrum of each pixel is
            reconstructed from, which must be odd.
            It is not used if `network` is given.
        num_filter
            The number of features of every layer of the network.
            It is not used if `network` is given.
        num_layer
            The number of layers of the network which convolve across the
            field of view, which must be odd.
            It is not used if `network` is given.
        network
            A network to train instead of the one which `window`,
            `num_filter` and `num_layer` describe.
            It takes a tensor with the axes of the batch, the cubes, one for
            each channel and each ion of the scene, the two axes of position
            and the axis of wavelength, and gives one with a cube for each
            ion.
        shape_crop
            The two axes of position of the scene and the number of pixels
            along each of a window of the field of view, placed at random
            in every step, which the network is trained on.
            If :obj:`None`, the network is trained on the whole field.
        brightness
            The largest factor by which each frame is made brighter or
            fainter at random in every step, before its noise is drawn,
            which changes its signal-to-noise ratio.
            One leaves the frames as they are.
        weight_profile
            The weight, in the error, of the squared distance between the
            true and the reconstructed spectrum of each pixel, each
            normalized to a sum of one.
            The distance is the area between the running sums of the two
            spectra, which is the shift of a line that only moved.
            Each pixel counts by its radiance over the sum of its radiance
            and a quarter of the median, over the frames of training, of
            their mean radiance, so that all but the faintest pixels count
            nearly alike.
        scale_profile
            The distance between two spectra which counts as much as one
            unit of the squared error, in the unit of the wavelengths of the
            scene, or of its velocities.
            It must be given if `weight_profile` is not zero.
        path
            A file to save the inverter to each time the error on the frames
            of validation reaches a new minimum, as :meth:`save` does, so
            that a training which is interrupted is not lost.
        seed
            The seed of the random numbers which initialize the network,
            order the frames, and draw the noise, the windows and the
            brightness, for a reproducible training.
            If :obj:`None`, they are different every time.
        device
            The :mod:`torch` device to train the network on,
            such as ``"cpu"`` or ``"cuda"``.
        verbose
            Whether to print the error after each epoch.
        """
        torch = _torch()
        from . import _network, _training

        if brightness < 1:
            raise ValueError(f"`brightness` must be at least one, got {brightness}.")

        if weight_profile and scale_profile is None:
            raise ValueError(
                "`scale_profile` must be given if `weight_profile` is not zero."
            )

        values_scenes = instrument._values_scene(scenes, name="scenes")
        values_images = instrument._values_image(images, integrate=True, name="images")
        values_scenes_validation = instrument._values_scene(
            scenes_validation,
            name="scenes_validation",
        )
        values_images_validation = instrument._values_image(
            images_validation,
            integrate=True,
            name="images_validation",
        )

        unit = na.unit(values_scenes, unit_dimensionless=u.dimensionless_unscaled)

        noise = _training.Noise(instrument, device)

        operators = instrument._operators(None)
        shape_images = operators.shape_images
        shape_voxels = operators.shape_channel | operators.shape_scene
        unit_images = operators.unit_images

        def arrays(
            values_scenes: na.AbstractScalar,
            values_images: na.AbstractScalar,
            name: str,
        ) -> tuple[_Axes, np.ndarray, np.ndarray, np.ndarray]:
            """
            The roles of the axes of some frames, their images with the
            frames first, their scenes as the network gives them, without
            the voxels which are not a number, and which voxels those are.

            Parameters
            ----------
            values_scenes
                The scenes of the frames.
            values_images
                The images of the frames.
            name
                What the error calls the frames.
            """
            shape = na.shape(values_images)
            for ax in shape_images:
                if ax not in shape:
                    raise ValueError(
                        f"`images{name}` must vary along {ax!r}, "
                        f"but it only has the axes {tuple(shape)}."
                    )
            shape_frames = {ax: shape[ax] for ax in shape if ax not in shape_images}
            if not shape_frames.keys().isdisjoint(shape_voxels):
                raise ValueError(
                    f"`images{name}` has the axes {tuple(shape)}, and those of "
                    f"its frames, {tuple(shape_frames)}, cannot be axes of the "
                    f"scene, {tuple(operators.shape_scene)}."
                )

            axes = cls._axes(
                instrument=instrument,
                shape=shape_voxels | shape_frames,
                axis_frames=tuple(shape_frames),
            )

            shape_truth = axes.batch | axes.output | axes.cube
            if set(na.shape(values_scenes)) - set(shape_truth):
                raise ValueError(
                    f"`scenes{name}` has the axes {tuple(na.shape(values_scenes))}, "
                    f"which must be among those of the backprojection of "
                    f"`images{name}`, {tuple(shape_truth)}."
                )

            x = cls._cubes(
                a=values_images,
                batch=axes.batch,
                cubes=dict(),
                cube=shape_images,
                unit=unit_images,
            )
            x = x.reshape((x.shape[0],) + tuple(shape_images.values()))

            y = cls._cubes(
                a=values_scenes,
                batch=axes.batch,
                cubes=axes.output,
                cube=axes.cube,
                unit=unit,
            )
            # a new array, since the cubes can share the memory of the scenes
            mask = np.isfinite(y)
            y = np.where(mask, y, np.float32(0))

            return axes, x, y, mask

        axes, x, y, mask = arrays(values_scenes, values_images, "")
        _, x_validation, y_validation, mask_validation = arrays(
            values_scenes_validation,
            values_images_validation,
            "_validation",
        )

        num_frame = x.shape[0]
        num_frame_validation = x_validation.shape[0]
        if not num_frame or not num_frame_validation:
            raise ValueError(
                f"There must be at least one frame of training and one of "
                f"validation, got {num_frame} and {num_frame_validation}."
            )

        backprojector = _training.Backprojector(
            instrument=instrument,
            unit=unit,
            axes_input=tuple(axes.input),
            axes_cube=tuple(axes.cube),
            device=device,
        )

        # the window of the field of view which each step is trained on
        axis_xy = tuple(axes.cube)[:2]
        size_crop = None
        if shape_crop is not None:
            if set(shape_crop) != set(axis_xy):
                raise ValueError(
                    f"`shape_crop` must give the number of pixels along each of "
                    f"the two axes of position of the scene, {axis_xy}, "
                    f"got {shape_crop}."
                )
            size_crop = tuple(shape_crop[ax] for ax in axis_xy)
            for ax, num in zip(axis_xy, size_crop):
                if not 0 < num <= axes.cube[ax]:
                    raise ValueError(
                        f"`shape_crop` has {num} pixels along {ax!r}, which must "
                        f"be between one and the {axes.cube[ax]} of the scene."
                    )

        # the scenes stay on the host, and each batch is sent to the device
        y = torch.from_numpy(y)
        mask = torch.from_numpy(mask)
        y_validation = torch.from_numpy(y_validation)
        mask_validation = torch.from_numpy(mask_validation)

        # the weight of each pixel in the distance between the spectra, and
        # the distance between the cells along wavelength
        weight = None
        weight_validation = None
        spacing = None
        if weight_profile:
            spacing = cls._spacing(instrument, scale_profile, axes).to(device)

            total, trusted = cls._totals(y, mask)
            means = [float(t[k].mean()) for t, k in zip(total, trusted) if k.any()]
            if not means:
                raise ValueError(
                    "No pixel of `scenes` has a spectrum which the distance "
                    "between the spectra can be measured on."
                )
            reference = 0.25 * float(np.median(means))
            weight = torch.where(trusted, total / (total + reference), 0)

            total, trusted = cls._totals(y_validation, mask_validation)
            weight_validation = torch.where(trusted, total / (total + reference), 0)
            del total, trusted

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)

        if network is None:
            # the network is initialized on the host, from its own random
            # numbers, so that a seed gives the same network on every device
            with torch.random.fork_rng(devices=[]):
                if seed is not None:
                    torch.manual_seed(seed)
                network = _network.WindowNetwork(
                    num_input=math.prod(axes.input.values()),
                    num_output=math.prod(axes.output.values()),
                    num_wavelength=tuple(axes.cube.values())[~0],
                    dilations=_network.dilations(window, num_layer),
                    num_filter=num_filter,
                )
        network = network.to(device)

        if path is not None and cls._architecture(network) is None:
            raise TypeError(
                f"only a network of this package can be saved to `path`, "
                f"got {type(network)}."
            )

        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        scheduler = None
        if learning_rate_final is not None:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epoch * math.ceil(num_frame / size_batch),
                eta_min=learning_rate_final,
            )

        def loss_of(
            prediction: "torch.Tensor",
            y_batch: "torch.Tensor",
            mask_batch: "torch.Tensor",
            weight_batch: "None | torch.Tensor",
        ) -> "torch.Tensor":
            """
            The error of the reconstruction of some frames.

            Parameters
            ----------
            prediction
                The output of the network.
            y_batch
                The true scenes, as the network gives them.
            mask_batch
                Whether the truth of each voxel is known.
            weight_batch
                The weight of each pixel in the distance between the
                spectra, if it is part of the error.
            """
            loss = _training.loss_squared(prediction, y_batch, mask_batch)
            if weight_batch is not None:
                loss = loss + weight_profile * _training.loss_profile(
                    prediction=prediction,
                    truth=y_batch,
                    mask=mask_batch,
                    weight=weight_batch,
                    spacing=spacing,
                )
            return loss

        # the frames of validation keep the noise they were given with, and
        # are scored one at a time, so that their error does not depend on
        # the size of the batch
        batches_validation = []
        with torch.no_grad():
            for i in range(num_frame_validation):
                batch = slice(i, i + 1)
                # a copy, since the images can be an array which is not
                # writable, which a tensor cannot share
                x_batch = torch.from_numpy(np.array(x_validation[batch])).to(device)
                x_batch, scale = backprojector(x_batch)
                scale = scale.cpu()
                batches_validation.append(
                    (
                        x_batch.cpu(),
                        y_validation[batch] / scale,
                        mask_validation[batch],
                        None if weight_validation is None else weight_validation[batch],
                    )
                )

        metadata = dict(
            date=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ctis=importlib.metadata.version("ctis"),
            torch=str(torch.__version__),
            num_frame_training=str(num_frame),
            num_frame_validation=str(num_frame_validation),
            num_epoch=str(num_epoch),
            size_batch=str(size_batch),
            learning_rate=str(learning_rate),
            learning_rate_final=str(learning_rate_final),
            weight_decay=str(weight_decay),
            norm_gradient=str(norm_gradient),
            patience=str(patience),
            shape_crop=str(shape_crop),
            brightness=str(brightness),
            weight_profile=str(weight_profile),
            scale_profile=str(scale_profile),
            seed=str(seed),
        )

        loss_training = []
        loss_validation = []
        loss_best = np.inf
        state_best = None
        epoch_best = 0

        def inverter() -> Self:
            """The inverter of the network as it is, with the errors so far."""
            return cls(
                instrument=instrument,
                network=network,
                unit=unit,
                loss_training=na.ScalarArray(np.array(loss_training), cls.axis_epoch),
                loss_validation=na.ScalarArray(
                    np.array(loss_validation), cls.axis_epoch
                ),
                metadata=metadata | dict(epoch_best=str(epoch_best)),
                size_batch=size_batch,
            )

        for epoch in range(num_epoch):
            network.train()
            total = 0.0
            index = rng.permutation(num_frame)
            for i in range(0, num_frame, size_batch):
                batch = np.sort(index[i : i + size_batch])
                with torch.no_grad():
                    x_batch = torch.from_numpy(x[batch]).to(device)
                    y_batch = y[batch].to(device)
                    mask_batch = mask[batch].to(device)
                    weight_batch = None if weight is None else weight[batch].to(device)

                    # each frame brighter or fainter by a random factor
                    if brightness != 1:
                        log = np.log(brightness)
                        factor = np.exp(rng.uniform(-log, log, size=len(batch)))
                        factor = torch.from_numpy(factor.astype(np.float32)).to(device)
                        x_batch = x_batch * factor.reshape(
                            (-1,) + (1,) * (x_batch.ndim - 1)
                        )
                        y_batch = y_batch * factor.reshape(-1, 1, 1, 1, 1)

                    x_batch = noise(x_batch, generator)
                    x_batch, scale = backprojector(x_batch)
                    y_batch = y_batch / scale

                    # a random window of the field of view
                    if size_crop is not None:
                        i_x = rng.integers(0, x_batch.shape[2] - size_crop[0] + 1)
                        i_y = rng.integers(0, x_batch.shape[3] - size_crop[1] + 1)
                        crop = (
                            slice(None),
                            slice(None),
                            slice(i_x, i_x + size_crop[0]),
                            slice(i_y, i_y + size_crop[1]),
                        )
                        x_batch = x_batch[crop]
                        y_batch = y_batch[crop]
                        mask_batch = mask_batch[crop]
                        if weight_batch is not None:
                            weight_batch = weight_batch[crop]

                loss = loss_of(network(x_batch), y_batch, mask_batch, weight_batch)
                optimizer.zero_grad()
                loss.backward()
                if norm_gradient is not None:
                    torch.nn.utils.clip_grad_norm_(
                        network.parameters(),
                        max_norm=norm_gradient,
                    )
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                total += loss.item() * len(batch)
            loss_training.append(total / num_frame)

            network.eval()
            total = 0.0
            with torch.no_grad():
                for batch in batches_validation:
                    x_batch, y_batch, mask_batch, weight_batch = (
                        None if a is None else a.to(device) for a in batch
                    )
                    loss = loss_of(network(x_batch), y_batch, mask_batch, weight_batch)
                    total += loss.item()
            loss_validation.append(total / num_frame_validation)

            if verbose:  # pragma: nocover
                print(
                    f"epoch {epoch}: "
                    f"training loss {loss_training[-1]:.4g}, "
                    f"validation loss {loss_validation[-1]:.4g}"
                )

            if loss_validation[-1] < loss_best:
                loss_best = loss_validation[-1]
                epoch_best = epoch
                state_best = {
                    k: v.detach().clone() for k, v in network.state_dict().items()
                }
                if path is not None:
                    inverter().save(path)

            if patience is not None and epoch - epoch_best >= patience:
                break

        if state_best is not None:
            network.load_state_dict(state_best)
        network.eval()

        return inverter()

    @classmethod
    def _totals(
        cls,
        truth: "torch.Tensor",
        mask: "torch.Tensor",
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """
        The radiance of every pixel of some scenes and whether its spectrum
        can be trusted, a few frames at a time, to bound the memory.

        Parameters
        ----------
        truth
            The true scenes, with the frames first and the wavelength last.
        mask
            Whether the truth of each voxel is known.
        """
        torch = _torch()
        from . import _training

        total = []
        trusted = []
        for i in range(0, len(truth), 64):
            a, b = _training.totals(truth[i : i + 64], mask[i : i + 64])
            total.append(a)
            trusted.append(b)
        return torch.cat(total), torch.cat(trusted)

    @classmethod
    def _spacing(
        cls,
        instrument: ctis.instruments.AbstractInstrument,
        scale: u.Quantity,
        axes: _Axes,
    ) -> "torch.Tensor":
        """
        The distance between the centers of neighboring cells of the scene
        along wavelength, in units of a given distance, as a tensor which
        broadcasts against the cubes that the network gives without their
        last wavelength.

        Parameters
        ----------
        instrument
            The instrument which the network is trained for.
        scale
            The distance which counts as one, in the unit of the wavelengths
            of the scene, or of its velocities.
        axes
            The roles of the axes of the scenes.
        """
        torch = _torch()

        coordinates = instrument.coordinates_scene
        axis_wavelength = instrument.axis_wavelength

        unit = u.Quantity(scale).unit
        if unit.is_equivalent(u.AA):
            vertices = coordinates.wavelength
        elif unit.is_equivalent(u.km / u.s) and hasattr(coordinates, "velocity"):
            vertices = coordinates.velocity
        else:
            raise ValueError(
                f"`scale_profile` must be in the unit of the wavelengths of "
                f"the scene, or of its velocities if it has them, got {unit}."
            )

        vertices = na.as_named_array(vertices)
        shape = axes.output | {axis_wavelength: axes.cube[axis_wavelength] + 1}
        if set(vertices.shape) - set(shape):
            raise ValueError(
                f"The distance between the spectra needs the wavelengths of "
                f"the scene to vary along {tuple(shape)} alone, but they have "
                f"the axes {tuple(vertices.shape)}."
            )
        vertices = vertices.broadcast_to(shape).ndarray_aligned(tuple(shape))
        vertices = u.Quantity(vertices, copy=False).to_value(unit)
        vertices = vertices.reshape(-1, vertices.shape[~0])

        width = np.abs(np.diff(vertices, axis=~0))
        spacing = (width[..., :-1] + width[..., 1:]) / 2
        spacing = spacing / u.Quantity(scale).value

        spacing = spacing.reshape(spacing.shape[0], 1, 1, spacing.shape[~0])

        return torch.from_numpy(spacing.astype(np.float32))

    @classmethod
    def _architecture(cls, network: "torch.nn.Module") -> None | str:
        """
        The name which a network of this package is saved under, or
        :obj:`None` for any other network.

        Parameters
        ----------
        network
            The network.
        """
        from . import _network

        for name, architecture in _network.architectures.items():
            if type(network) is architecture:
                return name
        return None

    def __call__(
        self,
        images: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray],
        **kwargs,
    ) -> InversionResult:
        """
        Reconstruct a scene using the observed images.

        Parameters
        ----------
        images
            The observed images used to calculate the reconstruction.
            Must be evaluated on the same position coordinates as
            :attr:`~ctis.instruments.AbstractInstrument.coordinates_sensor`
            attribute of :attr:`instrument`.
            Any axes beyond those of the channels and the sensor are those of
            independent frames, each of which is reconstructed on its own.
        kwargs
            Unused, for compatibility with the other inverters.
        """
        torch = _torch()

        instrument = self.instrument
        network = self.network
        unit = self.unit

        axes, x, scale = self._backprojections(
            instrument, images, unit, self.size_batch
        )

        device = next(network.parameters()).device

        network.eval()
        y = []
        with torch.no_grad():
            for i in range(0, x.shape[0], self.size_batch):
                x_batch = torch.from_numpy(x[i : i + self.size_batch]).to(device)
                y.append(network(x_batch).cpu().numpy())
        y = np.concatenate(y) * scale

        shape = axes.batch | axes.output | axes.cube

        solution = na.ScalarArray(
            ndarray=y.reshape(tuple(shape.values())) << unit,
            axes=tuple(shape),
        )

        return InversionResult(
            solution=na.FunctionArray(
                inputs=instrument.coordinates_scene,
                outputs=solution,
            ),
            success=True,
            images=images,
            inverter=self,
            message="",
        )

    def save(self, path: str | pathlib.Path) -> None:
        """
        Save the trained network to a file, along with the unit of its scenes,
        its errors during training, and :attr:`metadata`, so that it can be
        loaded again with :meth:`load`.

        The instrument is not saved, and must be given to :meth:`load`.

        The file is written with :func:`torch.save`, and holds only tensors,
        numbers, and strings, so it can be loaded without running any code
        from it.

        Parameters
        ----------
        path
            The file to write.
        """
        torch = _torch()

        network = self.network
        architecture = self._architecture(network)
        if architecture is None:
            raise TypeError(
                f"only a network of this package can be saved, " f"got {type(network)}."
            )

        state = {k: v.detach().cpu() for k, v in network.state_dict().items()}

        # a subclass of a string, such as `torch.__version__`, could not be
        # loaded without running code from the file, so they are copied
        # into plain strings
        metadata = self.metadata
        if not all(isinstance(v, str) for v in (*metadata, *metadata.values())):
            raise TypeError(
                f"the keys and values of `metadata` must be strings, "
                f"got {metadata}."
            )
        metadata = {str(k): str(v) for k, v in metadata.items()}

        def losses(a: None | na.AbstractScalar) -> None | list[float]:
            """
            The errors after each epoch, as a list.

            Parameters
            ----------
            a
                The errors along :attr:`axis_epoch`, if there are any.
            """
            if a is None:
                return None
            return na.as_named_array(a).ndarray_aligned((self.axis_epoch,)).tolist()

        torch.save(
            dict(
                version_format=self.version_format,
                architecture=architecture,
                config=network.config,
                state=state,
                unit=self.unit.to_string(),
                loss_training=losses(self.loss_training),
                loss_validation=losses(self.loss_validation),
                metadata=metadata,
                size_batch=self.size_batch,
            ),
            path,
        )

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path,
        instrument: ctis.instruments.AbstractInstrument,
        device: str = "cpu",
    ) -> Self:
        """
        Load a network saved by :meth:`save`.

        Parameters
        ----------
        path
            The file to read.
        instrument
            The instrument which the network was trained for.
            The file does not hold the instrument, so it is only checked to
            have as many channels and ions as the network expects.
        device
            The :mod:`torch` device to load the network onto,
            such as ``"cpu"`` or ``"cuda"``.
        """
        torch = _torch()
        from . import _network

        saved = torch.load(path, map_location=device, weights_only=True)

        version_format = saved["version_format"]
        if version_format not in (1, cls.version_format):
            raise ValueError(
                f"the file was written in version {version_format} of the "
                f"format, but this version of ctis reads up to version "
                f"{cls.version_format}."
            )

        # the first version of the format only held U-Nets
        architecture = saved.get("architecture", "unet")
        if architecture not in _network.architectures:
            raise ValueError(
                f"the file holds a network of the kind {architecture!r}, but "
                f"this version of ctis only knows "
                f"{tuple(_network.architectures)}."
            )

        config = saved["config"]

        num_output = math.prod(instrument._shape_ion.values())
        num_input = instrument.num_channel * num_output
        if (config["num_input"], config["num_output"]) != (num_input, num_output):
            raise ValueError(
                f"the network takes {config['num_input']} cubes and gives "
                f"{config['num_output']}, but the instrument has "
                f"{instrument.num_channel} channels and {num_output} ions, "
                f"so it needs one which takes {num_input} and gives "
                f"{num_output}."
            )

        network = _network.architectures[architecture](**config)
        network.load_state_dict(saved["state"])
        network = network.to(device)
        network.eval()

        def losses(a: None | list[float]) -> None | na.ScalarArray:
            """
            The errors after each epoch, as an array along :attr:`axis_epoch`.

            Parameters
            ----------
            a
                The errors as a list, if there are any.
            """
            if a is None:
                return None
            return na.ScalarArray(np.array(a), cls.axis_epoch)

        return cls(
            instrument=instrument,
            network=network,
            unit=u.Unit(saved["unit"]),
            loss_training=losses(saved["loss_training"]),
            loss_validation=losses(saved["loss_validation"]),
            metadata=saved["metadata"],
            size_batch=saved["size_batch"],
        )
