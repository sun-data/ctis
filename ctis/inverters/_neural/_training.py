"""
The parts of the training of
:class:`~ctis.inverters.NeuralNetworkInverter` which act on tensors.

This module imports :mod:`torch`, which is an optional dependency of
:mod:`ctis`, so it is only imported once a network is trained.
"""

import math
import numpy as np
import astropy.units as u
import named_arrays as na
import torch
import ctis

__all__ = [
    "Backprojector",
    "Noise",
    "loss_squared",
    "totals",
    "loss_profile",
]


def _operators(
    instrument: "ctis.instruments.AbstractInstrument",
) -> "ctis.instruments._operators.Operators":
    """
    An instrument as a pair of sparse matrices, in the precision that the
    instrument keeps them in, so that they are not assembled again.

    Parameters
    ----------
    instrument
        The instrument which the network is trained for.
    """
    operators = instrument._operators(None)
    if operators is None:
        reason = instrument._operators_reason(None)
        raise ValueError(
            f"A network is trained on its instrument as a pair of sparse "
            f"matrices, which this instrument does not provide: {reason}."
        )
    return operators


class Backprojector:
    """
    The backprojection of an instrument on tensors, computed with its sparse
    matrices on the device that a network is trained on, and laid out and
    normalized as the network of a
    :class:`~ctis.inverters.NeuralNetworkInverter` takes it.

    It gives what
    :meth:`~ctis.instruments.AbstractInstrument.backproject` gives, in the
    unit of the scenes, without the cost of the named arrays, which matters
    when new images are backprojected in every step of the training.
    """

    def __init__(
        self,
        instrument: "ctis.instruments.AbstractInstrument",
        unit: u.UnitBase,
        axes_input: tuple[str, ...],
        axes_cube: tuple[str, ...],
        device: str,
    ) -> None:
        """
        Parameters
        ----------
        instrument
            The instrument which the network is trained for.
        unit
            The unit of the scenes.
        axes_input
            The axes of the channels and of the ions of the scene, which are
            flattened into the cubes that the network takes, in this order.
        axes_cube
            The axes of each cube: the two axes of position and the axis of
            wavelength of the scene.
        device
            The :mod:`torch` device which the tensors are on.
            The matrices are applied there if it is ``"cuda"``, and on the
            host otherwise.
        """
        operators = _operators(instrument)

        shape_images = operators.shape_images
        shape_voxels = operators.shape_channel | operators.shape_scene

        # the matrices give the backprojection of the instrument divided by
        # a factor for each channel and voxel, which also holds the unit that
        # the instrument is asked for, so it is measured with images which
        # light every voxel that any pixel can
        ones = np.ones(tuple(shape_images.values()), dtype=operators.dtype)
        expected = instrument.backproject(
            na.ScalarArray(ones << operators.unit_images, axes=tuple(shape_images)),
            unit=unit,
        ).outputs
        expected = na.as_named_array(expected).broadcast_to(shape_voxels)
        expected = expected.ndarray_aligned(tuple(shape_voxels))
        expected = u.Quantity(expected, copy=False).to_value(unit)
        plain = operators.backproject(ones[..., np.newaxis])[..., 0]
        factor = np.divide(
            expected,
            plain,
            out=np.zeros(plain.shape, dtype=np.float64),
            where=plain > 0,
        )

        # from the channels and the scene to the cubes of the network
        axes = tuple(shape_voxels)
        order = tuple(axes.index(ax) for ax in (*axes_input, *axes_cube))

        self.operators = operators
        self.device = device
        self.on_device = device == "cuda"
        self.shape_images = tuple(shape_images.values())
        self.shape_voxels = tuple(shape_voxels.values())
        self.order = (0, *(1 + i for i in order))
        self.num_cubes = math.prod(shape_voxels[ax] for ax in axes_input)
        self.shape_cube = tuple(shape_voxels[ax] for ax in axes_cube)
        self.factor = torch.from_numpy(factor.astype(np.float32)).to(device)

        if self.on_device:  # pragma: nocover
            self._to_device()

    def _to_device(self) -> None:  # pragma: nocover
        """
        Send the matrix of the backprojection, and what is applied around
        it, to the device.
        """
        operators = self.operators
        device = self.device

        self.backward = operators.backward.to("cuda")

        # the images as the matrix takes them, with one element along the
        # spectral lines and the wavelengths, which it spreads them over
        shape_input = tuple(self.backward.shape_input)
        num_axis_channel = len(operators.shape_channel)
        shape = shape_input[:num_axis_channel]
        shape = shape + (1,) * (len(shape_input) - num_axis_channel - 2)
        self.shape_input = shape + shape_input[~1:]

        self.where = None
        if operators.where is not None:
            # a copy, since a tensor cannot share an array which is not
            # writable, as one which is broadcast is not
            where = np.broadcast_to(operators.where, self.shape_images)
            where = np.array(where).reshape(self.shape_input)
            self.where = torch.from_numpy(where).to(device)

        self.index_line = None
        if operators.index_line is not None:
            blend = operators.blend
            if blend is None:
                blend = np.ones(operators.num_line)
            index_line = np.asarray(operators.index_line, dtype=np.int64)
            self.index_line = torch.from_numpy(index_line).to(device)
            self.blend = torch.from_numpy(np.asarray(blend, dtype=np.float64))
            self.blend = self.blend.to(device)

    def _plain(self, images: torch.Tensor) -> torch.Tensor:
        """
        The backprojection of each frame as the matrices give it, before any
        factor: the frames, then the axes of the channels and of the scene.

        Parameters
        ----------
        images
            The images, with the frames first and then the axes of the
            images.
        """
        if self.on_device:  # pragma: nocover
            return self._plain_device(images)

        operators = self.operators

        values = np.moveaxis(images.cpu().numpy(), 0, ~0)
        values = np.ascontiguousarray(values, dtype=operators.dtype)
        result = np.moveaxis(operators.backproject(values), ~0, 0)
        result = np.ascontiguousarray(result, dtype=np.float32)

        return torch.from_numpy(result).to(self.device)

    def _plain_device(self, images: torch.Tensor) -> torch.Tensor:  # pragma: nocover
        """
        :meth:`_plain` on the device, which follows the backprojection of
        the sparse matrices on the host step by step.

        Parameters
        ----------
        images
            The images, with the frames first and then the axes of the
            images.
        """
        operators = self.operators
        num_frame = images.shape[0]

        values = images.reshape((num_frame,) + self.shape_input)

        # the pixels which the instrument does not model hold nothing
        if self.where is not None:
            values = torch.where(self.where, values, 0)

        result = self.backward(values)

        # the backprojection of each ion, the sum of those of its lines,
        # each times its weight
        if self.index_line is not None:
            num_channel = operators.num_channel
            num_line = operators.num_line
            shape_voxel = tuple(result.shape[~2:])
            result = result.reshape((num_frame, num_channel, num_line) + shape_voxel)
            blend = self.blend.to(result.dtype).reshape(1, 1, num_line, 1, 1, 1)
            combined = torch.zeros(
                (num_frame, num_channel, operators.num_ion) + shape_voxel,
                dtype=result.dtype,
                device=result.device,
            )
            combined.index_add_(2, self.index_line, result * blend)
            result = combined

        return result.reshape((num_frame,) + self.shape_voxels).float()

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The backprojection of each frame, as the cubes which the network
        takes, divided by its mean, and those means, which the scene of each
        frame is divided by for the network.

        Parameters
        ----------
        images
            The images, with the frames first and then the axes of the
            images, in the unit of the images of the instrument.
        """
        num_frame = images.shape[0]

        x = self._plain(images) * self.factor
        x = x.permute(self.order)
        x = x.reshape((num_frame, self.num_cubes) + self.shape_cube)

        scale = x.mean(dim=(1, 2, 3, 4), keepdim=True)

        if not bool(torch.all(scale > 0)):
            raise ValueError(
                "the backprojection of every frame of the images must have a "
                "positive mean, which the network is given each frame "
                "divided by."
            )

        return x / scale, scale


class Noise:
    """
    The noise of the sensor of an instrument, drawn on tensors of images
    without noise, from what the sparse matrices of the instrument hold:
    the variance-to-mean ratio of the shot noise of each channel, the
    variance of the read noise, and the pixels which the instrument models.

    The shot noise is a Poisson variable with the mean of the image,
    scaled so that its variance is the mean times the variance-to-mean
    ratio, and the read noise is normal.
    """

    def __init__(
        self,
        instrument: "ctis.instruments.AbstractInstrument",
        device: str,
    ) -> None:
        """
        Parameters
        ----------
        instrument
            The instrument which the network is trained for.
        device
            The :mod:`torch` device which the tensors are on.
        """
        operators = _operators(instrument)

        shape_channel = tuple(operators.shape_channel.values())
        shape_line = tuple(operators.shape_line.values())
        shape_images = tuple(operators.shape_images.values())

        # the variance of an image of several lines follows from the image
        # alone only if every line has the same ratio
        vmr = np.broadcast_to(operators.vmr, shape_channel + shape_line)
        vmr = vmr.reshape(shape_channel + (-1,))
        if not np.all(vmr == vmr[..., :1]):
            raise ValueError(
                "The noise of images without noise is drawn from their sum "
                "over the spectral lines, which needs every line of a channel "
                "to have the same variance-to-mean ratio, and those of this "
                "instrument differ."
            )
        vmr = vmr[..., 0].reshape(shape_channel + (1, 1))

        sigma_read = np.sqrt(operators.variance_read)

        self.vmr = torch.from_numpy(vmr.astype(np.float32)).to(device)
        self.sigma_read = torch.from_numpy(sigma_read.astype(np.float32)).to(device)

        self.where = None
        if operators.where is not None:
            # a copy, since a tensor cannot share an array which is not
            # writable, as one which is broadcast is not
            where = np.broadcast_to(operators.where, shape_images)
            self.where = torch.from_numpy(np.array(where)).to(device)

    def __call__(
        self,
        expected: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """
        A realization of the noise on images without noise.

        Parameters
        ----------
        expected
            The images without noise, with the frames first and then the
            axes of the images, in the unit of the images of the instrument.
        generator
            The source of the random numbers, on the device of the images.
        """
        vmr = self.vmr
        noisy = vmr > 0

        # the number of quanta, each of which adds the ratio to the image
        rate = expected.clamp(min=0) / torch.where(noisy, vmr, 1)
        rate = torch.where(noisy, rate, 0)
        shot = torch.poisson(rate, generator=generator) * vmr
        result = torch.where(noisy, shot, expected)

        read = torch.randn(
            expected.shape,
            generator=generator,
            device=expected.device,
            dtype=expected.dtype,
        )
        result = result + read * self.sigma_read

        # a pixel which the instrument does not model has neither light nor
        # noise
        if self.where is not None:
            result = torch.where(self.where, result, 0)

        return result


def loss_squared(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    The mean squared error of the voxels whose truth is known.

    Parameters
    ----------
    prediction
        The output of the network.
    truth
        The true scenes, as the network gives them.
    mask
        Whether the truth of each voxel is known.
    """
    mask = mask.to(prediction.dtype)
    return ((prediction - truth) ** 2 * mask).sum() / mask.sum().clamp(min=1)


def totals(
    truth: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The radiance of every pixel of some scenes, summed over the wavelengths
    whose truth is known, and whether its spectrum can be trusted as the
    shape of a spectral line.

    A pixel is trusted if some of its truth is known, if its radiance is
    positive, and if the running sum of its spectrum stays within half of
    its radiance of the range from nothing to all of it, which a spectrum
    that is mostly noise around zero does not.

    Parameters
    ----------
    truth
        The true scenes, with the wavelength along the last axis.
    mask
        Whether the truth of each voxel is known.
    """
    mask = mask.to(truth.dtype)
    f = truth * mask
    total = f.sum(-1)
    cumulative = torch.cumsum(f, -1)[..., :-1]
    cumulative = cumulative / torch.where(total > 0, total, 1)[..., None]
    trusted = (mask.sum(-1) > 0) & (total > 0)
    if cumulative.shape[-1]:
        trusted = trusted & (cumulative.amin(-1) >= -0.5) & (cumulative.amax(-1) <= 1.5)
    return total, trusted


def loss_profile(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    spacing: torch.Tensor,
) -> torch.Tensor:
    """
    The weighted mean, over the pixels, of the squared distance between the
    true and the reconstructed spectrum of each pixel, each normalized to a
    sum of one over the wavelengths whose truth is known.

    The distance is the area between the running sums of the two normalized
    spectra, the Wasserstein distance, which is the shift of a line that
    only moved, and grows smoothly with a change of its width or its wings.

    Parameters
    ----------
    prediction
        The output of the network, with the wavelength along the last axis.
    truth
        The true scenes, as the network gives them.
    mask
        Whether the truth of each voxel is known.
    weight
        The weight of each pixel, which is zero for a pixel whose spectrum
        is not trusted, see :func:`totals`.
    spacing
        The distance between the centers of neighboring cells along
        wavelength, in units of the distance which counts as one unit of
        the loss, which broadcasts against the cubes without their last
        wavelength.
    """
    mask = mask.to(prediction.dtype)

    with torch.no_grad():
        f_truth = truth * mask
        total = f_truth.sum(-1)
        counted = weight > 0
        cumulative_truth = torch.cumsum(f_truth, -1)[..., :-1]
        cumulative_truth = cumulative_truth / torch.where(counted, total, 1)[..., None]
        cumulative_truth = torch.where(
            counted[..., None],
            cumulative_truth.clamp(0, 1),
            0,
        )

    f = prediction * mask
    cumulative = torch.cumsum(f, -1)[..., :-1]
    cumulative = cumulative / f.sum(-1, keepdim=True).clamp(min=1e-30)

    distance = ((cumulative - cumulative_truth).abs() * spacing).sum(-1)

    return (weight * distance**2).sum() / weight.sum().clamp(min=1e-12)
