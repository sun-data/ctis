"""
The convolutional neural networks which
:class:`~ctis.inverters.NeuralNetworkInverter` trains.

This module imports :mod:`torch`, which is an optional dependency of
:mod:`ctis`, so it is only imported once a network is built.
"""

import torch

__all__ = [
    "UNet",
    "WindowNetwork",
    "architectures",
    "dilations",
]


class _Block(torch.nn.Sequential):
    """
    Two convolutions of a :class:`UNet` at one resolution, each followed by
    a leaky rectifier.
    """

    def __init__(
        self,
        num_input: int,
        num_output: int,
        slope: float,
    ) -> None:
        """
        Parameters
        ----------
        num_input
            The number of channels which the block takes.
        num_output
            The number of channels which the block gives.
        slope
            The slope of the leaky rectifiers for negative values.
        """
        super().__init__(
            torch.nn.Conv3d(num_input, num_output, kernel_size=3, padding=1),
            torch.nn.LeakyReLU(slope),
            torch.nn.Conv3d(num_output, num_output, kernel_size=3, padding=1),
            torch.nn.LeakyReLU(slope),
        )


class UNet(torch.nn.Module):
    """
    A three-dimensional U-Net :cite:p:`Ronneberger2015`, which maps a stack of
    spectral cubes onto another stack of spectral cubes of the same size.

    Each level of the encoder halves the resolution along all three axes, so
    that the deepest level sees the whole field of view of a CTIS, across
    which a channel spreads the light of one voxel when it is backprojected.
    The input is padded with zeros up to a multiple of the factor by which it
    is shrunk, and the padding is cropped from the output.

    The output passes through a softplus, so that the radiance of the
    reconstructed scene is positive.
    """

    def __init__(
        self,
        num_input: int,
        num_output: int,
        num_filter: int,
        num_level: int,
        slope: float = 0.1,
    ) -> None:
        """
        Parameters
        ----------
        num_input
            The number of cubes in the input, one for each channel of the CTIS
            and each ion of its scene.
        num_output
            The number of cubes in the output, one for each ion of the scene.
        num_filter
            The number of filters at the first level, which doubles at each
            level after it.
        num_level
            The number of levels of the encoder, each of which halves the
            resolution.
        slope
            The slope of the leaky rectifiers for negative values.
        """
        super().__init__()

        self.num_input = num_input
        self.num_output = num_output
        self.num_filter = num_filter
        self.num_level = num_level
        self.slope = slope

        width = [num_filter * 2**i for i in range(num_level + 1)]

        self.encoders = torch.nn.ModuleList(
            _Block(num_input if i == 0 else width[i - 1], width[i], slope)
            for i in range(num_level)
        )
        self.bottom = _Block(width[num_level - 1], width[num_level], slope)
        self.upsamplers = torch.nn.ModuleList(
            torch.nn.ConvTranspose3d(width[i + 1], width[i], kernel_size=2, stride=2)
            for i in reversed(range(num_level))
        )
        self.decoders = torch.nn.ModuleList(
            _Block(2 * width[i], width[i], slope) for i in reversed(range(num_level))
        )
        self.head = torch.nn.Conv3d(width[0], num_output, kernel_size=1)

    @property
    def config(self) -> dict[str, int | float]:
        """
        The arguments which build a network of the same shape as this one.
        """
        return dict(
            num_input=self.num_input,
            num_output=self.num_output,
            num_filter=self.num_filter,
            num_level=self.num_level,
            slope=self.slope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map a batch of input cubes onto a batch of output cubes.

        Parameters
        ----------
        x
            The input cubes, with the axes of the batch, the cubes, and the
            three axes of each cube.
        """
        size = x.shape[2:]
        multiple = 2**self.num_level

        # torch pads the last axis first
        padding = []
        for n in reversed(size):
            padding += [0, -n % multiple]
        x = torch.nn.functional.pad(x, padding)

        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = torch.nn.functional.max_pool3d(x, kernel_size=2)

        x = self.bottom(x)

        for upsampler, decoder, skip in zip(
            self.upsamplers,
            self.decoders,
            reversed(skips),
        ):
            x = upsampler(x)
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        x = self.head(x)

        x = x[..., : size[0], : size[1], : size[2]]

        return torch.nn.functional.softplus(x)


def dilations(window: int, num_layer: int) -> tuple[int, ...]:
    """
    The dilation of each layer of a :class:`WindowNetwork` which gives each
    pixel from a window of the given width.

    A layer with a dilation of :math:`d` reaches :math:`d` pixels further on
    every side than the layer before it, so the dilations add up to half of
    the window, less its middle pixel.
    That reach is shared between the layers as evenly as it can be, with
    the later layers reaching further, and a layer with a dilation of zero
    is a kernel of one pixel.

    No layer is given a dilation wider than what the layers before it see,
    so that the window has no pixel which the network skips.

    Parameters
    ----------
    window
        The width of the window, in pixels, which must be odd.
    num_layer
        The number of layers, which must be odd: the first layer, and two
        for each block after it.
    """
    if window < 1 or window % 2 != 1:
        raise ValueError(f"`window` must be odd and positive, got {window}.")
    if num_layer < 1 or num_layer % 2 != 1:
        raise ValueError(f"`num_layer` must be odd and positive, got {num_layer}.")

    reach = (window - 1) // 2
    result = []
    for i in range(num_layer):
        seen = 1 + 2 * sum(result)
        dilation = min(seen, reach // (num_layer - i))
        result.append(dilation)
        reach -= dilation

    if reach:
        raise ValueError(
            f"a window of {window} pixels is too wide for {num_layer} layers, "
            f"which see {1 + 2 * sum(result)} pixels at most without skipping "
            f"any."
        )

    return tuple(result)


def _convolution(num_input: int, num_output: int, dilation: int) -> torch.nn.Conv2d:
    """
    A convolution across the field of view which keeps its size.

    Parameters
    ----------
    num_input
        The number of features which the convolution takes.
    num_output
        The number of features which it gives.
    dilation
        The distance between the pixels of its kernel of three by three, or
        zero for a kernel of one pixel.
    """
    if dilation == 0:
        return torch.nn.Conv2d(num_input, num_output, kernel_size=1)
    return torch.nn.Conv2d(
        num_input,
        num_output,
        kernel_size=3,
        dilation=dilation,
        padding=dilation,
    )


class _BlockWindow(torch.nn.Module):
    """
    Two convolutions of a :class:`WindowNetwork`, each after a leaky
    rectifier, added to their input.
    """

    def __init__(
        self,
        num_filter: int,
        dilations: tuple[int, int],
        slope: float,
    ) -> None:
        """
        Parameters
        ----------
        num_filter
            The number of features which the block takes and gives.
        dilations
            The dilation of each of the two convolutions.
        slope
            The slope of the leaky rectifiers for negative values.
        """
        super().__init__()
        self.first = _convolution(num_filter, num_filter, dilations[0])
        self.second = _convolution(num_filter, num_filter, dilations[1])
        self.rectifier = torch.nn.LeakyReLU(slope)

        # the block starts as the identity
        torch.nn.init.zeros_(self.second.weight)
        torch.nn.init.zeros_(self.second.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        The input plus what the two convolutions make of it.

        Parameters
        ----------
        x
            The features, with the axes of the batch, the features, and the
            two axes of the field of view.
        """
        return x + self.second(self.rectifier(self.first(self.rectifier(x))))


class WindowNetwork(torch.nn.Module):
    """
    A network which gives the spectrum of each pixel of a scene from a
    window of the backprojections around that pixel, and maps a stack of
    spectral cubes onto another stack of spectral cubes of the same size.

    It convolves along the two axes of position alone, at the full
    resolution: the wavelengths of every input cube are the features of a
    pixel, and the same small network at each pixel gives the whole spectrum
    of that pixel, for every output cube.
    Nothing is pooled, so each pixel of the output is the same function of
    the window around it, wherever the pixel is, and the width of the window,
    :attr:`window`, is set by the dilations of the layers alone.
    Beyond the edges of the field of view, the window is filled with zeros.

    The network only fits cubes with the number of wavelengths it was built
    for.

    The output passes through a softplus, so that the radiance of the
    reconstructed scene is positive.
    """

    def __init__(
        self,
        num_input: int,
        num_output: int,
        num_wavelength: int,
        dilations: tuple[int, ...],
        num_filter: int,
        slope: float = 0.1,
    ) -> None:
        """
        Parameters
        ----------
        num_input
            The number of cubes in the input, one for each channel of the CTIS
            and each ion of its scene.
        num_output
            The number of cubes in the output, one for each ion of the scene.
        num_wavelength
            The number of wavelengths of each cube.
        dilations
            The dilation of each layer, see :func:`dilations`: the first
            layer, and two for each block after it.
            Zero is a kernel of one pixel.
        num_filter
            The number of features of every layer.
        slope
            The slope of the leaky rectifiers for negative values.
        """
        super().__init__()

        dilations = tuple(int(d) for d in dilations)
        if len(dilations) % 2 != 1:
            raise ValueError(
                f"`dilations` must hold one dilation for the first layer and "
                f"two for each block, got {dilations}."
            )

        self.num_input = num_input
        self.num_output = num_output
        self.num_wavelength = num_wavelength
        self.dilations = dilations
        self.num_filter = num_filter
        self.slope = slope

        self.stem = _convolution(num_input * num_wavelength, num_filter, dilations[0])
        self.blocks = torch.nn.Sequential(
            *(
                _BlockWindow(num_filter, dilations[i : i + 2], slope)
                for i in range(1, len(dilations), 2)
            )
        )

        # the same small network at every pixel, from its features to its
        # spectra
        self.head = torch.nn.Sequential(
            torch.nn.LeakyReLU(slope),
            torch.nn.Conv2d(num_filter, num_filter, kernel_size=1),
            torch.nn.LeakyReLU(slope),
            torch.nn.Conv2d(num_filter, num_output * num_wavelength, kernel_size=1),
        )

    @property
    def window(self) -> int:
        """
        The width of the window which each pixel of the output is made
        from, in pixels.
        """
        return 1 + 2 * sum(self.dilations)

    @property
    def config(self) -> dict[str, int | float | list[int]]:
        """
        The arguments which build a network of the same shape as this one.
        """
        return dict(
            num_input=self.num_input,
            num_output=self.num_output,
            num_wavelength=self.num_wavelength,
            dilations=list(self.dilations),
            num_filter=self.num_filter,
            slope=self.slope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map a batch of input cubes onto a batch of output cubes.

        Parameters
        ----------
        x
            The input cubes, with the axes of the batch, the cubes, the two
            axes of position, and the axis of wavelength.
        """
        num_batch, num_input, num_x, num_y, num_wavelength = x.shape

        if (num_input, num_wavelength) != (self.num_input, self.num_wavelength):
            raise ValueError(
                f"the network takes {self.num_input} cubes of "
                f"{self.num_wavelength} wavelengths, got {num_input} cubes "
                f"of {num_wavelength}."
            )

        # the wavelengths of every cube become the features of a pixel
        x = x.permute(0, 1, 4, 2, 3)
        x = x.reshape(num_batch, num_input * num_wavelength, num_x, num_y)

        x = self.head(self.blocks(self.stem(x)))

        # and the features of a pixel become the wavelengths of every cube
        x = x.reshape(num_batch, self.num_output, num_wavelength, num_x, num_y)
        x = x.permute(0, 1, 3, 4, 2)

        return torch.nn.functional.softplus(x)


architectures: dict[str, type[torch.nn.Module]] = dict(
    unet=UNet,
    window=WindowNetwork,
)
"""
The networks which :class:`~ctis.inverters.NeuralNetworkInverter` can save,
by the name each is saved under.
"""
