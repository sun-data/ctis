from typing import ClassVar
import dataclasses
import numpy as np
import named_arrays as na
import ctis
from .. import AbstractInverter, AbstractInversionResult

__all__ = [
    "AbstractIterativeInverter",
    "IterativeInversionResult",
]


@dataclasses.dataclass
class AbstractIterativeInverter(
    AbstractInverter,
):
    """
    An abstract inversion algorithm which reconstructs an observed scene
    using iterative methods.

    These methods will apply some operation repeatedly until a specified
    convergence criteria is met.
    """

    axis_iteration: ClassVar[str] = "iteration"
    """The logical axis associated with changing iteration index."""

    num_iteration: int = dataclasses.field(default=100, kw_only=True)
    """
    The maximum number of iterations to perform.

    If convergence is not reached before this number is exceeded,
    a warning is raised and an unsuccessful result is returned. 
    """

    intermediate: bool = dataclasses.field(default=False, kw_only=True)
    """
    Whether to save intermediate solutions.

    This is set to :obj:`False` during normal operation, but can be useful for
    debugging or demonstration purposes.
    """

    def mean_chi_squared(
        self,
        images_observed: na.ScalarArray,
        images_predicted: na.ScalarArray,
        uncertainty: na.ScalarArray,
    ) -> na.ScalarArray:
        r"""
        Evaluate :math:`\langle \chi^2 \rangle` for each observed/predicted
        image pair.

        Parameters
        ----------
        images_observed
            The actual measured images.
        images_predicted
            The images predicted by the inversion.
        uncertainty
            The standard deviation of the measurement noise in the predicted
            images.
        """

        return ctis.inverters.merit.mean_chi_squared(
            observed=images_observed,
            expected=images_predicted,
            uncertainty=uncertainty,
            axis=self.instrument.axis_sensor_xy,
        )

    def correlation_residual(
        self,
        images_observed: na.ScalarArray,
        images_predicted: na.ScalarArray,
    ) -> na.ScalarArray:
        """
        Evaluate the correlation between the predicted images and the residual.

        The pixels which the instrument does not model, see
        :attr:`~ctis.instruments.AbstractInstrument.where_sensor`, are left
        out, whatever the images hold there.

        Parameters
        ----------
        images_observed
            The actual measured images.
        images_predicted
            The images predicted by the inversion.
        """
        where = self.instrument.where_sensor

        return ctis.inverters.merit.correlation_residual(
            observed=images_observed,
            expected=images_predicted,
            axis=self.instrument.axis_sensor_xy,
            where=True if where is None else where,
        )


@dataclasses.dataclass
class IterativeInversionResult(
    AbstractInversionResult,
):
    """The results of an iterative inversion attempt."""

    solutions: na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray]
    """
    Intermediate solutions from each iteration.
    
    If :attr:`AbstractIterativeInverter.intermediate` is set to :obj:`True`,
    this has up to :attr:`~AbstractIterativeInverter.num_iteration` elements
    along the :attr:`~AbstractIterativeInverter.axis_iteration` logical axis.
    Otherwise this has only one element along the
    :attr:`~AbstractIterativeInverter.axis_iteration` axis.

    If the observed images had axes for independent frames, this has those
    axes too, and a frame which stopped before the others keeps its solution
    for the iterations which follow.
    """

    success: bool | na.AbstractScalar = dataclasses.MISSING
    """
    A boolean flag indicating whether the inversion was successful,
    for each frame if the observed images had axes for independent frames.
    """

    images: na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.ScalarArray,
    ] = dataclasses.MISSING
    """The observed images on which the inversion was performed."""

    inverter: "ctis.inverters.AbstractInverter" = dataclasses.MISSING
    """The inversion algorithm instance that produced these results."""

    message: str = dataclasses.MISSING
    """Any message from the inversion routine concerning the results."""

    num_iteration: int | na.AbstractScalar = dataclasses.MISSING
    """
    The number of iterations performed by the inverter,
    for each frame if the observed images had axes for independent frames.
    """

    mean_chi_squared: na.ScalarArray = dataclasses.MISSING
    """
    The mean chi squared statistic for each iteration.

    A frame which stopped before the others has no value,
    which is to say :obj:`numpy.nan`, for the iterations which follow.
    """

    correlation_residual: na.ScalarArray = dataclasses.MISSING
    """
    The correlation between the predicted images and the residuals 
    for each iteration.

    A frame which stopped before the others has no value,
    which is to say :obj:`numpy.nan`, for the iterations which follow.
    """

    @property
    def solution(
        self,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.ScalarArray]:
        axis_iteration = self.inverter.axis_iteration
        return self.solutions[{axis_iteration: ~0}]

    @property
    def iteration(self) -> na.ScalarArray:
        """
        The iteration value for each iteration, up to the last iteration of
        the frame which took the most.
        """
        num_iteration = na.as_named_array(self.num_iteration).ndarray
        return na.arange(
            start=0,
            stop=int(np.max(num_iteration)),
            axis=self.inverter.axis_iteration,
        )
