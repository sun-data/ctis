import warnings
import numpy as np
import astropy.units as u
import named_arrays as na
import ctis


def test_mean_chi_squared_zero_uncertainty():
    """
    Points with no uncertainty are excluded from the mean without a warning.
    """
    observed = na.ScalarArray(np.array([1, 2, 0]) * u.electron, axes="x")
    expected = na.ScalarArray(np.array([2, 2, 0]) * u.electron, axes="x")
    uncertainty = na.ScalarArray(np.array([1, 1, 0]) * u.electron, axes="x")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = ctis.inverters.merit.mean_chi_squared(
            observed=observed,
            expected=expected,
            uncertainty=uncertainty,
            axis="x",
        )

    assert np.allclose(result.ndarray, 0.5)


def test_correlation_residual_where():
    """
    The correlation leaves out the values which are not selected, whatever
    they hold, not a number included, and is that of the values which are.
    """
    rng = np.random.default_rng(0)
    expected = rng.uniform(50, 150, size=(3, 40))
    observed = rng.poisson(expected).astype(float)

    where = np.ones(expected.shape, dtype=bool)
    where[0, 5:15] = False
    where[2, -4:] = False

    axes = ("channel", "pixel")
    result = ctis.inverters.merit.correlation_residual(
        observed=na.ScalarArray(np.where(where, observed, np.nan), axes=axes),
        expected=na.ScalarArray(expected, axes=axes),
        axis="pixel",
        where=na.ScalarArray(where, axes=axes),
    )

    assert result.shape == dict(channel=3)
    for c in range(3):
        selected = where[c]
        residual = observed[c, selected] - expected[c, selected]
        r = np.corrcoef(expected[c, selected], residual)[0, 1]
        assert np.isclose(result.ndarray[c], r, rtol=1e-12, atol=0)
