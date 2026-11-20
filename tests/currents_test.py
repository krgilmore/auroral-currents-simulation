# IMPORTS #
import numpy as np
from geomag_model.currents import *
import pytest

# PARAMETERS #

# FUNCTIONS #
## POLAR HALL & PEDERSEN CURRENT DENSITY ##
def test_polar_hall_and_pedersen_follow_sine():
    phi = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    expected = [0.0, 2.0, 0.0, -2.0]

    for current_fn in (j_hall, j_pedersen):
        result = current_fn(phi, j0=2.0, location="polar",
                            midpoint=2, duration=4)
        np.testing.assert_allclose(result, expected, atol=1e-12)

## AURORAL HALL & PEDERSEN CURRENT DENSITY ##
def test_auroral_hall_and_pedersen_currents():
    phi = np.linspace(0, 2 * np.pi, 11)
    midpoint = 5
    duration = 4
    j0 = 2.5
    expected = [0, 0, 0, 2.5, 2.5, -2.5, -2.5, 0, 0, 0, 0]
    for current_fn in (j_hall, j_pedersen):
        result = current_fn(phi, j0=j0, location="auroral",
                            midpoint=midpoint, duration=duration)

        # Check that the current flips sign at the midpoint
        assert np.all(result[midpoint - int(0.5 * duration):midpoint] == j0)
        assert np.all(result[midpoint+1:midpoint + int(0.5 * duration)] == -j0)

        np.testing.assert_allclose(result, expected, atol=1e-12)

## POLAR BOUNDARY BIRKELAND CURRENT DENSITY ##
def test_polar_birkeland_current():
    phi = np.linspace(0, 2 * np.pi, 11)
    midpoint = 5
    duration = 4
    j0 = 3.0
    expected = [0, 0, 0, -3.0, -3.0, 3.0, 3.0, 0, 0, 0, 0]

    result = j_birkeland(phi, j0=j0, location="polar",
                         midpoint=midpoint, duration=duration)

    # Check that the current flips sign at the midpoint
    assert np.all(result[midpoint - int(0.5 * duration):midpoint] == -j0)
    assert np.all(result[midpoint+1:midpoint + int(0.5 * duration)] == j0)

    np.testing.assert_allclose(result, expected, atol=1e-12)

## EQUATORIAL BOUNDARY BIRKELAND CURRENT DENSITY ##
def test_equatorial_birkeland_current():
    phi = np.linspace(0, 2 * np.pi, 11)
    midpoint = 5
    duration = 4
    j0 = 3.0
    expected = [0, 0, 0, 3.0, 3.0, -3.0, -3.0, 0, 0, 0, 0]

    result = j_birkeland(phi, j0=j0, location="equatorial",
                         midpoint=midpoint, duration=duration)

    # Check that the current flips sign at the midpoint
    assert np.all(result[midpoint - int(0.5 * duration):midpoint] == j0)
    assert np.all(result[midpoint+1:midpoint + int(0.5 * duration)] == -j0)

    np.testing.assert_allclose(result, expected, atol=1e-12)