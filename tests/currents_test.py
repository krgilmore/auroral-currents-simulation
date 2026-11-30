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

## TESTS TO CHECK NEW POLAR CAP FIELD FUNCTIONS WRITTEN BY CLAUDE ##
### SHEET BUILDER AGAINST EXACT ANSWER ###
@pytest.mark.parametrize("field, unit", [
    (lambda R, p: pedersen_cap_field(R, p, 1.0), [1, 0, 0]),   # K = +y  ->  B along +x
    (lambda R, p: hall_cap_field(R, p, 1.0),     [0, 1, 0]),   # K = -x  ->  B along +y
])

### DIVERGENCE-FREE CHECK ###
def divergence(field, R, phi, eps=1e-5):
    KRp, _ = field(R + eps, phi); KRm, _ = field(R - eps, phi)
    _, Kpp = field(R, phi + eps); _, Kpm = field(R, phi - eps)
    return ((R + eps) * KRp - (R - eps) * KRm) / (2 * eps * R) + (Kpp - Kpm) / (2 * eps * R)

R1, R2, K = 1.0, 1.5, 1.0
@pytest.mark.parametrize("field, R", [
    (lambda R, p: hall_cap_field(R, p, K), 0.6),
    (lambda R, p: hall_oval_field(R, p, K, R1, R2), 1.2),
    (lambda R, p: pedersen_cap_field(R, p, K), 0.6),
    (lambda R, p: pedersen_oval_field(R, p, K, R1, 0.7), 1.2),
])
def test_sheet_fields_divergence_free(field, R):
    phi = np.linspace(0.1, 6.0, 25)
    np.testing.assert_allclose(divergence(field, R, phi), 0.0, atol=1e-6)

### FLUX BALANCE AT INTERFACE ###
def test_interface_flux_balance():
    phi = np.linspace(0, 2 * np.pi, 37)
    eta = 0.7
    # Hall: continuous at R1, no radial flow out of R2
    np.testing.assert_allclose(hall_cap_field(R1, phi, K)[0],
                               hall_oval_field(R1, phi, K, R1, R2)[0], atol=1e-12)
    np.testing.assert_allclose(hall_oval_field(R2, phi, K, R1, R2)[0], 0, atol=1e-12)
    # Pedersen: cap outflow = oval inflow + R1 FAC;  oval outflow at R2 = R2 FAC
    fac1 = (1 - eta) * K * R1 * np.sin(phi)
    fac2 = eta * K * R1 * np.sin(phi)
    cap = R1 * pedersen_cap_field(R1, phi, K)[0]
    oval1 = R1 * pedersen_oval_field(R1, phi, K, R1, eta)[0]
    oval2 = R2 * pedersen_oval_field(R2, phi, K, R1, eta)[0]
    np.testing.assert_allclose(cap - oval1, fac1, atol=1e-12)
    np.testing.assert_allclose(oval2, fac2, atol=1e-12)

### SIGN FLIP AND BIRKELAND BUDGET ###
def test_oval_hall_flips_at_noon_and_midnight():
    f = lambda p: hall_oval_field(1.2, p, K, R1, R2)[1]
    np.testing.assert_allclose([f(0.0), f(np.pi)], 0, atol=1e-12)
    assert f(np.pi / 2) * f(-np.pi / 2) < 0

def test_birkeland_budget():
    N, eta = 360, 0.7
    I1, I2 = birkeland_currents(R1, K, eta, N)
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    dusk = (phi > 0) & (phi < np.pi)
    assert abs((I1 + I2).sum()) < 1e-12                       # no net current
    np.testing.assert_allclose((I1 + I2)[dusk].sum(), 2 * K * R1, rtol=1e-3)
    # all of the dusk-half current is carried by the wires, whatever eta is
