# IMPORTS #
import numpy as np
import scipy as sp
from scipy.integrate import quad
import geomag_model.biot_savart as bsav
import geomag_model.currents as currents
import pytest

# PARAMETERS #

# FUNCTIONS #
## GENERAL TEST FOR BIOT-SAVART ##
def test_biot_savart():
    # no current density, expect zero magnetic field
    j_0 = np.array([0.0, 0.0, 0.0])
    j_x = np.array([1.0, 0.0, 0.0])
    j_y = np.array([0.0, 1.0, 0.0])
    j_z = np.array([0.0, 0.0, 1.0])

    r = np.array([1.0, 1.0, 1.0])
    r0 = 1.0
    phi0 = np.pi / 2

    # Test with zero current density
    B_0 = bsav.biot_savart(j_0, r)
    np.testing.assert_allclose(B_0, [0.0, 0.0, 0.0], atol=1e-12)

    # Test with current density in x-direction
    B_x = bsav.biot_savart(j_x, r)
    expected_B_x = bsav.BS_FACTOR * np.cross(j_x, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_x, expected_B_x, atol=1e-12)

    # Test with current density in y-direction
    B_y = bsav.biot_savart(j_y, r)
    expected_B_y = bsav.BS_FACTOR * np.cross(j_y, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_y, expected_B_y, atol=1e-12)

    # Test with current density in z-direction
    B_z = bsav.biot_savart(j_z, r)
    expected_B_z = bsav.BS_FACTOR * np.cross(j_z, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_z, expected_B_z, atol=1e-12)

## ON AXIS RING TEST ##
@pytest.mark.parametrize("R, h", [(1, 1), (2, 0.5), (1, 3)])
def test_ring_current_on_axis(R, h):
    N, I = 360, 1.0
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    dphi = 2 * np.pi / N

    # I*dl, with dl = R*dphi along phi-hat (written directly in Cartesian)
    Idl = I * R * dphi * np.array([-np.sin(phi), np.cos(phi), np.zeros(N)])
    # ring at height h above an observer at the origin
    source = np.array([R * np.cos(phi), R * np.sin(phi), np.full(N, h)])
    r = -source  # source -> observer

    B = bsav.biot_savart(Idl, r).sum(axis=1)
    B_exp = sp.constants.mu_0 * I * R**2 / (2 * (R**2 + h**2) ** 1.5)

    np.testing.assert_allclose(B, [0, 0, B_exp], rtol=1e-6, atol=1e-6 * B_exp)

@pytest.mark.parametrize("R, h", [(1, 1), (2, 0.5), (1, 3)])
def test_ring_current_on_axis_flipj(R, h):
    """Test to see the impact of having current flowing in one direction for 180 degrees
      and then flip sign for the remaining 180 degrees --> should produce a net zero delta B."""
    N = 360
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    dphi = 2 * np.pi / N

    j = np.sign(np.sin(phi))
    # I*dl, with dl = R*dphi along phi-hat (written directly in Cartesian)
    Idl = j * R * dphi * np.array([-np.sin(phi), np.cos(phi), np.zeros(N)])
    # ring at height h above an observer at the origin
    source = np.array([R * np.cos(phi), R * np.sin(phi), np.full(N, h)])
    r = -source  # source -> observer

    B = bsav.biot_savart(Idl, r).sum(axis=1)
    B_exp = 0. # sp.constants.mu_0 * I * R**2 / (2 * (R**2 + h**2) ** 1.5)

    np.testing.assert_allclose(B, [0, 0, B_exp], rtol=1e-6, atol=1e-6)

## OFF AXIS RING TEST ##
@pytest.mark.parametrize(
    "R, h, rho, z",
    [
        (1.0, 1.0, 0.3, 0.0),
        (1.0, 0.5, 0.5, 0.2),
        (2.0, 1.0, 0.7, -0.5),
        (1.0, 0.0, 2.5, 0.4),   # observer outside the loop radius
    ],
)
def test_ring_current_off_axis(R, h, rho, z):
    # Off axis test for ring current -- made with help from Claude.
    N, I = 2000, 1.0
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    dphi = 2 * np.pi / N

    Idl = I * R * dphi * np.array([-np.sin(phi), np.cos(phi), np.zeros(N)])
    source = np.array([R * np.cos(phi), R * np.sin(phi), np.full(N, h)])
    obs = np.array([rho, 0.0, z])[:, None]
    r = obs - source

    B = bsav.biot_savart(Idl, r).sum(axis=1)
    Brho, Bz = bsav.loop_field_analytic(R, I, rho, dz=z - h)

    # B = (B_x, B_y, B_z); observer at phi = 0 so B_x = B_rho and B_y = 0
    np.testing.assert_allclose(B, [Brho, 0.0, Bz], rtol=1e-4, atol=1e-4 * abs(Bz))

## RING WITH FINITE WIDTH TESTS -- WRITTEN WITH CLAUDE ##
@pytest.mark.parametrize("M", [1, 5])
@pytest.mark.parametrize(
    "R, h, rho, z",
    [(1.0, 1.0, 0.3, 0.0), (2.0, 1.0, 0.7, -0.5)],
)
def test_thin_width_limit(R, h, rho, z, M):
    I, thickness, dR = 1.0, 1e-3, 1e-6
    j = I / (thickness * dR)  # so that j * thickness * dR = I

    Idl, source = bsav.hall_elements(R, R + dR, h, j, thickness, N=2000, M=M)
    obs = np.array([rho, 0.0, z])[:, None]
    B = bsav.biot_savart(Idl, obs - source).sum(axis=1)

    Brho, Bz = bsav.loop_field_analytic(R + dR / 2, I, rho, dz=z - h)
    np.testing.assert_allclose(B, [Brho, 0.0, Bz], rtol=1e-4, atol=1e-4 * abs(Bz))

## CONVERGENCE TESTS WRT WIDTH NUMBER -- WRITTEN WITH CLAUDE ##
R1, R2, H = 1.0, 1.5, 0.5
RHO, Z = 0.3, 0.0           # observer is >= 0.5 m from the ring: keep it away
K = 1.0                     # j * thickness, in A/m


def field(N, M):
    Idl, source = bsav.hall_elements(R1, R2, H, j=K, thickness=1.0, N=N, M=M)
    obs = np.array([RHO, 0.0, Z])[:, None]
    return bsav.biot_savart(Idl, obs - source).sum(axis=1)[[0, 2]]  # (B_x, B_z)


def test_ring_width_converges_in_M():
    # independent reference: integrate thin-loop field over radius
    Brho = quad(lambda R: bsav.loop_field_analytic(R, K, RHO, Z - H)[0], R1, R2)[0]
    Bz = quad(lambda R: bsav.loop_field_analytic(R, K, RHO, Z - H)[1], R1, R2)[0]
    ref = np.array([Brho, Bz])

    Ms = [2, 4, 8, 16]
    errs = [np.linalg.norm(field(N=400, M=M) - ref) / np.linalg.norm(ref) for M in Ms]

    assert all(e2 < e1 for e1, e2 in zip(errs, errs[1:])), errs
    # midpoint rule is second order: doubling M should cut the error by ~4
    assert errs[-2] / errs[-1] > 2, errs


def test_ring_width_converges_in_N():
    M = 8
    ref = field(N=2048, M=M)

    Ns = [4, 8, 16, 32]
    errs = [np.linalg.norm(field(N=N, M=M) - ref) / np.linalg.norm(ref) for N in Ns]

    assert all(e2 < e1 for e1, e2 in zip(errs, errs[1:])), errs

## BIRKELAND CURRENT TESTS ##
def test_birkeland_single_wire():
    R, z0, z1, I, z_obs = 1.0, 0.0, 2.0, 1.0, 0.7
    Idl, src = bsav.birkeland_elements(R, z0, z1, I, N=1, Mz=2000)
    obs = np.array([0.0, 0.0, z_obs])[:, None]
    B = bsav.biot_savart(Idl, obs - src).sum(axis=1)

    s = lambda z: (z - z_obs) / np.hypot(R, z - z_obs)
    By = -sp.constants.mu_0 * I / (4 * np.pi * R) * (s(z1) - s(z0))
    np.testing.assert_allclose(B, [0, By, 0], rtol=1e-5, atol=1e-14)

## CURRENT CLOSURE AND CONTINUITY ##
R1, R2, h, L, I = 1.0, 1.5, 1.0, 1.0, 1.0
B0 = sp.constants.mu_0 * I / (2 * np.pi * R1)   # field scale

@pytest.mark.parametrize("obs", [
    (0.7, 0.0, h - 0.5),    # below the sheet (the "ground")
    (0.7, 0.0, h + 0.5),    # inside the inner wire, at wire height
    (2.5, 0.0, h + 0.5),    # outside the outer wire
])
def test_closed_loop_zero_field_outside(obs):
    Idl, src = bsav.closed_loop(R1, R2, h, L, I, N=360, M=100)
    B = bsav.biot_savart(Idl, np.array(obs)[:, None] - src).sum(axis=1)
    np.testing.assert_allclose(B, 0.0, atol=1e-3 * B0)

def test_closed_loop_inside_ampere():
    rho = 1.25
    Idl, src = bsav.closed_loop(R1, R2, h, L, I, N=360, M=100)
    obs = np.array([rho, 0.0, h + 0.5])[:, None]
    B = bsav.biot_savart(Idl, obs - src).sum(axis=1)
    By = -sp.constants.mu_0 * I / (2 * np.pi * rho)   # encloses the downward inner wire
    np.testing.assert_allclose(B, [0, By, 0], rtol=1e-3, atol=1e-3 * abs(By))

### NEW TESTS FOR CODE WRITTEN BY CLAUDE TO INCLUDE POLAR CAP AND SIGN FLIP AT MIDDAY / MIDNIGHT ###
## TEST SHEET BUILDER AGAINST EXACT ANSWER ##
@pytest.mark.parametrize("field, unit", [
    (lambda R, p: currents.pedersen_cap_field(R, p, 1.0), [1, 0, 0]),   # K = +y  ->  B along +x
    (lambda R, p: currents.hall_cap_field(R, p, 1.0),     [0, 1, 0]),   # K = -x  ->  B along +y
])

@pytest.mark.parametrize("z", [0.3, 0.6])
def test_cap_sheet_exact_on_axis(field, unit, z):
    a = 1.0
    B = bsav.total_B([bsav.sheet_elements(field, 0, a, 0.0, M=200, N=360)], [0, 0, z])
    mag = sp.constants.mu_0 / 2 * (1 - z / np.hypot(a, z))
    np.testing.assert_allclose(B, mag * np.array(unit), rtol=1e-3, atol=1e-6 * mag)

### SYMMETRY CHECK ON FULL SYSTEM ###
@pytest.mark.parametrize("obs", [(0.0, 0.0, -0.4), (0.8, 0.0, -0.4), (-1.2, 0.0, 0.3)])
def test_meridian_symmetry(obs):
    hall = bsav.total_B(currents.hall_system(R1, R2, 0.0, K, N=72, M=20), obs)
    ped = bsav.total_B(currents.pedersen_system(R1, R2, 0.0, 1.0, K, 0.7, N=72, M=20, Mz=20), obs)
    np.testing.assert_allclose([hall[0], hall[2]], 0, atol=1e-9 * np.linalg.norm(hall))
    np.testing.assert_allclose(ped[1], 0, atol=1e-9 * np.linalg.norm(ped))
