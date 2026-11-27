# IMPORTS #
import numpy as np
import scipy as sp
from geomag_model.biot_savart import biot_savart, loop_field_analytic, ring_elements, BS_FACTOR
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
    B_0 = biot_savart(j_0, r)
    np.testing.assert_allclose(B_0, [0.0, 0.0, 0.0], atol=1e-12)

    # Test with current density in x-direction
    B_x = biot_savart(j_x, r)
    expected_B_x = BS_FACTOR * np.cross(j_x, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_x, expected_B_x, atol=1e-12)

    # Test with current density in y-direction
    B_y = biot_savart(j_y, r)
    expected_B_y = BS_FACTOR * np.cross(j_y, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_y, expected_B_y, atol=1e-12)

    # Test with current density in z-direction
    B_z = biot_savart(j_z, r)
    expected_B_z = BS_FACTOR * np.cross(j_z, r) / np.linalg.norm(r) ** 3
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

    B = biot_savart(Idl, r).sum(axis=1)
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

    B = biot_savart(Idl, r).sum(axis=1)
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

    B = biot_savart(Idl, r).sum(axis=1)
    Brho, Bz = loop_field_analytic(R, I, rho, dz=z - h)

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

    Idl, source = ring_elements(R, R + dR, h, j, thickness, N=2000, M=M)
    obs = np.array([rho, 0.0, z])[:, None]
    B = biot_savart(Idl, obs - source).sum(axis=1)

    Brho, Bz = loop_field_analytic(R + dR / 2, I, rho, dz=z - h)
    np.testing.assert_allclose(B, [Brho, 0.0, Bz], rtol=1e-4, atol=1e-4 * abs(Bz))

## CONVERGENCE TESTS WRT WIDTH NUMBER -- WRITTEN WITH CLAUDE ##
from scipy.integrate import quad

R1, R2, H = 1.0, 1.5, 0.5
RHO, Z = 0.3, 0.0           # observer is >= 0.5 m from the ring: keep it away
K = 1.0                     # j * thickness, in A/m


def field(N, M):
    Idl, source = ring_elements(R1, R2, H, j=K, thickness=1.0, N=N, M=M)
    obs = np.array([RHO, 0.0, Z])[:, None]
    return biot_savart(Idl, obs - source).sum(axis=1)[[0, 2]]  # (B_x, B_z)


def test_ring_width_converges_in_M():
    # independent reference: integrate thin-loop field over radius
    Brho = quad(lambda R: loop_field_analytic(R, K, RHO, Z - H)[0], R1, R2)[0]
    Bz = quad(lambda R: loop_field_analytic(R, K, RHO, Z - H)[1], R1, R2)[0]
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