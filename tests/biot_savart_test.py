# IMPORTS #
import numpy as np
import pytest
import scipy as sp

from geomag_model.biot_savart import biot_savart

# PARAMETERS #
BS_FACTOR = sp.constants.mu_0 / (4 * np.pi)  # Biot-Savart constant (mu0/4pi)


# FUNCTIONS #
def test_biot_savart():
    # no current density, expect zero magnetic field
    j_0 = np.array([0.0, 0.0, 0.0])
    j_x = np.array([1.0, 0.0, 0.0])
    j_y = np.array([0.0, 1.0, 0.0])
    j_z = np.array([0.0, 0.0, 1.0])

    r = np.array([1.0, 1.0, 1.0])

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


@pytest.mark.parametrize("R, h", [(1, 1), (2, 0.5), (1, 3)])
def test_ring_current_on_axis(R, h):
    Npts, Icur = 360, 1.0
    phi = np.linspace(0, 2 * np.pi, Npts, endpoint=False)
    dphi = 2 * np.pi / Npts

    # I*dl, with dl = R*dphi along phi-hat (written directly in Cartesian)
    Idl = Icur * R * dphi * np.array([-np.sin(phi), np.cos(phi), np.zeros(Npts)])
    # ring at height h above an observer at the origin
    source = np.array([R * np.cos(phi), R * np.sin(phi), np.full(Npts, h)])
    r = -source  # source -> observer

    B = biot_savart(Idl, r).sum(axis=1)
    B_exp = sp.constants.mu_0 * Icur * R**2 / (2 * (R**2 + h**2) ** 1.5)

    np.testing.assert_allclose(B, [0, 0, B_exp], rtol=1e-6, atol=1e-6 * B_exp)
