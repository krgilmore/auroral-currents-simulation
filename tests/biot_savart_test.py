# IMPORTS #
import numpy as np
from geomag_model.biot_savart import *
import pytest

# PARAMETERS #

# FUNCTIONS #
def test_biot_savart():
    # no current density, expect zero magnetic field
    j_0 = np.array([0.0, 0.0, 0.0])
    j_x = np.array([1.0, 0.0, 0.0])
    j_y = np.array([0.0, 1.0, 0.0])
    j_z = np.array([0.0, 0.0, 1.0])
    r = np.array([0.0, 1.0, 0.0])
    r0 = 1.0
    phi0 = np.pi / 2

    # Test with zero current density
    B_0 = biot_savart(j_0, r, r0, phi0)
    np.testing.assert_allclose(B_0, [0.0, 0.0, 0.0], atol=1e-12)

    # Test with current density in x-direction
    B_x = biot_savart(j_x, r, r0, phi0)
    expected_B_x = BS_FACTOR * np.cross(j_x, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_x, expected_B_x, atol=1e-12)
    B = biot_savart(j, r, r0, phi0)

    # Test with current density in y-direction
    B_y = biot_savart(j_y, r, r0, phi0)
    expected_B_y = BS_FACTOR * np.cross(j_y, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_y, expected_B_y, atol=1e-12)

    # Test with current density in z-direction
    B_z = biot_savart(j_z, r, r0, phi0)
    expected_B_z = BS_FACTOR * np.cross(j_z, r) / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(B_z, expected_B_z, atol=1e-12)