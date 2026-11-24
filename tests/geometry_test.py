# IMPORTS #
import numpy as np
from geomag_model.geometry import cart2cyl, cyl2cart
import pytest

# At phi0 = pi/2:  r-hat = (0, 1, 0),  phi-hat = (-1, 0, 0)
# so cart -> cyl is (x, y, z) -> (y, -x, z)
# Each pair is (cartesian, cylindrical); both directions share them.
PHI0 = np.pi / 2
PAIRS_90DEG = [
    pytest.param(
        np.array([[1., 2.], [3., 4.], [5., 6.]]),    # (3, n)
        np.array([[3., 4.], [-1., -2.], [5., 6.]]),
        id="shape_3xn",
    ),
    pytest.param(
        np.array([[1., 3., 5.], [2., 4., 6.]]),      # (n, 3)
        np.array([[3., -1., 5.], [4., -2., 6.]]),
        id="shape_nx3",
    ),
]


# FUNCTIONS#
## ROTATION ##
### CART2CYL ###
def test_cart2cyl():
    vec_cart = np.array([2.0, -3.0, 4.0])
    vec_cyl = cart2cyl(vec_cart, r0=1.0, phi0=PHI0)
    np.testing.assert_allclose(vec_cyl, [-3.0, -2.0, 4.0], atol=1e-12)

@pytest.mark.parametrize(("vec_cart", "vec_cyl"), PAIRS_90DEG)
def test_cart2cyl_multiple_vectors(vec_cart, vec_cyl):
    result = cart2cyl(vec_cart, r0=1.0, phi0=PHI0)
    np.testing.assert_allclose(result, vec_cyl, atol=1e-12)

### CYL2CART ### 
def test_cyl2cart():
    vec_cyl = np.array([2.0, -3.0, 4.0])
    vec_cart = cyl2cart(vec_cyl, r0=1.0, phi0=PHI0)
    np.testing.assert_allclose(vec_cart, [3.0, 2.0, 4.0], atol=1e-12)
    
@pytest.mark.parametrize(("vec_cart", "vec_cyl"), PAIRS_90DEG)
def test_cyl2cart_multiple_vectors(vec_cart, vec_cyl):
    result = cyl2cart(vec_cyl, r0=1.0, phi0=PHI0)
    np.testing.assert_allclose(result, vec_cart, atol=1e-12)

## CHECKING THAT CYL2CART ARE REPRODUCING THE EXPECTED UNIT VECTORS ##
def test_cyl2cart_unit_vectors(phi0):
    """r-hat and phi-hat must map to their textbook Cartesian forms."""
    r_hat = cyl2cart(np.array([1.0, 0.0, 0.0]), r0=1.0, phi0=phi0)
    phi_hat = cyl2cart(np.array([0.0, 1.0, 0.0]), r0=1.0, phi0=phi0)
    z_hat = cyl2cart(np.array([0.0, 0.0, 1.0]), r0=1.0, phi0=phi0)

    np.testing.assert_allclose(r_hat, [np.cos(phi0), np.sin(phi0), 0], atol=1e-12)
    np.testing.assert_allclose(phi_hat, [-np.sin(phi0), np.cos(phi0), 0], atol=1e-12)
    np.testing.assert_allclose(z_hat, [0, 0, 1], atol=1e-12)
    
# CHECK THAT CYL2CART AND CART2CYL ARE INVERSE OF EACH OTHER
def test_cart_cyl_conversions_are_inverses():
    vec_cart = np.array([2.0, -3.0, 4.0])
    phi0 = 0.37

    vec_cyl = cart2cyl(vec_cart, r0=1.0, phi0=phi0)
    round_trip = cyl2cart(vec_cyl, r0=1.0, phi0=phi0)

    np.testing.assert_allclose(round_trip, vec_cart, atol=1e-12)