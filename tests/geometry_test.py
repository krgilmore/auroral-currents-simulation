# IMPORTS #
import numpy as np
from geomag_model.geometry import cart2cyl, cyl2cart
import pytest

# PARAMETERS #
@pytest.mark.parametrize(
    ("vectors_cart2cyl", "expected_cart2cyl"),
    [
        (
            np.array([[1., 2.], [3., 4.], [5., 6.]]),  # (3, n)
            np.array([[-3., -4.], [1., 2.], [5., 6.]]),
        ),
        (
            np.array([[1., 3., 5.], [2., 4., 6.]]),  # (n, 3)
            np.array([[-3., 1., 5.], [-4., 2., 6.]]),
        ),
    ],
)


@pytest.mark.parametrize(
    ("vectors_cyl2cart", "expected_cyl2cart"),
    [
        (
            np.array([[-3., -4.], [1., 2.],[5., 6.]]),  # (3, n)
            np.array([[1., 2.], [3., 4.], [5., 6.]]),
        ),
        (
            np.array([[-3., 1., 5.], [-4., 2., 6.]]),  # (n, 3)
            np.array([[1., 3., 5.], [2., 4., 6.]]),
        ),
    ],
)
# FUNCTIONS#
## ROTATION ##
### CART2CYL ###
def test_cart2cyl():
    vec_cart = np.array([2.0, -3.0, 4.0])

    vec_cyl = cart2cyl(vec_cart, r0=1.0, phi0=np.pi / 2)

    np.testing.assert_allclose(vec_cyl, [3.0, 2.0, 4.0], atol=1e-12)

def test_cart2cyl_multiple_vectors(vectors_cart2cyl, expected_cart2cyl):
    result = cart2cyl(vectors_cart2cyl, r0=1.0, phi0=np.pi / 2)
    np.testing.assert_allclose(result, expected_cart2cyl, atol=1e-12)

### CYL2CART ### 
def test_cyl2cart():
    vec_cyl = np.array([2.0, -3.0, 4.0])

    vec_cart = cyl2cart(vec_cyl, r0=1.0, phi0=np.pi / 2)

    np.testing.assert_allclose(vec_cart, [-3.0, -2.0, 4.0], atol=1e-12)

def test_cyl2cart_multiple_vectors(vectors_cyl2cart, expected_cyl2cart):
    result = cyl2cart(vectors_cyl2cart, r0=1.0, phi0=np.pi / 2)
    np.testing.assert_allclose(result, expected_cyl2cart, atol=1e-12)

def test_cart_cyl_conversions_are_inverses():
    vec_cart = np.array([2.0, -3.0, 4.0])
    phi0 = 0.37

    vec_cyl = cart2cyl(vec_cart, r0=1.0, phi0=phi0)
    round_trip = cyl2cart(vec_cyl, r0=1.0, phi0=phi0)

    np.testing.assert_allclose(round_trip, vec_cart, atol=1e-12)