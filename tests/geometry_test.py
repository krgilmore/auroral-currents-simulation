# IMPORTS #
import numpy as np
from geomag_model.geometry import cart2cyl, cyl2cart

# PARAMETERS #

# FUNCTIONS#
## ROTATION ##
### CART2CYL ###
def test_cart2cyl():
    vec_cart = np.array([2.0, -3.0, 4.0])

    vec_cyl = cart2cyl(vec_cart, r0=1.0, phi0=np.pi / 2)

    np.testing.assert_allclose(vec_cyl, [3.0, 2.0, 4.0], atol=1e-12)

### CYL2CART ### 
def test_cyl2cart():
    vec_cyl = np.array([2.0, -3.0, 4.0])

    vec_cart = cyl2cart(vec_cyl, r0=1.0, phi0=np.pi / 2)

    np.testing.assert_allclose(vec_cart, [-3.0, -2.0, 4.0], atol=1e-12)


def test_cart_cyl_conversions_are_inverses():
    vec_cart = np.array([2.0, -3.0, 4.0])
    phi0 = 0.37

    vec_cyl = cart2cyl(vec_cart, r0=1.0, phi0=phi0)
    round_trip = cyl2cart(vec_cyl, r0=1.0, phi0=phi0)

    np.testing.assert_allclose(round_trip, vec_cart, atol=1e-12)