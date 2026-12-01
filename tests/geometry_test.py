# IMPORTS #
import numpy as np
from geomag_model.geometry import cart2cyl, cyl2cart, perc_aurora, station_position
import pytest

# At phi0 = pi/2:  r-hat = (0, 1, 0),  phi-hat = (-1, 0, 0)
# so cart -> cyl is (x, y, z) -> (y, -x, z)
# Each pair is (cartesian, cylindrical); both directions share them.
PHI0 = np.pi / 2
PAIRS_90DEG = [
    pytest.param(
        np.array([[1., 2.], [3., 4.], [5., 6.]]),    # (3, n)
        np.array([[3., 4.], [-1., -2.], [5., 6.]]),
        0, #vec_dim
        id="shape_3xn",
    ),
    pytest.param(
        np.array([[1., 3., 5.], [2., 4., 6.]]),      # (n, 3)
        np.array([[3., -1., 5.], [4., -2., 6.]]),
        1, # vec_dim
        id="shape_nx3",
    ),
    pytest.param(
    np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]),
    np.array([[4., 5., 6.], [-1., -2., -3.], [7., 8., 9.]]),
    0,
    id="square_3x3_dim0",
    ),
    pytest.param(
    np.array([[1., 4., 7.], [2., 5., 8.], [3., 6., 9.]]),
    np.array([[4., -1., 7.], [5., -2., 8.], [6., -3., 9.]]),
    1,
    id="square_3x3_dim1",
    ),
]


# FUNCTIONS#
## ROTATION ##
### CART2CYL ###
def test_cart2cyl():
    vec_cart = np.array([2.0, -3.0, 4.0])
    vec_cyl = cart2cyl(vec_cart, phi0=PHI0)
    np.testing.assert_allclose(vec_cyl, [-3.0, -2.0, 4.0], atol=1e-12)

@pytest.mark.parametrize(("vec_cart", "vec_cyl", "vec_dim"), PAIRS_90DEG)
def test_cart2cyl_multiple_vectors(vec_cart, vec_cyl, vec_dim):
    result = cart2cyl(vec_cart, phi0=PHI0, vec_dim=vec_dim)
    np.testing.assert_allclose(result, vec_cyl, atol=1e-12)

@pytest.mark.parametrize("vec_dim", [0, 1])
def test_cart2cyl_per_vector_angles(vec_dim):
    vec_cart = np.array([[1., 2.], [3., 4.], [5., 6.]])
    phi0 = np.array([0., np.pi / 2])
    expected = np.array([[1., 4.], [3., -2.], [5., 6.]])
    if vec_dim == 1:
        vec_cart = vec_cart.T
        expected = expected.T

    result = cart2cyl(vec_cart, phi0=phi0, vec_dim=vec_dim)

    np.testing.assert_allclose(result, expected, atol=1e-12)

### CYL2CART ### 
def test_cyl2cart():
    vec_cyl = np.array([2.0, -3.0, 4.0])
    vec_cart = cyl2cart(vec_cyl, phi0=PHI0)
    np.testing.assert_allclose(vec_cart, [3.0, 2.0, 4.0], atol=1e-12)
    
@pytest.mark.parametrize(("vec_cart", "vec_cyl", "vec_dim"), PAIRS_90DEG)
def test_cyl2cart_multiple_vectors(vec_cart, vec_cyl, vec_dim):
    result = cyl2cart(vec_cyl, phi0=PHI0, vec_dim=vec_dim)
    np.testing.assert_allclose(result, vec_cart, atol=1e-12)

@pytest.mark.parametrize("vec_dim", [0, 1])
def test_cyl2cart_per_vector_angles(vec_dim):
    vec_cyl = np.array([[1., 4.], [3., -2.], [5., 6.]])
    phi0 = np.array([0., np.pi / 2])
    expected = np.array([[1., 2.], [3., 4.], [5., 6.]])
    if vec_dim == 1:
        vec_cyl = vec_cyl.T
        expected = expected.T

    result = cyl2cart(vec_cyl, phi0=phi0, vec_dim=vec_dim)

    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_angle_array_broadcasts_single_vector():
    vec_cart = np.array([1., 0., 2.])
    phi0 = np.array([0., np.pi / 2])

    result = cart2cyl(vec_cart, phi0=phi0)

    np.testing.assert_allclose(result, [[1., 0.], [0., -1.], [2., 2.]], atol=1e-12)

## CHECKING THAT CYL2CART ARE REPRODUCING THE EXPECTED UNIT VECTORS ##
@pytest.mark.parametrize("phi0", [0.0, 0.3, np.pi / 2, np.pi, 4.0])
def test_cyl2cart_unit_vectors(phi0):
    """r-hat and phi-hat must map to their textbook Cartesian forms."""
    r_hat = cyl2cart(np.array([1.0, 0.0, 0.0]), phi0=phi0)
    phi_hat = cyl2cart(np.array([0.0, 1.0, 0.0]), phi0=phi0)
    z_hat = cyl2cart(np.array([0.0, 0.0, 1.0]), phi0=phi0)

    np.testing.assert_allclose(r_hat, [np.cos(phi0), np.sin(phi0), 0], atol=1e-12)
    np.testing.assert_allclose(phi_hat, [-np.sin(phi0), np.cos(phi0), 0], atol=1e-12)
    np.testing.assert_allclose(z_hat, [0, 0, 1], atol=1e-12)
    
# CHECK THAT CYL2CART AND CART2CYL ARE INVERSE OF EACH OTHER
def test_cart_cyl_conversions_are_inverses():
    vec_cart = np.array([2.0, -3.0, 4.0])
    phi0 = 0.37

    vec_cyl = cart2cyl(vec_cart, phi0=phi0)
    round_trip = cyl2cart(vec_cyl, phi0=phi0)

    np.testing.assert_allclose(round_trip, vec_cart, atol=1e-12)

## NEW CHECKS FOR CYL2CART AND CART2CYL AFTER UPDATE WITH CLAUDE TO WORK
# # FOR BOTH SCALAR AND MULTIPLE PHI, AS WELL AS ONE OR MORE VECTORS
@pytest.mark.parametrize("func", [cart2cyl, cyl2cart])
@pytest.mark.parametrize("vec_dim", [0, 1])
def test_array_phi_matches_scalar_loop(func, vec_dim):
    rng = np.random.default_rng(0)
    n = 7
    vecs = np.ones(shape=(3, n))#rng.normal(size=(3, n))
    phis = rng.uniform(0, 2 * np.pi, n)
    print(vec_dim)
    if vec_dim == 0:
        inp = vecs
    else:
        inp = vecs.T
    print(inp.shape)

    result = func(inp, phi0=phis, vec_dim=vec_dim)

    expected = np.stack([func(vecs[:, i], phis[i]) for i in range(n)],
                         axis=0 if vec_dim else 1)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("vec_dim", [0, 1])
def test_single_vector_many_angles(vec_dim):
    phis = np.linspace(0, 2 * np.pi, 9)
    result = cyl2cart(np.array([1.0, 0.0, 0.0]), phi0=phis, vec_dim=vec_dim)
    expected = np.array([np.cos(phis), np.sin(phis), np.zeros_like(phis)])   # r-hat
    np.testing.assert_allclose(result, expected if vec_dim == 0 else expected.T, atol=1e-12)


def test_square_input_follows_vec_dim():
    v = np.arange(9.0).reshape(3, 3)
    a = cart2cyl(v, 1.0, vec_dim=0)
    b = cart2cyl(v.T, 1.0, vec_dim=1)
    np.testing.assert_allclose(a, b.T, atol=1e-12)
################################################################

## CHECK STATION POSITION CALCUALTIONS ##
def test_station_position_is_on_circle_about_shifted_centre():
    r_st, r_sh, phi_sh = 1.5, 0.5, 0.7
    phi = np.linspace(0, 2 * np.pi, 91, endpoint=False)
    x, y, z = station_position(r_st, phi, r_sh, phi_sh, 0.2)

    cx, cy = r_sh * np.cos(phi_sh), r_sh * np.sin(phi_sh)
    np.testing.assert_allclose(np.hypot(x - cx, y - cy), r_st)
    np.testing.assert_allclose(z, 0.2)

def test_station_position_unshifted_is_plain_circle():
    phi = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    x, y, _ = station_position(1.5, phi, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(x, 1.5 * np.cos(phi), atol=1e-12)
    np.testing.assert_allclose(y, 1.5 * np.sin(phi), atol=1e-12)

def test_station_azimuth_matches_phi_station():
    phi = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    x, y, _ = station_position(1.5, phi, 0.5, 0.3, 0.0)
    np.testing.assert_allclose(np.cos(phi), x / np.hypot(x, y), atol=1e-12)

## CHECK IF PERCENTAGE IN AURORA FUNCTION WORKS ##
#@pytest.mark.parametrize("r_st", [0.0, 0.3, np.pi / 2, np.pi, 4.0])
def test_perc_aurora():
    N = 100
    r_in = 1.0
    r_out = 2.0
    phi_st = np.linspace(0, 2 * np.pi, N)
    r_st_in = np.full(N, 0.5)
    r_st_out = np.full(N, 2.5)
    r_st_aur = (0.5*np.cos(phi_st-0.0) +
            np.sqrt(1.0**2 - 0.5**2*(np.sin(phi_st-0.0))**2))
    ### INSIDE AURORA OVAL CHECK ###
    np.testing.assert_equal(perc_aurora(r_st_in, r_in, r_out), "Inside polar cap") 
    ### OUTSIDE AURORA CHECK ###
    np.testing.assert_equal(perc_aurora(r_st_out, r_in, r_out), "Outside auroral oval")
    ### WITHIN AURORAL OVAL CHECK ###
    perc = perc_aurora(r_st_aur, r_in, r_out)
    assert "Within auroral oval" in perc