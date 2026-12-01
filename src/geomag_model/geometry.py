## IMPORTS ##
from unittest import case

import numpy as np
import scipy as sp

## PARAMETER DEFINITIONS ##


# FUNCTIONS #
# def rect_aurora(t, duration, width, thickness, midpoint):
#     midpoint < len(t)
#     return

def _rotate_vectors(vec, phi0, vec_dim, inverse):
    vec = np.asarray(vec)
    if vec.ndim not in (1, 2):
        raise ValueError("vec must be a 1D or 2D array")
    if vec_dim not in (0, 1):
        raise ValueError("vec_dim must be 0 or 1")

    single_vector = vec.ndim == 1
    if single_vector:
        vectors = vec.reshape(1, -1)
    elif vec_dim == 0:
        vectors = vec.T
    else:
        vectors = vec

    if vectors.shape[1] != 3:
        raise ValueError("the vector dimension must have length 3")

    phi0 = np.asarray(phi0)
    if phi0.ndim > 1:
        raise ValueError("phi0 must be a scalar or 1D array")
    if phi0.ndim == 1:
        if single_vector:
            vectors = np.broadcast_to(vectors, (phi0.size, 3))
        elif phi0.size == 1:
            phi0 = phi0[0]
        elif phi0.size != vectors.shape[0]:
            raise ValueError("phi0 must have one value or one value per vector")

    cos_phi = np.cos(phi0)
    sin_phi = np.sin(phi0)
    x, y, z = vectors.T
    if inverse:
        x_rot = x * cos_phi - y * sin_phi
        y_rot = x * sin_phi + y * cos_phi
    else:
        x_rot = x * cos_phi + y * sin_phi
        y_rot = -x * sin_phi + y * cos_phi

    rotated = np.stack((x_rot, y_rot, z), axis=-1)
    if single_vector and phi0.ndim == 0 and rotated.shape[0] == 1:
        return rotated[0]
    return rotated.T if vec_dim == 0 else rotated


## ROTATIONS ##
###  CARTESIAN TO CYLINDRICAL  ###
# def cart2cyl(vec_cart, r0, phi0, vec_dim=0):
#     """
#     Converts a vector from Cartesian to cylindrical coordinates.
# 
#     Parameters
#     ----------  
#     vec_cart : array_like
#         The vector in Cartesian coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
#     r0 : float
#         The radial distance from the origin to the point of interest in cylindrical coordinates.
#     phi0 : float or array_like
#         The azimuthal angle(s) in radians from the x-axis to the point(s) of interest.
#         For multiple vectors, provide either one angle or one angle per vector.
#         For a single vector, an angle array produces one output vector per angle.
#     vec_dim : int, optional
#         The dimension along which the vector is defined. If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)). If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)). Default is 0.
#     Returns 
#     -------
#     vec_cyl : ndarray   
#         The vector in cylindrical coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
#     """
#     rot_matrix = np.array([[np.cos(phi0), np.sin(phi0), np.zeros_like(phi0)],
#                             [-np.sin(phi0), np.cos(phi0), np.zeros_like(phi0)],
#                             [np.zeros_like(phi0), np.zeros_like(phi0), np.ones_like(phi0)]])
#     match vec_dim:
#         case 0:
#             vec_cyl = np.stack([np.linalg.matmul(rot_matrix[:, :, i], vec_cart[:, i]) 
#                                 for i in range(np.atleast_2d(vec_cart.shape[1]))],
#                                 axis = 1)
#         case 1:
#             vec_cyl = np.stack([np.linalg.matmul(vec_cart[i, :], rot_matrix[:, :, i].T)
#                                  for i in range(np.atleast_2d(vec_cart.shape[0]))],
#                                 axis = 0)
#     return vec_cyl

###  CYLINDRICAL TO CARTESIAN  ###
# def cyl2cart(vec_cyl, r0, phi0, vec_dim=0):
#     """
#     Converts a vector from cylindrical to Cartesian coordinates.
#
#    Parameters
#    ----------
#    vec_cyl : array_like
#        The vector in cylindrical coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.    
#    r0 : float
#        The radial distance from the origin to the point of interest in cylindrical coordinates.
#    phi0 : float or array_like
#        The azimuthal angle(s) in radians from the x-axis to the point(s) of interest.
#        For multiple vectors, provide either one angle or one angle per vector.
#        For a single vector, an angle array produces one output vector per angle.
#    vec_dim : int, optional 
#            The dimension along which the vector is defined. If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)). If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)). Default is 0.
#    Returns 
#    -------
#    vec_cart : ndarray
#        The vector in Cartesian coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
#    """
#    rot_matrix = np.array([[np.cos(phi0), -np.sin(phi0), np.zeros_like(phi0)],
#                            [np.sin(phi0), np.cos(phi0), np.zeros_like(phi0)],
#                            [np.zeros_like(phi0), np.zeros_like(phi0), np.ones_like(phi0)]])
#    match vec_dim:
#        case 0:
#            vec_cart = np.stack([np.linalg.matmul(rot_matrix[:, :, i], vec_cyl[:, i])
#                                  for i in range(np.atleast_2d(vec_cart.shape[1]))],
#                                axis = 1)
#        case 1:
#            vec_cart = np.stack([np.linalg.matmul(vec_cyl[i, :], rot_matrix[:, :, i].T)
#                                  for i in range(np.atleast_2d(vec_cart.shape[0]))],
#                               axis = 0)
#    return vec_cart

### UPDATED VERSIONS OF CART2CYL AND CYL2CART BASED ON MODIFICATIONS PROPOSED BY CLAUDE ###
import numpy as np


def _rotation_cart_to_cyl(phi0):
    """Rotation matrices of shape phi0.shape + (3, 3) taking Cartesian
    components to (r, phi, z) components at azimuth phi0."""
    phi = np.asarray(phi0, dtype=float)
    c, s = np.cos(phi), np.sin(phi)
    zero, one = np.zeros_like(c), np.ones_like(c)
    return np.stack(
        [
            np.stack([c, s, zero], axis=-1),
            np.stack([-s, c, zero], axis=-1),
            np.stack([zero, zero, one], axis=-1),
        ],
        axis=-2,
    )


def _apply_rotation(rot, vec, vec_dim):
    """Apply rot (..., 3, 3) to vec, whose components lie along axis vec_dim."""
    vec = np.asarray(vec, dtype=float)
    if vec.ndim == 1:                       # single vector, shape (3,)
        out = np.einsum("...ij,j->...i", rot, vec)
        return np.moveaxis(out, -1, vec_dim) if out.ndim > 1 else out
    v = np.moveaxis(vec, vec_dim, -1)       # components to the last axis
    out = np.einsum("...ij,...j->...i", rot, v)
    return np.moveaxis(out, -1, vec_dim)


def cart2cyl(vec_cart, phi0, vec_dim=0):
    rot = _rotation_cart_to_cyl(phi0)
    return _apply_rotation(rot, vec_cart, vec_dim)


def cyl2cart(vec_cyl, phi0, vec_dim=0):
    rot = np.swapaxes(_rotation_cart_to_cyl(phi0), -1, -2)   # inverse = transpose
    return _apply_rotation(rot, vec_cyl, vec_dim)
##################################################################################

## OFF-CENTRE STATION POSITION ##
def station_position(r_station, phi_station, r_shift, phi_shift, z_shift):
    """
    Computes the position of a station in Cartesian coordinates given its position in cylindrical coordinates.

    Parameters
    ----------
    r_station : float
        The radial distance of the station to the shifted centre in cylindrical coordinates.
    phi_station : float
        The azimuthal angle in radians for the station in cylindrical coordinates.
    r_shift : float
        The radial distance of the origin to the shifted centre.
    phi_shift : float
        The azimuthal angle in radians from the origin to the shifted centre.
    z_shift : float
        The height above the xy-plane in cylindrical coordinates.
    Returns 
    -------
    station_pos_cart : ndarray
        The position of the station in Cartesian coordinates. A 1D array of shape (3,).
    """
    # Convert station position from cylindrical to Cartesian coordinates
    r_shift_station = (r_shift*np.cos(phi_station-phi_shift) +
            np.sqrt(r_station**2 - r_shift**2*(np.sin(phi_station-phi_shift))**2))
    station_pos_cart = np.array([r_shift_station * np.cos(phi_station),
                                 r_shift_station * np.sin(phi_station),
                                 np.full_like(phi_station, z_shift)])

    # cyl2cart(np.array([pos_station, phi_station, z_shift*np.ones_like(phi_station)]), r_shift, phi_shift)

    return station_pos_cart

## PERCENTAGE IN AURORA CHECK ##
def perc_aurora(r_st, r_in, r_out):
    """
    Computes percentage that station is within auroral oval -- returns a string (with percentage)
 
    Parameters
    ----------
    r_st : array
        The radial distance of the station across the stations path.
          --> Important! Need to pass the distance!! not the station position.
          TODO: incorporate check to see if vector  -- then get norm for r, or just list of r values.
    r_in : float
        The inner radial distance of the auroral oval.
    r_out : float
        The outer radial distance of the auroral oval.
    
    Returns
    ----------
    str
        A string descrining if station is insiside, outside of with in the auroral oval % of time.
    """
    if np.all(r_st < np.full_like(r_st, r_in)):
        return "Inside polar cap"
    elif np.all(r_st > np.full_like(r_st, r_out)):
        return "Outside auroral oval"
    else:
        perc = sum(np.logical_and(r_st >= np.full_like(r_st, r_in),
                                  r_st <= np.full_like(r_st, r_out))) / len(r_st) * 100
        return f"Within auroral oval: {perc:.2f}%"