## IMPORTS ##

import numpy as np

## PARAMETER DEFINITIONS ##


# FUNCTIONS #
# def rect_aurora(t, duration, width, thickness, midpoint):
#     midpoint < len(t)
#     return


## ROTATIONS ##
###  CARTESIAN TO CYLINDRICAL  ###
def cart2cyl(vec_cart, r0, phi0, vec_dim=0):
    """
    Converts a vector from Cartesian to cylindrical coordinates.

    Parameters
    ----------
    vec_cart : array_like
        The vector in Cartesian coordinates.
          Either a 1D array of shape (3,)
            or a 2D array of shape (3, N) or (N, 3)
            where N is the number of vectors.
    r0 : float
        The radial distance from the origin to 
        the point of interest in cylindrical coordinates.
    phi0 : float
        The azimuthal angle in radians from the x-axis
          to the point of interest in cylindrical coordinates.
    vec_dim : int, optional
        The dimension along which the vector is defined.
        If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)).
        If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)).
        Default is 0.
    Returns
    -------
    vec_cyl : ndarray
        The vector in cylindrical coordinates.
          Either a 1D array of shape (3,)
            or a 2D array of shape (3, N) or (N, 3)
            where N is the number of vectors.
    """
    rot_matrix = np.array(
        [
            [np.cos(phi0), np.sin(phi0), 0],
            [-np.sin(phi0), np.cos(phi0), 0],
            [0, 0, 1]
        ]
    )
    match vec_dim:
        case 0:
            vec_cyl = np.linalg.matmul(rot_matrix, vec_cart)
        case 1:
            vec_cyl = np.linalg.matmul(vec_cart, rot_matrix.T)
    return vec_cyl


###  CYLINDRICAL TO CARTESIAN  ###
def cyl2cart(vec_cyl, r0, phi0, vec_dim=0):
    """
    Converts a vector from cylindrical to Cartesian coordinates.

    Parameters
    ----------
    vec_cyl : array_like
        The vector in cylindrical coordinates.
        Either a 1D array of shape (3,)
           or a 2D array of shape (3, N) or (N, 3) 
           where N is the number of vectors.
    r0 : float
        The radial distance from the origin
        to the point of interest in cylindrical coordinates.
    phi0 : float
        The azimuthal angle in radians from the x-axis
        to the point of interest in cylindrical coordinates.
    vec_dim : int, optional
        The dimension along which the vector is defined.
        If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)).
        If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)).
        Default is 0.
    Returns
    -------
    vec_cart : ndarray
        The vector in Cartesian coordinates.
        Either a 1D array of shape (3,)
          or a 2D array of shape (3, N) or (N, 3)
          where N is the number of vectors.
    """
    rot_matrix = np.array(
        [
            [np.cos(phi0), -np.sin(phi0), 0],
            [np.sin(phi0), np.cos(phi0), 0],
            [0, 0, 1]
        ]
    )
    match vec_dim:
        case 0:
            vec_cart = np.linalg.matmul(rot_matrix, vec_cyl)
        case 1:
            vec_cart = np.linalg.matmul(vec_cyl, rot_matrix.T)
    return vec_cart
