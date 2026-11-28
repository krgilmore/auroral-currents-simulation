## IMPORTS ##
from unittest import case

import numpy as np
import scipy as sp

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
        The vector in Cartesian coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
    r0 : float
        The radial distance from the origin to the point of interest in cylindrical coordinates.
    phi0 : float
        The azimuthal angle in radians from the x-axis to the point of interest in cylindrical coordinates.
    vec_dim : int, optional
        The dimension along which the vector is defined. If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)). If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)). Default is 0.
    Returns 
    -------
    vec_cyl : ndarray   
        The vector in cylindrical coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
    """
    rot_matrix = np.array([[np.cos(phi0), np.sin(phi0), 0],
                            [-np.sin(phi0), np.cos(phi0), 0],
                            [0, 0, 1]])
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
        The vector in cylindrical coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.    
    r0 : float
        The radial distance from the origin to the point of interest in cylindrical coordinates.
    phi0 : float
        The azimuthal angle in radians from the x-axis to the point of interest in cylindrical
        coordinates.
    vec_dim : int, optional 
            The dimension along which the vector is defined. If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)). If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)). Default is 0.
    Returns 
    -------
    vec_cart : ndarray
        The vector in Cartesian coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
    """
    rot_matrix = np.array([[np.cos(phi0), -np.sin(phi0), 0],
                            [np.sin(phi0), np.cos(phi0), 0],
                            [0, 0, 1]])
    match vec_dim:
        case 0:
            vec_cart = np.linalg.matmul(rot_matrix, vec_cyl)
        case 1:
            vec_cart = np.linalg.matmul(vec_cyl, rot_matrix.T)
    return vec_cart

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
    pos_station = (r_shift*np.cos(phi_station-phi_shift) +
            np.sqrt(r_station**2 - r_shift**2*(np.sin(phi_station-phi_shift))**2))
    station_pos_cart = cyl2cart(np.array([pos_station, phi_station, z_shift*np.ones_like(phi_station)]))
    
    return station_pos_cart