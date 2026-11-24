# IMPORTS #
import numpy as np
import scipy as sp

# PARAMETER DEFINITIONS #
BS_FACTOR = sp.constants.mu_0 / (4 * np.pi)  # Biot-Savart constant (mu0/4pi)


# FUNCTIONS #
def biot_savart(j, r, vec_dim=0):  # r0, phi0, <-- currently not using these
    """
    Computes the magnetic field at a point in space
      due to a current density using the Biot-Savart law.

    Parameters
    ----------
    j : array_like
        The current density vector in Cartesian coordinates.
          Either a 1D array of shape (3,) or a 2D array of shape (3, N) 
          or (N, 3) where N is the number of vectors.
    r : array_like
        The position vector in Cartesian coordinates,
          where the magnetic field is to be computed.
            Either a 1D array of shape (3,) or a 2D array of shape (3, N)
              or (N, 3) where N is the number of vectors.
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
    B : ndarray
        The magnetic field vector in Cartesian coordinates.
         Either a 1D array of shape (3,) or a 2D array of shape (3, N)
           or (N, 3) where N is the number of vectors.
    """
    dist = np.linalg.norm(r, axis=vec_dim, keepdims=True)
    B = BS_FACTOR * np.cross(j, r, axis=vec_dim) / dist**3
    return B
