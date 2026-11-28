# IMPORTS #
import numpy as np
import scipy as sp

# PARAMETER DEFINITIONS #
BS_FACTOR = sp.constants.mu_0 / (4 * np.pi)  # Biot-Savart constant (mu0/4pi)
# FUNCTIONS #
def biot_savart(j, r, vec_dim=0):  #r0, phi0, <-- currently not using these
    """
    Computes the magnetic field at a point in space due to a current density using the Biot-Savart law.

    Parameters
    ----------
    j : array_like
        The current density vector in Cartesian coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
    r : array_like
        The position vector in Cartesian coordinates where the magnetic field is to be computed. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
    r0 : float
        The radial distance from the origin to the point of interest in cylindrical coordinates.
    phi0 : float
        The azimuthal angle in radians from the x-axis to the point of interest in cylindrical coordinates.
    vec_dim : int, optional 
        The dimension along which the vector is defined. If vec_dim=0, the vector is defined along the first axis (i.e., shape (3, N)). If vec_dim=1, the vector is defined along the second axis (i.e., shape (N, 3)). Default is 0.
    Returns 
    -------
    B : ndarray
        The magnetic field vector in Cartesian coordinates. Either a 1D array of shape (3,) or a 2D array of shape (3, N) or (N, 3) where N is the number of vectors.
    """
    dist = np.linalg.norm(r, axis=vec_dim, keepdims=True)
    B = BS_FACTOR * np.cross(j, r, axis=vec_dim) / dist ** 3
    return B

def loop_field_analytic(R, Icur, rho, dz):
    """Field (T) of a circular loop of radius R (m), current Icur (A), at
    radial distance rho (m) and height dz (m) relative to the loop plane.
    Returns (B_rho, B_z).
    Function made using Claude.
    """
    if rho == 0:
        # On axis, use the simpler formula
        Bz = sp.constants.mu_0 * Icur * R**2 / (2 * (R**2 + dz**2) ** 1.5)
        Brho = 0.0
        return Brho, Bz
    alpha2 = R**2 + rho**2 + dz**2 - 2 * R * rho
    beta2 = R**2 + rho**2 + dz**2 + 2 * R * rho
    beta = np.sqrt(beta2)
    k2 = 1 - alpha2 / beta2
    C = sp.constants.mu_0 * Icur / np.pi

    Bz = C / (2 * alpha2 * beta) * (
        (R**2 - rho**2 - dz**2) * sp.special.ellipe(k2) + alpha2 * sp.special.ellipk(k2)
    )
    Brho = C * dz / (2 * alpha2 * beta * rho) * (
        (R**2 + rho**2 + dz**2) * sp.special.ellipe(k2) - alpha2 * sp.special.ellipk(k2)
    )
    return Brho, Bz

def hall_elements(R1, R2, h, j, thickness, N, M):
    """Current elements (A*m) and positions (m) for an azimuthal ring
    with constant current density j (A/m^2) through a rectangular
    cross-section of radial width R2-R1 and vertical thickness `thickness` (m),
    centred at height h. Returns Idl (3, M*N), source (3, M*N)."""
    dR = (R2 - R1) / M
    R_j = R1 + dR * (np.arange(M) + 0.5)          # bin midpoints
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    dphi = 2 * np.pi / N
    dI = j * thickness * dR                        # A, same for every thin ring

    Rg, Pg = np.meshgrid(R_j, phi, indexing="ij")
    Rg, Pg = Rg.ravel(), Pg.ravel()

    Idl = dI * Rg * dphi * np.array([-np.sin(Pg), np.cos(Pg), np.zeros_like(Pg)])
    source = np.array([Rg * np.cos(Pg), Rg * np.sin(Pg), np.full_like(Pg, h)])
    return Idl, source

def pedersen_elements(R1, R2, h, I, N, M):
    """Radial sheet current at height h (m): total outward current I (A) through
    every circle, K_r = I/(2 pi R). Idl in A*m, returned as (3, M*N)."""
    dR = (R2 - R1) / M
    R_j = R1 + dR * (np.arange(M) + 0.5)
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    dphi = 2 * np.pi / N
    Rg, Pg = np.meshgrid(R_j, phi, indexing="ij")
    Rg, Pg = Rg.ravel(), Pg.ravel()
    Idl = I / (2 * np.pi) * dphi * dR * np.array(
        [np.cos(Pg), np.sin(Pg), np.zeros_like(Pg)]
    )
    source = np.array([Rg * np.cos(Pg), Rg * np.sin(Pg), np.full_like(Pg, h)])
    return Idl, source


def birkeland_elements(R_edge, z0, z1, I, N, Mz):
    """N parallel wires at radius R_edge from z0 to z1, total current I (A),
    positive = +z."""
    dz = (z1 - z0) / Mz
    z_j = z0 + dz * (np.arange(Mz) + 0.5)
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    Zg, Pg = np.meshgrid(z_j, phi, indexing="ij")
    Zg, Pg = Zg.ravel(), Pg.ravel()
    Idl = np.array([np.zeros_like(Pg), np.zeros_like(Pg), np.full_like(Pg, I / N * dz)])
    source = np.array([R_edge * np.cos(Pg), R_edge * np.sin(Pg), Zg])
    return Idl, source

#def ring_elements_jP_jH(R1, R2, h, jP, jH, thickness, N, M):
#    """Current elements (A*m) and positions (m) for an azimuthal ring
#    with constant current density jP (A/m^2) in r-direction
#    and jH (A/m^2) in phi-direction through a rectangular
#    cross-section of radial width R2-R1 and vertical thickness `thickness` (m),
#    centred at height h. Returns Idl (3, M*N), source (3, M*N)."""
#    if R2 <= R1:
#        raise ValueError("R2 must be greater than R1.")
#    dR = (R2 - R1) / M
#    R_j = R1 + dR * (np.arange(M) + 0.5)          # bin midpoints
#    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
#    dphi = 2 * np.pi / N
#    dA = thickness * dR                        # Cross-sectional area, same for every thin ring
#
#    Rg, Pg = np.meshgrid(R_j, phi, indexing="ij")
#    Rg, Pg = Rg.ravel(), Pg.ravel()
#
#    Idl = dA * Rg * dphi * (jH*np.array([-np.sin(Pg), np.cos(Pg), np.zeros_like(Pg)]) ## azimuthal, Hall current
#                            +jP*np.array([np.cos(Pg), np.sin(Pg), np.zeros_like(Pg)])) ## radial, Pedersen current
#    source = np.array([Rg * np.cos(Pg), Rg * np.sin(Pg), np.full_like(Pg, h)]) ## this describes the disk in which j flows.
#    return Idl, source

def closed_loop(R1, R2, h, L, I, N, M):
    parts = [
        birkeland_elements(R1, h, h + L, -I, N, M),  # down, inner edge
        pedersen_elements(R1, R2, h, +I, N, M),      # outward, sheet
        birkeland_elements(R2, h, h + L, +I, N, M),  # up, outer edge
        pedersen_elements(R1, R2, h + L, -I, N, M),  # inward, top
    ]
    return (np.concatenate([p[0] for p in parts], axis=1),
            np.concatenate([p[1] for p in parts], axis=1))