# IMPORTS #
import numpy as np

# PARAMETER DEFINITIONS #


# FUNCTIONS #
## HALL CURRENT DENSITY ##
def j_hall(phi_mlt, j0, location, midpoint, duration):
    """
    Computes the Hall current density based on the provided parameters.
    --> based on simple set up: Imagine a station moving in and out
      of a block of aurora, in what direction would the Hall current flow?
        Here, we assume that the current density is constant
         and just flips sign at the midpoint (usually midnight).

    Parameters
    ----------
    phi_mlt : array_like
        Magnetic local time in radians.
    j0 : float
        Reference current density.
    location : str
        Location of the current system ("polar" or "auroral").
    midpoint : int
        Midpoint of the current system.
    duration : int
        Duration of the current system.

    Returns
    -------
    j_h : array_like
        Hall current density. In the simplified model,
        this current flows in the x-direction i.e. E-W, following the station's motion.
    """
    j_h = np.zeros_like(phi_mlt)
    match location:
        case "polar":
            j_h = j0 * np.sin(phi_mlt)

        case "auroral":
            if duration % 2:
                j_h[midpoint - int(0.5 * duration) : midpoint] = j0
                j_h[midpoint + 1 : midpoint + int(0.5 * duration)] = -j0
            else:
                j_h[midpoint - int(0.5 * duration) : midpoint] = j0
                j_h[midpoint : midpoint + int(0.5 * duration)] = -j0

    return j_h


## PEDERSEN CURRENT DENSITY ##
def j_pedersen(phi_mlt, j0, location, midpoint, duration):
    """
    Computes the Pedersen current density based on the provided parameters.
    --> based on simple set up: Imagine a station moving in and out
      of a block of aurora, in what direction would the Pedersen current flow?
        Here, we assume that the current density is constant
          and just flips sign at the midpoint (usually midnight).

    Parameters
    ----------
    phi_mlt : array_like
        Magnetic local time in radians.
    j0 : float
        Reference current density.
    location : str
        Location of the current system ("polar" or "auroral").
    midpoint : int
        Midpoint of the current system.
    duration : int
        Duration of the current system.

    Returns
    -------
    j_p : array_like
        Pedersen current density. In the simplified version,
          this current flows in the y-direction i.e. N-S.
    """
    j_p = np.zeros_like(phi_mlt)
    match location:
        case "polar":
            j_p = j0 * np.sin(phi_mlt)

        case "auroral":
            if duration % 2:
                j_p[midpoint - int(0.5 * duration) : midpoint] = j0
                j_p[midpoint + 1 : midpoint + int(0.5 * duration)] = -j0
            else:
                j_p[midpoint - int(0.5 * duration) : midpoint] = j0
                j_p[midpoint : midpoint + int(0.5 * duration)] = -j0

    return j_p


## BIRKELAND CURRENT DENSITY ##
def j_birkeland(phi_mlt, j0, location, midpoint, duration):
    """
    Computes the Birkeland current density based on the provided parameters.
    --> based on simple set up: Imagine a station moving in and out
      of a block of aurora, in what direction would the Birkeland current flow?
        Here, we assume that the current density is constant
          and just flips sign at the midpoint (usually midnight).
    We either consider being closer to the polar or equatorial boundary.

    Parameters
    ----------
    phi_mlt : array_like
        Magnetic local time in radians.
    j0 : float
        Reference current density.
    location : str
        Location of the current system ("polar" or "equatorial").
    midpoint : int
        Midpoint of the current system.
    duration : int
        Duration of the current system.

    Returns
    -------
    j_b : array_like
        Birkeland current density. This current flows in the z-direction.
    """
    j_b = np.zeros_like(phi_mlt)
    match location:
        case "polar":
            if duration % 2:
                j_b[midpoint - int(0.5 * duration) : midpoint] = -j0
                j_b[midpoint + 1 : midpoint + int(0.5 * duration)] = j0
            else:
                j_b[midpoint - int(0.5 * duration) : midpoint] = -j0
                j_b[midpoint : midpoint + int(0.5 * duration)] = j0

        case "equatorial":
            if duration % 2:
                j_b[midpoint - int(0.5 * duration) : midpoint] = j0
                j_b[midpoint + 1 : midpoint + int(0.5 * duration)] = -j0
            else:
                j_b[midpoint - int(0.5 * duration) : midpoint] = j0
                j_b[midpoint : midpoint + int(0.5 * duration)] = -j0

    return j_b
