# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 13:15:14 2026

@author: Kendra G
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

import geomag_model.geometry as geometry

## DEFINITIONS FOR AURORAL OVAL GRID ##
N_DAY = 1440
N_DIST = 1000

R_IN = 10.0 ## inner auroral radius
R_OUT = 20.0 ## outer auroral radius
H = 100.0  ## height over ground for auroral oval
PHI_DAY  = np.linspace(0, 2 * np.pi, N_DAY, endpoint=False) ## distritisation of phi 
R_JS = np.linspace(R_IN, R_OUT, N_DIST) ## distritisation of r

R_GRID, PHI_GRID = np.meshgrid(R_JS, PHI_DAY)
BSAV_FACT = sp.constants.mu_0 / 4 * np.pi
J0 = 1.0

## DEFINITIONS FOR STATION POSITION ##
PHI_ST = 0.0 ## phi positio of station
R_ST_FIX = 15.0 ## radius of station
DR_ST = 2.5 ## shift of centre for station
DPHI_ST = 0.0 ## direction of shift in cylindrical coords

def r_station(r_st, phi_st, r_shift, phi_shift):
    """
    Calculate the radius of an off centre circle.

    Parameters
    ----------
    r_st : float
        radius of 'new' circle.
    phi_st : float/ array of floats
        location in rad.
    r_shift : float
        distance that 'new' circle centre is shifted from origin.
    phi_shift : float
        direction that 'new' circle centre is shifted from origin.

    Returns
    -------
    r_ov: float
        distance to origin for a given phi_st and r_st.
    """
    r_ov = (r_shift*np.cos(phi_st-phi_shift) +
            np.sqrt(r_st**2 - r_shift**2*(np.sin(phi_st-phi_shift))**2))
    return r_ov

import numpy as np


def j_phi(j, phi, cur_type):
    """Sheet current vector (Cartesian) with a sign flip at phi = 0 and pi.

    j        : float or array broadcastable to phi (A/m)
    phi      : float or array of any shape (rad); wrapped to [0, 2*pi)
    cur_type : "Hall" (along r-hat) or "Pedersen" (along phi-hat)

    Returns an array of shape (3, *phi.shape) holding (x, y, z) components.
    """
    phi = np.mod(np.asarray(phi, dtype=float), 2 * np.pi)   # map to [0, 2*pi)
    j = np.asarray(j, dtype=float)

    # +j for 0 < phi <= pi, -j otherwise (the same intervals as your original)
    j_flipped = np.where((phi > 0) & (phi <= np.pi), j, -j)

    match cur_type:
        case "Pedersen":
            direction = (np.cos(phi), np.sin(phi), np.zeros_like(phi))
        case "Hall":
            direction = (-np.sin(phi), np.cos(phi), np.zeros_like(phi))
        case _:
            raise ValueError(f"Unknown current type: {cur_type!r}")

    return j_flipped * np.stack(direction, axis=0)

def r_dist_st2cur(r_st, phi_st, z_st, r_cur, phi_cur, z_cur):
    x = r_cur * np.cos(phi_cur) - r_st * np.cos(phi_st)
    y = r_cur * np.sin(phi_cur) - r_st * np.sin(phi_st)
    z = z_cur - z_st
    x, y, z = np.broadcast_arrays(x, y, z)   # make the shapes match
    return np.stack([x, y, z], axis=0)

# %% CALCULATING THE B CONTRIBUTIONS FROM HALL & PEDERSEN -- FOR 1 FIXED ST_POS
CURRENT_R_ST = r_station(R_ST_FIX, PHI_ST, DR_ST, DPHI_ST)
R_DASH = r_dist_st2cur(CURRENT_R_ST, PHI_ST, 0.0,
                      R_GRID, PHI_GRID, H)

J_HALL = j_phi(J0, PHI_GRID, "Hall") 
J_PEDERSEN = j_phi(J0, PHI_GRID, "Pedersen") 

# B -- HALL CURRENTS CONTRIBUTION
B_h = BSAV_FACT * np.sum(
    (R_GRID /np.linalg.norm(R_DASH) **3)
     * np.linalg.cross(J_HALL, R_DASH, axis=0),
     axis=(1,2)
    )
# B -- PEDERSEN CURRENTS CONTRIBUTION
B_p = BSAV_FACT * np.sum(
    (R_GRID /np.linalg.norm(R_DASH) **3)
     * np.linalg.cross(J_PEDERSEN, R_DASH, axis=0),
     axis=(1,2)
    )


# %% CALCULATING THE B CONTRIBUTIONS FROM HALL & PEDERSEN -- FOR 1 FIXED ST_POS ACROSS 1 DAY
B_h_st = np.empty((3, N_DAY))
B_p_st = np.empty((3, N_DAY))

for i_phi, cur_phi_st in enumerate(PHI_DAY):
    CURRENT_R_ST = r_station(R_ST_FIX, cur_phi_st, DR_ST, DPHI_ST)
    R_DASH = r_dist_st2cur(CURRENT_R_ST, cur_phi_st, 0.0,
                          R_GRID, PHI_GRID, H)
    
    J_HALL = j_phi(J0, PHI_GRID, "Hall") 
    J_PEDERSEN = j_phi(J0, PHI_GRID, "Pedersen") 
    
    # B -- HALL CURRENTS CONTRIBUTION
    B_h_st[:, i_phi] = (BSAV_FACT * np.sum(
        (R_GRID * J_HALL /np.linalg.norm(R_DASH) **3)
         * np.linalg.cross(J_HALL, R_DASH, axis=0),
         axis=(1,2)
        ))
    # B -- PEDERSEN CURRENTS CONTRIBUTION
    B_p_st[:, i_phi] = BSAV_FACT * np.sum(
        (R_GRID * J_PEDERSEN /np.linalg.norm(R_DASH) **3)
         * np.linalg.cross(J_PEDERSEN, R_DASH, axis=0),
         axis=(1,2)
        )

# %%
B_full = B_h_st + B_p_st
B_nez = geometry.cart2cyl(B_full, PHI_DAY, vec_dim=0)
fig, ax = plt.subplots(nrows = 3)
ax[0].plot(PHI_DAY, B_nez[0, :], '.-r')
ax[0].set_title('N-comp')
ax[1].plot(PHI_DAY, B_nez[1, :], '.-g')
ax[1].set_title('E-comp')
ax[2].plot(PHI_DAY, B_nez[-1, :], '.b')
ax[2].set_title('Z-comp')