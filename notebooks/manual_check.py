# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 13:15:14 2026

@author: Kendra G
"""

import numpy as np
import scipy as sp
from scipy import signal
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from matplotlib.ticker import MultipleLocator

import geomag_model.geometry as geometry
import geomag_model.biot_savart as bsav
# import scripts.plotting as plotting

## DEFINITIONS FOR AURORAL OVAL GRID ##
N_DAY = 360 # 1440 -- 1 degree segments = 4min segments
N_DIST = 100

R_IN = 50.0 # 1.0e3 ## inner auroral radius in km
R_OUT = 150.0 # 1.5e3 ## outer auroral radius in km
H = 100.0 # 110.0  ## height over ground for auroral oval  -- in km
PHI_DAY  = np.linspace(0, 2 * np.pi, N_DAY, endpoint=False) ## distritisation of phi 
R_JS = np.linspace(R_IN, R_OUT, N_DIST) ## distritisation of r
DR_GRID = R_JS[1] - R_JS[0] #(R_OUT - R_IN)/N_DIST
DPHI_GRID = PHI_DAY[1] - PHI_DAY[0] #(2 * np.pi) / N_DIST
MLT = PHI_DAY*(24 /( 2 * np.pi))

R_GRID, PHI_GRID = np.meshgrid(R_JS, PHI_DAY)
BSAV_FACT_nT = 1.0e6*sp.constants.mu_0 / 4 * np.pi  ## prefactor and conversion into [nT*km/A]
J0 = 1.0*1.0e9  ## convert into [A/km^2]

## DEFINITIONS FOR STATION POSITION ##
PHI_ST = 0.0 ## phi position of station
R_ST_FIX = 125.0 # 1.25e3 ## radius of station in km
DR_ST = 25.0 # 0.25e3 ## shift of centre for station in km 
DPHI_ST = np.pi ## direction of shift in cylindrical coords
LIST_R_ST = np.linspace(35.0, 235.0, 11)

COMP_NAME = ["N-comp", "E-comp", "Z-comp"]
COMP_COLOR = ["darkblue", "blue", "dodgerblue"]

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

def in_aurora_damp(r_st, r_in, r_out):
    damp = np.where(((r_st > r_in) & (r_st <= r_out)), 0.1, 1.0)
    return damp
    
# plotting fct
def plot_overview(mlt, obs_xyz, db, r_in, r_out, labels=("B_x", "B_y", "B_z")):
    """Left: top-down view of the ring current and the observer path.
    Right: three stacked dB components (nT) against MLT, sharing the x-axis.

    mlt     : (N,) magnetic local time of the observer, in hours
    obs_xyz : (3, N) observer positions (m or normalised units)
    dB      : (3, N) perturbation in tesla; converted to nT here
    """
    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.3, 1]) ## rows, columns

    # left: one big axis spanning all three rows
    ax_map = fig.add_subplot(gs[:, 0])

    # right: three axes sharing x with the first one
    ax_b = [fig.add_subplot(gs[0, 1])]
    ax_b += [fig.add_subplot(gs[i, 1], sharex=ax_b[0]) for i in (1, 2)]
    
    # last plot is PSD 
    ax_psd = fig.add_subplot(gs[3, 1])

    # --- left panel ---
    ring = Wedge((0, 0), r_out, 0, 360, width=r_out - r_in, alpha=0.3, color="palegreen",
                 label="ring current")
    ax_map.add_patch(ring)
    sc = ax_map.scatter(obs_xyz[0], obs_xyz[1], c=mlt, cmap="twilight_shifted", s=12,
                        label="observer path")
    ax_map.plot(0, 0, "k+", ms=10)                      # origin / pole
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x")
    ax_map.set_ylabel("y")
    ax_map.legend(loc="upper right")
    fig.colorbar(sc, ax=ax_map, label="MLT (h)", shrink=0.8)

    # --- right panels ---
    ## DAILY VARIATION ##
    for ax, series, label in zip(ax_b, db, labels):
        ax.plot(mlt, series)                       # T -> nT (before inputting)
        ax.set_ylabel(f"Δ{label} (nT)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
    for ax in ax_b[:-1]:
        ax.tick_params(labelbottom=False)                # hide x labels except bottom
    # ax_b[]
    ax_b[2].set_xlabel("MLT (h)")

    # POWER SPECTRAL DENSITY ##
    tRes = (86400) / len(mlt) # calculates the resolution, assumption is that 1 day of data is passed.
    day_lines = 1/(np.array([6, 8, 12, 24])*60**2)  # definition of daily harmonics in Hz
    period_lines = np.array([6, 8, 12, 24]) # to use for label of daily harmonics -- periodicities instead of frequencies
    for cur_db, cur_label in zip(db, labels):
        delB_extarr = np.tile(cur_db, (365, 1))
        X_f = sp.fft.fftshift(sp.fft.fft(delB_extarr-np.mean(delB_extarr), axis=0))
        fr = sp.fft.fftshift(sp.fft.fftfreq(len(delB_extarr), tRes))  # frequency values
        days_posn = np.searchsorted(fr, day_lines)
        PSD = abs(X_f)**2
        ax_psd.semilogy(period_lines[:], PSD[days_posn[:], 0], "-xr")
        ax_psd.set_xlabel("Period (h)")
        ax_psd.set_ylabel("PSD (nT^2/Hz)")

    return fig, ax_map, ax_b

def plot_overview_wPSD(mlt, obs, db, r_in, r_out, labels, colors):
    """Left: top-down view of the ring current and the observer path.
    Right: three stacked dB components (nT) against MLT, sharing the x-axis.

    mlt     : (N,) magnetic local time of the observer, in hours
    obs_xyz : (3, N) observer positions (m or normalised units)
    dB      : (3, N) perturbation in tesla; converted to nT here
    """
    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, width_ratios=[1.3, 1, 1]) ## rows, columns

    # left: one big axis spanning all three rows
    ax_map = fig.add_subplot(gs[:, 0])

    # right: three axes sharing x with the first one
    ax_b = [fig.add_subplot(gs[0, 1])]
    ax_b += [fig.add_subplot(gs[i, 1], sharex=ax_b[0]) for i in (1, 2)]
    
    # last plot is PSD 
    ax_psd = [fig.add_subplot(gs[0, 2])]
    ax_psd += [fig.add_subplot(gs[i, 2], sharex=ax_psd[0]) for i in (1, 2)]

    # --- left panel ---
    ring = Wedge((0, 0), r_out, 0, 360, width=r_out - r_in, alpha=0.3, color="palegreen",
                 label="Auroral Oval")
    ax_map.add_patch(ring)
    sc = ax_map.scatter(obs[0], obs[1], c=mlt, cmap="twilight_shifted", s=12,
                        label="station path")
    ax_map.plot(0, 0, "k+", ms=10)                      # origin / pole
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x")
    ax_map.set_ylabel("y")
    # ax_map.legend(loc="upper right")
    ax_map.legend(loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False)
    fig.colorbar(sc, ax=ax_map, label="MLT (h)", shrink=0.8)

    # --- middle panels ---
    ## DAILY VARIATION ##
    for ax, series, c_lab, c_col in zip(ax_b, db, labels, colors):
        ax.plot(mlt, series, c_col)                       # T -> nT (before inputting)
        ax.set_ylabel(f"ΔB-{c_lab} (nT)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
    for ax in ax_b[:-1]:
        ax.tick_params(labelbottom=False)                # hide x labels except bottom
    ax_b[2].set_xlabel("MLT (h)")
    ax_b[0].set_title("Daily variation")
    ax_b[0].set_xlim(0, 24)
    ax_b[0].xaxis.set_major_locator(MultipleLocator(3))   # shared, so applies to all three
    
    # --- right panels ---
    # POWER SPECTRAL DENSITY ##
    tRes = (86400) / len(mlt) # calculates the resolution, assumption is that 1 day of data is passed.
    day_lines = 1/(np.array([6, 8, 12, 24])*60**2)  # definition of daily harmonics in Hz
    period_lines = np.array([6, 8, 12, 24]) # to use for label of daily harmonics -- periodicities instead of frequencies
  
    for cur_ax, cur_db, cur_lab, cur_col in zip(ax_psd, db, labels, colors):
        delB_extarr = np.tile(cur_db, 7)
        fr, PXX = signal.periodogram(x = delB_extarr, fs=1/tRes, detrend='constant')
        days_posn = np.searchsorted(fr, day_lines)
        # cur_ax.loglog(fr, PXX, 'k')
        cur_ax.semilogy(period_lines, PXX[days_posn], cur_col, marker='x') #period_lines
        cur_ax.set_ylabel(f"PSD-{cur_lab} (nT^2/Hz)")
    for ax in ax_psd[:-1]:
        ax.tick_params(labelbottom=False)                # hide x labels except bottom
    ax_psd[0].set_title("PSD at daily periods")
    ax_psd[2].set_xlabel("Period (h)")
    ax_psd[0].xaxis.set_major_locator(MultipleLocator(2))

    return fig, ax_map, ax_b, ax_psd

def _crossings(r_st, r_edge, mlt, interpolate=True):
    """MLT value(s) where r_st crosses r_edge (there can be several)."""
    r_st, mlt = np.asarray(r_st, float), np.asarray(mlt, float)
    d = r_st - r_edge

    # sign change between sample i and i+1
    i = np.where(d[:-1] * d[1:] < 0)[0]
    if interpolate:
        frac = d[i] / (d[i] - d[i + 1])                  # linear interpolation
        found = mlt[i] + frac * (mlt[i + 1] - mlt[i])
    else:
        nearest = np.where(np.abs(d[i]) <= np.abs(d[i + 1]), i, i + 1)
        found = mlt[nearest]                             # closest sample

    # samples that sit on the boundary (within tolerance)
    exact = mlt[np.isclose(d, 0.0)]
    return np.unique(np.concatenate([found, exact]))


def mlt_crossing(r_st, r_in, r_out, mlt, interpolate=True):
    return {
        "in": _crossings(r_st, r_in, mlt, interpolate),
        "out": _crossings(r_st, r_out, mlt, interpolate),
    }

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
    B_h_st[:, i_phi] = (BSAV_FACT_nT * np.sum(
        (R_GRID * DR_GRID * DPHI_GRID # dA
         /np.linalg.norm(R_DASH) **3)
         * np.linalg.cross(J_HALL, R_DASH, axis=0),
         axis=(1,2)
        ))
    # B -- PEDERSEN CURRENTS CONTRIBUTION
    B_p_st[:, i_phi] = BSAV_FACT_nT * np.sum(
        (R_GRID * DR_GRID * DPHI_GRID #dA
         /np.linalg.norm(R_DASH) **3)
         * np.linalg.cross(J_PEDERSEN, R_DASH, axis=0),
         axis=(1,2)
        )

# %% rotate db into nez frame
# define current segments
J_HALL = j_phi(J0, PHI_GRID, "Hall") 
J_PEDERSEN = j_phi(J0, PHI_GRID, "Pedersen") 
# define dA across grid
D_AREA = R_GRID * DR_GRID * DPHI_GRID

for curR_st in LIST_R_ST[:]:
    # curR_st = 150.
    B_h_st = np.empty((3, N_DAY))
    B_p_st = np.empty((3, N_DAY))
    
    for i_phi, cur_phi_st in enumerate(PHI_DAY):
        CURRENT_R_ST = r_station(curR_st, cur_phi_st, DR_ST, DPHI_ST)
        R_DASH = r_dist_st2cur(CURRENT_R_ST, cur_phi_st, 0.0,
                              R_GRID, PHI_GRID, H)
        
        # B -- HALL CURRENTS CONTRIBUTION
        B_h_st[:, i_phi] = (BSAV_FACT_nT * np.sum(
            (D_AREA # dA
             /np.linalg.norm(R_DASH) **3)
             * np.linalg.cross(J_HALL, R_DASH, axis=0),
             axis=(1,2)
            ))
        # B -- PEDERSEN CURRENTS CONTRIBUTION
        B_p_st[:, i_phi] = BSAV_FACT_nT * np.sum(
            (D_AREA #dA
             /np.linalg.norm(R_DASH) **3)
             * np.linalg.cross(J_PEDERSEN, R_DASH, axis=0),
             axis=(1,2)
            )
    ############################################################
    all_st_r = r_station(curR_st, PHI_DAY, DR_ST, DPHI_ST)
    obs = geometry.station_position(r_station=curR_st, phi_station=PHI_DAY,
                           r_shift=DR_ST, phi_shift=DPHI_ST, z_shift=0.0)
    damp_pina = np.array([np.ones_like(all_st_r), 
                          in_aurora_damp(all_st_r, R_IN, R_OUT),
                          np.ones_like(all_st_r)])
    B_full = (B_h_st + B_p_st ) ## in nT
    B_nez = geometry.cart2cyl(B_full, PHI_DAY, vec_dim=0)*damp_pina
    
    # b_nez_h = geometry.cart2cyl(B_h_st, PHI_DAY, vec_dim=0)  ## only Hall contributions
    # b_nez_p = geometry.cart2cyl(B_p_st, PHI_DAY, vec_dim=0)  ## only Pedresen contributions
    
    ## %% Hall + Pedersen current visualisation
    fig, ax_map, ax_b, ax_psd = plot_overview_wPSD(MLT, obs, B_nez,
                       R_IN, R_OUT, COMP_NAME, COMP_COLOR)
    
    aur_label = geometry.perc_aurora(np.linalg.norm(obs, axis=0),
                                     R_IN, R_OUT)
    ax_map.set_title(f"{aur_label}, R_shift:{curR_st}")
    fig.savefig(f"figures/model_Rst={curR_st}.pdf", transparent=True)
    plt.close(fig)
    