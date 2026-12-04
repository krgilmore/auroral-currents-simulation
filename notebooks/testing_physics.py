# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 09:54:10 2026

@author: Kendra G
"""
# PACKAGES #
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import scipy as sp
# OWN PROJECT #
import geomag_model.biot_savart as bsav
import geomag_model.currents as currents
import geomag_model.geometry as geometry
# from geomag_model.currents import j_birkeland, j_hall, j_pedersen
# from geomag_model.geometry import cart2cyl, cyl2cart, station_position

# PARAMETERS #
DPTS = 1440
N = 96
mlt = np.linspace(0, 2*np.pi, DPTS)
phi_15min = np.linspace(0, 2 * np.pi, N, endpoint=False)

dur = [0., 0.25, 0.5, 0.75, 1.] ## % spent in auroral oval
j0 = [0., 10., 20.] ## 0-case, test1, double test1
height = [0., 1.] ## vertical distance to current system


R_RING = 1.0 ## radius of ring current
H_RING = 1.0 ## height shift of current

## AURORAL OVAL AND CURRENT DEFINITIONS
R_IN = 1.0
R_OUT = 2.0
H = 1.0
L = 100.0
CURI = 1.0
N_LRES = 48
ETA = 0.1

PHI_SHIFT = np.pi
R_ST = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 5.0, 10.0]
DELR = 0.25

# %% FUNCTIONS #
def r_distance(x0_pos, h0, j_pos, x_path):
    """
    Little tester function to determine the distance
    between current system and station.

    Parameters
    ----------
    x0_pos : float
        reference view point.
    h0 : float
        Height of current system.
    j_pos : array
        describes the position of the current.
    x_path : array
        float array describing the positions of the station.

    Returns
    -------
    array float
        distance between station and currents in xyz coordinates.
        
        
    ---> this function might be not needed any more and could be removed!
    """
    r_dist = np.stack([(x_path-x0_pos)*j_pos, ## x-comp
                       np.zeros_like(x_path),  ## y-comp
                       h0*np.ones_like(x_path)]) ## z-comp
    return r_dist

# %% # CURRENT SET UP TEST ##
for cdur in dur:
    print(f'Duration:{cdur}')
    for jcur in j0:
        print(f'Current j0:{jcur}')
        jh = currents.j_hall(mlt, jcur, "auroral", int(0.5*DPTS), int(cdur*DPTS))
        jp = currents.j_pedersen(mlt, jcur, "auroral", int(0.5*DPTS), int(cdur*DPTS))

        print(f'SUM j_h: {np.sum(jh)} & SUM j_p: {np.sum(jp)}')

# %% DEFINITIONS OF CURRENTS -- FOCUS ON HALL CURRENT
SEL_DUR = dur[2]
## TEST 0 -- CURRENT = 0 ##
jh0 = currents.j_hall(mlt, j0[0], "auroral", int(0.5*DPTS), int(SEL_DUR*DPTS))
jp0 = np.zeros_like(jh0) # j_pedersen(mlt, j0[0], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jb0 = np.zeros_like(jh0) # j_birkeland(mlt, j0[0], "polar", int(0.5*dpts), int(sel_dur*dpts))

j_full0 = np.stack([jh0, jp0, jb0])

## TEST 1  -- CURRENT = J1 ##
jh1 = currents.j_hall(mlt, j0[1], "auroral", int(0.5*DPTS), int(SEL_DUR*DPTS))
jp1 = np.zeros_like(jh1) # j_pedersen(mlt, j0[1], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jb1 = np.zeros_like(jh1) # j_birkeland(mlt, j0[1], "polar", int(0.5*dpts), int(sel_dur*dpts))

j_full1 = np.stack([jh1, jp1, jb1])

## TEST 2 -- CURRENT = 2*J1 ##
jh2 = currents.j_hall(mlt, j0[2], "auroral", int(0.5*DPTS), int(SEL_DUR*DPTS))
jp2 = np.zeros_like(jh2) # j_pedersen(mlt, j0[2], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jb2 = np.zeros_like(jh2) # j_birkeland(mlt, j0[2], "polar", int(0.5*dpts), int(sel_dur*dpts))

j_full2 = np.stack([jh2, jp2, jb2])

# %%# DEFINITION OF R AND CALCUALTION OF DELTA B WITH DIFFERENT CURRENT STRENGTHS
db0, db1, db2 = np.zeros_like(j_full0), np.zeros_like(j_full2), np.zeros_like(j_full2)

for i_pos, c_pos in enumerate(mlt):
    r_pos = r_distance(c_pos, height[1], np.array(jh0, dtype=bool), mlt)

    db0[:, i_pos] = np.nansum(bsav.biot_savart(j_full0, r_pos, 0, 0, 0), axis=1) ## TEST 0
    db1[:, i_pos] = np.nansum(bsav.biot_savart(j_full1, r_pos, 0, 0, 0), axis=1) ## TEST 1
    db2[:, i_pos] = np.nansum(bsav.biot_savart(j_full2, r_pos, 0, 0, 0), axis=1) ## TEST 2
    # deltaB0 = biot_savart(j_full0, r_pos, 0, 0, 0) ## TEST 0
    # deltaB1 = biot_savart(j_full1, r_pos, 0, 0, 0) ## TEST 1
    # deltaB2 = biot_savart(j_full2, r_pos, 0, 0, 0) ## TEST 2

# %% CALCULATE GENERATE B FROM A CLOSED RING CURRENT --> ALL IN ONE DIRECTION
# Ring current is displaced by h in the z direction and no shift
# in x or y direction, the view point is at the origin

# current description in cylindrical coordinates
j_ring_cyl = np.array([np.zeros_like(mlt),  ## r-direction
                           np.ones_like(mlt),    ## phi-direction
                           np.zeros_like(mlt)]) ## z-direction

# r pointing vector i.e. between dj and viewer at (0,0,0) in cylindrical coordinates
r_ring_cyl = np.array([R_RING*np.ones_like(mlt),   ## r-direction
                               np.zeros_like(mlt),          ## phi-direction
                               H_RING*np.ones_like(mlt)])  ## z-direction

## change j and r descriptions into cartesian from cylindrical
j_ring = np.zeros_like(j_ring_cyl)
r_pos_ring = np.zeros_like(r_ring_cyl)
for i_phi0, c_phi0 in enumerate(mlt):
    j_ring[:, i_phi0] = geometry.cyl2cart(j_ring_cyl[:, i_phi0], R_RING, c_phi0, vec_dim=0)
    r_pos_ring[:, i_phi0] = geometry.cyl2cart(r_ring_cyl[:, i_phi0], R_RING, c_phi0, vec_dim=0)

# Expected and calculated B from ring current
B_ring = np.nansum(bsav.biot_savart(j_ring, r_pos_ring, 0, 0, 0), axis=1)
B_EXP = [0, 0, (sp.constants.mu_0*1*R_RING**2)/(2*(H_RING**2+R_RING**2)**(3/2))]

print(f'Expected and calculated B for a ring current with R:{R_RING}, h: {H_RING}, and j0: 1')
print(f'both versions conclude the same: {B_ring == B_EXP}')

# %% testing out newest modified function -- finite width disk with Hall and Pedersen currents
Idl, source = bsav.ring_elements_jP_jH(10., 15., 10., 1., 1., 0.01, 128, 128)

obs = np.array([0.0, 0.0, 1.])[:, None]
B_finring = bsav.biot_savart(Idl, obs - source).sum(axis=1)

# %% PLOTTING FUNCTION FOR AURORA AND DELTA B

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
    tRes = (86400) / len(mlt)
    day_lines = day_lines = 1/(np.array([6, 8, 12, 24])*60**2)
    period_lines = np.array([6, 8, 12, 24])
    for cur_db, cur_label in zip(db, labels):
        delB_extarr = np.tile(cur_db, (365, 1))
        X_f = sp.fft.fftshift(sp.fft.fft(delB_extarr-np.mean(delB_extarr), axis=0))
        fr = sp.fft.fftshift(sp.fft.fftfreq(len(delB_extarr), tRes))  # frequency values
        days_posn = np.searchsorted(fr, day_lines)
        # x_fr = sp.fft.fftshift(sp.fft.fftfreq(600))#, 1)
        PSD = abs(X_f)**2
        ax_psd.semilogy(period_lines[:], PSD[days_posn[:], 0], "-xr") # fr[days_posn[1:]]

    return fig, ax_map, ax_b

# %% test results from rotating station


## DESCRIPTION OF THE CURRENT SOURCE ##
Idl, src = bsav.closed_loop(R_IN, R_OUT, H, L, CURI, N, N)

# %% Trying out different radius of station
## SHIFTED STATION DESCRIPTION ##

for curR_st in R_ST:
    pos_station = geometry.station_position(curR_st, phi_15min, DELR, PHI_SHIFT, 0.0)
    ## CALCULATINON OF MAGNETIC FIELD PERTUBATION ##
    b_full = np.empty_like(pos_station)
    for c_pos in range(N):
        b_full[:, c_pos] = bsav.biot_savart(Idl, pos_station[:,c_pos][:, None]
                                            - src).sum(axis=1)

    ## PLOT OF RESULTING MAGNETIC PERTUBATION + AURORAL OVAL + STATION PATH ##

    # plt.plot(B_full[0,:])

    fig, ax_map, ax_b = plot_overview((24 / (2 * np.pi))*phi_15min,
                                      pos_station, b_full, r_in = R_IN, r_out = R_OUT)
    ax_map.set_title(f"R_shift:{curR_st}")
    plt.show()


# %% TESTING OUT NEW IMPLIMENTATIONS WHICH INCLUDE POLAR CAP CURRENT
# AND J THAT FLIPS AT 0:00 AND 12:00

# pos_st_test = geometry.station_position(curR_st, phi_15min, DELR, PHI_SHIFT, 0.0)
# db_approx =  bsav.total_B(bsav.hall_system(R_IN, R_OUT, H, CURI, N, N_LRES),#,
#                            # bsav.pedersen_system(R_IN, R_OUT, H, L, CURI, ETA, N, N_LRES, N_LRES)],
#                           pos_st_test[:,0])

for curR_st in R_ST[2:5]:
    pos_st_test = geometry.station_position(curR_st, phi_15min, DELR, PHI_SHIFT, 0.0)
    ## CALCULATINON OF MAGNETIC FIELD PERTUBATION ##
    db_approx = np.empty_like(pos_st_test)
    for c_pos in range(N):
        full_syst = (bsav.hall_system(R_IN, R_OUT, H, CURI, N, N_LRES) +
                     bsav.pedersen_system(R_IN, R_OUT, H, L, CURI, ETA, N, N_LRES, N_LRES))
        # full_syst.extend(bsav.pedersen_system(R_IN, R_OUT, H, L, CURI, ETA, N, N_LRES, N_LRES))
        db_approx[:, c_pos] = bsav.total_B(full_syst, #bsav.hall_system(R_IN, R_OUT, H, CURI, N, N_LRES),#,
                                   # bsav.pedersen_system(R_IN, R_OUT, H, L, CURI, ETA, N, N_LRES, N_LRES)],
                                  pos_st_test[:,0])

    ## PLOT OF RESULTING MAGNETIC PERTUBATION + AURORAL OVAL + STATION PATH ##

    # plt.plot(B_full[0,:])

    fig, ax_map, ax_b = plot_overview((24 / (2 * np.pi))*phi_15min,
                                      pos_st_test, db_approx, r_in = R_IN, r_out = R_OUT)
    aur_label = geometry.perc_aurora(np.linalg.norm(pos_st_test, axis=0),
                                     R_IN, R_OUT)
    ax_map.set_title(f"{aur_label}, R_shift:{curR_st}")
    plt.show()

# %% in aurora check
r_st = geometry.station_position(2.5*R_OUT, phi_15min, DELR, PHI_SHIFT, 0.0)
if np.all(np.linalg.norm(r_st, axis=0) < np.full_like(r_st, R_IN)):
    print("Inside polar cap")
elif np.all(np.linalg.norm(r_st, axis=0) > np.full_like(r_st, R_OUT)):
    print("Outside auroral oval")
else:
    perc = sum(np.logical_and(r_st >= np.full_like(r_st, R_IN),
                              r_st <= np.full_like(r_st, R_OUT))) / len(r_st) * 100
    print(f"Within auroral oval: {perc}%") #:.2f

plt.plot(phi_15min, np.linalg.norm(r_st, axis=0), '-g')
plt.plot(phi_15min, np.full(N, R_IN), '--b')
plt.plot(phi_15min, np.full(N, R_OUT), '--b')

###############################################################################
# %% suggestion from claude:
def delta_B_along_path(obs_xyz, parts):
    """B (T) at each observer position, from a list of (Idl, source) pairs.

    obs_xyz : (3, K) station positions (m)
    returns : (3, K) Cartesian components (B_x, B_y, B_z)
    """
    Idl = np.concatenate([p[0] for p in parts], axis=1)   # concatenate once
    src = np.concatenate([p[1] for p in parts], axis=1)
    B = np.empty(obs_xyz.shape)
    for k in range(obs_xyz.shape[1]):
        r = obs_xyz[:, k : k + 1] - src                    # source -> station
        B[:, k] = bsav.biot_savart(Idl, r).sum(axis=1)
    return B

def mlt_to_phi(mlt):
    """phi = 0 at noon, +pi/2 at dusk (18 MLT)."""
    return (np.asarray(mlt, float) - 12.0) * np.pi / 12.0

# --- geometry (SI units) ---
h = 110e3                  # ionospheric current sheet height above the ground (m)
L = 1.0e6                  # top of the Birkeland wires: a modelling choice, check its effect
R1, R2 = 1.0e6, 1.5e6      # polar cap edge and oval outer edge (m)
K_H, K_P, eta = 1.0, 2.0, 0.7   # sheet current scales (A/m) and Pedersen split: placeholders

r_shift_st = 1.0e5
phi_shift_st = np.pi
# --- station path: 24 h of MLT, one point every 15 min, ground at z = 0 ---
phi_st = phi_15min

# --- current system ---
N, M, Mz = 360, 100, 100   # see the resolution note below
parts = bsav.hall_system(R1, R2, h, K_H, N, M) + bsav.pedersen_system(
    R1, R2, h, L, K_P, eta, N, M, Mz
)

R_ST_REAL = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
labels_nez = ("$B_N$", "$B_E$", "$B_Z$")
# %%
for curR_st in R_ST_REAL:
    
    obs = geometry.station_position(r_station=curR_st*1.0e6, phi_station=phi_st,
                           r_shift=r_shift_st, phi_shift=phi_shift_st, z_shift=0.0)
    # --- field ---
    B_cart = delta_B_along_path(obs, parts)               # (3, 96), tesla
    
    # --- rotate into the station's local frame ---
    B_cyl = geometry.cart2cyl(B_cart, phi0=phi_st, vec_dim=0)   # (B_r, B_phi, B_z)
    dB_north, dB_east, dB_down = -B_cyl[0], B_cyl[1], -B_cyl[2]
    dB_nT = 1e9 * np.array([dB_north, dB_east, dB_down])
    
    fig, ax_map, ax_b = plot_overview((24 / (2 * np.pi))*phi_15min,
                                      obs, dB_nT, r_in = R1, r_out = R2, labels = labels_nez)
    aur_label = geometry.perc_aurora(np.linalg.norm(obs, axis=0),
                                     R1, R2)
    ax_map.set_title(f"{aur_label}, R_shift:{curR_st}")
    
###############################################################################
# %% TESTING MULTI ANGLE MATMUL --> this works for mult phi but brings new problems for single phi
phi_list = np.linspace(0, 2 * np.pi, 5)
vec_cart = np.array(np.ones((3, 5)))
rot_matrix = np.array([[np.cos(phi_list), np.sin(phi_list), np.zeros_like(phi_list)],
                       [-np.sin(phi_list), np.cos(phi_list), np.zeros_like(phi_list)],
                       [np.zeros_like(phi_list), np.zeros_like(phi_list), np.ones_like(phi_list)]])

vec_cyl = np.stack([np.linalg.matmul(rot_matrix[:,:,i], vec_cart[:,i])
                    for i in range(vec_cart.shape[1])], axis=-1)

# %% 