# PACKAGES #
import numpy as np
from matplotlib.patches import Circle, Wedge
import matplotlib.pyplot as plt
import scipy as sp

## OWN PACKAGES ##
import geomag_model.biot_savart as bsav
import geomag_model.currents as currents
import geomag_model.geometry as geometry

# PARAMETERS #
R_RING = 1.0 ## radius of ring current
H_RING = 1.0 ## height shift of current

## AURORAL OVAL AND CURRENT DEFINITIONS
R_IN = 1.0
R_OUT = 2.0
H = 1.0
L = 100.0
CURI = 1.0
N = 96
N_LRES = 48
ETA = 0.1

PHI_SHIFT = np.pi
R_ST = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 5.0, 10.0]
DELR = 0.25

phi_15min = np.linspace(0, 2 * np.pi, N, endpoint=False)

## FROM CLAUDE TO TEST FUNCTIONS ##
# --- geometry (SI units) ---
h = 110e3                  # ionospheric current sheet height above the ground (m)
L = 1.0e6                  # top of the Birkeland wires: a modelling choice, check its effect
R1, R2 = 1.0e6, 1.5e6      # polar cap edge and oval outer edge (m)
K_H, K_P, eta = 1.0, 1.0, 0.7   # sheet current scales (A/m) and Pedersen split: placeholders


# FUNCTIONS # -- NOTE: MOST OF THIS CODE IS WRITEN WITH/ BY CLAUDE
def plot_overview(mlt, obs_xyz, db, r_in, r_out, labels=("B_x", "B_y", "B_z"), comp_colours={"B_x":'navy', "B_y":'blue', "B_z":'dodgerblue'}):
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
        ax.plot(mlt, series, color=comp_colours[label])                       # T -> nT (before inputting)
        ax.set_ylabel(f"Δ{label} (nT)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
    for ax in ax_b[:-1]:
        ax.tick_params(labelbottom=False)                # hide x labels except bottom
    # ax_b[]
    ax_b[2].set_xlabel("MLT (h)")

    # POWER SPECTRAL DENSITY ##
    # tRes = (86400) / len(mlt) # calculates the resolution, assumption is that 1 day of data is passed.
    # day_lines = 1/(np.array([6, 8, 12, 24])*60**2)  # definition of daily harmonics in Hz
    # period_lines = np.array([6, 8, 12, 24]) # to use for label of daily harmonics -- periodicities instead of frequencies
    for cur_db, cur_label in zip(db, labels):
        # delB_extarr = np.tile(cur_db, (365, 1))
        # X_f = sp.fft.fftshift(sp.fft.fft(delB_extarr-np.mean(delB_extarr), axis=0))
        # fr = sp.fft.fftshift(sp.fft.fftfreq(len(delB_extarr), tRes))  # frequency values
        # days_posn = np.searchsorted(fr, day_lines)
        # x_fr = sp.fft.fftshift(sp.fft.fftfreq(600))#, 1)
        
        # PSD = abs(X_f)**2
        # ax_psd.semilogy(period_lines[:], PSD[days_posn[:], 0], 
        #                 color=comp_colours[cur_label], marker='x')  #PSD[:, 0]) #
        
        period_lines = np.array([24, 12, 8, 6])        # hours
        k = 24 // period_lines                         # cycles/day -> bins 1, 2, 3, 4
        for cur_db, cur_label in zip(db, labels):
            X = np.fft.rfft(cur_db - cur_db.mean(), )
            PSD = np.abs(X[k])**2
            ax_psd.semilogy(period_lines, PSD, color=comp_colours[cur_label], marker='x')
        ax_psd.set_xlabel("Period (h)")
        ax_psd.set_ylabel("PSD (nT^2/Hz)")

    return fig, ax_map, ax_b

def plot_current_map(ax, field_cap, field_oval, R1, R2, title, n=121):
    """Streamlines of a sheet current K (A/m), polar cap + oval, seen from above."""
    x = np.linspace(-R2, R2, n)
    X, Y = np.meshgrid(x, x)
    R, phi = np.hypot(X, Y), np.arctan2(Y, X)

    KR = np.full(R.shape, np.nan)
    Kp = np.full(R.shape, np.nan)
    cap = R < R1
    oval = (R >= R1) & (R <= R2)
    KR[cap], Kp[cap] = field_cap(R[cap], phi[cap])
    KR[oval], Kp[oval] = field_oval(R[oval], phi[oval])

    Kx = KR * np.cos(phi) - Kp * np.sin(phi)
    Ky = KR * np.sin(phi) + Kp * np.cos(phi)
    mag = np.hypot(Kx, Ky)

    strm = ax.streamplot(
        X, Y, np.ma.masked_invalid(Kx), np.ma.masked_invalid(Ky),
        color=np.ma.masked_invalid(mag), cmap="viridis", density=1.5, linewidth=1,
    )
    for R_edge in (R1, R2):
        ax.add_patch(Circle((0, 0), R_edge, fill=False, ls="--", color="k", lw=0.8))
    ax.text(1.05 * R2, 0, "noon", ha="left", va="center")
    ax.text(-1.05 * R2, 0, "midnight", ha="right", va="center")
    ax.text(0, 1.05 * R2, "dusk", ha="center", va="bottom")
    ax.text(0, -1.05 * R2, "dawn", ha="center", va="top")
    ax.set_aspect("equal")
    ax.set_title(title)
    return strm


def add_birkeland(ax, R1, R2, I1, I2):
    """Mark FACs by azimuth: red = upward, blue = downward, size = magnitude."""
    N = len(I1)
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    vmax = np.abs(np.r_[I1, I2]).max()
    for R_edge, I in ((R1, I1), (R2, I2)):
        ax.scatter(R_edge * np.cos(phi), R_edge * np.sin(phi),
                   c=I, cmap="bwr", vmin=-vmax, vmax=vmax,
                   s=5 + 60 * np.abs(I) / vmax, zorder=3)

def plot_elements_3d(parts, max_arrows=400, length=None):
    """3D arrows of the current elements, one colour per part (direction only)."""
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    for k, (Idl, src) in enumerate(parts):
        sel = slice(None, None, max(1, Idl.shape[1] // max_arrows))
        ax.quiver(*src[:, sel], *Idl[:, sel], normalize=True,
                  length=length, color=f"C{k % 10}", linewidth=0.7)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    return fig, ax

def mlt_to_phi(mlt):
    """phi = 0 at noon, +pi/2 at dusk (18 MLT)."""
    return (np.asarray(mlt, float) - 12.0) * np.pi / 12.0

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
    # B = biot_savart_path(obs, Idl, src).sum(axis=1) 
    return B

# import numba as nb

# @nb.njit(parallel=True, fastmath=True, cache=True)
# def biot_savart_path(obs, Idl, src):
#     """obs (3,K), Idl (3,S), src (3,S) -> B (3,K) in tesla."""
#     K, S = obs.shape[1], src.shape[1]
#     B = np.zeros((3, K))
#     for k in nb.prange(K):
#         bx = by = bz = 0.0
#         for s in range(S):
#             rx = obs[0, k] - src[0, s]
#             ry = obs[1, k] - src[1, s]
#             rz = obs[2, k] - src[2, s]
#             inv_r3 = (rx*rx + ry*ry + rz*rz) ** -1.5
#             bx += (Idl[1, s]*rz - Idl[2, s]*ry) * inv_r3
#             by += (Idl[2, s]*rx - Idl[0, s]*rz) * inv_r3
#             bz += (Idl[0, s]*ry - Idl[1, s]*rx) * inv_r3
#         B[0, k], B[1, k], B[2, k] = bx, by, bz
#     return 1e-7 * B          # mu0 / 4pi

############### RUNABLE CODE ###########################
# %% Set up
# --- station path: 24 h of MLT, one point every 15 min, ground at z = 0 ---
mlt = np.arange(96) / 4.0
phi_st = mlt_to_phi(mlt)
obs = geometry.station_position(r_station=1.2e6, phi_station=phi_st,
                       r_shift=0.0, phi_shift=0.0, z_shift=0.0)

# %% View from above map of esp. Hall and Pedersen currents
fig, axs = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)

s1 = plot_current_map(
    axs[0],
    lambda R, p: currents.hall_cap_field(R, p, -0.1*K_H),  ## field is 10% strength of auroral
    lambda R, p: currents.hall_oval_field(R, p, -K_H, R1, R2),
    R1, R2, "Hall currents",
)
s2 = plot_current_map(
    axs[1],
    lambda R, p: currents.pedersen_cap_field(R, p, 0.1*K_P), ## field is 10% strength of auroral
    lambda R, p: currents.pedersen_oval_field(R, p, -K_P, R1, eta),
    R1, R2, "Pedersen currents + FACs",
)
I1, I2 = currents.birkeland_currents(R1, K_P, eta, 72)
add_birkeland(axs[1], R1, R2, -I1, I2)

for ax in axs:
    ax.plot(obs[0], obs[1], "r:", lw=1.5)           # station path
fig.colorbar(s1.lines, ax=axs[0], label="|K| (A/m)", shrink=0.7)
fig.colorbar(s2.lines, ax=axs[1], label="|K| (A/m)", shrink=0.7)
plt.show()

# %% 3D version and info that is going into Biot-Savart fct
fig, ax = plot_elements_3d(bsav.pedersen_system(R1, R2, h, L, K_P, eta, 72, 12, 12),
                           length=0.08 * R2)

# %% Visualisation of the FAC currents
phi = np.linspace(0, 2 * np.pi, 72, endpoint=False)
mlt_axis = (phi / np.pi * 12 + 12) % 24
order = np.argsort(mlt_axis)
fig, ax = plt.subplots()
ax.plot(mlt_axis[order], I1[order], label="R1 (inner edge)")
ax.plot(mlt_axis[order], I2[order], label="R2 (outer edge)")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("MLT (h)"); ax.set_ylabel("wire current (A, + = up)"); ax.legend()

# %% Visualisation of the generated delta B
# full_syst = (bsav.hall_system(R_IN, R_OUT, H, K_H, N, N_LRES) +
#              bsav.pedersen_system(R_IN, R_OUT, H, L, K_P, eta, N, N_LRES, N_LRES))

# for curR_st in R_ST[2:5]:
#     pos_st_test = geometry.station_position(curR_st, phi_15min, DELR, PHI_SHIFT, 0.0)
#     db_approx = delta_B_along_path(pos_st_test, full_syst)
#     ...
# for curR_st in R_ST[2:5]:
#     pos_st_test = geometry.station_position(curR_st, phi_15min, DELR, PHI_SHIFT, 0.0)
#     ## CALCULATINON OF MAGNETIC FIELD PERTUBATION ##
#     db_approx = np.empty_like(pos_st_test)
#     for c_pos in range(N):
#         full_syst = (bsav.hall_system(R_IN, R_OUT, H, K_H, N, N_LRES) +
#                      bsav.pedersen_system(R_IN, R_OUT, H, L, K_P, eta, N, N_LRES, N_LRES))
#         # full_syst.extend(bsav.pedersen_system(R_IN, R_OUT, H, L, CURI, ETA, N, N_LRES, N_LRES))
#         db_approx[:, c_pos] = bsav.total_B(full_syst, #bsav.hall_system(R_IN, R_OUT, H, CURI, N, N_LRES),#,
#                                    # bsav.pedersen_system(R_IN, R_OUT, H, L, CURI, ETA, N, N_LRES, N_LRES)],
#                                   pos_st_test[:,0])

#     ## PLOT OF RESULTING MAGNETIC PERTUBATION + AURORAL OVAL + STATION PATH ##

#     fig, ax_map, ax_b = plot_overview((24 / (2 * np.pi))*phi_15min,
#                                       pos_st_test, db_approx, r_in = R_IN, r_out = R_OUT)
#     aur_label = geometry.perc_aurora(np.linalg.norm(pos_st_test, axis=0),
#                                      R_IN, R_OUT)
#     ax_map.set_title(f"{aur_label}, R_shift:{curR_st}")
#     plt.show()
    
# %% delta b in nez coordinates -- using parameters from Claude
# --- geometry (SI units) ---
h = 110                  # ionospheric current sheet height above the ground (m)
L = 1.0e3                  # top of the Birkeland wires: a modelling choice, check its effect
R1, R2 = 1.0e3, 1.5e3      # polar cap edge and oval outer edge (m)
K_H, K_P, eta = 1.0, 2.0, 0.7   # sheet current scales (A/m) and Pedersen split: placeholders

r_shift_st = 1.0e2
phi_shift_st = np.pi

# --- current system ---
N, M, Mz = 1440, 100, 100   # see the resolution note below
parts = bsav.hall_system(R1, R2, h, K_H, N, M) + bsav.pedersen_system(
    R1, R2, h, L, K_P, eta, N, M, Mz
)

# --- station path: 24 h of MLT, one point every 15 min, ground at z = 0 ---
phi_st = np.linspace(0, 2 * np.pi, N, endpoint=False) #phi_15min

R_ST_REAL = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
labels_nez = ("$B_N$", "$B_E$", "$B_Z$")
colours_nez = {"$B_N$":'navy', "$B_E$":'blue', "$B_Z$":'dodgerblue'}
## %%
for curR_st in R_ST_REAL:
    
    obs = geometry.station_position(r_station=curR_st*1.0e6, phi_station=phi_st,
                           r_shift=r_shift_st, phi_shift=phi_shift_st, z_shift=0.0)
    # --- field ---
    B_cart = delta_B_along_path(obs, parts)               # (3, 96), tesla
    
    # --- rotate into the station's local frame ---
    B_cyl = geometry.cart2cyl(B_cart, phi0=phi_st, vec_dim=0)   # (B_r, B_phi, B_z)
    dB_north, dB_east, dB_down = -B_cyl[0], B_cyl[1], -B_cyl[2]
    dB_nT = 1e6 * np.array([dB_north, dB_east, dB_down])
    
    fig, ax_map, ax_b = plot_overview((24 / (2 * np.pi))*phi_st,
                                      obs, dB_nT, r_in = R1, r_out = R2, labels = labels_nez,
                                      comp_colours = colours_nez)
    aur_label = geometry.perc_aurora(np.linalg.norm(obs, axis=0),
                                     R1, R2)
    ax_map.set_title(f"{aur_label}, R_shift:{curR_st}")
    fig.savefig(f"figures/model_Rst={curR_st}.pdf", transparent=True)
    plt.close(fig)
    