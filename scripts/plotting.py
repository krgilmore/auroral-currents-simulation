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

# FUNCTIONS # -- NOTE: MOST OF THIS CODE IS WRITEN WITH/ BY CLAUDE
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
        # x_fr = sp.fft.fftshift(sp.fft.fftfreq(600))#, 1)
        PSD = abs(X_f)**2
        ax_psd.semilogy(period_lines[:], PSD[days_posn[:], 0], "-xr")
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

# RUNABLE CODE #