#!/usr/bin/env python3
"""
One-way wavefield extrapolation in homogeneous media:
SSF vs Generalized-Screen Propagator (GSP) comparison.

MATLAB → Python conversion of:
  ../homogeneous/main_gsp1.m  +  common/*.m

Reference:
  Wei Zhang & M.D.Sacchi, "A Friendly Guide to Wave Equation Migration",
  Section 2.4 Split-step Fourier propagator
  Section 2.5 Generalized-screen propagator

Methods compared
----------------
1. Reference   : exact phase-shift with true velocity (vmig=2500 m/s)
2. SSF         : split-step Fourier, vref=1500 m/s,  gsp_num=0
3. GSP-1       : Taylor-expanded GSP, order=1
4. GSP-3       : Taylor-expanded GSP, order=3
5. OSP-3       : optimised-coefficient GSP, order=3  [Liu & Zhang, 2006]

Taylor expansion coefficients (binomial):
  a_n = (-1/2, -1/8, -1/16, -5/128, ...)

Optimised coefficients (Liu & Zhang 2006):
  a_n = (-0.3710, -0.1413, -0.2311)
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from time import time as _time

# ─────────────────────────────────────────────────────────────────────────────
# Utility functions (Python equivalents of the MATLAB common/*.m files)
# ─────────────────────────────────────────────────────────────────────────────

def ricker_wavelet(freq, dt, nt):
    """Ricker wavelet (matches MATLAB ricker_func.m)."""
    wave_length = int(1.0 / freq / dt * 2 * 1.5)
    r = np.zeros(nt)
    for it in range(nt):
        tr = (it - wave_length / 2) * dt
        tmp = (np.pi * freq * tr) ** 2
        r[it] = (1.0 - 2.0 * tmp) * np.exp(-tmp)
    return r


def kx_array(nx, dx):
    """
    Horizontal wavenumber array in FFT (unshifted) order.
    Matches MATLAB kx_kz_arr_func.m (1-D row extraction).
    """
    dkx = 2.0 * np.pi / (nx * dx)
    ix = np.arange(nx)
    return np.where(ix <= nx // 2, ix, ix - nx).astype(float) * dkx


def form_attenuation(nx, nz, bl, br, mark=2):
    """
    Cosine-taper absorbing boundary (left / right only – no top/bottom here).
    Matches MATLAB form_attenuation.m with bu=bd=0.
    """
    nnx = nx + bl + br
    att = np.ones((nz, nnx))
    if bl > 0:
        v = np.sin(np.arange(1, bl + 1) / bl * np.pi / 2.0) ** mark
        att[:, :bl] *= v[np.newaxis, :]
    if br > 0:
        v = np.sin(np.arange(br, 0, -1) / br * np.pi / 2.0) ** mark
        att[:, bl + nx:] *= v[np.newaxis, :]
    return att


# ─────────────────────────────────────────────────────────────────────────────
# Core propagator
# ─────────────────────────────────────────────────────────────────────────────

def owem_snapshot(vmig, vref, gsp_num, an_coeff,
                  nx, nz, dx, dz, sx, sz, bl, br,
                  lt, dt, freq, att_arr, t_snap,
                  label=""):
    """
    Downward one-way wavefield extrapolation (frequency-domain marching).

    Implements:
      • Phase-shift propagator  (eq. 2.22-2.23)
      • SSF split-step          (eq. 2.38-2.42)
      • GSP higher-order terms  (eq. 2.48-2.67)
      • Normalisation operator  (eq. 2.61)

    For the homogeneous case vmig = const, vref = const, the GSP correction
    reduces to a pure kx-domain multiplication (no FFT pair needed), which
    is exploited here for efficiency.

    Parameters
    ----------
    vmig   : true propagation velocity [m/s]
    vref   : reference velocity        [m/s]
    gsp_num: number of GSP correction terms (0 → SSF only)
    an_coeff: list of GSP expansion coefficients (length >= gsp_num)
    t_snap : 0-based time index for snapshot output (MATLAB index - 1)

    Returns
    -------
    snap : 2-D real array, shape (nz, nx), wavefield at t_snap
    """
    nnx = nx + bl + br
    nnz = nz
    t0 = _time()

    df  = 1.0 / (lt * dt)
    dw  = 2.0 * np.pi * df
    nw  = int(freq * 3.0 / df)

    kx  = kx_array(nnx, dx)

    # Ricker wavelet spectrum.  MATLAB uses ifft() then later fft() to
    # reconstruct the time-domain field – so we use np.fft.ifft here.
    ricker      = ricker_wavelet(freq, dt, lt)
    ricker_spec = np.fft.ifft(ricker) * 1000.0   # shape (lt,), complex

    t_sx = sx + bl   # source column with absorbing-layer padding (0-based)
    t_sz = sz        # source row (0-based)

    # Accumulate the time-domain snapshot incrementally to avoid storing
    # all (nz, nnx, 2*nw) frequency-domain wavefields simultaneously.
    snap = np.zeros((nnz, nnx))

    for iw in range(1, nw + 1):
        w = iw * dw

        # Surface source injection
        p_tmp = np.zeros((nnz, nnx), dtype=complex)
        p_tmp[t_sz, t_sx] = ricker_spec[iw - 1]

        # Reference vertical wavenumber kz0 = sqrt((ω/v0)^2 - kx^2)  [eq. 2.37]
        kz0_2 = (w / vref) ** 2 - kx ** 2
        kz0   = np.sqrt(kz0_2.astype(complex))
        kz0   = np.where(np.abs(kz0) < 1e-13, 1e-13 + 0j, kz0)

        # ── Depth marching ────────────────────────────────────────────────
        for iz in range(nnz - 1):
            p_x2 = p_tmp[iz, :]
            p_k2 = np.fft.fft(p_x2)

            # ── Step 1: GSP correction (eqs. 2.53, 2.63-2.65) ───────────
            if gsp_num > 0:
                # For homogeneous media s0^2 - s^2 = 1/vref^2 - 1/vmig^2 (scalar)
                ds2 = 1.0 / vref ** 2 - 1.0 / vmig ** 2   # s0^2 - s^2

                # G = i*Δz*Δk_GSP  (accumulated over gsp_num terms)
                G = np.zeros(nnx, dtype=complex)
                for ig in range(gsp_num):
                    n   = ig + 1                              # order 1, 2, 3, ...
                    a_n = an_coeff[ig]
                    # Slowness perturbation factor (scalar) – eq. 2.51
                    s2n = a_n * (ds2 ** n)
                    # Wavenumber correction term – eq. 2.53
                    # Δk_GSP contribution: a_n*(s0^2-s^2)^n*(ω^{2n-1}/kz0^{2n-1} - v0^{2n-1})
                    kz0_pow  = kz0  ** (2 * n - 1)
                    w_pow    = w    ** (2 * n - 1)
                    vref_pow = vref ** (2 * n - 1)
                    G += (1j * dz * w) * (w_pow / kz0_pow - vref_pow) * s2n

                # Normalisation operator N(1+G), eq. 2.59-2.61
                # 1 + G = 1 + p + iq  where p = Re(G), q = Im(G)
                p_r   = np.real(G)
                q_r   = np.imag(G)
                s1    = 1.0 + p_r / (1.0 + 1j * q_r)   # 1 + p/(1+iq)
                mag   = np.abs(s1)
                mag   = np.where(mag < 1e-13, 1e-13, mag)
                G_corr = np.exp(1j * q_r) * s1 / mag    # N(1+G)
                G_corr = np.where(np.isfinite(G_corr), G_corr, 1.0 + 0j)

                p_k2 = p_k2 * G_corr                    # eq. 2.65

            # ── Step 2: Phase shift with reference velocity (eq. 2.66) ───
            # Zero out evanescent modes (kz0_2 < 0 → growing exponential)
            ps   = np.where(kz0_2 > 0, np.exp(1j * kz0 * dz), 0.0 + 0j)
            p_k1 = p_k2 * ps

            # ── Step 3: IFFT + split-step correction (eq. 2.67) ──────────
            p_x1 = np.fft.ifft(p_k1)
            # Split-step phase: exp[iω(s - s0)Δz] = exp[iω(1/vmig - 1/vref)Δz]
            split = np.exp(1j * (w / vmig - w / vref) * dz)
            p_x2  = p_x1 * split * att_arr[iz, :]

            p_tmp[iz + 1, :] = p_x2

        # ── Accumulate time-domain snapshot ──────────────────────────────
        # Equivalent to:  snap += real(fft(p_all, lt, axis=2)[:,:,t_snap])
        # where p_all[:,:,iw-1] = p_tmp  and  p_all[:,:,2*nw-iw] = conj(p_tmp)
        #
        # Forward DFT evaluated at single time index t_snap:
        #   out[t] = Σ_k  p_all[k] * exp(-2πi*k*t/lt)
        phase_pos = np.exp(-2j * np.pi * (iw - 1) * t_snap / lt)
        snap += np.real(p_tmp * phase_pos)

        k_neg = 2 * nw - iw          # 0-based negative-frequency index
        if 0 < k_neg < lt:
            phase_neg = np.exp(-2j * np.pi * k_neg * t_snap / lt)
            snap += np.real(np.conj(p_tmp) * phase_neg)

    elapsed = _time() - t0
    nw_str  = f"nw={nw}"
    print(f"  [{label:28s}] {elapsed:5.1f}s   {nw_str}")
    return snap[:, bl: bl + nx]       # trim absorbing boundaries


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

# ── Model parameters (matching MATLAB main_gsp1.m) ───────────────────
nx, nz  = 512, 256
dx, dz  = 10.0, 10.0          # m
sx, sz  = nx // 2, 0          # source: centre-top (0-based)
bl, br  = 300, 300             # absorbing-layer widths

lt      = 1500                 # number of time samples
dt      = 0.001                # s
freq    = 20.0                 # Hz dominant frequency

vmig    = 2500.0               # true propagation velocity  [m/s]
vref    = 1500.0               # reference velocity         [m/s]

# GSP expansion coefficients
an_taylor    = [-1./2, -1./8, -1./16, -5./128]   # binomial / Taylor
an_optimized = [-0.3710, -0.1413, -0.2311]         # Liu & Zhang 2006

# Time snapshot (MATLAB 500 → Python 499)
t_snap   = 799

# ── Build attenuation array ──────────────────────────────────────────
att_arr = form_attenuation(nx, nz, bl, br, mark=2)

# ── Method definitions:  (label, vmig, vref, gsp_num, an, color) ─────
configs = [
    ("Reference (PS, v=2500 m/s)",  vmig, vmig, 0, [],           'k'),
    ("SSF (vref=1500 m/s)",         vmig, vref, 0, [],           'tab:blue'),
    ("GSP-1 (Taylor)",              vmig, vref, 1, an_taylor,    'tab:green'),
    ("GSP-3 (Taylor)",             vmig, vref, 3, an_taylor,    'tab:orange'),
    ("OSP-3 (Optimised)",           vmig, vref, 3, an_optimized, 'tab:red'),
]

# ── Run propagations ─────────────────────────────────────────────────
print("=" * 60)
print("One-way wavefield extrapolation – homogeneous medium")
print(f"Grid  : {nx} x {nz},  dx=dz={dx:.0f} m")
print(f"Source: x={sx*dx/1e3:.2f} km, z={sz*dz:.0f} m")
print(f"vmig  = {vmig:.0f} m/s,   vref = {vref:.0f} m/s")
print(f"Snapshot at t = {(t_snap+1)*dt:.3f} s")
print("=" * 60)
print(f"{'Method':30s}  Time   Info")
print("-" * 60)

snaps = {}
for label, v_mig, v_ref, gsp_n, an, _color in configs:
    snap = owem_snapshot(v_mig, v_ref, gsp_n, an,
                         nx, nz, dx, dz, sx, sz, bl, br,
                         lt, dt, freq, att_arr, t_snap,
                         label=label)
    snaps[label] = snap

print("=" * 60)



# ── Overlay all snapshots into one grayscale image ───────────────────
# Each method is normalised by its own peak and then summed.  Because
# the wavefronts sit at slightly different radii, the superposition
# shows them as concentric arcs in a single grayscale picture
# (cf. Fig. 2.3 of the book).
# ── Overlay all snapshots into one grayscale image ───────────────────
fig, ax = plt.subplots(figsize=(9, 6))

# Physical extent: x from left to right, depth positive downward
extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]

# Build normalized overlay
overlay = np.zeros_like(snaps[configs[0][0]], dtype=float)

for label, _vm, _vr, _gn, _an, _color in configs:
    snap = snaps[label].astype(float)
    peak = np.max(np.abs(snap))
    if peak > 1e-12:
        overlay += snap / peak

# Robust amplitude clipping
vmax = np.percentile(np.abs(overlay), 99.0)
vmax = max(vmax, 1e-10)

im = ax.imshow(
    overlay,
    cmap="gray",
    vmin=-vmax,
    vmax=vmax,
    extent=extent,
    aspect="equal",
    interpolation="bilinear",
)

# Source position
ax.plot(
    sx * dx / 1000.0,
    sz * dz / 1000.0,
    "r*",
    markersize=12,
    markeredgecolor="k",
    markeredgewidth=0.4,
    zorder=5,
)

# Axes
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
ax.set_xlabel("Distance (km)", fontsize=14)
ax.set_ylabel("Depth (km)", fontsize=14)
ax.tick_params(axis="both", labelsize=14)

# Colorbar
cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.04,
    pad=0.02,
    shrink=0.6      # 只保留60%高度
)
cbar.set_label(
    "Amplitude",
    fontsize=14,
    rotation=90,
    labelpad=12
)
cbar.ax.tick_params(labelsize=9)

# Optional annotation
t_actual = (t_snap + 1) * dt
ax.text(
    0.02,
    0.03,
    f"t = {t_actual:.3f} s",
    transform=ax.transAxes,
    fontsize=14,
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75),
)

plt.tight_layout()

out_pdf = "wavefield_comparison.pdf"
fig.savefig(out_pdf, dpi=250, bbox_inches="tight")
plt.close(fig)

print(f"\nFigure saved → {out_pdf}")