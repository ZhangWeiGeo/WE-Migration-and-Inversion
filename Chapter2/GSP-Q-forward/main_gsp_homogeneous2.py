#!/usr/bin/env python3
"""Homogeneous viscoacoustic one-way forward modelling test.

This is a compact Q-forward test for the generalized-screen propagator (GSP).
It does not read external velocity, Q, or shot-record files, and it does not
run migration/back-propagation.  The only model tested here is homogeneous:

    true velocity      vmig = 2500 m/s
    reference velocity vref = 1500 m/s
    Q                 qmig = qref = 20

The script compares:
    1. Reference phase shift with true velocity
    2. SSF with vref = 1500 m/s
    3. GSP-1 Taylor
    4. GSP-3 Taylor
    5. OSP-3 optimized coefficients
"""

from pathlib import Path
from time import time as _time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def ricker_wavelet(freq, dt, nt):
    """Ricker wavelet matching the project MATLAB/Python convention."""
    wave_length = int(1.0 / freq / dt * 2.0 * 1.5)
    it = np.arange(nt)
    tr = (it - wave_length / 2.0) * dt
    tmp = (np.pi * freq * tr) ** 2
    return (1.0 - 2.0 * tmp) * np.exp(-tmp)


def kx_array(nx, dx):
    """Horizontal wavenumber array in unshifted FFT order."""
    dkx = 2.0 * np.pi / (nx * dx)
    ix = np.arange(nx)
    return np.where(ix <= nx // 2, ix, ix - nx).astype(float) * dkx


def form_attenuation(nx, nz, bl, br, mark=2):
    """Left/right absorbing taper."""
    nnx = nx + bl + br
    att = np.ones((nz, nnx))
    if bl > 0:
        taper = np.sin(np.arange(1, bl + 1) / bl * np.pi / 2.0) ** mark
        att[:, :bl] *= taper[np.newaxis, :]
    if br > 0:
        taper = np.sin(np.arange(br, 0, -1) / br * np.pi / 2.0) ** mark
        att[:, bl + nx:] *= taper[np.newaxis, :]
    return att


def q_slowness(velocity, q_value, omega, omega_ref):
    """Constant-Q complex slowness used by the Q-GSP migration code."""
    gamma = np.arctan(1.0 / q_value) / np.pi
    return ((1.0 / velocity) * (1.0 - gamma * np.log(omega / omega_ref))
            + 1j * (1.0 / (2.0 * q_value * velocity))
            * (omega / omega_ref) ** (-gamma))


def owem_q_snapshot(vmig, vref, qmig, qref, gsp_num, an_coeff,
                    nx, nz, dx, dz, sx, sz, bl, br,
                    lt, dt, freq, att_arr, t_snap,
                    label=""):
    """Downward one-way Q wavefield extrapolation for a homogeneous medium."""
    nnx = nx + bl + br
    df = 1.0 / (lt * dt)
    dw = 2.0 * np.pi * df
    nw = int(freq * 3.0 / df)
    omega_ref = 2.0 * np.pi * freq
    kx = kx_array(nnx, dx)

    ricker = ricker_wavelet(freq, dt, lt)
    ricker_spec = np.fft.ifft(ricker) * 1000.0

    t_sx = sx + bl
    t_sz = sz
    snap = np.zeros((nz, nnx))
    t0 = _time()

    for iw in range(1, nw + 1):
        omega = iw * dw
        sref = q_slowness(vref, qref, omega, omega_ref)
        smig = q_slowness(vmig, qmig, omega, omega_ref)

        kz0_2 = omega * omega * sref * sref - kx ** 2
        kz0 = np.sqrt(kz0_2.astype(complex))
        kz0 = np.where(np.abs(kz0) < 1e-13, 1e-13 + 0j, kz0)

        p_tmp = np.zeros((nz, nnx), dtype=complex)
        p_tmp[t_sz, t_sx] = ricker_spec[iw - 1]

        if gsp_num > 0:
            ds2 = sref ** 2 - smig ** 2
            g_corr = np.zeros(nnx, dtype=complex)
            for ig in range(gsp_num):
                order = ig + 1
                a_n = an_coeff[ig]
                s2n = a_n * ds2 ** order
                kz0_pow = kz0 ** (2 * order - 1)
                omega_pow = omega ** (2 * order - 1)
                vref_pow = vref ** (2 * order - 1)
                g_corr += ((1j * dz * omega)
                           * (omega_pow / kz0_pow - vref_pow)
                           * s2n)

            p_r = np.real(g_corr)
            q_r = np.imag(g_corr)
            stable = 1.0 + p_r / (1.0 + 1j * q_r)
            mag = np.maximum(np.abs(stable), 1e-13)
            g_corr = np.exp(1j * q_r) * stable / mag
            g_corr = np.where(np.isfinite(g_corr), g_corr, 1.0 + 0j)
        else:
            g_corr = None

        phase = np.exp(1j * kz0 * dz)
        split = np.exp(1j * omega * (smig - sref) * dz)

        for iz in range(nz - 1):
            p_k = np.fft.fft(p_tmp[iz, :])
            if g_corr is not None:
                p_k *= g_corr
            p_x = np.fft.ifft(p_k * phase)
            p_tmp[iz + 1, :] = p_x * split * att_arr[iz, :]

        phase_pos = np.exp(-2j * np.pi * (iw - 1) * t_snap / lt)
        snap += np.real(p_tmp * phase_pos)

        k_neg = 2 * nw - iw
        if 0 < k_neg < lt:
            phase_neg = np.exp(-2j * np.pi * k_neg * t_snap / lt)
            snap += np.real(np.conj(p_tmp) * phase_neg)

    print(f"  [{label:28s}] {_time() - t0:5.1f}s   nw={nw}")
    return snap[:, bl:bl + nx]


def main():
    nx, nz = 512, 256
    dx, dz = 10.0, 10.0
    sx, sz = nx // 2, 0
    bl, br = 300, 300

    lt = 1500
    dt = 0.001
    freq = 20.0
    t_snap = 799

    vmig = 2500.0
    vref = 1500.0
    qmig = 200000
    qref = 200000

    an_taylor = [-1.0 / 2.0, -1.0 / 8.0, -1.0 / 16.0, -5.0 / 128.0]
    an_optimized = [-0.3710, -0.1413, -0.2311]

    configs = [
        ("Reference (Q-PS, v=2500)", vmig, vmig, qmig, qmig, 0, []),
        ("Q-SSF (vref=1500)", vmig, vref, qmig, qref, 0, []),
        ("Q-GSP-1 (Taylor)", vmig, vref, qmig, qref, 1, an_taylor),
        ("Q-GSP-3 (Taylor)", vmig, vref, qmig, qref, 3, an_taylor),
        ("Q-OSP-3 (Optimized)", vmig, vref, qmig, qref, 3, an_optimized),
    ]

    print("=" * 66)
    print("Q one-way forward modelling - homogeneous medium")
    print(f"Grid  : {nx} x {nz}, dx=dz={dx:.0f} m")
    print(f"Source: x={sx * dx / 1000.0:.2f} km, z={sz * dz:.0f} m")
    print(f"vmig={vmig:.0f} m/s, vref={vref:.0f} m/s, Q={qmig:.0f}")
    print(f"Snapshot at t={(t_snap + 1) * dt:.3f} s")
    print("=" * 66)
    print(f"{'Method':30s}  Time   Info")
    print("-" * 66)

    att_arr = form_attenuation(nx, nz, bl, br, mark=2)
    snaps = {}
    for label, v_mig, v_ref, q_mig, q_ref, gsp_n, coeff in configs:
        snaps[label] = owem_q_snapshot(
            v_mig, v_ref, q_mig, q_ref, gsp_n, coeff,
            nx, nz, dx, dz, sx, sz, bl, br,
            lt, dt, freq, att_arr, t_snap,
            label=label,
        )

    print("=" * 66)

    overlay = np.zeros_like(next(iter(snaps.values())), dtype=float)
    for snap in snaps.values():
        peak = np.max(np.abs(snap))
        if peak > 1e-12:
            overlay += snap / peak

    vmax = max(np.percentile(np.abs(overlay), 99.5), 1e-10)
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(
        overlay,
        cmap="gray",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
        aspect="equal",
        interpolation="bilinear",
    )
    ax.plot(
        sx * dx / 1000.0,
        sz * dz / 1000.0,
        "r*",
        markersize=12,
        markeredgecolor="k",
        markeredgewidth=0.4,
        zorder=5,
    )
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("Distance (km)", fontsize=14)
    ax.set_ylabel("Depth (km)", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.text(
        0.02,
        0.03,
        f"t = {(t_snap + 1) * dt:.3f} s",
        transform=ax.transAxes,
        fontsize=14,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75),
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, shrink=0.6)
    cbar.set_label("Amplitude", fontsize=14, rotation=90, labelpad=12)
    cbar.ax.tick_params(labelsize=9)

    out_dir = Path("")
    out_dir.mkdir(exist_ok=True)
    
    out_pdf = out_dir / f"wavefield_q_forward_homogeneous_{qref}.pdf"
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=250, bbox_inches="tight")
    
    out_pdf = out_dir / f"wavefield_q_forward_homogeneous_{qref}.png"
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=250, bbox_inches="tight")
    
    
    plt.close(fig)
    print(f"Figure saved -> {out_pdf}")


if __name__ == "__main__":
    main()
