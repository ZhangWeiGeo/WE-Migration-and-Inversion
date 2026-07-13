#!/usr/bin/env python3
"""
Utility functions for constant-Q viscoacoustic modeling / RTM.

Python translations of the MATLAB helpers in
  ../XIng-and-Zhu-2021-08-13/migration/test-1-m-400-300/func/*.m

Binary I/O convention
---------------------
MATLAB stores arrays in column-major (Fortran) order, and
fread/fwrite_file_1d write the raw float32 stream.  To stay byte-compatible
with the existing *.bin files, all reads/writes here use order='F'.
"""

import numpy as np
from scipy.ndimage import convolve


# ─────────────────────────────────────────────────────────────────────────────
# Binary I/O  (fread_file_1d.m / fwrite_file_1d.m)
# ─────────────────────────────────────────────────────────────────────────────

def fread_file_1d(filename, nx, nz):
    """Read nx*nz float32 values and reshape to (nz, nx) column-major."""
    data = np.fromfile(filename, dtype=np.float32, count=nx * nz)
    return data.reshape((nz, nx), order='F').astype(np.float64)


def fwrite_file_1d(filename, matrix):
    """Write a 2-D array as raw float32 in column-major order."""
    arr = np.asarray(matrix, dtype=np.float32)
    arr.flatten(order='F').tofile(filename)


# ─────────────────────────────────────────────────────────────────────────────
# Source wavelet  (ricker_func.m)
# ─────────────────────────────────────────────────────────────────────────────

def ricker_func(fm, dt, wave_length, nt):
    """Ricker wavelet (1-D array of length nt)."""
    if dt > 0.1:
        dt = dt * 0.001
    it = np.arange(1, nt + 1)
    t_r = (it - wave_length / 2.0) * dt
    tmp = (np.pi * fm * t_r) ** 2
    return (1.0 - 2.0 * tmp) * np.exp(-tmp)


# ─────────────────────────────────────────────────────────────────────────────
# Wavenumber grids  (kx_kz_arr_func.m)
# ─────────────────────────────────────────────────────────────────────────────

def kx_kz_arr_func(nnx, nnz, dx, dz):
    """
    Build 2-D wavenumber arrays kx_arr, kz_arr (shape nnz x nnx),
    in FFT (unshifted) order, matching kx_kz_arr_func.m.
    """
    dkx = 2.0 * np.pi / (nnx * dx)
    dkz = 2.0 * np.pi / (nnz * dz)

    # MATLAB (1-based):  ix<=nx/2 → (ix-1)*dk ;  ix>nx/2 → (ix-nx)*dk
    # 0-based equivalent: i<nnx/2 → i*dk ; i>=nnx/2 → (i+1-nnx)*dk
    ix = np.arange(nnx)
    kx_1d = np.where(ix < nnx / 2, ix, ix + 1 - nnx).astype(float) * dkx

    iz = np.arange(nnz)
    kz_1d = np.where(iz < nnz / 2, iz, iz + 1 - nnz).astype(float) * dkz

    kx_arr = np.tile(kx_1d[np.newaxis, :], (nnz, 1))
    kz_arr = np.tile(kz_1d[:, np.newaxis], (1, nnx))
    return kx_arr, kz_arr


# ─────────────────────────────────────────────────────────────────────────────
# Model boundary padding  (expand_vel_boundary.m)
# ─────────────────────────────────────────────────────────────────────────────

def expand_vel_boundary(vel_tmp, nx, nz, bu, bd, bl, br):
    """Replicate edge values into the absorbing boundary region."""
    nnx = nx + bl + br
    nnz = nz + bu + bd
    out = np.zeros((nnz, nnx))

    # middle
    out[bu:bu + nz, bl:bl + nx] = vel_tmp
    # up / down (replicate first / last row)
    out[:bu, bl:bl + nx] = vel_tmp[0, :]
    out[bu + nz:, bl:bl + nx] = vel_tmp[nz - 1, :]
    # left / right (replicate first / last column)
    out[bu:bu + nz, :bl] = vel_tmp[:, [0]]
    out[bu:bu + nz, bl + nx:] = vel_tmp[:, [nx - 1]]
    # corners
    out[:bu, :bl] = vel_tmp[0, 0]
    out[:bu, bl + nx:] = vel_tmp[0, nx - 1]
    out[bu + nz:, :bl] = vel_tmp[nz - 1, 0]
    out[bu + nz:, bl + nx:] = vel_tmp[nz - 1, nx - 1]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# PML-style absorbing taper  (form_PML_attenuation.m)
# ─────────────────────────────────────────────────────────────────────────────

def form_PML_attenuation(nx, nz, bu, bd, bl, br, mark):
    """
    Additive (1/L)^mark absorbing profile in the boundary region.
    Matches form_PML_attenuation.m.
    """
    nnx = nx + bl + br
    nnz = nz + bu + bd
    att = np.zeros((nnz, nnx))

    up_att = (np.linspace(bu, 1, bu) / bu) ** mark      # bu values
    down_att = (np.linspace(1, bd, bd) / bd) ** mark    # bd values
    left_att = (np.linspace(bl, 1, bl) / bl) ** mark    # bl values
    right_att = (np.linspace(1, br, br) / br) ** mark   # br values

    att[:bu, :] += up_att[:, np.newaxis]
    att[nz + bu:, :] += down_att[:, np.newaxis]
    att[:, :bl] += left_att[np.newaxis, :]
    att[:, nx + bl:] += right_att[np.newaxis, :]
    return att


# ─────────────────────────────────────────────────────────────────────────────
# Shallow mute of the migration image  (attenuation_up.m)
# ─────────────────────────────────────────────────────────────────────────────

def attenuation_up(inp, z1, z2, mark):
    """Zero the top z1 rows, then sin^mark taper rows z1..z2."""
    out = inp.copy()
    out[:z1, :] = 0.0
    for m in range(z1, z2):
        scale1 = (m - z1) / (z2 - z1) * np.pi / 2.0
        out[m, :] = out[m, :] * (np.sin(scale1) ** mark)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Tukey low-pass filters in the wavenumber domain
#   (cuda_make_filter_tukey_1d_x_new.m / _z_new.m)
# ─────────────────────────────────────────────────────────────────────────────

def _tukey_1d(d, n, cut_off_k, taper_ratio):
    """1-D Tukey-type low-pass window in FFT order (length n)."""
    tukey = np.zeros(n)
    dk = 2.0 * np.pi / (n * d)
    end1 = int(np.floor(cut_off_k / dk))
    beg1 = int(np.floor((1 - taper_ratio) * end1))
    length = end1 - beg1
    if length <= 0:
        length = 1

    # 0-based reproduction of the MATLAB index ranges
    for ix in range(0, max(beg1 - 1, 0)):
        tukey[ix] = 1.0
    for ix in range(beg1, end1 - 1):
        if 0 <= ix < n:
            tukey[ix] = 0.5 * (1.0 + np.cos(np.pi / length * (ix - beg1)))
    for ix in range(end1, n - end1 - 1):
        if 0 <= ix < n:
            tukey[ix] = 0.0
    for ix in range(n - end1, n - beg1 - 1):
        if 0 <= ix < n:
            tukey[ix] = 0.5 * (1.0 + np.cos(np.pi / length * (ix - n + beg1 + 1)))
    for ix in range(n - beg1, n):
        if 0 <= ix < n:
            tukey[ix] = 1.0
    return tukey


def cuda_make_filter_tukey_1d_x_new(dx, nnx, cut_off_k, taper_ratio):
    return _tukey_1d(dx, nnx, cut_off_k, taper_ratio)


def cuda_make_filter_tukey_1d_z_new(dz, nnz, cut_off_k, taper_ratio):
    return _tukey_1d(dz, nnz, cut_off_k, taper_ratio)


# ─────────────────────────────────────────────────────────────────────────────
# Direct-wave mute on a shot gather  (cut_direct_optimized_and_tapering.m)
# ─────────────────────────────────────────────────────────────────────────────

def cut_direct_optimized_and_tapering(s_recording, mig_vel, receiver_num,
                                      lt, bu, bl, sx, sz, rx, rz,
                                      dx, dz, dt, wave_length, cut_direct_wave):
    """
    Zero the samples before (direct-wave traveltime + cut_direct_wave) for
    each trace.  Indices follow the MATLAB 1-based source/receiver layout.
    """
    out = s_recording.copy()
    vel = mig_vel[bu + sz - 1, bl + sx - 1]   # MATLAB (bu+sz, bl+sx), 1-based

    for ig in range(1, receiver_num + 1):
        length_x = abs((ig + rx - sx) * dx)
        length_t = length_x / vel
        length_nt = int(np.floor(length_t / dt + 0.5))
        nt_cut = length_nt + cut_direct_wave
        nt_cut = min(nt_cut, lt)
        out[:nt_cut, ig - 1] = 0.0
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Gaussian smoothing kernel  (fspecial('gaussian') + imfilter)
# ─────────────────────────────────────────────────────────────────────────────

def fspecial_gaussian(n, sigma):
    """
    Rotationally-symmetric Gaussian low-pass kernel, n x n, normalised to 1.
    Matches MATLAB fspecial('gaussian', n, sigma).
    """
    n = int(n)
    if n < 1:
        n = 1
    siz = (n - 1) / 2.0
    y, x = np.mgrid[-siz:siz + 1, -siz:siz + 1]
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < np.finfo(float).eps * h.max()] = 0
    s = h.sum()
    if s != 0:
        h = h / s
    return h


def imfilter_gaussian(img, kernel):
    """
    Correlate image with kernel using zero padding (imfilter default).
    For a symmetric Gaussian kernel correlation == convolution.
    """
    return convolve(img, kernel, mode='constant', cval=0.0)
