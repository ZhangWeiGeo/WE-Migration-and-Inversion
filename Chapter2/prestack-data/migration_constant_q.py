#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Constant-Q viscoacoustic forward modeling + reverse-time migration (RTM)
with Q-compensation, using a pseudo-spectral (FFT) propagator.

Python port of:
  ../XIng-and-Zhu-2021-08-13/migration/test-1-m-400-300/
      migration_FFT_m_400_300_{1,2,3}.m

This file is written as a FLAT, MATLAB-style script: it runs top to bottom,
and every array stays in the namespace so you can re-run any part (in
particular the PLOTTING cell at the bottom) in an interactive session
(VSCode "Run Cell", Spyder, or IPython %run).  The `#%%` markers delimit
cells just like MATLAB's `%%` section breaks.

Helper routines live in func.py (the equivalent of the MATLAB func/ folder).

Physics
-------
modeling_type / migration_type:
    1 : acoustic
    2 : viscoacoustic, Xing & Zhu (2019, GJI), eq. 8
    3 : viscoacoustic, Zhu & Harris (2014, Geophysics), eq. 11
att_type (modeling): 1 atten+disp, 2 disp only, 3 atten only
compensate_filter (migration): 0 none, 1 Tukey low-pass stabiliser

Reference:
  Wei Zhang & M.D. Sacchi, "A Friendly Guide to Wave Equation Migration",
  Chapter 2.8  Q-compensated one-way wave-equation propagators (constant-Q).
"""

# %% ── imports & two small propagator helpers ───────────────────────────────
import os
import time
import numpy as np
import matplotlib.pyplot as plt

import constant_q_func as F

np.seterr(over='ignore', invalid='ignore')


def build_q_coeffs(vel, qp, w0):
    """Dispersion / attenuation scale fields (Xing&Zhu, Zhu&Harris)."""
    gamma = (1.0 / np.pi) * np.arctan(1.0 / qp)
    c0 = vel.copy()
    c = c0 * np.cos(np.pi * gamma / 2.0)
    return dict(
        gamma=gamma, c0=c0, c=c,
        dispe_scale1=+gamma * w0 / c,                       # Xing & Zhu (2019)
        dispe_scale2=-gamma * c / w0,
        atten_scale1=-np.pi * gamma / c,
        atten_scale2=+np.pi * gamma ** 2 / w0,
        eta=-c0 ** (2.0 * gamma) * w0 ** (-2.0 * gamma) * np.cos(np.pi * gamma),
        tau=-c0 ** (2.0 * gamma - 1) * w0 ** (-2.0 * gamma) * np.sin(np.pi * gamma),
    )


def pspectral_step(p1, p2, k_2_k, a4, a5, a6, pml, prop_type, att_type,
                   coeffs, dt, migration=False, compensate_filter=0,
                   tukey_xz=None):
    """
    One pseudo-spectral leap-frog step:  p3 = f(p1, p2).
    prop_type : 1 acoustic, 2 Xing&Zhu, 3 Zhu&Harris
    migration : False → modeling (atten ADDED, att_type gated)
                True  → Q-compensation (atten SUBTRACTED, both terms always on)
    """
    p_fft = np.fft.fft2(p2)
    lap_p_x = np.real(np.fft.ifft2(-k_2_k * p_fft))
    tmp6 = a6 * lap_p_x
    p3 = a4 * p2 + a5 * p1 + tmp6

    if prop_type == 2:                                        # Xing & Zhu 2019
        disp_item = atten_item = 0.0
        if migration or att_type in (1, 2):
            d1 = coeffs['dispe_scale1'] * np.real(np.fft.ifft2(k_2_k ** 0.5 * p_fft))
            d2 = coeffs['dispe_scale2'] * np.real(np.fft.ifft2(k_2_k ** 1.5 * p_fft))
            disp_item = d1 + d2
        if migration or att_type in (1, 3):
            ptk = np.fft.fft2((p2 - p1) / dt)
            a1k = (k_2_k ** 0.5) * ptk
            a2k = -k_2_k * ptk
            if migration and compensate_filter == 1 and tukey_xz is not None:
                a1k = a1k * tukey_xz
                a2k = a2k * tukey_xz
            atten_item = (coeffs['atten_scale1'] * np.real(np.fft.ifft2(a1k)) +
                          coeffs['atten_scale2'] * np.real(np.fft.ifft2(a2k)))
        p3 = p3 + pml * ((disp_item - atten_item) if migration
                         else (disp_item + atten_item))

    elif prop_type == 3:                                      # Zhu & Harris 2014
        gamma = coeffs['gamma']
        disp_item = atten_item = 0.0
        if migration or att_type in (1, 2):
            disp_item = coeffs['eta'] * np.real(
                np.fft.ifft2(k_2_k ** (gamma + 1) * p_fft))
        if migration or att_type in (1, 3):
            ptk = np.fft.fft2((p2 - p1) / dt)
            a1k = (k_2_k ** (gamma + 0.5)) * ptk
            if migration and compensate_filter == 1 and tukey_xz is not None:
                a1k = a1k * tukey_xz
            atten_item = coeffs['tau'] * np.real(np.fft.ifft2(a1k))
        if migration:
            p3 = p3 + pml * (disp_item - atten_item) - tmp6
        elif att_type == 1:
            p3 = p3 + pml * (disp_item + atten_item) - tmp6
        elif att_type == 2:
            p3 = p3 + pml * disp_item - tmp6
        elif att_type == 3:
            p3 = p3 + pml * atten_item

    return p3


# %% ── PARAMETERS  (edit these, like the top of the MATLAB script) ──────────
path = os.path.dirname(os.path.abspath(__file__)) + '/'
output_path = path + 'data-mig1/'

vel_file = '../../../Data/Chapter2-data/m-400-300'
read_velocity_file = 1
vp_ref = 3000

qp_file = '../../../Data/Chapter2-data/m-400-300'
read_qp_file = 0
vp_ratio_qp = 3.516           # Q = vp_ratio_qp * vp^2.2 / 1e6
qp_ref = 20

modeling_type = 2             # 0 none, 1 acoustic, 2 Xing&Zhu, 3 Zhu&Harris
att_type = 1                  # 1 atten+disp, 2 disp, 3 atten
migration_type = 1            # 0 none, 1 acoustic, 2/3 viscoacoustic
compensate_filter = 1         # 0 none, 1 Tukey low-pass stabiliser

cutoff_fre = 120
taper_ratio = 0.5
filter_velocity = 3000
G_lim = 40

cut_direct_wave = 250         # extra samples after direct-wave traveltime
cut_nz1_set_zero = 30
cut_nz2_set_zero = 40
set_zero_mark = 2

smooth_time_vp = 2
smooth_time_qp = 2
Gaussian_standard_deviation_vp = 10
Gaussian_standard_deviation_qp = 10

nx = 400
nz = 300
dx = 10.0
dz = 10.0
lt = 5000
dt = 0.001
freq = 20.0
reference_fre = 20.0
w0 = 2.0 * np.pi * reference_fre

bu = bd = bl = br = 200
att_arr_coeff = 200
nnx = nx + bl + br
nnz = nz + bu + bd

sx0 = 201;  sx_int = 50;  sz0 = 1;  sz_int = 0;  shot_num = 1
rx = 1;     rx_int = 1;   rz = 1;   rz_int = 0;  receiver_num = nx

output_wavefield_t_interval = 100   # set 0 to skip wavefield snapshots

# run-stage switches (handy when debugging just one part)
do_modeling = True
do_migration = False
do_plot = False


# %% ── SETUP: directories, source/receiver geometry, models, wavenumbers ────
tag = modeling_type ** migration_type
wavefield_path = os.path.join(output_path, f'wavefield{tag}')
result_path = os.path.join(output_path, f'result{tag}')
shotgather_path = os.path.join(output_path, f'shotgather{tag}')
for _d in (output_path, result_path, shotgather_path):
    os.makedirs(_d, exist_ok=True)
if output_wavefield_t_interval != 0:
    os.makedirs(wavefield_path, exist_ok=True)

sx_arr = [sx0 + i * sx_int for i in range(shot_num)]
sz_arr = [sz0 + i * sz_int for i in range(shot_num)]
rx_arr = np.array([bl + rx + i * rx_int for i in range(receiver_num)]) - 1  # 0-based

wave_length = int(np.floor(1.0 / freq / dt * 2 * 1.5))
ricker_arr = F.ricker_func(freq, dt, wave_length, lt)
F.fwrite_file_1d(os.path.join(result_path, 'ricker_arr.bin'),
                 ricker_arr.reshape(-1, 1))

# velocity
if read_velocity_file != 0:
    vel_tmp = F.fread_file_1d(vel_file, nx, nz)
else:
    vel_tmp = np.full((nz, nx), float(vp_ref))
F.fwrite_file_1d(os.path.join(result_path, 'vel_tmp.bin'), vel_tmp)
true_vel = F.expand_vel_boundary(vel_tmp, nx, nz, bu, bd, bl, br)
F.fwrite_file_1d(os.path.join(result_path, 'true_vel.bin'), true_vel)

# Q
if read_qp_file != 0:
    qp_tmp = F.fread_file_1d(qp_file, nx, nz)
elif vp_ratio_qp != 0:
    qp_tmp = vp_ratio_qp * vel_tmp ** 2.2 / 1.0e6
else:
    qp_tmp = np.full((nz, nx), float(qp_ref))
F.fwrite_file_1d(os.path.join(result_path, 'qp_tmp.bin'), qp_tmp)
true_qp = F.expand_vel_boundary(qp_tmp, nx, nz, bu, bd, bl, br)
F.fwrite_file_1d(os.path.join(result_path, 'true_qp.bin'), true_qp)

# absorbing boundary + wavenumber grids
att_arr = att_arr_coeff * F.form_PML_attenuation(nx, nz, bu, bd, bl, br, 3)
F.fwrite_file_1d(os.path.join(result_path, 'Attenuation.bin'), att_arr)

kx_arr, kz_arr = F.kx_kz_arr_func(nnx, nnz, dx, dz)
F.fwrite_file_1d(os.path.join(result_path, 'kx_arr.bin'), kx_arr)
F.fwrite_file_1d(os.path.join(result_path, 'kz_arr.bin'), kz_arr)
k_2_k = kx_arr ** 2 + kz_arr ** 2


# %% ── FORWARD MODELING  (generate observed shot gathers) ───────────────────
if do_modeling and modeling_type != 0:
    print('=' * 60, '\nFORWARD MODELING\n', '=' * 60, sep='')

    a4 = (2.0 - dt * dt * att_arr * att_arr) / (1.0 + dt * att_arr)
    a5 = -(1.0 - dt * att_arr) / (1.0 + dt * att_arr)
    a6 = (dt * dt * true_vel * true_vel) / (1.0 + dt * att_arr)
    pml = (dt * dt * true_vel * true_vel) / (1.0 + dt * att_arr)
    coeffs_model = build_q_coeffs(true_vel, true_qp, w0) if modeling_type > 1 else None

    for ishot in range(shot_num):
        sx, sz = sx_arr[ishot], sz_arr[ishot]
        p1 = np.zeros((nnz, nnx))
        p2 = np.zeros((nnz, nnx))
        obs_shot = np.zeros((lt, receiver_num))

        t0 = time.time()
        for it in range(1, lt + 1):
            if it % 100 == 0:
                print(f'  modeling it={it}, ishot={ishot}, sx={sx-1}, sz={sz-1}')
            p2[bu + sz - 1, bl + sx - 1] += ricker_arr[it - 1]
            p3 = pspectral_step(p1, p2, k_2_k, a4, a5, a6, pml,
                                modeling_type, att_type, coeffs_model, dt,
                                migration=False)
            p1, p2 = p2, p3
            obs_shot[it - 1, :] = p3[bu + rz - 1, rx_arr]
            if output_wavefield_t_interval != 0 and it % output_wavefield_t_interval == 0:
                F.fwrite_file_1d(os.path.join(wavefield_path, f'it1-{it}.bin'),
                                 p3[bu:bu + nz, bl:bl + nx])
        print(f'  shot {ishot} modeling: {time.time()-t0:.1f}s')

        F.fwrite_file_1d(os.path.join(
            shotgather_path, f'direct_obs_shot_z_sx_{sx-1}_sz_{sz-1}'), obs_shot)
        if cut_direct_wave != 0:
            obs_cut = F.cut_direct_optimized_and_tapering(
                obs_shot, true_vel, receiver_num, lt, bu, bl, sx, sz,
                rx, rz, dx, dz, dt, wave_length, cut_direct_wave)
            F.fwrite_file_1d(os.path.join(
                shotgather_path, f'obs_shot_z_sx_{sx-1}_sz_{sz-1}'), obs_cut)


# %% ── MIGRATION setup: smoothed models + Tukey stabiliser ──────────────────
if do_migration and migration_type != 0:
    print('=' * 60, '\nMIGRATION\n', '=' * 60, sep='')

    velocity_average = vel_tmp.mean() if read_velocity_file != 0 else float(vp_ref)
    landa = int(np.floor(velocity_average / 2.0 / freq / dx))
    length_vp = int(np.floor(landa * smooth_time_vp))
    length_qp = int(np.floor(landa * smooth_time_qp))

    if length_vp > 0:
        g_vp = F.fspecial_gaussian(length_vp, Gaussian_standard_deviation_vp)
        F.fwrite_file_1d(os.path.join(result_path, 'g_s_filter_vp.bin'), g_vp)
        tmp_vel = F.imfilter_gaussian(true_vel, g_vp)[bu:bu + nz, bl:bl + nx]
        mig_vel = F.expand_vel_boundary(tmp_vel, nx, nz, bu, bd, bl, br)
        F.fwrite_file_1d(os.path.join(result_path, 'mig_vel.bin'), mig_vel)
        F.fwrite_file_1d(os.path.join(result_path, 'mig_vel_cut.bin'),
                         mig_vel[bu:bu + nz, bl:bl + nx])
    else:
        mig_vel = true_vel.copy()

    if length_qp > 0:
        g_qp = F.fspecial_gaussian(length_qp, Gaussian_standard_deviation_qp)
        F.fwrite_file_1d(os.path.join(result_path, 'g_s_filter_qp.bin'), g_qp)
        tmp_qp = F.imfilter_gaussian(true_qp, g_qp)[bu:bu + nz, bl:bl + nx]
        mig_qp = F.expand_vel_boundary(tmp_qp, nx, nz, bu, bd, bl, br)
        F.fwrite_file_1d(os.path.join(result_path, 'mig_qp.bin'), mig_qp)
        F.fwrite_file_1d(os.path.join(result_path, 'mig_qp_cut.bin'),
                         mig_qp[bu:bu + nz, bl:bl + nx])
    else:
        mig_qp = true_qp.copy()

    tukey_xz = None
    if compensate_filter == 1:
        cut_off_k = 2.0 * np.pi * cutoff_fre / filter_velocity
        fx = F.cuda_make_filter_tukey_1d_x_new(dx, nnx, cut_off_k, taper_ratio)
        fz = F.cuda_make_filter_tukey_1d_z_new(dz, nnz, cut_off_k, taper_ratio)
        tukey_x = np.tile(fx[np.newaxis, :], (nnz, 1))
        tukey_z = np.tile(fz[:, np.newaxis], (1, nnx))
        tukey_xz = tukey_x * tukey_z
        F.fwrite_file_1d(os.path.join(result_path, 'tukey_x.bin'), tukey_x)
        F.fwrite_file_1d(os.path.join(result_path, 'tukey_z.bin'), tukey_z)
        F.fwrite_file_1d(os.path.join(result_path, 'tukey_xz.bin'), tukey_xz)

    # migration update coefficients
    a4 = (2.0 - dt * dt * att_arr * att_arr) / (1.0 + dt * att_arr)
    a5 = -(1.0 - dt * att_arr) / (1.0 + dt * att_arr)
    a6 = (dt * dt * mig_vel * mig_vel) / (1.0 + dt * att_arr)
    pml = (dt * dt * mig_vel * mig_vel) / (1.0 + dt * att_arr)
    coeffs_mig = build_q_coeffs(mig_vel, mig_qp, w0) if migration_type > 1 else None


# %% ── MIGRATION run: source forward + receiver backward + imaging ──────────
if do_migration and migration_type != 0:
    total_mig_result1 = np.zeros((nz, nx))
    total_mig_result2 = np.zeros((nz, nx))

    for ishot in range(shot_num):
        sx, sz = sx_arr[ishot], sz_arr[ishot]
        shot_mig_result1 = np.zeros((nz, nx))
        total_wavefield = np.zeros((nz, nx, lt), dtype=np.float32)

        # source-side forward propagation
        p1 = np.zeros((nnz, nnx))
        p2 = np.zeros((nnz, nnx))
        t0 = time.time()
        for it in range(1, lt + 1):
            if it % 100 == 0:
                print(f'  fwd-mig it={it}, ishot={ishot}')
            p2[bu + sz - 1, bl + sx - 1] += ricker_arr[it - 1]
            p3 = pspectral_step(p1, p2, k_2_k, a4, a5, a6, pml,
                                migration_type, att_type, coeffs_mig, dt,
                                migration=True, compensate_filter=compensate_filter,
                                tukey_xz=tukey_xz)
            p1, p2 = p2, p3
            total_wavefield[:, :, it - 1] = p3[bu:bu + nz, bl:bl + nx]
            if output_wavefield_t_interval != 0 and it % output_wavefield_t_interval == 0:
                F.fwrite_file_1d(os.path.join(wavefield_path, f'it2-{it}.bin'),
                                 p3[bu:bu + nz, bl:bl + nx])
        print(f'  shot {ishot} fwd-mig: {time.time()-t0:.1f}s')

        # observed (direct-wave-muted) gather
        obs_shot = F.fread_file_1d(os.path.join(
            shotgather_path, f'obs_shot_z_sx_{sx-1}_sz_{sz-1}'), receiver_num, lt)

        # receiver-side backward propagation + imaging condition
        p1 = np.zeros((nnz, nnx))
        p2 = np.zeros((nnz, nnx))
        t0 = time.time()
        for it in range(1, lt + 1):
            if it % 100 == 0:
                print(f'  bwd-mig it={it}, ishot={ishot}')
            p2[bu + rz - 1, rx_arr] += obs_shot[lt - it, :]
            p3 = pspectral_step(p1, p2, k_2_k, a4, a5, a6, pml,
                                migration_type, att_type, coeffs_mig, dt,
                                migration=True, compensate_filter=compensate_filter,
                                tukey_xz=tukey_xz)
            p1, p2 = p2, p3
            if output_wavefield_t_interval != 0 and it % output_wavefield_t_interval == 0:
                F.fwrite_file_1d(os.path.join(wavefield_path, f'it3-{it}.bin'),
                                 p3[bu:bu + nz, bl:bl + nx])
            source_p3 = total_wavefield[:, :, lt - it]
            shot_mig_result1 += source_p3 * p3[bu:bu + nz, bl:bl + nx]
        print(f'  shot {ishot} bwd-mig: {time.time()-t0:.1f}s')

        if cut_nz1_set_zero != 0:
            shot_mig_result1 = F.attenuation_up(
                shot_mig_result1, cut_nz1_set_zero, cut_nz2_set_zero, set_zero_mark)
        F.fwrite_file_1d(os.path.join(
            result_path, f'result1_sx_{sx-1}_sz_{sz-1}'), shot_mig_result1)
        total_mig_result1 += shot_mig_result1

        demoinator = np.sum(total_wavefield.astype(np.float64) ** 2, axis=2)
        with np.errstate(divide='ignore', invalid='ignore'):
            shot_mig_result2 = np.where(demoinator != 0,
                                        shot_mig_result1 / demoinator, 0.0)
        F.fwrite_file_1d(os.path.join(
            result_path, f'result2_sx_{sx-1}_sz_{sz-1}'), shot_mig_result2)
        F.fwrite_file_1d(os.path.join(
            result_path, f'demoinator_sx_{sx-1}_sz_{sz-1}'), demoinator)
        total_mig_result2 += shot_mig_result2

    F.fwrite_file_1d(os.path.join(result_path, 'total-result1'), total_mig_result1)
    F.fwrite_file_1d(os.path.join(result_path, 'total-result2'), total_mig_result2)
    print('=' * 60, f'\nDone.  Results in: {result_path}', sep='')


# %% ── PLOTTING  (edit freely and re-run this cell; arrays are in namespace) ─
if do_plot:
    extent = [0, nx * dx / 1000., nz * dz / 1000., 0]

    def show(ax, img, title, cmap='gray', perc=99, clabel=None):
        if cmap == 'gray':
            vmax = max(np.percentile(np.abs(img), perc), 1e-12)
            im = ax.imshow(img, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax,
                           extent=extent, interpolation='bilinear')
        else:
            im = ax.imshow(img, aspect='auto', cmap=cmap, extent=extent,
                           interpolation='bilinear')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Distance (km)'); ax.set_ylabel('Depth (km)')
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if clabel:
            cb.set_label(clabel, fontsize=8)

    # prefer migration models / results already in memory; else read from disk
    _vel = mig_vel[bu:bu + nz, bl:bl + nx] if 'mig_vel' in dir() else vel_tmp
    _qp = mig_qp[bu:bu + nz, bl:bl + nx] if 'mig_qp' in dir() else qp_tmp
    _r1 = total_mig_result1 if 'total_mig_result1' in dir() else \
        F.fread_file_1d(os.path.join(result_path, 'total-result1'), nx, nz)
    _r2 = total_mig_result2 if 'total_mig_result2' in dir() else \
        F.fread_file_1d(os.path.join(result_path, 'total-result2'), nx, nz)

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    show(axes[0, 0], _vel, 'Migration velocity', cmap='jet', clabel='m/s')
    show(axes[0, 1], _qp, 'Migration Q', cmap='viridis', clabel='Q')
    show(axes[1, 0], _r1, 'RTM image: cross-correlation (total-result1)')
    show(axes[1, 1], _r2, 'RTM image: illumination-normalised (total-result2)')
    fig.suptitle('Constant-Q RTM results', fontsize=14, y=1.0)
    plt.tight_layout()

    out_png = os.path.join(result_path, 'figure.png')
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    print(f'Figure saved -> {out_png}')
    plt.show()
