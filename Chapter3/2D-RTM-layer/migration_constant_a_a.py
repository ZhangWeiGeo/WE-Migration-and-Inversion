#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Acoustic forward modeling + reverse-time migration (RTM), using a
pseudo-spectral (FFT) propagator and several imaging conditions.

Python port of:
  ../XIng-and-Zhu-2021-08-13/migration/test-1-m-400-300/
      migration_FFT_m_400_300_{1,2,3}.m

This file is written as a FLAT, MATLAB-style script: it runs top to bottom,
and every array stays in the namespace so you can re-run any part (in
particular the PLOTTING cell at the bottom) in an interactive session
(VSCode "Run Cell", Spyder, or IPython %run).  The `#%%` markers delimit
cells just like MATLAB's `%%` section breaks.

Helper routines live in constant_q_func.py (the equivalent of the MATLAB
func/ folder; this script only uses the acoustic utilities).

Reference:
  Wei Zhang & M.D. Sacchi, "A Friendly Guide to Wave Equation Migration",
  Chapter 3 RTM imaging conditions.
"""

# %% ── imports & propagator / imaging helpers ───────────────────────────────
import os
import time
import numpy as np
import matplotlib.pyplot as plt

import constant_q_func as F

np.seterr(over='ignore', invalid='ignore')


def pspectral_step(p1, p2, k_2_k, a4, a5, a6):
    """One acoustic pseudo-spectral leap-frog step: p3 = f(p1, p2)."""
    p_fft   = np.fft.fft2(p2)
    lap_p_x = np.real(np.fft.ifft2(-k_2_k * p_fft))
    return a4 * p2 + a5 * p1 + a6 * lap_p_x


def field_gradient(field, dx, dz):
    dp_dz, dp_dx = np.gradient(field, dz, dx, edge_order=1)
    return dp_dx, dp_dz


def angle_weight_from_poynting(source, receiver, dsource_dt, dreceiver_dt,
                               dx, dz, theta_max, angle_power, eps_p):
    ds_dx, ds_dz = field_gradient(source, dx, dz)
    dr_dx, dr_dz = field_gradient(receiver, dx, dz)

    ps_x = -dsource_dt * ds_dx
    ps_z = -dsource_dt * ds_dz
    pr_x = -dreceiver_dt * dr_dx
    pr_z = -dreceiver_dt * dr_dz

    ps_norm = np.sqrt(ps_x * ps_x + ps_z * ps_z) + eps_p
    pr_norm = np.sqrt(pr_x * pr_x + pr_z * pr_z) + eps_p
    cos_arg = ((ps_x / ps_norm) * (pr_x / pr_norm) +
                (ps_z / ps_norm) * (pr_z / pr_norm))
    theta = 0.5 * np.arccos(np.clip(cos_arg, -1.0, 1.0))
    weight = np.ones_like(theta)
    large_angle = np.abs(theta) > theta_max
    weight[large_angle] = np.cos(theta[large_angle]) ** angle_power
    return weight


def source_time_derivative(total_wavefield, it, dt):
    nt = total_wavefield.shape[2]
    if it <= 0:
        return (total_wavefield[:, :, 1] - total_wavefield[:, :, 0]) / dt
    if it >= nt - 1:
        return (total_wavefield[:, :, nt - 1] - total_wavefield[:, :, nt - 2]) / dt
    return (total_wavefield[:, :, it + 1] - total_wavefield[:, :, it - 1]) / (2.0 * dt)


def deconvolution_image(total_wavefield, receiver_wavefield_file, shape,
                        eps_scale=1.0e-3, chunk_nz=12):
    receiver_wavefield = np.memmap(
        receiver_wavefield_file, dtype=np.float32, mode='r', shape=shape)
    image = np.zeros(shape[:2], dtype=np.float64)

    for z0 in range(0, shape[0], chunk_nz):
        z1 = min(z0 + chunk_nz, shape[0])
        src = total_wavefield[z0:z1, :, :].astype(np.float64)
        rec = np.asarray(receiver_wavefield[z0:z1, :, :], dtype=np.float64)
        src_f = np.fft.fft(src, axis=2)
        rec_f = np.fft.fft(rec, axis=2)
        denom = np.abs(src_f) ** 2
        eps = eps_scale * float(np.max(denom))
        image[z0:z1, :] = np.sum(
            np.real(src_f * np.conj(rec_f) / (denom + eps)), axis=2)
    return image


def attenuate_image_top(image):
    if cut_nz1_set_zero == 0:
        return image
    return F.attenuation_up(image, cut_nz1_set_zero, cut_nz2_set_zero, set_zero_mark)


# %% ── PARAMETERS  (edit these, like the top of the MATLAB script) ──────────
path = os.path.dirname(os.path.abspath(__file__)) + '/'
output_path = path + 'acoustic-rtm-output/'

vel_file = '../../Data/m-400-300'
read_velocity_file = 0
vp_ref = 3000

cut_direct_wave = 250         # extra samples after direct-wave traveltime
cut_nz1_set_zero = 10
cut_nz2_set_zero = 15
set_zero_mark = 2

smooth_time_vp = 0
Gaussian_standard_deviation_vp = 10

eps_poynting = 1.0e-12
eps_image = 1.0e-6
eps_excitation = 1.0e-6
theta_max_deg = 0
angle_power = 4
deconvolution_eps_scale = 0.0001
deconvolution_chunk_nz = 1

# nx = 400
# nz = 300
nx = 300
nz = 200
dx = 10.0
dz = 10.0
lt = 2000
dt = 0.001
freq = 15

bu = bd = bl = br = 100
att_arr_coeff = 150
nnx = nx + bl + br
nnz = nz + bu + bd

sx0 = nx//2+1;  sx_int = 20;  sz0 = 1;  sz_int = 0;  shot_num = 1
rx = 1;     rx_int = 1;   rz = 1;   rz_int = 0;  receiver_num = nx

output_wavefield_t_interval = 800   # set 0 to skip wavefield snapshots

# run-stage switches (handy when debugging just one part)
do_modeling = True
do_migration = True
do_plot = True


# %% ── SETUP: directories, source/receiver geometry, models, wavenumbers ────
wavefield_path = os.path.join(output_path, 'wavefield')
result_path = os.path.join(output_path, 'result')
shotgather_path = os.path.join(output_path, 'shotgather')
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
    vel_tmp = np.zeros([nz,nx]);
    vel_tmp[0:nz//2, : ] = 1500
    vel_tmp[nz//2:,  :  ] = 2000



F.fwrite_file_1d(os.path.join(result_path, 'vel_tmp.bin'), vel_tmp)
F.fwrite_file_1d(os.path.join(result_path, 'true_velocity.bin'), vel_tmp)
true_vel = F.expand_vel_boundary(vel_tmp, nx, nz, bu, bd, bl, br)
F.fwrite_file_1d(os.path.join(result_path, 'true_vel.bin'), true_vel)

# absorbing boundary + wavenumber grids
att_arr = att_arr_coeff * F.form_PML_attenuation(nx, nz, bu, bd, bl, br, 3)
F.fwrite_file_1d(os.path.join(result_path, 'Attenuation.bin'), att_arr)

kx_arr, kz_arr = F.kx_kz_arr_func(nnx, nnz, dx, dz)
F.fwrite_file_1d(os.path.join(result_path, 'kx_arr.bin'), kx_arr)
F.fwrite_file_1d(os.path.join(result_path, 'kz_arr.bin'), kz_arr)
k_2_k = kx_arr ** 2 + kz_arr ** 2


# %% ── FORWARD MODELING  (generate observed shot gathers) ───────────────────
if do_modeling:
    print('=' * 60, '\nFORWARD MODELING\n', '=' * 60, sep='')

    a4 = (2.0 - dt * dt * att_arr * att_arr) / (1.0 + dt * att_arr)
    a5 = -(1.0 - dt * att_arr) / (1.0 + dt * att_arr)
    a6 = (dt * dt * true_vel * true_vel) / (1.0 + dt * att_arr)

    for ishot in range(shot_num):
        sx, sz = sx_arr[ishot], sz_arr[ishot]
        p1 = np.zeros((nnz, nnx))
        p2 = np.zeros((nnz, nnx))
        obs_shot = np.zeros((lt, receiver_num))

        t0 = time.time()
        for it in range(1, lt + 1):
            if it % 100 == 0:
                print(f'  modeling it={it}, ishot={ishot}, sx={sx-1}, sz={sz-1}')
            p2[bu + sz - 1, bl + sx - 1] -= ricker_arr[it - 1]
            p3 = pspectral_step(p1, p2, k_2_k, a4, a5, a6)
            p1, p2 = p2, p3
            obs_shot[it - 1, :] = p3[bu + rz - 1, rx_arr]
            if output_wavefield_t_interval != 0 and it % output_wavefield_t_interval == 0:
                F.fwrite_file_1d(os.path.join(wavefield_path, f'it1-{it}.bin'),
                                 p3[bu:bu + nz, bl:bl + nx])
        print(f'  shot {ishot} modeling: {time.time()-t0:.1f}s')

        F.fwrite_file_1d(os.path.join(
            shotgather_path, f'direct_obs_shot_z_sx_{sx-1}_sz_{sz-1}'), obs_shot)
        if ishot == shot_num // 2:
            F.fwrite_file_1d(os.path.join(shotgather_path, 'shot_sx_middle.bin'), obs_shot)
        if cut_direct_wave != 0:
            obs_cut = F.cut_direct_optimized_and_tapering(
                obs_shot, true_vel, receiver_num, lt, bu, bl, sx, sz,
                rx, rz, dx, dz, dt, wave_length, cut_direct_wave)
            F.fwrite_file_1d(os.path.join(
                shotgather_path, f'obs_shot_z_sx_{sx-1}_sz_{sz-1}'), obs_cut)
            if ishot == shot_num // 2:
                F.fwrite_file_1d(os.path.join(
                    shotgather_path, 'shot_sx_middle_direct_muted.bin'), obs_cut)


# %% ── MIGRATION setup: smoothed migration velocity ─────────────────────────
if do_migration:
    print('=' * 60, '\nMIGRATION\n', '=' * 60, sep='')

    velocity_average = vel_tmp.mean() if read_velocity_file != 0 else float(vp_ref)
    landa = int(np.floor(velocity_average / 2.0 / freq / dx))
    length_vp = int(np.floor(landa * smooth_time_vp))
    if length_vp > 0:
        g_vp = F.fspecial_gaussian(length_vp, Gaussian_standard_deviation_vp)
        F.fwrite_file_1d(os.path.join(result_path, 'g_s_filter_vp.bin'), g_vp)
        tmp_vel = F.imfilter_gaussian(true_vel, g_vp)[bu:bu + nz, bl:bl + nx]
        mig_vel = F.expand_vel_boundary(tmp_vel, nx, nz, bu, bd, bl, br)
        F.fwrite_file_1d(os.path.join(result_path, 'mig_vel.bin'), mig_vel)
        F.fwrite_file_1d(os.path.join(result_path, 'mig_vel_cut.bin'),
                         mig_vel[bu:bu + nz, bl:bl + nx])
        F.fwrite_file_1d(os.path.join(result_path, 'migration_velocity.bin'),
                         mig_vel[bu:bu + nz, bl:bl + nx])
    else:
        mig_vel = true_vel.copy()
        F.fwrite_file_1d(os.path.join(result_path, 'migration_velocity.bin'),
                         mig_vel[bu:bu + nz, bl:bl + nx])

    # migration update coefficients
    a4 = (2.0 - dt * dt * att_arr * att_arr) / (1.0 + dt * att_arr)
    a5 = -(1.0 - dt * att_arr) / (1.0 + dt * att_arr)
    a6 = (dt * dt * mig_vel * mig_vel) / (1.0 + dt * att_arr)


# %% ── MIGRATION run: source forward + receiver backward + imaging ──────────
if do_migration:
    total_cc = np.zeros((nz, nx), dtype=np.float64)
    total_cc_normalized = np.zeros((nz, nx), dtype=np.float64)
    total_angle_weighted = np.zeros((nz, nx), dtype=np.float64)
    total_angle_weighted_normalized = np.zeros((nz, nx), dtype=np.float64)
    total_deconvolution = np.zeros((nz, nx), dtype=np.float64)
    total_excitation_amplitude = np.zeros((nz, nx), dtype=np.float64)
    total_inverse_scattering = np.zeros((nz, nx), dtype=np.float64)

    theta_max = np.deg2rad(theta_max_deg)
    mig_vel_cut = mig_vel[bu:bu + nz, bl:bl + nx]
    bulk_modulus = mig_vel_cut * mig_vel_cut
    density = np.ones_like(mig_vel_cut)

    for ishot in range(shot_num):
        sx, sz = sx_arr[ishot], sz_arr[ishot]
        shot_cc = np.zeros((nz, nx), dtype=np.float64)
        shot_angle_weighted = np.zeros((nz, nx), dtype=np.float64)
        shot_excitation_amplitude = np.zeros((nz, nx), dtype=np.float64)
        shot_inverse_bulk = np.zeros((nz, nx), dtype=np.float64)
        shot_inverse_density = np.zeros((nz, nx), dtype=np.float64)
        total_wavefield = np.zeros((nz, nx, lt), dtype=np.float32)
        excitation_abs = np.zeros((nz, nx), dtype=np.float64)
        excitation_time = np.zeros((nz, nx), dtype=np.int32)

        # source-side forward propagation
        p1 = np.zeros((nnz, nnx))
        p2 = np.zeros((nnz, nnx))
        t0 = time.time()
        for it in range(1, lt + 1):
            if it % 100 == 0:
                print(f'  fwd-mig it={it}, ishot={ishot}')
            p2[bu + sz - 1, bl + sx - 1] -= ricker_arr[it - 1]
            p3 = pspectral_step(p1, p2, k_2_k, a4, a5, a6)
            p1, p2 = p2, p3
            source_crop = p3[bu:bu + nz, bl:bl + nx]
            total_wavefield[:, :, it - 1] = source_crop

            source_abs = np.abs(source_crop)
            if it < 2*lt//3:
                stronger = source_abs > excitation_abs
                excitation_abs[stronger] = source_abs[stronger]
                excitation_time[stronger] = it - 1
            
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
        receiver_wavefield_file = os.path.join(
            result_path, f'receiver_wavefield_sx_{sx-1}_sz_{sz-1}.dat')
        receiver_wavefield = np.memmap(
            receiver_wavefield_file, dtype=np.float32, mode='w+',
            shape=(nz, nx, lt))
        t0 = time.time()
        for it in range(1, lt + 1):
            if it % 100 == 0:
                print(f'  bwd-mig it={it}, ishot={ishot}')
            p2[bu + rz - 1, rx_arr] -= obs_shot[lt - it, :]
            p3 = pspectral_step(p1, p2, k_2_k, a4, a5, a6)
            receiver_crop = p3[bu:bu + nz, bl:bl + nx]
            receiver_prev = p2[bu:bu + nz, bl:bl + nx]
            p1, p2 = p2, p3
            if output_wavefield_t_interval != 0 and it % output_wavefield_t_interval == 0:
                F.fwrite_file_1d(os.path.join(wavefield_path, f'it3-{it}.bin'),
                                 p3[bu:bu + nz, bl:bl + nx])
            source_it = lt - it
            source_p3 = total_wavefield[:, :, source_it].astype(np.float64)
            receiver_p3 = receiver_crop.astype(np.float64)
            receiver_wavefield[:, :, source_it] = receiver_crop.astype(np.float32)

            source_dt = source_time_derivative(total_wavefield, source_it, dt)
            receiver_dt = (receiver_p3 - receiver_prev) / dt
            weight = angle_weight_from_poynting(
                source_p3, receiver_p3, source_dt, receiver_dt,
                dx, dz, theta_max, angle_power, eps_poynting)

            cc_sample = source_p3 * receiver_p3
            shot_cc += cc_sample
            shot_angle_weighted += weight * cc_sample

            active_excitation = excitation_time == source_it
            with np.errstate(divide='ignore', invalid='ignore'):
                shot_excitation_amplitude[active_excitation] += (
                    receiver_p3[active_excitation] /
                    (excitation_abs[active_excitation] + eps_excitation))

            ds_dx, ds_dz = field_gradient(source_p3, dx, dz)
            dr_dx, dr_dz = field_gradient(receiver_p3, dx, dz)
            shot_inverse_bulk += source_dt * receiver_dt / bulk_modulus
            shot_inverse_density += (ds_dx * dr_dx + ds_dz * dr_dz) / density
        print(f'  shot {ishot} bwd-mig: {time.time()-t0:.1f}s')
        receiver_wavefield.flush()
        del receiver_wavefield

        source_energy = np.sum(total_wavefield.astype(np.float64) ** 2, axis=2)
        source_eps = eps_image * max(float(np.max(source_energy)), 1.0)
        shot_cc = attenuate_image_top(shot_cc)
        shot_angle_weighted = attenuate_image_top(shot_angle_weighted)
        
        shot_cc_normalized = attenuate_image_top(shot_cc / (source_energy + source_eps))
        
        shot_angle_weighted_normalized = attenuate_image_top(
            shot_angle_weighted / (source_energy + source_eps))
    
        shot_deconvolution = deconvolution_image(
            total_wavefield, receiver_wavefield_file, (nz, nx, lt),
            eps_scale=deconvolution_eps_scale, chunk_nz=deconvolution_chunk_nz)
        try:
            os.remove(receiver_wavefield_file)
        except OSError:
            pass
        shot_deconvolution = attenuate_image_top(shot_deconvolution)
        
        shot_excitation_amplitude = attenuate_image_top(shot_excitation_amplitude)
    
        shot_inverse_scattering = attenuate_image_top(shot_inverse_bulk + shot_inverse_density)

        F.fwrite_file_1d(os.path.join(
            result_path, f'cc_sx_{sx-1}_sz_{sz-1}.bin'), shot_cc)
        F.fwrite_file_1d(os.path.join(
            result_path, f'cc_normalized_sx_{sx-1}_sz_{sz-1}.bin'), shot_cc_normalized)
        F.fwrite_file_1d(os.path.join(
            result_path, f'angle_weighted_sx_{sx-1}_sz_{sz-1}.bin'), shot_angle_weighted)
        F.fwrite_file_1d(os.path.join(
            result_path, f'angle_weighted_normalized_sx_{sx-1}_sz_{sz-1}.bin'),
            shot_angle_weighted_normalized)
        F.fwrite_file_1d(os.path.join(
            result_path, f'deconvolution_sx_{sx-1}_sz_{sz-1}.bin'), shot_deconvolution)
        F.fwrite_file_1d(os.path.join(
            result_path, f'excitation_amplitude_sx_{sx-1}_sz_{sz-1}.bin'),
            shot_excitation_amplitude)
        F.fwrite_file_1d(os.path.join(
            result_path, f'inverse_scattering_sx_{sx-1}_sz_{sz-1}.bin'),
            shot_inverse_scattering)
        F.fwrite_file_1d(os.path.join(
            result_path, f'source_energy_sx_{sx-1}_sz_{sz-1}.bin'), source_energy)

        total_cc += shot_cc
        total_cc_normalized += shot_cc_normalized
        total_angle_weighted += shot_angle_weighted
        total_angle_weighted_normalized += shot_angle_weighted_normalized
        total_deconvolution += shot_deconvolution
        total_excitation_amplitude += shot_excitation_amplitude
        total_inverse_scattering += shot_inverse_scattering

    F.fwrite_file_1d(os.path.join(result_path, 'cc.bin'), total_cc)
    F.fwrite_file_1d(os.path.join(result_path, 'cc_normalized.bin'), total_cc_normalized)
    F.fwrite_file_1d(os.path.join(result_path, 'angle_weighted.bin'), total_angle_weighted)
    F.fwrite_file_1d(os.path.join(result_path, 'angle_weighted_normalized.bin'),
                     total_angle_weighted_normalized)
    F.fwrite_file_1d(os.path.join(result_path, 'deconvolution.bin'), total_deconvolution)
    F.fwrite_file_1d(os.path.join(result_path, 'excitation_amplitude.bin'),
                     total_excitation_amplitude)
    F.fwrite_file_1d(os.path.join(result_path, 'inverse_scattering.bin'),
                     total_inverse_scattering)
    print('=' * 60, f'\nDone.  Results in: {result_path}', sep='')

