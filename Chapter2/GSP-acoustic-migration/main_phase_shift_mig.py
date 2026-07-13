"""Inverse-Q filtered one-way (GSP) migration -- viscoacoustic.

Python port of ``test-m-400-300/test/main_gsp_Q_mig.m``.
by Wei Zhang 2021-04-08  (Python port 2026-06-22)

References
----------
1. 3D wavefield extrapolation with optimum split-step Fourier method
2. Accelerating 3D Fourier migration with graphics processing units
3. Comparison between the Fourier finite-difference method and the
   generalized-screen method.
4. Yanghua Wang, "Seismic inverse-Q filtering".

Pipeline
--------
1. Read / smooth the velocity (vp) and quality-factor (qp) models.
2. Forward-propagate the source wavelet (downward continuation).
3. Optionally build stabilised Q-compensation coefficients and a
   forward-compensated source field (``bool_compensate != 0``).
4. Back-propagate the recorded data (downward continuation, time-reversed).
5. Apply cross-correlation / source-normalised / deconvolution imaging
   conditions and write the migration images.

Fidelity notes
--------------
* numpy ``fft``/``ifft`` share MATLAB's normalisation, so spectra match.
* Loop / index ranges follow the MATLAB code; storage indices are 0-based.
* The stabilised-attenuation cube and the Tukey filter are only built when a
  compensation/filter path actually consumes them.  In the MATLAB source they
  are always allocated, but for ``bool_compensate == 0`` (the default) they are
  dead -- skipping them keeps the run from allocating several unused GB while
  producing identical output.
* MATLAB ``fwrite``/``fread`` column-major float32 layout is preserved.
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gsp_func import (
    expand_vel_boundary,
    form_attenuation,
    form_back_and_per_vel,
    fread_file_1d,
    fwrite_file_1d,
    kx_kz_arr_func,
    ricker_func,
)
from qmig_func import (
    attenuation_up,
    cuda_make_filter_tukey_1d_x_new,
    fspecial_gaussian,
    imfilter,
)

# ==========================================================================
# Configuration (mirrors the head of main_gsp_Q_mig.m)
# ==========================================================================
vel_file = '../../../Data/Chapter2-data/m-400-300'
read_velocity_file = 1

qp_file = '../../../Data/Chapter2-data/m-400-300'
read_qp_file = 0
vp_ratio_qp = 3.516

seismic_recording_file = ('../prestack-data/data-mig1/shotgather1/'
                          'obs_shot_z_sx_200_sz_0')
read_seismic_recording_file_file = 1
bool_compensate = 0
bool_compensate_filter = 0
# 1: filter amplitude + dispersion item; 2: filter amplitude item

normalized_scale = 0.0000001   # source-normalised imaging condition
cut_nz1_set_zero = 30
cut_nz2_set_zero = 40          # z2 - z1 attenuation
set_zero_mark = 2
migration_sign = -1

smooth_time_vp = 2             # wavelength: 2 * windows
smooth_time_qp = 2
Gaussian_standard_deviation_vp = 10
Gaussian_standard_deviation_qp = 10

# --------------------------------------------------------------------------
output_wavefield_t_interval = 0
output_wavefield_w_interval = 0

mini_or_average = 1            # 0: average, 1: mini

qmig = 30.0
qref = 30.0
vmig = 2500.0
vref = 2500.0
gsp_num = 0
optimized = 0
phase_shift = 1              # pure phase shift: use 1-D reference velocity only
method_tag = 'phase_shift'

if optimized == 0:
    an1 = [-1.0 / 2, -1.0 / 8.0, -1.0 / 16.0, -5.0 / 128.0]   # Taylor coeff
    wavefiled_path = './wavefieldq-gsp-%s-%d-%d/' % (method_tag, gsp_num, bool_compensate)
else:
    an1 = [-0.3710, -0.1413, -0.2311]                          # optimized coeff
    wavefiled_path = './wavefieldq-osp-%s-%d-%d/' % (method_tag, gsp_num, bool_compensate)

os.makedirs(wavefiled_path, exist_ok=True)
result_path = './result-%s/' % method_tag
os.makedirs(result_path, exist_ok=True)

# --------------------------------------------------------------------------
nx = 400
nz = 300
dx = 10
dz = 10
sx = 201
sz = 1
lt = 5000
dt = 1
dt = dt * 0.001
df = 1.0 / (lt * dt)
freq = 20
wh = 2.0 * np.pi * 20
cutoff_fre = 3.0 * freq
taper_ratio = 0.5
filter_velocity = 4000

dw = 2.0 * np.pi * df
nw = int(np.floor(freq * 3.0 / df))   # 3.0 - 3.5
bu, bd, bl, br = 0, 0, 312, 312
nnx = nx + bl + br
nnz = nz + bu + bd

need_stable = (bool_compensate != 0) or (bool_compensate_filter != 0)

# --------------------------------------------------------------------------
# Frequency-domain wavefield cubes (nnz, nnx, nw).
p1_f = np.zeros((nnz, nnx, nw), dtype=np.complex128)
p1_b = np.zeros((nnz, nnx, nw), dtype=np.complex128)
p1_f_comp = np.zeros((nnz, nnx, nw), dtype=np.complex128) if bool_compensate != 0 else None
p_tmp = np.zeros((nnz, nnx), dtype=np.complex128)

# --------------------------------------------------------------------------
# Source wavelet
wave_length = int(np.floor(1.0 / freq / dt * 2 * 1.5))
ricker_arr = ricker_func(freq, dt, wave_length, lt)
plt.figure(99); plt.plot(ricker_arr); plt.title('Ricker in the time-domain')
plt.savefig(os.path.join(wavefiled_path, 'ricker_time.png')); plt.close(99)

ricker_ifft = np.fft.ifft(ricker_arr) * 1000.0
ricker_fft = np.fft.fft(ricker_arr) * 1000.0

# ==========================================================================
# Smoothing length from the (raw) average velocity
# ==========================================================================
vel_raw = fread_file_1d(vel_file, nx, nz)            # (nz, nx)
velocity_average = vel_raw.sum() / (nx * nz)
landa = int(np.floor(velocity_average / 2.0 / freq / dx))
length_vp = int(np.floor(landa * smooth_time_vp))
length_qp = int(np.floor(landa * smooth_time_qp))
print('velocity_average =', velocity_average, 'landa =', landa,
      'length_vp =', length_vp, 'length_qp =', length_qp)

# ==========================================================================
# Read / build the migration velocity model
# ==========================================================================
ref_vel = None
mig_vel = None
if read_velocity_file != 0 or vref != 0:
    if read_velocity_file != 0:
        vel_tmp = fread_file_1d(vel_file, nx, nz)
        plt.figure(100); plt.imshow(vel_tmp, aspect='auto'); plt.title('Velocity without boundary')
        plt.colorbar(); plt.savefig(os.path.join(wavefiled_path, 'vel_no_boundary.png')); plt.close(100)
        fwrite_file_1d(os.path.join(result_path, 'true_vp_cut.bin'), vel_tmp)
    else:
        vel_tmp = np.zeros((nz, nx))

    if length_vp > 0:
        g_s_filter_vp = fspecial_gaussian(length_vp, Gaussian_standard_deviation_vp)
        fwrite_file_1d(os.path.join(result_path, 'g_s_filter_vp.bin'), g_s_filter_vp)
        true_vel = expand_vel_boundary(vel_tmp, nx, nz, 100, 100, bl, br)
        vel_tmp = imfilter(true_vel, g_s_filter_vp)
        # crop back the interior; the 100-cell pad removes smoothing edge effects
        vel_tmp = vel_tmp[100:100 + nz, bl:bl + nx]

    if read_velocity_file == 0 and vref != 0:
        vel_tmp[:, :] = 1.0 * vref

    mig_vel = expand_vel_boundary(vel_tmp, nx, nz, bu, bd, bl, br)
    fwrite_file_1d(os.path.join(result_path, 'vp_cut.bin'), vel_tmp)
    fwrite_file_1d(os.path.join(result_path, 'vp.bin'), mig_vel)

    ref_vel, per_vel = form_back_and_per_vel(mig_vel, mini_or_average)  # 0:avg 1:min
    fwrite_file_1d(os.path.join(result_path, 'ref_vel.bin'), ref_vel)
    fwrite_file_1d(os.path.join(result_path, 'per_vel.bin'), per_vel)

    if phase_shift != 0:
        mig_vel = 1.0 * ref_vel[:, :]

# ==========================================================================
# Read / build the migration Q (qp) model
# ==========================================================================
ref_qp = None
mig_qp = None
if read_qp_file != 0 or vp_ratio_qp != 0 or qref != 0:
    if read_qp_file != 0:
        qp_tmp = fread_file_1d(qp_file, nx, nz)
    else:
        qp_tmp = np.zeros((nz, nx))

    if read_qp_file == 0 and vp_ratio_qp != 0:
        if read_velocity_file != 0:
            vel_tmp_q = fread_file_1d(vel_file, nx, nz)   # raw velocity for Q
        else:
            vel_tmp_q = vel_tmp
        qp_tmp = vp_ratio_qp * vel_tmp_q ** 2.2 / 1000.0 / 1000.0

    fwrite_file_1d(os.path.join(result_path, 'true_qp_cut.bin'), qp_tmp)

    if length_qp > 0:
        g_s_filter_qp = fspecial_gaussian(length_qp, Gaussian_standard_deviation_qp)
        fwrite_file_1d(os.path.join(result_path, 'g_s_filter_qp.bin'), g_s_filter_qp)
        true_qp = expand_vel_boundary(qp_tmp, nx, nz, 100, 100, bl, br)
        qp_tmp = imfilter(true_qp, g_s_filter_qp)
        qp_tmp = qp_tmp[100:100 + nz, bl:bl + nx]

    if read_qp_file == 0 and vp_ratio_qp == 0 and qref != 0:
        qp_tmp[:, :] = 1.0 * qref

    fwrite_file_1d(os.path.join(result_path, 'qp_cut.bin'), qp_tmp)
    mig_qp = expand_vel_boundary(qp_tmp, nx, nz, bu, bd, bl, br)
    fwrite_file_1d(os.path.join(result_path, 'qp.bin'), mig_qp)

    ref_qp, per_qp = form_back_and_per_vel(mig_qp, mini_or_average)
    fwrite_file_1d(os.path.join(result_path, 'ref_qp.bin'), ref_qp)
    fwrite_file_1d(os.path.join(result_path, 'per_qp.bin'), per_qp)

    if phase_shift != 0:
        mig_qp = 1.0 * ref_qp[:, :]

# ==========================================================================
# Boundary attenuation taper (1: sin, 2: sin^2)
# ==========================================================================
att_arr = form_attenuation(nx, nz, bu, bd, bl, br, 2)

# Wavenumber axis
kx_arr, kz_arr = kx_kz_arr_func(nnx, nnz, dx, dz)
kx_arr = kx_arr[0, :]

# ==========================================================================
# Read the recorded seismic data and transform to the frequency domain
# ==========================================================================
if read_seismic_recording_file_file != 0:
    s_recording = fread_file_1d(seismic_recording_file, nx, lt)   # (lt, nx)
else:
    s_recording = np.zeros((lt, nx))
s_recording_ifft = np.fft.ifft(s_recording, n=lt, axis=0)
s_recording_fft = np.fft.fft(s_recording, n=lt, axis=0)

# ==========================================================================
# Forward extrapolation (downward continuation of the source)
# ==========================================================================
time1 = time2 = time3 = 0.0
if bool_compensate == 0:
    print('One way extrapolation Forward is beginning')
    t0 = time.time()
    for iw in range(1, nw + 1):
        p_tmp = np.zeros((nnz, nnx), dtype=np.complex128)
        gsp_p = np.zeros((nnz, nnx), dtype=np.complex128)
        w = iw * dw
        t_sx = sx + bl
        t_sz = sz + bu

        p_tmp[0, t_sx - 1] = ricker_ifft[iw - 1]

        for iz in range(nnz - 1):
            vref_iz = ref_vel[iz, 0]
            vmig_iz = mig_vel[iz, :]
            qref_iz = ref_qp[iz, 0]
            qmig_iz = mig_qp[iz, :]

            gamaref = np.arctan(1.0 / qref_iz) / np.pi
            gamamig = np.arctan(1.0 / qmig_iz) / np.pi

            # bool_compensate == 0 branch: pure acoustic slowness
            sref = 1.0 / vref_iz
            smig = 1.0 / vmig_iz
            kz0_2 = w * w * sref * sref - kx_arr ** 2
            sq = np.sqrt(kz0_2.astype(np.complex128))
            kz0 = 1.0 * np.real(sq) + 1j * np.imag(sq)

            # step 1: GSP correction
            p_x2 = p_tmp[iz, :]
            p_k2 = np.fft.fft(p_x2)

            if gsp_num != 0:
                scale_gsp1 = sref ** 2 - smig ** 2
                for ig in range(1, gsp_num + 1):
                    scale_gsp2 = an1[ig - 1] * (scale_gsp1 ** ig)
                    p_scale = 1.0 * p_x2 * scale_gsp2
                    p_scale_k = np.fft.fft(p_scale)
                    scale_gsp3 = w ** (2 * ig - 1) / (kz0 ** (2 * ig - 1))
                    scale_gsp4 = scale_gsp3 - (1.0 / sref) ** (2 * ig - 1)
                    p_scale_k = (1j * dz * w) * scale_gsp4 * p_scale_k / p_k2
                    gsp_p[iz, :] = gsp_p[iz, :] + p_scale_k
                pppp = np.real(gsp_p[iz, :])
                qqqq = np.imag(gsp_p[iz, :])
                stable1 = (1.0 + pppp / (1 + 1j * qqqq))
                stable_dem = 1.0 * np.exp(1j * qqqq) * stable1 / np.abs(stable1)
                p_k2 = p_k2 * stable_dem

            # step 2: phase shift + split step
            scale1 = np.exp(1j * kz0 * dz)
            p_k1 = p_k2 * scale1
            p_x1 = np.fft.ifft(p_k1)
            scale2 = np.exp(1j * (w * smig - w * sref) * dz)
            p_x2 = p_x1 * scale2
            p_tmp[iz + 1, :] = p_x2 * att_arr[iz, :]

        p1_f[:, :, iw - 1] = p_tmp
    print('One way extrapolation Forward is end')

    # optional frequency-slice output
    if output_wavefield_w_interval != 0:
        for iw in range(1, nw + 1):
            if iw % output_wavefield_w_interval == 0:
                tmp = p1_f[:, :, iw - 1]
                fwrite_file_1d(os.path.join(wavefiled_path, 'iw1-r-%d.bin' % iw), np.real(tmp[:, bl:bl + nx]))
                fwrite_file_1d(os.path.join(wavefiled_path, 'iw1-m-%d.bin' % iw), np.imag(tmp[:, bl:bl + nx]))

    if output_wavefield_t_interval != 0:
        t_p1_f = np.fft.fft(p1_f, n=lt, axis=2)
        for it in range(1, lt + 1):
            if it % output_wavefield_t_interval == 0:
                tmp = t_p1_f[:, :, it - 1]
                fwrite_file_1d(os.path.join(wavefiled_path, 'it1-r-%d.bin' % it), np.real(tmp[:, bl:bl + nx]))
                fwrite_file_1d(os.path.join(wavefiled_path, 'it1-m-%d.bin' % it), np.imag(tmp[:, bl:bl + nx]))
        del t_p1_f
    time1 = time.time() - t0
    print('forward time1 = %.3f s' % time1)

# ==========================================================================
# Stabilised attenuation coefficients for Q compensation
# (only built when a compensation / filter path consumes them)
# ==========================================================================
ref_stable_a = mig_stable_a = ref_stable_a0 = mig_stable_a0 = None
if need_stable:
    Glim = 2  # dB
    sigma = np.sqrt(np.exp(-(0.23 * Glim + 1.63)))
    sigma2 = 0.1

    ref_stable_a = np.zeros((nnz, nnx, nw), dtype=np.complex128)
    mig_stable_a = np.zeros((nnz, nnx, nw), dtype=np.complex128)
    ref_stable_a0 = np.zeros((nnz, nnx, nw), dtype=np.complex128)
    mig_stable_a0 = np.zeros((nnz, nnx, nw), dtype=np.complex128)

    for iw in range(1, nw + 1):
        w = iw * dw
        ref_Wn = None
        mig_Wn = None
        ref_an1 = None
        mig_an1 = None
        for iz in range(nnz):
            if read_velocity_file != 0:
                vref_iz = ref_vel[iz, 0]
                vmig_iz = mig_vel[iz, :]
                qref_iz = ref_qp[iz, 0]
                qmig_iz = mig_qp[iz, :]

            ref_a1 = w / vref_iz / 2.0 / qref_iz
            mig_a1 = w / vmig_iz / 2.0 / qmig_iz

            if iz == 0:
                ref_Wn = np.exp(-1.0 * ref_a1 * dz)
                mig_Wn = np.exp(-1.0 * mig_a1 * dz)
            else:
                ref_Wn = ref_Wn * np.exp(-1.0 * ref_a1 * dz)
                mig_Wn = mig_Wn * np.exp(-1.0 * mig_a1 * dz)

            ref_Wn_in = ref_Wn / (ref_Wn * ref_Wn + sigma2)
            mig_Wn_in = mig_Wn / (mig_Wn * mig_Wn + sigma2)

            if iz == 0:
                ref_an1 = ref_a1
                ref_stable_a[0, :, iw - 1] = ref_a1
                mig_an1 = mig_a1
                mig_stable_a[0, :, iw - 1] = mig_a1
            else:
                ref_an2 = np.log(ref_Wn_in) / dz - ref_an1
                ref_an1 = ref_an1 + ref_an2
                ref_stable_a[iz, :, iw - 1] = ref_an2
                mig_an2 = np.log(mig_Wn_in) / dz - mig_an1
                mig_an1 = mig_an1 + mig_an2
                mig_stable_a[iz, :, iw - 1] = mig_an2

            ref_stable_a[iz, :, iw - 1] = ref_stable_a[iz, :, iw - 1] / w
            mig_stable_a[iz, :, iw - 1] = mig_stable_a[iz, :, iw - 1] / w

# ==========================================================================
# Tukey low-pass filter (only used by the amplitude/dispersion filter path)
# ==========================================================================
tukey_d = None
if bool_compensate_filter != 0:
    tukey_d = np.zeros((nw, nnx))
    cut_off_k = 1.0 * 2.0 * np.pi * cutoff_fre / filter_velocity
    tukey_row = cuda_make_filter_tukey_1d_x_new(dx, nnx, cut_off_k, taper_ratio)
    for iw in range(nw):
        tukey_d[iw, :] = tukey_row

# ==========================================================================
# Forward-compensated extrapolation (bool_compensate != 0)
# ==========================================================================
if bool_compensate != 0:
    print('Forward compensate extrapolation is beginning')
    t0 = time.time()
    for iw in range(1, nw + 1):
        p_tmp = np.zeros((nnz, nnx), dtype=np.complex128)
        gsp_p = np.zeros((nnz, nnx), dtype=np.complex128)
        w = iw * dw
        t_sx = sx + bl

        p_tmp[0, t_sx - 1] = ricker_ifft[iw - 1]

        for iz in range(nz - 1):
            vref_iz = ref_vel[iz, 0]
            vmig_iz = mig_vel[iz, :]
            qref_iz = ref_qp[iz, 0]
            qmig_iz = mig_qp[iz, :]

            gamaref = np.arctan(1.0 / qref_iz) / np.pi
            gamamig = np.arctan(1.0 / qmig_iz) / np.pi

            ref_stable_a0[iz, :, iw - 1] = 1 / 2.0 / qref_iz / vref_iz * (w / wh) ** (-1.0 * gamaref)
            mig_stable_a0[iz, :, iw - 1] = 1 / 2.0 / qmig_iz / vmig_iz * (w / wh) ** (-1.0 * gamamig)

            if bool_compensate_filter != 0:
                sref = (1.0 / vref_iz) * (1 - gamaref * np.log(w / wh)) + 1j * ref_stable_a0[iz, :, iw - 1]
                smig = (1.0 / vmig_iz) * (1 - gamamig * np.log(w / wh)) + 1j * mig_stable_a0[iz, :, iw - 1]
            else:
                sref = (1.0 / vref_iz) * (1 - gamaref * np.log(w / wh)) + 1j * ref_stable_a[iz, :, iw - 1]
                smig = (1.0 / vmig_iz) * (1 - gamamig * np.log(w / wh)) + 1j * mig_stable_a[iz, :, iw - 1]

            kz0_2 = w * w * sref * sref - kx_arr ** 2
            kzeav_2 = w * w / vref_iz / vref_iz - kx_arr ** 2
            # forward compensated: reverse imag for compensation
            kz0 = (1.0 * np.real(np.sqrt(kz0_2.astype(np.complex128)))
                   + (-1) * 1j * np.imag(np.sqrt(kz0_2.astype(np.complex128)))
                   + (+2) * 1j * np.imag(np.sqrt(kzeav_2.astype(np.complex128))))

            p_x2 = p_tmp[iz, :]
            p_k2 = np.fft.fft(p_x2)

            if gsp_num != 0:
                scale_gsp1 = sref ** 2 - smig ** 2
                for ig in range(1, gsp_num + 1):
                    scale_gsp2 = an1[ig - 1] * (scale_gsp1 ** ig)
                    p_scale = 1.0 * p_x2 * scale_gsp2
                    p_scale_k = np.fft.fft(p_scale)
                    scale_gsp3 = w ** (2 * ig - 1) / (kz0 ** (2 * ig - 1))
                    scale_gsp4 = scale_gsp3 - (1.0 / sref) ** (2 * ig - 1)
                    p_scale_k = (1j * dz * w) * scale_gsp4 * p_scale_k / p_k2
                    gsp_p[iz, :] = gsp_p[iz, :] + p_scale_k
                pppp = np.real(gsp_p[iz, :])
                qqqq = np.imag(gsp_p[iz, :])
                stable1 = (1.0 + pppp / (1 + 1j * qqqq))
                stable_dem = 1.0 * np.exp(1j * qqqq) * stable1 / np.abs(stable1)
                p_k2 = p_k2 * stable_dem

            scale1 = np.exp(1j * kz0 * dz)
            scale1_att = np.real(scale1)
            scale1_dis = 1j * np.imag(scale1)
            p_k1_att = p_k2 * scale1_att
            p_k1_dis = p_k2 * scale1_dis
            p_k1 = p_k1_dis + p_k1_att
            p_x1 = np.fft.ifft(p_k1)

            kk = (w * smig - w * sref) * dz
            scale2 = np.exp(1j * (np.real(kk) - 1j * np.imag(kk)))
            p_x2 = p_x1 * scale2

            if bool_compensate_filter == 0:
                p_tmp[iz + 1, :] = p_x2 * att_arr[iz, :]
            elif bool_compensate_filter == 1:
                p_k2 = np.fft.fft(p_x2)
                filtered_k = tukey_d[iw - 1, :] * p_k2
                filtered_x = np.fft.ifft(filtered_k)
                p_tmp[iz + 1, :] = filtered_x * att_arr[iz, :]

        p1_f_comp[:, :, iw - 1] = p_tmp

    if output_wavefield_w_interval != 0:
        for iw in range(1, nw + 1):
            if iw % output_wavefield_w_interval == 0:
                tmp = p1_f_comp[:, :, iw - 1]
                fwrite_file_1d(os.path.join(wavefiled_path, 'iw2-r-%d.bin' % iw), np.real(tmp[:, bl:bl + nx]))
                fwrite_file_1d(os.path.join(wavefiled_path, 'iw2-m-%d.bin' % iw), np.imag(tmp[:, bl:bl + nx]))
    if output_wavefield_t_interval != 0:
        t_p1_f_comp = np.fft.fft(p1_f_comp, n=lt, axis=2)
        for it in range(1, lt + 1):
            if it % output_wavefield_t_interval == 0:
                tmp = t_p1_f_comp[:, :, it - 1]
                fwrite_file_1d(os.path.join(wavefiled_path, 'it2-r-%d.bin' % it), np.real(tmp[:, bl:bl + nx]))
                fwrite_file_1d(os.path.join(wavefiled_path, 'it2-m-%d.bin' % it), np.imag(tmp[:, bl:bl + nx]))
        del t_p1_f_comp
    time2 = time.time() - t0
    print('forward compensate time2 = %.3f s' % time2)

# ==========================================================================
# Backward extrapolation (downward continuation of the recorded data)
# ==========================================================================
print('One way extrapolation is backward')
t0 = time.time()
for iw in range(1, nw + 1):
    p_tmp = np.zeros((nnz, nnx), dtype=np.complex128)
    gsp_p = np.zeros((nnz, nnx), dtype=np.complex128)
    w = iw * dw
    t_sx = sx + bl

    # inject the recorded data along the surface
    p_tmp[0, bl:bl + nx] = s_recording_ifft[iw - 1, :]

    for iz in range(nz - 1):
        vref_iz = ref_vel[iz, 0]
        vmig_iz = mig_vel[iz, :]
        qref_iz = ref_qp[iz, 0]
        qmig_iz = mig_qp[iz, :]

        gamaref = np.arctan(1.0 / qref_iz) / np.pi
        gamamig = np.arctan(1.0 / qmig_iz) / np.pi

        if need_stable:
            ref_stable_a0[iz, :, iw - 1] = 1 / 2.0 / qref_iz / vref_iz * (w / wh) ** (-1.0 * gamaref)
            mig_stable_a0[iz, :, iw - 1] = 1 / 2.0 / qmig_iz / vmig_iz * (w / wh) ** (-1.0 * gamamig)
            if bool_compensate_filter != 0:
                sref = (1.0 / vref_iz) * (1 - gamaref * np.log(w / wh)) + 1j * ref_stable_a0[iz, :, iw - 1]
                smig = (1.0 / vmig_iz) * (1 - gamamig * np.log(w / wh)) + 1j * mig_stable_a0[iz, :, iw - 1]
            else:
                sref = (1.0 / vref_iz) * (1 - gamaref * np.log(w / wh)) + 1j * ref_stable_a[iz, :, iw - 1]
                smig = (1.0 / vmig_iz) * (1 - gamamig * np.log(w / wh)) + 1j * mig_stable_a[iz, :, iw - 1]

            kz0_2 = w * w * sref * sref - kx_arr ** 2
            kzeav_2 = w * w / vref_iz / vref_iz - kx_arr ** 2
            kz0 = (1.0 * np.real(np.sqrt(kz0_2.astype(np.complex128)))
                   + (-1) * 1j * np.imag(np.sqrt(kz0_2.astype(np.complex128)))
                   + (+2) * 1j * np.imag(np.sqrt(kzeav_2.astype(np.complex128))))

        if bool_compensate == 0:
            sref = 1.0 / vref_iz
            smig = 1.0 / vmig_iz
            kz0_2 = w * w * sref * sref - kx_arr ** 2
            sq = np.sqrt(kz0_2.astype(np.complex128))
            kz0 = 1.0 * np.real(sq) + 1j * np.imag(sq)

        p_x2 = p_tmp[iz, :]
        p_k2 = np.fft.fft(p_x2)

        if gsp_num != 0:
            scale_gsp1 = sref ** 2 - smig ** 2
            for ig in range(1, gsp_num + 1):
                scale_gsp2 = an1[ig - 1] * (scale_gsp1 ** ig)
                p_scale = 1.0 * p_x2 * scale_gsp2
                p_scale_k = np.fft.fft(p_scale)
                scale_gsp3 = w ** (2 * ig - 1) / (kz0 ** (2 * ig - 1))
                scale_gsp4 = scale_gsp3 - (1.0 / sref) ** (2 * ig - 1)
                p_scale_k = (1j * dz * w) * scale_gsp4 * p_scale_k / p_k2
                gsp_p[iz, :] = gsp_p[iz, :] + p_scale_k
            pppp = np.real(gsp_p[iz, :])
            qqqq = np.imag(gsp_p[iz, :])
            stable1 = (1.0 + pppp / (1 + 1j * qqqq))
            stable_dem = 1.0 * np.exp(1j * qqqq) * stable1 / np.abs(stable1)
            # reverse real for migration
            stable_dem = np.real(stable_dem) - 1j * np.imag(stable_dem)
            p_k2 = p_k2 * stable_dem

        # reverse real for migration
        scale1 = np.exp(1j * (-1.0 * np.real(kz0) + 1j * np.imag(kz0)) * dz)
        scale1_att = np.real(scale1)
        scale1_dis = 1j * np.imag(scale1)
        p_k1_att = p_k2 * scale1_att
        p_k1_dis = p_k2 * scale1_dis
        p_k1 = p_k1_dis + p_k1_att
        p_x1 = np.fft.ifft(p_k1)

        if bool_compensate_filter == 0:
            kk = (w * smig - w * sref) * dz
            scale2 = np.exp(1j * (-1.0 * np.real(kk) + 1j * np.imag(kk)))
            p_x2 = p_x1 * scale2
            p_tmp[iz + 1, :] = p_x2 * att_arr[iz, :]
        elif bool_compensate_filter == 1:
            kk = (w * smig - w * sref) * dz
            scale2 = np.exp(1j * (-1.0 * np.real(kk) - 1j * np.imag(kk)))
            p_x2 = p_x1 * scale2
            p_k2 = np.fft.fft(p_x2)
            filtered_k = tukey_d[iw - 1, :] * p_k2
            filtered_x = np.fft.ifft(filtered_k)
            p_tmp[iz + 1, :] = filtered_x * att_arr[iz, :]

    p1_b[:, :, iw - 1] = p_tmp
print('One way extrapolation backward is end')

if output_wavefield_w_interval != 0:
    for iw in range(1, nw + 1):
        if iw % output_wavefield_w_interval == 0:
            tmp = p1_b[:, :, iw - 1]
            fwrite_file_1d(os.path.join(wavefiled_path, 'iw3-r-%d.bin' % iw), np.real(tmp[:, bl:bl + nx]))
            fwrite_file_1d(os.path.join(wavefiled_path, 'iw3-m-%d.bin' % iw), np.imag(tmp[:, bl:bl + nx]))
if output_wavefield_t_interval != 0:
    t_p1_b = np.fft.fft(p1_b, n=lt, axis=2)
    for it in range(1, lt + 1):
        if it % output_wavefield_t_interval == 0:
            tmp = t_p1_b[:, :, it - 1]
            fwrite_file_1d(os.path.join(wavefiled_path, 'it3-r-%d.bin' % it), np.real(tmp[:, bl:bl + nx]))
            fwrite_file_1d(os.path.join(wavefiled_path, 'it3-m-%d.bin' % it), np.imag(tmp[:, bl:bl + nx]))
    del t_p1_b
time3 = time.time() - t0
print('backward time3 = %.3f s' % time3)

# ==========================================================================
# Imaging conditions
# ==========================================================================
fwd = p1_f if bool_compensate == 0 else p1_f_comp

with np.errstate(divide='ignore', invalid='ignore'):
    # 1: cross-correlation imaging condition
    mig_image_3D1 = migration_sign * np.conj(fwd[:, bl:bl + nx, :]) * p1_b[:, bl:bl + nx, :]
    mig_image1 = np.sum(mig_image_3D1, axis=2)
    output = attenuation_up(np.real(mig_image1), cut_nz1_set_zero, cut_nz2_set_zero, set_zero_mark)
    fwrite_file_1d(os.path.join(result_path, 'mig-result1.bin'), output)

    # 2: source-normalised cross-correlation imaging condition
    mig_image_demon_3D1 = np.conj(fwd[:, bl:bl + nx, :]) * fwd[:, bl:bl + nx, :]
    mig_image_demon1 = np.sum(mig_image_demon_3D1, axis=2)
    mig_image_demon1 = mig_image_demon1 + normalized_scale * np.max(mig_image_demon1)
    fwrite_file_1d(os.path.join(result_path, 'mig-image-demon1.bin'), np.real(mig_image_demon1))

    final_image1 = mig_image1 / mig_image_demon1
    fwrite_file_1d(os.path.join(result_path, 'mig-result2.bin'), np.real(final_image1))

    # 3: deconvolution (convolution) imaging condition
    mig_image_3D2 = np.conj(fwd[:, bl:bl + nx, :]) / p1_b[:, bl:bl + nx, :]
    mig_image2 = np.sum(mig_image_3D2, axis=2)
    output = attenuation_up(np.real(mig_image2), cut_nz1_set_zero, cut_nz2_set_zero, set_zero_mark)
    fwrite_file_1d(os.path.join(result_path, 'mig-result3.bin'), output)



# A quick figure of the primary image
mig_show = attenuation_up(np.real(mig_image1), cut_nz1_set_zero, cut_nz2_set_zero, set_zero_mark)
clip = np.percentile(np.abs(mig_show), 99)          # symmetric clip about zero
nz_show, nx_show = mig_show.shape
extent = [0, nx_show * dx / 1000.0, nz_show * dz / 1000.0, 0]  # x: distance (km), z: depth (km), top-down

fig, ax = plt.subplots(1, 1, figsize=(6, 4), num=1)
im = ax.imshow(mig_show, aspect='auto', cmap='gray',
               vmin=-clip, vmax=clip, extent=extent)
ax.xaxis.set_ticks_position('top')                  # x axis on top
ax.xaxis.set_label_position('top')
ax.set_xlabel('Distance (km)')
ax.set_ylabel('Depth (km)')
# ax.set_title('Migration image (cross-correlation)', pad=24)
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(result_path, 'mig-result1.png'), dpi=150)
plt.close(1)

print('forward  time1 = %.3f' % time1)
print('forward  time2 = %.3f' % time2)
print('backward time3 = %.3f' % time3)
print('Done. Results in %s, wavefields in %s' % (result_path, wavefiled_path))
