#!/usr/bin/env python3
"""Python translation of Matlab/test11/main_4.m.

The script builds Gabor/dual-window matrices and the beamlet propagator used in
the Rushan Wu (2008) style beamlet extrapolation experiment.
"""

from __future__ import annotations

import argparse
import code
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class GaborState:
    delta_m: int
    delta_n: int
    L: int
    M: int
    N: int
    MN: int
    over_sample_rate: float
    h_arr: np.ndarray
    r_opt_arr: np.ndarray
    R_matrix: np.ndarray
    H_matrix: np.ndarray
    H_matrix_3d: np.ndarray
    R_matrix_ifft: np.ndarray
    H_matrix_fft: np.ndarray
    unit_i: np.ndarray


@dataclass
class PropagationConfig:
    nx: int = 512
    nz: int = 256
    sx: int = 256
    sz: int = 1
    bu: int = 0
    bd: int = 0
    bl: int = 64
    br: int = 64
    dx: float = 10.0
    dz: float = 10.0
    dt: float = 0.001
    lt: int = 1500
    freq: float = 10.0
    wavefield_interval: int = 200
    split_correct: bool = True
    v_ref: float = 1500.0


def mkdir_if_writable(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass


def qianshie_gaussian_windows_func(length: int, sigma: float) -> np.ndarray:
    i = np.arange(length, dtype=float)
    scale = (np.pi * sigma * sigma) ** (-0.25)
    exp_num = (i - 0.5 * (length - 1)) ** 2 / (2.0 * sigma * sigma)
    return scale * np.exp(-exp_num)


def constrcut_H_matrix_for_compute_dual_window(
    m_count: int,
    n_count: int,
    delta_m: int,
    delta_n: int,
    length: int,
    h_arr: np.ndarray,
) -> np.ndarray:
    del m_count
    h_matrix = np.zeros((delta_m * delta_n, length), dtype=np.complex128)
    for n in range(delta_m):
        for m in range(delta_n):
            for k in range(length):
                total_id = k + m * n_count
                h_val = h_arr[total_id % length]
                w_val = np.exp(-2.0j * np.pi * n * k / delta_m)
                h_matrix[m * delta_m + n, k] = h_val * w_val
    return h_matrix


def test_signal_func(length: int, dt: float, freq: float, mark: int) -> np.ndarray:
    t_arr = np.linspace(0, length - 1, length)
    output = np.zeros(length, dtype=float)
    if mark == 1:
        output[length // 2 - 1] = 1.0
    elif mark == 2:
        output = np.sin(2.0 * freq * np.pi * t_arr * dt)
    elif mark == 3:
        output = np.sin(2.0 * np.pi * freq * (t_arr * dt) ** 2)
    elif mark == 4:
        output = np.sin(2.0 * np.pi * freq * (t_arr * dt) ** 3)
    elif mark == 5:
        t_arr = (t_arr - length / 2 + 1) * dt
        indx = np.pi * np.pi * freq * freq * t_arr * t_arr
        output = (1.0 - 2.0 * indx) * np.exp(-indx)
    elif mark == 6:
        output = np.random.randn(length)
        output = output / np.max(np.abs(output))
    else:
        raise ValueError(f"Unsupported signal mark: {mark}")
    return output


def ricker_func(freq: float, dt: float, wave_length: int, nt: int) -> np.ndarray:
    if dt > 0.1:
        dt *= 0.001
    it = np.arange(1, nt + 1, dtype=float)
    t_r = (it - wave_length / 2.0) * dt
    tmp = (np.pi * freq * t_r) ** 2
    return (1.0 - 2.0 * tmp) * np.exp(-tmp)


def kx_kz_arr_func(nx: int, nz: int, dx: float, dz: float) -> tuple[np.ndarray, np.ndarray]:
    dkx = 2.0 * np.pi / (nx * dx)
    dkz = 2.0 * np.pi / (nz * dz)
    ix = np.arange(1, nx + 1)
    iz = np.arange(1, nz + 1)
    kx_1d = np.where(ix <= nx / 2, (ix - 1) * dkx, (ix - nx) * dkx)
    kz_1d = np.where(iz <= nz / 2, (iz - 1) * dkz, (iz - nz) * dkz)
    return np.tile(kx_1d, (nz, 1)), np.tile(kz_1d[:, None], (1, nx))


def constrcut_attenuation_boundary_lr(nx: int, boundary: int) -> np.ndarray:
    att = np.zeros(nx, dtype=float)
    for m in range(1, nx + 1):
        if m < boundary:
            att[m - 1] = np.sin(m / boundary * (np.pi / 2.0))
        if boundary <= m < nx - boundary:
            att[m - 1] = 1.0
        if m >= nx - boundary:
            att[m - 1] = np.sin((nx - m) / boundary * (np.pi / 2.0))
    return att


def cal_GD_R_time(
    m_count: int,
    n_count: int,
    delta_m: int,
    delta_n: int,
    signal_length: int,
    r_opt_arr: np.ndarray,
) -> np.ndarray:
    mn_count = m_count * n_count
    r_matrix = np.zeros((mn_count, signal_length), dtype=np.complex128)
    window_length = len(r_opt_arr)
    coeff = np.sqrt(signal_length / mn_count)
    center_shift = window_length / 2 - delta_m / 2
    for m in range(m_count):
        for n in range(n_count):
            row = m * n_count + n
            phase = coeff * np.exp(
                -2.0j * np.pi * n * delta_n * np.arange(signal_length) / signal_length
            )
            for k in range(signal_length):
                total_id = k - m * delta_m + center_shift + 1
                if 1 <= total_id <= window_length:
                    r_matrix[row, k] = r_opt_arr[int(total_id) - 1] * phase[k]
    return r_matrix


def cal_GD_H_time(
    m_count: int,
    n_count: int,
    delta_m: int,
    delta_n: int,
    signal_length: int,
    r_opt_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mn_count = m_count * n_count
    h_matrix = np.zeros((signal_length, mn_count), dtype=np.complex128)
    h_matrix_3d = np.zeros((signal_length, n_count, m_count), dtype=np.complex128)
    window_length = len(r_opt_arr)
    coeff = np.sqrt(signal_length / mn_count)
    center_shift = window_length / 2 - delta_m / 2
    for m in range(m_count):
        for n in range(n_count):
            col = m * n_count + n
            phase = coeff * np.exp(
                2.0j * np.pi * n * delta_n * np.arange(signal_length) / signal_length
            )
            for k in range(signal_length):
                total_id = k - m * delta_m + center_shift + 1
                if 1 <= total_id <= window_length:
                    value = r_opt_arr[int(total_id) - 1] * phase[k]
                    h_matrix[k, col] = value
                    h_matrix_3d[k, n, m] = value
    return h_matrix, h_matrix_3d


def reshape_3D_to_2D(h_matrix_3d: np.ndarray) -> np.ndarray:
    signal_length, n_count, m_count = h_matrix_3d.shape
    output = np.zeros((signal_length, m_count * n_count), dtype=h_matrix_3d.dtype)
    for m in range(m_count):
        for n in range(n_count):
            output[:, m * n_count + n] = h_matrix_3d[:, n, m]
    return output


def reshape_4D_to_3D(h_matrix_4d: np.ndarray) -> np.ndarray:
    n_w, signal_length, n_count, m_count = h_matrix_4d.shape
    output = np.zeros((n_w, signal_length, m_count * n_count), dtype=h_matrix_4d.dtype)
    for m in range(m_count):
        for n in range(n_count):
            output[:, :, m * n_count + n] = h_matrix_4d[:, :, n, m]
    return output


def cal_local_wavemuber_3D_time(
    h_matrix_3d: np.ndarray,
    c_mn: np.ndarray,
    m_count: int,
    n_count: int,
    signal_length: int,
) -> np.ndarray:
    coeff = np.reshape(c_mn, (n_count, m_count), order="F")
    output = np.zeros((signal_length, n_count), dtype=np.complex128)
    for n in range(n_count):
        output[:, n] += h_matrix_3d[:, n, :] @ coeff[n, :].T
    return output


def cal_local_window_3D_time(
    h_matrix_3d: np.ndarray,
    c_mn: np.ndarray,
    m_count: int,
    n_count: int,
    signal_length: int,
) -> np.ndarray:
    coeff = np.reshape(c_mn, (n_count, m_count), order="F")
    output = np.zeros((signal_length, m_count), dtype=np.complex128)
    for m in range(m_count):
        output[:, m] += h_matrix_3d[:, :, m] @ coeff[:, m]
    return output


def fwrite_file_1d(filename: Path, matrix: np.ndarray) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(matrix, dtype=np.float32).tofile(filename)


def parse_iw_list(value: str) -> tuple[int, ...]:
    """Parse one-based frequency indices, e.g. '20,30'."""
    iw_numbers = tuple(int(part) for part in value.replace(",", " ").split())
    if not iw_numbers:
        raise argparse.ArgumentTypeError("iw list cannot be empty")
    if any(iw <= 0 for iw in iw_numbers):
        raise argparse.ArgumentTypeError("iw values must be one-based positive integers")
    return iw_numbers


def build_gabor_state() -> tuple[GaborState, dict[str, float]]:
    delta_m = 32
    delta_n = 8
    length = 512
    m_count = length // delta_m
    n_count = length // delta_n
    mn_count = m_count * n_count
    sigma = np.sqrt(delta_m * length / delta_n / (2.0 * np.pi))
    over_sample_rate = length / delta_m / delta_n

    h_arr = qianshie_gaussian_windows_func(length, sigma)
    h_norm_before = np.linalg.norm(h_arr)
    h_arr = h_arr / h_norm_before

    h_dual = constrcut_H_matrix_for_compute_dual_window(
        m_count, n_count, delta_m, delta_n, length, h_arr
    )
    dual_error_sum = np.sum(np.real(h_dual[0, :]) - h_arr)
    tmp = h_dual.conj().T @ np.linalg.inv(h_dual @ h_dual.conj().T)
    r_opt_arr = np.real(tmp[:, 0])
    dual_window_error = np.linalg.norm(r_opt_arr - h_arr)

    signal_length = 512
    m_count = int(np.floor(signal_length / delta_m))
    n_count = int(np.floor(signal_length / delta_n))
    mn_count = m_count * n_count
    over_sample_rate = signal_length / delta_m / delta_n

    r_matrix = cal_GD_R_time(m_count, n_count, delta_m, delta_n, signal_length, r_opt_arr)
    h_matrix, h_matrix_3d = cal_GD_H_time(
        m_count, n_count, delta_m, delta_n, signal_length, h_arr
    )
    h_matrix_3d_to_2d = reshape_3D_to_2D(h_matrix_3d)
    unit_resolution = h_matrix @ r_matrix
    unit_i = np.real(np.diag(unit_resolution))

    r_matrix_ifft = np.fft.ifft(r_matrix, n=length, axis=1)
    h_matrix_fft = np.fft.fft(h_matrix, n=length, axis=0)

    state = GaborState(
        delta_m=delta_m,
        delta_n=delta_n,
        L=length,
        M=m_count,
        N=n_count,
        MN=mn_count,
        over_sample_rate=over_sample_rate,
        h_arr=h_arr,
        r_opt_arr=r_opt_arr,
        R_matrix=r_matrix,
        H_matrix=h_matrix,
        H_matrix_3d=h_matrix_3d,
        R_matrix_ifft=r_matrix_ifft,
        H_matrix_fft=h_matrix_fft,
        unit_i=unit_i,
    )

    metrics = {
        "h_arr_norm_before": float(h_norm_before),
        "dual_error_sum": float(np.real(dual_error_sum)),
        "dual_window_error": float(dual_window_error),
        "h_3d_to_2d_diff_max_abs": float(np.max(np.abs(h_matrix_3d_to_2d - h_matrix))),
        "unit_i_min": float(np.min(unit_i)),
        "unit_i_max": float(np.max(unit_i)),
    }
    return state, metrics


def validate_gabor_transform(state: GaborState) -> dict[str, float]:
    s_arr = test_signal_func(state.L, 0.001, 100.0, 3)
    c_mn = state.R_matrix @ s_arr
    reconstruct = np.real(state.H_matrix @ c_mn)
    error = reconstruct - s_arr

    output_n = cal_local_wavemuber_3D_time(
        state.H_matrix_3d, c_mn, state.M, state.N, state.L
    )
    reconstruct_2 = np.sum(output_n, axis=1)
    output_m = cal_local_window_3D_time(state.H_matrix_3d, c_mn, state.M, state.N, state.L)
    reconstruct_3 = np.sum(output_m, axis=1)

    s_arr_complex = (s_arr + 1j * 5.0 * s_arr).T
    gd_forward = state.R_matrix @ s_arr_complex
    gd_inverse = state.H_matrix @ gd_forward
    complex_error = s_arr_complex - gd_inverse

    c_mn_freq = state.R_matrix_ifft @ np.fft.fft(s_arr)
    reconstruct_freq = np.real(np.fft.ifft(state.H_matrix_fft @ c_mn_freq))

    return {
        "time_reconstruct_l2": float(np.linalg.norm(error)),
        "time_reconstruct_max_abs": float(np.max(np.abs(error))),
        "local_wavenumber_l2": float(np.linalg.norm(np.real(reconstruct_2) - s_arr)),
        "local_window_l2": float(np.linalg.norm(np.real(reconstruct_3) - s_arr)),
        "complex_transform_l2": float(np.linalg.norm(complex_error)),
        "freq_reconstruct_l2": float(np.linalg.norm(reconstruct_freq - reconstruct)),
    }


def build_beamlet_propagator(
    state: GaborState,
    config: PropagationConfig,
    wavefield_path: Path,
    write_files: bool = False,
    max_freq: int | None = None,
    iw_list: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    wave_length = int(np.floor(1.0 / config.freq / config.dt * 2.0 * 1.5))
    ricker_arr = ricker_func(config.freq, config.dt, wave_length, config.lt)
    ricker_fft = np.fft.fft(ricker_arr)
    df = 1.0 / (config.lt * config.dt)
    f_number = int(np.ceil(2.5 * config.freq / df))
    if max_freq is not None:
        f_number = min(f_number, max_freq)
    iw_numbers = iw_list if iw_list is not None else tuple(range(1, f_number + 1))
    if any(iw > f_number for iw in iw_numbers):
        raise ValueError(f"iw_list {iw_numbers} exceeds maximum available iw={f_number}")
    selected_f_number = len(iw_numbers)

    kx_arr, _ = kx_kz_arr_func(config.nx, config.nz, config.dx, config.dz)
    kx = kx_arr[0, :].reshape(config.nx)

    pmnjl2 = np.zeros((state.MN, state.MN, selected_f_number), dtype=np.complex128)
    v_ref_arr = np.array([config.v_ref + (m + 1) * 50.0 for m in range(state.M)])
    v_mig = config.v_ref + state.M * 50.0
    v_split_arr = np.zeros((state.L, state.M), dtype=float)
    v_split_scale = np.zeros((state.L, state.M, selected_f_number), dtype=np.complex128)
    for m in range(state.M):
        v_split_arr[:, m] = v_mig - v_ref_arr[m]
        for iw_index, iw_number in enumerate(iw_numbers):
            w = iw_number * 2.0 * np.pi * df
            scale = w * (1.0 / (v_split_arr[:, m] + v_ref_arr[m]) - 1.0 / v_ref_arr[m])
            v_split_scale[:, m, iw_index] = np.exp(1j * scale * config.dz)

    kz0_arr = np.zeros((selected_f_number, state.L, state.M), dtype=np.complex128)
    for iw_index, iw_number in enumerate(iw_numbers):
        w = iw_number * 2.0 * np.pi * df
        for m in range(state.M):
            wave_number = w / v_ref_arr[m]
            kz0_arr[iw_index, :, m] = np.exp(
                1j * np.sqrt((wave_number**2 - kx**2).astype(np.complex128)) * config.dz
            )

    h_matrix_3d_fft = np.fft.fft(state.H_matrix_3d, n=state.L, axis=0)
    h_matrix_4d_fft_shift = np.zeros(
        (selected_f_number, state.L, state.N, state.M), dtype=np.complex128
    )
    for iw_index in range(selected_f_number):
        for m in range(state.M):
            h_matrix_4d_fft_shift[iw_index, :, :, m] = (
                h_matrix_3d_fft[:, :, m] * kz0_arr[iw_index, :, m][:, None]
            )
    h_matrix_3d_fft_shift = reshape_4D_to_3D(h_matrix_4d_fft_shift)

    for iw_index, iw_number in enumerate(iw_numbers):
        for k in range(state.L):
            a = state.R_matrix_ifft[:, k]
            b = h_matrix_3d_fft_shift[iw_index, k, :]
            pmnjl2[:, :, iw_index] += np.outer(a, b)

        if write_files:
            fwrite_file_1d(wavefield_path / f"PMNJL2-iw-{iw_number}-real", np.real(pmnjl2[:, :, iw_index]))
            fwrite_file_1d(wavefield_path / f"PMNJL2-iw-{iw_number}-imag", np.imag(pmnjl2[:, :, iw_index]))

    metrics = {
        "wave_length": float(wave_length),
        "df": float(df),
        "f_number": float(selected_f_number),
        "iw_min": float(min(iw_numbers)),
        "iw_max": float(max(iw_numbers)),
        "pmnjl2_shape_0": float(pmnjl2.shape[0]),
        "pmnjl2_shape_1": float(pmnjl2.shape[1]),
        "pmnjl2_shape_2": float(pmnjl2.shape[2]),
        "pmnjl2_max_abs": float(np.max(np.abs(pmnjl2))),
    }
    return pmnjl2, v_split_scale, ricker_fft, metrics


def run_wavefield_extrapolation(
    state: GaborState,
    config: PropagationConfig,
    pmnjl2: np.ndarray,
    v_split_scale: np.ndarray,
    ricker_fft: np.ndarray,
    wavefield_path: Path,
    write_files: bool = False,
    iw_list: tuple[int, ...] | None = None,
    angle_output_iws: tuple[int, ...] | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    f_number = pmnjl2.shape[2]
    iw_numbers = iw_list if iw_list is not None else tuple(range(1, f_number + 1))
    if len(iw_numbers) != f_number:
        raise ValueError(f"iw_list has {len(iw_numbers)} entries but pmnjl2 has {f_number} slices")
    angle_output_iw_set = set(angle_output_iws if angle_output_iws is not None else iw_numbers)
    wavefield = np.zeros((config.nz, config.nx), dtype=np.complex128)
    total_wavefield = np.zeros((config.nz, config.nx, f_number), dtype=np.complex128)
    us_max_abs = 0.0
    att_l_r = constrcut_attenuation_boundary_lr(config.nx, config.bl) ** 2

    for iw_index, iw_number in enumerate(iw_numbers):
        write_angle_files = write_files and iw_number in angle_output_iw_set
        us_iw = (
            np.zeros((config.nz, config.nx, state.N), dtype=np.complex128)
            if write_angle_files
            else None
        )
        source = np.zeros(state.L, dtype=np.complex128)
        source[config.sx - 1] = ricker_fft[iw_number - 1]
        source_cmn = state.R_matrix @ source
        y1 = source_cmn

        for iz in range(config.nz):
            y1 = pmnjl2[:, :, iw_index] @ y1
            tmp_z = state.H_matrix @ y1
            y = tmp_z * att_l_r
            y1 = state.R_matrix @ y

            if config.split_correct:
                output1 = cal_local_window_3D_time(
                    state.H_matrix_3d, y1, state.M, state.N, state.L
                )
                y_ls_m = v_split_scale[:, :, iw_index] * output1
                y_ls = np.sum(y_ls_m, axis=1)
                wavefield[iz, :] = y_ls
                y1 = state.R_matrix @ y_ls
            else:
                wavefield[iz, :] = y

            output2 = cal_local_wavemuber_3D_time(
                state.H_matrix_3d, y1, state.M, state.N, state.L
            )
            us_max_abs = max(us_max_abs, float(np.max(np.abs(output2))))
            if us_iw is not None:
                us_iw[iz, :, :] = output2

        total_wavefield[:, :, iw_index] = -wavefield
        if write_files:
            fwrite_file_1d(wavefield_path / f"f-iw-{iw_number}-real", np.real(total_wavefield[:, :, iw_index]))
            fwrite_file_1d(wavefield_path / f"f-iw-{iw_number}-imag", np.imag(total_wavefield[:, :, iw_index]))
            if write_angle_files:
                for n in range(state.N):
                    fwrite_file_1d(
                        wavefield_path / f"angle-{n + 1}-iw-{iw_number}-real",
                        np.real(us_iw[:, :, n]),
                    )

    if iw_numbers == tuple(range(1, f_number + 1)):
        total_time_wavefield = np.real(np.fft.fft(total_wavefield, n=config.lt, axis=2))
    else:
        total_time_wavefield = np.empty((config.nz, config.nx, 0), dtype=float)

    if write_files and total_time_wavefield.size:
        for i in range(1, config.lt // config.wavefield_interval + 1):
            it = i * config.wavefield_interval
            fwrite_file_1d(wavefield_path / f"it-{it}-real", total_time_wavefield[:, :, it - 1])

    metrics = {
        "total_wavefield_max_abs": float(np.max(np.abs(total_wavefield))),
        "total_time_wavefield_max_abs": float(np.max(np.abs(total_time_wavefield))) if total_time_wavefield.size else 0.0,
        "us_max_abs": us_max_abs,
    }
    debug_data = {
        "wavefield": wavefield,
        "total_wavefield": total_wavefield,
        "total_time_wavefield": total_time_wavefield,
    }
    return metrics, debug_data


def run_phase_shift_reference(
    config: PropagationConfig,
    ricker_fft: np.ndarray,
    iw_list: tuple[int, ...],
    wavefield_path: Path,
    write_files: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    kx_arr, _ = kx_kz_arr_func(config.nx, config.nz, config.dx, config.dz)
    kx = kx_arr[0, :]
    att_l_r = constrcut_attenuation_boundary_lr(config.nx, config.bl) ** 2
    df = 1.0 / (config.lt * config.dt)
    v_mig = config.v_ref + 16 * 50.0
    f_number = len(iw_list)
    total_wavefield1 = np.zeros((config.nz, config.nx, f_number), dtype=np.complex128)

    for iw_index, iw_number in enumerate(iw_list):
        w = iw_number * 2.0 * np.pi * df
        source = np.zeros(config.nx, dtype=np.complex128)
        source[config.sx - 1] = ricker_fft[iw_number - 1]
        kz0 = np.sqrt((w * w / config.v_ref / config.v_ref - kx**2).astype(np.complex128))
        y2 = source
        wavefield = np.zeros((config.nz, config.nx), dtype=np.complex128)
        for iz in range(config.nz):
            y1 = np.fft.fft(y2) * np.exp(1j * kz0 * config.dz)
            y2 = np.fft.ifft(y1) * att_l_r
            if config.split_correct:
                y2 = y2 * np.exp(1j * (w * (1.0 / v_mig - 1.0 / config.v_ref)) * config.dz)
            wavefield[iz, :] = y2
        total_wavefield1[:, :, iw_index] = -wavefield
        if write_files:
            fwrite_file_1d(wavefield_path / f"f1-iw-{iw_number}-real", np.real(total_wavefield1[:, :, iw_index]))
            fwrite_file_1d(wavefield_path / f"f1-iw-{iw_number}-imag", np.imag(total_wavefield1[:, :, iw_index]))

    if iw_list == tuple(range(1, f_number + 1)):
        total_time_wavefield1 = np.real(np.fft.fft(total_wavefield1, n=config.lt, axis=2))
    else:
        total_time_wavefield1 = np.empty((config.nz, config.nx, 0), dtype=float)

    if write_files and total_time_wavefield1.size:
        for i in range(1, config.lt // config.wavefield_interval + 1):
            it = i * config.wavefield_interval
            fwrite_file_1d(wavefield_path / f"it1-{it}-real", total_time_wavefield1[:, :, it - 1])

    metrics = {
        "reference_wavefield_max_abs": float(np.max(np.abs(total_wavefield1))),
        "reference_time_wavefield_max_abs": float(np.max(np.abs(total_time_wavefield1))) if total_time_wavefield1.size else 0.0,
    }
    debug_data = {
        "reference_wavefield": wavefield,
        "total_wavefield1": total_wavefield1,
        "total_time_wavefield1": total_time_wavefield1,
    }
    return metrics, debug_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only validate Gabor transforms; do not build propagation data",
    )
    parser.add_argument(
        "--no-write-files",
        action="store_true",
        help="do not write binary outputs",
    )
    parser.add_argument(
        "--run-propagation",
        action="store_true",
        help="deprecated: propagation now runs by default unless --dry-run is set",
    )
    parser.add_argument(
        "--write-files",
        action="store_true",
        help="write Matlab-compatible float32 binary outputs; this is now the default",
    )
    parser.add_argument(
        "--debug-console",
        action="store_true",
        help="open an interactive console after the run with Matlab-style variables loaded",
    )
    parser.add_argument("--skip-reference", action="store_true", help="skip phase-shift reference solution")
    parser.add_argument("--max-freq", type=int, default=None, help="limit propagated frequency count for smoke tests")
    parser.add_argument(
        "--iw-list",
        type=parse_iw_list,
        default=parse_iw_list("20,30"),
        help="one-based frequency indices to compute, e.g. '20,30'",
    )
    parser.add_argument("--output-dir", default="./wavefield-2", help="output directory for binary wavefield files")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    mkdir_if_writable(Path("./Gabor-frame-output-eps"))
    mkdir_if_writable(output_dir)

    state, metrics = build_gabor_state()
    metrics.update(validate_gabor_transform(state))
    debug_context = {
        "np": np,
        "state": state,
        "metrics": metrics,
        "output_dir": output_dir,
    }

    run_propagation = not args.dry_run or args.run_propagation
    write_files = not args.no_write_files
    iw_list = args.iw_list

    if run_propagation:
        config = PropagationConfig()
        pmnjl2, v_split_scale, ricker_fft, prop_metrics = build_beamlet_propagator(
            state,
            config,
            output_dir,
            write_files=write_files,
            max_freq=args.max_freq,
            iw_list=iw_list,
        )
        metrics.update(prop_metrics)
        wave_metrics, wave_debug_data = run_wavefield_extrapolation(
            state,
            config,
            pmnjl2,
            v_split_scale,
            ricker_fft,
            output_dir,
            write_files=write_files,
            iw_list=iw_list,
            angle_output_iws=iw_list,
        )
        metrics.update(wave_metrics)
        debug_context.update(
            {
                "config": config,
                "pmnjl2": pmnjl2,
                "v_split_scale": v_split_scale,
                "ricker_fft": ricker_fft,
                **wave_debug_data,
            }
        )
        if not args.skip_reference:
            ref_metrics, ref_debug_data = run_phase_shift_reference(
                config,
                ricker_fft,
                iw_list,
                output_dir,
                write_files=write_files,
            )
            metrics.update(ref_metrics)
            debug_context.update(ref_debug_data)

    for key, value in metrics.items():
        print(f"{key}: {value:.12g}")

    if args.debug_console:
        print("\nDebug variables:")
        for name in sorted(debug_context):
            print(f"  {name}")
        code.interact(local=debug_context)


if __name__ == "__main__":
    main()
