#!/usr/bin/env python3
"""Python translation of Matlab/test8-1/main_gabor_frame_test3_freq.m."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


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
    p_count = delta_m * delta_n
    h_matrix = np.zeros((p_count, length), dtype=np.complex128)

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
        t_arr = t_arr * dt
        output = np.sin(2.0 * freq * np.pi * t_arr)
    elif mark == 3:
        t_arr = t_arr * dt
        output = np.sin(2.0 * np.pi * freq * t_arr**2)
    elif mark == 4:
        t_arr = t_arr * dt
        output = np.sin(2.0 * np.pi * freq * t_arr**3)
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


def construct_gabor_R_matrix_func1(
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
            for k in range(signal_length):
                total_id = k - m * delta_m + center_shift + 1
                r_val = 0.0
                if 1 <= total_id <= window_length:
                    r_val = r_opt_arr[int(total_id) - 1]
                w_val = coeff * np.exp(
                    -2.0j * np.pi * n * delta_n * k / signal_length
                )
                r_matrix[row, k] = r_val * w_val

    return r_matrix


def construct_gabor_R_matrix_func1_freq(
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
    r_fft = np.fft.fft(r_opt_arr)
    coeff = np.sqrt(signal_length / mn_count) / m_count
    center_shift = window_length / 2 - delta_m / 2

    for m in range(m_count):
        scale1 = m * delta_m - center_shift - 1
        for n in range(n_count):
            row = m * n_count + n
            for k in range(signal_length):
                total_id = k - n * delta_n
                r_val = r_fft[total_id % window_length]
                w_val = coeff * np.exp(
                    2.0j * np.pi * (total_id - 1) * scale1 / signal_length
                )
                r_matrix[row, k] = r_val * w_val

    return r_matrix


def construct_gabor_R_matrix_func1_freq_3D(
    m_count: int,
    n_count: int,
    delta_m: int,
    delta_n: int,
    signal_length: int,
    r_opt_arr: np.ndarray,
) -> np.ndarray:
    mn_count = m_count * n_count
    r_matrix = np.zeros((signal_length, m_count, n_count), dtype=np.complex128)
    window_length = len(r_opt_arr)
    r_fft = np.fft.fft(r_opt_arr)
    coeff = np.sqrt(signal_length / mn_count) / m_count
    center_shift = window_length / 2 - delta_m / 2

    for m in range(m_count):
        scale1 = m * delta_m - center_shift - 1
        for n in range(n_count):
            for k in range(signal_length):
                total_id = k - n * delta_n
                r_val = r_fft[total_id % window_length]
                w_val = coeff * np.exp(
                    2.0j * np.pi * (total_id - 1) * scale1 / signal_length
                )
                r_matrix[k, m, n] = r_val * w_val

    return r_matrix


def maybe_plot(enabled: bool, title: str, values: np.ndarray, image: bool = False) -> None:
    if not enabled:
        return
    import matplotlib.pyplot as plt

    plt.figure()
    plt.title(title)
    if image:
        plt.imshow(values, aspect="auto")
        plt.colorbar()
    else:
        plt.plot(values)


def mkdir_if_writable(path: str) -> None:
    try:
        Path(path).mkdir(exist_ok=True)
    except OSError:
        pass

def run(plot: bool = False) -> dict[str, float]:
    delta_m = 16
    delta_n = 8
    window_length = 256
    m_count = window_length // delta_m
    n_count = window_length // delta_n
    sigma = np.sqrt(delta_m * window_length / delta_n / (2.0 * np.pi))
    over_sample_rate = window_length / delta_m / delta_n

    mkdir_if_writable("./Gabor-frame-output-eps")
    mkdir_if_writable(f"./wavefield-{over_sample_rate:g}")

    h_arr = qianshie_gaussian_windows_func(window_length, sigma)
    h_arr_norm_before = np.linalg.norm(h_arr)
    h_arr = h_arr / h_arr_norm_before

    h1_arr = qianshie_gaussian_windows_func(window_length, sigma * np.sqrt(0.5))
    h2_arr = qianshie_gaussian_windows_func(window_length, sigma)
    h3_arr = qianshie_gaussian_windows_func(window_length, sigma * np.sqrt(2.0))
    h4_arr = qianshie_gaussian_windows_func(window_length, sigma * np.sqrt(3.0))
    del h1_arr, h2_arr, h3_arr, h4_arr

    h_matrix_dual = constrcut_H_matrix_for_compute_dual_window(
        m_count, n_count, delta_m, delta_n, window_length, h_arr
    )
    dual_error_sum = np.sum(np.real(h_matrix_dual[0, :]) - h_arr)

    tmp = h_matrix_dual.conj().T @ np.linalg.inv(
        h_matrix_dual @ h_matrix_dual.conj().T
    )
    r_opt_arr = np.real(tmp[:, 0])
    dual_window_error = np.linalg.norm(r_opt_arr - h_arr)
    r_arr_norm_before = np.linalg.norm(r_opt_arr)
    r_opt_arr = r_opt_arr / r_arr_norm_before

    mark = 3
    signal_length = 256
    dt = 0.001
    freq = 20.0
    s_arr = test_signal_func(signal_length, dt, freq, mark)

    m_count = int(np.floor(signal_length / delta_m))
    n_count = int(np.floor(signal_length / delta_n))
    mn_count = m_count * n_count
    over_sample_rate = signal_length / delta_m / delta_n

    r_matrix = construct_gabor_R_matrix_func1(
        m_count, n_count, delta_m, delta_n, signal_length, r_opt_arr
    )
    h_matrix = construct_gabor_R_matrix_func1(
        m_count, n_count, delta_m, delta_n, signal_length, h_arr
    )

    unit_resolution = r_matrix.conj().T @ h_matrix
    unit_i = np.real(np.diag(unit_resolution))

    c_mn = r_matrix @ s_arr
    c_mn_matrix = np.reshape(c_mn, (n_count, m_count), order="F")

    reconstruct_s_arr = np.real(h_matrix.conj().T @ c_mn) / unit_i
    time_domain_error = reconstruct_s_arr - s_arr

    r_matrix2 = construct_gabor_R_matrix_func1_freq(
        m_count, n_count, delta_m, delta_n, signal_length, r_opt_arr
    )
    r_matrix3 = construct_gabor_R_matrix_func1_freq(
        m_count, n_count, delta_m, delta_n, signal_length, r_opt_arr
    )
    h_matrix2 = construct_gabor_R_matrix_func1_freq(
        m_count, n_count, delta_m, delta_n, signal_length, h_arr
    )

    freq_matrix_diff_max = np.max(np.abs(r_matrix2 - r_matrix3))

    unit_resolution2 = r_matrix2.conj().T @ h_matrix2
    unit_i2 = np.real(np.diag(unit_resolution2))
    scale = np.sum(unit_i2) / len(unit_i2)
    r_matrix2 = r_matrix2 / scale

    unit_resolution23 = r_matrix2.conj().T @ h_matrix2
    unit_i23 = np.real(np.diag(unit_resolution23))

    c_mn22 = r_matrix2 @ np.fft.fft(s_arr)
    c_mn22_matrix = np.reshape(c_mn22, (n_count, m_count), order="F")

    reconstruct_s_arr2 = np.real(np.fft.ifft(h_matrix2.conj().T @ c_mn22)) / unit_i23
    freq_domain_error = reconstruct_s_arr2 - s_arr

    h_matrix2_3d = construct_gabor_R_matrix_func1_freq_3D(
        m_count, n_count, delta_m, delta_n, signal_length, h_arr
    )
    sum_s = np.zeros((signal_length, n_count), dtype=np.complex128)
    for n in range(n_count):
        x = h_matrix2_3d[:, :, n]
        y = c_mn22_matrix[n, :]
        sum_s[:, n] += x.conj() @ y.T

    sum_s_ifft = np.fft.ifft(sum_s, n=signal_length, axis=0)
    reconstruct_s_arr2_new = np.sum(sum_s_ifft, axis=1)
    freq_3d_error = np.real(reconstruct_s_arr2_new) - s_arr

    maybe_plot(plot, "Gaussian window", h_arr)
    maybe_plot(plot, "Dual window", r_opt_arr)
    maybe_plot(plot, "Time-domain coefficients", np.abs(c_mn_matrix), image=True)
    maybe_plot(plot, "Frequency-domain coefficients", np.abs(c_mn22_matrix), image=True)
    maybe_plot(plot, "Time-domain reconstruction error", time_domain_error)
    maybe_plot(plot, "Frequency-domain reconstruction error", freq_domain_error)
    maybe_plot(plot, "Frequency 3D reconstruction error", freq_3d_error)

    if plot:
        import matplotlib.pyplot as plt

        plt.show()

    return {
        "h_arr_norm_before": float(h_arr_norm_before),
        "dual_error_sum": float(np.real(dual_error_sum)),
        "dual_window_error_before_norm": float(dual_window_error),
        "r_arr_norm_before": float(r_arr_norm_before),
        "over_sample_rate": float(over_sample_rate),
        "time_error_l2": float(np.linalg.norm(time_domain_error)),
        "time_error_max_abs": float(np.max(np.abs(time_domain_error))),
        "freq_matrix_diff_max_abs": float(freq_matrix_diff_max),
        "freq_scale": float(np.real(scale)),
        "freq_error_l2": float(np.linalg.norm(freq_domain_error)),
        "freq_error_max_abs": float(np.max(np.abs(freq_domain_error))),
        "freq_3d_error_l2": float(np.linalg.norm(freq_3d_error)),
        "freq_3d_error_max_abs": float(np.max(np.abs(freq_3d_error))),
        "max_abs_c_mn_time": float(np.max(np.abs(c_mn_matrix))),
        "max_abs_c_mn_freq": float(np.max(np.abs(c_mn22_matrix))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="show diagnostic figures")
    args = parser.parse_args()

    metrics = run(plot=args.plot)
    for key, value in metrics.items():
        print(f"{key}: {value:.12g}")


if __name__ == "__main__":
    main()
