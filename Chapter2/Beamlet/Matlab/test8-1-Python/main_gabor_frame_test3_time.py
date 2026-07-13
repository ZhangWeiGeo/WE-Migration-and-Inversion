#!/usr/bin/env python3
"""Python translation of Matlab/test8-1/main_gabor_frame_test3_time.m."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from main_gabor_frame_test3_freq import (
    constrcut_H_matrix_for_compute_dual_window,
    construct_gabor_R_matrix_func1,
    qianshie_gaussian_windows_func,
    test_signal_func,
)


def mkdir_if_writable(path: str) -> None:
    try:
        Path(path).mkdir(exist_ok=True)
    except OSError:
        pass


def construct_gabor_G_matrix_func1(
    m_count: int,
    delta_m: int,
    signal_length: int,
    r_opt_arr: np.ndarray,
) -> np.ndarray:
    g_matrix = np.zeros((m_count, signal_length), dtype=float)
    window_length = len(r_opt_arr)
    center_shift = window_length / 2 - delta_m / 2

    for m in range(m_count):
        for k in range(signal_length):
            total_id = k - m * delta_m + center_shift + window_length
            r_id = int(np.floor(total_id % window_length))
            g_matrix[m, k] = r_opt_arr[r_id]

    return g_matrix


def construct_gabor_W_weight_matrix_func(
    signal_length: int,
    n_count: int,
    delta_n: int,
    mark: int,
) -> np.ndarray:
    k = np.arange(signal_length, dtype=float)[:, None]
    n = np.arange(n_count, dtype=float)[None, :]
    tmp = n * delta_n * k

    if mark == 1:
        return np.exp(-2.0j * np.pi * tmp / signal_length)
    if mark == 2:
        return np.exp(2.0j * np.pi * tmp / signal_length)
    raise ValueError(f"Unsupported W matrix mark: {mark}")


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


def run(plot: bool = False) -> dict[str, float]:
    mkdir_if_writable("./Gabor-frame-output-eps-sint")

    mark = 3
    delta_m = 16
    delta_n = 16
    window_length = 512
    m_count = window_length // delta_m
    n_count = window_length // delta_n
    sigma = np.sqrt(delta_m * window_length / delta_n / (2.0 * np.pi))

    h_arr = qianshie_gaussian_windows_func(window_length, sigma)
    h_arr_norm_before = np.linalg.norm(h_arr)
    h_arr = h_arr / h_arr_norm_before

    h1_arr = qianshie_gaussian_windows_func(window_length, 2.5)
    h2_arr = qianshie_gaussian_windows_func(window_length, 5.0)
    h3_arr = qianshie_gaussian_windows_func(window_length, 10.0)
    h4_arr = qianshie_gaussian_windows_func(window_length, 20.0)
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

    signal_length = 512
    dt = 0.001
    freq = 100.0
    s_arr = test_signal_func(signal_length, dt, freq, mark)

    delta_m = 16
    delta_n = 16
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
    matrix_method_error = reconstruct_s_arr - s_arr

    g_m_ls = construct_gabor_G_matrix_func1(
        m_count, delta_m, signal_length, r_opt_arr
    )
    s_segment = g_m_ls @ np.diag(s_arr)
    w_ls_n = construct_gabor_W_weight_matrix_func(signal_length, n_count, delta_n, 1)
    cmn2 = s_segment @ w_ls_n

    direct_vs_factored_error = np.max(np.abs(np.real(cmn2.T - c_mn_matrix)))

    w_unit_resolution = w_ls_n.T @ w_ls_n
    h_m_ls = construct_gabor_G_matrix_func1(m_count, delta_m, signal_length, h_arr)

    denominator = np.real(h_m_ls * g_m_ls)
    denominator = np.sum(denominator, axis=0)
    denominator = denominator / np.max(denominator) * over_sample_rate

    reconstruct_s = np.zeros(signal_length, dtype=float)
    for m in range(m_count):
        for n in range(n_count):
            a1 = cmn2[m, n]
            b1 = h_m_ls[m, :]
            c1 = np.conj(w_ls_n[:, n])
            reconstruct_s += np.real(a1 * b1 * c1)

    reconstruct_s = reconstruct_s / denominator
    factored_method_error = reconstruct_s - s_arr
    denominator_vs_unit_i_error = unit_i - denominator

    maybe_plot(plot, "Gaussian window", h_arr)
    maybe_plot(plot, "Dual window", r_opt_arr)
    maybe_plot(plot, "R matrix abs", np.abs(r_matrix), image=True)
    maybe_plot(plot, "H matrix abs", np.abs(h_matrix), image=True)
    maybe_plot(plot, "Matrix coefficients", np.abs(c_mn_matrix), image=True)
    maybe_plot(plot, "Factored coefficients", np.abs(cmn2.T), image=True)
    maybe_plot(plot, "Matrix reconstruction error", matrix_method_error)
    maybe_plot(plot, "Factored reconstruction error", factored_method_error)

    if plot:
        import matplotlib.pyplot as plt

        plt.show()

    return {
        "h_arr_norm_before": float(h_arr_norm_before),
        "dual_error_sum": float(np.real(dual_error_sum)),
        "dual_window_error_before_norm": float(dual_window_error),
        "r_arr_norm_before": float(r_arr_norm_before),
        "over_sample_rate": float(over_sample_rate),
        "matrix_error_l2": float(np.linalg.norm(matrix_method_error)),
        "matrix_error_max_abs": float(np.max(np.abs(matrix_method_error))),
        "direct_vs_factored_error_max_abs": float(direct_vs_factored_error),
        "factored_error_l2": float(np.linalg.norm(factored_method_error)),
        "factored_error_max_abs": float(np.max(np.abs(factored_method_error))),
        "denominator_vs_unit_i_l2": float(np.linalg.norm(denominator_vs_unit_i_error)),
        "denominator_vs_unit_i_max_abs": float(
            np.max(np.abs(denominator_vs_unit_i_error))
        ),
        "w_unit_resolution_trace_real": float(np.real(np.trace(w_unit_resolution))),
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
