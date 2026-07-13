#!/usr/bin/env python3
"""Plot a 20 Hz Ricker wavelet and its normalized autocorrelation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ricker


OUTPUT_DIR = Path(__file__).resolve().parent / "ricker20_autocorrelation"
FM = 20.0
DT = 0.001
HALF_DURATION = 0.15
FREQ_MAX = 65.0


def normalized_amplitude_spectrum(signal: np.ndarray, dt: float, nfft: int) -> tuple[np.ndarray, np.ndarray]:
    freq = np.fft.rfftfreq(nfft, dt)
    spectrum = np.abs(np.fft.rfft(signal, n=nfft))
    spectrum /= np.max(spectrum) or 1.0
    return freq, spectrum


def main() -> None:
    time = np.arange(-HALF_DURATION, HALF_DURATION + 0.5 * DT, DT)
    wavelet = ricker(time, FM)
    wavelet /= np.max(np.abs(wavelet)) or 1.0

    autocorr = np.correlate(wavelet, wavelet, mode="full") * DT
    autocorr /= np.max(np.abs(autocorr)) or 1.0
    lag_time = np.arange(-(wavelet.size - 1), wavelet.size) * DT
    nfft = 2 ** int(np.ceil(np.log2(max(wavelet.size, autocorr.size))))
    freq, wavelet_spectrum = normalized_amplitude_spectrum(wavelet, DT, nfft)
    _, autocorr_spectrum = normalized_amplitude_spectrum(autocorr, DT, nfft)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        OUTPUT_DIR / "ricker20_wavelet.txt",
        np.column_stack([time, wavelet]),
        header="time_s amplitude",
        comments="",
    )
    np.savetxt(
        OUTPUT_DIR / "ricker20_autocorrelation.txt",
        np.column_stack([lag_time, autocorr]),
        header="lag_time_s normalized_autocorrelation",
        comments="",
    )
    np.savetxt(
        OUTPUT_DIR / "ricker20_frequency_spectra.txt",
        np.column_stack([freq, wavelet_spectrum, autocorr_spectrum]),
        header="frequency_hz normalized_wavelet_spectrum normalized_autocorrelation_spectrum",
        comments="",
    )

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(time, wavelet, color="black", linewidth=1.4, label="20 Hz Ricker wavelet")
    ax.plot(lag_time, autocorr, color="#D55E00", linewidth=1.4, linestyle="--", label="Autocorrelation")
    ax.axhline(0.0, color="0.65", linewidth=0.7)
    ax.axvline(0.0, color="0.65", linewidth=0.7)
    ax.set_xlabel("Time / lag time (s)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_xlim(-0.15, 0.15)
    ax.set_ylim(-0.7, 1.05)
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, fontsize=7, loc="upper right", borderaxespad=0.8)
    fig.tight_layout()
    time_output_path = OUTPUT_DIR / "ricker20_time_domain"
    fig.savefig(time_output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(time_output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(freq, wavelet_spectrum, color="black", linewidth=1.4, label="20 Hz Ricker wavelet")
    ax.plot(freq, autocorr_spectrum, color="#D55E00", linewidth=1.4, linestyle="--", label="Autocorrelation")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized amplitude spectrum")
    ax.set_xlim(0.0, FREQ_MAX)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    freq_output_path = OUTPUT_DIR / "ricker20_frequency_domain"
    fig.savefig(freq_output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(freq_output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"saved time-domain plot to {time_output_path.with_suffix('.pdf')}", flush=True)
    print(f"saved frequency-domain plot to {freq_output_path.with_suffix('.pdf')}", flush=True)


if __name__ == "__main__":
    main()
