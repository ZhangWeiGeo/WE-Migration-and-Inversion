#!/usr/bin/env python3
"""
Analyze the spectral radius of the Born scattering-propagation operator G0 V.

The script builds a 1D finite-difference Helmholtz operator for a homogeneous
background model, computes the background Green's matrix G0 by matrix inverse,
forms the diagonal scattering-potential matrix

    V = diag(omega**2 * delta_m),

and reports

    rho(G0 V) = max(abs(eigvals(G0 V))).

This gives a simple numerical check of the Born-Neumann convergence condition
rho(G0 V) < 1.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    n: int = 101
    dx: float = 10.0
    v0: float = 2000.0
    perturbation_width: float = 200.0
    damping: float = 1.0e-3
    green_scale: float = 2.0


def build_helmholtz_matrix(config: ModelConfig, frequency: float) -> np.ndarray:
    """Return the 1D finite-difference Helmholtz matrix L = d2/dx2 + omega^2 m0."""
    omega = 2.0 * np.pi * frequency
    m0 = 1.0 / config.v0**2

    main = (-2.0 / config.dx**2 + omega**2 * m0) * np.ones(config.n, dtype=np.complex128)
    off = (1.0 / config.dx**2) * np.ones(config.n - 1, dtype=np.complex128)

    # A small imaginary damping moves resonant eigenvalues away from zero and
    # gives a stable outgoing-like inverse for this compact 1D demonstration.
    main += 1j * config.damping * omega**2 * m0

    matrix = np.diag(main)
    matrix += np.diag(off, k=1)
    matrix += np.diag(off, k=-1)

    # Simple Dirichlet boundaries.
    matrix[0, :] = 0.0
    matrix[-1, :] = 0.0
    matrix[0, 0] = 1.0
    matrix[-1, -1] = 1.0
    return matrix


def build_analytic_green_matrix(config: ModelConfig, frequency: float) -> np.ndarray:
    """Return the weighted 1D homogeneous free-space Green matrix."""
    omega = 2.0 * np.pi * frequency
    wavenumber = omega / config.v0
    x = np.arange(config.n, dtype=float) * config.dx
    distance = np.abs(x[:, np.newaxis] - x[np.newaxis, :])

    green = 1j / (2.0 * wavenumber) * np.exp(1j * wavenumber * distance)

    # The factor dx turns the continuous integral into a matrix-vector product.
    # green_scale handles the normalization convention for the 1D Green
    # function/discretized delta source.  A value near 2 reproduces the common
    # order-of-magnitude threshold shown in the chapter example.
    return config.green_scale * config.dx * green


def build_centered_velocity_perturbation(
    config: ModelConfig,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a centered box perturbation.

    epsilon is the relative velocity perturbation:

        v = v0 * (1 + epsilon)

    inside the perturbation window.  The returned delta_m is

        delta_m = 1 / v**2 - 1 / v0**2.
    """
    x = np.arange(config.n, dtype=float) * config.dx
    center = 0.5 * (config.n - 1) * config.dx
    half_width = 0.5 * config.perturbation_width
    mask = np.abs(x - center) <= half_width

    v = config.v0 * np.ones(config.n, dtype=float)
    v[mask] = config.v0 * (1.0 + epsilon)

    m0 = 1.0 / config.v0**2
    delta_m = 1.0 / v**2 - m0
    return x, v, delta_m


def spectral_radius_for_case(
    config: ModelConfig,
    frequency: float,
    epsilon: float,
    green_method: str,
) -> tuple[float, float]:
    """Compute rho(G0 V) and delta_m / m0 inside the perturbation."""
    omega = 2.0 * np.pi * frequency

    if green_method == "analytic":
        green = build_analytic_green_matrix(config, frequency)
    elif green_method == "fd-inverse":
        helmholtz = build_helmholtz_matrix(config, frequency)
        # L G0 = -I follows the sign convention used in the chapter text.
        # Multiplication by dx applies the same quadrature convention as the
        # analytic Green matrix.
        green = -config.green_scale * np.linalg.inv(helmholtz) / config.dx
    else:
        raise ValueError(f"unknown Green method: {green_method}")

    _, _, delta_m = build_centered_velocity_perturbation(config, epsilon)
    potential = np.diag(omega**2 * delta_m.astype(np.complex128))
    operator = green @ potential

    eigvals = np.linalg.eigvals(operator)
    radius = float(np.max(np.abs(eigvals)))

    m0 = 1.0 / config.v0**2
    nonzero = np.flatnonzero(np.abs(delta_m) > 0.0)
    relative_dm = float(delta_m[nonzero[0]] / m0) if nonzero.size else 0.0
    return radius, relative_dm


def scan_perturbations(
    config: ModelConfig,
    frequency: float,
    epsilons: np.ndarray,
    green_method: str,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for epsilon in epsilons:
        radius, relative_dm = spectral_radius_for_case(
            config,
            frequency,
            float(epsilon),
            green_method,
        )
        rows.append(
            {
                "frequency_hz": frequency,
                "epsilon": float(epsilon),
                "delta_m_over_m0": relative_dm,
                "radius": radius,
            }
        )
    return rows


def scan_frequencies(
    config: ModelConfig,
    frequencies: np.ndarray,
    epsilon: float,
    green_method: str,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for frequency in frequencies:
        radius, relative_dm = spectral_radius_for_case(
            config,
            float(frequency),
            epsilon,
            green_method,
        )
        rows.append(
            {
                "frequency_hz": float(frequency),
                "epsilon": epsilon,
                "delta_m_over_m0": relative_dm,
                "radius": radius,
            }
        )
    return rows


def print_table(rows: list[dict[str, float]], title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(f"{'f(Hz)':>8s} {'epsilon(%)':>12s} {'delta_m/m0':>14s} {'rho(G0V)':>12s}")
    for row in rows:
        print(
            f"{row['frequency_hz']:8.2f} "
            f"{100.0 * row['epsilon']:12.2f} "
            f"{row['delta_m_over_m0']:14.4f} "
            f"{row['radius']:12.4f}"
        )


def save_csv(rows: list[dict[str, float]], path: Path) -> None:
    header = "frequency_hz,epsilon,delta_m_over_m0,radius\n"
    lines = [
        f"{row['frequency_hz']:.10g},{row['epsilon']:.10g},"
        f"{row['delta_m_over_m0']:.10g},{row['radius']:.10g}\n"
        for row in rows
    ]
    path.write_text(header + "".join(lines), encoding="utf-8")


def plot_scan(rows: list[dict[str, float]], x_key: str, x_label: str, path: Path) -> None:
    x = np.array([row[x_key] for row in rows], dtype=float)
    if x_key == "epsilon":
        x = 100.0 * x

    radius = np.array([row["radius"] for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.plot(x, radius, marker="o", linewidth=2.0)
    ax.axhline(1.0, color="tab:red", linestyle="--", linewidth=1.5, label=r"$\rho=1$")
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Spectral radius $\rho(G_0 V)$")
    ax.grid(True, linestyle=":", linewidth=0.8)
    ax.legend()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze the spectral radius rho(G0 V) for a 1D Born-series example."
    )
    parser.add_argument("--n", type=int, default=101, help="number of grid points")
    parser.add_argument("--dx", type=float, default=10.0, help="grid spacing in meters")
    parser.add_argument("--v0", type=float, default=2000.0, help="background velocity in m/s")
    parser.add_argument("--frequency", type=float, default=10.0, help="main frequency in Hz")
    parser.add_argument(
        "--width",
        type=float,
        default=200.0,
        help="centered perturbation width in meters",
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=1.0e-3,
        help="small dimensionless Helmholtz damping factor for --green-method fd-inverse",
    )
    parser.add_argument(
        "--green-method",
        choices=["analytic", "fd-inverse"],
        default="analytic",
        help="Green matrix construction method",
    )
    parser.add_argument(
        "--green-scale",
        type=float,
        default=2.0,
        help="normalization scale applied to the Green matrix",
    )
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.05, 0.10, 0.20, 0.30, 0.40],
        help="relative velocity perturbations, e.g. 0.1 means +10 percent velocity",
    )
    parser.add_argument(
        "--freq-min",
        type=float,
        default=2.0,
        help="minimum frequency for frequency scan",
    )
    parser.add_argument(
        "--freq-max",
        type=float,
        default=30.0,
        help="maximum frequency for frequency scan",
    )
    parser.add_argument(
        "--freq-count",
        type=int,
        default=29,
        help="number of frequencies in frequency scan",
    )
    parser.add_argument(
        "--scan-epsilon",
        type=float,
        default=0.20,
        help="velocity perturbation used in the frequency scan",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("born-radius-output"),
        help="directory for CSV and figure output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ModelConfig(
        n=args.n,
        dx=args.dx,
        v0=args.v0,
        perturbation_width=args.width,
        damping=args.damping,
        green_scale=args.green_scale,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    epsilons = np.array(args.epsilons, dtype=float)
    perturbation_rows = scan_perturbations(config, args.frequency, epsilons, args.green_method)
    print_table(perturbation_rows, "Velocity-perturbation scan")
    save_csv(perturbation_rows, args.output_dir / "radius_vs_epsilon.csv")
    plot_scan(
        perturbation_rows,
        x_key="epsilon",
        x_label="Velocity perturbation epsilon (%)",
        path=args.output_dir / "radius_vs_epsilon.png",
    )

    frequencies = np.linspace(args.freq_min, args.freq_max, args.freq_count)
    frequency_rows = scan_frequencies(config, frequencies, args.scan_epsilon, args.green_method)
    print_table(frequency_rows, "Frequency scan")
    save_csv(frequency_rows, args.output_dir / "radius_vs_frequency.csv")
    plot_scan(
        frequency_rows,
        x_key="frequency_hz",
        x_label="Frequency (Hz)",
        path=args.output_dir / "radius_vs_frequency.png",
    )

    print(f"\nOutput written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
