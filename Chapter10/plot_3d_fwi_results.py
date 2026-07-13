#!/usr/bin/env python3
"""Make PDF figures for the 3D FWI result, acquisition geometry, and convergence."""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DATA_DIR = Path("../../Data/Chapter10-data")
DEFAULT_SOLVER_DICT = DEFAULT_DATA_DIR / "fwi-multishot-10-sochsolver_dict.pkl"
DEFAULT_INPUT_DIR = DEFAULT_DATA_DIR
DEFAULT_OUTPUT_DIR = Path("fwi-pdf-figures")


def load_solver_dict(path: Path) -> dict:
    with path.open("rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dict in {path}, got {type(data)!r}")
    return data


def load_models(input_dir: Path, solver_dict: dict) -> dict[str, np.ndarray]:
    initial = np.asarray(solver_dict["ini"], dtype=np.float32)
    final = np.asarray(solver_dict["final_model"], dtype=np.float32)
    nz, ny, nx = initial.shape

    true_zyx_path = input_dir / "vp_true_z_y_x_float32.bin"
    true_path = input_dir / "vp_true_x_y_z_float32.bin"
    if true_zyx_path.exists():
        true = np.fromfile(true_zyx_path, dtype=np.float32)
        expected = nx * ny * nz
        if true.size != expected:
            raise ValueError(f"{true_zyx_path} has {true.size} samples, expected {expected}")
        true = true.reshape(nz, ny, nx)
    elif true_path.exists():
        true_xyz = np.fromfile(true_path, dtype=np.float32)
        expected = nx * ny * nz
        if true_xyz.size != expected:
            raise ValueError(f"{true_path} has {true_xyz.size} samples, expected {expected}")
        true = true_xyz.reshape(nx, ny, nz).transpose(2, 1, 0).copy()
    else:
        raise FileNotFoundError(f"Missing true model file: {true_path}")

    return {
        "True": true,
        "Initial": initial,
        "Inverted": final,
        "Initial error": initial - true,
        "Inverted error": final - true,
        "Update": final - initial,
    }


def load_geometry(input_dir: Path) -> dict[str, np.ndarray]:
    path = input_dir / "acquisition_geometry.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing acquisition geometry file: {path}")
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def finite_limits(arrays: Iterable[np.ndarray], percentile: tuple[float, float]) -> tuple[float, float]:
    values = np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in arrays])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(values, percentile)
    if np.isclose(lo, hi):
        pad = abs(float(lo)) * 0.01 + 1.0
        return float(lo - pad), float(hi + pad)
    return float(lo), float(hi)


def model_slice_panels(volume: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, z_axis: np.ndarray) -> dict[str, dict]:
    nz, ny, nx = volume.shape
    return {
        "xz": {
            "name": f"XZ, y = {y_axis[ny // 2] / 1000:.2f} km",
            "image": volume[:, ny // 2, :],
            "extent": [x_axis[0] / 1000, x_axis[-1] / 1000, z_axis[-1] / 1000, z_axis[0] / 1000],
            "xlabel": "X (km)",
            "ylabel": "Z (km)",
        },
        "yz": {
            "name": f"YZ, x = {x_axis[nx // 2] / 1000:.2f} km",
            "image": volume[:, :, nx // 2],
            "extent": [y_axis[0] / 1000, y_axis[-1] / 1000, z_axis[-1] / 1000, z_axis[0] / 1000],
            "xlabel": "Y (km)",
            "ylabel": "Z (km)",
        },
        "z": {
            "name": f"Z slice, z = {z_axis[nz // 2] / 1000:.2f} km",
            "image": volume[nz // 2, :, :],
            "extent": [x_axis[0] / 1000, x_axis[-1] / 1000, y_axis[-1] / 1000, y_axis[0] / 1000],
            "xlabel": "X (km)",
            "ylabel": "Y (km)",
        },
    }
def save_pdf(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def clean_output_dir(output_dir: Path) -> None:
    for pattern in ("*.pdf", "fwi_pdf_summary.txt"):
        for path in output_dir.glob(pattern):
            path.unlink()


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def plot_single_model_slices(
    name: str,
    volume: np.ndarray,
    geometry: dict[str, np.ndarray],
    output_dir: Path,
    cmap: str,
    limits: tuple[float, float],
    colorbar_label: str = "m/s",
) -> Path:
    x_axis = geometry["x_axis"]
    y_axis = geometry["y_axis"]
    z_axis = geometry["z_axis"]

    fig = plt.figure(figsize=(9.0, 7.0))
    axes = [
        fig.add_axes([0.10, 0.55, 0.32, 0.34]),
        fig.add_axes([0.50, 0.55, 0.32, 0.34]),
        fig.add_axes([0.30, 0.11, 0.32, 0.34]),
    ]
    cax = fig.add_axes([0.87, 0.13, 0.025, 0.74])
    panels = model_slice_panels(volume, x_axis, y_axis, z_axis)
    im = None
    for ax, panel in zip(axes, [panels["xz"], panels["yz"], panels["z"]]):
        im = ax.imshow(
            panel["image"],
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
            origin="upper",
            aspect="auto",
            extent=panel["extent"],
        )
        ax.set_title(panel["name"], fontsize=10)
        ax.set_xlabel(panel["xlabel"], fontsize=8)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.set_ylabel(panel["ylabel"], fontsize=8)
        ax.tick_params(labelsize=7)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label(colorbar_label, fontsize=8)
    fig.suptitle(name, fontsize=12)

    return save_pdf(fig, output_dir / f"fwi_model_{slug(name)}_slices.pdf")


def plot_all_model_slices(models: dict[str, np.ndarray], geometry: dict[str, np.ndarray], output_dir: Path) -> list[Path]:
    velocity_names = ["True", "Initial", "Inverted"]
    vmin, vmax = finite_limits([models[name] for name in velocity_names], (1.0, 99.0))

    error_names = ["Initial error", "Inverted error", "Update"]
    limit = finite_limits([np.abs(models[name]) for name in error_names], (0.0, 99.0))[1]
    if not np.isfinite(limit) or limit <= 0:
        limit = 1.0

    paths: list[Path] = []
    for name in velocity_names:
        paths.append(plot_single_model_slices(name, models[name], geometry, output_dir, "turbo", (vmin, vmax)))
    for name in error_names:
        paths.append(plot_single_model_slices(name, models[name], geometry, output_dir, "seismic", (-limit, limit)))
    return paths


def plot_gradient_slices(data: dict, geometry: dict[str, np.ndarray], output_dir: Path) -> Path | None:
    gradients = [np.asarray(g, dtype=np.float32) for g in data.get("gradient", []) if hasattr(g, "shape")]
    if not gradients:
        return None

    gradient = gradients[0]
    limit = finite_limits([np.abs(gradient)], (0.0, 99.0))[1]
    if not np.isfinite(limit) or limit <= 0:
        limit = 1.0

    return plot_single_model_slices(
        "Gradient",
        gradient,
        geometry,
        output_dir,
        "seismic",
        (-limit, limit),
        colorbar_label="gradient",
    )


def plot_acquisition_geometry(geometry: dict[str, np.ndarray], output_dir: Path) -> Path:
    sx = geometry["sx"].astype(float)
    sy = geometry["sy"].astype(float)
    gx = geometry["gx"].astype(float)
    gy = geometry["gy"].astype(float)
    dx = float(geometry["dx"])
    dy = float(geometry["dy"])
    nx = int(geometry["nx"])
    ny = int(geometry["ny"])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), constrained_layout=True)

    ax = axes[0]
    unique_sy = np.unique(sy)
    for y in unique_sy:
        mask = sy == y
        ax.plot(sx[mask] * dx / 1000, np.full(mask.sum(), y * dy / 1000), "o-", lw=1.4, ms=4)
    ax.set_xlim(0, (nx - 1) * dx / 1000)
    ax.set_ylim((ny - 1) * dy / 1000, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (km)", fontsize=9)
    ax.set_ylabel("Y (km)", fontsize=9)
    ax.set_title(f"Source geometry, {sx.size} shots", fontsize=11)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.scatter(gx * dx / 1000, gy * dy / 1000, s=2, c="#4c78a8", alpha=0.38)
    ax.set_xlim(0, (nx - 1) * dx / 1000)
    ax.set_ylim((ny - 1) * dy / 1000, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (km)", fontsize=9)
    ax.set_ylabel("Y (km)", fontsize=9)
    ax.set_title(f"Receiver geometry, {gx.size} receivers per shot", fontsize=11)
    ax.grid(True, alpha=0.25)

    return save_pdf(fig, output_dir / "fwi_acquisition_geometry.pdf")


def plot_wavelet(geometry: dict[str, np.ndarray], output_dir: Path) -> Path:
    t_axis = geometry["t_axis"]
    wavelet = geometry["wavelet"]
    peak_freq = float(geometry["peak_freq"])
    dt = float(geometry["dt"])

    spectrum = np.abs(np.fft.rfft(wavelet))
    freq = np.fft.rfftfreq(wavelet.size, d=dt)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)
    axes[0].plot(t_axis, wavelet, color="#1f77b4", lw=1.8)
    axes[0].set_title(f"Ricker wavelet, peak {peak_freq:g} Hz", fontsize=11)
    axes[0].set_xlabel("Time (s)", fontsize=9)
    axes[0].set_ylabel("Amplitude", fontsize=9)
    axes[0].grid(True, alpha=0.25)
    axes[0].set_xlim(0, min(float(t_axis[-1]), 0.6))

    axes[1].plot(freq, spectrum / max(float(spectrum.max()), 1e-30), color="#d62728", lw=1.8)
    axes[1].set_title("Normalized amplitude spectrum", fontsize=11)
    axes[1].set_xlabel("Frequency (Hz)", fontsize=9)
    axes[1].set_ylabel("Normalized amplitude", fontsize=9)
    axes[1].grid(True, alpha=0.25)
    axes[1].set_xlim(0, 80)

    for ax in axes:
        ax.tick_params(labelsize=8)

    return save_pdf(fig, output_dir / "fwi_source_wavelet.pdf")


def plot_convergence(data: dict, output_dir: Path) -> Path:
    residual = np.asarray(data.get("residual_l2", []), dtype=float)
    if residual.size == 0:
        raise ValueError("No non-empty residual_l2 list found in solver dictionary")

    it = np.arange(1, residual.size + 1)
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.2), constrained_layout=True)
    if np.any(np.isfinite(residual) & (residual > 0)):
        ax.semilogy(it, residual, lw=2, color="#1f77b4")
    else:
        ax.plot(it, residual, lw=2, color="#1f77b4")
    ax.set_title("Residual L2", fontsize=11)
    ax.set_xlabel("Iteration", fontsize=9)
    ax.set_ylabel("Residual L2", fontsize=9)
    ax.grid(True, alpha=0.28)
    ax.tick_params(labelsize=8)

    return save_pdf(fig, output_dir / "fwi_convergence_residual_l2.pdf")


def plot_saved_model_evolution(data: dict, geometry: dict[str, np.ndarray], output_dir: Path) -> list[Path]:
    saved = [np.asarray(m, dtype=np.float32) for m in data.get("model", []) if hasattr(m, "shape")]
    if not saved:
        return []

    volumes = [np.asarray(data["ini"], dtype=np.float32)] + saved + [np.asarray(data["final_model"], dtype=np.float32)]
    names = ["Initial"] + [f"Saved {i + 1}" for i in range(len(saved))] + ["Final"]
    vmin, vmax = finite_limits(volumes, (1.0, 99.0))

    paths: list[Path] = []
    for name, volume in zip(names, volumes):
        paths.append(
            plot_single_model_slices(
                f"Evolution {name}",
                volume,
                geometry,
                output_dir,
                "turbo",
                (vmin, vmax),
            )
        )
    return paths


def write_summary(data: dict, models: dict[str, np.ndarray], geometry: dict[str, np.ndarray], output_dir: Path, figures: list[Path]) -> Path:
    true = models["True"]
    initial = models["Initial"]
    final = models["Inverted"]
    residual = np.asarray(data.get("residual_l2", []), dtype=float)
    gradient = np.asarray(data.get("grad_l2", []), dtype=float)
    snr = np.asarray(data.get("cal_snr", []), dtype=float)

    initial_error = np.linalg.norm((initial - true).ravel()) / np.linalg.norm(true.ravel())
    final_error = np.linalg.norm((final - true).ravel()) / np.linalg.norm(true.ravel())
    update_norm = np.linalg.norm((final - initial).ravel()) / np.linalg.norm(initial.ravel())

    lines = [
        "3D FWI PDF figure summary",
        "=========================",
        f"method: {data.get('method', 'unknown')}",
        f"stop_reason: {data.get('stop_reason', 'unknown')}",
        f"final_iter_num: {data.get('final_iter_num', 'unknown')}",
        f"model_shape_z_y_x: {tuple(true.shape)}",
        f"spacing_m: dx={float(geometry['dx']):g}, dy={float(geometry['dy']):g}, dz={float(geometry['dz']):g}",
        f"shots: {geometry['sx'].size}",
        f"receivers_per_shot: {geometry['gx'].size}",
        f"true_min_max_mps: {float(np.nanmin(true)):.6g}, {float(np.nanmax(true)):.6g}",
        f"initial_min_max_mps: {float(np.nanmin(initial)):.6g}, {float(np.nanmax(initial)):.6g}",
        f"final_min_max_mps: {float(np.nanmin(final)):.6g}, {float(np.nanmax(final)):.6g}",
        f"relative_initial_error_l2: {initial_error:.6g}",
        f"relative_final_error_l2: {final_error:.6g}",
        f"relative_final_minus_initial_l2: {update_norm:.6g}",
    ]
    if residual.size:
        lines.append(f"residual_l2_first_last_ratio: {residual[0]:.6e}, {residual[-1]:.6e}, {residual[-1] / residual[0]:.6g}")
    if gradient.size:
        lines.append(f"grad_l2_first_last_ratio: {gradient[0]:.6e}, {gradient[-1]:.6e}, {gradient[-1] / gradient[0]:.6g}")
    if snr.size:
        lines.append(f"cal_snr_first_last_db: {snr[0]:.6g}, {snr[-1]:.6g}")
    lines.extend(["", "pdf_figures:"])
    lines.extend(f"- {p.name}" for p in figures)

    path = output_dir / "fwi_pdf_summary.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def plot_all(
    solver_dict_path: Path = DEFAULT_SOLVER_DICT,
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_output_dir(output_dir)
    data = load_solver_dict(solver_dict_path)
    geometry = load_geometry(input_dir)
    models = load_models(input_dir, data)

    figures: list[Path] = [
        *plot_all_model_slices(models, geometry, output_dir),
        plot_acquisition_geometry(geometry, output_dir),
        plot_wavelet(geometry, output_dir),
        plot_convergence(data, output_dir),
    ]
    gradient_path = plot_gradient_slices(data, geometry, output_dir)
    if gradient_path is not None:
        figures.append(gradient_path)
    figures.extend(plot_saved_model_evolution(data, geometry, output_dir))
    figures.append(write_summary(data, models, geometry, output_dir, figures))
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-dict", type=Path, default=DEFAULT_SOLVER_DICT, help="FWI solver dictionary pickle")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="local model/acquisition input directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="PDF output directory")
    args = parser.parse_args()

    paths = plot_all(args.solver_dict, args.input_dir, args.output_dir)
    print(f"Wrote {len(paths) - 1} PDF figures and summary to {args.output_dir.resolve()}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
