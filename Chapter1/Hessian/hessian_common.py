#!/usr/bin/env python3
"""Explicit Hessian utilities for the Chapter 1 diffraction-stack examples.

The routines here intentionally form dense matrices.  They are meant for small
resolution/rank demonstrations, not production migration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

MIGRATION_DIR = Path(__file__).resolve().parents[1] / "migration"
if str(MIGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(MIGRATION_DIR))

from common import plot_geometry_markers, ricker  # noqa: E402


@dataclass(frozen=True)
class HessianModel:
    nx: int
    nz: int
    dx: float
    dz: float
    v0: float
    fm: float
    dt: float
    nt: int

    @property
    def nm(self) -> int:
        return self.nx * self.nz

    @property
    def time_axis(self) -> np.ndarray:
        return np.arange(self.nt, dtype=np.float64) * self.dt

    @property
    def x_grid(self) -> np.ndarray:
        ix, _ = np.meshgrid(np.arange(self.nx), np.arange(self.nz))
        return (ix.ravel() * self.dx).astype(np.float64)

    @property
    def z_grid(self) -> np.ndarray:
        _, iz = np.meshgrid(np.arange(self.nx), np.arange(self.nz))
        return (iz.ravel() * self.dz).astype(np.float64)


def surface_receivers(nx: int, dx: float, n_receivers: int | None = None) -> list[tuple[float, float]]:
    """Uniform receiver array on the surface."""
    if n_receivers is None or n_receivers == nx:
        xs = np.arange(nx, dtype=np.float64) * dx
    else:
        xs = np.linspace(0.0, (nx - 1) * dx, n_receivers, dtype=np.float64)
    return [(float(x), 0.0) for x in xs]


def surface_sources(nx: int, dx: float, n_sources: int) -> list[tuple[float, float]]:
    """Uniform source positions on the surface."""
    if n_sources == 1:
        xs = np.array([(nx - 1) * dx / 2.0], dtype=np.float64)
    else:
        xs = np.linspace(0.0, (nx - 1) * dx, n_sources, dtype=np.float64)
    return [(float(x), 0.0) for x in xs]


def traveltime_amplitude(
    model: HessianModel,
    source_position: tuple[float, float],
    receiver_position: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return tau(model cell) and geometrical-spreading amplitude A(model cell)."""
    xs, zs = source_position
    xr, zr = receiver_position
    r_min = 0.5 * min(model.dx, model.dz)
    x_grid = model.x_grid
    z_grid = model.z_grid
    r_s = np.maximum(np.hypot(x_grid - xs, z_grid - zs), r_min)
    r_r = np.maximum(np.hypot(x_grid - xr, z_grid - zr), r_min)
    tau = (r_s + r_r) / model.v0
    amplitude = 1.0 / (4.0 * np.pi * r_s) / (4.0 * np.pi * r_r)
    return tau, amplitude


def build_forward_matrix(
    model: HessianModel,
    source_positions: list[tuple[float, float]],
    receiver_positions: list[tuple[float, float]],
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Build L for d(r, s, t) = sum_x A(r, x, s) f(t - tau(r, x, s)) m(x)."""
    nd = len(source_positions) * len(receiver_positions) * model.nt
    L = np.empty((nd, model.nm), dtype=dtype)
    row0 = 0
    time_axis = model.time_axis
    for source_position in source_positions:
        for receiver_position in receiver_positions:
            tau, amplitude = traveltime_amplitude(model, source_position, receiver_position)
            block = ricker(time_axis[:, np.newaxis] - tau[np.newaxis, :], model.fm)
            block *= amplitude[np.newaxis, :]
            L[row0:row0 + model.nt, :] = block.astype(dtype, copy=False)
            row0 += model.nt
    return L


def build_kinematic_adjoint_matrix(
    model: HessianModel,
    source_positions: list[tuple[float, float]],
    receiver_positions: list[tuple[float, float]],
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Build B for the common diffraction-stack migration approximation.

    B samples each trace at t=tau by linear interpolation, so B @ d corresponds to
    the kinematic migration formula that samples data directly at diffraction time.
    """
    nd = len(source_positions) * len(receiver_positions) * model.nt
    B = np.zeros((model.nm, nd), dtype=dtype)
    trace0 = 0
    max_t = (model.nt - 1) * model.dt
    for source_position in source_positions:
        for receiver_position in receiver_positions:
            tau, amplitude = traveltime_amplitude(model, source_position, receiver_position)
            sample = tau / model.dt
            i0 = np.floor(sample).astype(np.int64)
            weight1 = sample - i0
            valid = (i0 >= 0) & (i0 < model.nt - 1) & (tau <= max_t)
            rows = np.nonzero(valid)[0]
            cols0 = trace0 + i0[valid]
            cols1 = cols0 + 1
            amp = amplitude[valid]
            B[rows, cols0] += (amp * (1.0 - weight1[valid])).astype(dtype, copy=False)
            B[rows, cols1] += (amp * weight1[valid]).astype(dtype, copy=False)
            trace0 += model.nt
    return B


def source_autocorrelation_table(
    fm: float,
    dt: float,
    half_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the sampled source autocorrelation s2(Delta tau).

    The returned autocorrelation omits the dt factor, so it matches the discrete
    matrix product L.T @ L, which is a sum over time samples.  Multiplying the
    returned values by dt gives the continuous-time integral convention.
    """
    if half_width is None:
        half_width = 8.0 / fm
    nt_wavelet = int(np.ceil(2.0 * half_width / dt)) + 1
    if nt_wavelet % 2 == 0:
        nt_wavelet += 1
    t = (np.arange(nt_wavelet) - nt_wavelet // 2) * dt
    wavelet = ricker(t, fm)
    corr = np.correlate(wavelet, wavelet, mode="full")
    lags = (np.arange(corr.size) - (nt_wavelet - 1)) * dt
    return lags.astype(np.float64), corr.astype(np.float64)


def _sample_even_table(lags: np.ndarray, values: np.ndarray, delta_tau: np.ndarray) -> np.ndarray:
    """Sample an even lag table at delta_tau by linear interpolation."""
    return np.interp(np.abs(delta_tau).ravel(), lags[lags >= 0.0], values[lags >= 0.0],
                     left=values[lags == 0.0][0], right=0.0).reshape(delta_tau.shape)


def build_exact_hessian_from_autocorrelation(
    model: HessianModel,
    source_positions: list[tuple[float, float]],
    receiver_positions: list[tuple[float, float]],
    dtype: np.dtype = np.float64,
    block_size: int = 128,
) -> np.ndarray:
    """Build H = L.T L directly from the Hessian kernel.

    This avoids explicitly forming the data-time matrix L.  For each
    source-receiver pair, it evaluates
        A(x) A(y) s2[tau(x) - tau(y)]
    where s2 is the precomputed source autocorrelation.
    """
    lags, autocorr = source_autocorrelation_table(model.fm, model.dt)
    H = np.zeros((model.nm, model.nm), dtype=dtype)
    for source_position in source_positions:
        for receiver_position in receiver_positions:
            tau, amplitude = traveltime_amplitude(model, source_position, receiver_position)
            right_weight = amplitude[np.newaxis, :]
            for i0 in range(0, model.nm, block_size):
                i1 = min(i0 + block_size, model.nm)
                delta_tau = tau[i0:i1, np.newaxis] - tau[np.newaxis, :]
                s2 = _sample_even_table(lags, autocorr, delta_tau)
                block = amplitude[i0:i1, np.newaxis] * right_weight * s2
                H[i0:i1, :] += block.astype(dtype, copy=False)
    return H


def build_kinematic_resolution_from_wavelet(
    model: HessianModel,
    source_positions: list[tuple[float, float]],
    receiver_positions: list[tuple[float, float]],
    dtype: np.dtype = np.float64,
    block_size: int = 128,
) -> np.ndarray:
    """Build H_diff directly for the kinematic diffraction-stack migration formula.

    H_diff(x, y) = sum_{s,r} A(x) A(y) f[tau(x) - tau(y)].
    """
    H = np.zeros((model.nm, model.nm), dtype=dtype)
    for source_position in source_positions:
        for receiver_position in receiver_positions:
            tau, amplitude = traveltime_amplitude(model, source_position, receiver_position)
            right_weight = amplitude[np.newaxis, :]
            for i0 in range(0, model.nm, block_size):
                i1 = min(i0 + block_size, model.nm)
                delta_tau = tau[i0:i1, np.newaxis] - tau[np.newaxis, :]
                wavelet = ricker(delta_tau, model.fm)
                block = amplitude[i0:i1, np.newaxis] * right_weight * wavelet
                H[i0:i1, :] += block.astype(dtype, copy=False)
    return H


def exact_hessian_from_forward(L: np.ndarray) -> np.ndarray:
    """Return H = L.T @ L using float64 accumulation."""
    L64 = L.astype(np.float64, copy=False)
    return L64.T @ L64


def kinematic_resolution_from_forward_and_migration(B: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Return H_diff = B @ L for the approximate diffraction-stack migration."""
    return B.astype(np.float64, copy=False) @ L.astype(np.float64, copy=False)


def hessian_vector(H: np.ndarray, m: np.ndarray, nx: int, nz: int) -> np.ndarray:
    """Apply an explicitly formed Hessian/resolution matrix to a 2D model."""
    return (H @ m.reshape(nx * nz)).reshape(nz, nx)


def point_spread_function(H: np.ndarray, nx: int, nz: int, x0: float, z0: float, dx: float, dz: float) -> np.ndarray:
    """Column H(:, y0), reshaped as a PSF image."""
    ix = int(round(x0 / dx))
    iz = int(round(z0 / dz))
    if not (0 <= ix < nx and 0 <= iz < nz):
        raise ValueError("PSF point is outside the model grid")
    col = iz * nx + ix
    return H[:, col].reshape(nz, nx)


def numerical_rank_from_hessian(H: np.ndarray, eps: float = 1e-6) -> tuple[int, np.ndarray]:
    """Numerical rank from eigenvalues of a symmetric positive semidefinite Hessian."""
    Hs = H
    eigvals = np.linalg.eigvalsh(Hs)
    eigvals = np.maximum(eigvals, 0.0)
    lam_max = float(eigvals[-1]) if eigvals.size else 0.0
    if lam_max <= 0.0:
        return 0, eigvals
    return int(np.count_nonzero(eigvals / lam_max > eps)), eigvals


def plot_hessian_matrix(H: np.ndarray, output_path: Path, title: str) -> None:
    abs_max = np.percentile(np.abs(H), 99.5) or 1.0
    plt.figure(figsize=(4.6, 4.0))
    image = plt.imshow(H, cmap="seismic", vmin=-abs_max, vmax=abs_max, aspect="auto")
    ax = plt.gca()
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("Model index y")
    ax.set_ylabel("Model index x")
    cbar = plt.colorbar(image, label="Amplitude")
    cbar.locator = mticker.MaxNLocator(nbins=5)
    formatter = mticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 2))
    cbar.formatter = formatter
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=8)
    offset_text = cbar.ax.yaxis.get_offset_text()
    offset_text.set_size(8)
    offset_text.set_ha("left")
    offset_text.set_x(1.15)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_model_image(
    image: np.ndarray,
    model: HessianModel,
    output_path: Path,
    title: str,
    label: str = "Amplitude",
    source_positions: list[tuple[float, float]] | None = None,
    receiver_positions: list[tuple[float, float]] | None = None,
    scatterer_positions: list[tuple[float, float]] | None = None,
    clip_scale: float = 1.0,
    cmap: str = "seismic",
    vertical_tick_count: int | None = None,
    symmetric_color: bool = True,
) -> None:
    extent = [0.0, model.nx * model.dx / 1000.0, model.nz * model.dz / 1000.0, 0.0]
    if symmetric_color:
        vmax = (np.max(np.abs(image)) or 1.0) * clip_scale
        vmin = -vmax
    else:
        vmin = 0.0
        vmax = (np.max(image) or 1.0) * clip_scale

    plt.figure(figsize=(5.4, 3.0))
    im = plt.imshow(image, cmap=cmap, interpolation="none", aspect="auto",
                    extent=extent, vmin=vmin, vmax=vmax)
    ax = plt.gca()
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    if vertical_tick_count is not None:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=vertical_tick_count))
    plot_geometry_markers(ax, extent, source_positions, receiver_positions, scatterer_positions)
    cbar = plt.colorbar(im, label=label)
    cbar.locator = mticker.MaxNLocator(nbins=5)
    formatter = mticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 2))
    cbar.formatter = formatter
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=8)
    offset_text = cbar.ax.yaxis.get_offset_text()
    offset_text.set_size(8)
    offset_text.set_ha("left")
    offset_text.set_x(1.15)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_eigenvalue_spectrum(eigvals: np.ndarray, output_path: Path, title: str) -> None:
    eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
    positive = eigvals[eigvals > 0.0]
    normalized = eigvals / positive[0] if positive.size else eigvals
    plt.figure(figsize=(5.0, 3.0))
    plt.semilogy(np.arange(1, normalized.size + 1), normalized + 1e-30, "k-", linewidth=1.2)
    ax = plt.gca()
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel(r"$\lambda_i / \lambda_{\max}$")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.grid(True, which="both", linewidth=0.4, alpha=0.4)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_resolution_function_row(
    psfs: list[tuple[str, np.ndarray]],
    model: HessianModel,
    output_path: Path,
    center_ix: int,
    center_iz: int,
) -> None:
    """Normalized horizontal/vertical resolution-function profiles through one point.

    Each entry in psfs is (label, psf), where psf is a PSF/resolution-matrix column
    (flat length nm or already (nz, nx)) centered at (center_ix, center_iz). Every
    curve is normalized by its own peak absolute amplitude before plotting, so the
    lobe shapes -- not the raw amplitudes -- are what's compared across the curves.
    The horizontal profile (fixed z=center_iz) and vertical profile
    (fixed x=center_ix) are written as two separate figures.
    """
    x_offset = (np.arange(model.nx) - center_ix) * model.dx / 1000.0
    z_offset = (np.arange(model.nz) - center_iz) * model.dz / 1000.0

    horizontal_curves = []
    vertical_curves = []
    for label, psf in psfs:
        psf2d = np.asarray(psf).reshape(model.nz, model.nx)
        peak = np.max(np.abs(psf2d)) or 1.0
        normalized = psf2d / peak
        horizontal_curves.append((label, normalized[center_iz, :]))
        vertical_curves.append((label, normalized[:, center_ix]))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig_h, ax_h = plt.subplots(figsize=(4.6, 2.4))
    for label, curve in horizontal_curves:
        ax_h.plot(x_offset, curve, linewidth=1.2, label=label)
    ax_h.set_xlabel("Horizontal offset (km)")
    ax_h.set_ylabel("Normalized amplitude")
    ax_h.set_title("Horizontal resolution function")
    ax_h.axhline(0.0, color="gray", linewidth=0.6)
    ax_h.grid(True, linewidth=0.4, alpha=0.4)
    ax_h.legend(fontsize=5.5, framealpha=0.85)
    fig_h.tight_layout()
    horizontal_path = output_path.with_name(f"{output_path.name}_horizontal")
    fig_h.savefig(horizontal_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig_h.savefig(horizontal_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig_h)

    fig_v, ax_v = plt.subplots(figsize=(4.0, 2.4))
    for label, curve in vertical_curves:
        ax_v.plot(z_offset, curve, linewidth=1.2, label=label)
    ax_v.set_xlabel("Vertical offset (km)")
    ax_v.set_ylabel("Normalized amplitude")
    ax_v.set_title("Vertical resolution function")
    ax_v.axhline(0.0, color="gray", linewidth=0.6)
    ax_v.grid(True, linewidth=0.4, alpha=0.4)
    ax_v.legend(fontsize=5.5, framealpha=0.85)
    fig_v.tight_layout()
    vertical_path = output_path.with_name(f"{output_path.name}_vertical")
    fig_v.savefig(vertical_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig_v.savefig(vertical_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig_v)
