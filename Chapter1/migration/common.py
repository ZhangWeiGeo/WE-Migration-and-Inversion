#!/usr/bin/env python3
"""Reusable (non-test) building blocks for the diffraction-stack modelling/migration demos:
model construction, the forward/adjoint operators, and plotting helpers.

Both operators share the same physics: straight-ray traveltime tau = distance / v0,
and geometrical-spreading amplitude A(x_r, x, x_s) = 1/(4*pi*r_s) * 1/(4*pi*r_r) for
the source-scatterer leg (r_s) and the scatterer-receiver leg (r_r).

forward : d(x_r, x_s, t) = sum_x A(x_r, x, x_s) f[t - tau(x_r, x, x_s)] m(x)
adjoint : m_mig(x)        = sum_r A(x_r, x, x_s) d_obs(x_r, x_s, t) |_{t = tau(x_r, x, x_s)}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==============================================================================
# Model construction
# ==============================================================================

def make_scatterer_model(
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    v0: float,
    scatterer_positions: list[tuple[float, float]],
    scatterer_dv: list[float],
) -> np.ndarray:
    """Homogeneous-background 2D velocity model with point scatterers.

    nx, nz : grid dimensions.
    dx, dz : grid spacing (m).
    v0     : homogeneous background velocity (m/s).
    scatterer_positions : list of (x, z) physical coordinates (m), one per scatterer.
    scatterer_dv : list of velocity perturbations (m/s) added at each scatterer,
        same length as scatterer_positions. Each scatterer occupies a single
        grid cell (nearest-neighbour), matching the idealized point-scatterer
        (delta-function) assumption used in the modelling derivation.

    Returns
    -------
    vel : (nz, nx) float32 array.
    """
    if len(scatterer_positions) != len(scatterer_dv):
        raise ValueError("scatterer_positions and scatterer_dv must have the same length")

    vel = np.full((nz, nx), v0, dtype=np.float32)

    for (x, z), dv in zip(scatterer_positions, scatterer_dv):
        ix = int(round(x / dx))
        iz = int(round(z / dz))
        if not (0 <= ix < nx and 0 <= iz < nz):
            raise ValueError(f"scatterer at (x={x}, z={z}) m falls outside the model "
                              f"(grid index ({ix}, {iz}), model shape (nx={nx}, nz={nz}))")
        vel[iz, ix] += dv

    return vel


def grid_to_m(index_xz: tuple[float, float], dx: float, dz: float) -> tuple[float, float]:
    """Convert an (ix, iz) grid-point index to physical (x, z) meters."""
    ix, iz = index_xz
    return ix * dx, iz * dz


# ==============================================================================
# Wavelet
# ==============================================================================

def ricker(t: np.ndarray, fm: float) -> np.ndarray:
    """Zero-phase Ricker wavelet as a continuous function of time t (s), peak frequency fm (Hz)."""
    arg = (np.pi * fm * t) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def ricker_wavelet(fm: float, dt: float, nt: int) -> np.ndarray:
    """Ricker wavelet (1-D array of length nt), zero-phase, peak frequency fm (Hz)."""
    t0 = 1.0 / fm  # wavelet peak delay so the wavelet starts near zero
    t = np.arange(nt) * dt - t0
    return ricker(t, fm)


# ==============================================================================
# Forward modelling / adjoint (migration)
# ==============================================================================

def diffraction_stack_forward(
    m: np.ndarray,
    dx: float,
    dz: float,
    v0: float,
    source_position: tuple[float, float],
    receiver_positions: list[tuple[float, float]],
    fm: float,
    dt: float,
    nt: int,
) -> np.ndarray:
    """2D diffraction-stack (single-scattering) forward modelling in a homogeneous medium.

    m : (nz, nx) scattering-strength model (e.g. vel - v0); only nonzero cells
        (the scatterers) actually contribute.
    dx, dz : grid spacing (m).
    v0 : homogeneous background velocity (m/s), used for the straight-ray traveltime.
    source_position : (xs, zs) in meters.
    receiver_positions : list of (xr, zr) in meters.
    fm, dt, nt : source wavelet peak frequency (Hz), and the recording time sampling.

    Returns
    -------
    data : (n_receivers, nt) float32 array.
    """
    xs, zs = source_position
    time_axis = np.arange(nt) * dt
    r_min = 0.5 * min(dx, dz)  # avoids division by zero if source/receiver sits on a scatterer

    scatterer_iz, scatterer_ix = np.nonzero(m)
    scatterer_x = scatterer_ix * dx
    scatterer_z = scatterer_iz * dz
    scatterer_m = m[scatterer_iz, scatterer_ix]

    r_s = np.maximum(np.hypot(scatterer_x - xs, scatterer_z - zs), r_min)

    data = np.zeros((len(receiver_positions), nt), dtype=np.float32)
    for irec, (xr, zr) in enumerate(receiver_positions):
        r_r = np.maximum(np.hypot(scatterer_x - xr, scatterer_z - zr), r_min)
        tau = (r_s + r_r) / v0
        amplitude = scatterer_m / (4.0 * np.pi * r_s) / (4.0 * np.pi * r_r)
        trace = np.zeros(nt, dtype=np.float64)
        for a, t0 in zip(amplitude, tau):
            trace += a * ricker(time_axis - t0, fm)
        data[irec] = trace

    return data


def diffraction_stack_adjoint(
    data: np.ndarray,
    dx: float,
    dz: float,
    nx: int,
    nz: int,
    v0: float,
    source_position: tuple[float, float],
    receiver_positions: list[tuple[float, float]],
    dt: float,
) -> np.ndarray:
    """2D diffraction-stack migration -- the adjoint of diffraction_stack_forward -- in a
    homogeneous medium, for a single source and its recorded receiver gather.

    data : (n_receivers, nt) recorded shot gather, same order as receiver_positions.
    dx, dz : grid spacing (m).
    nx, nz : image/model grid dimensions.
    v0 : homogeneous background velocity (m/s), used for the straight-ray traveltime.
    source_position : (xs, zs) in meters.
    receiver_positions : list of (xr, zr) in meters, same order/length as data's first axis.
    dt : recording time sampling (s).

    Returns
    -------
    m_mig : (nz, nx) float32 migrated image.
    """
    n_receivers, nt = data.shape
    if n_receivers != len(receiver_positions):
        raise ValueError("data and receiver_positions must have the same number of receivers")

    xs, zs = source_position
    time_axis = np.arange(nt) * dt
    r_min = 0.5 * min(dx, dz)

    ix_grid, iz_grid = np.meshgrid(np.arange(nx), np.arange(nz))
    x_grid = ix_grid * dx
    z_grid = iz_grid * dz
    r_s = np.maximum(np.hypot(x_grid - xs, z_grid - zs), r_min)

    m_mig = np.zeros((nz, nx), dtype=np.float64)
    for irec, (xr, zr) in enumerate(receiver_positions):
        r_r = np.maximum(np.hypot(x_grid - xr, z_grid - zr), r_min)
        tau = (r_s + r_r) / v0
        amplitude = 1.0 / (4.0 * np.pi * r_s) / (4.0 * np.pi * r_r)
        sampled = np.interp(tau.ravel(), time_axis, data[irec], left=0.0, right=0.0).reshape(nz, nx)
        m_mig += amplitude * sampled

    return m_mig.astype(np.float32)


def diffraction_stack_adjoint_exact(
    data: np.ndarray,
    dx: float,
    dz: float,
    nx: int,
    nz: int,
    v0: float,
    source_position: tuple[float, float],
    receiver_positions: list[tuple[float, float]],
    fm: float,
    dt: float,
) -> np.ndarray:
    """Exact adjoint of diffraction_stack_forward (passes the dot-product test to numerical
    precision), for a single source and its recorded receiver gather.

    Unlike diffraction_stack_adjoint (which approximates the source wavelet as a delta
    function and simply samples the data at t=tau), this correlates each trace with the
    same band-limited Ricker wavelet used by diffraction_stack_forward:
        m_mig(x) = sum_r A(r,x) * sum_t ricker(t - tau(r,x), fm) * d_obs(r,t)

    data : (n_receivers, nt) recorded shot gather, same order as receiver_positions.
    dx, dz : grid spacing (m).
    nx, nz : image/model grid dimensions.
    v0 : homogeneous background velocity (m/s), used for the straight-ray traveltime.
    source_position : (xs, zs) in meters.
    receiver_positions : list of (xr, zr) in meters, same order/length as data's first axis.
    fm : source wavelet peak frequency (Hz) -- must match the value used in the forward call.
    dt : recording time sampling (s).

    Returns
    -------
    m_mig : (nz, nx) float32 migrated image.
    """
    n_receivers, nt = data.shape
    if n_receivers != len(receiver_positions):
        raise ValueError("data and receiver_positions must have the same number of receivers")

    xs, zs = source_position
    time_axis = np.arange(nt, dtype=np.float64) * dt
    r_min = 0.5 * min(dx, dz)

    ix_grid, iz_grid = np.meshgrid(np.arange(nx), np.arange(nz))
    x_grid = (ix_grid * dx).ravel().astype(np.float64)
    z_grid = (iz_grid * dz).ravel().astype(np.float64)
    r_s = np.maximum(np.hypot(x_grid - xs, z_grid - zs), r_min)

    n_grid = nz * nx
    m_mig = np.zeros(n_grid, dtype=np.float64)
    for irec, (xr, zr) in enumerate(receiver_positions):
        r_r = np.maximum(np.hypot(x_grid - xr, z_grid - zr), r_min)
        tau = (r_s + r_r) / v0
        amplitude = 1.0 / (4.0 * np.pi * r_s) / (4.0 * np.pi * r_r)

        # wavelet_vals[x, k] = ricker(t_k - tau(x), fm), then correlate with data(r, :)
        arg = time_axis[np.newaxis, :] - tau[:, np.newaxis]
        wavelet_vals = ricker(arg, fm)
        correlation = wavelet_vals @ data[irec].astype(np.float64)
        m_mig += amplitude * correlation

    return m_mig.reshape(nz, nx).astype(np.float32)


def wavefield_snapshot(
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    v0: float,
    source_position: tuple[float, float],
    scatterer_positions: list[tuple[float, float]],
    fm: float,
    t_snap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic wavefield snapshot at time t_snap in a homogeneous medium with one or
    more point scatterers: the direct/transmitted wave from the source and the singly-
    scattered wave radiating from the scatterers.

    direct wave:    p_dir(x) = ricker(t_snap - r(x)/v0, fm) / r(x)
    scattered wave: p_sca(x) = sum over scatterers of
                                ricker(t_snap - (r0 + r(x))/v0, fm) / (r0 * r(x))
        where r0 = distance(source, scatterer), r(x) = distance(scatterer, x);
        i.e. each scatterer only re-radiates once the direct wave has reached it.

    Both fields are returned as raw (physical, unnormalized) amplitude -- the direct
    wave is orders of magnitude stronger than a single scatterer's contribution, and
    the scattered field's own peak grows with the number/density of scatterers (their
    contributions add coherently along the specular direction). Callers decide how to
    scale/normalize for display; e.g. to compare several scatterer distributions on one
    color scale, normalize all of them by the same (shared) peak amplitude rather than
    each one by its own. This is an illustrative snapshot, not an amplitude-preserving
    simulation (see diffraction_stack_forward for that).

    Returns
    -------
    (p_direct, p_scatter) : each (nz, nx) float32, raw amplitude (not normalized).
    """
    xs, zs = source_position
    r_min = 0.5 * min(dx, dz)

    ix_grid, iz_grid = np.meshgrid(np.arange(nx), np.arange(nz))
    x_grid = ix_grid * dx
    z_grid = iz_grid * dz

    r_direct = np.maximum(np.hypot(x_grid - xs, z_grid - zs), r_min)
    p_direct = ricker(t_snap - r_direct / v0, fm) / r_direct

    p_scatter = np.zeros((nz, nx), dtype=np.float64)
    for xm, zm in scatterer_positions:
        r0 = max(np.hypot(xm - xs, zm - zs), r_min)
        r_scatter = np.maximum(np.hypot(x_grid - xm, z_grid - zm), r_min)
        p_scatter += ricker(t_snap - (r0 + r_scatter) / v0, fm) / (r0 * r_scatter)

    return p_direct.astype(np.float32), p_scatter.astype(np.float32)


# ==============================================================================
# Plotting
# ==============================================================================

# velocity model / migrated image and the seismic-record (shot gather) plots share
# the same width; the shot gather is drawn 1.3x taller.
FIGSIZE_MODEL = (5.4, 3.0)
FIGSIZE_SHOT_GATHER = (FIGSIZE_MODEL[0], FIGSIZE_MODEL[1] * 1.1)


def _source_position_list(source_position):
    if source_position is None:
        return []
    if len(source_position) == 2 and isinstance(source_position[0], (int, float, np.floating)):
        return [source_position]
    return list(source_position)


def plot_geometry_markers(
    ax,
    extent_km: list[float],
    source_position: tuple[float, float] | list[tuple[float, float]] | None = None,
    receiver_positions: list[tuple[float, float]] | None = None,
    scatterer_positions: list[tuple[float, float]] | None = None,
) -> None:
    """Overlay source (star), receiver(s) (triangle), and scatterer(s) (circle) on ax, in km.

    extent_km : [x0, x1, z1, z0] image extent (matplotlib imshow convention, z inverted),
        used to auto-expand the view so markers falling outside the image stay visible.
    """
    if scatterer_positions:
        xs = [p[0] / 1000.0 for p in scatterer_positions]
        zs = [p[1] / 1000.0 for p in scatterer_positions]
        ax.scatter(xs, zs, s=25, facecolors="none", edgecolors="k", linewidths=1.2,
                   marker="o", label="Scatterer", zorder=5)
    if receiver_positions:
        xr = [p[0] / 1000.0 for p in receiver_positions]
        zr = [p[1] / 1000.0 for p in receiver_positions]
        ax.scatter(xr, zr, s=40, facecolors="blue", edgecolors="k", linewidths=0.6,
                   marker="v", label="Receiver", zorder=5)
    sources = _source_position_list(source_position)
    if sources:
        xs = [p[0] / 1000.0 for p in sources]
        zs = [p[1] / 1000.0 for p in sources]
        ax.scatter(xs, zs, s=110,
                   facecolors="red", edgecolors="k", linewidths=0.6,
                   marker="*", label="Source", zorder=6)
    if sources or receiver_positions or scatterer_positions:
        ax.legend(loc="lower right", fontsize=7, framealpha=0.85)

    # auto-expand the view if any marker falls outside the image extent
    x0, x1, z1, z0 = extent_km
    all_x, all_z = [x0, x1], [z0, z1]
    for p in sources:
        all_x.append(p[0] / 1000.0)
        all_z.append(p[1] / 1000.0)
    for p in (receiver_positions or []) + (scatterer_positions or []):
        all_x.append(p[0] / 1000.0)
        all_z.append(p[1] / 1000.0)
    xmin, xmax = min(all_x), max(all_x)
    zmin, zmax = min(all_z), max(all_z)
    pad_x = 0.05 * (xmax - xmin or 1.0)
    pad_z = 0.05 * (zmax - zmin or 1.0)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(zmax + pad_z, zmin - pad_z)  # inverted: depth increases downward


def plot_model_2d(
    vel: np.ndarray,
    dx: float,
    dz: float,
    output_path: Path,
    scatterer_positions: list[tuple[float, float]] | None = None,
    source_position: tuple[float, float] | list[tuple[float, float]] | None = None,
    receiver_positions: list[tuple[float, float]] | None = None,
) -> None:
    nz, nx = vel.shape
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]  # km
    finite = vel[np.isfinite(vel)]
    vmin, vmax = np.percentile(finite, [1.0, 99.0])
    if np.isclose(vmin, vmax):
        vmin, vmax = finite.min() - 1.0, finite.max() + 1.0

    plt.figure(figsize=FIGSIZE_MODEL)
    image = plt.imshow(vel, cmap="gist_rainbow", interpolation="none", aspect="auto",
                        extent=extent, vmin=vmin, vmax=vmax)
    ax = plt.gca()
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    plot_geometry_markers(ax, extent, source_position, receiver_positions, scatterer_positions)
    plt.colorbar(image, label="Velocity (m/s)")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_migrated_image(
    m_mig: np.ndarray,
    dx: float,
    dz: float,
    output_path: Path,
    scatterer_positions: list[tuple[float, float]] | None = None,
    source_position: tuple[float, float] | list[tuple[float, float]] | None = None,
    receiver_positions: list[tuple[float, float]] | None = None,
    clip_scale: float = 0.8,
    label: str = "Amplitude",
    title: str | None = None,
    vmax: float | None = None,
    show_colorbar: bool = True,
    figsize: tuple[float, float] | None = None,
    cmap: str = "seismic",
) -> None:
    """clip_scale : fraction of the peak amplitude used as the color-scale clip
    (vmin/vmax); smaller values saturate the color scale sooner, boosting the
    visibility of weaker features at the cost of clipping the strongest ones.
    Ignored if vmax is given.

    vmax : explicit color-scale limit (plotted as [-vmax, vmax]), overriding
        clip_scale. Use this to share one fixed scale across several calls/figures
        (e.g. comparing snapshots of different amplitude) instead of each figure
        auto-scaling to its own peak.

    figsize : (width, height) in inches, overriding FIGSIZE_MODEL. Callers that want
        a figure size independent of the shared FIGSIZE_MODEL default (e.g. the
        wavefield-snapshot scripts) should pass their own constant here rather than
        editing FIGSIZE_MODEL, which every other plot_migrated_image/plot_model_2d
        caller still relies on."""
    nz, nx = m_mig.shape
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]  # km
    abs_max = vmax if vmax is not None else (np.max(np.abs(m_mig)) or 1.0) * clip_scale

    plt.figure(figsize=figsize or FIGSIZE_MODEL)
    image = plt.imshow(m_mig, cmap=cmap, interpolation="none", aspect="auto",
                        extent=extent, vmin=-abs_max, vmax=abs_max)
    ax = plt.gca()
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    plot_geometry_markers(ax, extent, source_position, receiver_positions, scatterer_positions)
    if title:
        ax.set_title(title, fontsize=9, pad=10)
    if show_colorbar:
        cbar = plt.colorbar(image, label=label)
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


def plot_shot_gather(data: np.ndarray, dt: float, receiver_positions: list[tuple[float, float]],
                      output_path: Path, t_min: float = 0.4,
                      clip_scale: float = 1.0,
                      cmap: str = "seismic") -> None:
    n_receivers, nt = data.shape
    time_axis = np.arange(nt) * dt

    plt.figure(figsize=FIGSIZE_SHOT_GATHER)
    if n_receivers == 1:
        # a single trace is much clearer as an amplitude-vs-time line plot
        plt.plot(time_axis, data[0], linewidth=1.2)
        ax = plt.gca()
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.axhline(0.0, color="gray", linewidth=0.8)
        ax.set_xlim(t_min, time_axis[-1])
        plt.title(f"Receiver at x={receiver_positions[0][0]/1000.0:.3f} km, "
                  f"z={receiver_positions[0][1]/1000.0:.3f} km")
    else:
        offsets = [p[0] / 1000.0 for p in receiver_positions]  # km
        extent = [offsets[0], offsets[-1], nt * dt, 0.0]
        abs_max = clip_scale * np.max(np.abs(data)) or 1.0
        image = plt.imshow(data.T, cmap=cmap, interpolation="none", aspect="auto",
                            extent=extent, vmin=-abs_max, vmax=abs_max)
        ax = plt.gca()
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Time (s)")
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.set_ylim(time_axis[-1], t_min)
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
