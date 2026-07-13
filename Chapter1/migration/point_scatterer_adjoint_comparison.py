#!/usr/bin/env python3
"""Demo: same single-scatterer / full-receiver-array setup as the centered-source
single-shot example, but
comparing two migration (adjoint) operators applied to the same shot gather:

  - diffraction_stack_adjoint       : delta-function approximation -- samples the data
                                       directly at t=tau, ignoring the source wavelet's
                                       shape (what the kinematic migration example uses).
  - diffraction_stack_adjoint_exact : the exact adjoint of diffraction_stack_forward --
                                       correlates each trace with the same band-limited
                                       Ricker wavelet used in the forward model, and
                                       passes the dot-product test to numerical precision.

Both migrated images are saved, and two single-trace profiles through the scatterer
are extracted from each -- a vertical (depth) profile and a horizontal (distance)
profile -- normalized by their own peak amplitude and plotted with position on the
x-axis, to compare the two operators' focusing directly.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import (
    diffraction_stack_adjoint,
    diffraction_stack_adjoint_exact,
    diffraction_stack_forward,
    make_scatterer_model,
    plot_migrated_image,
    plot_model_2d,
    plot_shot_gather,
    ricker_wavelet,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "point_scatterer_adjoint_comparison"


def main() -> None:
    # ------------------------------------------------------------------
    # Model parameters -- same as the centered-source single-shot example.
    # ------------------------------------------------------------------
    nx, nz = 201, 101
    dx, dz = 10.0, 10.0    # grid spacing (m)
    v0 = 2000.0            # homogeneous background velocity (m/s)

    scatterer_positions = [(1000.0, 500.0)]
    scatterer_dv = [200.0]

    source_position = (1000.0, 0.0)
    receiver_positions = [(x, 0.0) for x in np.arange(0.0, nx * dx, dx)]

    vel = make_scatterer_model(nx, nz, dx, dz, v0, scatterer_positions, scatterer_dv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vel.astype(np.float32).tofile(OUTPUT_DIR / f"scatterer_vel_{nx}_{nz}.bin")
    plot_model_2d(vel, dx, dz, OUTPUT_DIR / "scatterer_model", scatterer_positions,
                  source_position, receiver_positions)
    print(f"model shape (nz, nx) = {vel.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Source wavelet / forward modelling -- identical to the centered-source example.
    # ------------------------------------------------------------------
    fm = 20.0     # peak frequency (Hz)
    dt = 0.001    # time sampling (s)
    nt = 1200     # number of time samples
    wavelet = ricker_wavelet(fm, dt, nt)

    print(f"source at {source_position}, {len(receiver_positions)} receivers, "
          f"wavelet: fm={fm} Hz, dt={dt} s, nt={nt}")

    m = vel - v0
    data = diffraction_stack_forward(m, dx, dz, v0, source_position, receiver_positions, fm, dt, nt)
    data.tofile(OUTPUT_DIR / f"shot_gather_{len(receiver_positions)}_{nt}.bin")
    plot_shot_gather(data, dt, receiver_positions, OUTPUT_DIR / "shot_gather")
    print(f"shot gather shape (n_receivers, nt) = {data.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Migration 1: delta-function-approximation adjoint.
    # ------------------------------------------------------------------
    m_mig_approx = diffraction_stack_adjoint(data, dx, dz, nx, nz, v0, source_position, receiver_positions, dt)
    m_mig_approx.tofile(OUTPUT_DIR / f"migrated_image_approx_{nx}_{nz}.bin")
    plot_migrated_image(m_mig_approx, dx, dz, OUTPUT_DIR / "migrated_image_approx", scatterer_positions,
                         source_position, receiver_positions, label="Migrated amplitude (delta approx.)")
    print(f"[Diffraction-stack migration] migrated image shape (nz, nx) = {m_mig_approx.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Migration 2: exact adjoint (correlates with the same Ricker wavelet as forward)
    # ------------------------------------------------------------------
    m_mig_exact = diffraction_stack_adjoint_exact(
        data, dx, dz, nx, nz, v0, source_position, receiver_positions, fm, dt)
    m_mig_exact.tofile(OUTPUT_DIR / f"migrated_image_exact_{nx}_{nz}.bin")
    plot_migrated_image(m_mig_exact, dx, dz, OUTPUT_DIR / "migrated_image_exact", scatterer_positions,
                         source_position, receiver_positions, label="Migrated amplitude (exact adjoint)")
    print(f"[exact adjoint] migrated image shape (nz, nx) = {m_mig_exact.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Single-trace comparisons: vertical (depth) profile through the scatterer's x
    # position, and horizontal (distance) profile through the scatterer's z position.
    # Each trace is normalized by its own peak amplitude (the two operators are not on
    # the same absolute amplitude scale, see the ratio printed after the forward run)
    # and plotted with position on the x-axis and normalized amplitude on the y-axis.
    # ------------------------------------------------------------------
    def normalize(trace: np.ndarray) -> np.ndarray:
        peak = np.max(np.abs(trace)) or 1.0
        return trace / peak

    xm, zm = scatterer_positions[0]
    ix_scatterer = int(round(xm / dx))
    iz_scatterer = int(round(zm / dz))
    z_extent_km = nz * dz / 1000.0  # 1.01 km for nz=101, dz=10 m

    depth_axis = np.arange(nz) * dz / 1000.0  # km
    vert_approx = normalize(m_mig_approx[:, ix_scatterer])
    vert_exact = normalize(m_mig_exact[:, ix_scatterer])

    plt.figure(figsize=(4.2, 2.6))
    plt.plot(depth_axis, vert_approx, color="black", linewidth=1.4, label="Diffraction-stack migration")
    plt.plot(depth_axis, vert_exact, color="#D55E00", linewidth=1.4, linestyle="--", label="Exact adjoint operator")
    ax = plt.gca()
    ax.axvline(zm / 1000.0, color="0.65", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Depth (km)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_xlim(0.2, 0.8)
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, fontsize=6, loc="upper right", borderaxespad=0.8)
    plt.tight_layout()
    vert_path = OUTPUT_DIR / "trace_vertical_comparison"
    plt.savefig(vert_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(vert_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"vertical trace comparison (x={xm:.0f} m, z=0..{z_extent_km:.2f} km) saved to {OUTPUT_DIR}")

    x_axis = np.arange(nx) * dx / 1000.0  # km
    horiz_approx = normalize(m_mig_approx[iz_scatterer, :])
    horiz_exact = normalize(m_mig_exact[iz_scatterer, :])

    plt.figure(figsize=(4.2, 2.6))
    plt.plot(x_axis, horiz_approx, color="black", linewidth=1.4, label="Diffraction-stack migration")
    plt.plot(x_axis, horiz_exact, color="#D55E00", linewidth=1.4, linestyle="--", label="Exact adjoint operator")
    ax = plt.gca()
    ax.axvline(xm / 1000.0, color="0.65", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_xlim(0.6, 1.4)
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, fontsize=6, loc="upper right", borderaxespad=0.8)
    plt.tight_layout()
    horiz_path = OUTPUT_DIR / "trace_horizontal_comparison"
    plt.savefig(horiz_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(horiz_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"horizontal trace comparison (z={zm:.0f} m, x=0.5..1.5 km) saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
