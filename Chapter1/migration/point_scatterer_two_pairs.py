#!/usr/bin/env python3
"""Test case: single source/receiver/scatterer, forward modelling + migration.

Source/receiver/scatterer positions are given as GRID-POINT indices (ix, iz)
and converted to physical meters internally via dx, dz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common import (
    diffraction_stack_adjoint,
    diffraction_stack_forward,
    grid_to_m,
    make_scatterer_model,
    plot_migrated_image,
    plot_model_2d,
    plot_shot_gather,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "point_scatterer_two_pairs"


def main() -> None:
    # ------------------------------------------------------------------
    # Acquisition / scatterer geometry -- grid-point indices (ix, iz), edit these
    # ------------------------------------------------------------------
    source_index = (50, 60)
    receiver_indices = [(150, 60), (100, 40)]
    scatterer_indices = [(100, 90)]
    scatterer_dv = [200.0]

    v0 = 2000.0            # homogeneous background velocity (m/s)
    dx, dz = 10.0, 10.0     # grid spacing (m) -- indices above are converted to meters via this

    source_position = grid_to_m(source_index, dx, dz)
    receiver_positions = [grid_to_m(idx, dx, dz) for idx in receiver_indices]
    scatterer_positions = [grid_to_m(idx, dx, dz) for idx in scatterer_indices]

    # ------------------------------------------------------------------
    # Model grid
    # ------------------------------------------------------------------
    nx, nz = 201, 101

    vel = make_scatterer_model(nx, nz, dx, dz, v0, scatterer_positions, scatterer_dv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vel.astype(np.float32).tofile(OUTPUT_DIR / f"scatterer_vel_{nx}_{nz}.bin")
    plot_model_2d(vel, dx, dz, OUTPUT_DIR / "scatterer_model", scatterer_positions,
                  source_position, receiver_positions)
    print(f"model shape (nz, nx) = {vel.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Source wavelet / recording time sampling
    # ------------------------------------------------------------------
    fm = 20.0     # peak frequency (Hz)
    dt = 0.001    # time sampling (s)

    # analytical diffraction traveltime for this source-scatterer-receiver triple,
    # used both as a sanity check and to size the recording window
    xs, zs = source_position
    xr, zr = receiver_positions[0]
    xm, zm = scatterer_positions[0]
    r_s = np.hypot(xm - xs, zm - zs)
    r_r = np.hypot(xm - xr, zm - zr)
    tau_expected = (r_s + r_r) / v0
    print(f"analytical check: r_s={r_s:.3f} m, r_r={r_r:.3f} m, tau_expected={tau_expected:.4f} s")

    nt = int(round(tau_expected / dt)) + 600  # enough samples to cover the arrival with margin

    print(f"source at index {source_index} = {source_position} m, "
          f"receiver at index {receiver_indices[0]} = {receiver_positions[0]} m, "
          f"scatterer at index {scatterer_indices[0]} = {scatterer_positions[0]} m, "
          f"wavelet: fm={fm} Hz, dt={dt} s, nt={nt}")

    # ------------------------------------------------------------------
    # Forward modelling: d(x_r, x_s, t) = sum_x A f[t-tau] m(x)
    # ------------------------------------------------------------------
    m = vel - v0
    data = diffraction_stack_forward(m, dx, dz, v0, source_position, receiver_positions, fm, dt, nt)
    data.tofile(OUTPUT_DIR / f"shot_gather_{len(receiver_positions)}_{nt}.bin")
    plot_shot_gather(data, dt, receiver_positions, OUTPUT_DIR / "shot_gather")
    print(f"shot gather shape (n_receivers, nt) = {data.shape}, saved to {OUTPUT_DIR}")

    peak_time = np.argmax(np.abs(data[0])) * dt
    print(f"observed peak arrival time in the trace: {peak_time:.4f} s (expected {tau_expected:.4f} s)")

    # ------------------------------------------------------------------
    # Migration (adjoint): m_mig(x) = sum_r A d_obs|_{t=tau}
    # ------------------------------------------------------------------
    m_mig = diffraction_stack_adjoint(data, dx, dz, nx, nz, v0, source_position, receiver_positions, dt)
    m_mig.tofile(OUTPUT_DIR / f"migrated_image_{nx}_{nz}.bin")
    plot_migrated_image(m_mig, dx, dz, OUTPUT_DIR / "migrated_image", scatterer_positions,
                         source_position, receiver_positions)
    print(f"migrated image shape (nz, nx) = {m_mig.shape}, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
