#!/usr/bin/env python3
"""Demo: forward modelling and migration for a continuous reflector layer, built as a
dense line of point scatterers (one per grid cell) at a single depth -- the same idea
used for the continuous-scatterer wavefield snapshots (wavefield_snapshot4.py), now
carried through the full diffraction-stack forward + migration pipeline instead of a
single time-snapshot.

Companion code for the diffraction-stack modelling/migration derivation in Chapter 1
(single scatterer -> two scatterers -> distributed/continuous scattering model).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common import (
    diffraction_stack_adjoint,
    diffraction_stack_forward,
    make_scatterer_model,
    plot_migrated_image,
    plot_model_2d,
    plot_shot_gather,
    ricker_wavelet,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "horizontal_reflector_single_shot"


def main() -> None:
    # ------------------------------------------------------------------
    # Model parameters -- edit these
    # ------------------------------------------------------------------
    nx, nz = 201, 101
    dx, dz = 10.0, 10.0    # grid spacing (m)
    v0 = 2000.0            # homogeneous background velocity (m/s)

    # continuous reflector layer: one point scatterer per grid cell along a single
    # depth, spanning the interior of the model -- approximates a flat reflecting
    # interface as a dense distribution of point diffractors (Huygens' principle)
    z_reflector = 500.0
    x_start, x_end = 2.0 * dx, (nx - 3) * dx
    scatterer_positions = [(x, z_reflector) for x in np.arange(x_start, x_end + dx, dx)]
    scatterer_dv = [1.0] * len(scatterer_positions)

    # ------------------------------------------------------------------
    # Acquisition geometry -- set your own source/receiver positions
    # ------------------------------------------------------------------
    source_position = (1000.0, 0.0)          # (x, z) in meters
    receiver_positions = [(x, 0.0) for x in np.arange(0.0, nx * dx, dx)]

    vel = make_scatterer_model(nx, nz, dx, dz, v0, scatterer_positions, scatterer_dv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vel.astype(np.float32).tofile(OUTPUT_DIR / f"reflector_vel_{nx}_{nz}.bin")
    plot_model_2d(vel, dx, dz, OUTPUT_DIR / "reflector_model", scatterer_positions,
                  source_position, receiver_positions)
    print(f"model shape (nz, nx) = {vel.shape}, {len(scatterer_positions)} scatterers "
          f"along z={z_reflector} m, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Source wavelet
    # ------------------------------------------------------------------
    fm = 20.0     # peak frequency (Hz)
    dt = 0.001    # time sampling (s)
    nt = 1200     # number of time samples
    wavelet = ricker_wavelet(fm, dt, nt)

    print(f"source at {source_position}, {len(receiver_positions)} receivers, "
          f"wavelet: fm={fm} Hz, dt={dt} s, nt={nt}")

    # ------------------------------------------------------------------
    # Diffraction-stack forward modelling: d(x_r, x_s, t) = sum_x A f[t-tau] m(x)
    # scattering-strength model m(x) is the velocity perturbation from v0. Summed
    # coherently over the dense reflector line, this produces the familiar reflection
    # event (not an isolated diffraction hyperbola) in the shot gather.
    # ------------------------------------------------------------------
    m = vel - v0
    data = diffraction_stack_forward(m, dx, dz, v0, source_position, receiver_positions, fm, dt, nt)
    data.tofile(OUTPUT_DIR / f"shot_gather_{len(receiver_positions)}_{nt}.bin")
    plot_shot_gather(data, dt, receiver_positions, OUTPUT_DIR / "shot_gather")
    print(f"shot gather shape (n_receivers, nt) = {data.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Diffraction-stack migration (adjoint): m_mig(x) = sum_r A d_obs|_{t=tau}
    # ------------------------------------------------------------------
    m_mig = diffraction_stack_adjoint(data, dx, dz, nx, nz, v0, source_position, receiver_positions, dt)
    m_mig.tofile(OUTPUT_DIR / f"migrated_image_{nx}_{nz}.bin")
    plot_migrated_image(m_mig, dx, dz, OUTPUT_DIR / "migrated_image",
                         source_position=source_position, receiver_positions=receiver_positions)
    print(f"migrated image shape (nz, nx) = {m_mig.shape}, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
