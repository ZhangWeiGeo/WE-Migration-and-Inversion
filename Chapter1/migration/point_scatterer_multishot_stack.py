#!/usr/bin/env python3
"""Demo: homogeneous-background 2D velocity model with a point scatterer,
five-shot diffraction-stack forward modelling, and conventional adjoint migration.

Companion code for the diffraction-stack modelling/migration derivation in
Chapter 1 (single scatterer -> two scatterers -> distributed scattering model).
Migration is implemented with the delta-wavelet approximation, i.e. by sampling
each trace at the source--image-point--receiver traveltime.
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
)

OUTPUT_DIR = Path(__file__).resolve().parent / "point_scatterer_multishot_stack"


def main() -> None:
    # ------------------------------------------------------------------
    # Model parameters -- edit these
    # ------------------------------------------------------------------
    nx, nz = 201, 101
    dx, dz = 10.0, 10.0    # grid spacing (m)
    v0 = 2000.0            # homogeneous background velocity (m/s)

    # point scatterers: (x, z) in meters
    scatterer_positions = [
        (1000.0, 500.0),
    ]
    scatterer_dv = [200.0]

    # ------------------------------------------------------------------
    # Acquisition geometry -- set your own source/receiver positions
    # ------------------------------------------------------------------
    source_positions = [
        (500.0, 0.0),
        (750.0, 0.0),
        (1000.0, 0.0),
        (1250.0, 0.0),
        (1500.0, 0.0),
    ]                                       # (x, z) in meters
    receiver_positions = [(x, 0.0) for x in np.arange(0.0, nx * dx, dx)]

    vel = make_scatterer_model(nx, nz, dx, dz, v0, scatterer_positions, scatterer_dv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vel.astype(np.float32).tofile(OUTPUT_DIR / f"scatterer_vel_{nx}_{nz}.bin")
    plot_model_2d(vel, dx, dz, OUTPUT_DIR / "scatterer_model", scatterer_positions,
                  source_positions, receiver_positions)
    print(f"model shape (nz, nx) = {vel.shape}, saved to {OUTPUT_DIR}")

    # ------------------------------------------------------------------
    # Source wavelet
    # ------------------------------------------------------------------
    fm = 20.0     # peak frequency (Hz)
    dt = 0.001    # time sampling (s)
    nt = 1200     # number of time samples

    print(f"sources at {source_positions}, {len(receiver_positions)} receivers, "
          f"wavelet: fm={fm} Hz, dt={dt} s, nt={nt}")

    # ------------------------------------------------------------------
    # Five-shot diffraction-stack forward modelling and conventional adjoint migration.
    # For each source:
    #   d(x_r, x_s, t) = sum_x A f[t-tau] m(x)
    #   m_mig(x; x_s) = sum_r A d_obs|_{t=tau}
    # The migration step uses the delta-wavelet approximation: the band-limited
    # source wavelet is treated as a delta function in the adjoint, so the data
    # are sampled directly at t=tau.
    # The final stacked image is the sum of the five single-shot conventional
    # adjoint migration responses for this acquisition.
    # A second stacked image is also saved after summing only the first three shots.
    # ------------------------------------------------------------------
    m = vel - v0
    all_data = []
    migrated_stack_first3 = np.zeros((nz, nx), dtype=np.float32)
    migrated_stack = np.zeros((nz, nx), dtype=np.float32)

    for ishot, source_position in enumerate(source_positions, start=1):
        data = diffraction_stack_forward(
            m, dx, dz, v0, source_position, receiver_positions, fm, dt, nt
        )
        all_data.append(data)
        data.tofile(OUTPUT_DIR / f"shot_gather_shot{ishot:02d}_{len(receiver_positions)}_{nt}.bin")
        plot_shot_gather(data, dt, receiver_positions, OUTPUT_DIR / f"shot_gather_shot{ishot:02d}")
        print(f"[shot {ishot}] source at {source_position}, shot gather shape = {data.shape}")

        m_mig = diffraction_stack_adjoint(
            data, dx, dz, nx, nz, v0, source_position, receiver_positions, dt
        )
        migrated_stack += m_mig
        if ishot <= 3:
            migrated_stack_first3 += m_mig
        m_mig.tofile(OUTPUT_DIR / f"migrated_image_shot{ishot:02d}_{nx}_{nz}.bin")
        plot_migrated_image(
            m_mig, dx, dz, OUTPUT_DIR / f"migrated_image_shot{ishot:02d}",
            scatterer_positions, source_position, receiver_positions,
            label="Amplitude", clip_scale=0.8,
        )
        print(f"[shot {ishot}] conventional delta-wavelet adjoint image shape = {m_mig.shape}")

    all_data_array = np.stack(all_data, axis=0).astype(np.float32)
    all_data_array.tofile(
        OUTPUT_DIR / f"shot_gathers_{len(source_positions)}_{len(receiver_positions)}_{nt}.bin"
    )

    migrated_stack_first3.tofile(OUTPUT_DIR / f"migrated_image_stack_first3_{nx}_{nz}.bin")
    plot_migrated_image(
        migrated_stack_first3, dx, dz, OUTPUT_DIR / "migrated_image_stack_first3",
        scatterer_positions, source_positions[:3], receiver_positions,
        label="Amplitude", clip_scale=0.8,
    )

    migrated_stack.tofile(OUTPUT_DIR / f"migrated_image_stack_{nx}_{nz}.bin")
    plot_migrated_image(
        migrated_stack, dx, dz, OUTPUT_DIR / "migrated_image_stack",
        scatterer_positions, source_positions, receiver_positions,
        label="Amplitude", clip_scale=0.8,
    )
    print(f"stacked shot gathers shape (n_shots, n_receivers, nt) = {all_data_array.shape}")
    print(f"first-three-shot conventional adjoint stack shape (nz, nx) = {migrated_stack_first3.shape}")
    print(f"five-shot conventional adjoint stack shape (nz, nx) = {migrated_stack.shape}, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
