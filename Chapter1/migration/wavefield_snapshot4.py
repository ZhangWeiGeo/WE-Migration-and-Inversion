#!/usr/bin/env python3
"""Demo: wavefield snapshot with a dense/continuous line of scatterers (one per grid
cell) spanning the model center -- shows only the singly-scattered waves radiated by
the scatterers once the (unplotted) direct wave from a surface source reaches each
of them; the dense line acts as a continuous reflecting interface.

This is the fourth of four progressively denser scatterer distributions
(wavefield_snapshot1..4.py: 1 point -> 9 points -> sparse line -> dense/continuous
line). Each figure is normalized by its OWN peak amplitude, then plotted on the same
fixed color scale and without a colorbar -- so all four look like clean, comparably
saturated wavefronts regardless of the (very different) underlying scattered-wave
amplitude.

Source is at the surface (z=0), centered in x. See common.wavefield_snapshot for the
underlying physics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common import diffraction_stack_forward, make_scatterer_model, plot_migrated_image, plot_shot_gather, wavefield_snapshot

OUTPUT_DIR = Path(__file__).resolve().parent / "snapshot4"

# fixed color-scale limit shared by wavefield_snapshot1..4.py, applied AFTER each
# figure is normalized by its own peak (so it's the same fraction-of-own-peak clip
# for every figure, not a shared absolute amplitude)
FIXED_VMAX = 0.5

# figure size (inches) for this script only -- independent of common.FIGSIZE_MODEL,
# which every other plot_migrated_image/plot_model_2d caller in this repo still uses
FIGSIZE_SNAPSHOT = (5.4, 3.3)


def main() -> None:
    # ------------------------------------------------------------------
    # Model / geometry -- edit these
    # ------------------------------------------------------------------
    nx, nz = 201, 101
    dx, dz = 10.0, 10.0   # grid spacing (m)
    v0 = 2000.0           # homogeneous background velocity (m/s)

    x_mid = (nx - 1) * dx / 2.0
    z_mid = (nz - 1) * dz / 2.0
    source_position = (x_mid, 0.0)   # surface source, centered in x
    receiver_positions = [(x, 0.0) for x in np.arange(0.0, nx * dx, dx)]

    x_start, x_end = 2.0 * dx, (nx - 3) * dx
    scatterer_positions = [(x, z_mid) for x in np.arange(x_start, x_end + dx, dx)]
    scatterer_dv = [200.0] * len(scatterer_positions)

    fm = 20.0       # source peak frequency (Hz)
    dt = 0.001      # recording time sampling (s)
    nt = 1200       # number of recording time samples
    t_snap = 0.45   # snapshot time (s)

    print(f"source at {source_position} m, {len(scatterer_positions)} scatterers along "
          f"z={z_mid} m, v0={v0} m/s, fm={fm} Hz, t_snap={t_snap} s")

    # ------------------------------------------------------------------
    # Wavefield snapshot: singly-scattered wave only (no direct/transmitted wave),
    # normalized by its own peak amplitude
    # ------------------------------------------------------------------
    _, p_scatter = wavefield_snapshot(nx, nz, dx, dz, v0, source_position, scatterer_positions, fm, t_snap)
    own_peak = np.max(np.abs(p_scatter)) or 1.0
    scatter_norm = (p_scatter / own_peak).astype(np.float32)

    tag = f"{t_snap:.2f}".replace(".", "p")  # dot-free tag: with_suffix() would mangle "t0.45"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scatter_norm.tofile(OUTPUT_DIR / f"wavefield_snapshot_continuous_{nx}_{nz}_t{tag}.bin")
    plot_migrated_image(
        scatter_norm, dx, dz, OUTPUT_DIR / f"wavefield_snapshot_t{tag}",
        scatterer_positions=scatterer_positions,
        source_position=source_position,
        vmax=FIXED_VMAX,
        show_colorbar=False,
        figsize=FIGSIZE_SNAPSHOT,
    )
    print(f"wavefield snapshot shape (nz, nx) = {scatter_norm.shape}, saved to {OUTPUT_DIR}")

    vel = make_scatterer_model(nx, nz, dx, dz, v0, scatterer_positions, scatterer_dv)
    data = diffraction_stack_forward(vel - v0, dx, dz, v0, source_position, receiver_positions, fm, dt, nt)
    data.tofile(OUTPUT_DIR / f"shot_gather_{len(receiver_positions)}_{nt}.bin")
    plot_shot_gather(data, dt, receiver_positions, OUTPUT_DIR / "shot_gather")
    print(f"shot gather shape (n_receivers, nt) = {data.shape}, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
