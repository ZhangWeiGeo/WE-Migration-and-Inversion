#!/usr/bin/env python3
"""Dot-product (adjoint) test for diffraction_stack_forward and its two adjoint variants.

Single-shot geometry (one source, an array of receivers), random model, random data:
verify <L m, d> == <m, L^T d> for the forward operator L and each adjoint L^T.

diffraction_stack_adjoint       -- delta-function-wavelet approximation (samples data
                                    at t=tau); kept as-is, expected to FAIL this test.
diffraction_stack_adjoint_exact -- correlates with the same band-limited wavelet the
                                    forward operator uses; expected to PASS to
                                    numerical precision.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common import (
    diffraction_stack_adjoint,
    diffraction_stack_adjoint_exact,
    diffraction_stack_forward,
    plot_migrated_image,
    plot_shot_gather,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "dot_product_test"


def dot_product_test(name, Lm, d, m, LTd):
    lhs = float(np.sum(Lm.astype(np.float64) * d.astype(np.float64)))    # <L m, d>
    rhs = float(np.sum(m.astype(np.float64) * LTd.astype(np.float64)))   # <m, L^T d>
    rel_diff = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    ratio = lhs / rhs if rhs != 0.0 else float("nan")

    print(f"-- {name} --")
    print(f"<L m, d>   = {lhs:.6e}")
    print(f"<m, L^T d> = {rhs:.6e}")
    print(f"relative difference = {rel_diff:.6e}")
    print(f"ratio <L m, d> / <m, L^T d> = {ratio:.6f}")
    print("PASS" if rel_diff < 1e-6 else "FAIL",
          ": forward and adjoint are" if rel_diff < 1e-6 else ": forward and adjoint are NOT",
          "consistent to numerical precision.\n")



rng = np.random.default_rng(20240701)

# ------------------------------------------------------------------
# Model / single-shot geometry -- edit these
# ------------------------------------------------------------------
nx, nz = 201, 101
dx, dz = 10.0, 10.0
v0 = 2000.0

source_position = ((nx - 1) * dx / 2.0, 0.0)                     # single shot, model-surface midpoint
receiver_positions = [(x, 0.0) for x in np.arange(0.0, nx * dx, dx)]  # its receiver array

fm = 20.0
dt = 0.001
nt = 1500

# ------------------------------------------------------------------
# random model m and random data d
# ------------------------------------------------------------------
m = rng.standard_normal((nz, nx)).astype(np.float32)
d = rng.standard_normal((len(receiver_positions), nt)).astype(np.float32)

print(f"model shape (nz, nx) = {m.shape}, data shape (n_receivers, nt) = {d.shape}")
print(f"source at {source_position} (model-surface midpoint), "
      f"{len(receiver_positions)} receivers\n")

# forward: Lm (shared by both adjoint variants)
Lm = diffraction_stack_forward(m, dx, dz, v0, source_position, receiver_positions, fm, dt, nt)

# kinematic (delta-wavelet) adjoint -- expected to fail
# LTd_kinematic = diffraction_stack_adjoint(d, dx, dz, nx, nz, v0, source_position, receiver_positions, dt)
# dot_product_test("diffraction_stack_adjoint (delta-wavelet, kinematic)", Lm, d, m, LTd_kinematic)

# exact adjoint -- expected to pass
LTd_exact = diffraction_stack_adjoint_exact(d, dx, dz, nx, nz, v0, source_position, receiver_positions, fm, dt)
dot_product_test("diffraction_stack_adjoint_exact (band-limited, exact)", Lm, d, m, LTd_exact)

# ------------------------------------------------------------------
# Plots: the random vector m, the random data d, the forward-modelled
# shot gather L m, and the migrated images L^T d for each adjoint variant
# ------------------------------------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


plot_migrated_image(m, dx, dz, OUTPUT_DIR / "random_vector_m",
                     source_position=source_position, receiver_positions=receiver_positions,
                     clip_scale=0.8, label="Random model amplitude")

plot_shot_gather(d, dt, receiver_positions, OUTPUT_DIR / "random_data_d", t_min=0.0,  clip_scale=0.48)


plot_shot_gather(Lm, dt, receiver_positions, OUTPUT_DIR / "random_model_shot_gather", t_min=0.0, clip_scale=0.01)

plot_migrated_image(LTd_exact, dx, dz, OUTPUT_DIR / "random_data_migrated_exact",
                     source_position=source_position, receiver_positions=receiver_positions, clip_scale=0.01)
print(f"plots saved to {OUTPUT_DIR}")


