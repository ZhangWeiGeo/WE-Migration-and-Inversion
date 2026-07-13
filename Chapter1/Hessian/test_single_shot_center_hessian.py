#!/usr/bin/env python3
"""Small explicit Hessian test for one centered source and surface receivers.

This script forms both
    H_exact = L.T @ L
where L is the band-limited diffraction-stack forward matrix and L.T is its exact
adjoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hessian_common import (
    HessianModel,
    build_exact_hessian_from_autocorrelation,
    numerical_rank_from_hessian,
    plot_eigenvalue_spectrum,
    plot_hessian_matrix,
    plot_model_image,
    point_spread_function,
    surface_receivers,
    surface_sources,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "single_shot_center_hessian"


model = HessianModel(
    nx=128,
    nz=64,
    dx=10.0,
    dz=10.0,
    v0=2000.0,
    fm=20.0,
    dt=0.001,
    nt=1200,
)
source_positions = surface_sources(model.nx, model.dx, n_sources=1)
receiver_positions = surface_receivers(model.nx, model.dx)
scatterer_positions = [((model.nx - 1) * model.dx / 2.0, 0.5 * (model.nz - 1) * model.dz)]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("Building exact Hessian from precomputed source autocorrelation ...", flush=True)
H_exact = build_exact_hessian_from_autocorrelation(model, source_positions, receiver_positions)
H_exact.astype(np.float32).tofile(OUTPUT_DIR / f"hessian_exact_{model.nm}_{model.nm}.bin")







rank_exact, eig_exact = numerical_rank_from_hessian(H_exact, eps=1e-6)
print(f"rank_1e-6(H_exact) = {rank_exact} / {model.nm}", flush=True)

diagonal_exact = np.diag(H_exact).reshape(model.nz, model.nx)
psf_exact = point_spread_function(
    H_exact, model.nx, model.nz, scatterer_positions[0][0], scatterer_positions[0][1], model.dx, model.dz
)



plot_hessian_matrix(H_exact, OUTPUT_DIR / "hessian1", "Hessian matrix")


plot_hessian_matrix(H_exact[2000:3000,2000:3000], OUTPUT_DIR / "hessian2", "Zoomed view of Hessian matrix")


plot_model_image(
    diagonal_exact,
    model,
    OUTPUT_DIR / "hessian_exact_diagonal_illumination",
    "Diagonal illumination of exact Hessian",
    label="Diagonal amplitude",
    source_positions=source_positions,
    receiver_positions=receiver_positions,
    scatterer_positions=scatterer_positions,
    clip_scale=1.0,
    cmap="viridis",
)


plot_model_image(
    psf_exact,
    model,
    OUTPUT_DIR / "psf_exact_center_scatterer",
    "PSF: exact Hessian column at center scatterer",
    clip_scale=1.0,
    source_positions=source_positions,
    receiver_positions=receiver_positions,
    scatterer_positions=scatterer_positions,
)
plot_eigenvalue_spectrum(eig_exact, OUTPUT_DIR / "hessian_exact_eigenvalue_spectrum",
                         "Normalized eigenvalues of H_exact")
print(f"plots and matrices saved to {OUTPUT_DIR}", flush=True)
