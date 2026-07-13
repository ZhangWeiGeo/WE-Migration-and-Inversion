#!/usr/bin/env python3
"""Horizontal-reflector Hessian inverse test.

Workflow:
1. compute the exact Hessian for three surface sources and surface receivers;
2. forward model horizontal reflector shot gathers;
3. migrate the clean and noisy data with the exact adjoint;
4. compute the eigendecomposition H = V Lambda V.T;
5. apply (H + lambda I)^(-1) by spectral filtering for lambda=maxeig/10 and maxeig/100;
6. plot the inversion PSF at the center image point.

This script follows the direct, top-level style of test_single_shot_center_hessian.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

MIGRATION_DIR = Path(__file__).resolve().parents[1] / "migration"
if str(MIGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(MIGRATION_DIR))

from common import diffraction_stack_adjoint_exact, diffraction_stack_forward, plot_shot_gather  # noqa: E402
from hessian_common import (  # noqa: E402
    HessianModel,
    build_exact_hessian_from_autocorrelation,
    plot_model_image,
    plot_resolution_function_row,
    surface_receivers,
    surface_sources,
)


N_SOURCES = 8
OUTPUT_DIR = Path(__file__).resolve().parent / f"hessian_inverse1_{N_SOURCES}shots"


def make_horizontal_reflector(model: HessianModel, depth_m: float, amplitude: float) -> np.ndarray:
    m = np.zeros((model.nz, model.nx), dtype=np.float32)
    iz = int(round(depth_m / model.dz))
    if not (0 <= iz < model.nz):
        raise ValueError(f"reflector depth {depth_m} m is outside the model")
    m[iz, :] = amplitude
    return m


def add_noise_snr(data: np.ndarray, snr_db: float, seed: int = 20240708) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(data.shape).astype(np.float32)
    signal_power = float(np.mean(data.astype(np.float64) ** 2))
    noise_power = float(np.mean(noise.astype(np.float64) ** 2))
    scale = np.sqrt(signal_power / (10.0 ** (snr_db / 10.0)) / max(noise_power, 1e-30))
    return data + (scale * noise).astype(np.float32)


def damped_inverse_from_eigendecomp(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    rhs: np.ndarray,
    damping: float,
) -> np.ndarray:
    coefficients = eigvecs.T @ rhs.astype(eigvecs.dtype, copy=False)
    coefficients /= eigvals + damping
    return eigvecs @ coefficients


def inversion_psf_from_eigendecomp(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    center_index: int,
    damping: float,
) -> np.ndarray:
    filter_factor = eigvals / (eigvals + damping)
    return eigvecs @ (filter_factor * eigvecs[center_index, :])


def save_image(
    image: np.ndarray,
    model: HessianModel,
    name: str,
    source_positions: list[tuple[float, float]],
    receiver_positions: list[tuple[float, float]],
    clip_scale: float = 1.0,
    cmap: str = "seismic",
    label: str = "Amplitude",
    vertical_tick_count: int | None = None,
    symmetric_color: bool = True,
) -> None:
    plot_model_image(
        image.reshape(model.nz, model.nx),
        model,
        OUTPUT_DIR / name,
        "",
        label=label,
        source_positions=source_positions,
        receiver_positions=receiver_positions,
        scatterer_positions=None,
        clip_scale=clip_scale,
        cmap=cmap,
        vertical_tick_count=vertical_tick_count,
        symmetric_color=symmetric_color,
    )


model = HessianModel(
    nx=128,
    nz=64,
    dx=10.0,
    dz=10.0,
    v0=2000.0,
    fm=20.0,
    dt=0.001,
    nt=1100,
)
source_positions = surface_sources(model.nx, model.dx, n_sources=N_SOURCES)
receiver_positions = surface_receivers(model.nx, model.dx)

z_reflector = 320.0
reflector_amplitude = 1.0
snr_db = 1.0
IMAGE_CLIP_SCALE = 1.0
IMAGE_VERTICAL_TICK_COUNT: int | None = None

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




'''step 1:'''
print("Building exact Hessian from precomputed source autocorrelation ...", flush=True)
H = build_exact_hessian_from_autocorrelation(model, source_positions, receiver_positions, dtype=np.float32)
H.tofile(OUTPUT_DIR / f"hessian_exact_{model.nm}_{model.nm}.bin")






illumination = np.diag(H).copy()
illumination.tofile(OUTPUT_DIR / f"hessian_illumination_diagonal_{model.nx}_{model.nz}.bin")
save_image(
    illumination,
    model,
    "hessian_illumination_diagonal",
    source_positions,
    receiver_positions,
    clip_scale=0.00001,
    cmap="seismic",
    label="Illumination",
    vertical_tick_count=IMAGE_VERTICAL_TICK_COUNT,
    symmetric_color=False,
)









'''step 2:'''
print("Forward modelling horizontal-reflector data ...", flush=True)
m_ref = make_horizontal_reflector(model, z_reflector, reflector_amplitude)
data = np.stack([
    diffraction_stack_forward(
        m_ref,
        model.dx,
        model.dz,
        model.v0,
        source_position,
        receiver_positions,
        model.fm,
        model.dt,
        model.nt,
    )
    for source_position in source_positions
])
data.tofile(OUTPUT_DIR / f"horizontal_reflector_shot_gathers_{len(source_positions)}_{len(receiver_positions)}_{model.nt}.bin")
for isrc, source_position in enumerate(source_positions):
    plot_shot_gather(
        data[isrc],
        model.dt,
        receiver_positions,
        OUTPUT_DIR / f"horizontal_reflector_shot_gather_src_{isrc + 1}",
        t_min=0.0,
    )

print("Migrating clean data with exact adjoint ...", flush=True)
m_mig = np.zeros((model.nz, model.nx), dtype=np.float32)
for isrc, source_position in enumerate(source_positions):
    m_mig += diffraction_stack_adjoint_exact(
        data[isrc],
        model.dx,
        model.dz,
        model.nx,
        model.nz,
        model.v0,
        source_position,
        receiver_positions,
        model.fm,
        model.dt,
    )
m_mig.tofile(OUTPUT_DIR / f"migrated_clean_{model.nx}_{model.nz}.bin")
save_image(m_mig, model, "migrated_clean", source_positions, receiver_positions, 
           clip_scale=0.96, vertical_tick_count=IMAGE_VERTICAL_TICK_COUNT)

print(f"Adding {snr_db:g} dB noise to observed data and migrating noisy data ...", flush=True)
data_noisy = add_noise_snr(data, snr_db)
data_noisy.tofile(OUTPUT_DIR / f"horizontal_reflector_shot_gathers_noisy_snr_{snr_db:g}db.bin")
for isrc, source_position in enumerate(source_positions):
    plot_shot_gather(
        data_noisy[isrc],
        model.dt,
        receiver_positions,
        OUTPUT_DIR / f"horizontal_reflector_shot_gather_noisy_snr_{snr_db:g}db_src_{isrc + 1}",
        t_min=0.0,
    )
m_mig_noisy = np.zeros((model.nz, model.nx), dtype=np.float32)
for isrc, source_position in enumerate(source_positions):
    m_mig_noisy += diffraction_stack_adjoint_exact(
        data_noisy[isrc],
        model.dx,
        model.dz,
        model.nx,
        model.nz,
        model.v0,
        source_position,
        receiver_positions,
        model.fm,
        model.dt,
    )
m_mig_noisy.tofile(OUTPUT_DIR / f"migrated_noisy_snr_{snr_db:g}db_{model.nx}_{model.nz}.bin")
save_image(m_mig_noisy, model, f"migrated_noisy_snr_{snr_db:g}db", source_positions, receiver_positions,
           clip_scale=0.15, vertical_tick_count=IMAGE_VERTICAL_TICK_COUNT)









'''step 3:'''
print("Computing Hessian eigendecomposition ...", flush=True)

######### H = 0.5 * (H + H.T)
eigvals, eigvecs = np.linalg.eigh(H)


eigvals.tofile(OUTPUT_DIR / f"hessian_eigenvalues_{model.nm}.bin")
lambda_max = np.max(  eigvals  )
rank_tol = 1e-7 * lambda_max
hessian_rank = int(np.count_nonzero(eigvals > rank_tol))

rank_log = (
    f"Hessian numerical rank = {hessian_rank} / {model.nm} "
    f"(tol={rank_tol:.6e}, lambda_max={lambda_max:.6e})"
)
print(rank_log, flush=True)
(OUTPUT_DIR / "hessian_rank.log").write_text(rank_log + "\n")
'''               '''









'''step 4:'''
lambdas = [
    ("lambda_max_over_1", lambda_max / 10000000.0),
    ("lambda_max_over_2", lambda_max / 100000000.0),
    ("lambda_max_over_3", lambda_max / 1000000000.0),
    ("lambda_max_over_4", 0),
]
print(f"lambda_max ~= {lambda_max:.6e}", flush=True)

center_index = (model.nz // 2) * model.nx + model.nx // 2



# raw migration PSF: the exact Hessian column itself (no eigen-filtering), i.e. the
# image you get by migrating a single point diffractor -- this is NOT the same as
# calling inversion_psf_from_eigendecomp with damping=0, which degenerates to a
# delta spike (filter_factor = eigvals / eigvals == 1 for every nonzero mode).
migration_psf = H[:, center_index]
resolution_psfs = [("Migration resolution", migration_psf)]
resolution_labels = {
    "lambda_max_over_1": r"Inversion resolution ($\lambda_{max}/10^6$)",
    "lambda_max_over_2": r"Inversion resolution ($\lambda_{max}/10^7$)",
    "lambda_max_over_3": r"Inversion resolution ($\lambda_{max}/10^8$)",
}


summary_rows = []
for label, damping in lambdas:
    print(f"Applying eigendecomposition inverse for {label}: lambda={damping:.6e}", flush=True)


    inv_clean   = damped_inverse_from_eigendecomp(eigvals, eigvecs, m_mig.ravel(), damping)
    inv_noisy   = damped_inverse_from_eigendecomp(eigvals, eigvecs, m_mig_noisy.ravel(), damping)
    ipsf_center = inversion_psf_from_eigendecomp(eigvals, eigvecs, center_index, damping)


    inv_clean.tofile(OUTPUT_DIR / f"inversion_clean_{label}_{model.nx}_{model.nz}.bin")
    inv_noisy.tofile(OUTPUT_DIR / f"inversion_noisy_snr_{snr_db:g}db_{label}_{model.nx}_{model.nz}.bin")
    ipsf_center.tofile(OUTPUT_DIR / f"inversion_psf_center_{label}_{model.nx}_{model.nz}.bin")


    save_image(inv_clean, model, f"inversion_clean_{label}", 
               source_positions, receiver_positions, clip_scale=0.99, vertical_tick_count=IMAGE_VERTICAL_TICK_COUNT)
    save_image(inv_noisy, model, f"inversion_noisy_snr_{snr_db:g}db_{label}", 
               source_positions, receiver_positions, clip_scale=0.99, vertical_tick_count=IMAGE_VERTICAL_TICK_COUNT)
    save_image(ipsf_center, model, f"inversion_psf_center_{label}", 
               source_positions, receiver_positions, clip_scale=0.5, vertical_tick_count=IMAGE_VERTICAL_TICK_COUNT)


    if label in resolution_labels:
        resolution_psfs.append((resolution_labels[label], ipsf_center))

    summary_rows.append((damping, lambda_max, damping / lambda_max))
    print(f"{label}: done", flush=True)






print("Plotting normalized horizontal/vertical resolution functions ...", flush=True)
plot_resolution_function_row(
    resolution_psfs,
    model,
    OUTPUT_DIR / "resolution_function_horizontal_vertical",
    model.nx // 2,
    model.nz // 2,
)

np.savetxt(
    OUTPUT_DIR / "hessian_inverse_summary.csv",
    np.array(summary_rows, dtype=np.float64),
    delimiter=",",
    header="lambda,lambda_max,lambda_over_lambda_max",
    comments="",
)
print(f"plots and data saved to {OUTPUT_DIR}", flush=True)
