#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2-D acoustic frequency-domain forward modeling with CuPy.

The script solves one monochromatic Helmholtz problem at 20 Hz by default:

    (dxx + dzz + omega^2 / v^2 - i omega sigma / v^2) p = s

The finite-difference Laplacian is fourth order in space.  The model is padded
with a simple absorbing boundary, solved on the GPU with cupyx sparse LU, then
cropped back to the physical model for output and plotting.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cupyx.scipy.sparse import diags, eye, kron
from cupyx.scipy.sparse.linalg import splu


def expand_boundary(model: cp.ndarray, pml_width: int) -> cp.ndarray:
    """Pad a 2-D model by edge replication."""
    return cp.pad(model, ((pml_width, pml_width), (pml_width, pml_width)), mode="edge")


def pml_attenuation(nz: int, nx: int, pml_width: int,
                    pml_att: float, pml_power: float) -> cp.ndarray:
    """Build a separable cosine-like damping profile on the padded grid."""
    sigma_x = cp.zeros(nx, dtype=cp.float32)
    sigma_z = cp.zeros(nz, dtype=cp.float32)
    if pml_width <= 0:
        return cp.zeros((nz, nx), dtype=cp.float32)

    taper = (cp.arange(pml_width, 0, -1, dtype=cp.float32) / pml_width) ** pml_power
    sigma_x[:pml_width] = taper
    sigma_x[-pml_width:] = taper[::-1]
    sigma_z[:pml_width] = taper
    sigma_z[-pml_width:] = taper[::-1]
    sigma = pml_att * (sigma_z[:, None] + sigma_x[None, :])
    return sigma.astype(cp.float32)


def second_derivative_1d(n: int, dx: float, order: int = 4):
    """Return a sparse 1-D second-derivative matrix."""
    if order == 2:
        offsets = cp.array([-1, 0, 1], dtype=cp.int32)
        coeffs = [1.0, -2.0, 1.0]
    elif order == 4:
        offsets = cp.array([-2, -1, 0, 1, 2], dtype=cp.int32)
        coeffs = [-1.0 / 12.0, 4.0 / 3.0, -5.0 / 2.0, 4.0 / 3.0, -1.0 / 12.0]
    else:
        raise ValueError("Only FD order 2 or 4 is supported.")

    diagonals = [cp.full(n, c / (dx * dx), dtype=cp.complex64) for c in coeffs]
    return diags(diagonals, offsets, shape=(n, n), dtype=cp.complex64, format="csr")


def construct_helmholtz_matrix(velocity: cp.ndarray, sigma: cp.ndarray,
                               omega: float, dz: float, dx: float,
                               fd_order: int = 4):
    """Construct the padded-grid acoustic Helmholtz matrix."""
    nz, nx = velocity.shape
    dxx = second_derivative_1d(nx, dx, fd_order)
    dzz = second_derivative_1d(nz, dz, fd_order)
    ix = eye(nx, dtype=cp.complex64, format="csr")
    iz = eye(nz, dtype=cp.complex64, format="csr")
    lap = kron(iz, dxx, format="csr") + kron(dzz, ix, format="csr")

    vel_flat = velocity.ravel()
    sigma_flat = sigma.ravel()
    mass = (omega * omega - 1j * omega * sigma_flat) / (vel_flat * vel_flat)
    return lap + diags(mass.astype(cp.complex64), 0, format="csr")


def source_vector(nz: int, nx: int, sz: int, sx: int, amp: complex = -1.0):
    src = cp.zeros(nz * nx, dtype=cp.complex64)
    src[sz * nx + sx] = cp.complex64(amp)
    return src


def make_two_layer_model(nz: int, nx: int, v_top: float, v_bottom: float,
                         interface_depth: int, ramp_points: int) -> cp.ndarray:
    """Two-layer model matching the 3-D example's smooth vertical transition."""
    model = cp.full((nz, nx), v_bottom, dtype=cp.float32)
    model[:interface_depth, :] = v_top
    for iz in range(ramp_points):
        row = interface_depth + iz
        if row >= nz:
            break
        blend = float(iz + 1) / float(ramp_points + 1)
        model[row, :] = v_top + blend * (v_bottom - v_top)
    return model


def write_binary(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(arr, dtype=np.float32).tofile(path)


def plot_wavefield(field: np.ndarray, dx: float, dz: float,
                   title: str, output_file: Path, cmap: str = "seismic",
                   clip_percentile: float = 99.8,
                   colorbar_label: str = "Amplitude") -> None:
    nz, nx = field.shape
    extent = [0.0, (nx - 1) * dx / 1000.0, (nz - 1) * dz / 1000.0, 0.0]
    vmax = float(np.percentile(np.abs(field), clip_percentile))


    fig, ax = plt.subplots(figsize=(4.5, 3))
    im = ax.imshow(
        field,
        aspect="auto",
        cmap=cmap,
        vmin=-vmax if cmap != "viridis" else 0.0,
        vmax=vmax,
        extent=extent,
        interpolation="none",
    )
    ax.set_xlabel("Distance [km]", fontsize=10)
    ax.set_ylabel("Depth [km]", fontsize=10)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", bottom=False, labelbottom=False, top=True, labeltop=True)
    ax.tick_params(axis="both", labelsize=14)
    # ax.set_title(title, fontsize=16)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # cbar.set_label(colorbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    omega = 2.0 * np.pi * args.frequency

    velocity = make_two_layer_model(
        args.nz, args.nx, args.v_top, args.v_bottom,
        args.interface_depth, args.ramp_points)
    padded_velocity = expand_boundary(velocity, args.pml_width)
    nnz, nnx = padded_velocity.shape
    sigma = pml_attenuation(nnz, nnx, args.pml_width, args.pml_att, args.pml_power)

    src_z = args.source_z + args.pml_width
    src_x = args.source_x + args.pml_width

    print(f"frequency = {args.frequency:g} Hz")
    print(f"physical grid = ({args.nz}, {args.nx}), padded grid = ({nnz}, {nnx})")
    print(f"source = z:{args.source_z}, x:{args.source_x}")

    t_matrix = time.perf_counter()
    matrix = construct_helmholtz_matrix(
        padded_velocity, sigma, omega, args.dz, args.dx, args.fd_order)
    cp.cuda.Stream.null.synchronize()
    print(f"matrix construction: {time.perf_counter() - t_matrix:.2f} s")

    rhs = source_vector(nnz, nnx, src_z, src_x, amp=args.source_amplitude)

    t_lu = time.perf_counter()
    lu = splu(matrix)
    cp.cuda.Stream.null.synchronize()
    print(f"LU factorization: {time.perf_counter() - t_lu:.2f} s")

    t_solve = time.perf_counter()
    wavefield = lu.solve(rhs).reshape(nnz, nnx)
    cp.cuda.Stream.null.synchronize()
    print(f"linear solve: {time.perf_counter() - t_solve:.2f} s")

    cropped = wavefield[
        args.pml_width:args.pml_width + args.nz,
        args.pml_width:args.pml_width + args.nx,
    ]
    cropped_np = cp.asnumpy(cropped)
    velocity_np = cp.asnumpy(velocity)
    sigma_np = cp.asnumpy(sigma)

    write_binary(output_dir / "velocity.bin", velocity_np)
    write_binary(output_dir / "pml_attenuation.bin", sigma_np)
    write_binary(output_dir / f"wavefield_real_{args.frequency:g}Hz.bin", cropped_np.real)
    write_binary(output_dir / f"wavefield_imag_{args.frequency:g}Hz.bin", cropped_np.imag)
    write_binary(output_dir / f"wavefield_abs_{args.frequency:g}Hz.bin", np.abs(cropped_np))

    plot_wavefield(
        velocity_np, args.dx, args.dz, "Velocity model",
        output_dir / "velocity_model.pdf", cmap="viridis",
        colorbar_label="Velocity [m/s]")
    plot_wavefield(
        cropped_np.real, args.dx, args.dz,
        f"Real pressure wavefield at {args.frequency:g} Hz",
        output_dir / f"wavefield_real_{args.frequency:g}Hz.pdf",
        clip_percentile=args.clip_percentile)
    plot_wavefield(
        cropped_np.imag, args.dx, args.dz,
        f"Imaginary pressure wavefield at {args.frequency:g} Hz",
        output_dir / f"wavefield_imag_{args.frequency:g}Hz.pdf",
        clip_percentile=args.clip_percentile)
    plot_wavefield(
        np.abs(cropped_np), args.dx, args.dz,
        f"Pressure amplitude at {args.frequency:g} Hz",
        output_dir / f"wavefield_abs_{args.frequency:g}Hz.pdf", cmap="viridis",
        clip_percentile=args.clip_percentile)

    summary = {
        "frequency_hz": args.frequency,
        "omega": omega,
        "nx": args.nx,
        "nz": args.nz,
        "dx": args.dx,
        "dz": args.dz,
        "pml_width": args.pml_width,
        "pml_att": args.pml_att,
        "pml_power": args.pml_power,
        "fd_order": args.fd_order,
        "source_x": args.source_x,
        "source_z": args.source_z,
        "source_amplitude": args.source_amplitude,
        "v_top": args.v_top,
        "v_bottom": args.v_bottom,
        "interface_depth": args.interface_depth,
        "ramp_points": args.ramp_points,
        "clip_percentile": args.clip_percentile,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"outputs saved to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="freq-forward-output")
    parser.add_argument("--frequency", type=float, default=20.0)
    parser.add_argument("--nx", type=int, default=203)
    parser.add_argument("--nz", type=int, default=201)
    parser.add_argument("--dx", type=float, default=10.0)
    parser.add_argument("--dz", type=float, default=10.0)
    parser.add_argument("--v-top", type=float, default=2000.0)
    parser.add_argument("--v-bottom", type=float, default=3000.0)
    parser.add_argument("--interface-depth", type=int, default=134)
    parser.add_argument("--ramp-points", type=int, default=5)
    parser.add_argument("--source-x", type=int, default=101)
    parser.add_argument("--source-z", type=int, default=67)
    parser.add_argument("--source-amplitude", type=float, default=-1.0)
    parser.add_argument("--pml-width", type=int, default=40)
    parser.add_argument("--pml-att", type=float, default=100.0)
    parser.add_argument("--pml-power", type=float, default=3.0)
    parser.add_argument("--fd-order", type=int, choices=(2, 4), default=4)
    parser.add_argument("--clip-percentile", type=float, default=99.9)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
