#!/usr/bin/env python3
"""
UQ analysis from prior-preconditioned Hessian eigenpairs.

For eigenpairs of the prior-preconditioned Hessian H = U diag(lambda) U^T,
the posterior covariance in whitened coordinates is

    (I + H)^-1 = I - U diag(lambda / (1 + lambda)) U^T.

This script plots eigenvalues and computes posterior standard deviation maps
for several truncated ranks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_EIGEN_PATH = (
    "../../../Data/Chapter11-data/abnormal/"
    "hessian3-eigen-standard.npz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute UQ maps from prior-preconditioned Hessian eigenpairs."
    )
    parser.add_argument("--eigen-path", default=DEFAULT_EIGEN_PATH)
    parser.add_argument("--output-dir", default="./uq")
    parser.add_argument("--nx", type=int, default=101)
    parser.add_argument("--nz", type=int, default=101)
    parser.add_argument("--dx", type=float, default=20.0)
    parser.add_argument("--dz", type=float, default=20.0)
    parser.add_argument(
        "--prior-std",
        type=float,
        default=300.0,
        help="prior standard deviation scale in m/s",
    )
    parser.add_argument(
        "--ranks",
        default="2000,3000,4000,5000, 6000, 7000,8000, 9000,10000",
        help="comma-separated rank list; supports integers and fractions such as 1/2",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=512,
        help="number of eigenvectors accumulated per matrix block",
    )
    parser.add_argument(
        "--top-mask",
        type=int,
        default=5,
        help="number of shallow grid rows muted in output plots; use 0 to disable",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1.0e-12,
        help="minimum positive eigenvalue used to avoid division by zero",
    )
    return parser.parse_args()


def rank_from_token(token: str, max_rank: int) -> int:
    token = token.strip()
    if "/" in token:
        num, den = token.split("/", 1)
        rank = int(round(max_rank * float(num) / float(den)))
    else:
        rank = int(token)
    return max(1, min(max_rank, rank))


def parse_ranks(text: str, max_rank: int) -> list[int]:
    ranks = [rank_from_token(token, max_rank) for token in text.split(",") if token.strip()]
    return sorted(set(ranks))


def save_imshow(
    arr: np.ndarray,
    output_name: Path,
    dx: float,
    dz: float,
    cmap: str = "gist_rainbow",
    colorbar_label: str = "m/s",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    plt.figure(figsize=(6.4, 3.8))
    extent = [0.0, arr.shape[1] * dx * 0.001, arr.shape[0] * dz * 0.001, 0.0]
    image = plt.imshow(
        arr,
        cmap=cmap,
        interpolation="none",
        aspect="auto",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
    )
    ax = plt.gca()
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", which="both", bottom=False, top=True)
    plt.colorbar(image, label=colorbar_label)
    plt.tight_layout()
    plt.savefig(output_name, dpi=300, bbox_inches="tight")
    plt.close()


def positive_plot_limits(arr: np.ndarray) -> tuple[float, float]:
    finite = arr[np.isfinite(arr)]
    positive = finite[finite > 0]
    if positive.size == 0:
        return 0.0, 1.0
    return float(np.min(positive)), float(np.max(positive))


def plot_eigenvalues(w: np.ndarray, output_dir: Path) -> None:
    index = np.arange(1, w.size + 1)
    w_uq = np.maximum(w, 0.0)
    w_pos = np.maximum(w_uq, np.finfo(np.float32).tiny)

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "axes.titlesize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "figure.dpi": 300,
        }
    )

    plt.figure(figsize=(6.0, 4.5))
    plt.semilogy(index, w_pos, linewidth=2)
    plt.xlabel("Eigenvalue index")
    plt.ylabel("Eigenvalue")
    plt.title("Prior-preconditioned Hessian eigenvalues")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "Eigenvalue.pdf", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6.0, 4.5))
    plt.plot(index, w, linewidth=1.5)
    plt.axhline(0.0, color="black", linewidth=1.0)
    plt.xlabel("Eigenvalue index")
    plt.ylabel("Signed eigenvalue")
    plt.title("Signed Hessian eigenvalues")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "Eigenvalue_signed.pdf", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6.0, 4.5))
    plt.semilogy(index, w_pos / w_pos[0], linewidth=2)
    plt.xlabel("Eigenvalue index")
    plt.ylabel("Normalized eigenvalue")
    plt.title("Normalized Hessian eigenvalues")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "Eigenvalue_normalized.pdf", dpi=300, bbox_inches="tight")
    plt.close()

    information = np.cumsum(w_uq / (1.0 + w_uq))
    if information[-1] > 0:
        information = information / information[-1]
    plt.figure(figsize=(6.0, 4.5))
    plt.plot(index, information, linewidth=2)
    plt.xlabel("Rank")
    plt.ylabel("Cumulative normalized information")
    plt.title("Cumulative Hessian information")
    plt.ylim(0.0, 1.02)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "Eigenvalue_cumulative_information.pdf", dpi=300, bbox_inches="tight")
    plt.close()


def make_grad_mask(nz: int, nx: int, top_mask: int) -> np.ndarray:
    mask = np.ones((nz, nx), dtype=np.float32)
    if top_mask > 0:
        mask[:top_mask, :] = 0.0
    return mask


def main() -> None:
    args = parse_args()
    eigen_path = Path(args.eigen_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(eigen_path)
    U = data["U"]
    w_raw = data["w"].astype(np.float64, copy=False)
    w_uq = np.maximum(w_raw, 0.0)

    n_model = args.nx * args.nz
    if U.shape[0] < n_model:
        raise ValueError(f"U has {U.shape[0]} rows, but nx*nz={n_model}")
    if U.shape[1] != w_raw.size:
        raise ValueError(f"U has {U.shape[1]} columns, but w has {w_raw.size} values")

    max_rank = U.shape[1]
    ranks = parse_ranks(args.ranks, max_rank)
    mask = make_grad_mask(args.nz, args.nx, args.top_mask)

    print(f"eigen_path = {eigen_path}")
    print(f"U shape    = {U.shape}, dtype={U.dtype}")
    print(f"w shape    = {w_raw.shape}, dtype={w_raw.dtype}")
    print(f"w min/max  = {w_raw.min():.6g} / {w_raw.max():.6g}")
    print(f"w negative = {np.count_nonzero(w_raw < 0)} (clipped to 0 for UQ)")
    print(f"ranks      = {ranks}")
    print(f"output_dir = {output_dir}")

    plot_eigenvalues(w_raw, output_dir)

    variance_reduction = np.zeros(n_model, dtype=np.float64)
    saved_npz: dict[str, np.ndarray] = {}

    for start in range(0, max_rank, args.block_size):
        stop = min(max_rank, start + args.block_size)
        U_block = U[:n_model, start:stop].astype(np.float64, copy=False)
        w_block = w_uq[start:stop]

        post_weight = w_block / (1.0 + w_block)

        variance_reduction += (U_block * U_block) @ post_weight

        for rank in [rank for rank in ranks if start < rank <= stop]:
            trim = rank - start
            if trim < U_block.shape[1]:
                tail = U_block[:, trim:]
                variance_reduction_rank = variance_reduction - (tail * tail) @ post_weight[trim:]
            else:
                variance_reduction_rank = variance_reduction

            posterior_var = np.maximum(1.0 - variance_reduction_rank, 0.0)
            posterior_std = args.prior_std * np.sqrt(posterior_var)
            posterior_std_2d = posterior_std.reshape(args.nz, args.nx) * mask

            std_plot = posterior_std_2d.copy()
            vmin, vmax = positive_plot_limits(std_plot)
            std_plot[std_plot == 0.0] = vmin
            save_imshow(
                std_plot,
                output_dir / f"posterior_std_vp_rank_{rank}.pdf",
                args.dx,
                args.dz,
                cmap="gist_rainbow",
                colorbar_label="Posterior std (m/s)",
                vmin=vmin,
                vmax=vmax,
            )

            saved_npz[f"posterior_std_rank_{rank}"] = posterior_std_2d.astype(np.float32)
            print(f"saved rank {rank}")

    np.savez(
        output_dir / "uq_results.npz",
        eigenvalues_raw=w_raw.astype(np.float32),
        eigenvalues_uq=w_uq.astype(np.float32),
        ranks=np.asarray(ranks, dtype=np.int32),
        grad_mask=mask,
        prior_std=np.asarray(args.prior_std, dtype=np.float32),
        **saved_npz,
    )
    print("UQ analysis is done")


if __name__ == "__main__":
    main()
