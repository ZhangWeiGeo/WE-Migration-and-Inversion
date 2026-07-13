#!/usr/bin/env python3
"""
Build null-space shuttle models from Hessian eigenvectors.

The script follows the workflow used in the migration code:
1. load the MAP velocity model,
2. make an alpha-trimmed-mean filtered target model,
3. use the difference as an update direction,
4. project that update onto the leading Hessian eigenspace,
5. keep the residual as a Hessian-nullspace update.

The step length is chosen automatically from robust velocity/update percentiles
and then reduced if needed to keep the final model inside a data-derived range.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.ndimage import gaussian_filter
except ImportError:  # pragma: no cover
    gaussian_filter = None

DATA_DIR = Path("../../../Data/Chapter11-data/abnormal")
DEFAULT_EIGEN_PATH = DATA_DIR / "hessian3-eigen-standard.npz"
DEFAULT_SOLVER_DICT = DATA_DIR / "solver_dict.pkl"
DEFAULT_TRUE_VP = DATA_DIR / "vp.bin"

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Hessian-nullspace shuttle models.")
    parser.add_argument("--eigen-path", type=Path, default=DEFAULT_EIGEN_PATH)
    parser.add_argument("--solver-dict", type=Path, default=DEFAULT_SOLVER_DICT)
    parser.add_argument("--true-vp", type=Path, default=DEFAULT_TRUE_VP)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./ns_mean/"),
    )
    parser.add_argument("--map-key", default="freq-0-iter-100_inv")
    parser.add_argument("--nx", type=int, default=101)
    parser.add_argument("--nz", type=int, default=101)
    parser.add_argument("--dx", type=float, default=20.0)
    parser.add_argument("--dz", type=float, default=20.0)
    parser.add_argument(
        "--rank-fractions",
        default="5000,8000",
        help="comma-separated rank fractions or integer ranks",
    )
    parser.add_argument("--filter-wx", type=int, default=9)
    parser.add_argument("--filter-wz", type=int, default=9)
    parser.add_argument("--filter-alpha", type=float, default=0.40)
    parser.add_argument("--filter-pad-mode", default="edge")
    parser.add_argument("--smooth-sigma", type=float, default=1.0)
    parser.add_argument(
        "--target-update-fraction",
        type=float,
        default=0.15,
        help="target max update as a fraction of the MAP robust velocity range",
    )
    parser.add_argument("--top-mask", type=int, default=5)
    parser.add_argument("--step-safety", type=float, default=0.95)
    parser.add_argument(
        "--min-null-p95",
        type=float,
        default=1.0e-3,
        help="set alpha to zero when the null update p95 amplitude is below this threshold",
    )
    return parser.parse_args()


def rank_from_token(token: str, max_rank: int) -> int:
    token = token.strip()
    if "/" in token:
        num, den = token.split("/", 1)
        rank = int(round(max_rank * float(num) / float(den)))
    else:
        value = float(token)
        if 0.0 < value <= 1.0:
            rank = int(round(max_rank * value))
        else:
            rank = int(round(value))
    return max(1, min(max_rank, rank))


def parse_ranks(text: str, max_rank: int) -> list[int]:
    ranks = [rank_from_token(token, max_rank) for token in text.split(",") if token.strip()]
    return sorted(set(ranks))


def load_map_model(solver_dict_path: Path, map_key: str) -> np.ndarray:
    with open(solver_dict_path, "rb") as f:
        solver_dict = pickle.load(f)
    if map_key not in solver_dict:
        keys = ", ".join(sorted(key for key in solver_dict if str(key).endswith("_inv")))
        raise KeyError(f"{map_key!r} not found in solver_dict. Available inversion keys: {keys}")
    return np.asarray(solver_dict[map_key][0], dtype=np.float32)


def load_background_velocity(solver_dict_path: Path) -> float:
    with open(solver_dict_path, "rb") as f:
        solver_dict = pickle.load(f)
    background = np.asarray(solver_dict["ini_inv_para_list"][0], dtype=np.float32)
    return float(np.median(background))


def load_true_vp(path: Path, nx: int, nz: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size != nx * nz:
        raise ValueError(f"{path} has {arr.size} samples, expected nx*nz={nx*nz}")
    return arr.reshape(nx, nz).T


def make_top_mask(nz: int, nx: int, top_mask: int) -> np.ndarray:
    mask = np.ones((nz, nx), dtype=np.float32)
    if top_mask > 0:
        mask[:top_mask, :] = 0.0
    return mask


def alpha_trimmed_mean_filter_2d(
    input_arr: np.ndarray,
    wx: int = 3,
    wz: int = 3,
    alpha: float = 0.40,
    pad_mode: str = "edge",
) -> np.ndarray:
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    if wx < 1 or wz < 1:
        raise ValueError("wx and wz must be >= 1")

    arr_np = np.asarray(input_arr, dtype=np.float32)
    out_dtype = input_arr.dtype if hasattr(input_arr, "dtype") else np.float32
    nz, nx = arr_np.shape

    pad_x = wx // 2
    pad_z = wz // 2
    arr_pad = np.pad(arr_np, ((pad_z, pad_z), (pad_x, pad_x)), mode=pad_mode)
    output = np.zeros_like(arr_np, dtype=np.float32)

    n = wx * wz
    if n % 2 == 1:
        trim = int(np.floor(alpha * n))
    else:
        trim = int(np.floor(alpha * (n - 1)))

    if 2 * trim >= n:
        raise ValueError(f"alpha too large: n={n}, trim={trim}, remaining={n - 2 * trim}")

    for iz in range(nz):
        for ix in range(nx):
            block = arr_pad[iz : iz + wz, ix : ix + wx].reshape(-1)
            block.sort()
            output[iz, ix] = block[trim : n - trim].mean()

    return output.astype(out_dtype)


def smooth_update(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr
    if gaussian_filter is None:
        return arr
    return gaussian_filter(arr, sigma=(sigma, sigma), mode="nearest")


def robust_limits(*arrays: np.ndarray) -> tuple[float, float]:
    data = np.concatenate([np.ravel(arr[np.isfinite(arr)]) for arr in arrays])
    return float(np.percentile(data, 1.0)), float(np.percentile(data, 99.0))


def choose_alpha(
    update_2d: np.ndarray,
    map_2d: np.ndarray,
    velocity_min: float,
    velocity_max: float,
    target_update: float,
    safety: float,
    min_null_p95: float,
) -> float:
    update_abs = np.abs(update_2d[np.isfinite(update_2d)])
    scale = float(np.percentile(update_abs, 95.0)) if update_abs.size else 0.0
    if scale <= min_null_p95:
        return 0.0

    alpha = target_update / scale

    positive = update_2d > 0.0
    negative = update_2d < 0.0
    bounds: list[float] = []
    if np.any(positive):
        bounds.append(float(np.min((velocity_max - map_2d[positive]) / update_2d[positive])))
    if np.any(negative):
        bounds.append(float(np.min((velocity_min - map_2d[negative]) / update_2d[negative])))
    bounds = [bound for bound in bounds if np.isfinite(bound) and bound > 0.0]
    if bounds:
        alpha = min(alpha, safety * min(bounds))
    return max(0.0, float(alpha))


def save_imshow(
    arr: np.ndarray,
    output_base: Path,
    dx: float,
    dz: float,
    cmap: str,
    colorbar_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
    edge_value: float | None = None,
) -> None:
    plot_arr = np.asarray(arr).copy()
    if edge_value is not None and plot_arr.ndim == 2 and plot_arr.shape[1] >= 2:
        plot_arr[:, 0] = edge_value
        plot_arr[:, -1] = edge_value

    extent = [0.0, plot_arr.shape[1] * dx * 0.001, plot_arr.shape[0] * dz * 0.001, 0.0]
    plt.figure(figsize=(6.4, 3.8))
    image = plt.imshow(
        plot_arr,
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
    plt.savefig(output_base.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    map_2d = load_map_model(args.solver_dict, args.map_key)
    background_velocity = load_background_velocity(args.solver_dict)
    true_vp = load_true_vp(args.true_vp, args.nx, args.nz)
    if map_2d.shape != (args.nz, args.nx):
        raise ValueError(f"MAP shape is {map_2d.shape}, expected {(args.nz, args.nx)}")

    data = np.load(args.eigen_path)
    U = data["U"].astype(np.float32, copy=False)
    w = data["w"].astype(np.float32, copy=False)
    n_model = args.nx * args.nz
    if U.shape[0] < n_model:
        raise ValueError(f"U has {U.shape[0]} rows, but nx*nz={n_model}")
    ranks = parse_ranks(args.rank_fractions, U.shape[1])

    filtered_2d = alpha_trimmed_mean_filter_2d(
        map_2d,
        wx=args.filter_wx,
        wz=args.filter_wz,
        alpha=args.filter_alpha,
        pad_mode=args.filter_pad_mode,
    )
    delta_2d = filtered_2d - map_2d
    delta = delta_2d.reshape(n_model).astype(np.float32)
    mask = make_top_mask(args.nz, args.nx, args.top_mask)

    plot_min, plot_max = robust_limits(true_vp, map_2d)
    velocity_margin = 0.05 * (plot_max - plot_min)
    velocity_min = plot_min - velocity_margin
    velocity_max = plot_max + velocity_margin
    target_update = args.target_update_fraction * (plot_max - plot_min)

    save_imshow(true_vp, args.output_dir / "true_vp", args.dx, args.dz, "seismic", "vp (m/s)", plot_min, plot_max, edge_value=background_velocity)
    save_imshow(map_2d, args.output_dir / "map_vp", args.dx, args.dz, "seismic", "vp (m/s)", plot_min, plot_max, edge_value=background_velocity)
    save_imshow(filtered_2d, args.output_dir / "alpha_trimmed_filtered_vp", args.dx, args.dz, "seismic", "vp (m/s)", plot_min, plot_max, edge_value=background_velocity)
    delta_abs = float(np.max(np.abs(delta_2d)))
    save_imshow(delta_2d, args.output_dir / "alpha_trimmed_delta", args.dx, args.dz, "seismic", "vp update (m/s)", -delta_abs, delta_abs, edge_value=0.0)

    saved_npz: dict[str, np.ndarray] = {
        "true_vp": true_vp.astype(np.float32),
        "map_vp": map_2d.astype(np.float32),
        "alpha_trimmed_filtered_vp": filtered_2d.astype(np.float32),
        "alpha_trimmed_delta": delta_2d.astype(np.float32),
        "eigenvalues": w,
        "ranks": np.asarray(ranks, dtype=np.int32),
    }

    log_lines = [
        f"eigen_path = {args.eigen_path}",
        f"solver_dict = {args.solver_dict}",
        f"map_key = {args.map_key}",
        f"U shape = {U.shape}",
        f"w min/max = {w.min():.6g} / {w.max():.6g}",
        f"w negative = {np.count_nonzero(w < 0)}",
        f"ranks = {ranks}",
        f"plot limits = {plot_min:.6g} / {plot_max:.6g}",
        f"plot edge background velocity = {background_velocity:.6g}",
        f"target_update = {target_update:.6g}",
        f"filter wx/wz/alpha = {args.filter_wx}/{args.filter_wz}/{args.filter_alpha}",
    ]

    for rank in ranks:
        Vk = U[:n_model, :rank]
        coeff = Vk.T @ delta
        proj_delta = Vk @ coeff
        null_delta = delta - proj_delta

        proj_2d = proj_delta.reshape(args.nz, args.nx)
        null_2d = null_delta.reshape(args.nz, args.nx)
        null_2d = smooth_update(null_2d, args.smooth_sigma) * mask

        alpha = choose_alpha(
            null_2d,
            map_2d,
            velocity_min,
            velocity_max,
            target_update,
            args.step_safety,
            args.min_null_p95,
        )
        final_2d = map_2d + alpha * null_2d

        proj_abs = float(np.max(np.abs(proj_2d))) if np.any(proj_2d) else 1.0
        null_abs = float(np.max(np.abs(null_2d))) if np.any(null_2d) else 1.0
        update_2d = alpha * null_2d
        update_abs = float(np.max(np.abs(update_2d))) if np.any(update_2d) else 1.0

        prefix = args.output_dir / f"rank_{rank:05d}"
        save_imshow(proj_2d, prefix.with_name(prefix.name + "_proj_delta"), args.dx, args.dz, "seismic", "vp update (m/s)", -proj_abs, proj_abs, edge_value=0.0)
        save_imshow(null_2d, prefix.with_name(prefix.name + "_null_delta"), args.dx, args.dz, "seismic", "vp update (m/s)", -null_abs, null_abs, edge_value=0.0)
        save_imshow(update_2d, prefix.with_name(prefix.name + "_scaled_null_update"), args.dx, args.dz, "seismic", "vp update (m/s)", -update_abs, update_abs, edge_value=0.0)
        save_imshow(final_2d, prefix.with_name(prefix.name + "_shuttle_vp"), args.dx, args.dz, "seismic", "vp (m/s)", plot_min, plot_max, edge_value=background_velocity)

        saved_npz[f"proj_delta_rank_{rank}"] = proj_2d.astype(np.float32)
        saved_npz[f"null_delta_rank_{rank}"] = null_2d.astype(np.float32)
        saved_npz[f"scaled_null_update_rank_{rank}"] = update_2d.astype(np.float32)
        saved_npz[f"shuttle_vp_rank_{rank}"] = final_2d.astype(np.float32)
        log_lines.append(
            f"rank={rank}, alpha={alpha:.6g}, "
            f"scaled_update_min/max={update_2d.min():.6g}/{update_2d.max():.6g}, "
            f"final_min/max={final_2d.min():.6g}/{final_2d.max():.6g}"
        )
        print(log_lines[-1])

    np.savez(args.output_dir / "ns_results.npz", **saved_npz)
    (args.output_dir / "ns_log.txt").write_text("\n".join(log_lines) + "\n")

    print(f"output_dir = {args.output_dir}")
    print("nullspace shuttle analysis is done")


if __name__ == "__main__":
    main()
