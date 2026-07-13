#!/usr/bin/env python3
"""
Build null-space shuttle models from Hessian eigenvectors.

The script follows the workflow used in the migration code:
1. load the MAP velocity model,
2. make a TV-denoised target model by ADMM,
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
        default=Path("./ns_tv/"),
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
    parser.add_argument("--lam", type=float, default=0.02)
    parser.add_argument("--ksai", type=float, default=0.001)
    parser.add_argument("--tv-niter", type=int, default=200)
    parser.add_argument("--tv-type", choices=["isotropic", "anisotropic"], default="isotropic")
    parser.add_argument("--tv-verbose", action="store_true")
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


def Solver_TV_denoise_2D(
    input_arr,
    lam=1.0,
    ksai=1.0,
    niter=100,
    tv_type="isotropic",
    module=np,
    return_all=False,
    eps=1.0e-12,
    verbose=False,
):
    obj_val_list1 = []
    obj_val_list2 = []

    m_obs = 1.0 * input_arr
    m = 1.0 * input_arr

    dx_arr = module.zeros_like(m)
    dz_arr = module.zeros_like(m)
    bx_arr = module.zeros_like(m)
    bz_arr = module.zeros_like(m)

    def grad_x_forward(x):
        out = module.zeros_like(x)
        out[:, :-1] = x[:, 1:] - x[:, :-1]
        out[:, -1] = 0.0
        return out

    def grad_z_forward(x):
        out = module.zeros_like(x)
        out[:-1, :] = x[1:, :] - x[:-1, :]
        out[-1, :] = 0.0
        return out

    def grad_x_T(p):
        out = module.zeros_like(p)
        out[:, 0] = -p[:, 0]
        out[:, 1:-1] = p[:, :-2] - p[:, 1:-1]
        out[:, -1] = p[:, -2]
        return out

    def grad_z_T(p):
        out = module.zeros_like(p)
        out[0, :] = -p[0, :]
        out[1:-1, :] = p[:-2, :] - p[1:-1, :]
        out[-1, :] = p[-2, :]
        return out

    denom = lam + 4.0 * ksai

    for _ in range(niter):
        rhs_x = grad_x_T(dx_arr + bx_arr)
        rhs_z = grad_z_T(dz_arr + bz_arr)

        m_left = module.zeros_like(m)
        m_right = module.zeros_like(m)
        m_up = module.zeros_like(m)
        m_down = module.zeros_like(m)

        m_left[:, 1:] = m[:, :-1]
        m_right[:, :-1] = m[:, 1:]
        m_up[1:, :] = m[:-1, :]
        m_down[:-1, :] = m[1:, :]

        neigh_sum = m_left + m_right + m_up + m_down
        m = (lam * m_obs + ksai * rhs_x + ksai * rhs_z + ksai * neigh_sum) / denom

        gx = grad_x_forward(m)
        gz = grad_z_forward(m)

        qx = gx - bx_arr
        qz = gz - bz_arr

        if tv_type.lower() == "isotropic":
            s = module.sqrt(qx * qx + qz * qz + eps)
            shrink = module.maximum(s - 1.0 / ksai, 0.0) / s
            dx_arr = shrink * qx
            dz_arr = shrink * qz
        elif tv_type.lower() == "anisotropic":
            dx_arr = module.sign(qx) * module.maximum(module.abs(qx) - 1.0 / ksai, 0.0)
            dz_arr = module.sign(qz) * module.maximum(module.abs(qz) - 1.0 / ksai, 0.0)
        else:
            raise ValueError("tv_type must be 'isotropic' or 'anisotropic'.")

        bx_arr = bx_arr + dx_arr - gx
        bz_arr = bz_arr + dz_arr - gz

        if verbose:
            data_term = 0.5 * lam * module.sum((m - m_obs) ** 2)
            if tv_type.lower() == "isotropic":
                tv_term = module.sum(module.sqrt(gx * gx + gz * gz))
            else:
                tv_term = module.sum(module.abs(gx)) + module.sum(module.abs(gz))

            try:
                data_val = data_term.item()
            except Exception:
                data_val = float(data_term)
            try:
                tv_val = tv_term.item()
            except Exception:
                tv_val = float(tv_term)

            obj_val_list1.append(data_val)
            obj_val_list2.append(tv_val)

    m[0, :] = m[1, :]
    m[-1, :] = m[-2, :]
    m[:, 0] = m[:, 1]
    m[:, -1] = m[:, -2]

    if return_all:
        return m, dx_arr, dz_arr, bx_arr, bz_arr, obj_val_list1, obj_val_list2
    return m, obj_val_list1, obj_val_list2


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

    filtered_2d, obj_val_list1, obj_val_list2 = Solver_TV_denoise_2D(
        input_arr=map_2d,
        lam=args.lam,
        ksai=args.ksai,
        niter=args.tv_niter,
        tv_type=args.tv_type,
        module=np,
        return_all=False,
        verbose=args.tv_verbose,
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
    save_imshow(filtered_2d, args.output_dir / "tv_admm_filtered_vp", args.dx, args.dz, "seismic", "vp (m/s)", plot_min, plot_max, edge_value=background_velocity)
    delta_abs = float(np.max(np.abs(delta_2d)))
    save_imshow(delta_2d, args.output_dir / "tv_admm_delta", args.dx, args.dz, "seismic", "vp update (m/s)", -delta_abs, delta_abs, edge_value=0.0)

    saved_npz: dict[str, np.ndarray] = {
        "true_vp": true_vp.astype(np.float32),
        "map_vp": map_2d.astype(np.float32),
        "tv_admm_filtered_vp": filtered_2d.astype(np.float32),
        "tv_admm_delta": delta_2d.astype(np.float32),
        "tv_data_obj": np.asarray(obj_val_list1, dtype=np.float32),
        "tv_regularization_obj": np.asarray(obj_val_list2, dtype=np.float32),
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
        f"tv lam/ksai/niter/type = {args.lam}/{args.ksai}/{args.tv_niter}/{args.tv_type}",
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
