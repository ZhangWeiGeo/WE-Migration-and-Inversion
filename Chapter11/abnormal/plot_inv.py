#!/usr/bin/env python3

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


data_dir = Path("../../../Data/Chapter11-data/abnormal/")
solver_dict_path = data_dir / "solver_dict.pkl"
true_vp_path = data_dir / "vp.bin"
output_dir = Path("./inv")
output_dir.mkdir(parents=True, exist_ok=True)

nx = 101
nz = 101
dx = 20.0
dz = 20.0

with open(solver_dict_path, "rb") as f:
    solver_dict = pickle.load(f)

true_vp = np.fromfile(true_vp_path, dtype=np.float32).reshape(nx, nz).T
ini_vp = np.asarray(solver_dict["ini_inv_para_list"][0], dtype=np.float32)

inv_keys = sorted(
    [key for key in solver_dict.keys() if key.endswith("_inv")],
    key=lambda key: (
        int(key.split("-")[1]),
        int(key.split("-")[-1].split("_")[0]),
    ),
)

final_inv_key = "freq-0-iter-100_inv"
final_vp = np.asarray(solver_dict[final_inv_key][0], dtype=np.float32)

np.savez(
    output_dir / "inv.npz",
    true_vp=true_vp,
    ini_vp=ini_vp,
    final_vp=final_vp,
    final_inv_key=np.asarray(final_inv_key),
    inv_keys=np.asarray(inv_keys),
)

extent = [0.0, nx * dx * 0.001, nz * dz * 0.001, 0.0]
all_vp = np.concatenate([true_vp.ravel(), ini_vp.ravel(), final_vp.ravel()])
vmin = float(np.percentile(all_vp, 1.0))
vmax = float(np.percentile(all_vp, 99.0))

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

plt.figure(figsize=(6.4, 3.8))
image = plt.imshow(
    true_vp,
    cmap="seismic",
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
plt.colorbar(image, label="vp (m/s)")
plt.tight_layout()
plt.savefig(output_dir / "true_vp.pdf", dpi=300, bbox_inches="tight")
plt.savefig(output_dir / "true_vp.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6.4, 3.8))
image = plt.imshow(
    ini_vp,
    cmap="seismic",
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
plt.colorbar(image, label="vp (m/s)")
plt.tight_layout()
plt.savefig(output_dir / "initial_vp.pdf", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6.4, 3.8))
image = plt.imshow(
    final_vp,
    cmap="seismic",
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
plt.colorbar(image, label="vp (m/s)")
plt.tight_layout()
plt.savefig(output_dir / "final_inverted_vp.pdf", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6.4, 3.8))
diff_vp = final_vp - ini_vp
diff_abs_max = float(np.max(np.abs(diff_vp)))
image = plt.imshow(
    diff_vp,
    cmap="seismic",
    interpolation="none",
    aspect="auto",
    extent=extent,
    vmin=-diff_abs_max,
    vmax=diff_abs_max,
)
ax = plt.gca()
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Depth (km)")
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
ax.tick_params(axis="x", which="both", bottom=False, top=True)
plt.colorbar(image, label="vp update (m/s)")
plt.tight_layout()
plt.savefig(output_dir / "final_minus_initial_vp.pdf", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6.4, 3.8))
error_vp = final_vp - true_vp
error_abs_max = float(np.max(np.abs(error_vp)))
image = plt.imshow(
    error_vp,
    cmap="seismic",
    interpolation="none",
    aspect="auto",
    extent=extent,
    vmin=-error_abs_max,
    vmax=error_abs_max,
)
ax = plt.gca()
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Depth (km)")
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
ax.tick_params(axis="x", which="both", bottom=False, top=True)
plt.colorbar(image, label="vp error (m/s)")
plt.tight_layout()
plt.savefig(output_dir / "final_minus_true_vp.pdf", dpi=300, bbox_inches="tight")
plt.close()



loss_key = final_inv_key.replace("_inv", "_loss")
if loss_key in solver_dict:
    loss = np.asarray(solver_dict[loss_key], dtype=np.float64)
    plt.figure(figsize=(6.4, 3.8))
    plt.semilogy(np.arange(loss.size), loss, linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    # plt.title(loss_key)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "final_loss_curve.pdf", dpi=300, bbox_inches="tight")
    plt.close()

for inv_key in inv_keys:
    vp = np.asarray(solver_dict[inv_key][0], dtype=np.float32)
    safe_name = inv_key.replace("_inv", "").replace("-", "_")

    plt.figure(figsize=(6.4, 3.8))
    image = plt.imshow(
        vp,
        cmap="seismic",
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
    plt.colorbar(image, label="vp (m/s)")
    plt.tight_layout()
    plt.savefig(output_dir / f"{safe_name}_vp.pdf", dpi=300, bbox_inches="tight")
    plt.close()

print(f"solver_dict_path = {solver_dict_path}")
print(f"true_vp_path     = {true_vp_path}")
print(f"output_dir       = {output_dir}")
print(f"final_inv_key    = {final_inv_key}")
print(f"true vp min/max    = {true_vp.min():.6g} / {true_vp.max():.6g}")
print(f"initial vp min/max = {ini_vp.min():.6g} / {ini_vp.max():.6g}")
print(f"final vp min/max   = {final_vp.min():.6g} / {final_vp.max():.6g}")
print("plot inverted model is done")
