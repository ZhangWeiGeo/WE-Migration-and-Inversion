"""
Plot EFWI (elastic FWI) results: true / initial / inverted Vp, Vs, density
models, two-scale convergence curves, and final observed/calculated/residual
shot gathers.

Data sources:
  - true models:      Data/Chapter6-data/{vp,vs,den}.bin   (float32, shape (nx, nz))
  - observed data:     Data/Chapter6-data/obs_shot_all.npz  (key "obs_shot_all", shape (6602, 454, 23))
  - inversion results: Data/Chapter6-data/freq-7.5-solver_dict.pkl (stage 1, f <= 7.5 Hz)
                        Data/Chapter6-data/freq-0-solver_dict.pkl  (stage 2, full band)

Each solver_dict pkl has (among others):
  d["ini"]            (3, nz, nx) float32 - model at the *start* of that stage (chan 0=vp,1=vs,2=den)
  d["final_model"]    (3, nz, nx) float32 - model at the *end* of that stage
  d["residual_l2"]    list[float], len = n_iter  - data residual norm per iteration
  d["obs_l2"]         float - norm of the (possibly frequency-filtered) observed data for that stage
  d["residual"]       list of 3 snapshots, each (6602, 454, 23) float32 - residual shot gathers
                       (index -1 is the last saved snapshot / final residual)

Note: "cal" (synthetic/calculated data) is not stored in the pkl. It is
reconstructed as  cal = residual + obs_shot_all , exactly matching how the
original run script (E_FWI_HV_v2.py) built `sys_shot`.
"""
import pickle

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "/home/zhangjiwei/pyfunc_test/paper/AAAA/Data/Chapter6-data/"
OUT_DIR = "/home/zhangjiwei/pyfunc_test/paper/AAAA/code/Chapter6/EFWI/figs/"

nx, nz = 454, 156
dx, dz = 25.0, 25.0  # m
dt = 0.002  # s
lt = 3301  # time samples per component (obs/residual = [ux; uz] stacked along axis 0)

# Shot-gather display clip level, as a fraction of the *observed* data's own
# max amplitude. obs / calculated / residual panels all share this same
# clip (per component) so they are directly comparable on one scale.
# Tune this by hand: smaller -> more contrast / more clipping.
DATA_CLIP_RATIO = 0.2

# Distance (km) at which a single vertical trace is extracted from each
# vp/vs/density model for the true-vs-initial-vs-inverted comparison plot.
# Change this to inspect a different location.
TRACE_X_KM = 5.65

x_km = np.arange(nx) * dx / 1000.0
z_km = np.arange(nz) * dz / 1000.0
extent_model = [x_km[0], x_km[-1], z_km[-1], z_km[0]]


def load_solver_dicts():
    print("loading freq-7.5 pkl ...")
    with open(DATA_DIR + "freq-7.5-solver_dict.pkl", "rb") as f:
        d75 = pickle.load(f)
    print("loading freq-0 pkl ...")
    with open(DATA_DIR + "freq-0-solver_dict.pkl", "rb") as f:
        d0 = pickle.load(f)
    return d75, d0


def savefig_png_pdf(fig, basename):
    """Save fig as both OUT_DIR/basename.png and OUT_DIR/basename.pdf"""
    fig.savefig(OUT_DIR + basename + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT_DIR + basename + ".pdf", bbox_inches="tight")
    print("saved", basename + ".png", "+", basename + ".pdf")


def plot_model(arr, title, basename, vmin, vmax, cbar_label):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(arr, extent=extent_model, aspect="auto", cmap="jet", vmin=vmin, vmax=vmax)
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(cbar_label)
    fig.tight_layout()
    savefig_png_pdf(fig, basename)
    plt.close(fig)


def plot_trace(param_name, true_arr, init_arr, inv_arr, y_label, trace_idx):
    """Extract one vertical trace (at fixed distance) from each of the
    true/initial/inverted models and compare them on a single plot, with
    depth along the x-axis (i.e. the vertically-extracted trace is plotted
    sideways)."""
    true_tr = true_arr[:, trace_idx]
    init_tr = init_arr[:, trace_idx]
    inv_tr = inv_arr[:, trace_idx]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(z_km, true_tr, color="black", lw=2, label="True")
    ax.plot(z_km, init_tr, color="#1f77b4", lw=1.5, ls="--", label="Initial")
    ax.plot(z_km, inv_tr, color="#d62728", lw=1.5, label="Inverted")
    ax.set_xlabel("Depth (km)")
    ax.set_ylabel(y_label)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    savefig_png_pdf(fig, f"trace_{param_name}_x{x_km[trace_idx]:.2f}km")
    plt.close(fig)


def plot_param(param_name, chan_idx, true_file, cbar_label, d75, d0, trace_x_km=TRACE_X_KM):
    true_arr = np.fromfile(DATA_DIR + true_file, dtype=np.float32).reshape(nx, nz).T
    init_arr = d75["ini"][chan_idx]
    inv_arr = d0["final_model"][chan_idx]

    vmin, vmax = true_arr.min(), true_arr.max()
    plot_model(true_arr, f"True {param_name} model", f"vel_true_{param_name}", vmin, vmax, cbar_label)
    plot_model(init_arr, f"Initial {param_name} model", f"vel_init_{param_name}", vmin, vmax, cbar_label)
    plot_model(inv_arr, f"Inverted {param_name} model (final)", f"vel_inv_{param_name}", vmin, vmax, cbar_label)

    trace_idx = int(round(trace_x_km * 1000.0 / dx))
    trace_idx = min(max(trace_idx, 0), nx - 1)
    plot_trace(param_name, true_arr, init_arr, inv_arr, cbar_label, trace_idx)


def plot_convergence(d75, d0):
    res75 = np.array(d75["residual_l2"]) / d75["obs_l2"]
    res0 = np.array(d0["residual_l2"]) / d0["obs_l2"]

    it75 = np.arange(len(res75))
    it0 = np.arange(len(res0)) + len(res75)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(it75, res75, color="#1f77b4", lw=1.8, label="Stage 1: f <= 7.5 Hz")
    ax.semilogy(it0, res0, color="#d62728", lw=1.8, label="Stage 2: full band")
    ax.axvline(len(res75), color="gray", ls="--", lw=1)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Normalized data residual  $||r||_2 / ||obs||_2$")
    ax.set_title("Two-scale (multiscale frequency) convergence curve")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    savefig_png_pdf(fig, "convergence_two_scale")
    plt.close(fig)


def plot_shot(arr, title, basename, shot_id, vclip_ux, vclip_uz):
    ux = arr[0:lt, :, shot_id]
    uz = arr[lt:2 * lt, :, shot_id]
    t_s = np.arange(lt) * dt

    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5), sharey=True)
    extent = [x_km[0], x_km[-1], t_s[-1], t_s[0]]
    axes[0].imshow(ux, extent=extent, aspect="auto", cmap="gray", vmin=-vclip_ux, vmax=vclip_ux)
    axes[0].set_xlabel("Distance (km)")
    axes[0].set_ylabel("Time (s)")
    axes[0].xaxis.set_label_position("top")
    axes[0].xaxis.tick_top()
    # axes[0].set_title("Ux component", pad=35)

    im1 = axes[1].imshow(uz, extent=extent, aspect="auto", cmap="gray", vmin=-vclip_uz, vmax=vclip_uz)
    axes[1].set_xlabel("Distance (km)")
    axes[1].xaxis.set_label_position("top")
    axes[1].xaxis.tick_top()
    # axes[1].set_title("Uz component", pad=35)

    # fig.suptitle(f"{title} (shot #{shot_id})", y=1.18)
    cb = fig.colorbar(im1, ax=axes, shrink=0.85, pad=0.02)
    cb.ax.yaxis.get_offset_text().set_position((2.5, 1.0))
    savefig_png_pdf(fig, basename)
    plt.close(fig)


def plot_data_panels(d0, clip_ratio=DATA_CLIP_RATIO):
    print("loading obs_shot_all.npz ...")
    obs_shot_all = np.load(DATA_DIR + "obs_shot_all.npz")["obs_shot_all"]  # (6602, 454, 23)

    shot_num = obs_shot_all.shape[-1]
    shot_id = shot_num // 2

    res_final = d0["residual"][-1]  # (6602, 454, 23)
    cal_final = res_final + obs_shot_all  # matches sys_shot = res_shot + obs_shot_filtered

    # clip level fixed by the *observed* data for this shot, shared by
    # obs / cal / residual so all three panels use the same scale.
    obs_ux = obs_shot_all[0:lt, :, shot_id]
    obs_uz = obs_shot_all[lt:2 * lt, :, shot_id]
    vclip_ux = clip_ratio * np.max(np.abs(obs_ux)) * 0.05
    vclip_uz = clip_ratio * np.max(np.abs(obs_uz)) * 0.05

    plot_shot(obs_shot_all, "Observed data", "data_obs_shot", shot_id, vclip_ux, vclip_uz)
    plot_shot(cal_final, "Calculated (synthetic) data", "data_cal_shot", shot_id, vclip_ux, vclip_uz)
    plot_shot(res_final, "Final residual", "data_res_shot", shot_id, vclip_ux, vclip_uz)


if __name__ == "__main__":
    d75, d0 = load_solver_dicts()

    plot_param("vp", 0, "vp.bin", "Vp (m/s)", d75, d0)
    plot_param("vs", 1, "vs.bin", "Vs (m/s)", d75, d0)
    plot_param("den", 2, "den.bin", r"Density (kg/m$^3$)", d75, d0)

    plot_convergence(d75, d0)
    plot_data_panels(d0)

    print("ALL DONE")
