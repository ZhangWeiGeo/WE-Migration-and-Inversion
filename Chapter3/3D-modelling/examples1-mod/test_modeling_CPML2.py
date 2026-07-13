"""
test_modeling_CPML2.py  --  3-D acoustic forward modeling with ABC-specific PML widths.

Motivation
----------
The three ABC methods have very different per-step computation costs:

    PML_sochacki    ~1×  (1 lap_3D call per step)
    PML_sponge      ~1×  (1 lap_3D + taper multiply)
    PML_convolution ~5×  (3 separate dxx/dyy/dzz + 6 memory-variable updates)

Assigning the same PML width to all methods is therefore wasteful: fast methods
can afford wider absorbers, while CPML's higher per-step cost is compensated by
its superior absorption quality — it achieves the same reflection level with a
narrower PML.

Width selection (wavelength-based criterion)
--------------------------------------------
Dominant wavelength at the surface: λ = vmin / f0

    Method          Recommended width   Rationale
    Sochacki        2.5 λ               standard sponge; needs full thickness
    Sponge          3.0 λ               weaker per-step absorption; needs more
    CPML-classical  1.5 λ               direction-selective; grazing issue reduced
    CFS-CPML        1.0 λ               best grazing-incidence absorption

This test quantifies the resulting trade-off:
  - padded grid size (memory / bandwidth cost)
  - per-step wall time
  - absorption quality (late-time residual / total energy)

Run from examples1/:
    python test_modeling_CPML2.py
"""

import sys, os, time, gc, json
import numpy as np
import cupy as cp
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from params_3d            import (ModelPara3D,
                                   PML_sochacki, PML_convolution, PML_sponge,
                                   SrcPara3D, RecPara3D)
from Wave_acoustic_3D_FWI import Acoustic3D_FWI
from common               import dt_CFL_acoustic, write_log, path_create_output_dir_func

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
data_dir = path_create_output_dir_func(__file__, 'cpml-modeling2')

log_file = os.path.join(data_dir, 'log.txt')
open(log_file, 'w').close()
print(f"data_dir: {data_dir}")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'latest_cpml_modeling2_dir.txt'), 'w') as f:
    f.write(data_dir + '\n')

t_total_start = time.perf_counter()

# ===========================================================================
# 1.  Model parameters
# ===========================================================================
FD_order = 10
nz = 201
ny = 202
nx = 203
dz = dy = dx = 10.0     # [m]

z_axis = np.arange(nz) * dz
y_axis = np.arange(ny) * dy
x_axis = np.arange(nx) * dx
ix_mid, iy_mid, iz_mid = nx // 2, ny // 2, nz // 2

# Two-layer model with smooth ramp at interface
vp_np = np.full((nz, ny, nx), 2000.0, dtype=np.float32)
iz_interface = 2 * nz // 3
ramp_points  = 5
for k in range(ramp_points):
    blend_factor = float(k + 1) / (ramp_points + 1)
    vp_np[iz_interface + k, :, :] = 2000.0 + blend_factor * (3000.0 - 2000.0)
vp_np[iz_interface + ramp_points:, :, :] = 3000.0
vp_np = gaussian_filter(vp_np, sigma=1.5).astype(np.float32)

vp_max = float(vp_np.max())
vp_min = float(vp_np.min())

write_log(log_file, f"Inner grid : ({nz}, {ny}, {nx})  dz=dy=dx={dz} m")
write_log(log_file, f"Velocity   : vmin={vp_min:.0f} m/s  vmax={vp_max:.0f} m/s")
np.save(os.path.join(data_dir, 'vp.npy'), vp_np)

# ===========================================================================
# 2.  Wavelet and time parameters
# ===========================================================================
peak_freq  = 15.0          # [Hz]
max_freq   = peak_freq * 2
dt         = 1.0e-3        # [s]
t_total    = 1.1           # [s]
lt         = int(t_total / dt)
wavelet_ns = int(2.0 / peak_freq / dt)

dt_cfl = dt_CFL_acoustic(vp_max, FD_order, d_list=[dx, dy, dz])
write_log(log_file, f"CFL   : dt={dt:.3e} s  dt_cfl={dt_cfl:.3e} s  "
          f"ratio={dt/dt_cfl:.3f}  {'UNSTABLE' if dt > dt_cfl else 'OK'}")
if dt > dt_cfl:
    raise SystemExit(f"dt={dt:.3e} > dt_CFL={dt_cfl:.3e}.  Reduce dt.")

t_axis      = np.arange(lt, dtype=np.float32) * dt
tau         = t_axis - wavelet_ns * dt
ricker      = ((1.0 - 2.0*(np.pi * peak_freq * tau)**2)
               * np.exp(-(np.pi * peak_freq * tau)**2)).astype(np.float32)
source_func = ricker[:, np.newaxis]   # (lt, 1)

np.save(os.path.join(data_dir, 'wavelet.npy'), ricker)
write_log(log_file, f"Wavelet: Ricker  f0={peak_freq} Hz  wavelet_ns={wavelet_ns}  lt={lt}")

# ===========================================================================
# 3.  ABC-specific PML widths
#
#  Dominant wavelength at surface: lambda = vmin / f0 = 2000 / 15 = 133 m
#  In grid points: lambda_gp = 133 m / 10 m = 13.3 pts

# ===========================================================================
lambda_grid_points = (vp_min / peak_freq) / dx

pml_width_sponge      = int(9 * lambda_grid_points)   # 

pml_width_sochacki    = int(7 * lambda_grid_points)   # 

pml_width_cpml_cls    = int(3 * lambda_grid_points)   # 

pml_width_cfs_cpml    = int(3 * lambda_grid_points)   # 



write_log(log_file, f"\nDominant wavelength: lambda = {vp_min/peak_freq:.0f} m "
          f"= {lambda_grid_points:.1f} grid pts")
write_log(log_file, f"PML widths (grid pts):")
write_log(log_file, f"  Sochacki      {pml_width_sochacki:3d}  (2.5 lambda)")
write_log(log_file, f"  Sponge        {pml_width_sponge:3d}  (3.0 lambda)")
write_log(log_file, f"  CPML-classic  {pml_width_cpml_cls:3d}  (1.5 lambda)")
write_log(log_file, f"  CFS-CPML      {pml_width_cfs_cpml:3d}  (1.0 lambda)")

# ===========================================================================
# 4.  Acquisition geometry
# ===========================================================================
# Safe minimum source depth: stencil radius + margin (stencil must not enter PML)
fd_stencil_radius = FD_order // 2
sz_safe           = nz//3  #max(fd_stencil_radius + 8, 15)

sz_s = np.array([sz_safe], dtype=np.int32)
sy_s = np.array([ny // 2], dtype=np.int32)
sx_s = np.array([nx // 2], dtype=np.int32)

receiver_stride = 1
gx_values = np.arange(5, nx - 5, receiver_stride, dtype=np.int32)
gy_values = np.arange(5, ny - 5, receiver_stride, dtype=np.int32)
gz_value = np.int32(sz_safe)
gy_grid, gx_grid = np.meshgrid(gy_values, gx_values, indexing='ij')
gz_arr = np.full(gy_grid.size, gz_value, dtype=np.int32)
gy_arr = gy_grid.ravel().astype(np.int32)
gx_arr = gx_grid.ravel().astype(np.int32)
rec_shape = np.array([len(gy_values), len(gx_values)], dtype=np.int32)
nr = len(gx_arr)
np.savez(
    os.path.join(data_dir, 'receiver_geometry.npz'),
    gx_arr=gx_arr,
    gy_arr=gy_arr,
    gz_arr=gz_arr,
    gx_values=gx_values,
    gy_values=gy_values,
    gz_value=gz_value,
    rec_shape=rec_shape,
    receiver_stride=np.int32(receiver_stride),
)

src_obj = SrcPara3D(source_func, sz_s, sy_s, sx_s,
                    dt=dt, lt=lt, wavelet_ns=wavelet_ns, max_freq=max_freq)
rec_obj = RecPara3D(gz_arr, gy_arr, gx_arr, module=np)

write_log(log_file, f"\nSource   : z={int(sz_s[0])}  y={int(sy_s[0])}  x={int(sx_s[0])}")
write_log(log_file, f"Receivers: {nr} on horizontal x-y grid  "
          f"z={int(gz_value)}  ny_rec={rec_shape[0]} nx_rec={rec_shape[1]}  "
          f"stride={receiver_stride}")

# ===========================================================================
# 5.  Build PML objects
# ===========================================================================
model_obj = ModelPara3D(cp.asarray(vp_np), dz, dy, dx)

pml_sochacki = PML_sochacki(
    dims_list         = [nz, ny, nx],
    bu=pml_width_sochacki, bd=pml_width_sochacki,
    bb=pml_width_sochacki, bf=pml_width_sochacki,
    bl=pml_width_sochacki, br=pml_width_sochacki,
    attenuation_coeff = 200.0,
    attenuation_power = 2.0,
    attenuation_type  = 'cos',
)

pml_sponge = PML_sponge(
    dims_list         = [nz, ny, nx],
    bu=pml_width_sponge, bd=pml_width_sponge,
    bb=pml_width_sponge, bf=pml_width_sponge,
    bl=pml_width_sponge, br=pml_width_sponge,
    attenuation_power = 2.0,
    attenuation_type  = 'cos',
)

alpha_max_cfs = float(np.pi * peak_freq)

pml_cpml_classical = PML_convolution(
    dims_list = [nz, ny, nx],
    bu=pml_width_cpml_cls, bd=pml_width_cpml_cls,
    bb=pml_width_cpml_cls, bf=pml_width_cpml_cls,
    bl=pml_width_cpml_cls, br=pml_width_cpml_cls,
    dz=dz, dy=dy, dx=dx,
    vmax      = vp_max * 1.1,
    dt        = dt,
    R         = 1e-6,
    N         = 2,
    alpha_max = 0.0,
    kappa_max = 1.0,
)

pml_cfs_cpml = PML_convolution(
    dims_list = [nz, ny, nx],
    bu=pml_width_cfs_cpml, bd=pml_width_cfs_cpml,
    bb=pml_width_cfs_cpml, bf=pml_width_cfs_cpml,
    bl=pml_width_cfs_cpml, br=pml_width_cfs_cpml,
    dz=dz, dy=dy, dx=dx,
    vmax      = vp_max * 1.1,
    dt        = dt,
    R         = 1e-6,
    N         = 2,
    alpha_max = alpha_max_cfs,
    kappa_max = 1.0,
)

write_log(log_file, f"\nalpha_max_cfs = pi * f0 = {alpha_max_cfs:.3f} rad/s")

# Print padded grid summary
write_log(log_file, f"\nPadded grid sizes:")
for pml_label, pml_obj in [
    ('Sochacki',       pml_sochacki),
    ('Sponge',         pml_sponge),
    ('CPML-classical', pml_cpml_classical),
    ('CFS-CPML',       pml_cfs_cpml),
]:
    nnz, nny, nnx = pml_obj.N_tuple
    n_total_million = nnz * nny * nnx / 1e6
    write_log(log_file, f"  {pml_label:<16s} ({nnz:4d},{nny:4d},{nnx:4d})  "
              f"= {n_total_million:.1f}M pts")

# ===========================================================================
# 6.  Solver  (auto-tune on the largest padded grid = Sochacki)
# ===========================================================================
solver = Acoustic3D_FWI(
    FD_order       = FD_order,
    TIME_M         = 2, TIME_N = 1,
    block_tuple    = (32, 8, 2),
    log_file       = log_file,
    dims_for_block = pml_sochacki.N_list,
)

# ===========================================================================
# 7.  Forward runs
# ===========================================================================
configs = [
    ('Sochacki',       pml_sochacki,       pml_width_sochacki),
    ('Sponge',         pml_sponge,         pml_width_sponge),
    ('CPML-classical', pml_cpml_classical, pml_width_cpml_cls),
    ('CFS-CPML',       pml_cfs_cpml,       pml_width_cfs_cpml),
]

recordings_dict      = {}
forward_elapsed_dict = {}
padded_n_total_dict  = {}

write_log(log_file, f"\n{'='*60}")
write_log(log_file, "  Forward runs")
write_log(log_file, f"{'='*60}")

for label, pml_obj, pml_width in configs:
    write_log(log_file, f"\n--- {label}  pw={pml_width} ---")
    t0 = time.perf_counter()

    result = solver.forward_v1(
        model_obj, pml_obj, src_obj, rec_obj,
        checkpoint_para_obj=None,
        save_checkpoints=False,
    )

    cp.cuda.Stream.null.synchronize()
    elapsed_seconds = time.perf_counter() - t0

    recordings_np = np.asarray(result['recordings'])
    recordings_dict[label]      = recordings_np
    forward_elapsed_dict[label] = elapsed_seconds

    result.pop('checkpoints_list', None)
    gc.collect()

    nnz, nny, nnx = pml_obj.N_tuple
    padded_n_total_dict[label] = nnz * nny * nnx

    write_log(log_file, f"  max_amp={np.abs(recordings_np).max():.4e}  "
              f"time={elapsed_seconds:.2f} s  "
              f"padded=({nnz},{nny},{nnx})")
    np.save(os.path.join(data_dir,
                         f'recording_{label.replace(" ","_")}.npy'), recordings_np)





# ===========================================================================
# 8.  Performance and absorption quality table
# ===========================================================================
write_log(log_file, f"\n{'='*60}")
write_log(log_file, "  Performance and absorption quality summary")
write_log(log_file, f"{'='*60}")

# Reference time: Sochacki
t_reference = forward_elapsed_dict['Sochacki']

# Absorption quality: late-time energy / total energy (post-primary-reflection window)
# Primary reflection from interface at z=iz_interface arrives at:
#   t_reflection = 2 * (iz_interface - sz_safe) * dz / vp_min
t_primary_reflection = 2.0 * (iz_interface - sz_safe) * dz / vp_min
t_late_start_index   = int(t_primary_reflection / dt) + int(0.1 / dt)

write_log(log_file, f"\n  Primary reflection at t = {t_primary_reflection:.3f} s  "
          f"(late-window starts at t = {t_late_start_index*dt:.3f} s)")
write_log(log_file, f"\n  {'Label':<18s} {'PML':>4} {'Padded/Mpts':>12} "
          f"{'Time/s':>8} {'×Sochacki':>10} {'late/total_%':>13}")
write_log(log_file, "  " + "-"*68)

for label, pml_obj, pml_width in configs:
    recordings_np       = recordings_dict[label]
    elapsed_seconds     = forward_elapsed_dict[label]
    padded_n_total      = padded_n_total_dict[label]
    time_ratio          = elapsed_seconds / t_reference

    energy_total = float(np.sum(recordings_np ** 2))
    if t_late_start_index < lt:
        energy_late = float(np.sum(recordings_np[t_late_start_index:] ** 2))
    else:
        energy_late = 0.0
    absorption_quality_pct = 100.0 * energy_late / max(energy_total, 1e-30)

    write_log(log_file, f"  {label:<18s} {pml_width:>4d} "
              f"{padded_n_total/1e6:>12.1f} "
              f"{elapsed_seconds:>8.2f} "
              f"{time_ratio:>10.2f}x "
              f"{absorption_quality_pct:>12.4f}%")

# ===========================================================================
# 9.  Save plotting metadata
# ===========================================================================
labels_sorted = [cfg[0] for cfg in configs]
pml_width_dict = {label: int(pml_width) for label, _, pml_width in configs}
padded_shape_dict = {
    label: [int(v) for v in pml_obj.N_tuple]
    for label, pml_obj, _ in configs
}
absorption_pct_dict = {}
for label in labels_sorted:
    recordings_np = recordings_dict[label]
    energy_total = float(np.sum(recordings_np ** 2))
    energy_late = float(np.sum(recordings_np[t_late_start_index:] ** 2)) \
        if t_late_start_index < lt else 0.0
    absorption_pct_dict[label] = 100.0 * energy_late / max(energy_total, 1e-30)

summary_dict = {
    'data_dir': data_dir,
    'nx': int(nx), 'ny': int(ny), 'nz': int(nz),
    'dx': float(dx), 'dy': float(dy), 'dz': float(dz),
    'lt': int(lt), 'dt': float(dt), 't_total': float(t_total),
    'FD_order': int(FD_order),
    'peak_freq': float(peak_freq),
    'max_freq': float(max_freq),
    'wavelet_ns': int(wavelet_ns),
    'vp_min': float(vp_min), 'vp_max': float(vp_max),
    'lambda_grid_points': float(lambda_grid_points),
    'source': {
        'sx': int(sx_s[0]), 'sy': int(sy_s[0]), 'sz': int(sz_s[0]),
    },
    'receiver': {
        'receiver_stride': int(receiver_stride),
        'nr': int(nr),
        'rec_shape': [int(v) for v in rec_shape],
        'gz_value': int(gz_value),
    },
    'labels_sorted': labels_sorted,
    'pml_width': pml_width_dict,
    'padded_shape': padded_shape_dict,
    'forward_elapsed_seconds': {
        label: float(forward_elapsed_dict[label]) for label in labels_sorted
    },
    'absorption_pct': absorption_pct_dict,
    't_primary_reflection': float(t_primary_reflection),
    't_late_start': float(t_late_start_index * dt),
}
with open(os.path.join(data_dir, 'simulation_summary.json'), 'w') as f:
    json.dump(summary_dict, f, indent=2)

print(f"Saved modeling arrays and metadata to: {data_dir}")
print("Run plot_modeling_CPML2.py to generate figures.")

# ===========================================================================
# 12.  Timing summary
# ===========================================================================
t_total_elapsed = time.perf_counter() - t_total_start

write_log(log_file, f"\n{'='*60}")
write_log(log_file, "  Timing summary")
write_log(log_file, f"{'='*60}")
for label, pml_obj, pml_width in configs:
    write_log(log_file, f"  forward  {label:<18s}  pw={pml_width:2d}  "
              f"{forward_elapsed_dict[label]:.2f} s  "
              f"({forward_elapsed_dict[label]/t_reference:.2f}× Sochacki)")
write_log(log_file, f"  {'TOTAL':<28s}  {t_total_elapsed:.2f} s")
write_log(log_file, f"{'='*60}")
write_log(log_file, f"All results saved to {data_dir}/")
write_log(log_file, "Done.")
