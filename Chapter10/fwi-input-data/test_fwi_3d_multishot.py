"""
test_fwi_3d_multishot.py - Multi-shot 3-D acoustic FWI.

Workflow
--------
  fwi_G(vp_true)   — observed data for all shots  (true velocity)
  solver_nonlinear_optimization_func_v1 with fwi_G / fwi_GT
                   — iterative FWI  (L-BFGS, starting from smooth velocity)

Acquisition: fixed-spread (all shots share the same receiver array).

Run from examples2/:
  python test_fwi_3d_multishot.py
"""

import sys, os, time

import numpy as np
import cupy as cp
from scipy.ndimage import gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from params_3d            import (
                                ModelPara3D, PML_sochacki, PML_convolution,
                                PML_sponge, SrcPara3D, RecPara3D, 
                                CheckpointPara3D, ShotGather3D)

from Wave_acoustic_3D_FWI import Acoustic3D_FWI
from common               import (dt_CFL_acoustic, write_log, build_regular_2d_grid_pos,
                                  path_create_output_dir_func)
from plot_utils           import (plot_shot_gather, plot_model_slices,
                                  plot_gradient_slices, plot_volume_slices,
                                  plot_pml_attenuation, plot_wavelet,
                                  plot_source_distribution,
                                  plot_receiver_distribution)

sys.path.insert(0, '/home/zhangjiwei/pyfunc/func/')
from optimization_func import (solver_nonlinear_optimization_func_v1,
                               solver_generate_solver_para_dict_func)
import write_read_func as WR

# =============================================================================
# Setup
# =============================================================================
FD_order = 10
pml_width = 50
pml_type  = "soch";
assert pml_type[:4] in ('soch', 'cpml', 'conv', 'spon'), \
    f"pml_type must start with 'soch'|'cpml'|'conv'|'spon', got '{pml_type}'"



data_dir = path_create_output_dir_func(__file__, f'fwi-multishot-{FD_order}-{pml_type}',
                                        print_rename=True)

log_file = os.path.join(data_dir, 'FWI3D_multishotwrite_log.txt')
open(log_file, 'w').close()
print(f"data_dir: {data_dir}")



_t_total_start = time.perf_counter()
_timing = {}


# -- Grid parameters ----------------------------------------------------------
VEL_FILE = '/home/zhangjiwei/zhangwei/2D_velocity/over-801-801-187.bin'

nx, ny, nz = 801, 801, 187
dx = dy = dz = 20.0   # [m]

_t0 = time.perf_counter()
vp        = np.fromfile(VEL_FILE, dtype=np.float32).reshape(nx, ny, nz)
vp_true   = np.transpose(vp, (2, 1, 0)).astype(np.float32)   # (nz, ny, nx)

'''resize 2'''
vp_true = vp_true[:,::3,::3]
vp_true = vp_true[:,:,0:-2]

nz, ny, nx = list(vp_true.shape)
vp_true[0:15] = 3500  #vp_true.min().item();


'''smooth velcoity'''
vp_smooth = gaussian_filter(vp_true, sigma=10.0).astype(np.float32)
vp_max    = float(np.max(vp_true))

pre_grad_length = 10;
vp_smooth[0:pre_grad_length] = 1.0 * vp_true[0:pre_grad_length]

np.transpose(vp_true, (2, 1, 0)).tofile(os.path.join(data_dir, "vp.bin"))



_timing['model_load'] = time.perf_counter() - _t0

write_log(log_file, f"Model size : ({nz}, {ny}, {nx})  dz=dy=dx={dz} m")
write_log(log_file, f"vp range (true  ) : {vp_true.min():.0f} - {vp_true.max():.0f} m/s")
write_log(log_file, f"vp range (smooth) : {vp_smooth.min():.0f} - {vp_smooth.max():.0f} m/s")

ix_mid = nx // 2
iy_mid = ny // 2
iz_mid = nz // 2
x_axis = np.arange(nx) * dx
y_axis = np.arange(ny) * dy
z_axis = np.arange(nz) * dz

plot_model_slices(
    {'vp_true': vp_true, 'vp_smooth': vp_smooth},
    ix_mid, iy_mid, iz_mid, x_axis, y_axis, z_axis,
    title='Velocity models',
    save_path=os.path.join(data_dir, 'plot_velocity.png'),
)


def solver_plot_func(input_arr, save_path):
    
    plot_model_slices(input_arr, ix_mid, iy_mid, iz_mid,
                          x_axis, y_axis, z_axis,
                          title='', save_path=save_path)



# -- FD / wavelet parameters --------------------------------------------------
dt        = 0.0014   # [s]
peak_freq = 10.0     # [Hz]
max_freq  = peak_freq * 4
t_total   = 2.6      # [s]
lt        = int(t_total / dt)

dt_cfl = dt_CFL_acoustic(vp_max, FD_order, d_list=[dx, dy, dz], SP_bool=False)
write_log(log_file, f"\n--- CFL stability check ---")
write_log(log_file, f"  vmax={vp_max:.0f} m/s  FD_order={FD_order}  dx=dy=dz={dx} m")
write_log(log_file, f"  dt={dt:.4e} s   dt_CFL={dt_cfl:.4e} s   ratio={dt/dt_cfl:.3f}"
     f"  {'<-- UNSTABLE' if dt > dt_cfl else 'OK'}")
if dt > dt_cfl:
    raise SystemExit(f"dt={dt:.4e} > dt_CFL={dt_cfl:.4e}.  Reduce dt and re-run.")

t_axis     = np.arange(lt, dtype=np.float32) * dt
wavelet_ns = int(2 / peak_freq / dt)
tau        = t_axis - float(wavelet_ns) * dt
ricker     = ((1.0 - 2.0 * (np.pi * peak_freq * tau) ** 2)
              * np.exp(-(np.pi * peak_freq * tau) ** 2)).astype(np.float32)
source_func = ricker[:, np.newaxis]   # (lt, 1)

plot_wavelet(ricker, dt, peak_freq,
             save_path=os.path.join(data_dir, 'plot_wavelet.png'))






# =============================================================================
# Build ShotGather3D
# =============================================================================
# Sources: explicit list → 2 shots (diagonal pair)
sx_array, sy_array = build_regular_2d_grid_pos(
    x_range=(30, nx-30, 30),
    y_range=[ny//4, ny//2, 3*ny//4],
)
shot_nums   = len(sx_array)
sz_array    = np.ones_like( sx_array   )

# Receivers: regular 2-D grid
gx_array, gy_array = build_regular_2d_grid_pos(
    x_range=(5, nx - 5, 2),
    y_range=(5, ny - 5, 2),
)
receiver_nums   = len(  gx_array  )
gz_array          = np.ones_like( gx_array   )

gather_obj = ShotGather3D.fixed_spread(
    sx_array, sy_array, sz_array,
    gx_array, gy_array, gz_array,
    source_func, dt, lt, wavelet_ns, max_freq,
)

write_log(log_file, f"  {gather_obj}")
write_log(log_file, f"  shot_nums       ={shot_nums}        sx={np.unique(sx_array).tolist()}")
write_log(log_file, f"  receiver_nums   ={receiver_nums}    gx={np.unique(gx_array).tolist()}")


rx_axis    = np.unique(gx_array) * dx
ry_axis    = np.unique(gy_array) * dy
nrx        = len(np.unique(gx_array))
nry        = len(np.unique(gy_array))

iy_rec_mid = nry // 2
ix_rec_mid = nrx // 2

# -- Acquisition geometry plots -----------------------------------------------
plot_source_distribution(
    sx_array, sy_array,
    nx, ny, dx, dy,
    title='Source distribution',
    save_path=os.path.join(data_dir, 'plot_source_distribution.png'),
)
plot_receiver_distribution(
    gx_array, gy_array,
    nx, ny, dx, dy,
    title='Receiver distribution',
    save_path=os.path.join(data_dir, 'plot_receiver_distribution.png'),
)


# -- Checkpoint ---------------------------------------------------------------
ck_interval             = 100
checkpoint_para_obj     = CheckpointPara3D(interval=ck_interval, device='host',
                               nyquist_ns=int(  gather_obj.get_src(0).nyquist_ns)   )
write_log(log_file, f"  ck_interval={int(checkpoint_para_obj.interval)}  nyquist_ns={int(checkpoint_para_obj.nyquist_ns)}")




if pml_type=="cpml":
    alpha_max_cfs = float(np.pi * peak_freq)
    pml_obj = PML_convolution(
        dims_list = [nz, ny, nx],
        bu=pml_width, bd=pml_width,
        bb=pml_width, bf=pml_width,
        bl=pml_width, br=pml_width,
        dz=dz, dy=dy, dx=dx,
        vmax      = vp_max * 1.1,
        dt        = dt,
        R         = 1e-5,
        N         = 2,
        alpha_max = alpha_max_cfs,
        kappa_max = 1.0,
    )
elif pml_type=="soch":
    pml_obj   = PML_sochacki(dims_list=[nz, ny, nx],
                 bu=pml_width, bd=pml_width,
                 bb=pml_width, bf=pml_width,
                 bl=pml_width, br=pml_width,
                 attenuation_coeff = 200.0,
                 attenuation_power = 2.0,
                 attenuation_type  = "cos",
                 free_surface_bool = False,
                 )
else:
    pml_obj   = PML_sponge(dims_list=[nz, ny, nx],
                 bu=pml_width, bd=pml_width,
                 bb=pml_width, bf=pml_width,
                 bl=pml_width, br=pml_width,
                 # attenuation_coeff = 200.0,
                 attenuation_power = 2.0,
                 attenuation_type  = "cos",
                 free_surface_bool = False,
                 )

plot_pml_attenuation(pml_obj, os.path.join(data_dir, 'PML_attenuation.png'))



# -- Solver -------------------------------------------------------------------
_t0 = time.perf_counter()
solver_obj = Acoustic3D_FWI(
    FD_order           = FD_order,
    TIME_M             = 2,
    TIME_N             = 1,
    block_tuple        = None,
    log_file           = log_file,
    shared_memory_bool = False,
    dims_for_block     = pml_obj.N_list, 
)
_timing['solver_init'] = time.perf_counter() - _t0
write_log(log_file, f"  [time] solver_init = {_timing['solver_init']:.2f} s")





# =============================================================================
# FWI operator pair
# =============================================================================
_fwi_iter_cache = {}   # checkpoints + illumination, shared between fwi_G and fwi_GT
_fwi_G_count    = [0]  # call counter for logging
_fwi_GT_count   = [0]


def _as_model_array(m_arr):
    """Return a contiguous float32 model with shape (nz, ny, nx)."""
    m_np = cp.asnumpy(m_arr) if isinstance(m_arr, cp.ndarray) else np.asarray(m_arr)
    ###sometimes,    we can need 1D vector     
    if m_np.shape == (nz, ny, nx):
        return np.ascontiguousarray(m_np.astype(np.float32, copy=False))
    if m_np.size == nz * ny * nx:
        return np.ascontiguousarray(m_np.reshape(nz, ny, nx).astype(np.float32, copy=False))
    raise ValueError(
        f"model must have shape {(nz, ny, nx)} or size {nz * ny * nx}, got {m_np.shape}"
    )


def fwi_G(m_arr, cache_checkpoints=True):
    """
    Forward operator.
    Runs all shots with the given velocity model, caches checkpoint lists
    (illumination moved to CPU), and returns stacked seismograms as
    numpy (shot_nums, lt, nr).
    """
    _fwi_G_count[0] += 1
    m_arr = _as_model_array(m_arr)
    write_log(log_file, f"\n{'='*52}")
    write_log(log_file, f"  fwi_G_count={_fwi_G_count[0]}  vp=[{m_arr.min():.0f}, {m_arr.max():.0f}] m/s")
    write_log(log_file, f"{'='*52}")

    cal_model_obj = ModelPara3D(cp.asarray(m_arr), dz, dy, dx)
    
    _fwi_iter_cache.clear()
    cal_all = []
    

    if cache_checkpoints:
        save_checkpoints=cache_checkpoints,
        illumination_arr_variable="p2"
        checkpoint_for_call_obj = checkpoint_para_obj
    else:
        save_checkpoints=cache_checkpoints,
        illumination_arr_variable=False
        checkpoint_for_call_obj = None


    _t_fwi_G = time.perf_counter()
    for shot_id in gather_obj:
        shot  = gather_obj[shot_id]
        src_obj = gather_obj.get_src(shot_id)
        rec_obj = gather_obj.get_rec(shot_id)


        _t_shot = time.perf_counter()
        forward_dict = solver_obj.forward_v1(
            cal_model_obj, pml_obj, src_obj, rec_obj,
            checkpoint_para_obj=checkpoint_for_call_obj,

            save_checkpoints=cache_checkpoints,
            illumination_arr_variable=illumination_arr_variable,
        )
        
        cal_data_i = forward_dict['recordings']
        cal_all.append(cal_data_i)

        if cache_checkpoints:
            _fwi_iter_cache[shot_id] = {
                'checkpoints_list': forward_dict['checkpoints_list'],
                'illumination_arr': cp.asnumpy(forward_dict['illumination_arr']),
            }


        write_log(log_file, f"  fwi_G  shot {shot_id+1}/{shot_nums}"
             f"  sz={shot['sz']} sy={shot['sy']} sx={shot['sx']}"
             f"  cal_max={np.abs(cal_data_i).max():.4e}"
             f"  time={time.perf_counter()-_t_shot:.2f}s")

    write_log(log_file, f"[fwi_G done]  total={time.perf_counter()-_t_fwi_G:.2f}s")
    if cache_checkpoints:
        write_log(log_file, f"  cached checkpoints for {len(_fwi_iter_cache)}/{shot_nums} shots")
    return np.stack(cal_all)   # (shot_nums, lt, nr)


def fwi_GT(residual, m_arr):
    """
    Adjoint operator.
    Uses checkpoint lists cached by the immediately preceding fwi_G call.
    residual shape: (shot_nums, lt, nr) — same shot order as fwi_G.
    Returns source-illumination-preconditioned gradient as numpy (nz, ny, nx).
    """
    _fwi_GT_count[0] += 1
    write_log(log_file, f"\n{'='*52}")
    write_log(log_file, f"  fwi_GT_count={_fwi_GT_count[0]}  residual shape={residual.shape} residual_max={np.abs(residual).max():.4e} ")
    write_log(log_file, f"{'='*52}")


    m_arr = _as_model_array(m_arr)
    missing = [shot_id for shot_id in gather_obj if shot_id not in _fwi_iter_cache]
    if missing:
        raise RuntimeError(
            "fwi_GT requires checkpoints cached by the immediately preceding "
            f"fwi_G(..., cache_checkpoints=True); missing shot IDs: {missing}"
        )

    cal_model_obj  = ModelPara3D(cp.asarray(m_arr), dz, dy, dx)
    grad_total = cp.zeros(pml_obj.inner_N_tuple, dtype=cp.float32)

    _t_fwi_GT = time.perf_counter()
    for shot_id, shot_id in enumerate(gather_obj):
        shot            = gather_obj[shot_id]
        src_obj         = gather_obj.get_src(shot_id)
        rec_obj         = gather_obj.get_rec(shot_id)
        forward_dict    = _fwi_iter_cache[shot_id]
        residual_i      = residual[shot_id]   # (lt, nr)

        illumination_i      = cp.asarray(forward_dict['illumination_arr'], dtype=cp.float32)
        checkpoints_list    = forward_dict['checkpoints_list']


        _t_shot = time.perf_counter()
        grad_i = solver_obj.adjoint_v1(
            cal_model_obj, pml_obj, src_obj, rec_obj,
            residual_i, checkpoints_list, checkpoint_para_obj,
            cross_correlation_variable="p_tt",
        )
        eps_i       =  0#cp.float32(1e-6) * illumination_i.max()
        grad_total += grad_i / (illumination_i + eps_i)

        write_log(log_file, f"  fwi_GT  shot {shot_id+1}/{shot_nums}"
             f"  sz={shot['sz']} sy={shot['sy']} sx={shot['sx']}"
             f"  grad_max={float(cp.abs(grad_i).max()):.4e}"
             f"  time={time.perf_counter()-_t_shot:.2f}s")

        del grad_i, illumination_i
        cp.get_default_memory_pool().free_all_blocks()

    _fwi_iter_cache.clear()

    grad_total[:pre_grad_length] = cp.float32(0.0)
    grad_np = cp.asnumpy(grad_total)
    write_log(log_file, f"[fwi_GT done]  grad_max={np.abs(grad_np).max():.4e}"
         f"  total={time.perf_counter()-_t_fwi_GT:.2f}s")
    return grad_np








# =============================================================================
# Run
# =============================================================================

# --- Observed data (true velocity) ---
write_log(log_file, f"\n{'='*52}")
write_log(log_file, f"  Observed data  ({shot_nums} shots, true velocity)")
write_log(log_file, f"{'='*52}")

_t0 = time.perf_counter()
obs_all = fwi_G(vp_true, cache_checkpoints=False)   # (shot_nums, lt, nr)

_timing['obs_forward'] = time.perf_counter() - _t0
write_log(log_file, f"  obs_all  shape={obs_all.shape}  {obs_all.nbytes/1024**2:.1f} MB")


# Store per-shot data in gather_obj and save/plot
plot_shot_list = [gather_obj.shot_nums//2-1,  gather_obj.shot_nums//2]
for shot_id in plot_shot_list:
    obs_data_i = obs_all[shot_id]
    gather_obj.set_data(shot_id, obs_data_i)


    np.save(os.path.join(data_dir, f'obs_data_shot{shot_id:03d}.npy'), obs_data_i)
    obs_data_i.T.tofile(os.path.join(data_dir, f'obs_data_shot{shot_id:03d}.bin'))


    _obs_2d = obs_data_i.reshape(lt, nry, nrx)
    plot_shot_gather(
        _obs_2d[:, iy_rec_mid, :], t_axis, rx_axis,
        title=f'Observed shot {shot_id}  x-mid-y (true vp)',
        save_path=os.path.join(data_dir, f'plot_obs_x_shot{shot_id:03d}.png'),
        r_label='Receiver x [m]',
    )
    plot_shot_gather(
        _obs_2d[:, :, ix_rec_mid], t_axis, ry_axis,
        title=f'Observed shot {shot_id}  y-mid-x (true vp)',
        save_path=os.path.join(data_dir, f'plot_obs_y_shot{shot_id:03d}.png'),
        r_label='Receiver y [m]',
    )




gather_save_path = os.path.join(data_dir, 'gather_obs.npz')
_t0 = time.perf_counter()
gather_obj.save(gather_save_path)
_timing['obs_save'] = time.perf_counter() - _t0
write_log(log_file, f"  Gather saved : {gather_save_path}"
     f"  ({os.path.getsize(gather_save_path)/1024**2:.1f} MB"
     f"  time={_timing['obs_save']:.2f}s)")







# =============================================================================
# Test: one forward + one adjoint  (smooth velocity, for verification)
# =============================================================================
write_log(log_file, f"\n{'='*52}")
write_log(log_file, f"  Test — one fwi_G + fwi_GT  (smooth velocity)")
write_log(log_file, f"{'='*52}")




# --- forward ---
_t0 = time.perf_counter()
cal_all_test = fwi_G(vp_smooth)                              # (shot_nums, lt, nr)
_timing['test_forward'] = time.perf_counter() - _t0
write_log(log_file, f"  cal_all_test  shape={cal_all_test.shape}"
      f"  max={np.abs(cal_all_test).max():.4e}")




# --- residual and misfit ---
residual_test = cal_all_test - obs_all                       # (shot_nums, lt, nr)
misfit_test   = 0.5 * float(np.sum(residual_test ** 2))
write_log(log_file, f"  misfit = 0.5*||cal-obs||^2 = {misfit_test:.6e}")




# --- plot cal and residual ---
for shot_id in plot_shot_list:
    _cal_2d = cal_all_test[shot_id].reshape(lt, nry, nrx)
    _res_2d = residual_test[shot_id].reshape(lt, nry, nrx)
    plot_shot_gather(
        _cal_2d[:, iy_rec_mid, :], t_axis, rx_axis,
        title=f'Cal shot {shot_id}  x-mid-y (smooth vp)',
        save_path=os.path.join(data_dir, f'plot_cal_x_shot{shot_id:03d}.png'),
        r_label='Receiver x [m]',
    )
    plot_shot_gather(
        _res_2d[:, iy_rec_mid, :], t_axis, rx_axis,
        title=f'Residual shot {shot_id}  x-mid-y (cal - obs)',
        save_path=os.path.join(data_dir, f'plot_residual_x_shot{shot_id:03d}.png'),
        r_label='Receiver x [m]',
    )


# --- adjoint (gradient) ---
_t0 = time.perf_counter()
grad_test = fwi_GT(residual_test, vp_smooth)                 # (nz, ny, nx)
_timing['test_adjoint'] = time.perf_counter() - _t0
write_log(log_file, f"  grad_test  shape={grad_test.shape}"
      f"  max={np.abs(grad_test).max():.4e}"
      f"  mean_abs={np.abs(grad_test).mean():.4e}")

np.save(os.path.join(data_dir, 'test_gradient.npy'), grad_test)
np.transpose(grad_test, (2, 1, 0)).tofile(os.path.join(data_dir, "test_gradient.bin"))

plot_gradient_slices(
    grad_test, ix_mid, iy_mid, iz_mid, x_axis, y_axis, z_axis,
    save_path=os.path.join(data_dir, 'plot_test_gradient.png'),
)







# --- FWI optimization loop ---
solver_dir = os.path.join(data_dir, './solver/')



solver_para_dict = solver_generate_solver_para_dict_func("lbfgs")

solver_para_dict["line_search_dict"]["reuse_alpha_bool"] =True;
solver_para_dict["line_search_dict"]["c1_rel"]    =0.05;
# solver_para_dict["line_search_dict"]["cg_trial_step"]    =0.01



solver_para_dict["mark_name"]       = "FWI3D"
solver_para_dict["forward"]         = fwi_G
solver_para_dict["adjoint"]         = fwi_GT
solver_para_dict["obs"]             = obs_all
solver_para_dict["initial_m"]       = vp_smooth
solver_para_dict["max_iter"]        = 80
solver_para_dict["max_snr"]         = 40
solver_para_dict["output_log_iter"] = [0, 1, 40, 80];
solver_para_dict["output_path"]     = solver_dir
solver_para_dict["log_file"]        = os.path.join(solver_dir, 'solver_log.txt')
solver_para_dict["return_dict"]     = True
solver_para_dict["solver_plot_func"]= solver_plot_func;


solver_para_dict["return_name_list"] = [
                                            "model",
                                            "gradient",
                                        ]


_t0 = time.perf_counter()
solver_dict = solver_nonlinear_optimization_func_v1(solver_para_dict)
_timing['fwi_optimization'] = time.perf_counter() - _t0




WR.dict_write_pkl( data_dir + "solver_dict.pkl",   solver_dict       );




vp_inv = solver_dict["final_model"].reshape(nz, ny, nx)
write_log(log_file, f"\n  FWI done  iters={solver_dict['final_iter_num']}"
     f"  stop={solver_dict['stop_reason']}"
     f"  time={_timing['fwi_optimization']:.2f}s")
write_log(log_file, f"  vp_inv  shape={vp_inv.shape}"
     f"  range=[{vp_inv.min():.0f}, {vp_inv.max():.0f}] m/s")

np.save(os.path.join(data_dir, 'vp_inv.npy'), vp_inv)
plot_model_slices(
    {'vp_true': vp_true, 'vp_smooth': vp_smooth, 'vp_inv': vp_inv},
    ix_mid, iy_mid, iz_mid, x_axis, y_axis, z_axis,
    title='FWI result',
    save_path=os.path.join(data_dir, 'plot_vp_inv.png'),
)


# =============================================================================
# Timing summary
# =============================================================================
_timing['total'] = time.perf_counter() - _t_total_start

write_log(log_file, f"\nAll results saved to {data_dir}/")
write_log(log_file, "\n" + "=" * 52)
write_log(log_file, "  Timing summary")
write_log(log_file, "=" * 52)
for _k, _v in _timing.items():
    write_log(log_file, f"  {_k:<28s}  {_v:8.2f} s")
write_log(log_file, "=" * 52)
write_log(log_file, "Done.")
