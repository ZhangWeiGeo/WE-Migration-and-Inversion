"""
Wave_acoustic_3D_FWI.py  --  3-D constant-density acoustic FWI solver.

Public interface
----------------
Acoustic3D_FWI  -- single class wrapping forward propagation and
                   adjoint-state gradient computation.

  solver = Acoustic3D_FWI(FD_order=8, block_tuple=None,
                          dims_for_block=pml.N_list)

  # forward pass
  result = solver.forward_v1(model, pml, src, rec,
                              save_checkpoints=True,
                              checkpoint_para_obj=ck_para)

  # gradient via adjoint
  gradient = solver.adjoint_v1(model, pml, src, rec,
                                residual, result['checkpoints_list'], ck_para)

Supported absorbing boundary conditions
----------------------------------------
The ABC is selected automatically from the type of the pml object passed to
forward_v1 / adjoint_v1 (via pml_obj.pml_type):

  PML_sochacki    (pml_type='sochacki')
    Sochacki damped leapfrog:
      p³ = [(2−α²dt²)/(1+αdt)] p²
         − [(1− αdt)/(1+αdt)] p¹
         + [dt²v²/(1+αdt)] ∇²p²

  PML_sponge      (pml_type='sponge')
    Standard leapfrog followed by element-wise taper:
      p³ = 2p² − p¹ + dt²v²∇²p²
      p³ *= taper_arr

  PML_convolution (pml_type='cpml')
    Unsplit C-PML (Komatitsch & Martin 2007), standard leapfrog with
    modified Laplacian built from memory variables ψ_x, ψ_y, ψ_z:
      ψ_d^n = b_d ψ_d^{n-1} + a_d ∂²p^n/∂d²
      p³ = 2p² − p¹ + dt²v² [(1/κ_x)p_xx+(1/κ_y)p_yy+(1/κ_z)p_zz
                              + ψ_x + ψ_y + ψ_z]

Gradient formulation (v-parameterisation)
-----------------------------------------
  δJ/δv = (2/v) Σ_t [v²∇²p(t)] · q(t)

where q is the adjoint wavefield driven by the data residual at receivers.
The gradient is computed by the adjoint-state / checkpointing method:
  Step 0 -- forward_v1 with true velocity    → observed recordings (model data )

  Step 1 -- forward_v1 with smooth velocity  → cal recordings + checkpoints
  Step 2 -- adjoint_v1 segments LAST → FIRST:
              (a) reload checkpoint, re-run forward, save cross-correlation
                  variable at every nyquist_ns step
              (b) advance adjoint q backward through the segment
              (c) accumulate gradient on the inner (PML-free) grid, PML.inner_index
"""

import sys, os, time
import numpy as np
import cupy  as cp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


from FD_operators import (
    build_fd_lap_3D,
    build_fd_dxx_3D,
    build_fd_dyy_3D,
    build_fd_dzz_3D,
    build_fd_dxx_dyy_dzz_3D,
)

from common import (
    candidate_block_func,
    FD_second_derivative_coeff,
    FD_first_derivative_coeff_stagger,
    FD_first_derivative_coeff_standard,
    FD_multiple_angle_formula_2cos_with_even_order_taylor_coeff,

    dt_CFL_acoustic,
    allocate_N_Narray,
    cal_grid_reverse,
    load_FD2d_kernels,
    load_FD3d_kernels,
    load_FD3d_shared_kernels_32x16x1,
    load_FD3d_shared_kernels_8x8x8,
    load_FD3d_shared_kernels_16x16x2,
    load_FD3d_shared_kernels_16x8x4,
    load_wave_kernels,
    acoustic_Sochacki,
    acoustic_Sochacki_lw,
    acoustic_cpml_leapfrog,
    acoustic_cpml_update_and_leapfrog,
    save_oneslice,
    load_oneslice,
    cuda_record_time_dict,
    cpu_record_time_dict,
)

from params_3d import (
    ModelPara3D,
    PML_sochacki,
    PML_convolution,
    PML_sponge,
    SrcPara3D,
    RecPara3D,
    CheckpointPara3D,
    ShotGather3D,
)




# -----------------------------------------------------------------------------
class Acoustic3D_FWI:
    """
    3-D constant-density acoustic FWI solver.

    Supports three absorbing boundary conditions (ABC) selected automatically
    from the ABC object passed to each call:
        PML_sochacki    -- Sochacki damped leapfrog
        PML_sponge      -- standard leapfrog + multiply-by-taper
        PML_convolution -- unsplit C-PML (Komatitsch & Martin 2007)

    Core public methods
    -------------------
    forward_v1  : forward wavefield propagation → recordings / checkpoints /
                  source illumination
    adjoint_v1  : adjoint-state gradient via checkpoint-based re-run

    All ABC paths share the same source injection (_add_source) and receiver
    recording logic; only the extrapolation kernel differs per path.

    Parameters
    ----------
    FD_order : int
        Spatial finite-difference order (even; e.g. 4, 8, 10, 12).
        Stencil radius = FD_order // 2.
    FD_coefficient_method : int
        Coefficient set for the 2nd spatial derivative:
          0 -- Taylor / scaled-binomial-window  (Chu & Stoffa, default)
          1 -- Zhang & Yao (2009) optimised
          2 -- Miao & Zhang (2020) minimum-norm optimised
    TIME_M : int
        Even integer controlling Lax-Wendroff high-order time accuracy.
        TIME_M=2 (default) → standard 2nd-order leapfrog.
        TIME_M=4, 6 → M-n Lax-Wendroff; applies TIME_M*TIME_N//2
        additional Laplacian passes per step.
    TIME_N : int
        Polynomial order for Lax-Wendroff (default 1).
    block_tuple : tuple or None
        CUDA thread-block shape (bx, by, bz), e.g. (32, 8, 2).
        Pass None to trigger automatic benchmarking; requires dims_for_block.
    block_size_list : list[int]
        Total-thread-count targets for the auto-tune candidate list
        (default [512, 1024]).
    log_file : str
        Path to the plain-text run log (opened in append mode).
    shared_memory_bool : bool
        Reserved for future shared-memory kernel selection; currently unused.
    dims_for_block : list[int]
        Padded grid shape [nnz, nny, nnx] used only when block_tuple=None
        to size the auto-tune benchmark problem.
    """

    def __init__(self,
                 FD_order:               int   = 10,
                 FD_coefficient_method:  int   = 0,

                 TIME_M:                 int   = 2,
                 TIME_N:                 int   = 1,

                 block_tuple:            tuple = None,
                 block_size_list:        list  = [512, 1024],
                 log_file:               str   = "FWI3D_log.txt",
                 shared_memory_bool:     bool  = False,
                 dims_for_block:         list  = None,
                 ):
        """
        Initialise the solver: compute FD coefficients, compile CUDA kernels,
        and select (or benchmark) the CUDA thread-block shape.

        All constructor parameters are documented in the class docstring above.
        On return self.block_tuple is set and the initialisation summary is
        written to log_file.
        """
        # --- spatial FD coefficients ---
        self.FD_order        = np.int32(FD_order)
        self.fd_stencil_radius = np.int32(FD_order // 2)
        coeff_second_derivative_arr = FD_second_derivative_coeff(FD_coefficient_method, FD_order)
        coeff_first_derivative_stagger_arr = FD_first_derivative_coeff_stagger(0, FD_order)

        self.fd_coeff_second_d   = cp.asarray(coeff_second_derivative_arr, dtype=cp.float32)
        self.fd_coeff_first_stagger_d = cp.asarray(coeff_first_derivative_stagger_arr, dtype=cp.float32)

        self.fd_coeff_first_standard_d = cp.asarray(FD_first_derivative_coeff_standard(method=0, order=self.FD_order, dtype=np.float32), dtype=cp.float32)



        # --- Lax-Wendroff high-order time coefficients ---
        self.TIME_M       = np.int32(TIME_M);
        if TIME_M%2!=0:
            sys.exit("TIME_M must be even");

        self.TIME_N         = np.int32(TIME_N);
        self.TIME_MN        = np.int32(TIME_M * TIME_N);
        self.TIME_MN_half   = np.int32(TIME_M * TIME_N//2);
        coeff_lax_wendroff_arr = FD_multiple_angle_formula_2cos_with_even_order_taylor_coeff(
                n=self.TIME_N, order_even=self.TIME_M, abs_bool = True, scale = 2.0, np_array_bool = True,
            );
        self.coeff_lax_wendroff_d = cp.asarray(coeff_lax_wendroff_arr, dtype=cp.float32);



        # self.fd_2d_kernel_dict  = load_FD2d_kernels(log_file)
        self.fd_3d_kernel_dict  = load_FD3d_kernels(log_file)
        self.wave_kernel_dict   = load_wave_kernels(log_file)



        self.candidate_block_list = candidate_block_func(block_size_list);

        self.log_file           = log_file
        self.shared_memory_bool = shared_memory_bool
        self._shared_tag        = "none"


        self.block_tuple = block_tuple


        self.wavefield_variable_names_set = ('p1', 'p2', 'p3', 'p_t', 'p_tt')
        self.pml_type_names_set = ('soch', 'cpml', 'conv', 'spon')

        init_locals_snapshot_dict = dict(locals())
        self._log(Acoustic3D_FWI._format_init_log(init_locals_snapshot_dict, dict(vars(self))))



    # -------------------------------------------------------------------------
    # -- helpers ---------------------------------------------------------------
    # -------------------------------------------------------------------------

    @staticmethod
    def _format_init_log(init_locals: dict, self_vars: dict) -> str:
        """
        Automatically format __init__ locals and self.* attributes for the init log.

        Rules:
          - Skips 'self' and dunder names.
          - Callables, modules, and dicts whose values are callable are noted
            as '[skipped]' rather than expanded.
          - cupy / numpy arrays are shown with dtype, shape, and values.
          - Lists of tuples (e.g. candidate_block_list) are shown one entry per line.
        """
        import types

        def _is_loggable(val) -> bool:
            if callable(val) or isinstance(val, types.ModuleType):
                return False
            if isinstance(val, dict) and val and any(callable(v) for v in val.values()):
                return False
            return True

        def _fmt(val) -> str:
            if isinstance(val, cp.ndarray):
                arr = cp.asnumpy(val)
                return (f"cupy.{val.dtype}  shape={tuple(val.shape)}\n"
                        f"      {np.array2string(arr, precision=6, suppress_small=True, separator=', ', max_line_width=96)}")
            if isinstance(val, np.ndarray):
                return (f"numpy.{val.dtype}  shape={tuple(val.shape)}\n"
                        f"      {np.array2string(val, precision=6, suppress_small=True, separator=', ', max_line_width=96)}")
            if isinstance(val, (list, tuple)) and val and isinstance(val[0], tuple):
                inner = "".join(f"\n      {item}" for item in val)
                return f"{type(val).__name__}  len={len(val)}{inner}"
            return repr(val)

        def _render_section(title: str, d: dict) -> str:
            lines_list = [f"\n[{title}]\n"]
            for name in sorted(d):
                if name == 'self' or name.startswith('__'):
                    continue
                val = d[name]
                if _is_loggable(val):
                    lines_list.append(f"  {name:<28s} = {_fmt(val)}\n")
                else:
                    lines_list.append(f"  {name:<28s}   [{type(val).__name__} — skipped]\n")
            return "".join(lines_list)

        return (
            "\n" + "=" * 60 + "\n"
            "  Acoustic3D_FWI  Initialization\n"
            + "=" * 60
            + _render_section("Input / local variables", init_locals)
            + _render_section("Instance attributes  (self.*)", self_vars)
            + "=" * 60 + "\n"
        )


    def _load_shared_for_block(self, block_tuple: tuple):
        """Load shared-memory lap kernel for `block_tuple` into fd_3d_kernel_dict if available."""
        """I do not get any computational benefits. You do not delete the code."""
        block_to_loader_dict = {
            (32, 16, 1):  load_FD3d_shared_kernels_32x16x1,
            (8,  8,  8):  load_FD3d_shared_kernels_8x8x8,
            (16, 16, 2):  load_FD3d_shared_kernels_16x16x2,
            (16,  8,  4): load_FD3d_shared_kernels_16x8x4,
        }
        kernel_loader_func = block_to_loader_dict.get(block_tuple)
        if kernel_loader_func is not None:
            shared_kernel_dict = kernel_loader_func(self.log_file)
            self.fd_3d_kernel_dict.update(shared_kernel_dict)
            self._shared_tag = "x".join(str(b) for b in block_tuple)
            self._log(f"  Shared-memory kernels loaded ({self._shared_tag}): "
                      f"{list(shared_kernel_dict.keys())}\n")
        else:
            self._shared_tag = f"global_{block_tuple}"
            self._log(f"  No shared-memory kernel for block {block_tuple}; using global kernel.\n")


    def _auto_optimize_block(self, N_list: list, nnz_radius: int, nny_radius: int, nnx_radius: int,
                        n_bench: int = 30):
        '''   '''



    def _check_cfl(self, wave_context_dict: dict, model_obj: ModelPara3D, src_obj: SrcPara3D):
        """
        CFL stability check using the sum-of-coefficients criterion (Liu 2014).

        Computes dt_CFL_max = 2 / (vmax · sqrt(sum_coe · d_sum_recip)) and
        prints the ratio dt / dt_CFL_max to the log.  A WARNING is logged if
        the ratio exceeds 1.0 (simulation will diverge).

        Parameters
        ----------
        wave_context_dict : context dict returned by any _build_context_* call;
                            must contain 'velocity_squared_arr'
        model_obj         : ModelPara3D providing dx, dy, dz
        src_obj           : SrcPara3D providing dt
        """
        velocity_max = float(cp.sqrt(wave_context_dict['velocity_squared_arr'].max()).get())
        dt     = float(self.dt)
        dt_cfl_max = dt_CFL_acoustic(
            velocity_max, int(self.FD_order),
            d_list=[float(model_obj.dx), float(model_obj.dy), float(model_obj.dz)],
            SP_bool=False,
        )
        cfl_ratio = dt / dt_cfl_max
        info_message = (f"CFL check: vmax={velocity_max:.0f}m/s  dt={dt:.2e}s  "
               f"dt_max={dt_cfl_max:.4e}s  ratio={cfl_ratio:.4f}")
        if cfl_ratio > 1.0:
            warning_message = (f"\n*** WARNING: dt/dt_max={cfl_ratio:.3f} > 1.0 -- "
                    f"simulation will DIVERGE!  Use dt <= {dt_cfl_max:.4e} s ***\n")
            self._log(warning_message)
        else:
            self._log(info_message + "  OK\n")


    def _add_source(self, wave_context_dict: dict, pml_obj: PML_sochacki, target, src_obj: SrcPara3D, time_step_index: int):
        """
        Inject source signal into `target` wavefield at forward time step `time_step_index`.

        Injection is skipped only when `time_step_index` exceeds the time axis of
        source_func (shape[0]).  This lets source_func be any 2-D array
        (lt_src, ns) -- including plane-wave sources -- without a hard-coded
        wavelet length limit.
        """
        if time_step_index >= src_obj.source_func.shape[0]:
            return

        source_signal_arr = cp.ascontiguousarray(src_obj.source_func[time_step_index, :] * self.dt_squared)

        self.wave_kernel_dict['add_source_signal_kernel_3D'](
            self.cuda_grid_1d_tuple, self.block_1d_tuple,
            (target,
             wave_context_dict['source_grid_kx_arr'],
             wave_context_dict['source_grid_ky_arr'],
             wave_context_dict['source_grid_kz_arr'],
             source_signal_arr,
             cp.int32(pml_obj.N_list[2]),
             cp.int32(pml_obj.N_list[1]),
             cp.int32(pml_obj.N_list[0]),
             cp.int32(int(src_obj.shot_num)),
             cp.int32(1)),
        )


    def _build_context_sochacki(self, model_obj: ModelPara3D, pml_obj: PML_sochacki, src_obj: SrcPara3D):
        """
        Pre-compute all GPU arrays required by the Sochacki time loop.

        Called once before the time loop.  Results are passed to
        _extrapolation_sochacki_pml() and _add_source() at every step.
        Sets self.dt, self.dt_squared, self.cuda_grid_tuple, self.block_1d_tuple,
        and self.cuda_grid_1d_tuple as side-effects shared with _add_source.

        Derived quantities
        ------------------
        velocity_squared_arr           : v²(x)  on the full padded grid
        attenuation_arr_dt             : α(x) · dt
        reciprocal_1_attenuation_arr_dt: 1 / (1 + α·dt)  — Sochacki leapfrog
                                         coefficient
        operator_dict['lap_3D']        : pre-bound Laplacian lambda
        source_grid_k{z,y,x}_arr       : source positions in padded coordinates
        free_surface_index_arr         : indices for antisymmetric BC, or None
        lax_wendroff_{sum,q}_buffer_arr: scratch arrays for LW high-order time
                                         (None when TIME_MN_half == 1)

        Returns
        -------
        dict   wave context consumed by _extrapolation_sochacki_pml and
               _add_source; keys match the names listed above.
        """

        self.dt         = np.float32(src_obj.dt)
        self.dt_squared = cp.float32(self.dt * self.dt)


        vp_extended_arr         = pml_obj.expand_vel(model_obj.vp)
        velocity_squared_arr    = cp.ascontiguousarray((vp_extended_arr * vp_extended_arr).astype(cp.float32))

        attenuation_arr      = pml_obj.attenuation_arr
        attenuation_arr_dt   = (attenuation_arr * cp.float32(self.dt)).astype(cp.float32)
        reciprocal_1_attenuation_arr_dt = (cp.float32(1.0) / (cp.float32(1.0) + attenuation_arr_dt)).astype(cp.float32)


        self.cuda_grid_tuple    = cal_grid_reverse(pml_obj.N_list, self.block_tuple)
        self.block_1d_tuple     = (512,)
        self.cuda_grid_1d_tuple = ( (int(pml_obj.N_length) + 512 - 1) // 512,)

        nnz_radius = pml_obj.nnz - 2 * int(self.fd_stencil_radius)
        nny_radius = pml_obj.nny - 2 * int(self.fd_stencil_radius)
        nnx_radius = pml_obj.nnx - 2 * int(self.fd_stencil_radius)

        operator_dict = {}
        lap_operator = build_fd_lap_3D(self.fd_3d_kernel_dict, self.cuda_grid_tuple, self.block_tuple,
                                 N_list=[nnz_radius, nny_radius, nnx_radius],
                                 d_list=[float(model_obj.dz), float(model_obj.dy), float(model_obj.dx)],
                                 coe_2_d=self.fd_coeff_second_d)
        operator_dict['lap_3D'] = lap_operator


        source_grid_kz_arr = cp.asarray(src_obj.sz_arr + pml_obj.bu, dtype=cp.int32)
        source_grid_ky_arr = cp.asarray(src_obj.sy_arr + pml_obj.bb, dtype=cp.int32)
        source_grid_kx_arr = cp.asarray(src_obj.sx_arr + pml_obj.bl, dtype=cp.int32)

        free_surface_index_arr = (np.arange(1, int(self.fd_stencil_radius) + 1)
                  if pml_obj.free_surface_bool else None)

        # LW high-order time buffers (only needed when MN/2 > 1)
        if int(self.TIME_MN_half) > 1:
            lax_wendroff_sum_buffer_arr = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
            lax_wendroff_q_buffer_arr   = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
        else:
            lax_wendroff_sum_buffer_arr = None
            lax_wendroff_q_buffer_arr   = None


        return dict(
            velocity_squared_arr=velocity_squared_arr,
            attenuation_arr_dt=attenuation_arr_dt,
            reciprocal_1_attenuation_arr_dt=reciprocal_1_attenuation_arr_dt,
            operator_dict=operator_dict,
            
            source_grid_kz_arr=source_grid_kz_arr,
            source_grid_ky_arr=source_grid_ky_arr,
            source_grid_kx_arr=source_grid_kx_arr,
            
            free_surface_index_arr=free_surface_index_arr,
            pml_top_width=int(pml_obj.bu),
            
            lax_wendroff_sum_buffer_arr=lax_wendroff_sum_buffer_arr,
            lax_wendroff_q_buffer_arr=lax_wendroff_q_buffer_arr,
        )


    def _extrapolation_sochacki_pml(self, wave_context_dict: dict, p1_arr, p2_arr, p3_arr, laplacian_buffer_arr):
        """
        Sochacki time step + free-surface BC + optional Lax-Wendroff high-order time correction.

        Writes new wavefield IN-PLACE into p3_arr.
        laplacian_buffer_arr is a scratch buffer for the Laplacian computation.

        When TIME_MN_half > 1, applies the M-n LW scheme (paper Eq. 14):
          lw_sum = Σ_{k=1}^{MN/2} coe_mn_d[k] * (dt²v²∇²)^k * p2_arr
        with q_k computed iteratively: q_k = dt²v²Lap(q_{k-1}), q_0 = p2_arr.
        LW correction is applied over the full domain including PML.
        """
        operator_dict                   = wave_context_dict['operator_dict']
        reciprocal_1_attenuation_arr_dt = wave_context_dict['reciprocal_1_attenuation_arr_dt']
        attenuation_arr_dt              = wave_context_dict['attenuation_arr_dt']
        velocity_squared_arr            = wave_context_dict['velocity_squared_arr']
        dt_squared                      = self.dt_squared
        pml_top_width                   = wave_context_dict['pml_top_width']

        operator_dict['lap_3D'](p2_arr, laplacian_buffer_arr)

        if int(self.TIME_MN_half) == 1:
            # Standard 2nd-order: single Laplacian, original fused kernel
            acoustic_Sochacki(reciprocal_1_attenuation_arr_dt, attenuation_arr_dt,
                               p1_arr, p2_arr, velocity_squared_arr, laplacian_buffer_arr, dt_squared, p3_arr)
        else:
            # Lax-Wendroff: accumulate MN/2 iterated Laplacian terms
            # lw_sum = Σ_{k=1}^{MN/2} coe_mn_d[k] * (dt²v²∇²)^k p2_arr
            lax_wendroff_sum_arr    = wave_context_dict['lax_wendroff_sum_buffer_arr']
            lax_wendroff_q_arr      = wave_context_dict['lax_wendroff_q_buffer_arr']
            coeff_lax_wendroff_arr  = self.coeff_lax_wendroff_d

            # k=1: q_1 = dt²*v²*∇²p2_arr
            lax_wendroff_q_arr[...]   = dt_squared * velocity_squared_arr * laplacian_buffer_arr
            lax_wendroff_sum_arr[...] = coeff_lax_wendroff_arr[1] * lax_wendroff_q_arr

            # k=2..MN/2: q_k = dt²*v²*∇²(q_{k-1}), laplacian_buffer_arr reused as scratch
            for k in range(2, int(self.TIME_MN_half) + 1):
                operator_dict['lap_3D'](lax_wendroff_q_arr, laplacian_buffer_arr)
                lax_wendroff_q_arr[...] = dt_squared * velocity_squared_arr * laplacian_buffer_arr
                lax_wendroff_sum_arr   += coeff_lax_wendroff_arr[k] * lax_wendroff_q_arr

            acoustic_Sochacki_lw(reciprocal_1_attenuation_arr_dt, attenuation_arr_dt,
                                  p1_arr, p2_arr, lax_wendroff_sum_arr, p3_arr)

        if wave_context_dict['free_surface_index_arr'] is not None:
            for k in wave_context_dict['free_surface_index_arr']:
                # Antisymmetric free surface at z = pml_top_width:  p[pml_top_width-k] = -p[pml_top_width+k]
                p3_arr[pml_top_width - k, :, :] = -p3_arr[pml_top_width + k, :, :]


    # -------------------------------------------------------------------------
    # -- C-PML context and extrapolation (completely separate from Sochacki) --
    # -------------------------------------------------------------------------

    def _build_context_convolution(self, model_obj: ModelPara3D, pml_obj: PML_convolution,
                             src_obj: SrcPara3D) -> dict:
        """
        Pre-compute all GPU arrays required by the C-PML time loop.

        Sets the same self.cuda_grid_tuple / block_1d_tuple /
        cuda_grid_1d_tuple side-effects as _build_context_sochacki so
        that _add_source works identically for all ABC paths.

        The returned dict contains NO Sochacki attenuation arrays.
        Instead it stores the per-direction C-PML coefficients
        (b, a, kappa_inv) broadcast to 3-D shapes for element-wise GPU
        operations, plus separate dxx / dyy / dzz operators (C-PML needs
        individual second derivatives, not the combined Laplacian).

        Derived quantities
        ------------------
        velocity_squared_arr     : v²(x) on full padded grid
        operator_dict            : {'dxx_3D', 'dyy_3D', 'dzz_3D'}
        b_{x,y,z}_3d             : decay coefficient  b = exp(-(d/κ+α)·dt)
        a_{x,y,z}_3d             : update coefficient a = d/(κ(d+κα))·(b−1)
        kappa_inv_{x,y,z}_3d     : 1/κ  (stretching inverse)
        source_grid_k{z,y,x}_arr : source positions in padded coordinates
        free_surface_index_arr   : indices for antisymmetric BC, or None

        Returns
        -------
        dict  wave context consumed by _extrapolation_convolution and
              _add_source; keys match the names above.
        """
        self.dt         = np.float32(src_obj.dt)
        self.dt_squared = cp.float32(self.dt * self.dt)

        vp_extended_arr         = pml_obj.expand_vel(model_obj.vp)
        velocity_squared_arr    = cp.ascontiguousarray((vp_extended_arr * vp_extended_arr).astype(cp.float32))

        self.cuda_grid_tuple    = cal_grid_reverse(pml_obj.N_list, self.block_tuple)
        self.block_1d_tuple     = (512,)
        self.cuda_grid_1d_tuple = ((int(pml_obj.N_length) + 512 - 1) // 512,)

        nnz_radius = pml_obj.nnz - 2 * int(self.fd_stencil_radius)
        nny_radius = pml_obj.nny - 2 * int(self.fd_stencil_radius)
        nnx_radius = pml_obj.nnx - 2 * int(self.fd_stencil_radius)

        # Fused operator: reads p2 ONCE, writes dxx/dyy/dzz simultaneously (3× bandwidth saving)
        dxx_dyy_dzz_operator = build_fd_dxx_dyy_dzz_3D(
            self.fd_3d_kernel_dict, self.cuda_grid_tuple, self.block_tuple,
            N_list=[nnz_radius, nny_radius, nnx_radius],
            d_list=[float(model_obj.dz), float(model_obj.dy), float(model_obj.dx)],
            coe_2_d=self.fd_coeff_second_d,
        )
        operator_dict = {'dxx_dyy_dzz_3D': dxx_dyy_dzz_operator}


        dxx_operator = build_fd_dxx_3D(
            self.fd_3d_kernel_dict, self.cuda_grid_tuple, self.block_tuple,
            N_list=[nnz_radius, nny_radius, nnx_radius],
            d_list=[float(model_obj.dz), float(model_obj.dy), float(model_obj.dx)],
            coe_2_d=self.fd_coeff_second_d,
        )
        dyy_operator = build_fd_dyy_3D(
            self.fd_3d_kernel_dict, self.cuda_grid_tuple, self.block_tuple,
            N_list=[nnz_radius, nny_radius, nnx_radius],
            d_list=[float(model_obj.dz), float(model_obj.dy), float(model_obj.dx)],
            coe_2_d=self.fd_coeff_second_d,
        )
        dzz_operator = build_fd_dzz_3D(
            self.fd_3d_kernel_dict, self.cuda_grid_tuple, self.block_tuple,
            N_list=[nnz_radius, nny_radius, nnx_radius],
            d_list=[float(model_obj.dz), float(model_obj.dy), float(model_obj.dx)],
            coe_2_d=self.fd_coeff_second_d,
        )

        operator_dict['dxx_3D'] = dxx_operator
        operator_dict['dyy_3D'] = dyy_operator
        operator_dict['dzz_3D'] = dzz_operator



        # Broadcast 1-D CPML profiles to 3-D (shape-compatible for element-wise ops)
        nnz, nny, nnx = pml_obj.N_tuple
        b_x_3d      = cp.asarray(pml_obj.b_x.reshape(1, 1, nnx),  dtype=cp.float32)
        a_x_3d      = cp.asarray(pml_obj.a_x.reshape(1, 1, nnx),  dtype=cp.float32)
        ki_x_3d     = cp.asarray(pml_obj.kappa_inv_x.reshape(1, 1, nnx), dtype=cp.float32)
        b_y_3d      = cp.asarray(pml_obj.b_y.reshape(1, nny, 1),  dtype=cp.float32)
        a_y_3d      = cp.asarray(pml_obj.a_y.reshape(1, nny, 1),  dtype=cp.float32)
        ki_y_3d     = cp.asarray(pml_obj.kappa_inv_y.reshape(1, nny, 1), dtype=cp.float32)
        b_z_3d      = cp.asarray(pml_obj.b_z.reshape(nnz, 1, 1),  dtype=cp.float32)
        a_z_3d      = cp.asarray(pml_obj.a_z.reshape(nnz, 1, 1),  dtype=cp.float32)
        ki_z_3d     = cp.asarray(pml_obj.kappa_inv_z.reshape(nnz, 1, 1), dtype=cp.float32)

        source_grid_kz = cp.asarray(src_obj.sz_arr + pml_obj.bu, dtype=cp.int32)
        source_grid_ky = cp.asarray(src_obj.sy_arr + pml_obj.bb, dtype=cp.int32)
        source_grid_kx = cp.asarray(src_obj.sx_arr + pml_obj.bl, dtype=cp.int32)

        free_surface_index_arr = (np.arange(1, int(self.fd_stencil_radius) + 1)
                                  if pml_obj.free_surface_bool else None)

        return dict(
            velocity_squared_arr=velocity_squared_arr,
            operator_dict=operator_dict,
            b_x_3d=b_x_3d,  a_x_3d=a_x_3d,  kappa_inv_x_3d=ki_x_3d,
            b_y_3d=b_y_3d,  a_y_3d=a_y_3d,  kappa_inv_y_3d=ki_y_3d,
            b_z_3d=b_z_3d,  a_z_3d=a_z_3d,  kappa_inv_z_3d=ki_z_3d,
            source_grid_kz_arr=source_grid_kz,
            source_grid_ky_arr=source_grid_ky,
            source_grid_kx_arr=source_grid_kx,
            free_surface_index_arr=free_surface_index_arr,
            pml_top_width=int(pml_obj.bu),
        )


    def _extrapolation_convolution(self,
                             cpml_context:  dict,
                             p1_arr,  p2_arr,  p3_arr,
                             psi_x_arr, psi_y_arr, psi_z_arr,
                             cpml_scratch: dict):
        """
        C-PML time step (Komatitsch & Martin 2007, scalar acoustic adaptation).

        Algorithm per step:
          1. Compute individual 2nd derivatives: dxx, dyy, dzz of p2.
          2. Update memory variables in-place:
               ψ_d^n = b_d * ψ_d^{n-1} + a_d * ∂²p^n/∂d²
          3. Build modified Laplacian:
               Lap_cpml = (1/κ_x)dxx + (1/κ_y)dyy + (1/κ_z)dzz + ψ_x + ψ_y + ψ_z
          4. Standard leapfrog (no Sochacki damping):
               p3 = 2p2 - p1 + dt² v² Lap_cpml
          5. Optional antisymmetric free-surface correction.

        Parameters
        ----------
        psi_x/y/z_arr : persistent memory arrays (caller owns and resets as needed)
        cpml_scratch  : dict with pre-allocated GPU buffers
                        {'dxx', 'dyy', 'dzz', 'lap'}  all shape N_tuple
        """
        operator_dict        = cpml_context['operator_dict']
        velocity_squared_arr = cpml_context['velocity_squared_arr']
        dt_squared           = self.dt_squared

        dxx_buffer = cpml_scratch['dxx']
        dyy_buffer = cpml_scratch['dyy']
        dzz_buffer = cpml_scratch['dzz']


        # Step 1: compute dxx + dyy + dzz in ONE fused kernel — reads p2 only once; 
        # dont delete the array;  keep the dxx_3D dyy_3D dzz_3D
        operator_dict['dxx_dyy_dzz_3D'](p2_arr, dxx_buffer, dyy_buffer, dzz_buffer)
        # operator_dict['dxx_3D'](p2_arr, dxx_buffer)
        # operator_dict['dyy_3D'](p2_arr, dyy_buffer)
        # operator_dict['dzz_3D'](p2_arr, dzz_buffer)


        # Step 2: update memory variables (in-place, no temporary allocation)
        psi_x_arr[...] = cpml_context['b_x_3d'] * psi_x_arr + cpml_context['a_x_3d'] * dxx_buffer
        psi_y_arr[...] = cpml_context['b_y_3d'] * psi_y_arr + cpml_context['a_y_3d'] * dyy_buffer
        psi_z_arr[...] = cpml_context['b_z_3d'] * psi_z_arr + cpml_context['a_z_3d'] * dzz_buffer


        # Step 3: modified Laplacian + leapfrog (two merged into one fused kernel)
        acoustic_cpml_update_and_leapfrog(
            p1_arr, p2_arr, velocity_squared_arr, dt_squared,
            dxx_buffer, dyy_buffer, dzz_buffer,
            cpml_context['kappa_inv_x_3d'], cpml_context['kappa_inv_y_3d'], cpml_context['kappa_inv_z_3d'],
            psi_x_arr, psi_y_arr, psi_z_arr,
            p3_arr,
        )

        if cpml_context['free_surface_index_arr'] is not None:
            pml_top = cpml_context['pml_top_width']
            for k in cpml_context['free_surface_index_arr']:
                p3_arr[pml_top - k, :, :] = -p3_arr[pml_top + k, :, :]



    # -------------------------------------------------------------------------
    # -- Sponge context and extrapolation (completely separate from Sochacki) --
    # -------------------------------------------------------------------------

    def _build_context_sponge(self, model_obj: ModelPara3D, pml_obj: PML_sponge,
                               src_obj: SrcPara3D) -> dict:
        """
        Pre-compute all GPU arrays required by the pure-sponge time loop.

        Uses the same combined lap_3D operator as _build_context_sochacki,
        so the Lax-Wendroff high-order time scheme is also available for the
        sponge path.  The key difference: instead of Sochacki attenuation
        coefficient arrays, the context stores the 3-D taper array from
        PML_sponge.sponge_taper_arr (values ∈ [0, 1]).

        Derived quantities
        ------------------
        velocity_squared_arr             : v²(x) on full padded grid
        operator_dict['lap_3D']          : pre-bound Laplacian lambda
        sponge_taper_arr                 : element-wise taper (1=interior, →0 at faces)
        source_grid_k{z,y,x}_arr         : source positions in padded coordinates
        free_surface_index_arr           : indices for antisymmetric BC, or None
        lax_wendroff_{sum,q}_buffer_arr  : scratch for LW high-order time (or None)

        Returns
        -------
        dict  wave context consumed by _extrapolation_sponge and _add_source.
        """
        self.dt         = np.float32(src_obj.dt)
        self.dt_squared = cp.float32(self.dt * self.dt)

        vp_extended_arr         = pml_obj.expand_vel(model_obj.vp)
        velocity_squared_arr    = cp.ascontiguousarray(  (vp_extended_arr * vp_extended_arr).astype(cp.float32)  )

        self.cuda_grid_tuple    = cal_grid_reverse(pml_obj.N_list, self.block_tuple)
        self.block_1d_tuple     = (512,)
        self.cuda_grid_1d_tuple = ((int(pml_obj.N_length) + 512 - 1) // 512,)

        nnz_radius = pml_obj.nnz - 2 * int(self.fd_stencil_radius)
        nny_radius = pml_obj.nny - 2 * int(self.fd_stencil_radius)
        nnx_radius = pml_obj.nnx - 2 * int(self.fd_stencil_radius)

        lap_op = build_fd_lap_3D(
            self.fd_3d_kernel_dict, self.cuda_grid_tuple, self.block_tuple,
            N_list=[nnz_radius, nny_radius, nnx_radius],
            d_list=[float(model_obj.dz), float(model_obj.dy), float(model_obj.dx)],
            coe_2_d=self.fd_coeff_second_d,
        )
        operator_dict = {'lap_3D': lap_op}

        source_grid_kz = cp.asarray(src_obj.sz_arr + pml_obj.bu, dtype=cp.int32)
        source_grid_ky = cp.asarray(src_obj.sy_arr + pml_obj.bb, dtype=cp.int32)
        source_grid_kx = cp.asarray(src_obj.sx_arr + pml_obj.bl, dtype=cp.int32)

        free_surface_index_arr = (np.arange(1, int(self.fd_stencil_radius) + 1)
                                  if pml_obj.free_surface_bool else None)

        if int(self.TIME_MN_half) > 1:
            lw_sum_buf = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
            lw_q_buf   = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
        else:
            lw_sum_buf = None
            lw_q_buf   = None

        return dict(
            velocity_squared_arr=velocity_squared_arr,
            operator_dict=operator_dict,
            attenuation_arr=pml_obj.attenuation_arr,
            source_grid_kz_arr=source_grid_kz,
            source_grid_ky_arr=source_grid_ky,
            source_grid_kx_arr=source_grid_kx,
            free_surface_index_arr=free_surface_index_arr,
            pml_top_width=int(pml_obj.bu),
            lax_wendroff_sum_buffer_arr=lw_sum_buf,
            lax_wendroff_q_buffer_arr=lw_q_buf,
        )


    def _extrapolation_sponge(self, sponge_context: dict,
                               p1_arr, p2_arr, p3_arr,
                               laplacian_buffer_arr):
        """
        Pure-sponge time step.

        Algorithm:
          1. Standard leap-frog (+ optional Lax-Wendroff high-order time):
               p^{n+1} = 2p^n - p^{n-1} + dt² v² ∇²p^n
          2. Sponge taper (element-wise damp in boundary region):
               p^{n+1} *= attenuation_arr
          3. Optional antisymmetric free-surface correction.

        No Sochacki damping.  No memory variables.  Cheaper per step than
        Sochacki or C-PML; quality depends on taper width and profile.
        """
        operator_dict        = sponge_context['operator_dict']
        velocity_squared_arr = sponge_context['velocity_squared_arr']
        dt_squared           = self.dt_squared

        operator_dict['lap_3D'](p2_arr, laplacian_buffer_arr)

        if int(self.TIME_MN_half) == 1:
            acoustic_cpml_leapfrog(p1_arr, p2_arr, velocity_squared_arr, laplacian_buffer_arr, dt_squared, p3_arr)
        else:
            lw_sum = sponge_context['lax_wendroff_sum_buffer_arr']
            lw_q   = sponge_context['lax_wendroff_q_buffer_arr']
            coeff  = self.coeff_lax_wendroff_d
            lw_q[...]   = dt_squared * velocity_squared_arr * laplacian_buffer_arr
            lw_sum[...] = coeff[1] * lw_q
            for k in range(2, int(self.TIME_MN_half) + 1):
                operator_dict['lap_3D'](lw_q, laplacian_buffer_arr)
                lw_q[...]  = dt_squared * velocity_squared_arr * laplacian_buffer_arr
                lw_sum    += coeff[k] * lw_q
            p3_arr[...] = cp.float32(2.0) * p2_arr - p1_arr + lw_sum

        p2_arr *= sponge_context['attenuation_arr']
        p3_arr *= sponge_context['attenuation_arr']

        if sponge_context['free_surface_index_arr'] is not None:
            pml_top = sponge_context['pml_top_width']
            for k in sponge_context['free_surface_index_arr']:
                p3_arr[pml_top - k, :, :] = -p3_arr[pml_top + k, :, :]


    # -------------------------------------------------------------------------
    # -- CORE FORWARD ---------------------------------------------------------
    # -------------------------------------------------------------------------
    def forward_v1(self,
                model_obj:  ModelPara3D,
                pml_obj:    'PML_sochacki | PML_convolution | PML_sponge',
                src_obj:    SrcPara3D,
                rec_obj:    RecPara3D  = None,
                *,

                checkpoint_para_obj:     CheckpointPara3D = None,
                save_checkpoints:    bool = False,
                illumination_arr_variable: str = "",

                check_cfl_condition:             bool = False,
                ) -> dict:
        """
        Core 3-D acoustic forward propagation.

        Parameters
        ----------
        model_obj   : ModelPara3D
        pml_obj     : PML_sochacki (pml_type='sochacki') |
                      PML_convolution (pml_type='cpml'/'convolution') |
                      PML_sponge (pml_type='sponge')
        
        src_obj     : SrcPara3D
        rec_obj     : RecPara3D or None
        save_checkpoints    : save (p1, p2) every checkpoint_para_obj.interval steps
        checkpoint_para_obj : required when save_checkpoints=True
        illumination_arr_variable : accumulate Sum_t var^2 on inner grid

        Returns
        -------
        dict with any subset of:
          'recordings'       : np/cp array (lt, nr)
          'checkpoints_list' : list of dicts {'p1', 'p2'}
          'illumination_arr' : cp array (nz, ny, nx)

        Notes
        -----
        For pml_type='cpml'/'convolution': checkpoints store only (p1, p2); memory
        variables ψ are not checkpointed.  Adjoint resets ψ to zero at each segment
        re-run (small approximation in PML region; inner-grid gradient unaffected).
        """
        pml_type = pml_obj.pml_type
        assert pml_type[:4] in self.pml_type_names_set, \
            f"pml_type must start with 'soch'|'cpml'|'conv'|'spon', got '{pml_type}'"

        self._log(f"\n\n\n=== forward_v1  pml_type={pml_type} ===\n")
        time_start = time.time()
        time_dict  = {}


        # -- Part 1: Preprocessing ---------------------------------------------
        preprocessing_start_time = time.time()

        if pml_type[:4] == 'soch':
            wave_context_dict = self._build_context_sochacki(model_obj, pml_obj, src_obj)
        elif pml_type[:4] in ('cpml', 'conv'):
            wave_context_dict = self._build_context_convolution(model_obj, pml_obj, src_obj)
        else:  # sponge
            wave_context_dict = self._build_context_sponge(model_obj, pml_obj, src_obj)

        num_time_steps = int(src_obj.lt)
        dt              = self.dt
        two_dt          = cp.float32(2.0) * self.dt
        dt_squared      = self.dt_squared

        self._log_run_info('forward', src_obj, rec_obj, pml_obj)
        if check_cfl_condition:
            self._check_cfl(wave_context_dict, model_obj, src_obj)


        # -- Wavefields --------------------------------------------------------
        p1_arr, p2_arr, p3_arr = allocate_N_Narray(pml_obj.N_tuple, cp, N=3)

        # sochacki / sponge path: single Laplacian scratch buffer
        # convolution path: per-direction scratch + persistent memory variables
        if pml_type[:4] in ('soch', 'spon'):
            laplacian_buffer_arr = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
        else:
            cpml_psi_x = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
            cpml_psi_y = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
            cpml_psi_z = cp.zeros(pml_obj.N_tuple, dtype=cp.float32)
            cpml_scratch = {
                'dxx': cp.zeros(pml_obj.N_tuple, dtype=cp.float32),
                'dyy': cp.zeros(pml_obj.N_tuple, dtype=cp.float32),
                'dzz': cp.zeros(pml_obj.N_tuple, dtype=cp.float32),
            }


        # -- Receiver storage --------------------------------------------------
        if rec_obj is not None:
            num_receivers     = int(rec_obj.receiver_num)
            receiver_gz_arr   = cp.asarray(rec_obj.gz_arr + pml_obj.bu, dtype=cp.int32)
            receiver_gy_arr   = cp.asarray(rec_obj.gy_arr + pml_obj.bb, dtype=cp.int32)
            receiver_gx_arr   = cp.asarray(rec_obj.gx_arr + pml_obj.bl, dtype=cp.int32)
            recordings_arr    = rec_obj.module.zeros((num_time_steps, num_receivers), dtype=np.float32)
        else:
            recordings_arr = None


        # -- Checkpoints -------------------------------------------------------
        if save_checkpoints:
            assert checkpoint_para_obj is not None, "checkpoint_para_obj required"

            checkpoints_list     = checkpoint_para_obj.allocate_checkpoints_list(num_time_steps, pml_obj.N_tuple)
            checkpoint_step_interval = int(checkpoint_para_obj.interval)

            save_oneslice(checkpoints_list[0]['p1'], p1_arr)
            save_oneslice(checkpoints_list[0]['p2'], p2_arr)

        else:
            checkpoints_list         = None
            checkpoint_step_interval = None

        if illumination_arr_variable:
            if illumination_arr_variable not in self.wavefield_variable_names_set:
                raise ValueError(
                    f"illumination_arr_variable must be one of {sorted(self.wavefield_variable_names_set)}, "
                    f"got '{illumination_arr_variable}'"
                )
            illumination_arr = cp.zeros(model_obj.dims, dtype=cp.float32);
        else:
            illumination_arr = None;

        cp.cuda.Stream.null.synchronize()
        cpu_record_time_dict(time_dict, 'preprocessing', preprocessing_start_time, time.time())



        # -- Part 2: Time loop -------------------------------------------------
        cuda_event_start = cp.cuda.Event()
        cuda_event_end   = cp.cuda.Event()

        for time_step_index in range(num_time_steps):

            # 2-1. Add source to p2_arr FIRST (source enters Lap)
            cuda_event_start.record()
            self._add_source(wave_context_dict, pml_obj, p2_arr, src_obj, time_step_index)
            cuda_event_end.record()
            cuda_record_time_dict(time_dict, 'add_source', cuda_event_start, cuda_event_end)


            # 2-2. Extrapolation step  p1_arr,p2_arr -> p3_arr
            cuda_event_start.record()
            if pml_type[:4] == 'soch':
                self._extrapolation_sochacki_pml(wave_context_dict, p1_arr, p2_arr, p3_arr, laplacian_buffer_arr)
            elif pml_type[:4] in ('cpml', 'conv'):
                self._extrapolation_convolution(wave_context_dict, p1_arr, p2_arr, p3_arr,
                                                cpml_psi_x, cpml_psi_y, cpml_psi_z, cpml_scratch)
            else:  # sponge
                self._extrapolation_sponge(wave_context_dict, p1_arr, p2_arr, p3_arr, laplacian_buffer_arr)
            cuda_event_end.record()
            cuda_record_time_dict(time_dict, 'extrapolation', cuda_event_start, cuda_event_end)


            # 2-3. Record receivers from p3_arr
            if recordings_arr is not None:
                cuda_event_start.record()
                receiver_pressure_arr = p3_arr[receiver_gz_arr, receiver_gy_arr, receiver_gx_arr]
                if rec_obj.module is np:
                    recordings_arr[time_step_index, :] = cp.asnumpy(receiver_pressure_arr)
                else:
                    recordings_arr[time_step_index, :] = receiver_pressure_arr
                cuda_event_end.record()
                cuda_record_time_dict(time_dict, 'recordings', cuda_event_start, cuda_event_end)


            # 2-4. Illumination accumulation (inner region, no PML)
            if illumination_arr_variable:
                cuda_event_start.record()
                
                if illumination_arr_variable == 'p_tt':
                    p_tt = ((p3_arr - cp.float32(2.0)*p2_arr + p1_arr) / dt_squared )[pml_obj.inner_index]
                    illumination_arr += p_tt ** 2
                elif illumination_arr_variable == 'p_t':
                    p_t  = ((p3_arr - p1_arr) / two_dt)[pml_obj.inner_index]
                    illumination_arr += p_t ** 2

                elif illumination_arr_variable == 'p1':
                    illumination_arr += p1_arr[pml_obj.inner_index] ** 2
                elif illumination_arr_variable == 'p2':
                    illumination_arr += p2_arr[pml_obj.inner_index] ** 2
                elif illumination_arr_variable == 'p3':
                    illumination_arr += p3_arr[pml_obj.inner_index] ** 2
                
                cuda_event_end.record()
                cuda_record_time_dict(time_dict, 'illumination_arr', cuda_event_start, cuda_event_end)


            # 2-5. Checkpoint: save p2_arr/p3_arr BEFORE swap
            if checkpoints_list is not None and (time_step_index + 1) % checkpoint_step_interval == 0:
                cuda_event_start.record()
                checkpoint_index = (time_step_index + 1) // checkpoint_step_interval
                if checkpoint_index < len(checkpoints_list):
                    save_oneslice(checkpoints_list[checkpoint_index]['p1'], p2_arr)
                    save_oneslice(checkpoints_list[checkpoint_index]['p2'], p3_arr)
                cuda_event_end.record()
                cuda_record_time_dict(time_dict, 'checkpoint_save', cuda_event_start, cuda_event_end)

            # Wavefield exchange
            swap_arr = p1_arr; p1_arr, p2_arr, p3_arr = p2_arr, p3_arr, swap_arr



        total_elapsed_seconds = time.time() - time_start
        self._log_timing('forward', time_dict, total_elapsed_seconds)

        result_dict = {}
        if recordings_arr is not None:
            result_dict['recordings']       = recordings_arr
        if checkpoints_list is not None:
            result_dict['checkpoints_list'] = checkpoints_list
        if illumination_arr_variable:
            result_dict['illumination_arr'] = illumination_arr
        return result_dict




    # -------------------------------------------------------------------------
    def _log_run_info(self, func_name: str, src_obj, rec_obj, pml_obj: PML_sochacki):
        """
        Write a compact acquisition + solver summary to the log at the start of
        each forward / adjoint run.

        Printed fields: block shape, FD order, time scheme, padded grid size,
        dt, lt, wavelet_ns, nyquist_ns, shot_num, receiver_num, source and
        receiver positions (first two entries, truncated with '...' if more).
        """
        def _arr2str(arr):
            arr = np.asarray(arr).ravel()
            shown = arr[:2]
            suffix = '...' if len(arr) > 2 else ''
            return '[' + ', '.join(str(v) for v in shown) + (', ' + suffix if suffix else '') + ']'

        dt           = float(self.dt)
        nyquist_ns   = int(src_obj.nyquist_ns)
        shot_num     = int(src_obj.shot_num)
        num_receivers = int(rec_obj.receiver_num) if rec_obj is not None else 0
        nnz, nny, nnx = pml_obj.N_list
        lax_wendroff_tag_str = (f"M={int(self.TIME_M)} N={int(self.TIME_N)}"
                  f"  MN/2={int(self.TIME_MN_half)}"
                  f"  {'LW high-order' if int(self.TIME_MN_half) > 1 else 'standard 2nd-order'}")

        lines_list = [
            f"\n--- {func_name}() ---\n",
            f"  block         = {self.block_tuple}  shared_memory={self.shared_memory_bool}\n",
            f"  FD_order      = {int(self.FD_order)}\n",
            f"  TIME          = {lax_wendroff_tag_str}\n",
            f"  padded grid   = ({nnz}, {nny}, {nnx})  [nz, ny, nx]\n",
            f"  dt            = {dt:.4e} s\n",
            f"  lt            = {int(src_obj.lt)}  (wavelet_ns={int(src_obj.wavelet_ns)})\n",
            f"  nyquist_ns    = {nyquist_ns}  (max_freq={src_obj.max_freq:.1f} Hz  nyquist_dt={src_obj.nyquist_dt:.4e} s)\n",
            f"  shot_num      = {shot_num}\n",
            f"  receiver_num  = {num_receivers}\n",
            f"  src_obj z/y/x     = {_arr2str(src_obj.sz_arr)} / {_arr2str(src_obj.sy_arr)} / {_arr2str(src_obj.sx_arr)}\n",
        ]

        if rec_obj is not None:
            lines_list.append(
                f"  rec_obj z/y/x     = {_arr2str(rec_obj.gz_arr)} / {_arr2str(rec_obj.gy_arr)} / {_arr2str(rec_obj.gx_arr)}\n"
            )

        lines_list.append("---\n")
        self._log(''.join(lines_list))

    def _log(self, msg: str):
        """
        Append msg to self.log_file and simultaneously echo it to stdout.

        Used by all internal methods so every log entry appears both in the
        persistent text file and in the interactive terminal session.
        """
        with open(self.log_file, 'a') as f:
            f.write(msg)
        print(msg, end='')

    def _log_timing(self, func_name: str, time_dict: dict, total_elapsed_seconds: float):
        """
        Format and log the per-section GPU/CPU timing breakdown for one call.

        Each entry in time_dict is printed as:
            <section_name>  :  <seconds>  (<percentage>%)
        followed by a TOTAL line.

        Parameters
        ----------
        func_name            : label printed in the header line
        time_dict            : {section_name: elapsed_seconds} accumulated
                               during the call via cuda_record_time_dict /
                               cpu_record_time_dict
        total_elapsed_seconds: wall-clock time for the entire call
        """
        lines_list = [f"\n--- {func_name}() timing ---\n"]
        for key, val in time_dict.items():
            percentage = 100.0 * val / total_elapsed_seconds if total_elapsed_seconds > 0 else 0.0
            lines_list.append(f"  {key:<30s}: {val:9.3f} s  ({percentage:5.1f}%)\n")
        lines_list.append(f"  {'TOTAL':<30s}: {total_elapsed_seconds:9.3f} s\n")
        lines_list.append("---\n")
        self._log(''.join(lines_list))
