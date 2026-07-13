"""
params_3d.py -- Parameter container classes for 3-D acoustic FWI.

Array convention throughout this codebase:  [nz, ny, nx]  (C-contiguous, z first).
All spatial coordinates are in grid-point units (integer multiples of dz/dy/dx).
"""

import numpy as np
import cupy  as cp

from common import (
    generate_1D_array_with_tapering,
    expand_ND_with_boundary_cp,
)


# -----------------------------------------------------------------------------
class PML_convolution:
    """
    6-sided Convolutional Perfectly Matched Layer for the scalar acoustic wave equation.
    Unsplit C-PML formulation (Komatitsch & Martin, Geophysics 2007).

    Three scalar memory arrays ψ_x/ψ_y/ψ_z (same shape as padded wavefield)
    capture the recursive convolution for each spatial direction.

    Modified spatial derivative (one direction):
        ∂_x̃ p = (1/κ_x) ∂²p/∂x² + ψ_x
        ψ_x^n = b_x * ψ_x^{n-1} + a_x * (∂²p^n/∂x²)

    Modified Laplacian:
        Lap_cpml(p) = (1/κ_x) p_xx + (1/κ_y) p_yy + (1/κ_z) p_zz
                    + ψ_x + ψ_y + ψ_z

    Leapfrog update (no Sochacki damping):
        p^{n+1} = 2p^n - p^{n-1} + dt² v² Lap_cpml(p^n)

    Profile equations (following Komatitsch & Martin 2007, near Table 1):
        d(ξ)  = d_0 * ξ^N          with ξ ∈ [0,1]; ξ=0 at inner, ξ=1 at outer edge
        α(ξ)  = α_max * (1 - ξ)    maximum at inner edge, 0 at outer
        κ(ξ)  = 1 + (κ_max-1)*ξ^N
        d_0   = -(N+1)*vmax*ln(R) / (2L),  L = PML thickness in metres
        b     = exp(-(d/κ + α) * dt)
        a     = d / (κ*(d + κ*α)) * (b - 1)   [0 when denominator ≈ 0]

    Geometry interface is identical to PML_sochacki: inner_index, N_tuple, N_list,
    inner_N_list, inner_N_tuple, expand_vel.

    Parameters
    ----------
    dims_list  : [nz, ny, nx]   inner-model dimensions
    bu,bd      : z-top / z-bottom PML widths (grid points)
    bb,bf      : y-back / y-front PML widths
    bl,br      : x-left / x-right PML widths
    dz,dy,dx   : grid spacings [m]
    vmax       : maximum P-wave velocity [m/s]  (sets d_0)
    dt         : time step [s]
    R          : target reflection coefficient (<1, default 1e-6)
    N          : damping polynomial order (default 2)
    alpha_max  : max α frequency-shift [rad/s];  0 = classical PML
    kappa_max  : max κ (≥1);  1 = classical PML
    free_surface_bool : zero out top-PML attenuation for free-surface BC
    """

    def __init__(self,
                 dims_list,
                 bu: int   = 50, bd: int   = 50,
                 bb: int   = 50, bf: int   = 50,
                 bl: int   = 50, br: int   = 50,
                 dz: float = 10.0, dy: float = 10.0, dx: float = 10.0,
                 vmax:      float = 3000.0,
                 dt:        float = 1e-3,
                 R:         float = 1e-6,
                 N:         int   = 2,
                 alpha_max: float = 0.0,
                 kappa_max: float = 1.0,
                 free_surface_bool: bool = False,
                 ):
        
        self.pml_type = "cpml";
        
        nz, ny, nx = dims_list
        nnz = nz + bu + bd
        nny = ny + bb + bf
        nnx = nx + bl + br

        self.bu = np.int32(bu);  self.bd = np.int32(bd)
        self.bb = np.int32(bb);  self.bf = np.int32(bf)
        self.bl = np.int32(bl);  self.br = np.int32(br)
        self.nnz = np.int32(nnz); self.nny = np.int32(nny); self.nnx = np.int32(nnx)
        self.free_surface_bool = free_surface_bool

        self.N_list         = [int(nnz), int(nny), int(nnx)]
        self.N_tuple        = (int(nnz), int(nny), int(nnx))
        self.N_length       = nnz * nny * nnx
        self.dims           = self.N_list

        self.inner_N_list   = [int(nz),  int(ny),  int(nx)]
        self.inner_N_tuple  = (int(nz),  int(ny),  int(nx))
        self.inner_N_length = nz * ny * nx
        self.inner           = (slice(bu, bu + nz), slice(bb, bb + ny), slice(bl, bl + nx))
        self.inner_index     = self.inner

        self.expand_vel = lambda x: expand_ND_with_boundary_cp(
            x, [[bu, bd], [bb, bf], [bl, br]]
        )

        # Build 1D CPML profiles (NumPy float32) for each direction
        self.b_z, self.a_z, self.kappa_inv_z = PML_convolution._build_1d_profiles(
            nz, bu, bd, dz * bu, dz * bd, vmax, dt, R, N, alpha_max, kappa_max)
        self.b_y, self.a_y, self.kappa_inv_y = PML_convolution._build_1d_profiles(
            ny, bb, bf, dy * bb, dy * bf, vmax, dt, R, N, alpha_max, kappa_max)
        self.b_x, self.a_x, self.kappa_inv_x = PML_convolution._build_1d_profiles(
            nx, bl, br, dx * bl, dx * br, vmax, dt, R, N, alpha_max, kappa_max)

        if free_surface_bool:
            # Top z-PML: suppress attenuation so free-surface BC dominates
            self.b_z[:bu]         = np.float32(1.0)
            self.a_z[:bu]         = np.float32(0.0)
            self.kappa_inv_z[:bu] = np.float32(1.0)

    # ------------------------------------------------------------------
    @staticmethod
    def _build_1d_profiles(inner_width, left_pml, right_pml,
                           L_left_m, L_right_m,
                           vmax, dt, R, N, alpha_max, kappa_max):
        """
        Compute b, a, kappa_inv 1-D arrays for one spatial direction.
        Total length = left_pml + inner_width + right_pml.
        """
        total  = left_pml + inner_width + right_pml
        d      = np.zeros(total, dtype=np.float64)
        alpha  = np.zeros(total, dtype=np.float64)
        kappa  = np.ones( total, dtype=np.float64)

        # Left PML  (index 0 .. left_pml-1;  i=0 = outer edge, i=left_pml-1 = inner)
        if left_pml > 0 and L_left_m > 0.0:
            d0 = -(N + 1) * vmax * np.log(R) / (2.0 * L_left_m)
            for i in range(left_pml):
                xi      = float(left_pml - i) / left_pml   # 1=outer, 1/n≈inner
                d[i]     = d0 * xi ** N
                alpha[i] = alpha_max * (1.0 - xi)
                kappa[i] = 1.0 + (kappa_max - 1.0) * xi ** N

        # Right PML (index left_pml+inner_width .. total-1; j=0 = inner, j=right_pml-1 = outer)
        if right_pml > 0 and L_right_m > 0.0:
            d0 = -(N + 1) * vmax * np.log(R) / (2.0 * L_right_m)
            for j in range(right_pml):
                ix      = left_pml + inner_width + j
                xi      = float(j + 1) / right_pml         # 1/n≈inner, 1=outer
                d[ix]     = d0 * xi ** N
                alpha[ix] = alpha_max * (1.0 - xi)
                kappa[ix] = 1.0 + (kappa_max - 1.0) * xi ** N

        b      = np.exp(-(d / kappa + alpha) * dt)
        denom  = kappa * (d + kappa * alpha)
        mask   = np.abs(denom) > 1e-30
        a      = np.zeros_like(d)
        a[mask] = d[mask] / denom[mask] * (b[mask] - 1.0)

        return b.astype(np.float32), a.astype(np.float32), (1.0 / kappa).astype(np.float32)

    def __repr__(self):
        return (f"PML_convolution(nnz={self.nnz}, nny={self.nny}, nnx={self.nnx}, "
                f"bu={self.bu}, bd={self.bd}, bb={self.bb}, bf={self.bf}, "
                f"bl={self.bl}, br={self.br}, "
                f"free_surface={self.free_surface_bool})")

# -----------------------------------------------------------------------------
class PML_sochacki:
    """
    6-sided Perfectly Matched Layer with Sochacki damped wave equation.

    Parameters
    ----------
    model : ModelPara3D
        Used to determine inner-grid size.
    bu, bd : int   z-top, z-bottom PML widths (grid points)
    bb, bf : int   y-back,  y-front PML widths
    bl, br : int   x-left,  x-right PML widths
    attenuation_coeff : float
        Peak attenuation alpha_0. Typical: 50-200 for the Sochacki scheme.
    attenuation_power : float
        Exponent for the cosine taper (2 is typical).
    free_surface_bool : bool
        If True, zero out the top (z=0) boundary attenuation so the
        free-surface boundary condition can be applied there.
    """

    def __init__(self,
                 dims_list: list,
                 bu: int = 50, bd: int = 50,
                 bb: int = 50, bf: int = 50,
                 bl: int = 50, br: int = 50,
                 attenuation_coeff: float = 100.0,
                 attenuation_power: float = 2.0,
                 attenuation_type : str   = "cos",
                 free_surface_bool: bool  = False,
                 ):
        
        self.pml_type = "sochacki";
        self.bu = np.int32(bu)
        self.bd = np.int32(bd)
        self.bb = np.int32(bb)
        self.bf = np.int32(bf)
        self.bl = np.int32(bl)
        self.br = np.int32(br)

        self.attenuation_coeff = np.float32(attenuation_coeff)
        self.attenuation_power = np.float32(attenuation_power)
        self.attenuation_type  = attenuation_type
        self.free_surface_bool = free_surface_bool

        nz, ny, nx = dims_list
        nnz = nz + bu + bd
        nny = ny + bb + bf
        nnx = nx + bl + br

        self.nnz = np.int32(nnz)
        self.nny = np.int32(nny)
        self.nnx = np.int32(nnx)

        # Build 1-D attenuation profiles for each axis.
        # generate_1D_tapering: sponge_mode=False -> peak at boundaries, 0 in interior
        attenuation_1d_x_arr = generate_1D_array_with_tapering(0, nx, bl, br, decay_power=attenuation_power, decay_type=attenuation_type, tapering_or_not=False, module=cp).reshape(1, 1, nnx);
        attenuation_1d_y_arr = generate_1D_array_with_tapering(0, ny, bb, bf, decay_power=attenuation_power, decay_type=attenuation_type, tapering_or_not=False, module=cp).reshape(1, nny, 1);
        attenuation_1d_z_arr = generate_1D_array_with_tapering(0, nz, bu, bd, decay_power=attenuation_power, decay_type=attenuation_type, tapering_or_not=False, module=cp).reshape(nnz, 1, 1);

        attenuation_3d_arr = attenuation_coeff * ( cp.tile(attenuation_1d_x_arr, (nnz, nny, 1)) + cp.tile(attenuation_1d_y_arr, (nnz, 1, nnx)) + cp.tile(attenuation_1d_z_arr, (1, nny, nnx)) );

        # Free surface: suppress attenuation at the top so it acts as a free surface
        if free_surface_bool:
            attenuation_3d_arr[:bu, :, :] = cp.float32(0.0)

        self.attenuation_arr = cp.ascontiguousarray(attenuation_3d_arr.astype(cp.float32))

        # Convenience lambdas for padding velocity/density from inner to full grid
        self.expand_vel = lambda x: expand_ND_with_boundary_cp(
            x, [[bu, bd], [bb, bf], [bl, br]]
        )

        # Inner-region slice (strips PML from all sides)
        self.inner_index = (
            slice(bu, int(nz) + bu),
            slice(bb, int(ny) + bb),
            slice(bl, int(nx) + bl),
        )

        # Shape attributes — avoids recomputing elsewhere
        self.N_list         = [int(nnz), int(nny), int(nnx)]
        self.N_tuple        = (int(nnz), int(nny), int(nnx))
        self.N_length       = nnz * nny * nnx
        self.dims           = self.N_list

        self.inner_N_list   = [int(nz),  int(ny),  int(nx)]
        self.inner_N_tuple  = (int(nz),  int(ny),  int(nx))
        self.inner_N_length = nz * ny * nx

    def __repr__(self):
        return (f"PML_sochacki(nnz={self.nnz}, nny={self.nny}, nnx={self.nnx}, "
                f"bu={self.bu}, bd={self.bd}, bb={self.bb}, bf={self.bf}, "
                f"bl={self.bl}, br={self.br}, "
                f"free_surface={self.free_surface_bool})")


# -----------------------------------------------------------------------------
class PML_sponge:
    """
    Pure-sponge absorbing boundary condition.

    Each time step the wavefield is multiplied element-wise by a 3-D taper:
        p^{n+1} *= attenuation_arr
    where attenuation_arr = 1 everywhere inside the model and smoothly
    decays toward 0 at the six outer boundary faces.

    The wave equation itself is the standard leap-frog with no extra damping
    term and no memory variables — simpler and cheaper than Sochacki or C-PML.

    Geometry interface identical to PML_sochacki / PML_convolution:
    inner_index, N_tuple, N_list, inner_N_list, expand_vel.

    Parameters
    ----------
    dims_list         : [nz, ny, nx]  inner-model dimensions
    bu,bd,bb,bf,bl,br : PML widths (grid points)
    attenuation_power       : exponent for the cosine taper (2 is typical)
    attenuation_type        : 'cos' | 'linear'
    free_surface_bool : suppress top-z sponge so free surface applies there
    """

    def __init__(self,
                 dims_list:        list,
                 bu: int = 50, bd: int = 50,
                 bb: int = 50, bf: int = 50,
                 bl: int = 50, br: int = 50,
                 attenuation_power:       float = 2.0,
                 attenuation_type:        str   = 'cos',
                 free_surface_bool: bool  = False,
                 ):
        nz, ny, nx = dims_list
        nnz = nz + bu + bd
        nny = ny + bb + bf
        nnx = nx + bl + br

        self.pml_type = "sponge";
        self.bu = np.int32(bu);  self.bd = np.int32(bd)
        self.bb = np.int32(bb);  self.bf = np.int32(bf)
        self.bl = np.int32(bl);  self.br = np.int32(br)
        self.nnz = np.int32(nnz); self.nny = np.int32(nny); self.nnx = np.int32(nnx)
        self.attenuation_power       = float(attenuation_power)
        self.attenuation_type        = attenuation_type
        self.free_surface_bool = free_surface_bool

        self.N_list         = [int(nnz), int(nny), int(nnx)]
        self.N_tuple        = (int(nnz), int(nny), int(nnx))
        self.N_length       = nnz * nny * nnx
        self.dims           = self.N_list

        self.inner_N_list   = [int(nz),  int(ny),  int(nx)]
        self.inner_N_tuple  = (int(nz),  int(ny),  int(nx))
        self.inner_N_length = nz * ny * nx
        self.inner_index    = (
            slice(bu, bu + nz),
            slice(bb, bb + ny),
            slice(bl, bl + nx),
        )

        self.expand_vel = lambda x: expand_ND_with_boundary_cp(
            x, [[bu, bd], [bb, bf], [bl, br]]
        )

        # Build 3-D taper: 1 in interior, decays to 0 at outer faces.
        # tapering_or_not=True → center_value=1, outer edge=0 cosine decay.
        t1d_x = generate_1D_array_with_tapering(
            1, nx, bl, br, attenuation_power, attenuation_type, tapering_or_not=True, module=cp
        ).reshape(1, 1, nnx)
        t1d_y = generate_1D_array_with_tapering(
            1, ny, bb, bf, attenuation_power, attenuation_type, tapering_or_not=True, module=cp
        ).reshape(1, nny, 1)
        t1d_z = generate_1D_array_with_tapering(
            1, nz, bu, bd, attenuation_power, attenuation_type, tapering_or_not=True, module=cp
        ).reshape(nnz, 1, 1)

        # Product taper: corners are most aggressively damped
        taper_3d = t1d_x * t1d_y * t1d_z

        if free_surface_bool:
            taper_3d[:bu, :, :] = cp.float32(1.0)

        self.attenuation_arr = cp.ascontiguousarray(taper_3d.astype(cp.float32))

    def __repr__(self):
        return (f"PML_sponge(nnz={self.nnz}, nny={self.nny}, nnx={self.nnx}, "
                f"bu={self.bu}, bd={self.bd}, bb={self.bb}, bf={self.bf}, "
                f"bl={self.bl}, br={self.br}, "
                f"free_surface={self.free_surface_bool})")


# -----------------------------------------------------------------------------
class ModelPara3D:
    """
    Velocity and density model on a regular 3-D grid.

    Shapes must be (nz, ny, nx).
    Grid spacings dx, dy, dz are in metres.
    """

    def __init__(self,
                 vp:      cp.ndarray,
                 dz: float, dy: float, dx: float,
                 ):
        assert vp.ndim == 3, "vp must be 3-D: [nz, ny, nx]"
        self.vp      = cp.ascontiguousarray(vp.astype(cp.float32))

        self.dz = np.float32(dz);
        self.dy = np.float32(dy);
        self.dx = np.float32(dx);
        nz, ny, nx = vp.shape
        self.nz = np.int32(nz);
        self.ny = np.int32(ny);
        self.nx = np.int32(nx);

        self.dims = [nz, ny, nx];
        self.intervals = [dz, dy, dx];
        self.dtype = self.vp.dtype;


    def __repr__(self):
        return (f"ModelPara3D(nz={self.nz}, ny={self.ny}, nx={self.nx}, "
                f"dz={self.dz}, dy={self.dy}, dx={self.dx})")




# -----------------------------------------------------------------------------
class SrcPara3D:
    """
    Source time function and source positions.

    Parameters
    ----------
    source_func : np.ndarray or cp.ndarray, shape (lt, ns)
        Source signal (time x number-of-simultaneous-sources).
    sz_arr, sy_arr, sx_arr : 1-D int arrays of length ns
        Source grid positions.
    dt : float
        Time-step size [s].
    lt : int
        Total number of time steps.
    wavelet_ns : int
        Half-length of the wavelet (source is added only for it < 2*wavelet_ns).
    """

    def __init__(self,
                 source_func,
                 sz_arr, sy_arr, sx_arr,
                 dt:         float,
                 lt:         int,
                 wavelet_ns: int,
                 max_freq  : float = 0,
                 ):
        self.source_func = cp.ascontiguousarray(
            cp.asarray(source_func, dtype=cp.float32))
        self.sz_arr = np.asarray(sz_arr, dtype=np.int32)
        self.sy_arr = np.asarray(sy_arr, dtype=np.int32)
        self.sx_arr = np.asarray(sx_arr, dtype=np.int32)
        self.dt         = np.float32(dt)
        self.lt         = np.int32(lt)
        self.wavelet_ns = np.int32(wavelet_ns)
        self.shot_num   = np.int32(len(sx_arr))
        self.max_freq   = float(max_freq)

        if max_freq == 0:
            self.nyquist_dt = float(dt)
            self.nyquist_ns = np.int32(1)
        else:
            self.nyquist_dt = 1.0 / (2.0 * max_freq)
            self.nyquist_ns = np.int32(max(1, int(self.nyquist_dt / dt)))

    def __repr__(self):
        return f"SrcPara3D(lt={self.lt}, dt={self.dt}, shot_num={self.shot_num})"


# -----------------------------------------------------------------------------
class RecPara3D:
    """
    Receiver positions and recording storage.

    Parameters
    ----------
    gz_arr, gy_arr, gx_arr : 1-D int arrays
        Receiver grid positions.
    module : np or cp
        Module used to allocate recording arrays.
        Use np to store on host (saves GPU memory), cp to keep on GPU.
    """

    def __init__(self,
                 gz_arr, gy_arr, gx_arr,
                 module=np,
                 ):
        self.gz_arr = np.asarray(gz_arr, dtype=np.int32)
        self.gy_arr = np.asarray(gy_arr, dtype=np.int32)
        self.gx_arr = np.asarray(gx_arr, dtype=np.int32)
        self.module = module
        self.receiver_num = np.int32(len(gx_arr))

    def __repr__(self):
        return f"RecPara3D(nr={self.receiver_num})"


# -----------------------------------------------------------------------------
class AcqPara3D:
    """
    Acquisition geometry: groups SrcPara3D and RecPara3D together.

    This class is provided as a convenience wrapper so that a single
    acquisition object can be passed around instead of two separate ones.
    """

    def __init__(self, src: SrcPara3D, rec: RecPara3D):
        self.src = src
        self.rec = rec

    def __repr__(self):
        return f"AcqPara3D({self.src}, {self.rec})"


# -----------------------------------------------------------------------------
class CheckpointPara3D:
    """
    Checkpoint settings for gradient computation.

    Parameters
    ----------
    interval : int
        Save a checkpoint (p1, p2) every *interval* time steps.
        Smaller -> more memory, less recomputation; larger -> less memory.
    device : str
        'cuda'  - keep checkpoints on GPU  (fast access, GPU-memory heavy)
        'host'  - pin on CPU RAM           (slower transfer, saves GPU memory)
    """

    def __init__(self,
                 interval:    int = 100,
                 device:      str = 'cuda',
                 nyquist_ns:  int = 1,
                 ):
        assert device in ('cuda', 'host'), "device must be 'cuda' or 'host'"
        nyquist_ns = max(1, int(nyquist_ns))
        # Round interval UP to the nearest multiple of nyquist_ns so that
        # subsampled frames align perfectly at every segment boundary.
        if interval % nyquist_ns != 0:
            interval = ((interval + nyquist_ns - 1) // nyquist_ns) * nyquist_ns
            print(f"  CheckpointPara3D: interval adjusted to {interval} "
                  f"(multiple of nyquist_ns={nyquist_ns})")
        self.interval    = np.int32(interval)
        self.nyquist_ns  = np.int32(nyquist_ns)
        self.device      = device


    def allocate_checkpoints_list(self, lt: int, wavefield_shape: tuple):
        """
        Pre-allocate checkpoint storage arrays.

        Returns list of dicts, each holding {'p1': array, 'p2': array}.
        """
        num_checkpoints = int(lt) // int(self.interval) + 1
        if self.device == 'cuda':
            module = cp
        else:
            module = np

        checkpoints_list = []
        for _ in range(num_checkpoints):
            checkpoints_list.append({
                'p1': module.zeros(wavefield_shape, dtype=module.float32),
                'p2': module.zeros(wavefield_shape, dtype=module.float32),
            })
        return checkpoints_list

    def allocate_checkpoints_dict(self, lt: int, wavefield_shape: tuple):
        """Backward-compatible alias for allocate_checkpoints_list()."""
        return self.allocate_checkpoints_list(lt, wavefield_shape)


# -----------------------------------------------------------------------------
class ShotGather3D:
    """
    Multi-shot acquisition container.

    Internal storage is a dict keyed by shot ID (int).  Each entry holds:

        'sz'  : int            source depth grid index
        'sy'  : int            source crossline grid index
        'sx'  : int            source inline grid index
        'gz'  : np.ndarray     receiver depth indices  (nr,)
        'gy'  : np.ndarray     receiver crossline indices (nr,)
        'gx'  : np.ndarray     receiver inline indices (nr,)
        'data': np.ndarray or None  observed seismogram (lt, nr)

    Shared time parameters (same for all shots):
        source_func, dt, lt, wavelet_ns, max_freq

    Convenience constructors
    ------------------------
    Fixed-spread (land surveys: same receivers for every shot)::

        gather = ShotGather3D.fixed_spread(
            sx_arr, sy_arr, sz_arr, gz, gy, gx,
            source_func, dt, lt, wavelet_ns, max_freq)

    Towed-streamer (marine: receivers move with source)::

        gather = ShotGather3D.towed_streamer(
            sx_arr, sy_arr, sz_arr, gz_list, gy_list, gx_list,
            source_func, dt, lt, wavelet_ns, max_freq)

    Example usage in a multi-shot gradient loop::

        for shot_id in gather:
            src_i = gather.get_src(shot_id)
            rec_i = gather.get_rec(shot_id)
            obs_i = solver.forward(obs_model, pml, src_i, rec_i)['recordings']
            gather.set_data(shot_id, obs_i)
    """

    def __init__(self,
                 shots:       dict,
                 source_func,
                 dt:          float,
                 lt:          int,
                 wavelet_ns:  int,
                 max_freq:    float = 0.0):
        self.shots_dict       = {int(k): dict(v) for k, v in shots.items()}
        self.source_func = source_func
        self.dt          = float(dt)
        self.lt          = int(lt)
        self.wavelet_ns  = int(wavelet_ns)
        self.max_freq    = float(max_freq)
        self.shot_nums    = len(shots)

    def __len__(self):  return self.shot_nums
    def __repr__(self): return f"ShotGather3D(shot_nums={self.shot_nums})"

    def __iter__(self):
        """Yield shot IDs in ascending order."""
        return iter(sorted(self.shots_dict.keys()))

    def __getitem__(self, shot_id: int) -> dict:
        """Return the raw shot dict for shot_id."""
        return self.shots_dict[int(shot_id)]

    # ------------------------------------------------------------------
    def get_src(self, shot_id: int) -> 'SrcPara3D':
        """Build a SrcPara3D object for the given shot."""
        shot_entry_dict = self.shots_dict[int(shot_id)]
        return SrcPara3D(
            self.source_func,
            sz_arr=np.array([shot_entry_dict['sz']], dtype=np.int32),
            sy_arr=np.array([shot_entry_dict['sy']], dtype=np.int32),
            sx_arr=np.array([shot_entry_dict['sx']], dtype=np.int32),
            dt=self.dt, lt=self.lt,
            wavelet_ns=self.wavelet_ns, max_freq=self.max_freq,
        )

    def get_rec(self, shot_id: int, module=np) -> 'RecPara3D':
        """Build a RecPara3D object for the given shot."""
        shot_entry_dict = self.shots_dict[int(shot_id)]
        return RecPara3D(shot_entry_dict['gz'], shot_entry_dict['gy'], shot_entry_dict['gx'], module=module)

    def set_data(self, shot_id: int, data: np.ndarray):
        """Store observed seismogram (lt, nr) for the given shot."""
        self.shots_dict[int(shot_id)]['data'] = data

    def get_data(self, shot_id: int):
        """Return stored observed seismogram, or None if not yet set."""
        return self.shots_dict[int(shot_id)].get('data', None)

    # ------------------------------------------------------------------
    def subsample(self, indices) -> 'ShotGather3D':
        """Return a new ShotGather3D with only the selected shot IDs."""
        indices = [int(i) for i in indices]
        return ShotGather3D(
            {i: self.shots_dict[i] for i in indices},
            self.source_func, self.dt, self.lt,
            self.wavelet_ns, self.max_freq,
        )

    # ------------------------------------------------------------------
    @classmethod
    def fixed_spread(cls,
                     sx_arr, sy_arr, sz_arr,
                     gx, gy, gz,
                     source_func,
                     dt: float, lt: int, wavelet_ns: int,
                     max_freq: float = 0.0) -> 'ShotGather3D':
        """
        Fixed-spread: same receiver array for every shot.

        Parameters
        ----------
        sx_arr, sy_arr, sz_arr : 1-D int arrays, length = shot_nums
        gz, gy, gx             : 1-D int arrays, shared receiver positions
        """
        gz = np.asarray(gz, dtype=np.int32)
        gy = np.asarray(gy, dtype=np.int32)
        gx = np.asarray(gx, dtype=np.int32)
        shots_dict = {}
        for i, (sz_i, sy_i, sx_i) in enumerate(
                zip(np.asarray(sz_arr), np.asarray(sy_arr), np.asarray(sx_arr))):
            shots_dict[i] = {
                'sz': int(sz_i), 'sy': int(sy_i), 'sx': int(sx_i),
                'gz': gz, 'gy': gy, 'gx': gx, 'data': None,
            }
        return cls(shots_dict, source_func, dt, lt, wavelet_ns, max_freq)

    # ------------------------------------------------------------------
    @classmethod
    def towed_streamer(cls,
                       sx_arr, sy_arr, sz_arr,
                       gx_list, gy_list, gz_list,
                       source_func,
                       dt: float, lt: int, wavelet_ns: int,
                       max_freq: float = 0.0) -> 'ShotGather3D':
        """
        Towed-streamer: each shot has its own receiver positions.

        Parameters
        ----------
        sx_arr, sy_arr, sz_arr   : 1-D int arrays, length = shot_nums
        gz_list, gy_list, gx_list: lists of 1-D int arrays (one per shot)
        """
        shots_dict = {}
        for i, (sz_i, sy_i, sx_i, gz_i, gy_i, gx_i) in enumerate(
                zip(np.asarray(sz_arr), np.asarray(sy_arr), np.asarray(sx_arr),
                    gz_list, gy_list, gx_list)):
            shots_dict[i] = {
                'sz': int(sz_i), 'sy': int(sy_i), 'sx': int(sx_i),
                'gz': np.asarray(gz_i, dtype=np.int32),
                'gy': np.asarray(gy_i, dtype=np.int32),
                'gx': np.asarray(gx_i, dtype=np.int32),
                'data': None,
            }
        return cls(shots_dict, source_func, dt, lt, wavelet_ns, max_freq)

    # ------------------------------------------------------------------
    def save(self, path: str):
        """
        Save the entire ShotGather3D to a .npz file, including all observed
        data stored via set_data().

        Reconstruct with ShotGather3D.load(path).

        Parameters
        ----------
        path : str
            Output file path.  '.npz' is appended by numpy if not present.
        """
        source_func_np = (cp.asnumpy(self.source_func)
                          if isinstance(self.source_func, cp.ndarray)
                          else np.asarray(self.source_func, dtype=np.float32))

        shot_ids_arr = np.array(sorted(self.shots_dict.keys()), dtype=np.int64)
        arrays_dict = {
            '_dt':          np.float32(self.dt),
            '_lt':          np.int32(self.lt),
            '_wavelet_ns':  np.int32(self.wavelet_ns),
            '_max_freq':    np.float32(self.max_freq),
            '_shot_ids':    shot_ids_arr,
            '_source_func': source_func_np,
        }
        for shot_id in shot_ids_arr:
            shot_entry_dict = self.shots_dict[int(shot_id)]
            shot_prefix_str = f'shot_{int(shot_id):06d}'
            arrays_dict[f'{shot_prefix_str}_sz']   = np.array([shot_entry_dict['sz']], dtype=np.int32)
            arrays_dict[f'{shot_prefix_str}_sy']   = np.array([shot_entry_dict['sy']], dtype=np.int32)
            arrays_dict[f'{shot_prefix_str}_sx']   = np.array([shot_entry_dict['sx']], dtype=np.int32)
            arrays_dict[f'{shot_prefix_str}_gz']   = np.asarray(shot_entry_dict['gz'], dtype=np.int32)
            arrays_dict[f'{shot_prefix_str}_gy']   = np.asarray(shot_entry_dict['gy'], dtype=np.int32)
            arrays_dict[f'{shot_prefix_str}_gx']   = np.asarray(shot_entry_dict['gx'], dtype=np.int32)
            data = shot_entry_dict.get('data', None)
            arrays_dict[f'{shot_prefix_str}_data'] = (np.asarray(data, dtype=np.float32)
                                     if data is not None
                                     else np.zeros((0,), dtype=np.float32))
        np.savez(path, **arrays_dict)

    @classmethod
    def load(cls, path: str) -> 'ShotGather3D':
        """
        Load a ShotGather3D previously saved with save().

        Parameters
        ----------
        path : str
            Path to .npz file (with or without the .npz extension).
        """
        npz_file    = np.load(path)
        dt          = float(npz_file['_dt'])
        lt          = int(npz_file['_lt'])
        wavelet_ns  = int(npz_file['_wavelet_ns'])
        max_freq    = float(npz_file['_max_freq'])
        source_func = npz_file['_source_func']
        shot_ids_list = npz_file['_shot_ids'].tolist()

        shots_dict = {}
        for shot_id in shot_ids_list:
            shot_prefix_str = f'shot_{int(shot_id):06d}'
            data_arr = npz_file[f'{shot_prefix_str}_data']
            shots_dict[int(shot_id)] = {
                'sz':   int(npz_file[f'{shot_prefix_str}_sz'][0]),
                'sy':   int(npz_file[f'{shot_prefix_str}_sy'][0]),
                'sx':   int(npz_file[f'{shot_prefix_str}_sx'][0]),
                'gz':   npz_file[f'{shot_prefix_str}_gz'],
                'gy':   npz_file[f'{shot_prefix_str}_gy'],
                'gx':   npz_file[f'{shot_prefix_str}_gx'],
                'data': data_arr if data_arr.size > 0 else None,
            }
        return cls(shots_dict, source_func, dt, lt, wavelet_ns, max_freq)
