import numpy as np
import cupy  as cp


# -----------------------------------------------------------------------------
# 3D FD operator builder  (FD space, staggered grid)
# copy from define_cupy_derivative_F_space_3D(FD3d_dict, nnx_radiusadius, nny_radiusadius, nnz_radiusadius, dx, dy, dz, grid, block, coe_2_d, coe_1_d, radius, coe_1_standad_d=None):
# -----------------------------------------------------------------------------

def build_fd_operators_3D(FD3d_dict, nnz_radius, nny_radius, nnx_radius, dz, dy, dx, grid, block, coe_2_d, coe_1_d, radius, coe_1_standard_d=None):
    '''
    Note that all division is replaced with multiply.

    Array layout: [nz, ny, nx]  (C-contiguous, z first).
    Kernel arg order: (nnx_radius, nny_radius, nnz_radius) — x first as required by CUDA kernels.
    coe_1_standard_d: optional centered-difference coefficients;
                     when provided, adds div_3D / grad_3D / dx_3D / dy_3D / dz_3D.
    '''

    _idx2 = cp.float32(1.0/dx/dx)
    _idy2 = cp.float32(1.0/dy/dy)
    _idz2 = cp.float32(1.0/dz/dz)
    _idx  = cp.float32(1.0/dx)
    _idy  = cp.float32(1.0/dy)
    _idz  = cp.float32(1.0/dz)

    ### FD method for second-order derivatives
    lap_3D      = lambda x, y: FD3d_dict['lap_3D'](      grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx2, _idy2, _idz2, cp.int32(radius) ), );

    dxx_3D      = lambda x, y: FD3d_dict['dxx_3D'](      grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx2, cp.int32(radius) ), );
    dyy_3D      = lambda x, y: FD3d_dict['dyy_3D'](      grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy2, cp.int32(radius) ), );
    dzz_3D      = lambda x, y: FD3d_dict['dzz_3D'](      grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz2, cp.int32(radius) ), );

    ### staggered first-order FD operators
    div_3D_forw  = lambda x, y:            FD3d_dict['div_3D_forw'](  grid, block, (x, y,          coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, cp.int32(radius) ), );
    div_3D_back  = lambda x, y:            FD3d_dict['div_3D_back'](  grid, block, (x, y,          coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, cp.int32(radius) ), );

    grad_3D_forw = lambda x, y1, y2, y3:  FD3d_dict['grad_3D_forw']( grid, block, (x, y1, y2, y3, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, cp.int32(radius) ), );
    grad_3D_back = lambda x, y1, y2, y3:  FD3d_dict['grad_3D_back']( grid, block, (x, y1, y2, y3, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, cp.int32(radius) ), );

    dx_3D_forw  = lambda x, y: FD3d_dict['dx_3D_forw']( grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, cp.int32(radius) ), );
    dy_3D_forw  = lambda x, y: FD3d_dict['dy_3D_forw']( grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy, cp.int32(radius) ), );
    dz_3D_forw  = lambda x, y: FD3d_dict['dz_3D_forw']( grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz, cp.int32(radius) ), );

    dx_3D_back  = lambda x, y: FD3d_dict['dx_3D_back']( grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, cp.int32(radius) ), );
    dy_3D_back  = lambda x, y: FD3d_dict['dy_3D_back']( grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy, cp.int32(radius) ), );
    dz_3D_back  = lambda x, y: FD3d_dict['dz_3D_back']( grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz, cp.int32(radius) ), );

    '''center difference for first-order derivative'''
    if coe_1_standard_d is not None:
        div_3D  = lambda x, y:            FD3d_dict['div_3D'](  grid, block, (x, y,          coe_1_standard_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, cp.int32(radius) ), );
        grad_3D = lambda x, y1, y2, y3:  FD3d_dict['grad_3D']( grid, block, (x, y1, y2, y3, coe_1_standard_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, cp.int32(radius) ), );
        dx_3D   = lambda x, y: FD3d_dict['dx_3D']( grid, block, (x, y, coe_1_standard_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, cp.int32(radius) ), );
        dy_3D   = lambda x, y: FD3d_dict['dy_3D']( grid, block, (x, y, coe_1_standard_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy, cp.int32(radius) ), );
        dz_3D   = lambda x, y: FD3d_dict['dz_3D']( grid, block, (x, y, coe_1_standard_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz, cp.int32(radius) ), );

    operator_dict = {}
    local_vars    = locals()
    for var_name, var_value in local_vars.items():
        if callable(var_value):
            operator_dict[var_name] = var_value

    return operator_dict




# -----------------------------------------------------------------------------
# Individual FD operator builders — each returns a lambda (fd_<name>)
# with grid/block/coefficients pre-bound; input/output arrays are lambda args.
#
# N_list for 3D: [nnz_radius, nny_radius, nnx_radius]      d_list for 3D: [dz, dy, dx]
# N_list for 2D: [nnz_radius, nnx_radius]              d_list for 2D: [dz, dx]
# N_list for 1D: [nnx_radius]                     d_list for 1D: [dx]
# radius is inferred from len(coe_d) - 1.
# lambda: (x, y) for scalar-output ops; (x, y1, y2, y3) for 3D grad;
#         (x, y1, y2) for 2D grad.
# -----------------------------------------------------------------------------

### ── D3_fd_global: 2nd-order operators ────────────────────────────────────

def build_fd_lap_3D(FD3d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2 = cp.float32(1.0/dx/dx);  _idy2 = cp.float32(1.0/dy/dy);  _idz2 = cp.float32(1.0/dz/dz)
    fd_lap_3D = lambda x, y: FD3d_dict['lap_3D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx2, _idy2, _idz2, radius))
    return fd_lap_3D


def build_fd_dxx_3D(FD3d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idx2 = cp.float32(1.0/dx/dx)
    fd_dxx_3D = lambda x, y: FD3d_dict['dxx_3D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx2, radius))
    return fd_dxx_3D


def build_fd_dyy_3D(FD3d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idy2 = cp.float32(1.0/dy/dy)
    fd_dyy_3D = lambda x, y: FD3d_dict['dyy_3D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy2, radius))
    return fd_dyy_3D

def build_fd_dzz_3D(FD3d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idz2 = cp.float32(1.0/dz/dz)
    fd_dzz_3D = lambda x, y: FD3d_dict['dzz_3D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz2, radius))
    return fd_dzz_3D


def build_fd_dxx_dyy_dzz_3D(FD3d_dict, grid, block, N_list, d_list, coe_2_d):
    """
    Build the fused dxx_dyy_dzz_3D operator.

    Returns a lambda (input, out_dxx, out_dyy, out_dzz) that reads the input
    array only once and writes all three second derivatives in a single CUDA
    kernel launch — 3× less memory bandwidth than calling dxx/dyy/dzz separately.

    N_list : [nnz_radius, nny_radius, nnx_radius]
    d_list : [dz, dy, dx]
    """
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2  = cp.float32(1.0 / dx / dx)
    _idy2  = cp.float32(1.0 / dy / dy)
    _idz2  = cp.float32(1.0 / dz / dz)
    fd_dxx_dyy_dzz_3D = lambda x, y_dxx, y_dyy, y_dzz: FD3d_dict['dxx_dyy_dzz_3D'](
        grid, block,
        (x, y_dxx, y_dyy, y_dzz, coe_2_d,
         cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius),
         _idx2, _idy2, _idz2, radius),
    )
    return fd_dxx_dyy_dzz_3D


### ── D3_fd_global: staggered-forward 1st-order operators ──────────────────

def build_fd_grad_3D_forw(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idy = cp.float32(1.0/dy);  _idz = cp.float32(1.0/dz)
    fd_grad_3D_forw = lambda x, y1, y2, y3: FD3d_dict['grad_3D_forw'](grid, block, (x, y1, y2, y3, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, radius))
    return fd_grad_3D_forw

def build_fd_div_3D_forw(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idy = cp.float32(1.0/dy);  _idz = cp.float32(1.0/dz)
    fd_div_3D_forw = lambda x, y: FD3d_dict['div_3D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, radius))
    return fd_div_3D_forw

def build_fd_dx_3D_forw(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_3D_forw = lambda x, y: FD3d_dict['dx_3D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_3D_forw

def build_fd_dy_3D_forw(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idy = cp.float32(1.0/dy)
    fd_dy_3D_forw = lambda x, y: FD3d_dict['dy_3D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy, radius))
    return fd_dy_3D_forw

def build_fd_dz_3D_forw(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_3D_forw = lambda x, y: FD3d_dict['dz_3D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_3D_forw

### ── D3_fd_global: staggered-backward 1st-order operators ─────────────────

def build_fd_grad_3D_back(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idy = cp.float32(1.0/dy);  _idz = cp.float32(1.0/dz)
    fd_grad_3D_back = lambda x, y1, y2, y3: FD3d_dict['grad_3D_back'](grid, block, (x, y1, y2, y3, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, radius))
    return fd_grad_3D_back

def build_fd_div_3D_back(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idy = cp.float32(1.0/dy);  _idz = cp.float32(1.0/dz)
    fd_div_3D_back = lambda x, y: FD3d_dict['div_3D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, radius))
    return fd_div_3D_back

def build_fd_dx_3D_back(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_3D_back = lambda x, y: FD3d_dict['dx_3D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_3D_back

def build_fd_dy_3D_back(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idy = cp.float32(1.0/dy)
    fd_dy_3D_back = lambda x, y: FD3d_dict['dy_3D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy, radius))
    return fd_dy_3D_back

def build_fd_dz_3D_back(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_3D_back = lambda x, y: FD3d_dict['dz_3D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_3D_back

### ── D3_fd_global: centered 1st-order operators ───────────────────────────

def build_fd_grad_3D(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idy = cp.float32(1.0/dy);  _idz = cp.float32(1.0/dz)
    fd_grad_3D = lambda x, y1, y2, y3: FD3d_dict['grad_3D'](grid, block, (x, y1, y2, y3, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, radius))
    return fd_grad_3D

def build_fd_div_3D(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idy = cp.float32(1.0/dy);  _idz = cp.float32(1.0/dz)
    fd_div_3D = lambda x, y: FD3d_dict['div_3D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, _idy, _idz, radius))
    return fd_div_3D

def build_fd_dx_3D(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_3D = lambda x, y: FD3d_dict['dx_3D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_3D

def build_fd_dy_3D(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idy = cp.float32(1.0/dy)
    fd_dy_3D = lambda x, y: FD3d_dict['dy_3D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idy, radius))
    return fd_dy_3D

def build_fd_dz_3D(FD3d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nny_radius, nnx_radius = N_list;  dz, dy, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_3D = lambda x, y: FD3d_dict['dz_3D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nny_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_3D

### ── D2_fd_global: 2nd-order operators ────────────────────────────────────

def build_fd_lap_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2 = cp.float32(1.0/dx/dx);  _idz2 = cp.float32(1.0/dz/dz)
    fd_lap_2D = lambda x, y: FD2d_dict['lap_2D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx2, _idz2, radius))
    return fd_lap_2D

def build_fd_dxx_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idx2 = cp.float32(1.0/dx/dx)
    fd_dxx_2D = lambda x, y: FD2d_dict['dxx_2D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx2, radius))
    return fd_dxx_2D

def build_fd_dzz_2D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idz2 = cp.float32(1.0/dz/dz)
    fd_dzz_2D = lambda x, y: FD2d_dict['dzz_2D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz2, radius))
    return fd_dzz_2D

def build_fd_lap_2D_double(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_2_d) - 1)
    _idx2 = np.float64(1.0/dx/dx);  _idz2 = np.float64(1.0/dz/dz)
    fd_lap_2D_double = lambda x, y: FD2d_dict['lap_2D_double'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx2, _idz2, radius))
    return fd_lap_2D_double


### ── D2_fd_global: staggered-forward 1st-order operators ──────────────────
def build_fd_grad_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_grad_2D_forw = lambda x, y1, y2: FD2d_dict['grad_2D_forw'](grid, block, (x, y1, y2, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_grad_2D_forw

def build_fd_div_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_div_2D_forw = lambda x, y: FD2d_dict['div_2D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_div_2D_forw

def build_fd_dx_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_2D_forw = lambda x, y: FD2d_dict['dx_2D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_2D_forw

def build_fd_dz_2D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_2D_forw = lambda x, y: FD2d_dict['dz_2D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_2D_forw

### ── D2_fd_global: staggered-backward 1st-order operators ─────────────────

def build_fd_grad_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_grad_2D_back = lambda x, y1, y2: FD2d_dict['grad_2D_back'](grid, block, (x, y1, y2, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_grad_2D_back

def build_fd_div_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_div_2D_back = lambda x, y: FD2d_dict['div_2D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_div_2D_back

def build_fd_dx_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_2D_back = lambda x, y: FD2d_dict['dx_2D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_2D_back

def build_fd_dz_2D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_2D_back = lambda x, y: FD2d_dict['dz_2D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_2D_back

### ── D2_fd_global: centered 1st-order operators ───────────────────────────

def build_fd_grad_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_grad_2D = lambda x, y1, y2: FD2d_dict['grad_2D'](grid, block, (x, y1, y2, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_grad_2D

def build_fd_div_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1)
    _idx = cp.float32(1.0/dx);  _idz = cp.float32(1.0/dz)
    fd_div_2D = lambda x, y: FD2d_dict['div_2D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, _idz, radius))
    return fd_div_2D

def build_fd_dx_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_2D = lambda x, y: FD2d_dict['dx_2D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idx, radius))
    return fd_dx_2D

def build_fd_dz_2D(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnz_radius, nnx_radius = N_list;  dz, dx = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idz = cp.float32(1.0/dz)
    fd_dz_2D = lambda x, y: FD2d_dict['dz_2D'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), cp.int32(nnz_radius), _idz, radius))
    return fd_dz_2D

### ── D2_fd_global: 1D operators ───────────────────────────────────────────

def build_fd_dx_1D_forw(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnx_radius, = N_list;  dx, = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_1D_forw = lambda x, y: FD2d_dict['dx_1D_forw'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), _idx, radius))
    return fd_dx_1D_forw

def build_fd_dx_1D_back(FD2d_dict, grid, block, N_list, d_list, coe_1_d):
    nnx_radius, = N_list;  dx, = d_list
    radius = cp.int32(len(coe_1_d) - 1);  _idx = cp.float32(1.0/dx)
    fd_dx_1D_back = lambda x, y: FD2d_dict['dx_1D_back'](grid, block, (x, y, coe_1_d, cp.int32(nnx_radius), _idx, radius))
    return fd_dx_1D_back

def build_fd_dxx_1D(FD2d_dict, grid, block, N_list, d_list, coe_2_d):
    nnx_radius, = N_list;  dx, = d_list
    radius = cp.int32(len(coe_2_d) - 1);  _idx2 = cp.float32(1.0/dx/dx)
    fd_dxx_1D = lambda x, y: FD2d_dict['dxx_1D'](grid, block, (x, y, coe_2_d, cp.int32(nnx_radius), _idx2, radius))
    return fd_dxx_1D
