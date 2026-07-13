"""Helper functions for the generalized-screen-propagator (GSP) one-way migration.

Python port of the MATLAB routines under ``test-m-400-300/test/func``.
by Wei Zhang 2021-04-08  (Python port 2026-06-22)

Conventions
-----------
* All 2-D arrays are stored as ``(nz, nx)`` (rows = depth, cols = lateral),
  matching the MATLAB ``(nnz, nnx)`` layout.
* Binary I/O uses 32-bit floats written/read in column-major (Fortran) order,
  exactly like MATLAB ``fwrite``/``fread`` + ``reshape``.
"""

import numpy as np


def ricker_func(fm, dt, wave_length, nt):
    """Ricker wavelet in the time domain.

    Mirrors ``ricker_func.m``.  ``dt`` is expected in seconds; if a value
    larger than 0.1 is passed it is treated as milliseconds and converted.
    Returns a 1-D array of length ``nt``.
    """
    if dt > 0.1:
        dt = dt * 0.001

    it = np.arange(1, nt + 1)
    t_r = (it - wave_length / 2.0) * dt
    tmp = (np.pi * fm * t_r) ** 2
    return (1.0 - 2.0 * tmp) * np.exp(-1.0 * tmp)


def form_attenuation(nx, nz, bu, bd, bl, br, mark):
    """Build the boundary absorbing (attenuation) taper.

    Mirrors ``form_attenuation.m``.  ``mark`` selects the taper power
    (1 -> sin, 2 -> sin^2).  Returns an ``(nnz, nnx)`` array of ones in the
    interior tapering to zero at the boundaries.
    """
    nnx = nx + bl + br
    nnz = nz + bu + bd

    mig_vel = np.ones((nnz, nnx))

    # top
    if bu > 0:
        i = np.arange(1, bu + 1)
        up_arr = np.sin(i / bu * np.pi / 2.0) ** mark
        mig_vel[0:bu, :] *= up_arr[:, None]

    # bottom
    if bd > 0:
        i = np.arange(1, bd + 1)
        down_arr = np.sin((bd - i + 1) / bd * np.pi / 2.0) ** mark
        mig_vel[bu + nz:bu + nz + bd, :] *= down_arr[:, None]

    # left
    if bl > 0:
        i = np.arange(1, bl + 1)
        left_arr = np.sin(i / bl * np.pi / 2.0) ** mark
        mig_vel[:, 0:bl] *= left_arr[None, :]

    # right
    if br > 0:
        i = np.arange(1, br + 1)
        right_arr = np.sin((br - i + 1) / br * np.pi / 2.0) ** mark
        mig_vel[:, bl + nx:bl + nx + br] *= right_arr[None, :]

    return mig_vel


def kx_kz_arr_func(nx, nz, dx, dz):
    """Wavenumber axes with FFT (MATLAB) ordering.

    Mirrors ``kx_kz_arr_func.m``.  Returns ``(kx_arr, kz_arr)`` each shaped
    ``(nz, nx)`` (broadcast copies of the 1-D wavenumber vectors).
    """
    dkx = 2.0 * np.pi / (nx * dx)
    dkz = 2.0 * np.pi / (nz * dz)

    ix = np.arange(1, nx + 1)
    kx = np.where(ix <= nx / 2, (ix - 1) * dkx, (ix - nx) * dkx)

    iz = np.arange(1, nz + 1)
    kz = np.where(iz <= nz / 2, (iz - 1) * dkz, (iz - nz) * dkz)

    kx_arr = np.tile(kx[None, :], (nz, 1))
    kz_arr = np.tile(kz[:, None], (1, nx))
    return kx_arr, kz_arr


def expand_vel_boundary(vel_tmp, nx, nz, bu, bd, bl, br):
    """Extend a velocity model by edge-replication into the padded region.

    Mirrors ``expand_vel_boundary.m``.  ``vel_tmp`` is ``(nz, nx)``;
    returns the padded ``(nnz, nnx)`` model.
    """
    nnx = nx + bl + br
    nnz = nz + bu + bd

    mig_vel = np.zeros((nnz, nnx))

    # interior
    mig_vel[bu:bu + nz, bl:bl + nx] = vel_tmp

    # top / bottom edges
    for i in range(bu):
        mig_vel[i, bl:bl + nx] = vel_tmp[0, :]
    for i in range(bd):
        mig_vel[bu + nz + i, bl:bl + nx] = vel_tmp[nz - 1, :]

    # left / right edges
    for i in range(bl):
        mig_vel[bu:bu + nz, i] = vel_tmp[:, 0]
    for i in range(br):
        mig_vel[bu:bu + nz, bl + nx + i] = vel_tmp[:, nx - 1]

    # corners
    mig_vel[0:bu, 0:bl] = vel_tmp[0, 0]
    mig_vel[0:bu, nx + bl - 1:nx + bl + br] = vel_tmp[0, nx - 1]
    mig_vel[bu + nz - 1:bu + nz + bd, 0:bl] = vel_tmp[nz - 1, 0]
    mig_vel[bu + nz - 1:bu + nz + bd, nx + bl - 1:nx + bl + br] = vel_tmp[nz - 1, nx - 1]

    return mig_vel


def form_back_and_per_vel(mig_vel, mark):
    """Split a velocity model into a 1-D reference and a perturbation.

    Mirrors ``form_back_and_per_vel.m``.  ``mark`` selects the lateral
    reduction: 0 -> mean over x, 1 -> min over x.  The reference is the
    laterally-constant model; the perturbation is the residual.
    Returns ``(ref_vel, per_vel)``, both ``(nz, nx)``.
    """
    nz, nx = mig_vel.shape

    if mark == 0:
        vel_tmp = np.mean(mig_vel, axis=1)
    elif mark == 1:
        vel_tmp = np.min(mig_vel, axis=1)
    else:
        raise ValueError('mark must be 0 (mean) or 1 (min)')

    ref_vel = np.tile(vel_tmp[:, None], (1, nx))
    per_vel = mig_vel - ref_vel
    return ref_vel, per_vel


def fread_file_1d(filename, nx, nz):
    """Read ``nx*nz`` float32 values and reshape column-major to ``(nz, nx)``.

    Mirrors ``fread_file_1d.m`` + the ``reshape(...,nz,nx)`` in the caller.
    """
    data = np.fromfile(filename, dtype=np.float32, count=nx * nz)
    return data.reshape((nz, nx), order='F')


def fwrite_file_1d(filename, matrix):
    """Write ``matrix`` as float32 in column-major (Fortran) order.

    Mirrors ``fwrite_file_1d.m`` (MATLAB ``fwrite`` is column-major).
    """
    np.asarray(matrix, dtype=np.float32).flatten(order='F').tofile(filename)
