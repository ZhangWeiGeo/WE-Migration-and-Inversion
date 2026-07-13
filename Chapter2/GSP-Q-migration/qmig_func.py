"""Extra helper functions for the inverse-Q (viscoacoustic) GSP migration.

Python port of the MATLAB routines used by ``main_gsp_Q_mig.m`` that are not
already provided by :mod:`gsp_func` (``attenuation_up``,
``cuda_make_filter_tukey_1d_x_new``) plus Python equivalents of the MATLAB
Image-Processing-Toolbox calls ``fspecial('gaussian', ...)`` and ``imfilter``.

by Wei Zhang 2021-04-08  (Python port 2026-06-22)
"""

import numpy as np
from scipy import ndimage


def attenuation_up(inp, z1, z2, mark):
    """Zero the top ``z1`` rows and taper rows ``z1..z2`` with ``sin^mark``.

    Mirrors ``attenuation_up.m``.  ``inp`` is ``(nz, nx)``; ``z1``/``z2`` are
    given as MATLAB 1-based row counts.
    """
    out = 1.0 * np.asarray(inp, dtype=float)
    out[0:z1, :] = 0.0
    for m in range(z1, z2 + 1):        # MATLAB m = z1 : z2 (1-based)
        scale1 = (m - z1) / (z2 - z1) * np.pi / 2.0
        scale2 = np.sin(scale1) ** mark
        out[m - 1, :] = out[m - 1, :] * scale2
    return out


def cuda_make_filter_tukey_1d_x_new(dx, nnx, cut_off_k, taper_ratio):
    """1-D Tukey low-pass filter in the kx domain.

    Mirrors ``cuda_make_filter_tukey_1d_x_new.m`` (1-based loops translated to
    0-based storage).  Returns a length-``nnx`` real array.
    """
    t = np.zeros(nnx)
    dkx = 2.0 * np.pi / (nnx * dx)
    end1 = int(np.floor(cut_off_k / dkx))
    beg1 = int(np.floor((1 - taper_ratio) * end1))
    length = end1 - beg1

    for ix in range(1, beg1):                 # 1 .. beg1-1
        t[ix - 1] = 1.0
    for ix in range(beg1, end1):              # beg1 .. end1-1
        t[ix - 1] = 0.5 * (1 + np.cos(1.0 * np.pi / length * (ix - beg1)))
    for ix in range(end1, nnx - end1):        # end1 .. nnx-end1-1
        t[ix - 1] = 0.0
    for ix in range(nnx - end1, nnx - beg1):  # nnx-end1 .. nnx-beg1-1
        t[ix - 1] = 0.5 * (1 + np.cos(1.0 * np.pi / length * (ix - nnx + beg1 + 1)))
    for ix in range(nnx - beg1, nnx + 1):     # nnx-beg1 .. nnx
        t[ix - 1] = 1.0
    return t


def fspecial_gaussian(hsize, sigma):
    """Rotationally-symmetric Gaussian low-pass kernel.

    Equivalent to MATLAB ``fspecial('gaussian', hsize, sigma)`` for a square
    kernel of side ``hsize`` (the only form used by the migration script).
    """
    n = int(hsize)
    ax = np.arange(n) - (n - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    h = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    # MATLAB zeroes out tiny values relative to the peak, then normalises.
    h[h < np.finfo(h.dtype).eps * h.max()] = 0.0
    s = h.sum()
    if s != 0:
        h = h / s
    return h


def imfilter(a, h):
    """Correlate ``a`` with kernel ``h`` (MATLAB ``imfilter`` defaults).

    MATLAB ``imfilter`` defaults: correlation, 'same' output size, zero
    boundary padding.  For the symmetric Gaussian kernels used here this is
    equivalent to convolution.
    """
    return ndimage.correlate(a, h, mode='constant', cval=0.0)
