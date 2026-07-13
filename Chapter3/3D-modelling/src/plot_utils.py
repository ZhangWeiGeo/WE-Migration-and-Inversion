"""
plot_utils.py -- Visualisation helpers for 3-D acoustic FWI tests.

All functions save a PNG and print the path.  No display is required
(backend is set to 'Agg' at import time).

Array convention throughout:  [nz, ny, nx]  (C-contiguous, z first).
"""

import numpy as np
import cupy as cp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# Internal helper
# =============================================================================
def array_to_numpy(array):
    '''
    Converts array to a NumPy array if it is a CuPy array, PyTorch tensor, or already a NumPy array.
    '''
    if isinstance(array, (list, tuple)):
        output = np.asarray(array)
    
    elif isinstance(array, cp.ndarray):
        # Convert CuPy array to NumPy
        output = cp.asnumpy(array)
        
    # elif isinstance(array, torch.Tensor):
    #     # Move tensor to CPU if necessary and convert to NumPy
    #     output = array.detach().cpu().numpy()
    
    elif isinstance(array, np.ndarray):
        # Already a NumPy array, so just return it
        output = array
    
    else:
        raise RuntimeError(f"Unsupported array type: {type(array)}")
    
    return output

def _clip(arr, perc=98):
    v = np.percentile(np.abs(arr), perc)
    return np.clip(arr, -v, v), v


# =============================================================================
# Shot gather
# =============================================================================

def plot_shot_gather(data, t_axis, r_axis, title, save_path, perc=98,
                     r_label='Receiver x [m]'):
    """
    Plot a 2-D shot gather (time × receivers).

    Parameters
    ----------
    data      : np.ndarray (lt, nr)
    t_axis    : 1-D array  [s]
    r_axis    : 1-D array  receiver positions [m]
    title     : figure title
    save_path : output PNG file path
    r_label   : x-axis label, e.g. 'Receiver x [m]' or 'Receiver z [m]'
    """
    d, v = _clip(data, perc)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        d,
        extent=[r_axis[0], r_axis[-1], t_axis[-1], t_axis[0]],
        aspect='auto', cmap='gray', origin='upper',
        vmin=-v, vmax=v,
    )
    ax.set_title(title)
    ax.set_xlabel(r_label)
    ax.set_ylabel('Time [s]')
    plt.colorbar(im, ax=ax, fraction=0.03, label='Amplitude')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {save_path}")


# =============================================================================
# Velocity model
# =============================================================================
def plot_model_slices(vp_dict, ix_mid, iy_mid, iz_mid,
                      x_axis, y_axis, z_axis,
                      title, save_path):
    """
    Plot one or more velocity models at three centre planes.

    Layout:
        each model is one row
        columns are xz, yz, xy slices

    Parameters
    ----------
    vp_dict : dict or np.ndarray
        dict:
            {label: np.ndarray (nz, ny, nx)}
        ndarray:
            (nz, ny, nx)
    ix_mid : int
        x-index -> yz-plane  (nz, ny)
    iy_mid : int
        y-index -> xz-plane  (nz, nx)
    iz_mid : int
        z-index -> xy-plane  (ny, nx)
    """

    import numpy as np
    import matplotlib.pyplot as plt

    # -------------------------------------------------
    # Convert input array to dict
    # -------------------------------------------------
    if not isinstance(vp_dict, dict):
        arr = array_to_numpy(vp_dict)
        vp_dict = {
            "model": arr
        }
    else:
        vp_dict = {
            str(k): array_to_numpy(v)
            for k, v in vp_dict.items()
        }

    n = len(vp_dict)

    if n == 0:
        print("Warning: empty vp_dict, skip plotting.")
        return

    # -------------------------------------------------
    # Figure layout: n rows, 3 columns
    # -------------------------------------------------
    fig, axes = plt.subplots(
        n,
        3,
        figsize=(18, 5 * n)
    )

    if n == 1:
        axes = axes[np.newaxis, :]

    # -------------------------------------------------
    # Global color scale
    # -------------------------------------------------
    all_vp = np.concatenate([
        v.ravel()
        for v in vp_dict.values()
        if v is not None
    ])

    vmin_v, vmax_v = all_vp.min(), all_vp.max()

    kw = dict(
        aspect="auto",
        cmap="jet",
        origin="upper",
        vmin=vmin_v,
        vmax=vmax_v,
    )

    # -------------------------------------------------
    # Plot each model in one row
    # -------------------------------------------------
    for row, (label, vp) in enumerate(vp_dict.items()):

        # xz-plane, fixed y
        im = axes[row, 0].imshow(
            vp[:, iy_mid, :],
            extent=[x_axis[0], x_axis[-1], z_axis[-1], z_axis[0]],
            **kw
        )
        axes[row, 0].set_title(f"{label}  iy={iy_mid} (xz-plane)")
        axes[row, 0].set_xlabel("x [m]")
        axes[row, 0].set_ylabel("z [m]")
        plt.colorbar(im, ax=axes[row, 0], fraction=0.03, label="m/s")

        # yz-plane, fixed x
        im = axes[row, 1].imshow(
            vp[:, :, ix_mid],
            extent=[y_axis[0], y_axis[-1], z_axis[-1], z_axis[0]],
            **kw
        )
        axes[row, 1].set_title(f"{label}  ix={ix_mid} (yz-plane)")
        axes[row, 1].set_xlabel("y [m]")
        axes[row, 1].set_ylabel("z [m]")
        plt.colorbar(im, ax=axes[row, 1], fraction=0.03, label="m/s")

        # xy-plane, fixed z
        im = axes[row, 2].imshow(
            vp[iz_mid, :, :],
            extent=[x_axis[0], x_axis[-1], y_axis[-1], y_axis[0]],
            **kw
        )
        axes[row, 2].set_title(f"{label}  iz={iz_mid} (xy-plane)")
        axes[row, 2].set_xlabel("x [m]")
        axes[row, 2].set_ylabel("y [m]")
        plt.colorbar(im, ax=axes[row, 2], fraction=0.03, label="m/s")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"  saved: {save_path}")

# =============================================================================
# Wavelet
# =============================================================================

def plot_wavelet(wavelet, dt, f0, save_path):
    """
    Plot wavelet time-domain and amplitude spectrum.

    Parameters
    ----------
    wavelet   : np.ndarray (lt,)
    dt        : float   time step [s]
    f0        : float   dominant frequency [Hz]
    save_path : str
    """
    lt   = len(wavelet)
    t    = np.arange(lt) * dt
    freq = np.fft.rfftfreq(lt, d=dt)
    spec = np.abs(np.fft.rfft(wavelet))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(t, wavelet, 'b', lw=0.8)
    ax1.axhline(0, color='k', lw=0.5)
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'Wavelet  f0={f0} Hz')
    ax1.grid(True, alpha=0.4)

    ax2.plot(freq, spec, 'r', lw=0.8)
    ax2.set_xlabel('Frequency [Hz]')
    ax2.set_ylabel('Amplitude')
    ax2.set_title('Amplitude spectrum')
    ax2.set_xlim(0, min(4 * f0, freq[-1]))
    ax2.axvline(f0, color='gray', ls='--', lw=0.8, label=f'f0={f0}Hz')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {save_path}")


# =============================================================================
# PML attenuation
# =============================================================================

def plot_pml_attenuation(pml, save_path):
    """
    Visualise absorbing boundary for any of the three PML types.

    Dispatch rules
    --------------
    PML_sochacki   : shows ``attenuation_arr`` (α field, units 1/s)
    PML_sponge     : shows ``1 - attenuation_arr`` (per-step effective loss)
    PML_convolution: shows ``1 - b_z ⊗ b_y ⊗ b_x`` (combined per-step decay)

    In all cases the plotted field is ≥ 0 in the PML and 0 in the interior,
    so the colour scale has a consistent meaning.
    """
    if hasattr(pml, 'attenuation_arr'):
        arr        = cp.asnumpy(pml.attenuation_arr)
        cb_label   = 'α  [1/s]'
        type_label = 'PML_sochacki  α'

    elif hasattr(pml, 'attenuation_arr'):
        arr        = cp.asnumpy(pml.attenuation_arr)
        cb_label   = '1 − taper'
        type_label = 'PML_sponge  (1−taper)'

    elif hasattr(pml, 'b_x'):
        nnz, nny, nnx = pml.N_tuple
        bz = pml.b_z.reshape(nnz, 1, 1).astype(np.float64)
        by = pml.b_y.reshape(1, nny, 1).astype(np.float64)
        bx = pml.b_x.reshape(1, 1, nnx).astype(np.float64)
        arr        = (1.0 - bz * by * bx).astype(np.float32)
        cb_label   = '1 − b_z·b_y·b_x'
        type_label = 'PML_convolution  (1−b)'

    else:
        raise TypeError(f"plot_pml_attenuation: unrecognised PML object {type(pml)}")

    nnz, nny, nnx = arr.shape
    iz_c, iy_c, ix_c = nnz // 2, nny // 2, nnx // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    kw = dict(aspect='auto', cmap='hot_r', origin='upper', vmin=0, vmax=arr.max())

    im = axes[0, 0].imshow(arr[iz_c, :, :], **kw)
    axes[0, 0].set_title(f'iz={iz_c}  (xy-plane)');  axes[0, 0].set_xlabel('ix');  axes[0, 0].set_ylabel('iy')
    plt.colorbar(im, ax=axes[0, 0], fraction=0.04, label=cb_label)

    im = axes[0, 1].imshow(arr[:, iy_c, :], **kw)
    axes[0, 1].set_title(f'iy={iy_c}  (xz-plane)');  axes[0, 1].set_xlabel('ix');  axes[0, 1].set_ylabel('iz')
    plt.colorbar(im, ax=axes[0, 1], fraction=0.04, label=cb_label)

    im = axes[0, 2].imshow(arr[:, :, ix_c], **kw)
    axes[0, 2].set_title(f'ix={ix_c}  (yz-plane)');  axes[0, 2].set_xlabel('iy');  axes[0, 2].set_ylabel('iz')
    plt.colorbar(im, ax=axes[0, 2], fraction=0.04, label=cb_label)

    axes[1, 0].plot(arr[iz_c, iy_c, :], lw=1.4)
    axes[1, 0].set_title('1-D along x  (iz=iy=centre)');  axes[1, 0].set_xlabel('ix');  axes[1, 0].set_ylabel(cb_label)
    axes[1, 0].grid(True, alpha=0.4)

    axes[1, 1].plot(arr[iz_c, :, ix_c], lw=1.4)
    axes[1, 1].set_title('1-D along y  (iz=ix=centre)');  axes[1, 1].set_xlabel('iy');  axes[1, 1].set_ylabel(cb_label)
    axes[1, 1].grid(True, alpha=0.4)

    axes[1, 2].plot(arr[:, iy_c, ix_c], lw=1.4)
    axes[1, 2].set_title('1-D along z  (iy=ix=centre)');  axes[1, 2].set_xlabel('iz');  axes[1, 2].set_ylabel(cb_label)
    axes[1, 2].grid(True, alpha=0.4)

    fig.suptitle(f'{type_label}  shape=({nnz},{nny},{nnx})  max={arr.max():.4g}',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {save_path}")


# =============================================================================
# Generic 3-D volume slices (symmetric colourmap)
# =============================================================================

def plot_volume_slices(arr, ix_mid, iy_mid, iz_mid,
                       x_axis, y_axis, z_axis,
                       title, save_path, cmap='RdBu_r', label='', perc=98):
    """
    Plot a 3-D array at three centre planes with a symmetric colourmap.

    Parameters
    ----------
    arr    : np.ndarray (nz, ny, nx)
    ix_mid : int   x-index -> yz-plane
    iy_mid : int   y-index -> xz-plane
    iz_mid : int   z-index -> xy-plane
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    kw = dict(aspect='auto', cmap=cmap, origin='upper')

    slices = [
        (arr[:, iy_mid, :],
         [x_axis[0], x_axis[-1], z_axis[-1], z_axis[0]],
         f'iy={iy_mid} (xz-plane)', 'x [m]', 'z [m]'),
        (arr[:, :, ix_mid],
         [y_axis[0], y_axis[-1], z_axis[-1], z_axis[0]],
         f'ix={ix_mid} (yz-plane)', 'y [m]', 'z [m]'),
        (arr[iz_mid, :, :],
         [x_axis[0], x_axis[-1], y_axis[-1], y_axis[0]],
         f'iz={iz_mid} (xy-plane)', 'x [m]', 'y [m]'),
    ]

    for ax, (sl, ext, ttl, xl, yl) in zip(axes, slices):
        sl_c, sv = _clip(sl, perc)
        im = ax.imshow(sl_c, extent=ext, vmin=-sv, vmax=sv, **kw)
        ax.set_title(ttl)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        plt.colorbar(im, ax=ax, fraction=0.03, label=label)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {save_path}")


# =============================================================================
# FWI gradient
# =============================================================================

def plot_gradient_slices(grad, ix_mid, iy_mid, iz_mid,
                         x_axis, y_axis, z_axis,
                         save_path, perc=98):
    """Plot FWI gradient at three centre planes."""
    plot_volume_slices(grad, ix_mid, iy_mid, iz_mid,
                       x_axis, y_axis, z_axis,
                       title='FWI gradient', save_path=save_path,
                       cmap='RdBu_r', label='dJ/dv', perc=perc)


# =============================================================================
# Acquisition geometry (sources & receivers)  -- XY top view only
# =============================================================================

def _make_acq_xy_axes(nx, ny, dx, dy):
    """
    Create a single-panel XY figure with axis limits fixed to the model grid.

    Both plot_source_distribution and plot_receiver_distribution call this
    helper so their figures have identical size and axis extents.

    Returns
    -------
    fig, ax, (x_max, y_max)
    """
    x_max = (nx - 1) * dx
    y_max = (ny - 1) * dy

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, x_max)
    ax.set_ylim(y_max, 0)      # y=0 at top, consistent with imshow origin='upper'
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.grid(True, alpha=0.3, lw=0.5, linestyle='--')
    return fig, ax, (x_max, y_max)


def plot_source_distribution(sx_arr, sy_arr,
                              nx, ny, dx, dy,
                              title='Source distribution',
                              save_path='source_distribution.png'):
    """
    Plot source positions on the XY (top view / map) plane.

    Axis limits are set from the model grid so this figure is directly
    comparable with plot_receiver_distribution().

    Parameters
    ----------
    sx_arr, sy_arr : array-like
        Source grid-point indices (integer, inner-model, no PML offset).
    nx, ny  : int    inner model size (grid points)
    dx, dy  : float  grid spacing [m]
    title   : str
    save_path : str

    Usage with ShotGather3D
    -----------------------
        sx = [gather[i]['sx'] for i in gather]
        sy = [gather[i]['sy'] for i in gather]
        plot_source_distribution(sx, sy, nx, ny, dx, dy, ...)
    """
    from matplotlib.lines import Line2D

    sx = np.asarray(sx_arr).ravel() * dx
    sy = np.asarray(sy_arr).ravel() * dy
    ns = len(sx)

    fig, ax, _ = _make_acq_xy_axes(nx, ny, dx, dy)

    ax.scatter(sx, sy, s=180, c='red', marker='*', zorder=5,
               linewidths=0.6, edgecolors='darkred')

    for i in range(ns):
        ax.annotate(f'  S{i}', (sx[i], sy[i]), fontsize=9,
                    color='darkred', va='center')

    legend_elem = Line2D([0], [0], marker='*', color='w',
                         markerfacecolor='red', markeredgecolor='darkred',
                         markersize=11, label=f'Source  (n={ns})')
    ax.legend(handles=[legend_elem], fontsize=9, loc='lower right')

    ax.set_title(f'{title}  (n_shots={ns})')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')


def plot_receiver_distribution(gx_arr, gy_arr,
                                nx, ny, dx, dy,
                                title='Receiver distribution',
                                save_path='receiver_distribution.png'):
    """
    Plot receiver positions on the XY (top view / map) plane.

    Axis limits are set from the model grid so this figure is directly
    comparable with plot_source_distribution().

    Parameters
    ----------
    gx_arr, gy_arr : array-like
        Receiver grid-point indices (integer, inner-model, no PML offset).
    nx, ny  : int    inner model size (grid points)
    dx, dy  : float  grid spacing [m]
    title   : str
    save_path : str

    Usage with RecPara3D
    --------------------
        plot_receiver_distribution(
            rec_obj.gx_arr, rec_obj.gy_arr, nx, ny, dx, dy, ...)
    """
    from matplotlib.lines import Line2D

    gx = np.asarray(gx_arr).ravel() * dx
    gy = np.asarray(gy_arr).ravel() * dy
    nr = len(gx)

    fig, ax, _ = _make_acq_xy_axes(nx, ny, dx, dy)

    ax.scatter(gx, gy, s=12, c='steelblue', marker='v', zorder=4,
               linewidths=0.3, edgecolors='navy', alpha=0.75)

    legend_elem = Line2D([0], [0], marker='v', color='w',
                         markerfacecolor='steelblue', markeredgecolor='navy',
                         markersize=7, label=f'Receiver  (n={nr})')
    ax.legend(handles=[legend_elem], fontsize=9, loc='lower right')

    ax.set_title(f'{title}  (n_rec={nr})')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')
