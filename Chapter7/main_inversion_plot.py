
import sys
import os
from filelock import FileLock, Timeout
import time
import pickle
import torch
try:
    import cupy as cp
except Exception:
    cp = None
import numpy as np
os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def dict_read_pkl(filename='data_dict.pkl', map_location='cpu', keep_torch_device=False, retry_delay=10, func_time=True):
    """
    Loads a data dictionary from the specified file. Attempts to use `pickle.load` first, and if that fails, falls back to using `torch.load` with the specified `map_location`.
    Supports NumPy arrays, CuPy arrays, PyTorch tensors, and their lists.
    
    Parameters:
    - filename: str, the name of the file to load.
    - map_location: str or torch.device, the device to load the tensors to.
    - keep_torch_device: bool, whether to keep the original device of the tensors.
    - retry_delay: int, the delay in seconds before retrying to acquire the lock.
    - func_time: bool, whether to print the elapsed time for the loading operation.
    
    Returns:
    - loaded_dict: dict, the loaded data dictionary with appropriate data types.
    """
    
    print(f"load name={filename}")
    
    if not os.path.isfile(filename):
        print(f"file {filename} not exist")
        sys.exit(1) 
        
    lock_filename = filename + ".lock"  # Path to the lock file
    lock = FileLock(lock_filename)
    
    if func_time:
        t_start = time.perf_counter()
        
    while True:  # Infinite retry loop
        try:
            with lock.acquire(timeout=retry_delay):  # Try to acquire the lock, wait for retry_delay seconds
                with open(filename, 'rb') as f:
                    try:
                        # Attempt to use pickle.load first
                        loaded_dict = pickle.load(f)
                    except Exception as e:
                        print(f"pickle.load failed, attempting torch.load: {e}")
                        f.seek(0)  # Reset file pointer
                        try:
                            loaded_dict = torch.load(f, map_location=map_location)
                        except Exception as torch_e:
                            raise RuntimeError(f"torch.load also failed, unable to load file: {torch_e}")
                break  # Exit loop after successful load
        except Timeout:
            print(f"File {filename} is locked, retrying in {retry_delay} seconds...")
            time.sleep(retry_delay)
        except Exception as e:
            raise RuntimeError(f"Error occurred while loading file {filename}: {e}")

    def process_item(item):
        """Helper function: processes each item based on its data type"""
        if isinstance(item, torch.Tensor) and not keep_torch_device:
            return item.to(map_location)
        elif cp is not None and isinstance(item, cp.ndarray):
            return cp.asnumpy(item)
        return item

    # Process each item in the loaded data
    for name, value in loaded_dict.items():
        if isinstance(value, list):
            loaded_dict[name] = [process_item(item) for item in value]
        else:
            loaded_dict[name] = process_item(value)
            
    if func_time:
        t_end = time.perf_counter()
        print(f"Time for dict_read_pkl {filename}: {t_end - t_start:.3f} s")

    return loaded_dict







def try_read_solver_dict(filename):
    try:
        return dict_read_pkl(filename)
    except Exception as exc:
        print(f"skip {filename}: {exc}")
        return None


def to_numpy(array):
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    if cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


def plot_model_list(model, title, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    component_names = ["vp", "vs", "rou"]
    units = {
        "vp": "m/s",
        "vs": "m/s",
        "rou": "kg^3/m",
    }
    dx = 20.0
    dz = 20.0

    for i, item in enumerate(model):
        array = to_numpy(item)
        if array.ndim != 3 or array.shape[0] != 3:
            print(f"skip {title} model[{i}]: expected shape (3, nz, nx), got {array.shape}")
            continue

        nz, nx = array.shape[1], array.shape[2]
        extent = [0.0, (nx - 1) * dx / 1000.0, (nz - 1) * dz / 1000.0, 0.0]

        for icomp, name in enumerate(component_names):
            data = array[icomp]
            vmax = np.nanpercentile(np.abs(data), 99.8)
            if not np.isfinite(vmax) or vmax == 0:
                vmin = None
                vmax = None
            else:
                vmin = -vmax

            fig, ax = plt.subplots(figsize=(4, 2.2))
            fig.subplots_adjust(left=0.15, right=0.90, top=0.88, bottom=0.16)
            image = ax.imshow(
                data,
                cmap="gray",
                aspect="auto",
                extent=extent,
                vmin=vmin,
                vmax=vmax,
            )
            # ax.set_title(f"{title}  model[{i}]  {name}", pad=12)
            ax.set_xlabel("Distance (km)")
            ax.set_ylabel("Depth (km)")
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()
            ax.tick_params(axis="x", labeltop=True, labelbottom=False, top=True, bottom=False)
            cbar = fig.colorbar(image, ax=ax, shrink=0.92, fraction=0.046, pad=0.025)
            cbar.set_label(units[name])

            output_file = os.path.join(output_dir, f"{title}_model_{i:03d}_{name}.pdf")
            fig.savefig(output_file, dpi=200, bbox_inches="tight", pad_inches=0.02)
            # output_file = os.path.join(output_dir, f"{title}_model_{i:03d}_{name}.png")
            # fig.savefig(output_file, dpi=200, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            print(f"write {output_file}")



solver_paths = {
    "1order-born": "../../Data/Chapter7-data/1order-born/solver_dict.pkl",
    "2order-cg": "../../Data/Chapter7-data/2order-cg/solver_dict.pkl",
    "2order-lbfgs": "../../Data/Chapter7-data/2order-lbfgs/solver_dict.pkl",
}

for name, filename in solver_paths.items():
    solver_dict = try_read_solver_dict(filename)
    if solver_dict is None or "model" not in solver_dict:
        continue
    plot_model_list(solver_dict["model"], name, "./plots_inv")
    
