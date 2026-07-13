"""
Gabor dual window for redundancy rates OR = 1.5, 2, 3, 4.

Key parameters:
  L        -- window / signal length (samples)
  delta_M  -- time lattice step
  delta_N  -- frequency lattice step
  OR       -- redundancy rate = L / (delta_M * delta_N)
  sigma    -- optimal Gaussian width: sqrt(delta_M * L / delta_N / (2*pi))

Use L = 96 so delta_M is integer for OR = 1.5, 2, 3, 4 with delta_N = 8:
  OR=1.5  ->  delta_M=8
  OR=2    ->  delta_M=6
  OR=3    ->  delta_M=4
  OR=4    ->  delta_M=3
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def gaussian_window(L: int, sigma: float) -> np.ndarray:
    i = np.arange(L, dtype=float)
    scale = (np.pi * sigma ** 2) ** (-0.25)
    return scale * np.exp(-(i - 0.5 * (L - 1)) ** 2 / (2.0 * sigma ** 2))


def construct_H_dual(delta_M: int, delta_N: int, L: int,
                     h_arr: np.ndarray) -> np.ndarray:
    N = L // delta_N
    p = delta_M * delta_N
    H = np.zeros((p, L), dtype=complex)
    k = np.arange(L)
    for n in range(delta_M):
        W = np.exp(-2j * np.pi * n * k / delta_M)
        for m in range(delta_N):
            H[m * delta_M + n, :] = h_arr[(k + m * N) % L] * W
    return H


def compute_dual_window(delta_M: int, delta_N: int, L: int,
                        h_arr: np.ndarray) -> np.ndarray:
    """Canonical dual window via right pseudo-inverse of the frame matrix."""
    H = construct_H_dual(delta_M, delta_N, L, h_arr)
    p = H.shape[0]
    e1 = np.zeros(p, dtype=complex)
    e1[0] = 1.0
    z = np.linalg.solve(H @ H.conj().T, e1)
    return np.real(H.conj().T @ z)


def compute_windows(delta_M: int, delta_N: int, L: int):
    """Return (h, r, OR, sigma) for given lattice parameters."""
    OR    = L / (delta_M * delta_N)
    sigma = np.sqrt(delta_M * L / delta_N / (2.0 * np.pi))
    h = gaussian_window(L, sigma)
    h = h / np.linalg.norm(h)
    r = compute_dual_window(delta_M, delta_N, L, h)
    return h, r, OR, sigma


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # L=96 makes delta_M integer for OR=1.5,2,3,4 with delta_N=8
    L       = 96
    delta_N = 8

    cases = [
        (8, 1.5),   # delta_M=8 -> OR=1.5
        (6, 2),     # delta_M=6 -> OR=2
        (4, 3),     # delta_M=4 -> OR=3
        (3, 4),     # delta_M=3 -> OR=4
    ]

    x = np.arange(L)

    for delta_M, OR_label in cases:
        h, r, OR, sigma = compute_windows(delta_M, delta_N, L)

        residual   = h - r
        norm_r     = np.linalg.norm(r)
        norm_hminr = np.linalg.norm(residual)
        similarity = np.dot(h, r) / (np.linalg.norm(h) * norm_r)

        print(f"OR={OR_label}  dM={delta_M}  dN={delta_N}  sigma={sigma:.3f}"
              f"  ||r||={norm_r:.6f}  ||h-r||={norm_hminr:.6f}"
              f"  similarity={similarity:.8f}")

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.plot(x, h,        'r-',  linewidth=1.8, label='Gaussian window $h$')
        ax.plot(x, r,        'b--', linewidth=1.8, label='Dual window $r$')
        ax.plot(x, residual, 'k:',  linewidth=1.4, label='Residual $h-r$')
        ax.set_xlabel('Sample index')
        ax.set_ylabel('Amplitude')
        ax.legend(fontsize=13)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = f'gabor_dual_window_OR{OR_label}.pdf'
        plt.savefig(fname, bbox_inches='tight')
        fname = f'gabor_dual_window_OR{OR_label}.png'
        plt.savefig(fname, bbox_inches='tight')
        print(f'Saved: {fname}')

    plt.show()


if __name__ == '__main__':
    main()
