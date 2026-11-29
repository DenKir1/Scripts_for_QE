#!/usr/bin/env python3
"""
plot_unfolded_bands.py — Re-plot effective unfolded band structures directly from
a precomputed 'unfolded_bandstr.dat' file without re-running wavefunction projections.
"""

import numpy as np
import matplotlib.pyplot as plt

# ================= USER CONFIGURATION =================
EBS_FILE = "unfolded_bandstr.dat"   # Precomputed unfolded bandstructure file
OUT_IMAGE = "new_bands.png"         # Output figure filename

E_MIN, E_MAX = -4.0, 4.0            # Energy window relative to Fermi level (eV)
N_E_PTS = 800                       # Energy grid resolution
SIGMA = 0.03                        # Gaussian smearing width in eV (smaller = sharper lines)
COLOR_MAP = "inferno_r"             # Colormap: 'inferno_r', 'Blues', 'Greys', 'viridis', 'plasma'
VMAX_PERCENTILE = 98.0              # Upper brightness clip percentile to highlight dispersive bands
# ======================================================


def main() -> None:
    i0, i1, i2, i3 = 0, 1, 2, 3
    # Columns in unfolded_bandstr.dat: [k_idx, k_path (A^-1), Energy (eV), Spectral_Weight]
    data = np.loadtxt(EBS_FILE, comments="#")
    k_vals = data[:, i1]
    e_vals = data[:, i2]
    w_vals = data[:, i3]

    k_unique = np.unique(k_vals)
    e_grid = np.linspace(E_MIN, E_MAX, N_E_PTS)
    spec = np.zeros((N_E_PTS, len(k_unique)), dtype=np.float64)

    # Filter eigenvalues inside the plotting window for fast spectral accumulation
    mask = (e_vals >= E_MIN - 0.5) & (e_vals <= E_MAX + 0.5) & (w_vals > 1e-5)
    for kv, ev, wv in zip(k_vals[mask], e_vals[mask], w_vals[mask]):
        ik = int(np.searchsorted(k_unique, kv))
        if ik < len(k_unique):
            spec[:, ik] += wv * np.exp(-0.5 * ((e_grid - ev) / SIGMA) ** 2)

    fig, ax = plt.subplots(figsize=(8.0, 5.5), dpi=300)
    vmax_val = float(np.percentile(spec[spec > 0], VMAX_PERCENTILE)) if np.any(spec > 0) else 1.0

    im = ax.pcolormesh(
        k_unique,
        e_grid,
        spec,
        shading="gouraud",
        cmap=COLOR_MAP,
        vmin=0.0,
        vmax=vmax_val,
    )
    ax.axhline(0.0, color="royalblue", linestyle="--", linewidth=1.0, alpha=0.85, label=r"$E_F$")
    ax.set_xlim(float(k_unique.min()), float(k_unique.max()))
    ax.set_ylim(E_MIN, E_MAX)
    ax.set_xlabel(r"Wavevector $k$ ($\mathrm{\AA}^{-1}$)", fontsize=12)
    ax.set_ylabel(r"$E - E_F$ (eV)", fontsize=12)
    ax.set_title("Unfolded Effective Band Structure", fontsize=13, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Spectral weight (arb. units)", fontsize=11)

    plt.tight_layout()
    plt.savefig(OUT_IMAGE, dpi=300)
    print(f"Unfolded band structure saved to '{OUT_IMAGE}'.")


if __name__ == "__main__":
    main()

