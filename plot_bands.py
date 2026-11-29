#!/usr/bin/env python3
"""
plot_bands.py — Publication-quality electronic band structure plotter
from Quantum ESPRESSO bands.x output (*.bands.dat.gnu and bands.out).
Automatically identifies VBM, CBM, and band gap when E_REF is set to None.
"""

import re
import numpy as np
import matplotlib.pyplot as plt

# ================= USER CONFIGURATION =================
BANDS_FILE = "albo.bands.dat.gnu"
PP_OUT_FILE = "bands.out"
OUT_IMAGE = "albo_bands.png"

# Reference energy (Fermi energy / VBM in eV from scf.out).
# Set to None to automatically detect VBM from NUM_VALENCE_BANDS.
E_REF = 9.3491
NUM_VALENCE_BANDS = 444  # Number of occupied valence bands (e.g., 888 electrons / 2 for spin-unpolarized)

# High-symmetry k-point labels matching the order in K_POINTS {crystal_b}
LABELS = [r"$\Gamma$", "M", "K", r"$\Gamma$", "A", "L", "H", "A"]

# Energy window on the y-axis relative to E_REF (eV)
Y_MIN, Y_MAX = -2.5, 2.5
# ======================================================


def parse_high_sym_coords(pp_file: str) -> list[float]:
    """Extract x-coordinates of high-symmetry k-points from bands.x output log."""
    coords = []
    try:
        with open(pp_file, "r") as f:
            for line in f:
                if "high-symmetry point:" in line:
                    match = re.search(r"x coordinate\s+([-\d.]+)", line)
                    if match:
                        coords.append(float(match.group(1)))
    except FileNotFoundError:
        print(f"[!] File '{pp_file}' not found; vertical high-symmetry gridlines will be omitted.")
    return coords


def load_bands_gnu(filename: str) -> np.ndarray:
    """Parse a .bands.dat.gnu file into a 3D array of shape (nbnd, nk, 2)."""
    i0, i1 = 0, 1
    bands = []
    current_band = []
    with open(filename, "r") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                if current_band:
                    bands.append(current_band)
                    current_band = []
            else:
                parts = stripped.split()
                current_band.append([float(parts[i0]), float(parts[i1])])
        if current_band:
            bands.append(current_band)
    return np.array(bands)  # shape: (nbnd, nk, 2)


def main() -> None:
    i0, i1 = 0, 1
    data = load_bands_gnu(BANDS_FILE)
    k_axis = data[i0, :, i0]
    energies = data[:, :, i1]  # shape: (nbnd, nk)

    # Determine reference energy (Fermi level or Valence Band Maximum)
    if E_REF is not None:
        e_shift = E_REF
    else:
        vbm = float(np.max(energies[NUM_VALENCE_BANDS - 1, :]))
        cbm = float(np.min(energies[NUM_VALENCE_BANDS, :]))
        band_gap = cbm - vbm
        e_shift = vbm
        print(f"VBM (Valence Band Maximum)    = {vbm:.4f} eV")
        print(f"CBM (Conduction Band Minimum) = {cbm:.4f} eV")
        print(f"Fundamental Band Gap Eg       = {band_gap:.4f} eV")

    energies_shifted = energies - e_shift
    sym_x = parse_high_sym_coords(PP_OUT_FILE)

    # Configure figure
    plt.figure(figsize=(8, 6), dpi=300)

    # Plot valence (blue) and conduction (red) bands
    for b in range(energies_shifted.shape[i0]):
        color = "#1f77b4" if b < NUM_VALENCE_BANDS else "#d62728"
        plt.plot(k_axis, energies_shifted[b, :], color=color, linewidth=1.1, alpha=0.85)

    # Horizontal Fermi level / VBM reference line (0 eV)
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)

    # Vertical gridlines at high-symmetry k-points
    if len(sym_x) == len(LABELS):
        for x in sym_x:
            plt.axvline(x, color="gray", linestyle="-", linewidth=0.8, alpha=0.6)
        plt.xticks(sym_x, LABELS, fontsize=12)
    else:
        print(f"[!] Found {len(sym_x)} symmetry coordinates, but {len(LABELS)} labels were provided. Check LABELS.")

    plt.xlim(k_axis[i0], k_axis[-1])
    plt.ylim(Y_MIN, Y_MAX)
    plt.ylabel(r"$E - E_{\mathrm{F}}$ (eV)", fontsize=13)
    plt.title("Electronic Band Structure", fontsize=14, pad=10)
    plt.yticks(fontsize=11)
    plt.tight_layout()

    plt.savefig(OUT_IMAGE)
    print(f"Band structure plot saved to '{OUT_IMAGE}'.")


if __name__ == "__main__":
    main()

