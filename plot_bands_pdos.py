#!/usr/bin/env python3
"""
plot_bands_pdos.py — Combined two-panel electronic band structure and projected
density of states (PDOS) plotter for Quantum ESPRESSO (bands.x + projwfc.x).
"""

import glob
import matplotlib.pyplot as plt
import numpy as np

# ================= USER CONFIGURATION =================
BANDS_FILE = "bands.dat.gnu"    # Output file from bands.x
DOS_FILE = "prefix.pdos_tot"    # Total DOS file from projwfc.x (or dos.x)
E_FERMI = 5.4321                # Fermi energy / VBM from scf.out or nscf.out (in eV)

# High-symmetry k-point x-coordinates (extract from bands.x standard output)
SYM_POINTS = [0.0000, 0.5774, 0.9107, 1.5774]
SYM_LABELS = [r"$\Gamma$", "M", "K", r"$\Gamma$"]

# Energy window relative to E_F (in eV)
E_MIN, E_MAX = -2.5, 2.5

# PDOS file groups to sum and plot (supports standard shell wildcards *)
# Example: highlight specific atoms surrounding a vacancy alongside bulk orbitals
PDOS_GROUPS = [
    {
        "pattern": "*atm#1(*)*",
        "label": "Atom 1 (vacancy neighbor)",
        "color": "#d62728",
    },
    {
        "pattern": "*atm#2(*)*",
        "label": "Atom 2 (vacancy neighbor)",
        "color": "#1f77b4",
    },
    # Additional orbital projections can be added, e.g.:
    # {"pattern": "*wfc#*(d)*", "label": "All d-states", "color": "#2ca02c"},
]
# ======================================================


def load_bands(filename: str, e_fermi: float):
    """Parse a .gnu band structure file from bands.x and split into individual bands."""
    i0, i1 = 0, 1
    data = np.loadtxt(filename)
    k = data[:, i0]
    e = data[:, i1] - e_fermi

    # Detect k-path resets where k decreases to separate consecutive bands
    breaks = np.where(np.diff(k) < 0)[i0] + 1
    k_bands = np.split(k, breaks)
    e_bands = np.split(e, breaks)
    return k_bands, e_bands


def sum_pdos(file_pattern: str, e_fermi: float):
    """Sum the LDOS column (column 1) across all projwfc.x files matching file_pattern."""
    i0, i1 = 0, 1
    files = glob.glob(file_pattern)
    if not files:
        print(f"[!] Warning: No files found matching pattern '{file_pattern}'!")
        return None, None

    e_grid = None
    total_ldos = None
    for f in files:
        data = np.loadtxt(f)
        if e_grid is None:
            e_grid = data[:, i0] - e_fermi
            total_ldos = np.zeros_like(e_grid)
        # Column 1 holds the local density of states (LDOS) in non-magnetic / SOC files
        total_ldos += data[:, i1]
    return e_grid, total_ldos


def main() -> None:
    i0, i1 = 0, 1
    plt.rcParams.update({"font.size": 12, "font.family": "sans-serif"})

    fig, (ax_band, ax_dos) = plt.subplots(
        1,
        2,
        figsize=(9, 6),
        sharey=True,
        gridspec_kw={"width_ratios": [2.5, 1], "wspace": 0.06},
    )

    # 1. Left panel: Electronic band structure
    k_bands, e_bands = load_bands(BANDS_FILE, E_FERMI)
    for k_b, e_b in zip(k_bands, e_bands):
        ax_band.plot(k_b, e_b, color="#1b263b", linewidth=0.9, alpha=0.65)

    for x in SYM_POINTS:
        ax_band.axvline(x, color="gray", linestyle="-", linewidth=0.7, alpha=0.5)
    ax_band.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)

    ax_band.set_xlim(SYM_POINTS[i0], SYM_POINTS[-1])
    ax_band.set_ylim(E_MIN, E_MAX)
    ax_band.set_xticks(SYM_POINTS)
    ax_band.set_xticklabels(SYM_LABELS)
    ax_band.set_ylabel(r"$E - E_F$ (eV)")
    ax_band.set_title("Band Structure")

    # 2. Right panel: Projected Density of States (PDOS)
    try:
        tot_data = np.loadtxt(DOS_FILE)
        e_tot = tot_data[:, i0] - E_FERMI
        dos_tot = tot_data[:, i1]
        ax_dos.fill_betweenx(
            e_tot, 0, dos_tot, color="lightgray", alpha=0.6, label="Total DOS"
        )
        ax_dos.plot(dos_tot, e_tot, color="gray", linewidth=0.8)
    except Exception as ex:
        print(f"[!] Could not load Total DOS ('{DOS_FILE}'): {ex}")

    max_dos_in_window = 0.0
    for grp in PDOS_GROUPS:
        e_p, pdos_val = sum_pdos(grp["pattern"], E_FERMI)
        if e_p is not None:
            ax_dos.plot(
                pdos_val, e_p, color=grp["color"], linewidth=1.5, label=grp["label"]
            )
            mask = (e_p >= E_MIN) & (e_p <= E_MAX)
            if np.any(mask):
                max_dos_in_window = max(max_dos_in_window, float(np.max(pdos_val[mask])))

    ax_dos.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_dos.set_xlabel("PDOS (states/eV)")
    ax_dos.set_title("Density of States")

    if max_dos_in_window > 0:
        ax_dos.set_xlim(0, max_dos_in_window * 1.15)
    else:
        ax_dos.set_xlim(left=0)

    ax_dos.legend(loc="upper right", fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig("bands_pdos.png", dpi=300, bbox_inches="tight")
    print("Combined band structure + PDOS plot saved to 'bands_pdos.png'.")
    plt.show()


if __name__ == "__main__":
    main()

# ==============================================================================
# USAGE NOTES:
# 1. E_FERMI: Set this to the Fermi energy printed in scf.out or nscf.out
#    ("the Fermi energy is ... ev"). For insulators without smearing, use the
#    Valence Band Maximum (highest occupied level).
# 2. SYM_POINTS: Copy the "x coordinate" values printed by bands.x for each
#    high-symmetry point along your k-path.
# 3. Spin-polarized calculations (nspin = 2):
#    projwfc.x and dos.x output spin-up in column 1 and spin-down in column 2.
#    Plot -data[:, 2] for the spin-down channel to mirror it on the negative axis.
# ==============================================================================

