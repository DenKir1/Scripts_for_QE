#!/usr/bin/env python3
"""
analyze_fatbands_origin.py — Post-processing and publication plotting tool for Quantum ESPRESSO
fat bands (projected band structure) from projwfc.x outputs (`filproj`).
Supports collinear and non-collinear SOC (j-resolved) states, exports an Origin-ready CSV,
and generates a high-resolution fat-band figure.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def parse_projwfc_file(filepath: str):
    """
    Parse Quantum ESPRESSO `filproj` output (e.g., proj.dat.projwfc_up).
    Returns:
        states (list of dict): Metadata for each atomic wavefunction state.
        kpts (np.ndarray): Array of k-point coordinates (nk, 3).
        energies (np.ndarray): Eigenvalues in eV (nk, nbnd).
        weights (np.ndarray): Projection weights |<psi_nk | phi_state>|^2 of shape (n_states, nk, nbnd).
    """
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    # Locate header line with n_states, nk, nbnd
    header_idx = None
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            header_idx = i
            n_states, nk, nbnd = map(int, parts)
            break

    if header_idx is None:
        raise ValueError("Could not find (n_states, nk, nbnd) header in projwfc file.")

    # Parse atomic state descriptions
    # Format in QE: state_idx atom_idx atom_name wfc_label j l m_j (for SOC) or l m (for non-SOC)
    states = []
    curr = header_idx + 1
    for _ in range(n_states):
        s = lines[curr].strip()
        parts = s.split()
        st_id = int(parts[0])
        atom_id = int(parts[1])
        atom_sym = parts[2].strip()
        wfc_label = parts[3].strip()  # e.g., '3D', '5P', '4F'
        # Extract orbital letter (s, p, d, f)
        orb_match = re.search(r"([spdfSPDF])", wfc_label)
        orb_type = orb_match.group(1).lower() if orb_match else "unknown"

        j_val = None
        if len(parts) >= 7:
            # SOC format: idx atom_id sym label j l mj
            try:
                j_val = float(parts[4])
            except ValueError:
                j_val = None

        states.append({
            "id": st_id,
            "atom_id": atom_id,
            "atom": atom_sym,
            "label": wfc_label,
            "orb": orb_type,
            "j": j_val,
        })
        curr += 1

    # Parse k-points, band energies, and weights
    kpts = np.zeros((nk, 3), dtype=np.float64)
    energies = np.zeros((nk, nbnd), dtype=np.float64)
    weights = np.zeros((n_states, nk, nbnd), dtype=np.float64)

    # Read k-point coordinates block right after states
    for ik in range(nk):
        k_parts = lines[curr].split()
        kpts[ik] = [float(k_parts[0]), float(k_parts[1]), float(k_parts[2])]
        curr += 1

    # Parse projection blocks
    # QE writes blocks per state or per k-point depending on version; handle standard state->k->band loop
    while curr < len(lines):
        line = lines[curr].strip()
        if not line:
            curr += 1
            continue
        parts = line.split()
        # State header inside data section: "state_idx atom_id sym ..."
        if len(parts) >= 4 and parts[0].isdigit() and parts[1].isdigit() and not parts[2].replace(".", "").isdigit():
            st_idx = int(parts[0]) - 1
            curr += 1
            for ik in range(nk):
                for ib in range(nbnd):
                    # Format: ik ib energy weight
                    data_parts = lines[curr].split()
                    energies[ik, ib] = float(data_parts[2])
                    weights[st_idx, ik, ib] = float(data_parts[3])
                    curr += 1
        else:
            curr += 1

    return states, kpts, energies, weights


def compute_k_path(kpts: np.ndarray) -> np.ndarray:
    """Compute cumulative 1D k-path distance for plotting."""
    dk = np.linalg.norm(np.diff(kpts, axis=0), axis=1)
    # Detect discontinuities (jumps in k-path)
    median_dk = np.median(dk[dk > 1e-6]) if np.any(dk > 1e-6) else 0.0
    if median_dk > 0:
        dk[dk > 5.0 * median_dk] = 0.0
    return np.concatenate([[0.0], np.cumsum(dk)])


def select_weights(states, weights, atom_prefix=None, orb=None, j_val=None):
    """Sum projection weights matching filter criteria."""
    selected = np.zeros_like(weights[0])
    count = 0
    for idx, st in enumerate(states):
        if atom_prefix and not st["atom"].startswith(atom_prefix):
            continue
        if orb and st["orb"] != orb.lower():
            continue
        if j_val is not None and (st["j"] is None or abs(st["j"] - j_val) > 1e-2):
            continue
        selected += weights[idx]
        count += 1
    print(f"Matched {count} states for filter: atom={atom_prefix}, orb={orb}, j={j_val}")
    return selected


def plot_fatbands(
    k_dist: np.ndarray,
    energies_ef: np.ndarray,
    proj_dict: dict,
    emin: float = -4.0,
    emax: float = 4.0,
    high_sym_ticks: dict = None,
    output_png: str = "fatbands_soc.png",
):
    """Plot publication-grade fat bands using colored scatter overlays on grey skeleton bands."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.linewidth": 1.2,
    })

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=300)
    nk, nbnd = energies_ef.shape

    # 1. Plot skeleton band structure
    for ib in range(nbnd):
        ax.plot(k_dist, energies_ef[:, ib], color="#CCCCCC", linewidth=0.8, zorder=1)

    # 2. Overlay projected weights
    colors = ["#D62728", "#1F77B4", "#2CA02C", "#9467BD", "#FF7F0E"]
    for idx, (label, w_mat) in enumerate(proj_dict.items()):
        c = colors[idx % len(colors)]
        # Flatten arrays for fast scatter plotting
        k_grid = np.repeat(k_dist[:, None], nbnd, axis=1).ravel()
        e_grid = energies_ef.ravel()
        w_grid = np.clip(w_mat.ravel(), 0.0, 1.0)

        # Filter points within energy window and non-negligible weight
        mask = (e_grid >= emin - 0.2) & (e_grid <= emax + 0.2) & (w_grid > 0.02)
        ax.scatter(
            k_grid[mask],
            e_grid[mask],
            s=(w_grid[mask] ** 1.3) * 45.0,
            color=c,
            alpha=0.75,
            edgecolors="none",
            label=label,
            zorder=2 + idx,
        )

    # Fermi level and formatting
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=5)
    ax.set_xlim(k_dist[0], k_dist[-1])
    ax.set_ylim(emin, emax)
    ax.set_ylabel(r"$E - E_F$ (eV)", fontsize=12, fontweight="bold")

    if high_sym_ticks:
        tick_pos = list(high_sym_ticks.keys())
        tick_lbl = list(high_sym_ticks.values())
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_lbl, fontsize=12)
        for pos in tick_pos:
            ax.axvline(pos, color="#888888", linestyle=":", linewidth=0.9, zorder=0)

    # Custom legend with fixed marker sizes
    leg = ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=10)
    for handle in leg.legend_handles:
        handle._sizes = [45.0]

    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    print(f"Saved figure: {output_png}")


def export_origin_csv(k_dist, energies_ef, proj_dict, emin=-6.0, emax=6.0, out_csv="fatbands_origin.csv"):
    """Export bands and projection weights in long-table format ready for Origin plotting."""
    nk, nbnd = energies_ef.shape
    rows = []
    for ib in range(nbnd):
        e_band = energies_ef[:, ib]
        if np.max(e_band) < emin or np.min(e_band) > emax:
            continue
        for ik in range(nk):
            row = {
                "Band_Index": ib + 1,
                "k_dist": k_dist[ik],
                "Energy_eV": e_band[ik],
            }
            for label, w_mat in proj_dict.items():
                row[f"Weight_{label}"] = w_mat[ik, ib]
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved Origin CSV: {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    # === USER CONFIGURATION ===
    PROJ_FILE = "proj.dat.projwfc_up"  # Output from projwfc.x (filproj)
    E_FERMI = 12.4567                  # Fermi energy in eV (from scf/nscf output)
    E_MIN, E_MAX = -4.0, 4.0           # Energy window around E_F (eV)

    # Parse file
    states, kpts, energies, weights = parse_projwfc_file(PROJ_FILE)
    k_dist = compute_k_path(kpts)
    energies_ef = energies - E_FERMI

    # Define orbital projections to compare (tailored for Co / Sb / La SOC system)
    projections = {
        "Co_3d_j1.5": select_weights(states, weights, atom_prefix="Co", orb="d", j_val=1.5),
        "Co_3d_j2.5": select_weights(states, weights, atom_prefix="Co", orb="d", j_val=2.5),
        "Sb_5p":      select_weights(states, weights, atom_prefix="Sb", orb="p"),
        "La_5d":      select_weights(states, weights, atom_prefix="La", orb="d"),
    }

    # Optional: specify k-path high-symmetry positions (can inspect k_dist array to set exact values)
    # Example: ticks = {0.0: r"$\Gamma$", 0.5: "X", 1.0: "M", 1.5: r"$\Gamma$"}
    ticks = None

    # Export to Origin and plot
    export_origin_csv(k_dist, energies_ef, projections, emin=E_MIN, emax=E_MAX, out_csv="fatbands_origin.csv")
    plot_fatbands(k_dist, energies_ef, projections, emin=E_MIN, emax=E_MAX, high_sym_ticks=ticks, output_png="fatbands_soc.png")
