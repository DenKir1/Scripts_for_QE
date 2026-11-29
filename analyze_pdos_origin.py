#!/usr/bin/env python3
"""
analyze_pdos_origin.py — Post-processing and publication plotting tool for Quantum ESPRESSO
sumpdos.x / projwfc.x outputs. Automatically handles non-magnetic, collinear spin-polarized
(nspin=2), and spin-orbit coupled (SOC j-resolved) datasets, repairs Fortran column overflows
('*******'), exports an Origin-ready CSV, and generates 3 publication-grade figures:
  1) pdos_1_elements_total.png   — Total and element-summed PDOS
  2) pdos_2_sublattices.png      — Comparison of symmetry-inequivalent atomic sites
  3) pdos_3_orbitals_detailed.png — Detailed orbital-resolved PDOS
"""

import argparse
import glob
import logging
import os
import re
import numpy as np
import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ================= USER CONFIGURATION =================
DEFAULT_FOLDER = "BiAlBO"           # Default directory containing PDOS files (or "" for current dir)
OUT_CSV_NAME = "pdos_origin.csv"    # Output CSV filename for OriginLab

E_FERMI = 9.3491                    # Fermi energy from Quantum ESPRESSO (eV); overridable via --ef
E_PLOT_MIN = -20.0                  # Lower energy bound on plots relative to E_F (eV)
E_PLOT_MAX = 10.0                   # Upper energy bound on plots relative to E_F (eV)
Y_MAX_LIMIT = None                  # None: auto-scale y-axis within [E_PLOT_MIN, E_PLOT_MAX]

MIRROR_SPIN_DOWN = True             # True: mirror spin-down channel to negative y-axis
MIRROR_SOC_LOW_J = True             # True: mirror j = l - 1/2 states to negative y-axis
# ======================================================


def parse_file_role(filename: str):
    """Classify a PDOS filename into chemical element, site label, orbital shell, j-value, and clean column name."""
    i0 = 0
    fname = os.path.basename(filename)
    base = os.path.splitext(fname)[i0]

    # Total cell DOS: *.pdos_tot or tot.dat / total.dat
    if fname.endswith(".pdos_tot") or base.lower() in ("tot", "total", "dos_tot", "total_dos"):
        return "Total", "Total", "", None, "Total_DOS"

    # Element-summed file from sumpdos.x: e.g., Cu_tot.dat, La_tot.dat
    m_elem_tot = re.match(r"^([A-Za-z]+)(\d*)_tot$", base, re.IGNORECASE)
    if m_elem_tot:
        chem, idx = m_elem_tot.group(1), m_elem_tot.group(2)
        if len(chem) > 2:  # Calculation prefix (e.g., albo_tot.dat) rather than chemical symbol
            return "Total", "Total", "", None, "Total_DOS"
        site = f"{chem}{idx}"
        return chem, site, "tot", None, f"{site}_tot"

    # Spin-orbit coupled (SOC) format: e.g., Fe1_3d_j1.5, Co_d_j2.5
    m_soc = re.match(r"^([A-Za-z]+)(\d*)_(\d*[spdf])_j([0-9.]+)$", base, re.IGNORECASE)
    if m_soc:
        chem, idx = m_soc.group(1), m_soc.group(2)
        orb_full = m_soc.group(3).lower()
        shell = orb_full[-1]
        j_str = m_soc.group(4)
        site = f"{chem}{idx}"
        return chem, site, shell, float(j_str), f"{site}_{orb_full}_j{j_str}"

    # Standard sumpdos.x format: e.g., Cu1_d, O_2p, Fe2_s
    m_std = re.match(r"^([A-Za-z]+)(\d*)_(\d*[spdf])$", base, re.IGNORECASE)
    if m_std:
        chem, idx = m_std.group(1), m_std.group(2)
        orb_full = m_std.group(3).lower()
        shell = orb_full[-1]
        site = f"{chem}{idx}"
        return chem, site, shell, None, f"{site}_{orb_full}"

    chem_fallback = re.sub(r"\d+$", "", base.split("_")[i0])
    return chem_fallback, base, "", None, base


def is_low_j_multiplet(shell: str, j_val: float | None) -> bool:
    """Return True if j corresponds to the lower spin-orbit multiplet j = l - 1/2 (for l > 0)."""
    if j_val is None or not shell:
        return False
    l_map = {"s": 0.0, "p": 1.0, "d": 2.0, "f": 3.0}
    l_val = l_map.get(shell.lower(), 0.0)
    return (l_val > 0.0) and (abs(j_val - (l_val - 0.5)) < 1e-3)


def make_clean_legend(col_name: str) -> str:
    """Format column identifiers into concise publication legend labels."""
    if col_name.startswith("Total_DOS"):
        return "Total"
    name = col_name.replace("_up", "").replace("_dn", "")
    name = name.replace("_total_sum", "").replace("_sum", "")
    name = re.sub(r"_j([0-9.]+)", r" (j=\1)", name)
    return name.replace("_", " ").strip()


def load_pdos_dat(filepath: str) -> np.ndarray:
    """Parse QE .dat / .pdos_tot files, handling merged fixed-width columns and '*******' overflows."""
    token_re = re.compile(r"\*+|[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?")
    rows = []
    expected_cols = None

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue

            raw_tokens = token_re.findall(s)
            if not raw_tokens:
                continue

            if expected_cols is None:
                expected_cols = len(raw_tokens)
            elif len(raw_tokens) != expected_cols:
                continue

            parsed_row = []
            for col_i, tok in enumerate(raw_tokens):
                if "*" in tok:
                    parsed_row.append(0.0)
                else:
                    val = float(tok.replace("D", "E").replace("d", "e"))
                    # Filter out fixed-width column-merging artifacts (> 5000 states/eV)
                    if col_i > 0 and abs(val) > 5000.0:
                        val = 0.0
                    parsed_row.append(val)
            rows.append(parsed_row)

    return np.array(rows, dtype=np.float64)


def style_axis(ax, visible_arrays, e_label: str, ylabel: str, title: str, is_mirrored: bool) -> None:
    """Apply uniform publication-quality styling, axes limits, and bold typography."""
    ax.axvline(0.0, color="crimson", linestyle="--", linewidth=1.6, label="$E_F$")
    if is_mirrored:
        ax.axhline(0.0, color="black", linewidth=1.1)

    ax.set_xlim(E_PLOT_MIN, E_PLOT_MAX)

    if visible_arrays:
        y_max_val = max(float(np.max(arr)) for arr in visible_arrays if len(arr) > 0)
        y_min_val = min(float(np.min(arr)) for arr in visible_arrays if len(arr) > 0)

        if Y_MAX_LIMIT is not None:
            top = float(Y_MAX_LIMIT)
            bottom = -float(Y_MAX_LIMIT) if is_mirrored else 0.0
        else:
            pad_top = max(abs(y_max_val) * 0.12, 0.2)
            top = y_max_val + pad_top
            if is_mirrored:
                pad_bot = max(abs(y_min_val) * 0.12, 0.2)
                bottom = y_min_val - pad_bot
            else:
                bottom = min(0.0, y_min_val - pad_top * 0.5)

        if top > bottom:
            ax.set_ylim(bottom, top)

    ax.set_xlabel(f"{e_label} (eV)", fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.tick_params(axis="both", which="major", labelsize=11, width=1.5, length=5)

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.grid(True, linestyle=":", alpha=0.55)
    leg = ax.legend(loc="upper right", frameon=True, fontsize=10.5, ncol=2)
    for text in leg.get_texts():
        text.set_fontweight("bold")


def plot_series_pair(ax, e_sub, y_up, y_dn, color, label_text: str, lw: float = 1.8, ls: str = "-", fill_gray: bool = False) -> None:
    """Plot both spin/SOC branches (+ and -) in matching color with a single legend entry."""
    if fill_gray:
        ax.fill_between(e_sub, 0, y_up, color="lightgray", alpha=0.6)
        if y_dn is not None:
            ax.fill_between(e_sub, 0, y_dn, color="lightgray", alpha=0.6)

    ax.plot(e_sub, y_up, color=color, linewidth=lw, linestyle=ls, label=label_text)
    if y_dn is not None:
        ax.plot(e_sub, y_dn, color=color, linewidth=lw, linestyle=ls)


def plot_pdos_figures(energy, e_label: str, raw_cols: dict, sum_cols: dict, is_mirrored: bool, out_dir: str) -> None:
    """Generate and save all three high-resolution (600 DPI) PDOS comparison plots."""
    i0 = 0
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    mask = (energy >= E_PLOT_MIN) & (energy <= E_PLOT_MAX)
    if not np.any(mask):
        raise ValueError(
            f"No data points inside window [{E_PLOT_MIN}, {E_PLOT_MAX}] eV! "
            f"Available energy range: [{energy.min():.2f}, {energy.max():.2f}] eV. "
            f"Specify the correct Fermi energy via E_FERMI or --ef."
        )

    e_sub = energy[mask]
    colors = list(plt.cm.tab10.colors) + list(plt.cm.Dark2.colors)

    def get_up_dn(col_dict: dict, base_name: str):
        if f"{base_name}_up" in col_dict:
            y_u = col_dict[f"{base_name}_up"][mask]
            y_d = col_dict[f"{base_name}_dn"][mask] if f"{base_name}_dn" in col_dict else None
            return y_u, y_d
        if base_name in col_dict:
            return col_dict[base_name][mask], None
        return None, None

    # --- FIGURE 1: Total DOS and Element-Resolved Sums ---
    fig1, ax1 = plt.subplots(figsize=(8.8, 5.6))
    vis_1 = []
    is_spin_polarized_elements = any(k.endswith("_total_sum_dn") for k in sum_cols)

    tot_u, tot_d = get_up_dn(raw_cols, "Total_DOS")
    if tot_u is not None:
        if not is_spin_polarized_elements:
            if tot_d is not None:
                tot_u = np.abs(tot_u) + np.abs(tot_d)
                tot_d = None
            else:
                tot_u = np.abs(tot_u)

        vis_1.append(tot_u)
        if tot_d is not None:
            vis_1.append(tot_d)
        plot_series_pair(ax1, e_sub, tot_u, tot_d, "black", "Total", lw=1.6, fill_gray=True)

    elem_bases = sorted({
        k.replace("_up", "").replace("_dn", "")
        for k in sum_cols if "_total_sum" in k
    })
    for idx, eb in enumerate(elem_bases):
        y_u, y_d = get_up_dn(sum_cols, eb)
        if y_u is not None:
            vis_1.append(y_u)
            if y_d is not None:
                vis_1.append(y_d)
            plot_series_pair(ax1, e_sub, y_u, y_d, colors[idx % len(colors)], make_clean_legend(eb), lw=1.9)

    style_axis(ax1, vis_1, e_label, "Density of States (states/eV)", "Total and Element-Resolved PDOS", is_mirrored)
    plt.tight_layout()
    p1 = os.path.join(out_dir, "pdos_1_elements_total.png")
    plt.savefig(p1, dpi=600, bbox_inches="tight")
    plt.close(fig1)

    # --- FIGURE 2: Symmetry-Inequivalent Sublattices ---
    site_map = {}
    for k, arr in raw_cols.items():
        if k.startswith("Total_DOS"):
            continue
        site_part = k.split("_")[i0]
        spin_tag = "_dn" if k.endswith("_dn") else ("_up" if k.endswith("_up") else "")
        key = f"{site_part}{spin_tag}"
        site_map[key] = site_map.get(key, np.zeros_like(energy)) + arr

    fig2, ax2 = plt.subplots(figsize=(8.8, 5.6))
    vis_2 = []

    site_bases = sorted({k.replace("_up", "").replace("_dn", "") for k in site_map})
    for idx, sb in enumerate(site_bases):
        y_u, y_d = get_up_dn(site_map, sb)
        if y_u is not None:
            vis_2.append(y_u)
            if y_d is not None:
                vis_2.append(y_d)
            plot_series_pair(ax2, e_sub, y_u, y_d, colors[idx % len(colors)], sb, lw=1.8)

    style_axis(ax2, vis_2, e_label, "Site-Projected DOS (states/eV)", "Sublattice Comparison", is_mirrored)
    plt.tight_layout()
    p2 = os.path.join(out_dir, "pdos_2_sublattices.png")
    plt.savefig(p2, dpi=600, bbox_inches="tight")
    plt.close(fig2)

    # --- FIGURE 3: Detailed Orbital-Resolved PDOS ---
    orb_bases = sorted({
        k.replace("_up", "").replace("_dn", "")
        for k in raw_cols if not k.startswith("Total_DOS")
    })
    if orb_bases:
        fig3, ax3 = plt.subplots(figsize=(9.2, 6.0))
        vis_3 = []

        for idx, ob in enumerate(orb_bases):
            y_u, y_d = get_up_dn(raw_cols, ob)
            if y_u is not None:
                vis_3.append(y_u)
                if y_d is not None:
                    vis_3.append(y_d)
                plot_series_pair(ax3, e_sub, y_u, y_d, colors[idx % len(colors)], make_clean_legend(ob), lw=1.6)

        style_axis(ax3, vis_3, e_label, "Orbital PDOS (states/eV)", "Orbital-Resolved PDOS", is_mirrored)
        plt.tight_layout()
        p3 = os.path.join(out_dir, "pdos_3_orbitals_detailed.png")
        plt.savefig(p3, dpi=600, bbox_inches="tight")
        plt.close(fig3)
    else:
        p3 = "skipped (no individual orbital files found)"

    print(f"[Plot] Figures saved to '{out_dir}':\n  1) {p1}\n  2) {p2}\n  3) {p3}")


def main() -> None:
    i0, i1, i2 = 0, 1, 2
    parser = argparse.ArgumentParser(description="Aggregate Quantum ESPRESSO PDOS files for OriginLab and plotting")
    parser.add_argument("folder", nargs="?", default=None, help="Directory containing PDOS .dat / .pdos_tot files")
    parser.add_argument("--ef", type=float, default=None, help="Fermi energy (eV)")
    args = parser.parse_args()

    if args.folder is not None:
        folder_path = os.path.abspath(args.folder)
    elif DEFAULT_FOLDER:
        folder_path = os.path.abspath(DEFAULT_FOLDER)
    else:
        folder_path = os.getcwd()

    e_fermi = args.ef if args.ef is not None else E_FERMI
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Directory not found: '{folder_path}'")

    out_csv_path = os.path.join(folder_path, OUT_CSV_NAME)

    all_candidates = glob.glob(os.path.join(folder_path, "*.dat")) + glob.glob(os.path.join(folder_path, "*.pdos_tot"))
    dat_files = sorted({
        f for f in all_candidates
        if os.path.basename(f) != OUT_CSV_NAME
    })
    if not dat_files:
        raise FileNotFoundError(f"No '*.dat' or '*.pdos_tot' files found in '{folder_path}'!")

    energy = None
    raw_cols, sum_cols, sites_per_chem = {}, {}, {}
    has_negative_branch = False

    for filepath in dat_files:
        data = load_pdos_dat(filepath)
        if data.ndim == 1:
            data = data[None, :]
        if energy is None:
            energy = data[:, i0].copy()

        chem, site, shell, j_val, clean_label = parse_file_role(filepath)

        # Skip element-total files (e.g., Cu_tot.dat) if orbital-resolved files exist (Cu_d.dat)
        if shell == "tot" and any(
            os.path.basename(f).startswith(f"{site}_") and not os.path.basename(f).endswith("_tot.dat")
            for f in dat_files
        ):
            continue

        if chem != "Total":
            sites_per_chem.setdefault(chem, set()).add(site)

        n_cols = data.shape[i1]
        is_soc_file = (j_val is not None) or ("_j" in os.path.basename(filepath).lower())

        # Handle Total DOS (*.pdos_tot / tot.dat)
        if chem == "Total":
            if n_cols >= 5:
                sign_dn = -1.0 if MIRROR_SPIN_DOWN else 1.0
                if MIRROR_SPIN_DOWN:
                    has_negative_branch = True
                raw_cols["Total_DOS_up"] = np.abs(data[:, i1].copy())
                raw_cols["Total_DOS_dn"] = sign_dn * np.abs(data[:, i2].copy())
            else:
                raw_cols["Total_DOS"] = np.abs(data[:, i1].copy())
            continue

        # Mode 1: Spin-polarized collinear nspin = 2 (3 columns: E, up, down)
        if n_cols >= 3 and not is_soc_file:
            sign_dn = -1.0 if MIRROR_SPIN_DOWN else 1.0
            if MIRROR_SPIN_DOWN:
                has_negative_branch = True

            y_up = np.abs(data[:, i1].copy())
            y_dn = sign_dn * np.abs(data[:, i2].copy())

            raw_cols[f"{clean_label}_up"] = y_up
            raw_cols[f"{clean_label}_dn"] = y_dn

            orb_suffix = f"_{shell}" if shell else ""
            sum_cols[f"{chem}{orb_suffix}_sum_up"] = sum_cols.get(f"{chem}{orb_suffix}_sum_up", np.zeros_like(energy)) + y_up
            sum_cols[f"{chem}{orb_suffix}_sum_dn"] = sum_cols.get(f"{chem}{orb_suffix}_sum_dn", np.zeros_like(energy)) + y_dn
            sum_cols[f"{chem}_total_sum_up"] = sum_cols.get(f"{chem}_total_sum_up", np.zeros_like(energy)) + y_up
            sum_cols[f"{chem}_total_sum_dn"] = sum_cols.get(f"{chem}_total_sum_dn", np.zeros_like(energy)) + y_dn

        # Mode 2: Spin-orbit coupled (SOC with _j tag) or non-magnetic (2 columns)
        else:
            y_pos = np.abs(data[:, i1].copy())
            sum_cols[f"{chem}_total_sum"] = sum_cols.get(f"{chem}_total_sum", np.zeros_like(energy)) + y_pos

            sign_soc = -1.0 if (MIRROR_SOC_LOW_J and is_low_j_multiplet(shell, j_val)) else 1.0
            if sign_soc < 0:
                has_negative_branch = True

            y_plot = sign_soc * y_pos
            raw_cols[clean_label] = y_plot

            j_tag = f"_j{j_val:g}" if j_val is not None else ""
            orb_suffix = f"_{shell}{j_tag}" if shell else ""
            sum_cols[f"{chem}{orb_suffix}_sum"] = sum_cols.get(f"{chem}{orb_suffix}_sum", np.zeros_like(energy)) + y_plot

    # Synthesize Total_DOS from element sums if no *.pdos_tot file was present
    if not any(k.startswith("Total_DOS") for k in raw_cols):
        if any(k.endswith("_total_sum_up") for k in sum_cols):
            raw_cols["Total_DOS_up"] = sum(arr for k, arr in sum_cols.items() if k.endswith("_total_sum_up"))
            raw_cols["Total_DOS_dn"] = sum(arr for k, arr in sum_cols.items() if k.endswith("_total_sum_dn"))
        elif any(k.endswith("_total_sum") for k in sum_cols):
            raw_cols["Total_DOS"] = sum(arr for k, arr in sum_cols.items() if k.endswith("_total_sum"))

    filtered_sum_cols = {
        k: arr for k, arr in sum_cols.items()
        if "_total_sum" in k or len(sites_per_chem.get(k.split("_")[i0], set())) > 1
    }

    energy_out = (energy - e_fermi) if e_fermi != 0.0 else energy
    e_label = "E - E_F" if e_fermi != 0.0 else "Energy"

    tot_keys = sorted([k for k in raw_cols if k.startswith("Total_DOS")])
    indiv_keys = sorted([k for k in raw_cols if not k.startswith("Total_DOS")])
    sum_keys = sorted(filtered_sum_cols.keys())

    all_cols = {**raw_cols, **filtered_sum_cols}
    ordered_keys = tot_keys + indiv_keys + sum_keys
    out_matrix = np.column_stack([energy_out] + [all_cols[k] for k in ordered_keys])

    with open(out_csv_path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join([e_label] + ordered_keys) + "\n")
        f.write(",".join(["eV"] + ["states/eV"] * len(ordered_keys)) + "\n")
        np.savetxt(f, out_matrix, delimiter=",", fmt="%.6g")

    vis_mask = (energy_out >= E_PLOT_MIN) & (energy_out <= E_PLOT_MAX)
    max_dos_window = float(np.max(np.abs(out_matrix[vis_mask, 1:]))) if np.any(vis_mask) else 0.0
    print(f"[Origin CSV] Files: {len(dat_files)} | Max PDOS in [{E_PLOT_MIN}, {E_PLOT_MAX}] eV = {max_dos_window:.3f} states/eV -> {out_csv_path}")

    plot_pdos_figures(energy_out, e_label, raw_cols, filtered_sum_cols, has_negative_branch, folder_path)


if __name__ == "__main__":
    main()


