#!/usr/bin/env python3
"""
simple_cohp_qe.py — Fast Projected Crystal Orbital Hamilton Population (-pCOHP)
calculator directly from Quantum ESPRESSO's atomic_proj.xml (projwfc.x output).
Exports Origin-ready CSV curves and publication-quality bonding/antibonding plots.
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

# ================= USER CONFIGURATION =================
QE_INPUT = "nscf.in"                           # QE input file for reading crystal structure
ATOMIC_PROJ_XML = "./out/albo.save/atomic_proj.xml"
E_REF = 0.0                                    # VBM / Fermi energy from scf.out (eV)

# Bond length windows (in Angstroms) for automatic neighbor pair detection
BOND_RANGES = {
    ("Bi", "O"): (1.8, 3.2),
    ("Al", "O"): (1.5, 2.5),
    ("B",  "O"): (1.1, 1.9),
}

E_MIN, E_MAX = -12.0, 8.0   # Energy window relative to E_REF (eV)
N_E_PTS = 1000              # Number of energy grid points
SIGMA = 0.08                # Gaussian smearing width (eV)
OUT_CSV = "albo_cohp_qe.csv"
OUT_PNG = "albo_cohp_qe.png"
# ======================================================

RY_TO_EV = 13.605693122994


def parse_atomic_proj_xml(xml_path: str):
    """Parse eigenvalues, k-point weights, and atomic projections <phi_i | psi_nk> from atomic_proj.xml."""
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"File '{xml_path}' not found! Check the path to .save/atomic_proj.xml.")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Read XML header metadata
    header = root.find("HEADER")
    nbnd = int(header.attrib["NUMBER_OF_BANDS"])
    nk = int(header.attrib["NUMBER_OF_K-POINTS"])
    natwfc = int(header.attrib["NUMBER_OF_ATOMIC_WFC"])
    nspin = int(header.attrib["NUMBER_OF_SPIN_COMPONENTS"])

    # Convert energy units to eV (QE XML typically uses Hartree -> * 2 * Ry_to_eV)
    units = header.attrib.get("UNITS", "Hartree").lower()
    e_scale = 2.0 * RY_TO_EV if "hartree" in units else (RY_TO_EV if "ry" in units else 1.0)

    energies = np.zeros((nk, nbnd), dtype=np.float64)
    weights = np.zeros(nk, dtype=np.float64)
    # Projection array shape: (nk, natwfc, nbnd)
    proj = np.zeros((nk, natwfc, nbnd), dtype=np.complex128)

    eigen_root = root.find("EIGENSTATES")
    k_blocks = eigen_root.findall("K-POINT")
    e_blocks = eigen_root.findall("E")
    p_blocks = eigen_root.findall("PROJS")

    for ik in range(nk):
        weights[ik] = float(k_blocks[ik].attrib["Weight"])
        e_vals = np.fromstring(e_blocks[ik].text, sep=" ") * e_scale
        energies[ik, :] = e_vals[:nbnd]

        for iwfc, wfc_node in enumerate(p_blocks[ik].findall("ATOMIC_WFC")):
            raw_nums = np.fromstring(wfc_node.text.replace(",", " "), sep=" ")
            # Modern QE XML format stores complex (Re, Im) pairs per band
            if len(raw_nums) == 2 * nbnd:
                proj[ik, iwfc, :] = raw_nums[0::2] + 1j * raw_nums[1::2]
            else:
                proj[ik, iwfc, :] = raw_nums[:nbnd]

    return energies, weights, proj, nspin


def map_orbitals_to_atoms(atoms, natwfc: int) -> list[tuple[int, int]]:
    """Map atomic wavefunction projector indices to atomic indices in the unit cell."""
    # Standard valence shells: s (1), p (3), d (5) -> s+p = 4, s+p+d = 9
    # Verify exact state counts against projwfc.out if custom pseudopotentials are used.
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)
    if natwfc == 4 * n_atoms:
        orbs_per_elem = {"Bi": 4, "Al": 4, "O": 4, "B": 4}
    else:
        # Automatic fallback for Bi with semicore/valence d-shell (9 orbitals) and 4 for others
        n_bi = symbols.count("Bi")
        rem = natwfc - 9 * n_bi
        if rem == 4 * (n_atoms - n_bi):
            orbs_per_elem = {"Bi": 9, "Al": 4, "O": 4, "B": 4}
        else:
            raise ValueError(
                f"Could not automatically map {natwfc} projectors across {n_atoms} atoms. "
                f"Check the 'state #' list in projwfc.out."
            )

    atom_orb_ranges = []
    cursor = 0
    for sym in symbols:
        count = orbs_per_elem[sym]
        atom_orb_ranges.append((cursor, cursor + count))
        cursor += count
    return atom_orb_ranges


def find_bond_pairs(atoms) -> dict[str, list[tuple[int, int]]]:
    """Identify all interatomic pairs within BOND_RANGES under periodic boundary conditions (MIC)."""
    i0, i1 = 0, 1
    symbols = atoms.get_chemical_symbols()
    dists = atoms.get_all_distances(mic=True)
    pairs_by_type = {f"{el1}-{el2}": [] for (el1, el2) in BOND_RANGES}

    n = len(atoms)
    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = symbols[i], symbols[j]
            key, r_bounds = None, None
            if (s1, s2) in BOND_RANGES:
                key, r_bounds = f"{s1}-{s2}", BOND_RANGES[(s1, s2)]
            elif (s2, s1) in BOND_RANGES:
                key, r_bounds = f"{s2}-{s1}", BOND_RANGES[(s2, s1)]

            if key is not None:
                d = dists[i, j]
                if r_bounds[i0] <= d <= r_bounds[i1]:
                    pairs_by_type[key].append((i, j))
    return pairs_by_type


def main() -> None:
    atoms = read(QE_INPUT, format="espresso-in")
    energies, weights, proj, nspin = parse_atomic_proj_xml(ATOMIC_PROJ_XML)
    energies -= E_REF
    nk, natwfc, nbnd = proj.shape
    print(f"[QE-COHP] Loaded: {nk} k-points, {nbnd} bands, {natwfc} atomic projectors.")

    atom_ranges = map_orbitals_to_atoms(atoms, natwfc)
    pairs_by_type = find_bond_pairs(atoms)

    e_grid = np.linspace(E_MIN, E_MAX, N_E_PTS)
    norm_g = 1.0 / (SIGMA * np.sqrt(2.0 * np.pi))

    # Precompute Gaussian broadening kernels across all (k, n): shape (N_E_PTS, nk, nbnd)
    gauss_kn = norm_g * np.exp(-0.5 * ((e_grid[:, None, None] - energies[None, :, :]) / SIGMA) ** 2)
    gauss_weighted = gauss_kn * weights[None, :, None]

    results = {"E_minus_VBM": e_grid}
    plt.figure(figsize=(5.5, 7.5), dpi=300)
    plt.axvline(0.0, color="black", linewidth=1.0)
    plt.axhline(0.0, color="crimson", linestyle="--", linewidth=1.3, label="VBM / $E_F$")

    for bond_label, pair_list in pairs_by_type.items():
        if not pair_list:
            continue
        print(f"  Bond {bond_label}: found {len(pair_list)} pairs in unit cell...")

        pcohp_curve = np.zeros(N_E_PTS, dtype=np.float64)

        for (i, j) in pair_list:
            i0, i1 = atom_ranges[i]
            j0, j1 = atom_ranges[j]
            # Sum atomic projections over orbitals on each atom in the pair
            ci_sum = np.sum(proj[:, i0:i1, :], axis=1)  # (nk, nbnd)
            cj_sum = np.sum(proj[:, j0:j1, :], axis=1)  # (nk, nbnd)
            overlap_kn = np.real(np.conj(ci_sum) * cj_sum)

            # Energy-weighted coherence: -E_nk * Re(c_i^* c_j), so -pCOHP > 0 indicates bonding
            ham_weight_kn = -energies * overlap_kn
            pcohp_curve += np.einsum("ekn,kn->e", gauss_weighted, ham_weight_kn)

        # Normalize per bond
        pcohp_per_bond = pcohp_curve / len(pair_list)
        results[f"minus_pCOHP_{bond_label}"] = pcohp_per_bond
        plt.plot(pcohp_per_bond, e_grid, linewidth=1.8, label=f"{bond_label} ({len(pair_list)} bonds)")

    # Export Origin-ready CSV table
    col_names = list(results.keys())
    out_mat = np.column_stack([results[k] for k in col_names])
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(col_names) + "\n")
        f.write(",".join(["eV"] + ["arb.units"] * (len(col_names) - 1)) + "\n")
        np.savetxt(f, out_mat, delimiter=",", fmt="%.6f")

    plt.ylim(E_MIN, E_MAX)
    plt.xlabel(r"$-p\mathrm{COHP}$ (bonding $\rightarrow$ | $\leftarrow$ antibonding)", fontsize=11, fontweight="bold")
    plt.ylabel(r"$E - E_{\mathrm{VBM}}$ (eV)", fontsize=12, fontweight="bold")
    plt.title("Projected COHP from QE atomic_proj.xml", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"[QE-COHP] Completed! CSV: {OUT_CSV}, Plot: {OUT_PNG}")


if __name__ == "__main__":
    main()

