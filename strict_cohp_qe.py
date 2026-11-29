#!/usr/bin/env python3
"""
strict_cohp_qe.py — Strict Löwdin-orthogonalized Projected Crystal Orbital Hamilton Population
(-pCOHP) and integrated COHP (ICOHP) calculator from Quantum ESPRESSO's atomic_proj.xml.
Features streaming XML parsing (low RAM footprint for >1 GB files) and automatic classification
of bonds into Total, Bulk, and Defect (undercoordinated vacancy-adjacent) environments.
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

# ================= USER CONFIGURATION =================
QE_INPUT = "BiAlBO_nscf.in"                           # QE input file for reading crystal geometry
ATOMIC_PROJ_XML = "./out/albo.save/atomic_proj.xml"
E_REF = 9.3491                                        # Fermi energy / VBM from scf.out (eV)

# Bond length windows (in Angstroms)
BOND_RANGES = {
    ("Bi", "O"): (1.8, 3.2),
    ("Al", "O"): (1.5, 2.5),
    ("B",  "O"): (1.1, 1.9),
}

# Defect region selection:
# Set to None for automatic detection of atoms with reduced coordination numbers,
# or specify Cartesian coordinates [x, y, z] in Angstroms.
MANUAL_DEFECT_CENTER = None
DEFECT_RADIUS = 3.8

E_MIN, E_MAX = -14.0, 8.0   # Energy window relative to E_REF (eV)
N_E_PTS = 1200              # Number of energy grid points
SIGMA = 0.06                # Gaussian broadening width (eV)
OUT_CSV = "albo_full_cohp.csv"
OUT_PNG = "albo_full_cohp.png"
# ======================================================

RY_TO_EV = 13.605693122994


def parse_atomic_proj_streaming(xml_path: str):
    """Streaming XML parser for atomic_proj.xml (minimizes RAM usage on files > 1 GB)."""
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"File '{xml_path}' not found!")

    nbnd = nk = natwfc = 0
    e_scale = 2.0 * RY_TO_EV
    energies = weights = proj = None
    ik = -1
    iwfc = 0

    context = ET.iterparse(xml_path, events=("start", "end"))
    for event, elem in context:
        tag = elem.tag
        if event == "start":
            if tag == "HEADER":
                nbnd = int(elem.attrib["NUMBER_OF_BANDS"])
                nk = int(elem.attrib["NUMBER_OF_K-POINTS"])
                natwfc = int(elem.attrib["NUMBER_OF_ATOMIC_WFC"])
                units = elem.attrib.get("UNITS", "Hartree").lower()
                e_scale = 2.0 * RY_TO_EV if "hartree" in units else (RY_TO_EV if "ry" in units else 1.0)

                energies = np.zeros((nk, nbnd), dtype=np.float64)
                weights = np.zeros(nk, dtype=np.float64)
                proj = np.zeros((nk, natwfc, nbnd), dtype=np.complex128)

            elif tag == "K-POINT":
                ik += 1
                iwfc = 0
                weights[ik] = float(elem.attrib["Weight"])

        elif event == "end":
            if tag == "E" and elem.text:
                e_vals = np.fromstring(elem.text, sep=" ") * e_scale
                energies[ik, :] = e_vals[:nbnd]
                elem.clear()

            elif tag == "ATOMIC_WFC" and elem.text:
                raw = np.fromstring(elem.text.replace(",", " "), sep=" ")
                if len(raw) == 2 * nbnd:
                    proj[ik, iwfc, :] = raw[0::2] + 1j * raw[1::2]
                else:
                    proj[ik, iwfc, :] = raw[:nbnd]
                iwfc += 1
                elem.clear()

            elif tag in ("PROJS", "K-POINT"):
                elem.clear()

    weights /= np.sum(weights)
    return energies, weights, proj


def lowdin_orthogonalize_and_hamiltonian(energies: np.ndarray, weights: np.ndarray, proj: np.ndarray):
    """Perform SVD-based Löwdin symmetric orthogonalization C(k) -> U(k) and reconstruct H_{mu,nu}(k)."""
    nk, natwfc, nbnd = proj.shape
    U_all = np.zeros_like(proj)
    H_all = np.zeros((nk, natwfc, natwfc), dtype=np.complex128)

    total_spilling = 0.0
    for ik in range(nk):
        C_k = proj[ik]
        occ_mask = energies[ik] <= 0.0
        if np.any(occ_mask):
            C_occ = C_k[:, occ_mask]
            n_occ = np.sum(occ_mask)
            charge_proj = np.real(np.trace(C_occ.conj().T @ C_occ)) / n_occ
            total_spilling += weights[ik] * max(0.0, 1.0 - charge_proj)

        W, _, Vh = np.linalg.svd(C_k, full_matrices=False)
        U_k = W @ Vh
        U_all[ik] = U_k
        H_all[ik] = (U_k * energies[ik][None, :]) @ U_k.conj().T

    print(f"[Strict COHP] Average Charge Spilling = {total_spilling * 100:.2f}%")
    return U_all, H_all


def map_orbitals_to_atoms(atoms, natwfc: int) -> list[tuple[int, int]]:
    """Map atomic wavefunction projector indices to atomic indices in the unit cell."""
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)
    if natwfc == 4 * n_atoms:
        orbs_per_elem = {"Bi": 4, "Al": 4, "O": 4, "B": 4}
    else:
        n_bi = symbols.count("Bi")
        if natwfc - 9 * n_bi == 4 * (n_atoms - n_bi):
            orbs_per_elem = {"Bi": 9, "Al": 4, "O": 4, "B": 4}
        else:
            raise ValueError(f"Could not distribute {natwfc} atomic projectors across {n_atoms} atoms.")

    ranges = []
    cursor = 0
    for sym in symbols:
        c = orbs_per_elem[sym]
        ranges.append((cursor, cursor + c))
        cursor += c
    return ranges


def find_and_classify_bonds(atoms):
    """Detect all interatomic bonds and classify them into Total, Bulk, and Defect (vacancy-adjacent) sets."""
    i0, i1 = 0, 1
    symbols = atoms.get_chemical_symbols()
    dists = atoms.get_all_distances(mic=True)
    n = len(atoms)

    all_pairs = {f"{el1}-{el2}": [] for (el1, el2) in BOND_RANGES}
    coord_numbers = np.zeros(n, dtype=int)

    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = symbols[i], symbols[j]
            key, r_bounds = None, None
            if (s1, s2) in BOND_RANGES:
                key, r_bounds = f"{s1}-{s2}", BOND_RANGES[(s1, s2)]
            elif (s2, s1) in BOND_RANGES:
                key, r_bounds = f"{s2}-{s1}", BOND_RANGES[(s2, s1)]

            if key is not None and (r_bounds[i0] <= dists[i, j] <= r_bounds[i1]):
                all_pairs[key].append((i, j, dists[i, j]))
                coord_numbers[i] += 1
                coord_numbers[j] += 1

    defect_atoms = set()
    if MANUAL_DEFECT_CENTER is not None:
        center = np.array(MANUAL_DEFECT_CENTER, dtype=float)
        temp_atoms = atoms.copy()
        temp_atoms.append("X")
        temp_atoms.positions[-1] = center
        d_to_center = temp_atoms.get_distances(-1, range(n), mic=True)
        defect_atoms = set(np.where(d_to_center <= DEFECT_RADIUS)[i0])
        print(f"[Defect Search] Manual center {center}: found {len(defect_atoms)} atoms within {DEFECT_RADIUS} A.")
    else:
        for sym in set(symbols):
            sym_indices = [idx for idx, s in enumerate(symbols) if s == sym]
            cns = coord_numbers[sym_indices]
            normal_cn = int(np.bincount(cns).argmax())
            undercoord = [idx for idx in sym_indices if coord_numbers[idx] < normal_cn]
            if undercoord:
                defect_atoms.update(undercoord)
                print(f"[Defect Search] {sym}: bulk CN = {normal_cn}, undercoordinated defect atoms = {len(undercoord)}")

    classified_pairs = {}
    for key, plist in all_pairs.items():
        bulk_list, defect_list = [], []
        for (i, j, d) in plist:
            if (i in defect_atoms) or (j in defect_atoms):
                defect_list.append((i, j, d))
            else:
                bulk_list.append((i, j, d))
        classified_pairs[f"{key}_Total"] = plist
        classified_pairs[f"{key}_Bulk"] = bulk_list
        classified_pairs[f"{key}_Defect"] = defect_list

    return classified_pairs


def main() -> None:
    i0, i1, i2 = 0, 1, 2
    atoms = read(QE_INPUT, format="espresso-in")
    print(f"[Strict COHP] Streaming {ATOMIC_PROJ_XML}...")
    energies, weights, proj = parse_atomic_proj_streaming(ATOMIC_PROJ_XML)
    energies -= E_REF
    nk, natwfc, nbnd = proj.shape
    print(f"[Strict COHP] Loaded: {nk} k-points, {nbnd} bands, {natwfc} atomic orbitals.")

    U_all, H_all = lowdin_orthogonalize_and_hamiltonian(energies, weights, proj)
    del proj

    atom_ranges = map_orbitals_to_atoms(atoms, natwfc)
    classified_pairs = find_and_classify_bonds(atoms)

    e_grid = np.linspace(E_MIN, E_MAX, N_E_PTS)
    de = e_grid[i1] - e_grid[i0]
    norm_g = 1.0 / (SIGMA * np.sqrt(2.0 * np.pi))
    gauss_weighted = 2.0 * weights[None, :, None] * norm_g * np.exp(
        -0.5 * ((e_grid[:, None, None] - energies[None, :, :]) / SIGMA) ** 2
    )

    results = {"E_minus_EF": e_grid}
    plt.figure(figsize=(6.6, 8.2), dpi=300)
    plt.axvline(0.0, color="black", linewidth=1.0)
    plt.axhline(0.0, color="crimson", linestyle="--", linewidth=1.3, label="$E_F$")

    colors = {"Bi-O": "#1f77b4", "Al-O": "#2ca02c", "B-O": "#ff7f0e"}

    print("\n--- Quantitative Bond Strengths (ICOHP integrated up to E_F) ---")
    for label, pair_list in classified_pairs.items():
        if not pair_list:
            continue

        avg_dist = np.mean([p[i2] for p in pair_list])
        pcohp_sum = np.zeros(N_E_PTS, dtype=np.float64)
        icohp_total = 0.0

        for (i, j, _) in pair_list:
            a0, a1 = atom_ranges[i]
            b0, b1 = atom_ranges[j]

            U_i = U_all[:, a0:a1, :]
            U_j = U_all[:, b0:b1, :]
            H_ij = H_all[:, a0:a1, b0:b1]

            cohp_kn = np.real(np.einsum("kmn,kmv,kvn->kn", U_i.conj(), H_ij, U_j))

            occ_mask = energies <= 0.0
            icohp_total += 2.0 * np.sum(weights[:, None] * cohp_kn * occ_mask)
            pcohp_sum += np.einsum("ekn,kn->e", gauss_weighted, -cohp_kn)

        n_bonds = len(pair_list)
        pcohp_per_bond = pcohp_sum / n_bonds
        icohp_per_bond = icohp_total / n_bonds
        print(f"  {label:<12} | bonds: {n_bonds:>3} | avg length: {avg_dist:.3f} A | ICOHP = {icohp_per_bond:+.4f} eV/bond")

        results[f"minus_pCOHP_{label}"] = pcohp_per_bond
        results[f"minus_IpCOHP_{label}"] = np.cumsum(pcohp_per_bond) * de

        # Plot Total (solid) and Defect (dashed) curves for clarity
        bond_type, region = label.split("_")
        if region in ("Total", "Defect"):
            c = colors.get(bond_type, "gray")
            ls = "-" if region == "Total" else "--"
            lw = 1.8 if region == "Total" else 2.0
            plt.plot(
                pcohp_per_bond, e_grid,
                color=c, linestyle=ls, linewidth=lw,
                label=f"{bond_type} ({region}, {icohp_per_bond:.2f} eV)",
            )

    col_names = list(results.keys())
    out_mat = np.column_stack([results[k] for k in col_names])
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(col_names) + "\n")
        f.write(",".join(["eV"] + ["1/eV", "eV"] * ((len(col_names) - 1) // 2)) + "\n")
        np.savetxt(f, out_mat, delimiter=",", fmt="%.6f")

    plt.ylim(E_MIN, E_MAX)
    plt.xlabel(r"$-p\mathrm{COHP}$ (bonding $\rightarrow$ | $\leftarrow$ antibonding)", fontsize=11, fontweight="bold")
    plt.ylabel(r"$E - E_F$ (eV)", fontsize=12, fontweight="bold")
    plt.title(r"Strict Löwdin-Orthogonalized pCOHP (Total vs Defect)", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"\n[Strict COHP] Completed! CSV: {OUT_CSV}, Plot: {OUT_PNG}")


if __name__ == "__main__":
    main()


