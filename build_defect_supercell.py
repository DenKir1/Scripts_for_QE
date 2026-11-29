#!/usr/bin/env python3
"""
build_defect_supercell.py — Construct a 3x3x1 defect supercell from a primitive CIF structure
by introducing controlled cation vacancies (e.g., 1 Bi + 5 Al vacancies), verify minimum
interatomic distances, and generate VASP POSCAR and Quantum ESPRESSO relax.in files.
"""

import numpy as np
from ase.io import read, write

# 1. Read the primitive unit cell from a CIF file (19 atoms)
prim = read("BiAlBO3.cif")

# 2. Build a 3x3x1 supercell (171 atoms)
sc = prim * (3, 3, 1)

# 3. Locate and remove 1 internal Bi atom closest to fractional coordinate (1/3, 1/3, 0)
scaled = sc.get_scaled_positions()
bi_indices = [i for i, a in enumerate(sc) if a.symbol == "Bi"]
bi_center = min(bi_indices, key=lambda i: np.linalg.norm(scaled[i] - np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])))
del sc[bi_center]

# 4. Remove 5 Al atoms distributed across distinct subcell regions
target_zones = [
    np.array([0.15, 0.85, 0.5]),  # Top-left region
    np.array([0.85, 0.85, 0.5]),  # Top-right region
    np.array([0.15, 0.15, 0.5]),  # Bottom-left region
    np.array([0.85, 0.15, 0.5]),  # Bottom-right region
    np.array([0.50, 0.15, 0.5]),  # Bottom-center region
]

to_delete_al = []
for target in target_zones:
    al_indices = [
        i for i, a in enumerate(sc)
        if a.symbol == "Al" and i not in to_delete_al
    ]
    scaled_now = sc.get_scaled_positions()
    closest_al = min(al_indices, key=lambda i: np.linalg.norm(scaled_now[i] - target))
    to_delete_al.append(closest_al)

# Delete selected Al atoms in reverse index order to preserve remaining indices
for idx in sorted(to_delete_al, reverse=True):
    del sc[idx]

# 5. Sanity-check stoichiometry and minimum interatomic distance under PBC
print("Final supercell atom count:", len(sc))
print("Chemical formula:", sc.get_chemical_formula())

dists = sc.get_all_distances(mic=True)
np.fill_diagonal(dists, 100.0)
print(f"Minimum interatomic distance: {dists.min():.3f} Angstrom")

assert len(sc) == 165, "Error: expected 165 atoms after vacancy creation!"
assert dists.min() > 1.2, "Error: unphysically short interatomic distance detected!"

# 6. Export clean structure in VASP format for visualization and band unfolding
write("supercell_vac.vasp", sc, direct=True)

# 7. Generate Quantum ESPRESSO ionic relaxation input (tuned for 16 GB GPU memory)
pseudopotentials = {
    "Bi": "Bi.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Al": "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
    "B":  "B.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "O.pbe-n-kjpaw_psl.0.1.UPF",
}

input_data = {
    "control": {
        "calculation": "relax",
        "prefix": "bibo",
        "outdir": "./tmp/",
        "pseudo_dir": "./pseudo/",
        "etot_conv_thr": 1.0e-5,
        "forc_conv_thr": 1.0e-4,
        "nstep": 150,
        "disk_io": "low",
    },
    "system": {
        "ecutwfc": 45,
        "ecutrho": 360,
        "occupations": "smearing",
        "smearing": "gaussian",
        "degauss": 0.01,
    },
    "electrons": {
        "diagonalization": "david",
        "diago_david_ndim": 2,
        "conv_thr": 1.0e-7,
        "mixing_beta": 0.3,
    },
    "ions": {
        "ion_dynamics": "bfgs",
    },
}

write(
    "relax.in",
    sc,
    format="espresso-in",
    input_data=input_data,
    pseudopotentials=pseudopotentials,
    kpts=None,  # Gamma-only K_POINTS (saves ~50% VRAM on 16 GB GPUs)
)
print("Done! Files 'supercell_vac.vasp' and 'relax.in' have been generated.")

