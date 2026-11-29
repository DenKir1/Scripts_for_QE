#!/usr/bin/env python3
"""
cif_to_qe_supercell.py — Convert a crystallographic CIF structure into a periodic supercell
and generate a ready-to-run Quantum ESPRESSO pw.x input file using ASE.
"""

from ase.io import read, write

# 1. Read the primitive crystal structure from a CIF file
atoms = read("BiAlBO3.cif")
print("Primitive cell atom count:", len(atoms))
print("Chemical formula:", atoms.get_chemical_formula())

# 2. Construct a periodic supercell (e.g., 2x2x2)
supercell = atoms * (2, 2, 2)
print("2x2x2 supercell atom count:", len(supercell))

# 3. Specify pseudopotential filenames for EVERY chemical species in the structure
pseudopotentials = {
    "O":  "O.pbe-n-kjpaw_psl.0.1.UPF",
    "B":  "B.pbe-n-kjpaw_psl.0.1.UPF",
    "Al": "Al.pbe-n-kjpaw_psl.0.1.UPF",
    "Bi": "Bi.pbe-dn-kjpaw_psl.0.2.2.UPF",
}

# 4. Configure basic Quantum ESPRESSO namelists (&CONTROL, &SYSTEM, &ELECTRONS)
input_data = {
    "control": {
        "calculation": "scf",
        "pseudo_dir": "./pseudo/",  # Directory containing .UPF pseudopotential files
        "outdir": "./tmp/",
    },
    "system": {
        "ecutwfc": 50,
        "ecutrho": 400,
    },
    "electrons": {
        "conv_thr": 1.0e-8,
    },
}

# 5. Export the formatted Quantum ESPRESSO input file
write(
    "pw.in",
    supercell,
    format="espresso-in",
    input_data=input_data,
    pseudopotentials=pseudopotentials,
    kpts=(2, 2, 2),  # Monkhorst-Pack k-point grid for the supercell
)
print("Quantum ESPRESSO input written to 'pw.in'.")

