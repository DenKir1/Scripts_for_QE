# Quantum ESPRESSO Post-Processing & Structure Toolkit

A collection of standalone Python utilities for automating **Quantum ESPRESSO** workflows: supercell and defect structure generation, Brillouin zone band unfolding (`BandUPpy`), Löwdin-orthogonalized Projected Crystal Orbital Hamilton Population (`-pCOHP` / `ICOHP`) bonding analysis, electronic band structure plotting, and OriginLab-ready PDOS aggregation.

---

## 📂 Repository Structure

```text
├── structure/
│   ├── cif_to_qe_supercell.py      # Build periodic supercells from CIF and export pw.x inputs via ASE
│   └── build_defect_supercell.py   # Generate vacancy-engineered supercells (e.g., 3x3x1) and relax.in
├── unfolding/
│   ├── run_unfold.py               # Automated BandUPpy workflow: SC k-mesh -> pw.x -> unfolding -> A(k, E) plot
│   └── plot_unfolded_bands.py      # Fast re-plotting of effective band structures from unfolded_bandstr.dat
├── cohp/
│   ├── strict_cohp_qe.py           # Strict Löwdin-orthogonalized -pCOHP & ICOHP (Total vs. Defect bonds)
│   └── simple_cohp_qe.py           # Lightweight projection-weighted -pCOHP directly from atomic_proj.xml
└── bands_pdos/
    ├── plot_bands.py               # Band structure plotter from bands.x (*.bands.dat.gnu) with VBM/CBM detection
    ├── plot_bands_pdos.py          # Combined two-panel Band Structure + PDOS figure
    └── analyze_pdos_origin.py      # Multi-mode PDOS aggregator (non-magnetic, nspin=2, SOC) + 3 plots + Origin CSV
```

---

## ⚙️ Installation & Prerequisites

### 1. External Ab Initio Software
* **Quantum ESPRESSO** (`v7.x+`: `pw.x`, `bands.x`, `projwfc.x`, `sumpdos.x`)

### 2. Python Environment
Python **3.10+** is recommended. Create a virtual environment and install the required libraries:

```bash
python3 -m venv venv
source venv/bin/activate

# Core scientific & crystallographic dependencies
pip install numpy scipy matplotlib ase

# Optional: required only for Brillouin zone band unfolding (run_unfold.py)
pip install banduppy irrep
```

---

## 📖 Theoretical Overview

### 1. Strict Löwdin-Orthogonalized `-pCOHP` & `ICOHP` (`strict_cohp_qe.py`)
Raw atomic wavefunction projections $C_{\mu n}(\mathbf{k}) = \langle \phi_\mu | \psi_{n\mathbf{k}} \rangle$ stored in Quantum ESPRESSO's `atomic_proj.xml` are non-orthogonal across neighboring sites. `strict_cohp_qe.py` performs symmetric **Löwdin orthogonalization** at every $\mathbf{k}$-point via Singular Value Decomposition (SVD):

$$\mathbf{C}(\mathbf{k}) = \mathbf{W}\mathbf{\Sigma}\mathbf{V}^\dagger \implies \mathbf{U}(\mathbf{k}) = \mathbf{W}\mathbf{V}^\dagger$$

and reconstructs the orthogonal tight-binding Hamiltonian $H_{\mu\nu}(\mathbf{k}) = \sum_n U_{\mu n}(\mathbf{k}) \varepsilon_{n\mathbf{k}} U_{\nu n}^*(\mathbf{k})$. The projected COHP and integrated bond strength (`ICOHP`) for bond $(i, j)$ are evaluated as:

$$-\mathrm{pCOHP}_{ij}(E) = -\sum_{\mathbf{k}, n} w_{\mathbf{k}} \sum_{\mu \in i, \nu \in j} \operatorname{Re}\!\left[ U_{\mu n}^*(\mathbf{k}) H_{\mu\nu}(\mathbf{k}) U_{\nu n}(\mathbf{k}) \right] \delta(E - \varepsilon_{n\mathbf{k}})$$

$$\mathrm{ICOHP}_{ij} = \int_{-\infty}^{E_F} \mathrm{pCOHP}_{ij}(E)\, dE$$

where $-\mathrm{pCOHP} > 0$ denotes bonding states, $-\mathrm{pCOHP} < 0$ denotes antibonding states, and more negative `ICOHP` values indicate stronger covalent bonding. Bonds are automatically classified into **Total**, **Bulk**, and **Defect** (undercoordinated atoms adjacent to vacancies).

### 2. Supercell Band Unfolding (`run_unfold.py`)
When defects or vacancies break primitive translational symmetry, supercell eigenstates $|\Psi_{m\mathbf{K}}\rangle$ fold into a smaller Brillouin zone. Using `BandUPpy`, supercell Bloch states are projected onto primitive cell wavevectors $\mathbf{k} = \mathbf{K} + \mathbf{G}_0$ to recover the effective spectral function:

$$A(\mathbf{k}, E) = \sum_{m} P_{m\mathbf{K}}(\mathbf{k})\, \delta(E - \varepsilon_{m\mathbf{K}}), \qquad P_{m\mathbf{K}}(\mathbf{k}) = \sum_{\mathbf{g}} \left| C_{m\mathbf{K}}(\mathbf{g} + \mathbf{G}_0) \right|^2$$

---

## 🚀 Usage Guide

### 1. Structure & Supercell Generation
* **Standard periodic supercell from CIF**:
  Edit the target CIF filename, supercell dimensions, and pseudopotential dictionary inside `cif_to_qe_supercell.py`, then run:
  ```bash
  python3 cif_to_qe_supercell.py
  ```
  Outputs `pw.in` ready for `pw.x`.

* **Defect / vacancy-engineered supercell**:
  Configure fractional vacancy target coordinates and pseudopotentials in `build_defect_supercell.py`, then run:
  ```bash
  python3 build_defect_supercell.py
  ```
  Verifies minimum interatomic distances under periodic boundary conditions and outputs `supercell_vac.vasp` and `relax.in`.

---

### 2. Brillouin Zone Band Unfolding (`BandUPpy`)
1. Complete a ground-state SCF calculation (`BiAlBO_scf.out`) on the relaxed supercell.
2. Configure `SUPERCELL_MATRIX`, `K_NODES`, `K_PATH_SEGMENTS`, and `PW_COMMAND` in `run_unfold.py`.
3. Generate supercell $\mathbf{k}$-points (`DRY_RUN = True` first to inspect `unfold_bands.in`), then run the full unfolding workflow (`DRY_RUN = False`):
   ```bash
   python3 run_unfold.py
   ```
   Outputs `unfolded_bandstr.dat` and `unfolded_bands.png`.
4. To quickly adjust energy limits, Gaussian smearing (`SIGMA`), or colormaps without re-running `pw.x` or wavefunction projections:
   ```bash
   python3 plot_unfolded_bands.py
   ```

---

### 3. Chemical Bonding Analysis (`-pCOHP` & `ICOHP`)
1. Run `projwfc.x` after `nscf.in` so that `<prefix>.save/atomic_proj.xml` is generated.
2. Set `QE_INPUT`, `ATOMIC_PROJ_XML`, `E_REF` ($E_F$ or VBM in eV), and `BOND_RANGES` in `strict_cohp_qe.py`, then run:
   ```bash
   python3 strict_cohp_qe.py
   ```
   * Streams large XML files (>1 GB) with minimal RAM overhead.
   * Prints average bond lengths and `ICOHP` (eV/bond) for **Total**, **Bulk**, and **Defect** bonds.
   * Exports `albo_full_cohp.csv` (with integrated `-IpCOHP` columns for OriginLab) and `albo_full_cohp.png`.
   * *(For rapid approximate screening without Löwdin orthogonalization, use `python3 simple_cohp_qe.py`).*

---

### 4. Electronic Band Structure & PDOS Visualization
* **Standalone Band Structure (`plot_bands.py`)**:
  Set `BANDS_FILE` (`*.bands.dat.gnu`), `PP_OUT_FILE` (`bands.out`), and `E_REF` (or `None` for automatic VBM/CBM and band gap calculation):
  ```bash
  python3 plot_bands.py
  ```

* **Combined Band Structure + PDOS (`plot_bands_pdos.py`)**:
  Configure `BANDS_FILE`, `DOS_FILE` (`*.pdos_tot`), `SYM_POINTS`, and wildcard `PDOS_GROUPS`:
  ```bash
  python3 plot_bands_pdos.py
  ```

* **OriginLab PDOS Aggregator & Multi-Panel Plotter (`analyze_pdos_origin.py`)**:
  Automatically detects non-magnetic, collinear spin-polarized (`nspin = 2`), and spin-orbit coupled (`SOC`, $j = l \pm 1/2$) files from `sumpdos.x` / `projwfc.x`, repairs Fortran column overflows (`*******`), and exports `pdos_origin.csv` alongside three 600 DPI figures (`pdos_1_elements_total.png`, `pdos_2_sublattices.png`, `pdos_3_orbitals_detailed.png`):
  ```bash
  python3 analyze_pdos_origin.py ./pdos --ef 9.3491
  ```

---

## 📝 Notes & Tips
* **Fermi Energy Alignment**: Always extract `E_REF` / `E_FERMI` from your converged `scf.out` (`the Fermi energy is ... ev` for metals/smearing, or `highest occupied level` for insulators).
* **Wavefunction Disk I/O**: When running `pw.x` prior to `BandUPpy` unfolding, ensure `disk_io = 'medium'` (or `'high'`) in `&CONTROL` so that binary/HDF5 wavefunctions (`wfc*.hdf5` or `wfc*.dat`) are retained inside `<outdir>/<prefix>.save/`.

