# Reference-free probes for foundation MLIPs in molecular dynamics

Code and results for the preprint *What reference-free probes can tell about foundation machine-learned interatomic potentials in molecular dynamics* (A. Naidu). The paper is in [`paper/main.pdf`](paper/main.pdf).

**Main finding: reference-free probes can certify stability and expose outliers; accuracy needs an anchor.**

We tested cheap probes that need no reference calculation (bond scans, short-contact scans, a cross-model committee and a static box-volume scan of liquids) against simulations we ran ourselves with six foundation models: UMA-S, eSEN, OrbMol-v2, MACE-OMol, MACE-POLAR-1-L and MACE-OFF23-L.

- **Stability.** The energy barrier in front of a model's short-range breakdown, compared with the thermal reach $k_\mathrm{B}T\ln 10^5$, identifies the one model that blows up in high-temperature MD (MACE-OFF23-L) and the temperature at which it does. It does not predict which molecule fails. Smoothness over the full bond scan (FSD) varies by a factor of 11 between models but orders them neither by stability nor by accuracy.
- **Outliers.** Comparing models on common configurations finds the model that departs from the others. A static volume scan of a packed liquid box reproduces between-model differences in the enthalpy of vaporisation from 100 ps simulations.
- **Accuracy.** Near equilibrium the models share one intramolecular potential, and an error they share leaves no trace in any probe.
- **Precision.** MACE sums atomic reference energies in the working precision. In single precision this shifts the energy of a heavy-atom liquid box by up to 0.25 eV per molecule, enough to change an enthalpy of vaporisation by 24 kJ/mol.

## Layout

| Folder | Contents |
|---|---|
| `scripts/initial_study/` | Shape metrics on twelve BSCT-SPICE scans (the starting point of the paper) |
| `scripts/bond_scans/` | 485 BSCT-SPICE scans (FSD, errors, reachable defects, committee), MD22 scans, liquid-molecule scans, double-precision controls |
| `scripts/short_contact/` | Short-contact scans and the breakdown barrier $B^*$ |
| `scripts/stability_md/` | High-temperature Langevin MD with blow-up guards, molecule selection, scoring |
| `scripts/liquids/` | Liquid NPT simulations, condensed-phase committee, static box-volume scan, scans against liquid errors |
| `scripts/precision/` | Single- vs double-precision energies, the reference-energy correction, periodic-invariance tests |
| `scripts/nonbonded/` | Rigid-dimer probe on 62 liquids, S66x8 |
| `results/` | Result files behind every figure and table (no raw trajectories) |
| `data/` | Densities of 62 liquids as tabulated in the MACE-POLAR-1 paper (SI Table 7) |
| `paper/` | LaTeX source, bibliography, `make_figures.py` and the figures |
| `environment/` | Pinned GPU environment |

## Rebuilding the figures and tables from the included results (CPU)

```bash
pip install -r requirements.txt

# DFT reference of the 485 BSCT-SPICE scans; the BSCT data are not redistributed here
git clone https://github.com/ryanliu30/bsct external/bsct
python scripts/bond_scans/bsct485_scan.py prepare          # writes results/bond_scans_485/dft.npz

cd paper
python make_figures.py                                     # writes paper/figures/*.pdf
tectonic main.tex                                          # or pdflatex + bibtex
```

The analysis scripts below regenerate the summaries in `results/` from the included files. Run them from the repository root.

| Result | Command |
|---|---|
| 485 scans: FSD, errors, defects, committee | `python scripts/bond_scans/bsct485_analysis.py` |
| Selection of the 39 stability molecules | `python scripts/stability_md/bsct485_select.py` |
| Stability MD outcomes | `python scripts/stability_md/bsct485_md_score.py` |
| Short-contact barriers | `python scripts/short_contact/hcontact_analysis.py` |
| MD22 scan metrics and flags | `python scripts/bond_scans/md22_scans.py summary`, `python scripts/stability_md/thesis_check.py` |
| Liquid-molecule scans (single and double precision) | `python scripts/bond_scans/float64_control.py`, `python scripts/bond_scans/float64_farwall.py` |
| Scan metrics against liquid errors | `python scripts/liquids/liquid_scan_vs_outcome.py` |
| Box-volume scan | `python scripts/liquids/box_scan_analysis.py`, `python scripts/liquids/box_scan_eos_metrics.py` |
| Single-precision correction | `python scripts/precision/mace_precision_correction.py` |
| Periodic invariance | `python scripts/precision/invariance_summary.py` |
| Dimer probe and S66x8 accuracy | `python scripts/nonbonded/accuracy_signals.py` (needs `S66X8_DATA`) |
| Initial twelve-molecule study | `python scripts/initial_study/window_roughness.py results/initial_study/raw_results.json` |

## Running the models and simulations (GPU)

`bash environment/install_gpu.sh` creates the environment used for every model evaluation and simulation (Python 3.12, PyTorch 2.11 with CUDA 12.8, TorchSim 0.6.2, mace-torch at a fixed commit, fairchem-core 2.20.0, orb-models 0.7.0; see `environment/requirements-gpu.txt`). The runs used single NVIDIA A100 and L4 GPUs.

External inputs are read from these environment variables (defaults under `external/`):

| Variable | Contents | Source |
|---|---|---|
| `BSCT_DATA` | `bsct_spice` folder of the BSCT repository | [github.com/ryanliu30/bsct](https://github.com/ryanliu30/bsct) |
| `MD22_DATA` | the `md22_<molecule>.npz` files | [sgdml.org](http://www.sgdml.org/#datasets) |
| `S66X8_DATA` | folder containing `DESS66x8.csv` | [doi:10.5281/zenodo.5676284](https://doi.org/10.5281/zenodo.5676284) |
| `ESEN_CHECKPOINT` | `esen_sm_conserving_all.pt` | [facebook/OMol25 on Hugging Face](https://huggingface.co/facebook/OMol25) (access required) |

UMA-S is downloaded by fairchem (Hugging Face access required); the MACE and OrbMol models are downloaded by their packages. `LIQ_DTYPE=float64` runs the MACE models in double precision.

Generation steps, each followed by the matching analysis command above:

```bash
# 485 bond scans (MACE models in double precision)
python scripts/bond_scans/bsct485_scan.py run orbmol_v2 uma_s esen_sm_cons
LIQ_DTYPE=float64 python scripts/bond_scans/bsct485_scan.py run mace_omol mace_polar mace_off_l

# Stability MD on the 39 molecules: all three temperatures, or --stages T5000
python scripts/stability_md/stability_md.py mace_off_l --set xyzdir --xyz-dir results/stability_md/md_set
python scripts/stability_md/stability_md.py uma_s --set xyzdir --xyz-dir results/stability_md/md_set --stages T5000

# Short-contact scans
python scripts/short_contact/hcontact_scan.py prepare
python scripts/short_contact/hcontact_scan.py run uma_s esen_sm_cons orbmol_v2 mace_omol mace_polar mace_off_l mace_off_l_f64

# MD22: bond scans, then stability MD
python scripts/bond_scans/md22_scans.py prepare
python scripts/bond_scans/md22_scans.py run uma_s esen_sm_cons orbmol_v2 mace_omol mace_polar
python scripts/stability_md/stability_md.py mace_omol --set md22

# Liquids: NPT simulations, committee, box-volume scan
python scripts/liquids/liquid_md.py uma_s acetonitrile water "carbon tetrachloride" methanol
python scripts/liquids/liquid_committee.py
python scripts/liquids/box_volume_scan.py prepare --builder orbmol_v2 --seeds 0 1
python scripts/liquids/box_volume_scan.py evaluate --builder orbmol_v2 --set static

# Bond scans of the liquid molecules, in both precisions for MACE
python scripts/bond_scans/liquid_bondscans.py
LIQ_DTYPE=float64 LIQ_SCAN_TAG=_f64 python scripts/bond_scans/liquid_bondscans.py mace_omol mace_polar
python scripts/bond_scans/scan_metrics_v2.py results/liquid_bondscans uma_s esen_sm_cons orbmol_v2 mace_omol mace_polar

# Precision and invariance
python scripts/precision/mace_precision_check.py mace_omol mace_polar
LIQ_DTYPE=float64 python scripts/precision/mace_precision_check.py mace_omol mace_polar
python scripts/precision/periodic_invariance.py

# Non-bonded probes
python scripts/nonbonded/s66x8_run.py run
python scripts/nonbonded/nb_probes.py run
```

Each script's docstring gives its options in full.

## Notes

- The densities in `data/liquids62_macepolar_table7.csv` are those tabulated in the MACE-POLAR-1 paper. For methanol, acetonitrile and CCl4 they are 0.6–1.2% above the 298 K values; the paper compares its own simulations with 298.15 K values from primary sources.
- Not included: MD trajectories, liquid-box frames and the DFT reference file (rebuilt as above).
