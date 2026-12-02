# MACE float32 reference-energy error: corrections

## Per-molecule error of the float32 box energy, delta_box / N_mol (meV/molecule; MD frames | static boxes)

| liquid | MACE-OMol | MACE-POLAR |
|---|---|---|
| water | +1.4 \| +1.4 | -5.2 \| -5.2 |
| methanol | +7.1 \| +7.0 | +1.4 \| +1.3 |
| acetonitrile | +3.5 \| +3.6 | +4.2 \| +4.3 |
| carbon_tetrachloride | -118.3 \| -118.8 | -254.3 \| -252.4 |

## Enthalpy of vaporisation from the liquid MD, kJ/mol: reported (float32) → corrected

| liquid | exp | UMA-S | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | 44.0 | 48.0 | 47.8 | 47.2 → **47.3** | 47.3 → **46.8** |
| methanol | 37.6 | 40.1 | 39.6 | 39.8 → **40.5** | 38.5 → **38.6** |
| acetonitrile | 33.2 | 37.8 | 36.7 | 29.5 → **29.8** | 32.2 → **32.6** |
| carbon_tetrachloride | 32.4 | 36.8 | 36.1 | 45.7 → **34.1** | 51.5 → **27.0** |
- Mean |error| vs experiment, reported: UMA-S 10.8%, OrbMol 9.0%, MACE-OMol 16.3%, MACE-POLAR 18.0%
- Mean |error| vs experiment, corrected: UMA-S 10.8%, OrbMol 9.0%, MACE-OMol 7.6%, MACE-POLAR 6.9%

## Box-scan cohesive energy at V_exp (static, OrbMol-built, mean of 2 packings), eV/molecule: deviation from the median of the other four

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | -0.001 → -0.003 | -0.006 → -0.008 | -0.001 → -0.004 | +0.008 → **+0.007** | +0.003 → **+0.008** |
| methanol | -0.009 → -0.005 | -0.005 → -0.002 | -0.001 → +0.003 | +0.006 → **-0.001** | +0.015 → **+0.015** |
| acetonitrile | -0.019 → -0.017 | -0.023 → -0.021 | -0.007 → -0.005 | +0.031 → **+0.027** | +0.026 → **+0.021** |
| carbon_tetrachloride | +0.054 → -0.007 | +0.063 → -0.001 | +0.064 → -0.000 | -0.118 → **+0.001** | -0.182 → **+0.067** |

## Does the static box scan still reproduce the MD differences? (16 pairs, per-liquid means removed)

- reported, both float32: Spearman +0.96, Pearson +0.95, slope 0.89, spread of the MD differences (sd) 38 meV/molecule, largest |difference| 93
  - within liquid: water +0.80, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00
- corrected, both float64-equivalent: Spearman +0.95, Pearson +0.94, slope 1.48, spread of the MD differences (sd) 26 meV/molecule, largest |difference| 67
  - within liquid: water +0.80, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00

## Static cohesive energy over the tabulated dHvap - RT (a single-model flag)

- water: UMA-S 1.25, eSEN 1.26, OrbMol 1.25, MACE-OMol 1.23, MACE-POLAR 1.23
- methanol: UMA-S 1.07, eSEN 1.06, OrbMol 1.06, MACE-OMol 1.06, MACE-POLAR 1.02
- acetonitrile: UMA-S 1.02, eSEN 1.03, OrbMol 1.00, MACE-OMol 0.92, MACE-POLAR 0.94
- carbon_tetrachloride: UMA-S 1.21, eSEN 1.19, OrbMol 1.19, MACE-OMol 1.19, MACE-POLAR 0.97