# Box-volume scan vs the liquid runs

MD reference: 16 (liquid, model) runs. Conventions: U_coh and P are seed averages; the monomer reference is each model's own FIRE minimum from the builder-relaxed geometry.

## Builder OrbMol, static configurations (full)

### A. Cohesive energy at V_exp, U_coh = E/N_mol - E_monomer(own minimum), eV/molecule; MD: dU = U_gas - U_liq/N

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | MD dU (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|
| water | -0.536 | -0.541 | -0.536 | -0.528 | -0.534 | 0.472, 0.470, 0.463, 0.465 |
| methanol | -0.391 | -0.388 | -0.385 | -0.380 | -0.372 | 0.390, 0.384, 0.387, 0.373 |
| acetonitrile | -0.325 | -0.329 | -0.317 | -0.290 | -0.296 | 0.366, 0.355, 0.280, 0.308 |
| carbon_tetrachloride | -0.375 | -0.369 | -0.369 | -0.490 | -0.554 | 0.356, 0.349, 0.448, 0.508 |

Deviation of each model from the median of the other four (eV/molecule), same quantity:

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | -0.001 | -0.006 | -0.001 | +0.008 | +0.003 |
| methanol | -0.009 | -0.005 | -0.001 | +0.006 | +0.015 |
| acetonitrile | -0.019 | -0.023 | -0.007 | +0.031 | +0.026 |
| carbon_tetrachloride | +0.054 | +0.063 | +0.064 | -0.118 | -0.182 |

- Over 16 (liquid, model) pairs: Spearman(-U_coh, dU_MD) raw +0.97; after removing per-liquid means +0.96, slope 0.89 (1 = same model differences as the MD).
- Offset -U_coh - dU_MD (static minimum vs 298 K liquid): mean +0.019 eV/molecule, range -0.041 to +0.069.
- Within-liquid rank agreement (n = 4 each): water +0.80, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00
- Pre-registered test 2 (ranking >= 0.7 after centering): PASS

Implied enthalpy of vaporisation, kJ/mol: -U_coh x 96.485 + RT (no thermal correction) | MD dHvap | experiment

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | MD (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) | exp |
|---|---|---|---|---|---|---|---|
| water | 54.2 | 54.6 | 54.2 | 53.4 | 54.0 | 48.0, 47.8, 47.2, 47.3 | 44.0 |
| methanol | 40.2 | 39.9 | 39.6 | 39.1 | 38.3 | 40.1, 39.6, 39.8, 38.5 | 37.6 |
| acetonitrile | 33.9 | 34.2 | 33.1 | 30.5 | 31.0 | 37.8, 36.7, 29.5, 32.2 | 33.2 |
| carbon_tetrachloride | 38.7 | 38.1 | 38.1 | 49.7 | 55.9 | 36.8, 36.1, 45.7, 51.5 | 32.4 |

- Error vs experiment over the 16 MD pairs: scan mean |err| 18.1% (MD 13.5%); scan minus MD, same pair: mean +4.4 points, sd 8.7.
- CCl4 gap (most-cohesive non-MACE minus least-cohesive MACE deviation): MACE -0.118/-0.182, rest +0.054..+0.064; MACE below the rest by >= 0.08: PASS
- water: largest |deviation| 0.008 eV/molecule (within the pre-registered 0.02)
- methanol: largest |deviation| 0.015 eV/molecule (within the pre-registered 0.02)

### B. Pressure at V_exp (bar): virial only, and with the atomic kinetic term N_at kT/V (the convention of liquid_committee.py)

| liquid | term | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|---|
| water | virial | -1846 | -2952 | -1768 | -1645 | -2324 |
| water | +N_at kT/V | +2268 | +1162 | +2346 | +2468 | +1790 |
| methanol | virial | -3164 | -3557 | -2950 | -3322 | -3105 |
| methanol | +N_at kT/V | +506 | +113 | +720 | +348 | +564 |
| acetonitrile | virial | -1293 | -1341 | -1316 | +140 | -900 |
| acetonitrile | +N_at kT/V | +1554 | +1505 | +1530 | +2986 | +1946 |
| carbon_tetrachloride | virial | -1646 | -1756 | -1765 | -1364 | -1308 |
| carbon_tetrachloride | +N_at kT/V | -362 | -472 | -481 | -81 | -24 |

- Sign of P(V_exp) (+N_at kT/V) vs sign of the NPT density error: 6/16 (liquid_committee.py with the models' own MD frames: 16/16). Spearman(P, rho_NPT - rho_exp) raw -0.21, after removing per-liquid means -0.66 (liquid_committee.py: -0.69).
- Within-liquid Spearman(P at V_exp, rho_NPT) (expected -1): water +0.40, methanol -0.20, acetonitrile -0.80, carbon_tetrachloride -0.80
- Post hoc, resolvable pairs only (|rho_NPT - liquid mean| > 0.015, n = 9: UMA-S/methan, MACE-OMol/methan, UMA-S/aceton, OrbMol/aceton, MACE-OMol/aceton, UMA-S/carbon, OrbMol/carbon, MACE-OMol/carbon, MACE-POLAR/carbon): deviation signs opposite in 8/9; Spearman -0.93.

### C. Zero-pressure volume: V0/V_exp from a cubic fit of P(V), and the implied density vs the NPT density


**Convention: virial** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.025 (f0 0.97) | 1.041 (f0 0.96) | 1.025 (f0 0.97) | 1.020 (f0 0.98) | 1.036 (f0 0.96) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.887 (f0 0.89) | 0.902 (f0 0.88) | 0.885 (f0 0.89) | 0.887 (f0 0.89) | 0.890 (f0 0.89) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.834 (f0 0.94) | 0.834 (f0 0.94) | 0.842 (f0 0.93) | 0.798 (f0 0.99) | 0.821 (f0 0.96) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.786 (f0 0.89) | 1.797 (f0 0.89) | 1.779 (f0 0.90) | 1.797 (f0 0.89) | 1.766 (f0 0.90) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 14/16; mean rho_pred - rho_NPT +0.025 g/cm3 (sd 0.077); Spearman after removing per-liquid means +0.44; within liquid: water -0.40, methanol +0.00, acetonitrile +0.80, carbon_tetrachloride +0.40
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction PASS

**Convention: +N_mol kT/V** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.006 (f0 0.99) | 1.022 (f0 0.98) | 1.005 (f0 0.99) | 1.002 (f0 0.99) | 1.015 (f0 0.98) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.872 (f0 0.91) | 0.887 (f0 0.89) | 0.870 (f0 0.91) | 0.873 (f0 0.91) | 0.874 (f0 0.91) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.822 (f0 0.96) | 0.822 (f0 0.96) | 0.828 (f0 0.95) | 0.784 (f0 1.00) | 0.809 (f0 0.97) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.772 (f0 0.90) | 1.783 (f0 0.89) | 1.765 (f0 0.90) | 1.779 (f0 0.90) | 1.752 (f0 0.91) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 15/16; mean rho_pred - rho_NPT +0.010 g/cm3 (sd 0.078); Spearman after removing per-liquid means +0.47; within liquid: water -0.40, methanol +0.00, acetonitrile +0.80, carbon_tetrachloride +0.40
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction PASS

**Convention: +N_at kT/V** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 0.967 (f0 1.03) | 0.982 (f0 1.01) | 0.964 (f0 1.03) | 0.966 (f0 1.03) | 0.971 (f0 1.03) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.771 (f0 1.03) | 0.789 (f0 1.00) | 0.772 (f0 1.02) | 0.779 (f0 1.02) | 0.767 (f0 1.03) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.749 (f0 1.05) | 0.752 (f0 1.05) | 0.743 (f0 1.06) | 0.695 (f0 1.13) | 0.737 (f0 1.07) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.708 (f0 0.93) | 1.720 (f0 0.93) | 1.702 (f0 0.94) | 1.692 (f0 0.94) | 1.682 (f0 0.95) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 6/16; mean rho_pred - rho_NPT -0.063 g/cm3 (sd 0.070); Spearman after removing per-liquid means +0.84; within liquid: water -0.20, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking PASS, direction FAIL

**Convention: +gamma_V T (approx. exp. thermal pressure)** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.002 (f0 1.00) | 1.018 (f0 0.98) | 1.000 (f0 1.00) | 0.998 (f0 1.00) | 1.010 (f0 0.99) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.810 (f0 0.98) | 0.828 (f0 0.96) | 0.808 (f0 0.98) | 0.815 (f0 0.97) | 0.808 (f0 0.98) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.682 (f0 1.15) | 0.692 (f0 1.14) | 0.651 (f0 1.21) | 0.635 (f0 1.24) | 0.675 (f0 1.16) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.297 (f0 1.23) | 1.298 (f0 1.23) | 1.293 (f0 1.23) | 1.278 (f0 1.25) | 1.286 (f0 1.24) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 10/16; mean rho_pred - rho_NPT -0.164 g/cm3 (sd 0.134); Spearman after removing per-liquid means +0.39; within liquid: water -0.40, methanol +0.20, acetonitrile +0.80, carbon_tetrachloride +0.80
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction FAIL

### D. Checks: energy-stress consistency, ratio (-dE/dV) / P_vir at V_exp and its median over |V/V_exp - 1| >= 0.05; F_rms = RMS force of the model on the builder's minimum at V_exp (eV/A)

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | 0.84 / 0.51; F_rms 0.095 | 0.86 / 0.51; F_rms 0.049 | 0.96 / 0.53; F_rms 0.028 | 1.04 / 0.54; F_rms 0.039 | 0.66 / 0.50; F_rms 0.036 |
| methanol | 0.92 / 0.51; F_rms 0.033 | 0.95 / 0.55; F_rms 0.028 | 1.03 / 0.50; F_rms 0.012 | 0.95 / 0.55; F_rms 0.026 | 0.96 / 0.50; F_rms 0.024 |
| acetonitrile | 1.43 / 0.37; F_rms 0.031 | 1.38 / 0.37; F_rms 0.030 | 1.33 / 0.43; F_rms 0.022 | nan / 0.38; F_rms 0.037 | 1.44 / 0.35; F_rms 0.031 |
| carbon_tetrachloride | 1.14 / 0.77; F_rms 0.038 | 1.19 / 0.75; F_rms 0.039 | 1.08 / 0.74; F_rms 0.006 | 1.37 / 0.74; F_rms 0.038 | 1.11 / 0.68; F_rms 0.039 |

(At V_exp, the best-converged structure, the ratio should be ~1. Away from it the strain-and-minimise path is softer than the virial for every model alike, the non-affine relaxation of a glassy box, so the far ratio is a property of the protocol, not of a model; an outlier model would show up as a different ratio. MACE energies on the CCl4 box are quantised at 0.5 eV (float32 of a -6.1e6 eV total), which adds noise to the far ratio only.)

## Builder OrbMol, thermal configurations (full)

### A. Cohesive energy at V_exp, U_coh = E/N_mol - E_monomer(own minimum), eV/molecule; MD: dU = U_gas - U_liq/N

(Thermal frames carry the liquid's thermal intramolecular energy while the monomer reference is a 0 K minimum, so these U_coh values sit above the MD dU by roughly the gas-phase thermal energy; only the model-to-model differences are comparable. The static set compares minimum with minimum and is self-consistent.)

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | MD dU (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|
| water | -0.445 | -0.448 | -0.444 | -0.436 | -0.441 | 0.472, 0.470, 0.463, 0.465 |
| methanol | -0.242 | -0.239 | -0.237 | -0.233 | -0.224 | 0.390, 0.384, 0.387, 0.373 |
| acetonitrile | -0.194 | -0.196 | -0.186 | -0.157 | -0.163 | 0.366, 0.355, 0.280, 0.308 |
| carbon_tetrachloride | -0.222 | -0.211 | -0.212 | -0.334 | -0.397 | 0.356, 0.349, 0.448, 0.508 |

Deviation of each model from the median of the other four (eV/molecule), same quantity:

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | -0.002 | -0.006 | -0.002 | +0.009 | +0.004 |
| methanol | -0.007 | -0.004 | -0.001 | +0.005 | +0.014 |
| acetonitrile | -0.020 | -0.022 | -0.007 | +0.033 | +0.027 |
| carbon_tetrachloride | +0.050 | +0.067 | +0.066 | -0.117 | -0.181 |

- Over 16 (liquid, model) pairs: Spearman(-U_coh, dU_MD) raw +0.95; after removing per-liquid means +0.98, slope 0.90 (1 = same model differences as the MD).
- Offset -U_coh - dU_MD (static minimum vs 298 K liquid): mean -0.113 eV/molecule, range -0.171 to -0.023.
- Within-liquid rank agreement (n = 4 each): water +1.00, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00
- Pre-registered test 2 (ranking >= 0.7 after centering): PASS

Implied enthalpy of vaporisation, kJ/mol: -U_coh x 96.485 + RT (no thermal correction) | MD dHvap | experiment

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | MD (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) | exp |
|---|---|---|---|---|---|---|---|
| water | 45.4 | 45.7 | 45.4 | 44.5 | 45.0 | 48.0, 47.8, 47.2, 47.3 | 44.0 |
| methanol | 25.8 | 25.5 | 25.4 | 24.9 | 24.1 | 40.1, 39.6, 39.8, 38.5 | 37.6 |
| acetonitrile | 21.2 | 21.4 | 20.4 | 17.7 | 18.2 | 37.8, 36.7, 29.5, 32.2 | 33.2 |
| carbon_tetrachloride | 23.9 | 22.8 | 22.9 | 34.7 | 40.8 | 36.8, 36.1, 45.7, 51.5 | 32.4 |

- Error vs experiment over the 16 MD pairs: scan mean |err| 24.9% (MD 13.5%); scan minus MD, same pair: mean -31.3 points, sd 15.4.
- CCl4 gap (most-cohesive non-MACE minus least-cohesive MACE deviation): MACE -0.117/-0.181, rest +0.050..+0.067; MACE below the rest by >= 0.08: PASS
- water: largest |deviation| 0.009 eV/molecule (within the pre-registered 0.02)
- methanol: largest |deviation| 0.014 eV/molecule (within the pre-registered 0.02)

### B. Pressure at V_exp (bar): virial only, and with the atomic kinetic term N_at kT/V (the convention of liquid_committee.py)

| liquid | term | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|---|
| water | virial | -4958 ±753 | -6070 ±757 | -4761 ±759 | -4881 ±759 | -5409 ±764 |
| water | +N_at kT/V | -845 ±753 | -1957 ±757 | -648 ±759 | -767 ±759 | -1296 ±764 |
| methanol | virial | -4519 ±397 | -4991 ±398 | -4371 ±399 | -4791 ±398 | -4589 ±398 |
| methanol | +N_at kT/V | -849 ±397 | -1321 ±398 | -701 ±399 | -1121 ±398 | -919 ±398 |
| acetonitrile | virial | -2449 ±258 | -2568 ±256 | -2519 ±258 | -1220 ±256 | -2069 ±255 |
| acetonitrile | +N_at kT/V | +397 ±258 | +279 ±256 | +327 ±258 | +1626 ±256 | +777 ±255 |
| carbon_tetrachloride | virial | -1054 ±272 | -1188 ±271 | -1301 ±271 | -745 ±267 | -814 ±268 |
| carbon_tetrachloride | +N_at kT/V | +230 ±272 | +96 ±271 | -17 ±271 | +539 ±267 | +470 ±268 |

- Sign of P(V_exp) (+N_at kT/V) vs sign of the NPT density error: 11/16 (liquid_committee.py with the models' own MD frames: 16/16). Spearman(P, rho_NPT - rho_exp) raw -0.58, after removing per-liquid means -0.69 (liquid_committee.py: -0.69).
- Within-liquid Spearman(P at V_exp, rho_NPT) (expected -1): water +0.20, methanol -0.40, acetonitrile -0.80, carbon_tetrachloride -0.60
- Post hoc, resolvable pairs only (|rho_NPT - liquid mean| > 0.015, n = 9: UMA-S/methan, MACE-OMol/methan, UMA-S/aceton, OrbMol/aceton, MACE-OMol/aceton, UMA-S/carbon, OrbMol/carbon, MACE-OMol/carbon, MACE-POLAR/carbon): deviation signs opposite in 9/9; Spearman -0.92.

### C. Zero-pressure volume: V0/V_exp from a cubic fit of P(V), and the implied density vs the NPT density


**Convention: virial** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.179 (f0 0.85) | 1.217 (f0 0.82) | 1.182 (f0 0.84) | 1.160 (f0 0.86) | 1.252* (f0 0.80) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.978 (f0 0.81) | 0.997* (f0 0.79) | 1.001* (f0 0.79) | 0.978 (f0 0.81) | 0.989* (f0 0.80) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.977 (f0 0.80) | 0.981 (f0 0.80) | 1.078* (f0 0.73) | 0.844 (f0 0.93) | 0.915 (f0 0.86) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.714 (f0 0.93) | 1.729 (f0 0.92) | 1.701 (f0 0.94) | 1.714 (f0 0.93) | 1.700 (f0 0.94) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 14/16; mean rho_pred - rho_NPT +0.106 g/cm3 (sd 0.059); Spearman after removing per-liquid means +0.46; within liquid: water -0.80, methanol +0.40, acetonitrile +0.80, carbon_tetrachloride +0.40
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction PASS

**Convention: +N_mol kT/V** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.143 (f0 0.87) | 1.182 (f0 0.84) | 1.144 (f0 0.87) | 1.127 (f0 0.88) | 1.209 (f0 0.82) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.965 (f0 0.82) | 0.984 (f0 0.80) | 0.984 (f0 0.80) | 0.965 (f0 0.82) | 0.975 (f0 0.81) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.908 (f0 0.87) | 0.912 (f0 0.86) | 0.999* (f0 0.79) | 0.821 (f0 0.96) | 0.869 (f0 0.90) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.696 (f0 0.94) | 1.711 (f0 0.93) | 1.683 (f0 0.95) | 1.689 (f0 0.94) | 1.681 (f0 0.95) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 14/16; mean rho_pred - rho_NPT +0.074 g/cm3 (sd 0.052); Spearman after removing per-liquid means +0.48; within liquid: water -0.80, methanol +0.40, acetonitrile +0.80, carbon_tetrachloride +0.80
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction PASS

**Convention: +N_at kT/V** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.056 (f0 0.94) | 1.102 (f0 0.91) | 1.054 (f0 0.95) | 1.046 (f0 0.95) | 1.108 (f0 0.90) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.884 (f0 0.90) | 0.906 (f0 0.87) | 0.874 (f0 0.90) | 0.890 (f0 0.89) | 0.893 (f0 0.89) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.772 (f0 1.02) | 0.777 (f0 1.01) | 0.782 (f0 1.01) | 0.723 (f0 1.09) | 0.756 (f0 1.04) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.610 (f0 0.99) | 1.626 (f0 0.98) | 1.597 (f0 1.00) | 1.554 (f0 1.03) | 1.582 (f0 1.01) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 12/16; mean rho_pred - rho_NPT -0.031 g/cm3 (sd 0.052); Spearman after removing per-liquid means +0.59; within liquid: water -0.40, methanol +0.00, acetonitrile +0.80, carbon_tetrachloride +0.80
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction FAIL

## Builder MACE-OMol, static configurations (full)

### A. Cohesive energy at V_exp, U_coh = E/N_mol - E_monomer(own minimum), eV/molecule; MD: dU = U_gas - U_liq/N

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | MD dU (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|
| water | -0.539 | -0.542 | -0.536 | -0.528 | -0.533 | 0.472, 0.470, 0.463, 0.465 |
| methanol | -0.394 | -0.390 | -0.388 | -0.384 | -0.375 | 0.390, 0.384, 0.387, 0.373 |
| acetonitrile | -0.342 | -0.346 | -0.333 | -0.308 | -0.312 | 0.366, 0.355, 0.280, 0.308 |
| carbon_tetrachloride | -0.379 | -0.371 | -0.373 | -0.496 | -0.556 | 0.356, 0.349, 0.448, 0.508 |

Deviation of each model from the median of the other four (eV/molecule), same quantity:

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | -0.005 | -0.007 | -0.000 | +0.009 | +0.005 |
| methanol | -0.008 | -0.005 | -0.001 | +0.006 | +0.015 |
| acetonitrile | -0.020 | -0.024 | -0.006 | +0.030 | +0.026 |
| carbon_tetrachloride | +0.055 | +0.067 | +0.065 | -0.120 | -0.180 |

- Over 16 (liquid, model) pairs: Spearman(-U_coh, dU_MD) raw +0.98; after removing per-liquid means +0.98, slope 0.90 (1 = same model differences as the MD).
- Offset -U_coh - dU_MD (static minimum vs 298 K liquid): mean +0.025 eV/molecule, range -0.023 to +0.069.
- Within-liquid rank agreement (n = 4 each): water +1.00, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00
- Pre-registered test 2 (ranking >= 0.7 after centering): PASS

Implied enthalpy of vaporisation, kJ/mol: -U_coh x 96.485 + RT (no thermal correction) | MD dHvap | experiment

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | MD (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) | exp |
|---|---|---|---|---|---|---|---|
| water | 54.5 | 54.7 | 54.2 | 53.5 | 53.9 | 48.0, 47.8, 47.2, 47.3 | 44.0 |
| methanol | 40.5 | 40.1 | 39.9 | 39.5 | 38.6 | 40.1, 39.6, 39.8, 38.5 | 37.6 |
| acetonitrile | 35.5 | 35.8 | 34.6 | 32.2 | 32.5 | 37.8, 36.7, 29.5, 32.2 | 33.2 |
| carbon_tetrachloride | 39.1 | 38.3 | 38.4 | 50.3 | 56.1 | 36.8, 36.1, 45.7, 51.5 | 32.4 |

- Error vs experiment over the 16 MD pairs: scan mean |err| 18.6% (MD 13.5%); scan minus MD, same pair: mean +6.2 points, sd 7.6.
- CCl4 gap (most-cohesive non-MACE minus least-cohesive MACE deviation): MACE -0.120/-0.180, rest +0.055..+0.067; MACE below the rest by >= 0.08: PASS
- water: largest |deviation| 0.009 eV/molecule (within the pre-registered 0.02)
- methanol: largest |deviation| 0.015 eV/molecule (within the pre-registered 0.02)

### B. Pressure at V_exp (bar): virial only, and with the atomic kinetic term N_at kT/V (the convention of liquid_committee.py)

| liquid | term | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|---|
| water | virial | -3075 | -3949 | -2805 | -2693 | -3397 |
| water | +N_at kT/V | +1039 | +165 | +1309 | +1421 | +717 |
| methanol | virial | -2609 | -2970 | -2382 | -2789 | -2543 |
| methanol | +N_at kT/V | +1061 | +700 | +1288 | +881 | +1127 |
| acetonitrile | virial | -1336 | -1371 | -1333 | -7 | -924 |
| acetonitrile | +N_at kT/V | +1511 | +1475 | +1513 | +2840 | +1922 |
| carbon_tetrachloride | virial | -2386 | -2485 | -2416 | -2073 | -2060 |
| carbon_tetrachloride | +N_at kT/V | -1102 | -1201 | -1132 | -789 | -776 |

- Sign of P(V_exp) (+N_at kT/V) vs sign of the NPT density error: 6/16 (liquid_committee.py with the models' own MD frames: 16/16). Spearman(P, rho_NPT - rho_exp) raw -0.50, after removing per-liquid means -0.65 (liquid_committee.py: -0.69).
- Within-liquid Spearman(P at V_exp, rho_NPT) (expected -1): water +0.40, methanol -0.20, acetonitrile -1.00, carbon_tetrachloride -0.80
- Post hoc, resolvable pairs only (|rho_NPT - liquid mean| > 0.015, n = 9: UMA-S/methan, MACE-OMol/methan, UMA-S/aceton, OrbMol/aceton, MACE-OMol/aceton, UMA-S/carbon, OrbMol/carbon, MACE-OMol/carbon, MACE-POLAR/carbon): deviation signs opposite in 8/9; Spearman -0.93.

### C. Zero-pressure volume: V0/V_exp from a cubic fit of P(V), and the implied density vs the NPT density


**Convention: virial** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.052 (f0 0.95) | 1.066 (f0 0.94) | 1.050 (f0 0.95) | 1.041 (f0 0.96) | 1.065 (f0 0.94) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.908 (f0 0.87) | 0.925 (f0 0.86) | 0.906 (f0 0.87) | 0.908 (f0 0.87) | 0.911 (f0 0.87) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.841 (f0 0.93) | 0.840 (f0 0.94) | 0.848 (f0 0.93) | 0.807 (f0 0.97) | 0.828 (f0 0.95) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.762 (f0 0.90) | 1.770 (f0 0.90) | 1.755 (f0 0.91) | 1.771 (f0 0.90) | 1.746 (f0 0.91) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 14/16; mean rho_pred - rho_NPT +0.033 g/cm3 (sd 0.064); Spearman after removing per-liquid means +0.44; within liquid: water -0.40, methanol +0.00, acetonitrile +0.80, carbon_tetrachloride +0.40
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction PASS

**Convention: +N_mol kT/V** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.032 (f0 0.97) | 1.046 (f0 0.95) | 1.028 (f0 0.97) | 1.022 (f0 0.98) | 1.043 (f0 0.96) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.891 (f0 0.89) | 0.908 (f0 0.87) | 0.888 (f0 0.89) | 0.892 (f0 0.89) | 0.894 (f0 0.88) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.829 (f0 0.95) | 0.828 (f0 0.95) | 0.835 (f0 0.94) | 0.794 (f0 0.99) | 0.815 (f0 0.96) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.750 (f0 0.91) | 1.758 (f0 0.91) | 1.743 (f0 0.91) | 1.757 (f0 0.91) | 1.734 (f0 0.92) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 14/16; mean rho_pred - rho_NPT +0.017 g/cm3 (sd 0.066); Spearman after removing per-liquid means +0.47; within liquid: water -0.40, methanol +0.00, acetonitrile +0.80, carbon_tetrachloride +0.40
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction PASS

**Convention: +N_at kT/V** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 0.989 (f0 1.01) | 1.003 (f0 0.99) | 0.983 (f0 1.01) | 0.983 (f0 1.01) | 0.994 (f0 1.00) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.759 (f0 1.04) | 0.787 (f0 1.00) | 0.762 (f0 1.04) | 0.776 (f0 1.02) | 0.746 (f0 1.06) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.752 (f0 1.05) | 0.754 (f0 1.04) | 0.744 (f0 1.06) | 0.697 (f0 1.13) | 0.737 (f0 1.07) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.700 (f0 0.94) | 1.707 (f0 0.93) | 1.693 (f0 0.94) | 1.692 (f0 0.94) | 1.681 (f0 0.95) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 6/16; mean rho_pred - rho_NPT -0.062 g/cm3 (sd 0.067); Spearman after removing per-liquid means +0.72; within liquid: water -0.40, methanol +0.80, acetonitrile +1.00, carbon_tetrachloride +1.00
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking PASS, direction FAIL

**Convention: +gamma_V T (approx. exp. thermal pressure)** ('*' = crossing outside the sampled volumes, extrapolated)

| liquid | rho_exp | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR | NPT (UMA-S, OrbMol, MACE-OMol, MACE-POLAR) |
|---|---|---|---|---|---|---|---|
| water | 0.997 | 1.028 (f0 0.97) | 1.042 (f0 0.96) | 1.024 (f0 0.97) | 1.018 (f0 0.98) | 1.038 (f0 0.96) | 1.102, 1.092, 1.093, 1.083 |
| methanol | 0.791 | 0.820 (f0 0.97) | 0.842 (f0 0.94) | 0.815 (f0 0.97) | 0.827 (f0 0.96) | 0.818 (f0 0.97) | 0.855, 0.875, 0.893, 0.875 |
| acetonitrile | 0.786 | 0.676 (f0 1.16) | 0.687 (f0 1.14) | 0.651 (f0 1.21) | 0.642 (f0 1.22) | 0.671 (f0 1.17) | 0.860, 0.860, 0.639, 0.770 |
| carbon_tetrachloride | 1.594 | 1.292 (f0 1.23) | 1.293 (f0 1.23) | 1.286 (f0 1.24) | 1.254* (f0 1.27) | 1.271* (f0 1.25) | 1.710, 1.701, 1.637, 1.629 |

- Direction of the density error right in 10/16; mean rho_pred - rho_NPT -0.159 g/cm3 (sd 0.145); Spearman after removing per-liquid means +0.47; within liquid: water -0.40, methanol +0.20, acetonitrile +0.80, carbon_tetrachloride +0.80
- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking FAIL, direction FAIL

### D. Checks: energy-stress consistency, ratio (-dE/dV) / P_vir at V_exp and its median over |V/V_exp - 1| >= 0.05; F_rms = RMS force of the model on the builder's minimum at V_exp (eV/A)

| liquid | UMA-S | eSEN | OrbMol | MACE-OMol | MACE-POLAR |
|---|---|---|---|---|---|
| water | 1.06 / 0.61; F_rms 0.037 | 1.01 / 0.60; F_rms 0.020 | 1.11 / 0.58; F_rms 0.019 | 1.18 / 0.62; F_rms 0.012 | 0.86 / 0.56; F_rms 0.024 |
| methanol | 1.14 / 0.53; F_rms 0.021 | 1.15 / 0.58; F_rms 0.015 | 1.29 / 0.53; F_rms 0.027 | 1.20 / 0.57; F_rms 0.011 | 1.23 / 0.50; F_rms 0.018 |
| acetonitrile | 1.99 / 0.51; F_rms 0.031 | 1.89 / 0.52; F_rms 0.030 | 1.90 / 0.51; F_rms 0.034 | nan / 0.47; F_rms 0.020 | 2.19 / 0.44; F_rms 0.035 |
| carbon_tetrachloride | 1.22 / 0.77; F_rms 0.013 | 1.17 / 0.71; F_rms 0.014 | 1.01 / 0.79; F_rms 0.035 | 1.21 / 0.80; F_rms 0.005 | 1.01 / 0.70; F_rms 0.013 |

(At V_exp, the best-converged structure, the ratio should be ~1. Away from it the strain-and-minimise path is softer than the virial for every model alike, the non-affine relaxation of a glassy box, so the far ratio is a property of the protocol, not of a model; an outlier model would show up as a different ratio. MACE energies on the CCl4 box are quantised at 0.5 eV (float32 of a -6.1e6 eV total), which adds noise to the far ratio only.)

## Builder independence (OrbMol vs MACE-OMol boxes, static)

- U_coh deviation from the committee: Spearman +0.99 over 20 pairs; max |difference| 0.003 eV/molecule.
- P at V_exp: Spearman +0.81; max |difference| 1229 bar.
  - water: rank agreement U_coh +0.90, P +1.00
  - methanol: rank agreement U_coh +1.00, P +1.00
  - acetonitrile: rank agreement U_coh +1.00, P +0.90
  - carbon_tetrachloride: rank agreement U_coh +0.90, P +0.90
- Pre-registered test 3 (rankings unchanged): see the per-liquid rank agreements above (1.00 = identical order).