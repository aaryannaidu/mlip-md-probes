# Reference-free EOS metrics of the box-volume scans (static sets)

Standard curve: third-order Birch-Murnaghan fitted over 0.70-1.15 V_exp to E(V) and to the virial P(V). Smoothness = RMS residual from the fit (E in meV/molecule, P in bar) and the roughness of P (RMS second difference / range). Holes = pressure dropping on compression (bar) or energy dropping beyond its minimum (meV/molecule). Energy-stress consistency = -dE/dV of the fitted E(V) at V_exp over the virial pressure there (1 = consistent). Physical ranges from tabulated scalars: B0 of the P fit against the experimental isothermal bulk modulus at 298 K (a 0 K minimised structure is expected 1.5-3x stiffer), B' (4-12 for condensed matter), cohesive energy against dHvap_exp - RT. Thermal window: +-3 sigma_V/V from the experimental compressibility at 298 K, 1 atm.

## Builder OrbMol: per liquid, seed-averaged


### water: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.053 (3 sigma); experimental B_T 2.18 GPa, dHvap - RT 41.5 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 0.5 | 408 | 0.033 | 0 @ 0.95 | 0 | 1.03 | 7.44 [3.4x] | 3.0 | 0.977 | +2.9 | 51.9 [1.25] | 7 / 601 |
| eSEN | 0.6 | 420 | 0.032 | 0 @ 0.95 | 0 | 0.94 | 7.57 [3.5x] | 3.1 | 0.963 | +3.9 | 52.5 [1.26] | 6 / 359 |
| OrbMol | 0.6 | 345 | 0.029 | 0 @ 0.95 | 0 | 1.24 | 7.12 [3.3x] | 3.1 | 0.977 | +3.8 | 52.0 [1.25] | 5 / 437 |
| MACE-OMol | 0.5 | 432 | 0.030 | 0 @ 0.95 | 0 | 1.24 | 7.97 [3.7x] | 2.9 | 0.983 | +3.2 | 51.1 [1.23] | 5 / 459 |
| MACE-POLAR | 0.6 | 398 | 0.035 | 0 @ 0.95 | 0 | 0.75 | 6.75 [3.1x] | 3.0 | 0.966 | +2.2 | 51.7 [1.24] | 4 / 469 |

### methanol: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.083 (3 sigma); experimental B_T 0.79 GPa, dHvap - RT 35.1 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 1.5 | 586 | 0.074 | 0 @ 0.90 | 0 | 0.94 | 3.65 [4.6x] | 5.5 | 0.897 | +9.6 | 39.8 [1.13] | 15 / 410 |
| eSEN | 1.5 | 583 | 0.078 | 99 @ 0.90 | 0 | 0.96 | 3.76 [4.8x] | 5.6 | 0.880 | +10.5 | 40.2 [1.14] | 15 / 470 |
| OrbMol | 1.4 | 159 | 0.044 | 0 @ 0.95 | 0 | 1.03 | 3.53 [4.5x] | 5.1 | 0.897 | +10.3 | 39.4 [1.12] | 16 / 432 |
| MACE-OMol | 1.5 | 596 | 0.072 | 0 @ 0.90 | 0 | 0.97 | 3.78 [4.8x] | 5.5 | 0.896 | +10.2 | 39.0 [1.11] | 15 / 326 |
| MACE-POLAR | 1.5 | 583 | 0.077 | 62 @ 0.90 | 0 | 0.95 | 3.51 [4.4x] | 5.5 | 0.894 | +10.3 | 38.1 [1.08] | 15 / 421 |

### acetonitrile: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.068 (3 sigma); experimental B_T 0.93 GPa, dHvap - RT 30.7 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 1.7 | 551 | 0.057 | 0 @ 0.90 | 0 | 1.91 | 3.27 [3.5x] | 4.8 | 0.949 | +13.6 | 33.7 [1.10] | 27 / 511 |
| eSEN | 1.7 | 541 | 0.055 | 0 @ 0.90 | 0 | 1.80 | 3.31 [3.6x] | 4.6 | 0.948 | +13.5 | 34.0 [1.11] | 26 / 505 |
| OrbMol | 1.8 | 231 | 0.046 | 0 @ 0.95 | 0 | 1.79 | 3.08 [3.3x] | 5.1 | 0.941 | +12.6 | 32.9 [1.07] | 25 / 504 |
| MACE-OMol | 1.7 | 551 | 0.055 | 0 @ 0.90 | 0 | 1.69 | 2.93 [3.1x] | 5.2 | 0.995 | +9.1 | 28.5 [0.93] | 26 / 654 |
| MACE-POLAR | 1.6 | 550 | 0.054 | 0 @ 0.90 | 0 | 1.96 | 3.12 [3.4x] | 4.1 | 0.963 | +13.1 | 30.0 [0.98] | 24 / 505 |

### carbon_tetrachloride: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.045 (3 sigma); experimental B_T 0.95 GPa, dHvap - RT 29.9 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 6.5 | 879 | 0.090 | 0 @ 0.90 | 0 | 1.83 | 3.28 [3.5x] | 7.8 | 0.897 | +8.4 | 40.6 [1.36] | 0 / 340 |
| eSEN | 6.0 | 884 | 0.092 | 0 @ 0.90 | 0 | 1.78 | 3.33 [3.5x] | 7.8 | 0.890 | +8.3 | 40.3 [1.35] | 4 / 331 |
| OrbMol | 6.5 | 999 | 0.099 | 0 @ 0.85 | 0 | 1.60 | 3.30 [3.5x] | 8.1 | 0.900 | +8.0 | 39.4 [1.32] | 1 / 295 |
| MACE-OMol | 5.8 | 829 | 0.097 | 0 @ 0.85 | 0 | 1.94 | 2.61 [2.7x] | 7.2 | 0.889 | +9.0 | 51.4 [1.72] | 4 / 277 |
| MACE-POLAR | 6.5 | 894 | 0.090 | 0 @ 0.90 | 0 | 1.94 | 3.04 [3.2x] | 7.9 | 0.908 | +8.4 | 56.5 [1.89] | 4 / 353 |

## Builder MACE-OMol: per liquid, seed-averaged


### water: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.053 (3 sigma); experimental B_T 2.18 GPa, dHvap - RT 41.5 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 0.6 | 250 | 0.037 | 0 @ 0.95 | 0 | 1.11 | 7.24 [3.3x] | 3.8 | 0.953 | +4.2 | 52.5 [1.26] | nan / nan |
| eSEN | 0.6 | 199 | 0.037 | 0 @ 0.95 | 0 | 1.04 | 7.41 [3.4x] | 3.9 | 0.941 | +4.6 | 52.8 [1.27] | nan / nan |
| OrbMol | 0.7 | 546 | 0.044 | 0 @ 0.90 | 0 | 1.25 | 6.89 [3.2x] | 3.9 | 0.955 | +4.7 | 52.2 [1.26] | nan / nan |
| MACE-OMol | 0.7 | 230 | 0.033 | 0 @ 0.95 | 0 | 1.24 | 7.62 [3.5x] | 3.6 | 0.963 | +4.4 | 51.4 [1.24] | nan / nan |
| MACE-POLAR | 0.6 | 247 | 0.039 | 0 @ 0.95 | 0 | 0.90 | 6.59 [3.0x] | 3.9 | 0.941 | +3.4 | 51.9 [1.25] | nan / nan |

### methanol: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.083 (3 sigma); experimental B_T 0.79 GPa, dHvap - RT 35.1 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 1.5 | 370 | 0.070 | 0 @ 0.90 | 0 | 1.49 | 3.51 [4.4x] | 6.4 | 0.873 | +9.9 | 41.9 [1.19] | nan / nan |
| eSEN | 1.5 | 386 | 0.074 | 0 @ 0.90 | 0 | 1.45 | 3.69 [4.7x] | 6.4 | 0.855 | +9.5 | 42.4 [1.21] | nan / nan |
| OrbMol | 1.5 | 703 | 0.106 | 0 @ 0.95 | 0 | 1.66 | 3.35 [4.2x] | 6.0 | 0.873 | +10.3 | 41.5 [1.18] | nan / nan |
| MACE-OMol | 1.4 | 358 | 0.069 | 0 @ 0.95 | 0 | 1.51 | 3.66 [4.6x] | 6.3 | 0.872 | +10.1 | 41.2 [1.17] | nan / nan |
| MACE-POLAR | 1.5 | 378 | 0.072 | 0 @ 0.90 | 0 | 1.53 | 3.39 [4.3x] | 6.4 | 0.869 | +10.1 | 40.3 [1.15] | nan / nan |

### acetonitrile: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.068 (3 sigma); experimental B_T 0.93 GPa, dHvap - RT 30.7 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 1.6 | 247 | 0.060 | 0 @ 0.95 | 0 | 2.07 | 3.25 [3.5x] | 5.6 | 0.942 | +11.8 | 35.4 [1.15] | nan / nan |
| eSEN | 1.5 | 235 | 0.058 | 0 @ 0.95 | 0 | 1.98 | 3.29 [3.5x] | 5.4 | 0.942 | +11.7 | 35.6 [1.16] | nan / nan |
| OrbMol | 1.5 | 410 | 0.057 | 0 @ 0.95 | 0 | 1.98 | 3.07 [3.3x] | 6.1 | 0.934 | +10.7 | 34.3 [1.12] | nan / nan |
| MACE-OMol | 1.6 | 314 | 0.061 | 0 @ 0.95 | 0 | nan | 2.85 [3.1x] | 6.1 | 0.985 | +8.6 | 30.4 [0.99] | nan / nan |
| MACE-POLAR | 1.5 | 253 | 0.058 | 0 @ 0.95 | 0 | 2.23 | 3.03 [3.3x] | 5.0 | 0.956 | +11.2 | 31.6 [1.03] | nan / nan |

### carbon_tetrachloride: thermal window at 298 K, 1 atm: V/V_exp = 1 +- 0.045 (3 sigma); experimental B_T 0.95 GPa, dHvap - RT 29.9 kJ/mol

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 2.5 | 183 | 0.066 | 0 @ 0.95 | 0 | 1.16 | 3.66 [3.8x] | 6.8 | 0.912 | +5.2 | 39.1 [1.31] | nan / nan |
| eSEN | 2.2 | 186 | 0.067 | 0 @ 0.95 | 0 | 1.16 | 3.66 [3.9x] | 6.8 | 0.907 | +5.3 | 38.5 [1.29] | nan / nan |
| OrbMol | 1.7 | 290 | 0.072 | 0 @ 0.95 | 0 | 1.06 | 3.65 [3.8x] | 7.0 | 0.916 | +4.4 | 38.0 [1.27] | nan / nan |
| MACE-OMol | 1.7 | 163 | 0.066 | 0 @ 0.95 | 0 | 1.20 | 2.98 [3.1x] | 6.3 | 0.906 | +5.8 | 50.2 [1.68] | nan / nan |
| MACE-POLAR | 2.0 | 194 | 0.066 | 0 @ 0.95 | 0 | 1.07 | 3.46 [3.6x] | 6.8 | 0.922 | +4.6 | 55.4 [1.85] | nan / nan |

## Per-model EOS card (median over liquids, seeds and builders unless stated)

| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | largest P-hole (bar) | largest E-hole (meV/mol) | -dE/dV ÷ P_vir (median) | B0(P)/B_exp range | B' range | V0(P)/V_exp range | E_coh ÷ (dHvap-RT) range | committee dev U_coh max (meV) | committee dev P max (bar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UMA-S | 1.6 | 468 | 0.064 | 0 | 0 | 1.39 | 3.2-4.8 | 2.9-8.1 | 0.87-0.98 | 1.06-1.37 | +57 | +274 |
| eSEN | 1.6 | 501 | 0.063 | 99 | 0 | 1.31 | 3.2-5.0 | 3.0-8.1 | 0.85-0.97 | 1.07-1.36 | +67 | -1225 |
| OrbMol | 1.6 | 345 | 0.048 | 0 | 0 | 1.56 | 3.1-4.6 | 3.0-8.4 | 0.87-0.98 | 1.04-1.33 | +65 | +431 |
| MACE-OMol | 1.6 | 519 | 0.064 | 0 | 0 | 1.24 | 2.5-4.9 | 2.8-7.6 | 0.87-1.00 | 0.89-1.73 | -120 | +1517 |
| MACE-POLAR | 1.5 | 456 | 0.063 | 62 | 0 | 1.30 | 2.9-4.6 | 2.9-8.3 | 0.87-0.97 | 0.94-1.90 | -183 | -542 |

Reading: identical rows mean the EOS shape, smoothness and stiffness carry no model-specific information (as the bond scans did); the committee columns are where the models differ. A P-hole inside the thermal window would be a reachable condensed-phase defect; holes outside it matter only under external pressure.