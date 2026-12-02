# 485 BSCT-SPICE scans: six models against DFT and against each other

Models: UMA-S, eSEN, OrbMol, MACE-OMol, MACE-POLAR, MACE-OFF23-L; 485 scans. MACE models in float64.

## A. BSCT's FSD (mean over scans, Å⁻¹) and force MAE (eV/Å)

| model | FSD full | compress | stretch | force MAE, all points | within 5 eV | within 1 eV | energy MAE within 1 eV (meV) |
|---|---|---|---|---|---|---|---|
| UMA-S | 15.0 | 12.9 | 9.7 | 0.394 | 0.0681 | 0.0366 | 4.7 |
| eSEN | 26.5 | 26.5 | 7.1 | 0.509 | 0.0643 | 0.0362 | 4.5 |
| OrbMol | 24.9 | 24.8 | 9.2 | 0.480 | 0.0703 | 0.0374 | 4.9 |
| MACE-OMol | 112.5 | 112.5 | 6.6 | 0.717 | 0.0656 | 0.0371 | 5.1 |
| MACE-POLAR | 206.0 | 206.0 | 6.7 | 128453.613 | 0.0656 | 0.0371 | 4.5 |
| MACE-OFF23-L | 71.1 | 71.1 | 13.4 | 0.989 | 0.1683 | 0.0315 | 25.9 |

Published by BSCT for 'MACE Large (4.7M), trained on SPICE': 62.1 / 62.1 / 12.3.

- Core-model order by full FSD (best first): UMA-S, OrbMol, eSEN, MACE-OMol, MACE-POLAR; by force MAE within 1 eV: eSEN, UMA-S, MACE-OMol, MACE-POLAR, OrbMol; within 5 eV: eSEN, MACE-OMol, MACE-POLAR, UMA-S, OrbMol.
- Spearman over the 5 core models, FSD full vs force MAE within 1 eV: +0.20; vs within 5 eV: -0.50; stretch FSD vs within 1 eV: -0.10.
- Per scan, within a model: Spearman(FSD full, force MAE within 1 eV) UMA-S +0.18, eSEN -0.12, OrbMol +0.10, MACE-OMol -0.13, MACE-POLAR -0.12.

## C. Committee deviation vs true force error, per (scan, model), core models, points within 1 eV of the DFT minimum

- Spearman(committee deviation, true force MAE) over 2425 pairs: +0.09; per model: UMA-S +0.05, eSEN +0.01, OrbMol +0.21, MACE-OMol +0.06, MACE-POLAR +0.07.
- Flag = deviation above its 80th percentile (8 meV/Å); bad = true error above its 80th percentile (40 meV/Å): precision 0.32, recall 0.32 (chance 0.20).
- Flag = deviation above its 90th percentile (11 meV/Å); bad = true error above its 90th percentile (44 meV/Å): precision 0.32, recall 0.32 (chance 0.10).
- Mean committee deviation per model (meV/Å): UMA-S 6, eSEN 6, OrbMol 8, MACE-OMol 6, MACE-POLAR 7; mean true error: UMA-S 37, eSEN 36, OrbMol 37, MACE-OMol 37, MACE-POLAR 37.

## D. Reachable defects (drop > 0.1 eV behind a barrier below kT ln 1e5), number of scans out of 485

| model | 2,000 K (2.0 eV) compress / stretch | 3,000 K (3.0 eV) | 5,000 K (5.0 eV) | any drop > 0.1 eV, any barrier | deepest reachable at 5,000 K |
|---|---|---|---|---|---|
| DFT | 0 / 0 | 0 / 0 | 0 / 0 | 0 | none |
| UMA-S | 0 / 8 | 0 / 19 | 0 / 61 | 71 | 1.68 eV (N-O|19086 stretch, barrier 3.93 eV) |
| eSEN | 0 / 8 | 0 / 18 | 0 / 52 | 60 | 0.84 eV (C-P|41478 stretch, barrier 3.32 eV) |
| OrbMol | 0 / 7 | 0 / 19 | 0 / 54 | 65 | 1.00 eV (N-P|19543 stretch, barrier 3.95 eV) |
| MACE-OMol | 0 / 4 | 0 / 13 | 0 / 29 | 333 | 0.67 eV (N-N|6052 stretch, barrier 1.81 eV) |
| MACE-POLAR | 0 / 4 | 0 / 17 | 0 / 32 | 482 | 0.72 eV (N-N|6052 stretch, barrier 1.86 eV) |
| MACE-OFF23-L | 0 / 4 | 0 / 43 | 76 / 193 | 388 | 2.49 eV (C-P|38190 compress, barrier 3.53 eV) |

Model-only defects (the DFT curve has no drop > 0.1 eV on that side of that scan), reachable at 5,000 K:
- UMA-S: 61 (of which reachable at 2,000 K: 8, at 3,000 K: 19); largest: N-O|19086 stretch 1.68 eV behind 3.93, N-O|11220 stretch 1.47 eV behind 4.43, O-P|4908 stretch 1.30 eV behind 4.55
- eSEN: 52 (of which reachable at 2,000 K: 8, at 3,000 K: 18); largest: C-P|41478 stretch 0.84 eV behind 3.32, C-P|31756 stretch 0.84 eV behind 3.26, N-N|33619 stretch 0.80 eV behind 3.89
- OrbMol: 54 (of which reachable at 2,000 K: 7, at 3,000 K: 19); largest: N-P|19543 stretch 1.00 eV behind 3.95, O-P|4908 stretch 0.83 eV behind 4.41, O-P|11319 stretch 0.81 eV behind 4.90
- MACE-OMol: 29 (of which reachable at 2,000 K: 4, at 3,000 K: 13); largest: N-N|6052 stretch 0.67 eV behind 1.81, N-P|12544 stretch 0.60 eV behind 1.12, N-N|21613 stretch 0.59 eV behind 3.36
- MACE-POLAR: 32 (of which reachable at 2,000 K: 4, at 3,000 K: 17); largest: N-N|6052 stretch 0.72 eV behind 1.86, N-P|12544 stretch 0.66 eV behind 1.18, N-N|21613 stretch 0.57 eV behind 3.37
- MACE-OFF23-L: 269 (of which reachable at 2,000 K: 4, at 3,000 K: 43); largest: C-P|38190 compress 2.49 eV behind 3.53, N-O|11659 stretch 1.23 eV behind 2.28, N-O|32072 stretch 1.22 eV behind 2.08