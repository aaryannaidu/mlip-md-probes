# Stability-failure MD on 39 BSCT-SPICE molecules: outcomes vs the registered predictions

Blow-up = guard event (T > 50,000 K, F > 1e4 eV/Å or an atom pair < 0.2 Å). Cell = (model, molecule, temperature), 3 seeds; a cell blows up if any seed does. Triggers: T = temperature, F = force, D = distance.

| model | stage | molecules blown (of 39) | systems blown (of 117) | triggers T/F/D | compression-flagged (16) | stretch-flagged (7) | controls (16) |
|---|---|---|---|---|---|---|---|
| MACE-OFF23-L | T2000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| MACE-OFF23-L | T3000 | 1 | 1 | 1/0/0 | 1 | 0 | 0 |
| MACE-OFF23-L | T5000 | 23 | 30 | 30/0/0 | 9 | 4 | 10 |
| OrbMol | T2000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| OrbMol | T3000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| OrbMol | T5000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| MACE-OMol | T2000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| MACE-OMol | T3000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| MACE-OMol | T5000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| MACE-POLAR | T5000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| UMA-S | T5000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |
| eSEN | T5000 | 0 | 0 | 0/0/0 | 0 | 0 | 0 |

## Registered prediction 1 (pooled, both sides): flagged cells blow up in ≥ 50%, unflagged in ≤ 5%

- flagged, either side: 11/88 cells blew up (12%)
- unflagged: 13/380 cells blew up (3%)
- compression-flagged: 11/18 cells blew up (61%)
- stretch-flagged only: 0/70 cells blew up (0%)
- **Prediction 1: FAIL** (models run: MACE-OFF23-L, OrbMol, MACE-OMol, MACE-POLAR, UMA-S, eSEN)

## Registered prediction 2 (side-specific)

- (a) core models, no blow-up in any run: 0 blown cells over 9 (model, stage) runs [MACE-OMol T2000, MACE-OMol T3000, MACE-OMol T5000, MACE-POLAR T5000, OrbMol T2000, OrbMol T3000, OrbMol T5000, UMA-S T5000, eSEN T5000] → **PASS so far**
- (b) MACE-OFF23-L at 5,000 K: compression-flagged 9/16 blown (needs ≥ 8), others 14/23 (needs ≤ 2) → **FAIL**
  - blown among the 23 others: C-C_37013, C-C_4180, C-C_8496, C-N_13486, C-N_27862, C-O_18506, C-P_45871, C-S_2028, C-S_6711, C-S_7414, N-O_45866, N-P_12544, N-P_3254, N-P_35473
  - not blown among the 16 flagged: C-O_14488, C-O_29457, C-O_33414, C-P_38190, N-O_32072, O-P_1720, O-P_18799
  - seeds blown per molecule (of 3), flagged: C-O_10726 1, C-O_14488 0, C-O_16941 2, C-O_18919 1, C-O_22308 1, C-O_23219 2, C-O_29457 0, C-O_30912 1, C-O_33414 0, C-O_38588 3, C-P_38190 0, N-O_26498 1, N-O_32072 0, O-P_1720 0, O-P_18799 0, O-P_33929 1
- (c) MACE-OFF23-L, no blow-up at 2,000 and 3,000 K: 1 blown cells → **FAIL**
  - T3000 C-O_30912 (compress_flag_mace_off): its scan flags compress depth 0.80 eV behind 4.88 eV (reachable from 5000 K); stretch depth 0.15 eV behind 3.97 eV (reachable from 5000 K); the 3,000 K window is 2.98 eV

## Exploratory, not registered: a molecule-level predictor from per-bond-type defect rates

One scanned bond cannot certify a molecule: MD explores every bond. For each model, the rate of compression-side defects reachable at T per heavy-atom bond type is taken from the 485 scans; a molecule's risk is P(at least one of its scanned-type bonds has one).

- MACE-OFF23-L T2000: no blow-ups; per-type rates all 0
- MACE-OFF23-L T3000: no variation in risk; per-type rates all 0
- MACE-OFF23-L T5000: per-type compression-defect rates C-O 50%, C-P 6%, C-S 3%, N-N 10%, N-O 80%, N-P 7%, O-P 20%. Molecule risk vs seeds blown: Spearman +0.07; AUC for any blow-up 0.51 (0.5 = chance); mean risk of blown molecules 0.64, of others 0.63. Single-scan flag alone: AUC 0.52.
  - molecules, risk / seeds blown: C-C_8496 1.00/2, C-C_4180 0.99/1, C-O_18506 0.99/1, C-O_16941 0.98/2, C-O_33414 0.97/0, N-O_32072 0.96/0, C-O_10726 0.94/1, C-O_10960 0.94/0, C-O_18919 0.94/1, C-O_29457 0.94/0, O-P_1720 0.94/0, C-O_22308 0.90/1, N-O_45866 0.90/2, C-N_1734 0.88/0, O-P_2704 0.85/0, N-N_6052 0.84/0, N-O_26498 0.80/1, C-S_2028 0.76/1, C-C_37013 0.76/1, C-O_14488 0.75/0, C-O_23219 0.75/2, C-O_30912 0.75/1, C-O_38588 0.75/3, O-P_18799 0.74/0, O-P_33929 0.65/1, C-S_7414 0.53/1, C-N_13486 0.50/1, O-P_14710 0.36/0, C-P_38190 0.29/0, C-N_27862 0.20/1, N-P_41888 0.20/0, N-P_12544 0.19/2, C-P_46480 0.16/0, N-P_3254 0.14/1, N-P_35473 0.14/1, N-P_4110 0.14/0, C-P_3299 0.11/0, C-P_45871 0.11/1, C-S_6711 0.06/1
- OrbMol T2000: no blow-ups; per-type rates all 0
- OrbMol T3000: no blow-ups; per-type rates all 0
- OrbMol T5000: no blow-ups; per-type rates all 0
- MACE-OMol T2000: no blow-ups; per-type rates all 0
- MACE-OMol T3000: no blow-ups; per-type rates all 0
- MACE-OMol T5000: no blow-ups; per-type rates all 0
- MACE-POLAR T5000: no blow-ups; per-type rates all 0
- UMA-S T5000: no blow-ups; per-type rates all 0
- eSEN T5000: no blow-ups; per-type rates all 0