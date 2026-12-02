"""Correct the MACE liquid energies for the float32 reference-energy summation error and re-score the claims
that used them: the MD enthalpies of vaporisation, the box-scan cohesive energies and their agreement.

delta = E(float32) - E(float64) of a 600-atom box (mace_precision_check.py) is constant for a given box composition
and atom order (all frames and volumes agree within 0.6 eV), so
  dHvap(float64) = dHvap(float32) + (delta_box / N_mol - delta_monomer) x 96.485 kJ/mol
  U_coh(float64) = U_coh(float32) - delta_box / N_mol + delta_monomer
UMA-S, eSEN and OrbMol need no correction (supercell energies agree to < 0.003 eV, periodic_invariance.py).
Reads results/precision/, results/liquids/ and results/box_scan/orbmol_v2/; writes
results/precision/mace_precision_correction.md.
Usage: uv run --with numpy --with scipy python scripts/precision/mace_precision_correction.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
LIQ = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
MD = ["uma_s", "orbmol_v2", "mace_omol", "mace_polar"]
ALL = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}
HV = {"water": 44.0, "methanol": 37.6, "acetonitrile": 33.2, "carbon_tetrachloride": 32.4}
EV = 96.4853


def delta(m, liq, which):
    a = json.load(open(R / f"precision/{m}_float32.json")); b = json.load(open(R / f"precision/{m}_float64.json"))
    ks = [k for k in a if k.startswith(f"{liq}|{which}")]
    n = a[ks[0]]["n_mol"]
    return float(np.mean([a[k]["E"] - b[k]["E"] for k in ks])) / n, a[f"{liq}|monomer"]["E"] - b[f"{liq}|monomer"]["E"]


L = ["# MACE float32 reference-energy error: corrections", ""]
H = L.append
H("## Per-molecule error of the float32 box energy, delta_box / N_mol (meV/molecule; MD frames | static boxes)\n")
H("| liquid | MACE-OMol | MACE-POLAR |"); H("|---|---|---|")
for liq in LIQ:
    H(f"| {liq} | " + " | ".join(f"{1e3 * delta(m, liq, 'md')[0]:+.1f} \\| {1e3 * delta(m, liq, 'static|0|1.00')[0]:+.1f}" for m in ("mace_omol", "mace_polar")) + " |")

H("\n## Enthalpy of vaporisation from the liquid MD, kJ/mol: reported (float32) → corrected\n")
H("| liquid | exp | UMA-S | OrbMol | MACE-OMol | MACE-POLAR |"); H("|---|---|---|---|---|---|")
hv = {}
for liq in LIQ:
    row = []
    for m in MD:
        s = json.load(open(R / "liquids" / m / liq / "summary.json"))
        h = s["dHvap_kJ_mol"]
        if m.startswith("mace"):
            db, dm = delta(m, liq, "md")
            hc = h + (db - dm) * EV
            row.append(f"{h:.1f} → **{hc:.1f}**")
        else:
            hc = h; row.append(f"{h:.1f}")
        hv[(liq, m)] = (h, hc)
    H(f"| {liq} | {HV[liq]:.1f} | " + " | ".join(row) + " |")
for tag, i in (("reported", 0), ("corrected", 1)):
    H(f"- Mean |error| vs experiment, {tag}: " + ", ".join(f"{SHORT[m]} {np.mean([100 * abs(hv[(l, m)][i] / HV[l] - 1) for l in LIQ]):.1f}%" for m in MD))

H("\n## Box-scan cohesive energy at V_exp (static, OrbMol-built, mean of 2 packings), eV/molecule: deviation from the median of the other four\n")
boxes = np.load(R / "box_scan/orbmol_v2/static_boxes.npz", allow_pickle=True)


def ucoh(m, liq, corrected):
    res = np.load(R / f"box_scan/orbmol_v2/{m}_static.npz", allow_pickle=True)
    mono = json.load(open(R / f"box_scan/orbmol_v2/{m}_monomer.json"))[liq]["E_own"]
    meta = boxes[f"{liq}|symbols"].item(); n = len(meta["symbols"]) // meta["n_per_mol"]
    vals = []
    for seed in (0, 1):
        u = res[f"{liq}|{seed}|1.00"].item()["E"] / n - mono
        if corrected and m.startswith("mace"):
            db, dm = delta(m, liq, f"static|{seed}|1.00")
            u = u - db + dm
        vals.append(u)
    return float(np.mean(vals))


H("| liquid | " + " | ".join(SHORT[m] for m in ALL) + " |"); H("|---|" + "---|" * len(ALL))
U = {c: {(l, m): ucoh(m, l, c) for l in LIQ for m in ALL} for c in (False, True)}
for liq in LIQ:
    cells = []
    for m in ALL:
        dv = [U[c][(liq, m)] - np.median([U[c][(liq, o)] for o in ALL if o != m]) for c in (False, True)]
        cells.append(f"{dv[0]:+.3f} → **{dv[1]:+.3f}**" if m.startswith("mace") else f"{dv[0]:+.3f} → {dv[1]:+.3f}")
    H(f"| {liq} | " + " | ".join(cells) + " |")

H("\n## Does the static box scan still reproduce the MD differences? (16 pairs, per-liquid means removed)\n")
for tag, c in (("reported, both float32", False), ("corrected, both float64-equivalent", True)):
    x, y = [], []
    for liq in LIQ:
        xs = [-U[c][(liq, m)] for m in MD]
        ys = [(hv[(liq, m)][1 if c else 0] - 0.0083145 * 298) / EV for m in MD]
        x += list(np.array(xs) - np.mean(xs)); y += list(np.array(ys) - np.mean(ys))
    x, y = np.array(x), np.array(y)
    H(f"- {tag}: Spearman {spearmanr(x, y)[0]:+.2f}, Pearson {np.corrcoef(x, y)[0, 1]:+.2f}, slope {np.polyfit(x, y, 1)[0]:.2f}, "
      f"spread of the MD differences (sd) {1e3 * y.std():.0f} meV/molecule, largest |difference| {1e3 * np.abs(y).max():.0f}")
    per = [spearmanr([-U[c][(l, m)] for m in MD], [hv[(l, m)][1 if c else 0] for m in MD])[0] for l in LIQ]
    H("  - within liquid: " + ", ".join(f"{l} {p:+.2f}" for l, p in zip(LIQ, per)))
H("\n## Static cohesive energy over the tabulated dHvap - RT (a single-model flag)\n")
for liq in LIQ:
    H(f"- {liq}: " + ", ".join(f"{SHORT[m]} {-U[True][(liq, m)] * EV / (HV[liq] - 0.0083145 * 298):.2f}" for m in ALL))
text = "\n".join(L)
(R / "precision/mace_precision_correction.md").write_text(text)
print(text)
