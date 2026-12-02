"""Can accuracy be read off bond scans and dimer scans without a reference?

Candidate reference-free signals: committee deviation (a model against the median of the others),
within thermal windows for bond scans; dimer-curve deviation; dimer tail, holes, consistency.
Calibration sets (real references):  S66x8 vs CCSD(T) (66 dimers x 8 separations x 5 models) and
the BSCT scans of the initial study vs DFT (12 molecules x 5 models).
Test sets (never used for tuning):   the published 62 liquid densities x 3 models (MACE-POLAR paper
SI Table 7) and our own liquid runs (4 models x 3-4 liquids).
Computes the S66x8 accuracy and committee numbers (section 1) and the dimer-probe analysis of the
62 liquids (section 3).
Inputs: results/nonbonded/ (S66x8 <model>.json, dimer_raw/, nb_liquids_summary.json),
results/initial_study/raw_results.json, results/liquids/, data/liquids62_macepolar_table7.csv, and
DESS66x8.csv from S66X8_DATA (default external/DESS66x8).
Usage: uv run --with numpy --with scipy python scripts/nonbonded/accuracy_signals.py
"""
import csv, json, os
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
S66X8_CSV = Path(os.environ.get("S66X8_DATA", ROOT / "external" / "DESS66x8")) / "DESS66x8.csv"
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}
PUB = {"mace_omol": "rho_mace_omol", "mace_polar": "rho_mace_polar_1l", "uma_s": "rho_uma_s"}
HVAP_EXP = {"acetonitrile": 33.2, "water": 44.0, "carbon tetrachloride": 32.4, "methanol": 37.6}
D_GRID = np.array([1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 6.0, 7.0, 8.5, 10.0])


def sp(x, y):
    return spearmanr(x, y)[0]


def committee(vals):
    """vals: dict model -> array. Returns dict model -> |model - median of the others|."""
    ms = list(vals)
    return {m: np.abs(vals[m] - np.median(np.stack([vals[o] for o in ms if o != m]), axis=0)) for m in ms}


# ----------------------------------------------------------------------------- 1. S66x8 (calibration)
rows = list(csv.DictReader(open(S66X8_CSV)))
ref = np.array([float(r["reference"]) for r in rows])
k_idx = np.array([int(r["k_index"]) for r in rows])
sysid = np.array([r["system_id"] for r in rows])
ie = {m: np.array(json.load(open(R / f"nonbonded/{m}.json"))["ie_kcal"]) for m in MODELS}
err = {m: np.abs(ie[m] - ref) for m in MODELS}
dev = committee(ie)
med5 = np.median(np.stack([ie[m] for m in MODELS]), axis=0)
spread = np.stack([ie[m] for m in MODELS]).std(axis=0)
print("1. S66x8 vs CCSD(T): committee deviation as an error signal (kcal/mol)")
print("   per model: MAE | Spearman(deviation, error) over 528 points | mean deviation")
for m in MODELS:
    print(f"   {SHORT[m]:10s} {err[m].mean():.3f} | {sp(dev[m], err[m]):+.2f} | {dev[m].mean():.3f}")
alld, alle = np.concatenate([dev[m] for m in MODELS]), np.concatenate([err[m] for m in MODELS])
print(f"   pooled over 2640 (model, point) pairs: Spearman {sp(alld, alle):+.2f}")
print(f"   committee median as a predictor: MAE {np.abs(med5 - ref).mean():.3f} (best single model {min(err[m].mean() for m in MODELS):.3f});"
      f" Spearman(spread, consensus error) {sp(spread, np.abs(med5 - ref)):+.2f}")
E0 = 0.3
for q in (50, 80, 90):
    tau = np.percentile(alld, q)
    flag = alld > tau
    print(f"   threshold tau = {tau:.3f} (p{q}): P(error > {E0} | flagged) {np.mean(alle[flag] > E0):.2f} vs base rate {np.mean(alle > E0):.2f};"
          f" recall of error > {E0}: {np.mean(flag[alle > E0]):.2f}")
TAU = np.percentile(alld, 80)
# per-curve level (66 dimers x 5 models)
cd, ce = [], []
for s in dict.fromkeys(sysid):
    sel = sysid == s
    for m in MODELS:
        cd.append(dev[m][sel].mean()); ce.append(err[m][sel].mean())
print(f"   per dimer curve (330 pairs): Spearman(mean deviation, curve MAE) {sp(cd, ce):+.2f}")
# does the deviation rank the MODELS? (the thing we actually want for a pre-flight card)
mean_dev = {m: dev[m].mean() for m in MODELS}; mae = {m: err[m].mean() for m in MODELS}
print(f"   ranking the 5 models by mean deviation vs by MAE: Spearman {sp([mean_dev[m] for m in MODELS], [mae[m] for m in MODELS]):+.2f} (n=5)")

# ----------------------------------------------------------------------------- 2. initial-study bond scans vs DFT (calibration)
initial = json.load(open(ROOT / "results/initial_study/raw_results.json"))["results"]
print("\n2. Initial-study BSCT bond scans vs DFT, 12 molecules x 5 models; curves min-subtracted; windows are the DFT energy above its minimum")
has_F = None
for w in (1.0, 5.0, np.inf):
    de, ce_, fe = {m: [] for m in MODELS}, {m: [] for m in MODELS}, {m: [] for m in MODELS}
    for pair, mols in initial.items():
        for mol, d in mols.items():
            r = np.array(d["dft"]["r"]); Ed = np.array(d["dft"]["E"]); Ed = Ed - Ed.min()
            win = Ed <= w
            Em = {}
            for m in MODELS:
                e = np.array(d["models"][m]["E"]); Em[m] = e - e.min()
                if has_F is None:
                    has_F = "F" in d["models"][m]
            cdev = committee({m: Em[m][win] for m in MODELS})
            for m in MODELS:
                de[m].append(cdev[m].mean())
                ce_[m].append(np.abs(Em[m][win] - Ed[win]).mean())
                gm, gd = np.gradient(Em[m], r), np.gradient(Ed, r)
                fe[m].append(np.abs(gm[win] - gd[win]).mean())
    label = f"<= {w:.0f} eV" if np.isfinite(w) else "whole scan"
    alld = np.concatenate([de[m] for m in MODELS]); alle = np.concatenate([ce_[m] for m in MODELS]); allf = np.concatenate([fe[m] for m in MODELS])
    print(f"   window {label:10s}: energy MAE per model (meV): " + ", ".join(f"{SHORT[m]} {1e3 * np.mean(ce_[m]):.0f}" for m in MODELS)
          + f";  force MAE (meV/A): " + ", ".join(f"{SHORT[m]} {1e3 * np.mean(fe[m]):.0f}" for m in MODELS))
    print(f"      Spearman(committee deviation, DFT energy error) over 60 pairs {sp(alld, alle):+.2f}; vs force error {sp(alld, allf):+.2f};"
          f"  model ranking by deviation vs by error {sp([np.mean(de[m]) for m in MODELS], [np.mean(ce_[m]) for m in MODELS]):+.2f} (n=5)")
print(f"   (per-atom forces stored in raw_results.json: {has_F}; force error here is dE/dr by finite differences)")

# ----------------------------------------------------------------------------- 3. dimer probe -> liquids (test sets)
cfg = np.load(R / "nonbonded/dimer_raw/configs.npz", allow_pickle=True)["configs"].item()
raw = {m: np.load(R / f"nonbonded/dimer_raw/{m}.npz", allow_pickle=True)["res"].item() for m in MODELS}
nb = json.load(open(R / "nonbonded/nb_liquids_summary.json"))
liq_rows = [r for r in csv.DictReader(l for l in open(ROOT / "data/liquids62_macepolar_table7.csv") if not l.startswith("#"))]
pub = {r["name"]: r for r in liq_rows}
REGION = (D_GRID >= 2.4) & (D_GRID <= 6.0)        # contact to mid range; the wall (< 2.4 A) is excluded
curve_dev, curve_flag = {}, {}
for mol in raw["uma_s"]:
    vals = {m: raw[m][mol]["ie"][:, REGION] for m in MODELS}          # (48 orientations, n_d)
    cd_ = committee(vals)
    for m in MODELS:
        curve_dev[(mol, m)] = float(cd_[m].mean())
        curve_flag[(mol, m)] = float((cd_[m] > TAU).mean())           # fraction of configurations over the S66x8-calibrated tau
print(f"\n3. Dimer probe vs the published 62 densities (3 models), no tuning; tau = {TAU:.3f} kcal/mol from S66x8")
feats = {"curve_dev": curve_dev, "flag_frac": curve_flag}
X, Y, Ys, keys = {k: [] for k in ("curve_dev", "flag_frac", "dev", "tail", "efc", "well_med", "B2", "contact", "holes")}, [], [], []
for name, r in pub.items():
    if f"{name}|uma_s" not in nb:
        continue
    for m in PUB:
        X["curve_dev"].append(curve_dev[(name, m)]); X["flag_frac"].append(curve_flag[(name, m)])
        for k in ("dev", "tail", "efc", "well_med", "B2", "contact", "holes"):
            X[k].append(nb[f"{name}|{m}"][k])
        e = float(r[PUB[m]]) - float(r["rho_exp"]); Y.append(abs(e)); Ys.append(e); keys.append((name, m))
Y, Ys = np.array(Y), np.array(Ys)
print(f"   n = {len(Y)} (liquid, model) pairs; |density error| median {np.median(Y):.3f} g/cm3")
for k in X:
    print(f"   {k:10s} vs |density error| Spearman {sp(X[k], Y):+.2f};  vs signed error {sp(X[k], Ys):+.2f}")
# per-liquid outlier test: does the largest dimer deviation pick the model with the largest density error?
hits, n = 0, 0
for name in pub:
    if f"{name}|uma_s" not in nb:
        continue
    d = {m: curve_dev[(name, m)] for m in PUB}; e = {m: abs(float(pub[name][PUB[m]]) - float(pub[name]["rho_exp"])) for m in PUB}
    hits += max(d, key=d.get) == max(e, key=e.get); n += 1
print(f"   largest dimer deviation = largest density error in {hits}/{n} liquids (chance {n / 3:.0f})")
# flagged vs unflagged
fl = np.array(X["flag_frac"]) > 0.2
print(f"   pairs with > 20% of configurations flagged: {fl.sum()}; their mean |density error| {Y[fl].mean():.3f} vs {Y[~fl].mean():.3f} for the rest")
# leave-one-liquid-out fit (the "tune the metric" option, done honestly)
F = np.column_stack([X[k] for k in ("curve_dev", "tail", "well_med", "B2", "contact", "efc")])
F = (F - F.mean(0)) / F.std(0)
names = np.array([k[0] for k in keys])
pred = np.zeros_like(Y)
for name in dict.fromkeys(names):
    tr, te = names != name, names == name
    A = np.column_stack([F[tr], np.ones(tr.sum())])
    coef = np.linalg.lstsq(A, Y[tr], rcond=None)[0]
    pred[te] = np.column_stack([F[te], np.ones(te.sum())]) @ coef
print(f"   6-feature linear fit, leave-one-liquid-out: Spearman(predicted, actual |density error|) {sp(pred, Y):+.2f} (in-sample would be "
      f"{sp(np.column_stack([F, np.ones(len(Y))]) @ np.linalg.lstsq(np.column_stack([F, np.ones(len(Y))]), Y, rcond=None)[0], Y):+.2f})")

# our liquids
print("\n4. Dimer probe vs our own liquid runs (4 models)")
ours = {}
for m in ("uma_s", "orbmol_v2", "mace_omol", "mace_polar"):
    for l in HVAP_EXP:
        f = R / "liquids" / m / l.replace(" ", "_") / "summary.json"
        if f.exists():
            s = json.load(open(f))
            if "dHvap_kJ_mol" in s:
                ours[(l, m)] = (abs(100 * (s["rho_mean"] / s["rho_exp"] - 1)), abs(100 * (s["dHvap_kJ_mol"] / HVAP_EXP[l] - 1)))
xs = [curve_dev[(l, m)] for (l, m) in ours]; dr = [v[0] for v in ours.values()]; dh = [v[1] for v in ours.values()]
print(f"   n = {len(ours)}: Spearman(dimer curve deviation, |density error|) {sp(xs, dr):+.2f}; vs |dHvap error| {sp(xs, dh):+.2f}")
for l in HVAP_EXP:
    ms = [m for m in ("uma_s", "orbmol_v2", "mace_omol", "mace_polar") if (l, m) in ours]
    if len(ms) == 4:
        print(f"   {l:21s} " + "  ".join(f"{SHORT[m]} dev {curve_dev[(l, m)]:.2f} flag {100 * curve_flag[(l, m)]:.0f}% |rho {ours[(l, m)][0]:4.1f}% hvap {ours[(l, m)][1]:4.1f}%" for m in ms))
