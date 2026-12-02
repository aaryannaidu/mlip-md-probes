"""Bond-scan metrics of the four liquid molecules against the outcomes of the liquid simulations.
Inputs: results/liquid_bondscans/ (scans.json, <model>.json, metrics_v2.json, monomers.json), the liquid
summaries results/liquids/<model>/<liquid>/summary.json and the precision corrections in results/precision/.
Usage: uv run --with numpy --with scipy python scripts/liquids/liquid_scan_vs_outcome.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
B = R / "liquid_bondscans"
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
LIQ_MODELS = ["uma_s", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
HVAP = {"water": 44.0, "methanol": 37.6, "acetonitrile": 33.2, "carbon_tetrachloride": 32.4}
GROUP = {"C-H": (2850, 3100), "H-O": (3200, 3700), "C-N": (2200, 2300), "C-Cl": (650, 800), "C-O": (1000, 1100), "C-C": (900, 1000)}

rows = json.load(open(B / "metrics_v2.json"))
scans = json.load(open(B / "scans.json"))["scans"]
curves = {m: {(x["molecule"], x["pair"]): (np.array(x["r"]), np.array(x["E"])) for x in json.load(open(B / f"{m}.json"))} for m in MODELS}
get = lambda m, mol, pair, k: next(x[k] for x in rows if x["model"] == m and x["molecule"] == mol and x["pair"] == pair)

print("1. Bond physics from the forces: k (mdyn/A) and local-mode frequency (cm^-1) per model; holes; wall; apparent D")
for s in scans:
    mol, pair = s["molecule"], s["pair"]
    ks = {m: get(m, mol, pair, "kF_mdyn_A") for m in MODELS}
    kmed = np.median(list(ks.values()))
    cells = " ".join(f"{m[:9]:>9s} {ks[m]:5.2f}/{get(m, mol, pair, 'omegaF_cm'):4.0f}" for m in MODELS)
    holes = [f"{m[:9]}:{max(get(m, mol, pair, 'compress_drop'), get(m, mol, pair, 'stretch_drop')):.2f}" for m in MODELS
             if max(get(m, mol, pair, "compress_drop"), get(m, mol, pair, "stretch_drop")) > 0.1]
    print(f"  {mol:21s} {pair:5s} {cells}  k spread {100 * (max(ks.values()) - min(ks.values())) / kmed:4.1f}%  "
          f"wall {np.median([get(m, mol, pair, 'wall_eV') for m in MODELS]):5.1f}  D {np.median([get(m, mol, pair, 'D_scan_eV') for m in MODELS]):4.2f}  "
          f"holes>0.1eV {holes or 'none'}  textbook {GROUP.get(pair, '?')}")

print("\n2. Committee deviation of the energy curve within 1 eV of the minimum (meV, mean over points), per bond")
cdev = {}
for s in scans:
    mol, pair = s["molecule"], s["pair"]
    E = {m: curves[m][(mol, pair)][1] - curves[m][(mol, pair)][1].min() for m in MODELS}
    win = np.median(np.stack(list(E.values())), axis=0) <= 1.0
    for m in MODELS:
        cdev[(mol, pair, m)] = 1e3 * float(np.mean(np.abs(E[m][win] - np.median(np.stack([E[o][win] for o in MODELS if o != m]), axis=0))))
    print(f"  {mol:21s} {pair:5s} " + " ".join(f"{m[:9]:>9s} {cdev[(mol, pair, m)]:5.1f}" for m in MODELS))

print("\n3. Per-molecule scan metrics vs the liquid outcomes, 16 (liquid, model) pairs")
out = {}
for liq in LIQUIDS:
    for m in LIQ_MODELS:
        s = json.load(open(R / "liquids" / m / liq / "summary.json"))
        out[(liq, m)] = (100 * abs(s["rho_mean"] / s["rho_exp"] - 1), 100 * abs(s["dHvap_kJ_mol"] / HVAP[liq] - 1))
feats = {
    "committee dev <=1 eV (mean over bonds)": lambda liq, m: np.mean([cdev[(liq, s["pair"], m)] for s in scans if s["molecule"] == liq]),
    "force roughness <=5 eV (max)": lambda liq, m: max(get(m, liq, s["pair"], "force_rough5") for s in scans if s["molecule"] == liq),
    "energy roughness <=1 eV (max)": lambda liq, m: max(get(m, liq, s["pair"], "rough_c1") for s in scans if s["molecule"] == liq),
    "largest hole (eV)": lambda liq, m: max(max(get(m, liq, s["pair"], "compress_drop"), get(m, liq, s["pair"], "stretch_drop")) for s in scans if s["molecule"] == liq),
    "softest wall (eV)": lambda liq, m: min(get(m, liq, s["pair"], "wall_eV") for s in scans if s["molecule"] == liq),
    "apparent D (eV, min)": lambda liq, m: min(get(m, liq, s["pair"], "D_scan_eV") for s in scans if s["molecule"] == liq),
    "k deviation from committee (%)": lambda liq, m: np.mean([100 * abs(get(m, liq, s["pair"], "kF_mdyn_A") - np.median([get(o, liq, s["pair"], "kF_mdyn_A") for o in MODELS if o != m]))
                                                            / np.median([get(o, liq, s["pair"], "kF_mdyn_A") for o in MODELS]) for s in scans if s["molecule"] == liq]),
}
keys = list(out)
dr, dh = [out[k][0] for k in keys], [out[k][1] for k in keys]
for name, f in feats.items():
    x = [f(liq, m) for liq, m in keys]
    print(f"  {name:42s} Spearman vs |density err| {spearmanr(x, dr)[0]:+.2f}   vs |dHvap err| {spearmanr(x, dh)[0]:+.2f}")
print("  (pre-registered: no |rho| beyond 0.3)")

print("\n4. Monomer single-point energies on the common geometry, relative to the median of the others (meV)")
mono = json.load(open(B / "monomers.json"))
for liq in LIQUIDS:
    e = {m: mono[m][liq] for m in MODELS if m in mono}
    print(f"  {liq:21s} " + " ".join(f"{m[:9]:>9s} {1e3 * (e[m] - np.median([e[o] for o in e if o != m])):+7.1f}" for m in e))

# ----------------------------------------------------------------------------------------------------------------
# 5. As used in the paper: each metric and each error is double-centred over the 4 x 4 (liquid, model)
#    table (liquid and model means removed), MACE enthalpies corrected to double precision
#    (mace_precision_correction.py), densities against the 298.15 K values; signed and absolute errors.
#    Metrics are from the single-precision scans (metrics_v2.json).
RHO298 = {"water": 0.9970, "methanol": 0.7866, "acetonitrile": 0.7767, "carbon_tetrachloride": 1.5844}
EV = 96.4853


def _delta(m, liq):
    a = json.load(open(R / f"precision/{m}_float32.json")); b = json.load(open(R / f"precision/{m}_float64.json"))
    ks = [k for k in a if k.startswith(f"{liq}|md")]
    return float(np.mean([a[k]["E"] - b[k]["E"] for k in ks])) / a[ks[0]]["n_mol"], a[f"{liq}|monomer"]["E"] - b[f"{liq}|monomer"]["E"]


def _centre(v):
    t = np.array([[v[(liq, m)] for m in LIQ_MODELS] for liq in LIQUIDS], float)
    return (t - t.mean(1, keepdims=True) - t.mean(0, keepdims=True) + t.mean()).ravel()


err = {}
for liq in LIQUIDS:
    for m in LIQ_MODELS:
        s = json.load(open(R / "liquids" / m / liq / "summary.json"))
        h = s["dHvap_kJ_mol"]
        if m.startswith("mace"):
            db, dm = _delta(m, liq); h += (db - dm) * EV
        err[(liq, m)] = (100 * (s["rho_mean"] / RHO298[liq] - 1), 100 * (h / HVAP[liq] - 1))
print("\n5. Double-centred Spearman over the 16 (liquid, model) pairs; corrected dHvap, 298 K densities")
print(f"  {'metric':42s} {'density':>8s} {'|density|':>10s} {'dHvap':>8s} {'|dHvap|':>8s}")
largest = []
for name, f in feats.items():
    x = _centre({(liq, m): f(liq, m) for liq in LIQUIDS for m in LIQ_MODELS})
    r = []
    for j, absval in ((0, False), (0, True), (1, False), (1, True)):
        y = _centre({k: (abs(v[j]) if absval else v[j]) for k, v in err.items()})
        r.append(spearmanr(x, y)[0])
    largest += [(abs(v), v, name, lab) for v, lab in zip(r, ("density", "|density|", "dHvap", "|dHvap|"))]
    print(f"  {name:42s} " + " ".join(f"{v:+8.2f}" if i != 1 else f"{v:+10.2f}" for i, v in enumerate(r)))
top = sorted(largest, reverse=True)[:4]
print("  largest |rho|: " + "; ".join(f"{v:+.2f} ({n}, {lab})" for _, v, n, lab in top))

# 5b. Uncentred (as registered: absolute errors), with the corrected dHvap and the 298 K densities
print("\n5b. Uncentred Spearman vs absolute errors (corrected dHvap, 298 K densities)")
for name, f in feats.items():
    x = [f(liq, m) for liq in LIQUIDS for m in LIQ_MODELS]
    yd = [abs(err[(liq, m)][0]) for liq in LIQUIDS for m in LIQ_MODELS]; yh = [abs(err[(liq, m)][1]) for liq in LIQUIDS for m in LIQ_MODELS]
    print(f"  {name:42s} |density| {spearmanr(x, yd)[0]:+.2f}   |dHvap| {spearmanr(x, yh)[0]:+.2f}")

# 5c. Sensitivity of the largest double-centred value: drop one liquid or one model, re-centre the 3 x 4 / 4 x 3 table
name = "largest hole (eV)"
print(f"\n5c. {name} vs signed dHvap error, double-centred, leaving out one liquid or one model")
vals = {(liq, m): feats[name](liq, m) for liq in LIQUIDS for m in LIQ_MODELS}
print("  hole depth per cell (eV): " + "; ".join(f"{liq[:5]}/{m}: {vals[(liq, m)]:.2f}" for liq in LIQUIDS for m in LIQ_MODELS if vals[(liq, m)] > 0.1))
for drop in LIQUIDS + LIQ_MODELS:
    ls = [l for l in LIQUIDS if l != drop]; ms = [m for m in LIQ_MODELS if m != drop]
    def cen(v):
        t = np.array([[v[(l, m)] for m in ms] for l in ls], float)
        return (t - t.mean(1, keepdims=True) - t.mean(0, keepdims=True) + t.mean()).ravel()
    print(f"  without {drop:21s} rho = {spearmanr(cen(vals), cen({k: v[1] for k, v in err.items()}))[0]:+.2f}")
