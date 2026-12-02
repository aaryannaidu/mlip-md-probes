"""Do the reference-free scan metrics predict what the models actually did?

Three levels, all from result files (no GPU):
  A. MD22 per molecule: which (model, molecule, temperature) the bond-scan metrics flag, against
     the observed blow-ups. Roughness flag (the metric of the initial study) = far-wall roughness
     of the compression branch; v2 flag = a defect reachable at that temperature (collapsed scan,
     or a hole whose barrier is below E_reach(T) = kT ln N_eff with N_eff = 1e5).
  B. Per model: the rankings the scan metrics give against the observed rankings (MD22 bond
     breaking and closest approach at 5,000 K, S66x8, liquid density and dHvap).
  C. Liquids: the dimer-probe metrics (the non-bonded scans) against our own liquid runs,
     within each liquid (deviation from the mean of the four models), plus whether the dimer
     committee deviation flags the model that turned out to be the outlier.
Inputs: results/md22/metrics_v2.json (scan_metrics_v2.py), results/stability_md/md22_outcomes.json
(per model, stage and molecule: outcome of the MD22 runs of stability_md.py --set md22),
results/nonbonded/nb_liquids_summary.json, results/liquids/<model>/<liquid>/summary.json. The per-model
values of the initial study and of S66x8 are constants below.
Usage: uv run --with numpy --with scipy python scripts/stability_md/thesis_check.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
KB = 8.617333e-5
E_REACH = {T: KB * T * np.log(1e5) for T in (2000, 3000, 5000)}
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
SCAN_NAME = {"mace_polar": "mace_polar_f32"}
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}
# Initial study: medians over its 12 BSCT molecules (results/initial_study/raw_results.json: fsd_full,
# reference_free_metrics.detrended_roughness_compress, forces_mae_eVA). S66x8: MAE and mean signed error at
# equilibrium (kcal/mol) from s66x8_run.py summary.
INITIAL_FSD = dict(uma_s=12.7, esen_sm_cons=24.5, orbmol_v2=27.4, mace_omol=106, mace_polar=129)
INITIAL_ROUGH = dict(uma_s=0.010, esen_sm_cons=0.022, orbmol_v2=0.034, mace_omol=0.061, mace_polar=0.151)
INITIAL_FMAE = dict(uma_s=0.35, esen_sm_cons=0.48, orbmol_v2=0.39, mace_omol=0.60, mace_polar=0.73)
S66_MAE = dict(uma_s=0.142, esen_sm_cons=0.132, orbmol_v2=0.127, mace_omol=0.138, mace_polar=0.111)
S66_MSE_EQ = dict(uma_s=-0.121, esen_sm_cons=-0.106, orbmol_v2=-0.085, mace_omol=0.103, mace_polar=0.054)
HVAP_EXP = {"acetonitrile": 33.2, "water": 44.0, "carbon tetrachloride": 32.4, "methanol": 37.6}
HOLE_MIN = 0.1      # eV, as in scan_metrics_v2.py


def rank_line(d, reverse=False):
    return " < ".join(SHORT[m] for m in sorted(d, key=d.get, reverse=reverse))


# ----------------------------------------------------------------------------- A. MD22 per molecule
scans = json.load(open(R / "md22/metrics_v2.json"))
outc = json.load(open(R / "stability_md/md22_outcomes.json"))
per_mol = {}
for s in scans:
    m = next((k for k, v in SCAN_NAME.items() if v == s["model"]), s["model"])
    per_mol.setdefault((m, s["molecule"]), []).append(s)

print("A. MD22, per (model, molecule, T): scan flags vs observed blow-ups")
print(f"   E_reach(T) = kT ln 1e5: " + ", ".join(f"{T} K {e:.1f} eV" for T, e in E_REACH.items()))
rows = []
for (m, mol), ss in sorted(per_mol.items()):
    far = float(np.nanmax([x["rough_c_full"] for x in ss])) if any(np.isfinite(x["rough_c_full"]) for x in ss) else 0.0
    collapsed = any(x["collapsed"] for x in ss)
    holes = [(x[f"{side}_drop"], x[f"{side}_barrier"]) for x in ss for side in ("compress", "stretch") if x[f"{side}_drop"] > HOLE_MIN]
    for T in (2000, 3000, 5000):
        o = outc.get(f"{m}|T{T}|{mol}")
        if o is None:
            continue
        v2 = collapsed or any(b < E_REACH[T] for _, b in holes)
        rows.append(dict(model=m, mol=mol, T=T, far=far, collapsed=collapsed, holes=holes, v2=v2,
                         blowup=o["guard"] > 0, broken=o["broken_end"], dmin=o["dmin"]))
far_all = np.array([r["far"] for r in rows])
far_thr = 10 * np.nanmedian(far_all)          # "rough far wall": 10x the median over all model-molecule pairs
for name, key in (("v2 (reachable defect)", lambda r: r["v2"]), (f"roughness flag (far-wall roughness > {far_thr:.2f} eV)", lambda r: r["far"] > far_thr)):
    tp = sum(key(r) and r["blowup"] for r in rows); fp = sum(key(r) and not r["blowup"] for r in rows)
    fn = sum(not key(r) and r["blowup"] for r in rows); tn = sum(not key(r) and not r["blowup"] for r in rows)
    print(f"   {name:45s} TP {tp}  FP {fp}  FN {fn}  TN {tn}   (cases: {len(rows)})")
print("   flagged pairs:")
for r in rows:
    if r["T"] == 5000 and (r["v2"] or r["far"] > far_thr or r["blowup"]):
        h = ", ".join(f"{d:.1f}@{b:.0f}" for d, b in r["holes"]) or "none"
        print(f"     {SHORT[r['model']]:10s} {r['mol']:24s} far-wall {r['far']:7.3f} eV  collapsed {r['collapsed']!s:5s} holes(drop@barrier eV) {h:28s} "
              f"blow-up {r['blowup']}")

# ----------------------------------------------------------------------------- B. per model
print("\nB. Per model: rankings from the scan metrics vs observed rankings (best/smallest first)")
med = lambda m, k: float(np.nanmedian([x[k] for x in scans if x["model"] == SCAN_NAME.get(m, m)]))
scan_far = {m: med(m, "rough_c_full") for m in MODELS}
scan_wall = {m: med(m, "wall_eV") for m in MODELS}
scan_D = {m: med(m, "D_scan_eV") for m in MODELS}
print(f"   initial-study FSD (DFT-ref.)   : {rank_line(INITIAL_FSD)}")
print(f"   initial-study roughness        : {rank_line(INITIAL_ROUGH)}")
print(f"   MD22 far-wall roughness        : {rank_line(scan_far)}")
print(f"   MD22 wall height at 0.5x, eV (median) : " + ", ".join(f"{SHORT[m]} {scan_wall[m]:.0f}" for m in MODELS))
print(f"   MD22 apparent D at 2x, eV (median)    : " + ", ".join(f"{SHORT[m]} {scan_D[m]:.2f}" for m in MODELS))
three = ["orbmol_v2", "mace_omol", "mace_polar"]
shared = ["Ac-Ala3-NHMe", "DHA", "stachyose", "AT-AT", "AT-AT-CG-CG", "buckyball-catcher"]
brk5 = {m: sum(outc[f"{m}|T5000|{mol}"]["broken_end"] for mol in shared) for m in three}
dmin5 = {m: min(outc[f"{m}|T5000|{mol}"]["dmin"] for mol in shared) for m in three}
blow = {m: sum(outc[k]["guard"] for k in outc if k.startswith(m + "|")) for m in three}
print(f"   observed MD22 blow-ups (63 runs each): " + ", ".join(f"{SHORT[m]} {blow[m]}" for m in three))
print(f"   observed bonds broken at 5000 K (six shared molecules, fewest first): {rank_line(brk5)}  {brk5}")
print(f"   observed closest approach at 5000 K, A: "
      + ", ".join(f"{SHORT[m]} {dmin5[m]:.2f}" for m in three))
print(f"   S66x8 MAE                      : {rank_line(S66_MAE)}")
xd, xw, yb = [], [], []
for mol in shared:
    b = {m: outc[f"{m}|T5000|{mol}"]["broken_end"] for m in three}
    dd = {m: float(np.nanmedian([x["D_scan_eV"] for x in per_mol[(m, mol)]])) for m in three}
    ww = {m: float(np.nanmin([x["wall_eV"] for x in per_mol[(m, mol)]])) for m in three}
    for m in three:
        yb.append(b[m] - np.mean(list(b.values()))); xd.append(dd[m] - np.mean(list(dd.values()))); xw.append(ww[m] - np.mean(list(ww.values())))
print(f"   per molecule at 5000 K, within-molecule deviations (n={len(yb)}): Spearman(bonds broken, scan D at 2x) {spearmanr(xd, yb)[0]:+.2f};"
      f"  Spearman(bonds broken, softest wall) {spearmanr(xw, yb)[0]:+.2f}  (expected negative for both)")

liq_models = ["uma_s", "orbmol_v2", "mace_omol", "mace_polar"]
liqs = ["acetonitrile", "water", "carbon tetrachloride", "methanol"]
res = {}
for m in liq_models:
    for l in liqs:
        f = R / "liquids" / m / l.replace(" ", "_") / "summary.json"
        if f.exists():
            s = json.load(open(f))
            if "dHvap_kJ_mol" in s:
                res[(m, l)] = dict(rho=s["rho_mean"], rho_exp=s["rho_exp"], hvap=s["dHvap_kJ_mol"],
                                   drho=100 * (s["rho_mean"] / s["rho_exp"] - 1), dhvap=100 * (s["dHvap_kJ_mol"] / HVAP_EXP[l] - 1))
complete = [l for l in liqs if all((m, l) in res for m in liq_models)]
mean_rho = {m: float(np.mean([abs(res[(m, l)]["drho"]) for l in complete])) for m in liq_models}
mean_hv = {m: float(np.mean([abs(res[(m, l)]["dhvap"]) for l in complete])) for m in liq_models}
print(f"   liquids complete for all four models: {complete}")
print(f"   observed mean |density error| %  : {rank_line(mean_rho)}  " + ", ".join(f"{SHORT[m]} {mean_rho[m]:.1f}" for m in liq_models))
print(f"   observed mean |dHvap error| %    : {rank_line(mean_hv)}  " + ", ".join(f"{SHORT[m]} {mean_hv[m]:.1f}" for m in liq_models))
for name, met in (("initial-study FSD", INITIAL_FSD), ("initial-study roughness", INITIAL_ROUGH), ("MD22 far-wall roughness", scan_far),
                  ("wall softness (-wall height)", {m: -scan_wall[m] for m in MODELS})):
    out = []
    for oname, obs in (("S66x8 MAE", S66_MAE), ("|density err|", mean_rho), ("|dHvap err|", mean_hv)):
        ms = [m for m in obs if m in met]
        rho = spearmanr([met[m] for m in ms], [obs[m] for m in ms])[0]
        out.append(f"{oname} {rho:+.2f} (n={len(ms)})")
    print(f"   Spearman {name:28s}: " + ";  ".join(out))

# ----------------------------------------------------------------------------- C. liquids vs dimer probe
print("\nC. Liquids vs the dimer probe (non-bonded scans), deviations from the four-model mean within each liquid")
nb = json.load(open(R / "nonbonded/nb_liquids_summary.json"))
xs = {k: [] for k in ("B2", "well_med", "contact")}
ys = {k: [] for k in ("rho", "hvap")}
for l in complete:
    for k in xs:
        v = {m: nb[f"{l}|{m}"][k] for m in liq_models}
        mu = np.mean(list(v.values()))
        xs[k] += [v[m] - mu for m in liq_models]
    for k in ys:
        v = {m: res[(m, l)][k] for m in liq_models}
        mu = np.mean(list(v.values()))
        ys[k] += [v[m] - mu for m in liq_models]
print(f"   expected sign if pair attraction drives the liquid: B2 negative, well_med positive, contact see note")
for kx in xs:
    print(f"   {kx:9s} vs density: {spearmanr(xs[kx], ys['rho'])[0]:+.2f}   vs dHvap: {spearmanr(xs[kx], ys['hvap'])[0]:+.2f}   (n={len(xs[kx])})")
print("   committee check per liquid: model with the largest dimer deviation vs the observed outlier")
for l in complete:
    dev = {m: nb[f"{l}|{m}"]["dev"] for m in liq_models}
    tail = {m: nb[f"{l}|{m}"]["tail"] for m in liq_models}
    def outlier(k):
        v = {m: res[(m, l)][k] for m in liq_models}
        d = {m: abs(v[m] - np.median([v[o] for o in liq_models if o != m])) / abs(np.median(list(v.values()))) for m in liq_models}
        return max(d, key=d.get), d
    (orho, drho), (ohv, dhv) = outlier("rho"), outlier("hvap")
    print(f"   {l:21s} dimer dev: " + " ".join(f"{SHORT[m]} {dev[m]:.2f}" for m in liq_models)
          + f" | tail max {SHORT[max(tail, key=tail.get)]} {max(tail.values()):.2f}"
          + f" | outlier density {SHORT[orho]} ({100 * drho[orho]:.0f}%), dHvap {SHORT[ohv]} ({100 * dhv[ohv]:.0f}%)")
print("\n   observed errors vs experiment (%), density / dHvap:")
for l in liqs:
    print(f"   {l:21s} " + "  ".join(f"{SHORT[m]} {res[(m, l)]['drho']:+5.1f}/{res[(m, l)]['dhvap']:+5.1f}" if (m, l) in res else f"{SHORT[m]} pending" for m in liq_models))
