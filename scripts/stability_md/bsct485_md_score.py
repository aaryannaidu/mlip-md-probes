"""Score the stability-failure MD against the predictions registered before it ran.

Inputs: results/stability_md/md/<model>/T<k>.npz (stability_md.py --set xyzdir outputs),
results/stability_md/md_set/selection.json, results/bond_scans_485/flagged.json and dft.npz. A blow-up is a
guard event of stability_md.py: kinetic temperature above 50,000 K or non-finite (checked every step), largest
force above 1e4 eV/A or an atom pair closer than 0.2 A (checked every 10 steps). A (model, molecule,
temperature) cell blows up if any of its 3 seeds does.

Sections: per-model counts and triggers; groups; the registered predictions 1 and 2; and one exploratory
(post hoc, not registered) molecule-level predictor: the chance that at least one of the molecule's heavy-atom
bonds has a reachable compression defect, from the per-bond-type defect rate of that model on the 485 scans.
Writes results/stability_md/md/md_score.md.

Usage: uv run --with numpy --with scipy python scripts/stability_md/bsct485_md_score.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "bond_scans_485"
S = ROOT / "results" / "stability_md"
MD = S / "md"
SEL = json.load(open(S / "md_set/selection.json"))
FL = json.load(open(R / "flagged.json"))
FLAGKEY = {"mace_off_l": "mace_off_l_f64", "orbmol_v2": "orbmol_v2", "mace_omol": "mace_omol_f64", "mace_polar": "mace_polar_f64",
           "uma_s": "uma_s", "esen_sm_cons": "esen_sm_cons"}
SHORT = {"mace_off_l": "MACE-OFF23-L", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR", "uma_s": "UMA-S", "esen_sm_cons": "eSEN"}
CORE = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
STAGES = {"T2000": 2000, "T3000": 3000, "T5000": 5000}
GROUPS = {"compress_flag_mace_off": "MACE-OFF compression-flagged (16)", "stretch_flag_core_2000K": "core stretch-flagged at 2,000 K (7)",
          "control": "controls, no flag for any model (16)"}
SCANNED_TYPES = ["C-C", "C-N", "C-O", "C-P", "C-S", "N-N", "N-O", "N-P", "O-P"]
COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}
SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}


def flags(model, mol, T, side=None):
    return [f for f in FL[FLAGKEY[model]] if f["scan"] == SEL[mol]["scan"] and f["T_min"] <= T and (side is None or f["side"] == side)]


def load_stage(model, stage):
    p = MD / model / f"{stage}.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    names = [str(x) for x in d["system_names"]]
    g, T, dmin, fmax = d["guard_step"], d["T_K"], d["dmin_A"], d["Fmax_eVA"]
    out = {}
    for i, n in enumerate(names):
        trig = ""
        if g[i] >= 0:
            s = int(g[i]); t = float(T[s, i])
            if not np.isfinite(t) or t > 5e4:
                trig = "T"
            elif (s + 1) % 10 == 0:
                k = (s + 1) // 10 - 1
                trig = "F" if (not np.isfinite(fmax[k, i]) or fmax[k, i] > 1e4) else ("D" if dmin[k, i] < 0.2 else "?")
            else:
                trig = "?"
        out.setdefault(n, []).append(dict(guard=int(g[i]), resets=int(d["n_resets"][i]), trig=trig))
    return out


def bonds_of(numbers, pos):
    out = []
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if numbers[i] == 1 or numbers[j] == 1:
                continue
            if np.linalg.norm(pos[i] - pos[j]) < 1.25 * (COV[numbers[i]] + COV[numbers[j]]):
                out.append("-".join(sorted((SYM[numbers[i]], SYM[numbers[j]]))))
    return out


def main():
    models = [m for m in FLAGKEY if (MD / m).exists()]
    res = {(m, st): load_stage(m, st) for m in models for st in STAGES}
    res = {k: v for k, v in res.items() if v is not None}
    mols = sorted(SEL)
    L = ["# Stability-failure MD on 39 BSCT-SPICE molecules: outcomes vs the registered predictions", ""]
    H = L.append
    H("Blow-up = guard event (T > 50,000 K, F > 1e4 eV/Å or an atom pair < 0.2 Å). Cell = (model, molecule, temperature), 3 seeds; "
      "a cell blows up if any seed does. Triggers: T = temperature, F = force, D = distance.\n")
    H("| model | stage | molecules blown (of 39) | systems blown (of 117) | triggers T/F/D | compression-flagged (16) | stretch-flagged (7) | controls (16) |")
    H("|---|---|---|---|---|---|---|---|")
    for (m, st), r in sorted(res.items(), key=lambda x: (list(FLAGKEY).index(x[0][0]), x[0][1])):
        blown = [n for n in mols if any(x["guard"] >= 0 for x in r[n])]
        sysb = sum(x["guard"] >= 0 for n in mols for x in r[n])
        trig = [x["trig"] for n in mols for x in r[n] if x["guard"] >= 0]
        grp = {g: sum(1 for n in blown if SEL[n]["group"] == g) for g in GROUPS}
        H(f"| {SHORT[m]} | {st} | {len(blown)} | {sysb} | {trig.count('T')}/{trig.count('F')}/{trig.count('D')}"
          + (f" (+{trig.count('?')} other)" if trig.count('?') else "") + f" | {grp['compress_flag_mace_off']} | {grp['stretch_flag_core_2000K']} | {grp['control']} |")

    H("\n## Registered prediction 1 (pooled, both sides): flagged cells blow up in ≥ 50%, unflagged in ≤ 5%\n")
    cells = []
    for (m, st), r in res.items():
        T = STAGES[st]
        for n in mols:
            cells.append(dict(m=m, T=T, mol=n, blown=any(x["guard"] >= 0 for x in r[n]), nseed=sum(x["guard"] >= 0 for x in r[n]),
                              fc=bool(flags(m, n, T, "compress")), fs=bool(flags(m, n, T, "stretch"))))
    def rate(sel):
        c = [x for x in cells if sel(x)]
        return (sum(x["blown"] for x in c), len(c))
    for lab, sel in (("flagged, either side", lambda x: x["fc"] or x["fs"]), ("unflagged", lambda x: not (x["fc"] or x["fs"])),
                     ("compression-flagged", lambda x: x["fc"]), ("stretch-flagged only", lambda x: x["fs"] and not x["fc"])):
        b, n = rate(sel)
        H(f"- {lab}: {b}/{n} cells blew up" + (f" ({100 * b / n:.0f}%)" if n else ""))
    b1, n1 = rate(lambda x: x["fc"] or x["fs"]); b0, n0 = rate(lambda x: not (x["fc"] or x["fs"]))
    H(f"- **Prediction 1: {'PASS' if n1 and b1 / n1 >= 0.5 and n0 and b0 / n0 <= 0.05 else 'FAIL'}** (models run: {', '.join(SHORT[m] for m in models)})")

    H("\n## Registered prediction 2 (side-specific)\n")
    core_blown = [(SHORT[m], st, n) for (m, st), r in res.items() if m in CORE for n in mols if any(x["guard"] >= 0 for x in r[n])]
    core_run = sorted({(SHORT[m], st) for (m, st) in res if m in CORE})
    H(f"- (a) core models, no blow-up in any run: {len(core_blown)} blown cells over {len(core_run)} (model, stage) runs "
      f"[{', '.join(f'{a} {b}' for a, b in core_run)}] → **{'PASS so far' if not core_blown else 'FAIL'}**"
      + ("" if not core_blown else ": " + ", ".join(f"{a} {b} {c}" for a, b, c in core_blown)))
    if ("mace_off_l", "T5000") in res:
        r = res[("mace_off_l", "T5000")]
        comp = [n for n in mols if SEL[n]["group"] == "compress_flag_mace_off"]
        oth = [n for n in mols if SEL[n]["group"] != "compress_flag_mace_off"]
        bc = [n for n in comp if any(x["guard"] >= 0 for x in r[n])]; bo = [n for n in oth if any(x["guard"] >= 0 for x in r[n])]
        ok = len(bc) >= 8 and len(bo) <= 2
        H(f"- (b) MACE-OFF23-L at 5,000 K: compression-flagged {len(bc)}/16 blown (needs ≥ 8), others {len(bo)}/23 (needs ≤ 2) → **{'PASS' if ok else 'FAIL'}**")
        H(f"  - blown among the 23 others: {', '.join(bo)}")
        H(f"  - not blown among the 16 flagged: {', '.join(n for n in comp if n not in bc)}")
        H("  - seeds blown per molecule (of 3), flagged: " + ", ".join(f"{n} {sum(x['guard'] >= 0 for x in r[n])}" for n in comp))
    low = [(st, n, flags("mace_off_l", n, 5000)) for st in ("T2000", "T3000") if ("mace_off_l", st) in res
           for n in mols if any(x["guard"] >= 0 for x in res[("mace_off_l", st)][n])]
    H(f"- (c) MACE-OFF23-L, no blow-up at 2,000 and 3,000 K: {len(low)} blown cells → **{'PASS' if not low else 'FAIL'}**")
    for st, n, f in low:
        H(f"  - {st} {n} ({SEL[n]['group']}): its scan flags " + "; ".join(f"{x['side']} depth {x['depth']:.2f} eV behind {x['barrier']:.2f} eV (reachable from {x['T_min']} K)" for x in f)
          + f"; the 3,000 K window is {8.617333e-5 * 3000 * np.log(1e5):.2f} eV")

    H("\n## Exploratory, not registered: a molecule-level predictor from per-bond-type defect rates\n")
    H("One scanned bond cannot certify a molecule: MD explores every bond. For each model, the rate of compression-side defects "
      "reachable at T per heavy-atom bond type is taken from the 485 scans; a molecule's risk is P(at least one of its scanned-type bonds has one).\n")
    d = np.load(R / "dft.npz", allow_pickle=True)
    n_by_type = {}
    for k in d.files:
        n_by_type[k.split("|")[0]] = n_by_type.get(k.split("|")[0], 0) + 1
    mol_bonds = {}
    for n in mols:
        s = d[SEL[n]["scan"]].item(); ok = np.isfinite(s["E"]); i = int(np.argmin(s["E"][ok]))
        mol_bonds[n] = bonds_of(s["numbers"], s["positions"][ok][i])
    for (m, st), r in sorted(res.items(), key=lambda x: (list(FLAGKEY).index(x[0][0]), x[0][1])):
        T = STAGES[st]
        rate_t = {t: sum(1 for f in FL[FLAGKEY[m]] if f["scan"].split("|")[0] == t and f["side"] == "compress" and f["T_min"] <= T) / n_by_type[t]
                  for t in SCANNED_TYPES}
        risk = {n: 1 - np.prod([1 - rate_t[b] for b in mol_bonds[n] if b in rate_t]) for n in mols}
        y = {n: sum(x["guard"] >= 0 for x in r[n]) for n in mols}
        if sum(y.values()) == 0 or len(set(risk.values())) == 1:
            H(f"- {SHORT[m]} {st}: {'no blow-ups' if sum(y.values()) == 0 else 'no variation in risk'}; per-type rates "
              + ", ".join(f"{t} {100 * v:.0f}%" for t, v in rate_t.items() if v > 0) + ("" if any(rate_t.values()) else "all 0"))
            continue
        x_, y_ = np.array([risk[n] for n in mols]), np.array([y[n] > 0 for n in mols])
        auc = np.mean([(a > b) + 0.5 * (a == b) for a in x_[y_] for b in x_[~y_]]) if y_.any() and (~y_).any() else float("nan")
        H(f"- {SHORT[m]} {st}: per-type compression-defect rates " + ", ".join(f"{t} {100 * v:.0f}%" for t, v in rate_t.items() if v > 0)
          + f". Molecule risk vs seeds blown: Spearman {spearmanr(x_, [y[n] for n in mols])[0]:+.2f}; AUC for any blow-up {auc:.2f} "
          f"(0.5 = chance); mean risk of blown molecules {x_[y_].mean():.2f}, of others {x_[~y_].mean():.2f}. "
          f"Single-scan flag alone: AUC {np.mean([(a > b) + 0.5 * (a == b) for a in np.array([bool(flags(m, n, T, 'compress')) for n in mols])[y_] for b in np.array([bool(flags(m, n, T, 'compress')) for n in mols])[~y_]]):.2f}.")
        H("  - molecules, risk / seeds blown: " + ", ".join(f"{n} {risk[n]:.2f}/{y[n]}" for n in sorted(mols, key=lambda n: -risk[n])))
    text = "\n".join(L)
    (MD / "md_score.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
