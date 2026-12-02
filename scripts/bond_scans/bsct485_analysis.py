"""Analysis of the 485 BSCT-SPICE scans (bsct485_scan.py outputs in results/bond_scans_485/).

A. BSCT's own metric (FSD, their formula and eps) and force MAE per model; MACE-OFF23-L against the published
   62.1 / 62.1 / 12.3 (full / compress / stretch), which validates the pipeline.
B. Accuracy against DFT inside thermal windows (points within 1 eV and 5 eV of the DFT minimum).
C. Committee deviation (a model vs the median of the other core models) against the true force error, per
   (scan, model): Spearman, and precision/recall of a fixed-percentile flag.
D. Reachable defects per model: an energy drop deeper than 0.1 eV met while squeezing or stretching, behind a
   barrier below kT ln(1e5) at 2,000 / 3,000 / 5,000 K. The same test on the DFT curves is the baseline.
   Writes flagged.json, from which bsct485_select.py picks the molecules for the stability-failure MD.

Needs results/bond_scans_485/dft.npz (bsct485_scan.py prepare). Writes bsct485_summary.md and flagged.json there.
Usage: uv run --with numpy --with scipy python scripts/bond_scans/bsct485_analysis.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "bond_scans_485"
CORE = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol_f64", "mace_polar_f64"]
EXTRA = ["mace_off_l_f64"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol_f64": "MACE-OMol", "mace_polar_f64": "MACE-POLAR",
         "mace_off_l_f64": "MACE-OFF23-L", "dft": "DFT"}
KB = 8.617333e-5
REACH = {T: KB * T * np.log(1e5) for T in (2000, 3000, 5000)}
HOLE = 0.1   # eV


def load(name):
    d = np.load(R / f"{name}.npz", allow_pickle=True)
    return {k: d[k].item() for k in d.files}


def fsd(pos, r, F, Fd, Ed, eps=1.0):
    """BSCT's Force Smoothness Deviation (bsct/_eval.py), full / compress / stretch."""
    eq = int(np.argmin(Ed))
    lr = np.log(np.clip(((F - Fd[eq]) ** 2).sum(axis=(1, 2)), eps ** 2, None)) - np.log(np.clip(((Fd - Fd[eq]) ** 2).sum(axis=(1, 2)), eps ** 2, None))
    md = lambda x, y: float(np.max(np.abs(np.diff(y) / np.diff(x)))) if len(x) > 1 else np.nan
    return md(r, lr), md(r[:eq + 1], lr[:eq + 1]), md(r[eq:], lr[eq:])


def drops(E, side):
    i0 = int(np.argmin(E))
    seq = range(i0 - 1, -1, -1) if side == "compress" else range(i0 + 1, len(E))
    top, best, barrier = E[i0], 0.0, 0.0
    for i in seq:
        if E[i] > top:
            top = E[i]
        elif top - E[i] > best:
            best, barrier = top - E[i], top - E[i0]
    return float(best), float(barrier)


def main():
    dft = load("dft")
    models = [m for m in CORE + EXTRA if (R / f"{m}.npz").exists()]
    core = [m for m in CORE if m in models]
    res = {m: load(m) for m in models}
    keys = sorted(dft)
    L = ["# 485 BSCT-SPICE scans: six models against DFT and against each other", "",
         f"Models: {', '.join(SHORT[m] for m in models)}; {len(keys)} scans. MACE models in float64."]
    H = L.append
    S = {}
    for k in keys:
        d = dft[k]; ok = np.isfinite(d["E"])
        r, Ed, Fd, pos = d["r"][ok], d["E"][ok], d["F"][ok], d["positions"][ok]
        eq = int(np.argmin(Ed)); rel_d = Ed - Ed[eq]
        w1, w5 = rel_d <= 1.0, rel_d <= 5.0
        S[k] = dict(bond=k.split("|")[0], n_at=len(d["numbers"]), r=r, w1=w1, w5=w5, eq=eq, Ed=Ed, hole={"dft": {s: drops(Ed, s) for s in ("compress", "stretch")}}, m={})
        for m in models:
            E, F = res[m][k]["E"][ok], res[m][k]["F"][ok].astype(float)
            S[k]["m"][m] = dict(fsd=fsd(pos, r, F, Fd, Ed), fmae=float(np.mean(np.abs(F - Fd))),
                                fmae1=float(np.mean(np.abs(F[w1] - Fd[w1]))), fmae5=float(np.mean(np.abs(F[w5] - Fd[w5]))),
                                emae1=float(np.mean(np.abs((E - E[eq])[w1] - rel_d[w1]))), F=F, E=E)
            S[k]["hole"][m] = {s: drops(E, s) for s in ("compress", "stretch")}

    H("\n## A. BSCT's FSD (mean over scans, Å⁻¹) and force MAE (eV/Å)\n")
    H("| model | FSD full | compress | stretch | force MAE, all points | within 5 eV | within 1 eV | energy MAE within 1 eV (meV) |")
    H("|---|---|---|---|---|---|---|---|")
    tab = {}
    for m in models:
        g = lambda f: float(np.nanmean([f(S[k]["m"][m]) for k in keys]))
        tab[m] = dict(full=g(lambda x: x["fsd"][0]), comp=g(lambda x: x["fsd"][1]), stre=g(lambda x: x["fsd"][2]), fmae=g(lambda x: x["fmae"]),
                      f5=g(lambda x: x["fmae5"]), f1=g(lambda x: x["fmae1"]), e1=1e3 * g(lambda x: x["emae1"]))
        t = tab[m]
        H(f"| {SHORT[m]} | {t['full']:.1f} | {t['comp']:.1f} | {t['stre']:.1f} | {t['fmae']:.3f} | {t['f5']:.4f} | {t['f1']:.4f} | {t['e1']:.1f} |")
    H("\nPublished by BSCT for 'MACE Large (4.7M), trained on SPICE': 62.1 / 62.1 / 12.3.")
    if len(core) >= 3:
        o = lambda q: [SHORT[m] for m in sorted(core, key=lambda m: tab[m][q])]
        H(f"\n- Core-model order by full FSD (best first): {', '.join(o('full'))}; by force MAE within 1 eV: {', '.join(o('f1'))}; within 5 eV: {', '.join(o('f5'))}.")
        H(f"- Spearman over the {len(core)} core models, FSD full vs force MAE within 1 eV: {spearmanr([tab[m]['full'] for m in core], [tab[m]['f1'] for m in core])[0]:+.2f}; "
          f"vs within 5 eV: {spearmanr([tab[m]['full'] for m in core], [tab[m]['f5'] for m in core])[0]:+.2f}; stretch FSD vs within 1 eV: "
          f"{spearmanr([tab[m]['stre'] for m in core], [tab[m]['f1'] for m in core])[0]:+.2f}.")
        per = [spearmanr([S[k]["m"][m]["fsd"][0] for k in keys], [S[k]["m"][m]["fmae1"] for k in keys])[0] for m in core]
        H("- Per scan, within a model: Spearman(FSD full, force MAE within 1 eV) " + ", ".join(f"{SHORT[m]} {x:+.2f}" for m, x in zip(core, per)) + ".")

    if len(core) >= 3:
        H("\n## C. Committee deviation vs true force error, per (scan, model), core models, points within 1 eV of the DFT minimum\n")
        dev, err, who = [], [], []
        for k in keys:
            w = S[k]["w1"]
            for m in core:
                med = np.median(np.stack([S[k]["m"][o]["F"][w] for o in core if o != m]), axis=0)
                dev.append(float(np.mean(np.abs(S[k]["m"][m]["F"][w] - med)))); err.append(S[k]["m"][m]["fmae1"]); who.append(m)
        dev, err, who = np.array(dev), np.array(err), np.array(who)
        H(f"- Spearman(committee deviation, true force MAE) over {len(dev)} pairs: {spearmanr(dev, err)[0]:+.2f}; per model: "
          + ", ".join(f"{SHORT[m]} {spearmanr(dev[who == m], err[who == m])[0]:+.2f}" for m in core) + ".")
        for q in (80, 90):
            td, te = np.percentile(dev, q), np.percentile(err, q)
            tp = int(np.sum((dev > td) & (err > te))); fp = int(np.sum((dev > td) & (err <= te))); fn = int(np.sum((dev <= td) & (err > te)))
            H(f"- Flag = deviation above its {q}th percentile ({1e3 * td:.0f} meV/Å); bad = true error above its {q}th percentile ({1e3 * te:.0f} meV/Å): "
              f"precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f} (chance {1 - q / 100:.2f}).")
        H("- Mean committee deviation per model (meV/Å): " + ", ".join(f"{SHORT[m]} {1e3 * dev[who == m].mean():.0f}" for m in core)
          + "; mean true error: " + ", ".join(f"{SHORT[m]} {1e3 * err[who == m].mean():.0f}" for m in core) + ".")

    H("\n## D. Reachable defects (drop > 0.1 eV behind a barrier below kT ln 1e5), number of scans out of 485\n")
    H("| model | 2,000 K (2.0 eV) compress / stretch | 3,000 K (3.0 eV) | 5,000 K (5.0 eV) | any drop > 0.1 eV, any barrier | deepest reachable at 5,000 K |")
    H("|---|---|---|---|---|---|")
    flagged = {}
    for m in ["dft"] + models:
        cells, deepest = [], (0.0, "")
        for T, er in REACH.items():
            c = sum(1 for k in keys if S[k]["hole"][m]["compress"][0] > HOLE and S[k]["hole"][m]["compress"][1] < er)
            s = sum(1 for k in keys if S[k]["hole"][m]["stretch"][0] > HOLE and S[k]["hole"][m]["stretch"][1] < er)
            cells.append(f"{c} / {s}")
        anyd = sum(1 for k in keys if max(S[k]["hole"][m]["compress"][0], S[k]["hole"][m]["stretch"][0]) > HOLE)
        flagged[m] = []
        for k in keys:
            for side in ("compress", "stretch"):
                depth, bar = S[k]["hole"][m][side]
                if depth > HOLE and bar < REACH[5000]:
                    T_min = next(T for T, er in REACH.items() if bar < er)
                    dft_depth, dft_bar = S[k]["hole"]["dft"][side]
                    flagged[m].append(dict(scan=k, side=side, depth=depth, barrier=bar, T_min=T_min, n_at=S[k]["n_at"],
                                           dft_depth=dft_depth, dft_barrier=dft_bar))
                    if depth > deepest[0]:
                        deepest = (depth, f"{k} {side}, barrier {bar:.2f} eV")
        H(f"| {SHORT[m]} | {cells[0]} | {cells[1]} | {cells[2]} | {anyd} | {deepest[0]:.2f} eV ({deepest[1]}) |" if deepest[0] else f"| {SHORT[m]} | {cells[0]} | {cells[1]} | {cells[2]} | {anyd} | none |")
    H("\nModel-only defects (the DFT curve has no drop > 0.1 eV on that side of that scan), reachable at 5,000 K:")
    for m in models:
        own = [f for f in flagged[m] if f["dft_depth"] <= HOLE]
        H(f"- {SHORT[m]}: {len(own)} (of which reachable at 2,000 K: {sum(f['T_min'] == 2000 for f in own)}, at 3,000 K: {sum(f['T_min'] <= 3000 for f in own)})"
          + ("; largest: " + ", ".join(f"{f['scan']} {f['side']} {f['depth']:.2f} eV behind {f['barrier']:.2f}" for f in sorted(own, key=lambda f: -f['depth'])[:3]) if own else ""))
    json.dump(flagged, open(R / "flagged.json", "w"), indent=1)
    text = "\n".join(L)
    (R / "bsct485_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
