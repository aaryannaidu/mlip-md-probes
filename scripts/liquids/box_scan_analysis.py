"""Analyse the box-volume scan (box_volume_scan.py outputs in results/box_scan/) against the 16 liquid
runs (results/liquids/). No GPU.

Per (builder, set, liquid, model): energy per molecule, cohesive energy U_coh(V) = E/N_mol - E_monomer(own
relaxation), virial pressure P_vir(V) and the volume where the pressure crosses zero under several
conventions for the thermal term (none = inherent-structure pressure; N_mol kT/V; N_atoms kT/V; and, for the
static set, the approximate experimental thermal pressure gamma_V T). Scores the pre-registered tests and
writes results/box_scan/box_scan_summary.md and box_scan_<liquid>.png.

Usage: uv run --with numpy --with scipy --with matplotlib python scripts/liquids/box_scan_analysis.py [--quick] [--builders orbmol_v2 mace_omol]
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
B = R / "box_scan"
FIG = B
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
MD_MODELS = ["uma_s", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}
COLOR = {"uma_s": "C0", "esen_sm_cons": "C1", "orbmol_v2": "C2", "mace_omol": "C3", "mace_polar": "C4"}
KB = 8.617333e-5                 # eV/K
EV_A3_TO_BAR = 1.602176634e6
HVAP_EXP = {"water": 44.0, "methanol": 37.6, "acetonitrile": 33.2, "carbon_tetrachloride": 32.4}
# Approximate experimental thermal pressure coefficients (dP/dT)_V = alpha_p / kappa_T at 298 K, bar/K
# (handbook alpha_p and kappa_T; used only for the exploratory "0 K + gamma_V T" convention).
GAMMA_V = {"water": 5.7, "methanol": 9.4, "acetonitrile": 12.8, "carbon_tetrachloride": 11.6}
EV_TO_KJ = 96.4853


def load_obj(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k].item() for k in d}


def md_runs():
    out = {}
    for m in MD_MODELS:
        for liq in LIQUIDS:
            p = R / "liquids" / m / liq / "summary.json"
            if p.exists():
                s = json.load(open(p))
                s["dU"] = s["U_gas_eV"] - s["U_liq_eV_per_mol"]          # eV/molecule, positive
                out[(liq, m)] = s
    return out


def zero_crossing(f, P):
    """Volume ratio where a cubic fit of P(f) crosses zero, nearest to f = 1; flagged '*' if outside the data."""
    order = min(3, len(f) - 1)
    c = np.polyfit(f, P, order)
    roots = np.roots(c)
    real = np.array([r.real for r in roots if abs(r.imag) < 1e-6 and 0.3 < r.real < 2.5])
    if len(real) == 0:
        return float("nan"), "*"
    # prefer a root inside the sampled range where the fitted P actually changes sign
    inside = real[(real >= f.min()) & (real <= f.max())]
    pick = inside[np.argmin(np.abs(inside - 1))] if len(inside) else real[np.argmin(np.abs(real - 1))]
    return float(pick), "" if len(inside) else "*"


def collect(builder, which, quick):
    D = B / builder
    suffix = "_quick" if quick else ""
    boxes = load_obj(D / f"{which}_boxes{suffix}.npz")
    data = {}
    for m in MODELS:
        p = D / f"{m}_{which}{suffix}.npz"
        if not p.exists():
            continue
        res = load_obj(p)
        mono = json.load(open(D / f"{m}_monomer.json")) if (D / f"{m}_monomer.json").exists() else {}
        for key, r in res.items():
            liq, seed, f = key.split("|"); seed, f = int(seed), float(f)
            meta = boxes[f"{liq}|symbols"]
            n_at = len(meta["symbols"]); n_mol = n_at // meta["n_per_mol"]; T = meta["T_K"]
            if which == "static":
                V = float(np.linalg.det(boxes[key]["cell"])); E = r["E"]; S = r["stress"]
                p_vir = -np.trace(S) / 3 * EV_A3_TO_BAR
                frms = float(np.sqrt(np.mean(np.sum(r["forces"].astype(float) ** 2, axis=1))))
                fmax = float(np.linalg.norm(r["forces"].astype(float), axis=1).max())
            else:
                V = float(np.mean([np.linalg.det(c) for c in boxes[key]["cells"]])); E = float(np.mean(r["E"]))
                p_vir = float(np.mean([-np.trace(S) / 3 for S in r["stress"]]) * EV_A3_TO_BAR)
                frms, fmax = float("nan"), float("nan")
            e_own = mono.get(liq, {}).get("E_own", float("nan")); e_common = mono.get(liq, {}).get("E_common", float("nan"))
            data[(liq, m, seed, f)] = dict(V=V, E=E, E_mol=E / n_mol, U_coh=E / n_mol - e_own, U_coh_common=E / n_mol - e_common,
                                           P_vir=p_vir, P_kin_at=n_at * KB * T / V * EV_A3_TO_BAR, P_kin_mol=n_mol * KB * T / V * EV_A3_TO_BAR,
                                           F_rms=frms, F_max=fmax, n_mol=n_mol, n_at=n_at, T=T, rho_exp=meta["rho_exp"],
                                           P_sd=float(np.std([-np.trace(S) / 3 for S in r["stress"]]) * EV_A3_TO_BAR) if which == "thermal" else 0.0)
    return data, boxes


def curves(data, liq, m):
    """Seed-averaged curves over the volume ratio f."""
    keys = sorted({(s, f) for (l, mm, s, f) in data if l == liq and mm == m})
    fs = sorted({f for _, f in keys})
    out = {"f": np.array(fs)}
    for q in ("E", "E_mol", "U_coh", "U_coh_common", "P_vir", "P_kin_at", "P_kin_mol", "V", "F_rms", "P_sd"):
        out[q] = np.array([np.mean([data[(liq, m, s, f)][q] for s, ff in keys if ff == f]) for f in fs])
    out["n_seeds"] = len({s for s, _ in keys})
    first = data[(liq, m) + keys[0]]
    out["rho_exp"], out["T"], out["n_mol"] = first["rho_exp"], first["T"], first["n_mol"]
    return out


def at_one(c, q):
    i = int(np.argmin(np.abs(c["f"] - 1.0)))
    return float(c[q][i])


def analyse(builder, which, quick, md, lines, builder_results):
    data, boxes = collect(builder, which, quick)
    if not data:
        lines.append(f"\n(no data for builder {builder}, set {which})"); return
    models = [m for m in MODELS if any(k[1] == m for k in data)]
    H = lambda s: lines.append(s)
    H(f"\n## Builder {SHORT.get(builder, builder)}, {which} configurations ({'quick' if quick else 'full'})\n")
    C = {(liq, m): curves(data, liq, m) for liq in LIQUIDS for m in models if any(k[0] == liq and k[1] == m for k in data)}
    liqs = [l for l in LIQUIDS if any(k[0] == l for k in C)]

    # ---- A. cohesive energy at V_exp vs the MD liquid-gas energy difference
    H("### A. Cohesive energy at V_exp, U_coh = E/N_mol - E_monomer(own minimum), eV/molecule; MD: dU = U_gas - U_liq/N\n")
    if which == "thermal":
        H("(Thermal frames carry the liquid's thermal intramolecular energy while the monomer reference is a 0 K minimum, so "
          "these U_coh values sit above the MD dU by roughly the gas-phase thermal energy; only the model-to-model differences "
          "are comparable. The static set compares minimum with minimum and is self-consistent.)\n")
    H("| liquid | " + " | ".join(SHORT[m] for m in models) + " | MD dU (" + ", ".join(SHORT[m] for m in MD_MODELS) + ") |")
    H("|---|" + "---|" * (len(models) + 1))
    uc, dU = {}, {}
    for liq in liqs:
        row = []
        for m in models:
            if (liq, m) in C:
                uc[(liq, m)] = at_one(C[(liq, m)], "U_coh"); row.append(f"{uc[(liq, m)]:+.3f}")
            else:
                row.append("–")
        mdv = []
        for m in MD_MODELS:
            if (liq, m) in md:
                dU[(liq, m)] = md[(liq, m)]["dU"]; mdv.append(f"{dU[(liq, m)]:.3f}")
        H(f"| {liq} | " + " | ".join(row) + " | " + ", ".join(mdv) + " |")
    H("\nDeviation of each model from the median of the other four (eV/molecule), same quantity:\n")
    H("| liquid | " + " | ".join(SHORT[m] for m in models) + " |")
    H("|---|" + "---|" * len(models))
    dev = {}
    for liq in liqs:
        row = []
        for m in models:
            others = [uc[(liq, o)] for o in models if o != m and (liq, o) in uc]
            if (liq, m) in uc and others:
                dev[(liq, m)] = uc[(liq, m)] - float(np.median(others)); row.append(f"{dev[(liq, m)]:+.3f}")
            else:
                row.append("–")
        H(f"| {liq} | " + " | ".join(row) + " |")
    pairs = [(liq, m) for liq in liqs for m in MD_MODELS if (liq, m) in uc and (liq, m) in dU]
    if len(pairs) >= 6:
        x = np.array([-uc[k] for k in pairs]); y = np.array([dU[k] for k in pairs])
        xc = x - np.array([np.mean([-uc[(k[0], o)] for o in MD_MODELS if (k[0], o) in uc]) for k in pairs])
        yc = y - np.array([np.mean([dU[(k[0], o)] for o in MD_MODELS if (k[0], o) in dU]) for k in pairs])
        slope = np.polyfit(xc, yc, 1)[0] if np.ptp(xc) > 1e-9 else float("nan")
        H(f"\n- Over {len(pairs)} (liquid, model) pairs: Spearman(-U_coh, dU_MD) raw {spearmanr(x, y)[0]:+.2f}; "
          f"after removing per-liquid means {spearmanr(xc, yc)[0]:+.2f}, slope {slope:.2f} (1 = same model differences as the MD).")
        H(f"- Offset -U_coh - dU_MD (static minimum vs 298 K liquid): mean {np.mean(x - y):+.3f} eV/molecule, range {np.min(x - y):+.3f} to {np.max(x - y):+.3f}.")
        per = []
        for liq in liqs:
            ks = [k for k in pairs if k[0] == liq]
            if len(ks) >= 3:
                per.append(f"{liq} {spearmanr([-uc[k] for k in ks], [dU[k] for k in ks])[0]:+.2f}")
        H("- Within-liquid rank agreement (n = 4 each): " + ", ".join(per))
        H(f"- Pre-registered test 2 (ranking >= 0.7 after centering): {'PASS' if spearmanr(xc, yc)[0] >= 0.7 else 'FAIL'}")
    # Enthalpy of vaporisation implied by the static cohesive energy, no thermal correction: -U_coh + RT
    if uc:
        H("\nImplied enthalpy of vaporisation, kJ/mol: -U_coh x 96.485 + RT (no thermal correction) | MD dHvap | experiment\n")
        H("| liquid | " + " | ".join(SHORT[m] for m in models) + " | MD (" + ", ".join(SHORT[m] for m in MD_MODELS) + ") | exp |")
        H("|---|" + "---|" * (len(models) + 2))
        errs_scan, errs_md = [], []
        for liq in liqs:
            T = next(c for (l, _), c in C.items() if l == liq)["T"]
            row = []
            for m in models:
                if (liq, m) in uc:
                    h = -uc[(liq, m)] * EV_TO_KJ + 0.0083145 * T
                    row.append(f"{h:.1f}")
                    if (liq, m) in md:
                        errs_scan.append(100 * (h / HVAP_EXP[liq] - 1)); errs_md.append(100 * (md[(liq, m)]["dHvap_kJ_mol"] / HVAP_EXP[liq] - 1))
                else:
                    row.append("–")
            mdv = ", ".join(f"{md[(liq, m)]['dHvap_kJ_mol']:.1f}" for m in MD_MODELS if (liq, m) in md)
            H(f"| {liq} | " + " | ".join(row) + f" | {mdv} | {HVAP_EXP[liq]:.1f} |")
        if errs_scan:
            H(f"\n- Error vs experiment over the {len(errs_scan)} MD pairs: scan mean |err| {np.mean(np.abs(errs_scan)):.1f}% (MD {np.mean(np.abs(errs_md)):.1f}%); "
              f"scan minus MD, same pair: mean {np.mean(np.array(errs_scan) - np.array(errs_md)):+.1f} points, sd {np.std(np.array(errs_scan) - np.array(errs_md)):.1f}.")
    if all((("carbon_tetrachloride", m) in dev) for m in models):
        mace = [dev[("carbon_tetrachloride", m)] for m in ("mace_omol", "mace_polar")]
        rest = [dev[("carbon_tetrachloride", m)] for m in models if not m.startswith("mace")]
        gap = max(mace) - min(rest)
        H(f"- CCl4 gap (most-cohesive non-MACE minus least-cohesive MACE deviation): MACE {mace[0]:+.3f}/{mace[1]:+.3f}, rest "
          f"{min(rest):+.3f}..{max(rest):+.3f}; MACE below the rest by >= 0.08: {'PASS' if all(d <= min(rest) - 0.08 for d in mace) else 'FAIL'}")
        for liq in ("water", "methanol"):
            if all((liq, m) in dev for m in models):
                spread = max(abs(dev[(liq, m)]) for m in models)
                H(f"- {liq}: largest |deviation| {spread:.3f} eV/molecule ({'within' if spread <= 0.02 else 'beyond'} the pre-registered 0.02)")

    # ---- B. pressure at V_exp
    H("\n### B. Pressure at V_exp (bar): virial only, and with the atomic kinetic term N_at kT/V (the convention of liquid_committee.py)\n")
    H("| liquid | term | " + " | ".join(SHORT[m] for m in models) + " |")
    H("|---|---|" + "---|" * len(models))
    P1 = {}
    for liq in liqs:
        for term in ("P_vir", "P_tot"):
            row = []
            for m in models:
                if (liq, m) in C:
                    c = C[(liq, m)]
                    v = at_one(c, "P_vir") + (at_one(c, "P_kin_at") if term == "P_tot" else 0.0)
                    if term == "P_tot":
                        P1[(liq, m)] = v
                    sd = at_one(c, "P_sd")
                    row.append(f"{v:+.0f}" + (f" ±{sd / np.sqrt(10 * c['n_seeds']):.0f}" if sd > 0 else ""))
                else:
                    row.append("–")
            H(f"| {liq} | {'virial' if term == 'P_vir' else '+N_at kT/V'} | " + " | ".join(row) + " |")
    pairs = [(liq, m) for liq in liqs for m in MD_MODELS if (liq, m) in P1 and (liq, m) in md]
    if len(pairs) >= 6:
        p = np.array([P1[k] for k in pairs]); d = np.array([md[k]["rho_mean"] - md[k]["rho_exp"] for k in pairs])
        hits = int(np.sum((p < 0) == (d > 0)))
        pc = p - np.array([np.mean([P1[(k[0], o)] for o in MD_MODELS if (k[0], o) in P1]) for k in pairs])
        dc = d - np.array([np.mean([md[(k[0], o)]["rho_mean"] - md[(k[0], o)]["rho_exp"] for o in MD_MODELS if (k[0], o) in md]) for k in pairs])
        H(f"\n- Sign of P(V_exp) (+N_at kT/V) vs sign of the NPT density error: {hits}/{len(pairs)} "
          f"(liquid_committee.py with the models' own MD frames: 16/16). Spearman(P, rho_NPT - rho_exp) raw {spearmanr(p, d)[0]:+.2f}, "
          f"after removing per-liquid means {spearmanr(pc, dc)[0]:+.2f} (liquid_committee.py: -0.69).")
        per = []
        for liq in liqs:
            ks = [k for k in pairs if k[0] == liq]
            if len(ks) >= 3:
                per.append(f"{liq} {spearmanr([P1[k] for k in ks], [md[k]['rho_mean'] for k in ks])[0]:+.2f}")
        H("- Within-liquid Spearman(P at V_exp, rho_NPT) (expected -1): " + ", ".join(per))
        # Post hoc: only pairs whose NPT density differs from the liquid's 4-model mean by more than the MD noise (0.015 g/cm3)
        res_ = [(k, pc[i], dc[i]) for i, k in enumerate(pairs) if abs(dc[i]) > 0.015]
        if len(res_) >= 4:
            agree = sum((x < 0) == (y > 0) for _, x, y in res_)
            H(f"- Post hoc, resolvable pairs only (|rho_NPT - liquid mean| > 0.015, n = {len(res_)}: "
              + ", ".join(f"{SHORT[k[1]]}/{k[0][:6]}" for k, _, _ in res_) + f"): deviation signs opposite in {agree}/{len(res_)}; "
              f"Spearman {spearmanr([x for _, x, _ in res_], [y for _, _, y in res_])[0]:+.2f}.")

    # ---- C. zero-pressure volume and predicted density
    H("\n### C. Zero-pressure volume: V0/V_exp from a cubic fit of P(V), and the implied density vs the NPT density\n")
    convs = [("virial", lambda c, liq: c["P_vir"]),
             ("+N_mol kT/V", lambda c, liq: c["P_vir"] + c["P_kin_mol"]),
             ("+N_at kT/V", lambda c, liq: c["P_vir"] + c["P_kin_at"])]
    if which == "static":
        convs.append(("+gamma_V T (approx. exp. thermal pressure)", lambda c, liq: c["P_vir"] + GAMMA_V[liq] * c["T"]))
    rho_pred = {}
    for conv, fn in convs:
        H(f"\n**Convention: {conv}** ('*' = crossing outside the sampled volumes, extrapolated)\n")
        H("| liquid | rho_exp | " + " | ".join(SHORT[m] for m in models) + " | NPT (" + ", ".join(SHORT[m] for m in MD_MODELS) + ") |")
        H("|---|---|" + "---|" * (len(models) + 1))
        for liq in liqs:
            row = []
            for m in models:
                if (liq, m) in C:
                    c = C[(liq, m)]
                    f0, flag = zero_crossing(c["f"], fn(c, liq))
                    rho = c["rho_exp"] / f0 if np.isfinite(f0) else float("nan")
                    rho_pred[(conv, liq, m)] = rho
                    row.append(f"{rho:.3f}{flag} (f0 {f0:.2f})" if np.isfinite(rho) else "none")
                else:
                    row.append("–")
            npt = ", ".join(f"{md[(liq, m)]['rho_mean']:.3f}" for m in MD_MODELS if (liq, m) in md)
            H(f"| {liq} | {next(c for (l, _), c in C.items() if l == liq)['rho_exp']:.3f} | " + " | ".join(row) + f" | {npt} |")
        pairs = [(liq, m) for liq in liqs for m in MD_MODELS if (conv, liq, m) in rho_pred and np.isfinite(rho_pred[(conv, liq, m)]) and (liq, m) in md]
        if len(pairs) >= 6:
            rp = np.array([rho_pred[(conv, k[0], k[1])] for k in pairs]); rn = np.array([md[k]["rho_mean"] for k in pairs])
            re_ = np.array([md[k]["rho_exp"] for k in pairs])
            hits = int(np.sum(np.sign(rp - re_) == np.sign(rn - re_)))
            rpc = rp - np.array([np.mean([rho_pred[(conv, k[0], o)] for o in MD_MODELS if (conv, k[0], o) in rho_pred]) for k in pairs])
            rnc = rn - np.array([np.mean([md[(k[0], o)]["rho_mean"] for o in MD_MODELS if (k[0], o) in md]) for k in pairs])
            per = []
            for liq in liqs:
                ks = [k for k in pairs if k[0] == liq]
                if len(ks) >= 3:
                    per.append(f"{liq} {spearmanr([rho_pred[(conv, k[0], k[1])] for k in ks], [md[k]['rho_mean'] for k in ks])[0]:+.2f}")
            H(f"\n- Direction of the density error right in {hits}/{len(pairs)}; mean rho_pred - rho_NPT {np.mean(rp - rn):+.3f} g/cm3 "
              f"(sd {np.std(rp - rn):.3f}); Spearman after removing per-liquid means {spearmanr(rpc, rnc)[0]:+.2f}; within liquid: " + ", ".join(per))
            H(f"- Pre-registered test 1 (ranking >= 0.7 and direction >= 14/16): ranking {'PASS' if spearmanr(rpc, rnc)[0] >= 0.7 else 'FAIL'}, "
              f"direction {'PASS' if hits >= 14 and len(pairs) == 16 else 'FAIL' if len(pairs) == 16 else 'n/a'}")

    # ---- D. energy-stress consistency and residual forces (static only)
    if which == "static":
        H("\n### D. Checks: energy-stress consistency, ratio (-dE/dV) / P_vir at V_exp and its median over |V/V_exp - 1| >= 0.05; "
          "F_rms = RMS force of the model on the builder's minimum at V_exp (eV/A)\n")
        H("| liquid | " + " | ".join(SHORT[m] for m in models) + " |")
        H("|---|" + "---|" * len(models))
        for liq in liqs:
            row = []
            for m in models:
                if (liq, m) in C:
                    c = C[(liq, m)]
                    order = np.argsort(c["V"])
                    f, pv = c["f"][order], c["P_vir"][order]
                    pE = -np.gradient(c["E"][order], c["V"][order]) * EV_A3_TO_BAR
                    i1 = int(np.argmin(np.abs(f - 1)))
                    r1 = pE[i1] / pv[i1] if abs(pv[i1]) > 500 else float("nan")
                    far = (np.abs(f - 1) >= 0.05) & (np.abs(pv) > 2000)
                    rfar = float(np.median(pE[far] / pv[far])) if far.any() else float("nan")
                    row.append(f"{r1:.2f} / {rfar:.2f}; F_rms {at_one(c, 'F_rms'):.3f}")
                else:
                    row.append("–")
            H(f"| {liq} | " + " | ".join(row) + " |")
        H("\n(At V_exp, the best-converged structure, the ratio should be ~1. Away from it the strain-and-minimise path is softer than "
          "the virial for every model alike, the non-affine relaxation of a glassy box, so the far ratio is a property of the "
          "protocol, not of a model; an outlier model would show up as a different ratio. MACE energies on the CCl4 box are "
          "quantised at 0.5 eV (float32 of a -6.1e6 eV total), which adds noise to the far ratio only.)")
    builder_results[(builder, which)] = dict(uc=uc, dev=dev, P1=P1, rho_pred=rho_pred, C=C, models=models)
    return builder_results


def figures(builder_results, md, quick):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    sets = [k for k in builder_results if k[0] == "orbmol_v2"] or list(builder_results)
    for liq in LIQUIDS:
        rows = [k for k in sets if any(kk[0] == liq for kk in builder_results[k]["C"])]
        if not rows:
            continue
        fig, axes = plt.subplots(len(rows), 2, figsize=(11, 3.8 * len(rows)), squeeze=False)
        for r, key in enumerate(rows):
            res = builder_results[key]
            for m in res["models"]:
                if (liq, m) not in res["C"]:
                    continue
                c = res["C"][(liq, m)]
                axes[r, 0].plot(c["f"], c["U_coh"], "o-", ms=3, color=COLOR[m], label=SHORT[m])
                P = c["P_vir"] + c["P_kin_at"]
                axes[r, 1].plot(c["f"], P / 1e3, "o-", ms=3, color=COLOR[m], label=SHORT[m])
                if (liq, m) in md:
                    f_npt = md[(liq, m)]["rho_exp"] / md[(liq, m)]["rho_mean"]
                    axes[r, 1].axvline(f_npt, color=COLOR[m], ls="--", lw=0.8)
                    axes[r, 0].axhline(-md[(liq, m)]["dU"], color=COLOR[m], ls=":", lw=0.8)
            for ax in axes[r]:
                ax.axvline(1.0, color="k", lw=0.6)
                ax.set_xlabel("V / V_exp")
            axes[r, 1].axhline(0, color="k", lw=0.6)
            axes[r, 0].set_ylabel("U_coh (eV/molecule)")
            axes[r, 1].set_ylabel("P + N_at kT/V (kbar)")
            axes[r, 0].set_title(f"{liq}: {key[1]} configurations, builder {SHORT[key[0]]} (dotted: -dU from each model's MD)", fontsize=9)
            axes[r, 1].set_title("pressure (dashed: V/V_exp of each model's NPT density)", fontsize=9)
            axes[r, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"box_scan_{liq}{'_quick' if quick else ''}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--builders", nargs="*", default=["orbmol_v2", "mace_omol"])
    a = ap.parse_args()
    md = md_runs()
    lines = ["# Box-volume scan vs the liquid runs", ""]
    lines.append(f"MD reference: {len(md)} (liquid, model) runs. Conventions: U_coh and P are seed averages; "
                 "the monomer reference is each model's own FIRE minimum from the builder-relaxed geometry.")
    results = {}
    for builder in a.builders:
        for which in ("static", "thermal"):
            suffix = "_quick" if a.quick else ""
            if (B / builder / f"{which}_boxes{suffix}.npz").exists():
                analyse(builder, which, a.quick, md, lines, results)
    # builder independence
    keys = [k for k in results if k[1] == "static"]
    if len(keys) == 2:
        r1, r2 = results[keys[0]], results[keys[1]]
        common = [k for k in r1["dev"] if k in r2["dev"] and np.isfinite(r1["dev"][k]) and np.isfinite(r2["dev"][k])]
        if len(common) >= 6:
            lines.append(f"\n## Builder independence ({SHORT[keys[0][0]]} vs {SHORT[keys[1][0]]} boxes, static)\n")
            lines.append(f"- U_coh deviation from the committee: Spearman {spearmanr([r1['dev'][k] for k in common], [r2['dev'][k] for k in common])[0]:+.2f} "
                         f"over {len(common)} pairs; max |difference| {max(abs(r1['dev'][k] - r2['dev'][k]) for k in common):.3f} eV/molecule.")
            common_p = [k for k in r1["P1"] if k in r2["P1"]]
            lines.append(f"- P at V_exp: Spearman {spearmanr([r1['P1'][k] for k in common_p], [r2['P1'][k] for k in common_p])[0]:+.2f}; "
                         f"max |difference| {max(abs(r1['P1'][k] - r2['P1'][k]) for k in common_p):.0f} bar.")
            for liq in LIQUIDS:
                ks = [k for k in common if k[0] == liq]
                if len(ks) >= 4:
                    s1 = spearmanr([r1["dev"][k] for k in ks], [r2["dev"][k] for k in ks])[0]
                    s2 = spearmanr([r1["P1"][k] for k in ks], [r2["P1"][k] for k in ks])[0]
                    lines.append(f"  - {liq}: rank agreement U_coh {s1:+.2f}, P {s2:+.2f}")
            lines.append("- Pre-registered test 3 (rankings unchanged): see the per-liquid rank agreements above (1.00 = identical order).")
    figures(results, md, a.quick)
    text = "\n".join(lines)
    out = B / ("box_scan_summary_quick.md" if a.quick else "box_scan_summary.md")
    out.write_text(text)
    print(text)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
