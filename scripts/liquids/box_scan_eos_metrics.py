"""Reference-free equation-of-state metrics for the box-volume scans, the condensed-phase counterpart of
the bond-scan metrics: shape against a standard curve, smoothness, energy-stress consistency, holes,
thermal reachability, physical ranges from tabulated scalars, reproducibility and committee deviation.
Static sets only (minimised structures). No GPU.

Standard curve: third-order Birch-Murnaghan (BM3) fitted to E(V) and, separately, to the virial P(V)
(the quantity a barostat uses). Fit window 0.70-1.15 V_exp (the tension tail beyond is cavitation
physics, outside the EOS form).

Usage: uv run --with numpy --with scipy --with matplotlib python scripts/liquids/box_scan_eos_metrics.py
Writes results/box_scan/box_scan_eos_metrics.md and box_scan_eos*.png.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
B = R / "box_scan"
FIG = B
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}
COLOR = {"uma_s": "C0", "esen_sm_cons": "C1", "orbmol_v2": "C2", "mace_omol": "C3", "mace_polar": "C4"}
KB = 8.617333e-5
EV_A3_TO_BAR = 1.602176634e6
EV_A3_TO_GPA = 160.2176634
EV_TO_KJ = 96.4853
FIT_WINDOW = (0.70, 1.15)
# Tabulated experimental scalars at 298 K (handbook values, approximate): enthalpy of vaporisation (kJ/mol),
# isothermal bulk modulus (GPa). These are the "textbook frequency" equivalents: cheap scalars, not simulations.
HVAP_EXP = {"water": 44.0, "methanol": 37.6, "acetonitrile": 33.2, "carbon_tetrachloride": 32.4}
B_EXP_GPA = {"water": 2.18, "methanol": 0.79, "acetonitrile": 0.93, "carbon_tetrachloride": 0.95}


def load_obj(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k].item() for k in d}


def bm3_E(V, E0, V0, B0, Bp):
    x = (V0 / V) ** (2 / 3)
    return E0 + 9 * V0 * B0 / 16 * ((x - 1) ** 3 * Bp + (x - 1) ** 2 * (6 - 4 * x))


def bm3_P(V, V0, B0, Bp):
    x = V0 / V
    return 1.5 * B0 * (x ** (7 / 3) - x ** (5 / 3)) * (1 + 0.75 * (Bp - 4) * (x ** (2 / 3) - 1))


def fit_E(V, E, V_exp):
    i = int(np.argmin(E))
    p0 = [E[i], V[i], 0.01, 6.0]
    lo = [E.min() - 50, 0.5 * V_exp, 1e-4, 1.0]; hi = [E.max() + 50, 1.5 * V_exp, 0.2, 25.0]
    p, _ = curve_fit(bm3_E, V, E, p0=p0, bounds=(lo, hi), maxfev=20000)
    return p, E - bm3_E(V, *p)


def fit_P(V, P, V_exp):
    # P in eV/A^3; initial V0 from the sign change
    s = np.sign(P); j = np.where(np.diff(s[np.argsort(V)]) != 0)[0]
    V0 = float(np.sort(V)[j[0]]) if len(j) else V_exp * 0.9
    p0 = [V0, 0.01, 6.0]
    p, _ = curve_fit(bm3_P, V, P, p0=p0, bounds=([0.5 * V_exp, 1e-4, 1.0], [1.5 * V_exp, 0.2, 25.0]), maxfev=20000)
    return p, P - bm3_P(V, *p)


def curves(builder):
    boxes = load_obj(B / builder / "static_boxes.npz")
    out = {}
    for m in MODELS:
        p = B / builder / f"{m}_static.npz"
        if not p.exists():
            continue
        res = load_obj(p)
        mono = json.load(open(B / builder / f"{m}_monomer.json"))
        for liq in LIQUIDS:
            meta = boxes[f"{liq}|symbols"]
            n_mol = len(meta["symbols"]) // meta["n_per_mol"]
            seeds = sorted({int(k.split("|")[1]) for k in res if k.startswith(liq + "|")})
            for s in seeds:
                keys = sorted([k for k in res if k.startswith(f"{liq}|{s}|")], key=lambda k: float(k.split("|")[2]))
                f = np.array([float(k.split("|")[2]) for k in keys])
                V = np.array([np.linalg.det(boxes[k]["cell"]) for k in keys])
                E = np.array([res[k]["E"] for k in keys])
                P = np.array([-np.trace(res[k]["stress"]) / 3 for k in keys])          # eV/A^3
                out[(liq, m, s)] = dict(f=f, V=V, E=E, P=P, n_mol=n_mol, T=meta["T_K"], rho_exp=meta["rho_exp"],
                                        V_exp=float(V[np.argmin(np.abs(f - 1))]), E_mono=mono[liq]["E_own"],
                                        mass=meta["mass_amu"])
    return out


def analyse_one(c):
    """All single-curve metrics for one (liquid, model, seed) static scan."""
    f, V, E, P, n = c["f"], c["V"], c["E"], c["P"], c["n_mol"]
    w = (f >= FIT_WINDOW[0]) & (f <= FIT_WINDOW[1])
    pE, rE = fit_E(V[w], E[w], c["V_exp"])
    pP, rP = fit_P(V[w], P[w], c["V_exp"])
    E0, V0E, B0E, BpE = pE; V0P, B0P, BpP = pP
    # Smoothness: RMS residual from the standard curve (energy per molecule in meV; pressure in bar) and the
    # bond-scan-style roughness: RMS second difference of P relative to its range over the window.
    d2 = np.diff(P[w], 2)
    rough_P = float(np.sqrt(np.mean(d2 ** 2)) / (P[w].max() - P[w].min()))
    # Holes: on compression (f decreasing from 1.00) the pressure must rise; any drop is a soft spot.
    comp = np.argsort(-f)                      # from large f to small f
    fc, Pc, Ec = f[comp], P[comp], E[comp]
    cm = fc <= 1.0 + 1e-9
    dP = np.diff(Pc[cm])                        # step to the next smaller volume: should be > 0
    hole_P = float(max(0.0, -dP.min()) * EV_A3_TO_BAR) if len(dP) else 0.0
    hole_f = float(fc[cm][1:][np.argmin(dP)]) if len(dP) else float("nan")
    # Energy: beyond its minimum on the compression side E must rise monotonically.
    i_min = int(np.argmin(Ec[cm]))
    dE = np.diff(Ec[cm][i_min:])
    hole_E = float(max(0.0, -dE.min()) / n * 1e3) if len(dE) else 0.0    # meV/molecule
    # Energy-stress consistency at the best-converged structure (V_exp): virial vs the slope of the fitted E(V).
    dEdV_fit = (bm3_E(c["V_exp"] * 1.001, *pE) - bm3_E(c["V_exp"] * 0.999, *pE)) / (0.002 * c["V_exp"])
    P_at_exp = float(P[np.argmin(np.abs(f - 1))])
    es_ratio = float(-dEdV_fit / P_at_exp) if abs(P_at_exp) > 1e-4 else float("nan")
    U_coh = float((E[np.argmin(np.abs(f - 1))] / n) - c["E_mono"])
    E_coh_fit = float(E0 / n - c["E_mono"])
    return dict(E0=E0, V0E=V0E, B0E=B0E * EV_A3_TO_GPA, BpE=BpE, resE=float(np.sqrt(np.mean(rE ** 2)) / n * 1e3),
                V0P=V0P, B0P=B0P * EV_A3_TO_GPA, BpP=BpP, resP=float(np.sqrt(np.mean(rP ** 2)) * EV_A3_TO_BAR),
                rough_P=rough_P, hole_P=hole_P, hole_f=hole_f, hole_E=hole_E, es_ratio=es_ratio,
                U_coh=U_coh, E_coh_fit=E_coh_fit, P_exp_bar=P_at_exp * EV_A3_TO_BAR,
                V0P_rel=V0P / c["V_exp"], V0E_rel=V0E / c["V_exp"], VP_vs_VE=(V0P - V0E) / c["V_exp"])


def thermal_window(c):
    """Relative volume fluctuation of this box at T, from the experimental compressibility: sigma_V/V = sqrt(kT kappa/V)."""
    kappa = 1.0 / (B_EXP_GPA[c_liq(c)] * 1e9)     # 1/Pa
    kT = KB * c["T"] * 1.602176634e-19             # J
    V = c["V_exp"] * 1e-30                         # m^3
    return float(np.sqrt(kT * kappa / V))


def c_liq(c):
    return c["_liq"]


def main():
    lines = ["# Reference-free EOS metrics of the box-volume scans (static sets)", ""]
    H = lines.append
    H("Standard curve: third-order Birch-Murnaghan fitted over 0.70-1.15 V_exp to E(V) and to the virial P(V). "
      "Smoothness = RMS residual from the fit (E in meV/molecule, P in bar) and the roughness of P (RMS second difference / range). "
      "Holes = pressure dropping on compression (bar) or energy dropping beyond its minimum (meV/molecule). "
      "Energy-stress consistency = -dE/dV of the fitted E(V) at V_exp over the virial pressure there (1 = consistent). "
      "Physical ranges from tabulated scalars: B0 of the P fit against the experimental isothermal bulk modulus at 298 K "
      "(a 0 K minimised structure is expected 1.5-3x stiffer), B' (4-12 for condensed matter), cohesive energy against "
      "dHvap_exp - RT. Thermal window: +-3 sigma_V/V from the experimental compressibility at 298 K, 1 atm.")
    allrows = {}
    for builder in ("orbmol_v2", "mace_omol"):
        if not (B / builder / "static_boxes.npz").exists():
            continue
        cs = curves(builder)
        for k, c in cs.items():
            c["_liq"] = k[0]
        rows = {k: analyse_one(c) for k, c in cs.items()}
        allrows[builder] = (cs, rows)
        H(f"\n## Builder {SHORT[builder]}: per liquid, seed-averaged\n")
        for liq in LIQUIDS:
            c0 = next(c for k, c in cs.items() if k[0] == liq)
            sig = thermal_window(c0)
            H(f"\n### {liq}: thermal window at 298 K, 1 atm: V/V_exp = 1 +- {3 * sig:.3f} (3 sigma); experimental B_T {B_EXP_GPA[liq]:.2f} GPa, "
              f"dHvap - RT {HVAP_EXP[liq] - 0.0083145 * c0['T']:.1f} kJ/mol\n")
            H("| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | P-hole (bar @ f) | E-hole (meV/mol) | -dE/dV ÷ P_vir @V_exp | B0(P) GPa [÷exp] | B' (P) | V0(P)/V_exp | V0(P)-V0(E) (%V) | E_coh fit kJ/mol [÷(dHvap-RT)] | seed spread U_coh (meV) / P (bar) |")
            H("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for m in MODELS:
                ks = [k for k in rows if k[0] == liq and k[1] == m]
                if not ks:
                    continue
                g = lambda q: np.array([rows[k][q] for k in ks])
                seed_u = 1e3 * (g("U_coh").max() - g("U_coh").min()) if len(ks) > 1 else float("nan")
                seed_p = (g("P_exp_bar").max() - g("P_exp_bar").min()) if len(ks) > 1 else float("nan")
                ecoh_kj = -g("E_coh_fit").mean() * EV_TO_KJ
                H(f"| {SHORT[m]} | {g('resE').mean():.1f} | {g('resP').mean():.0f} | {g('rough_P').mean():.3f} | "
                  f"{g('hole_P').max():.0f} @ {rows[ks[int(np.argmax(g('hole_P')))]]['hole_f']:.2f} | {g('hole_E').max():.0f} | "
                  f"{g('es_ratio').mean():.2f} | {g('B0P').mean():.2f} [{g('B0P').mean() / B_EXP_GPA[liq]:.1f}x] | {g('BpP').mean():.1f} | "
                  f"{g('V0P_rel').mean():.3f} | {100 * g('VP_vs_VE').mean():+.1f} | {ecoh_kj:.1f} [{ecoh_kj / (HVAP_EXP[liq] - 0.0083145 * c0['T']):.2f}] | "
                  f"{seed_u:.0f} / {seed_p:.0f} |")
    # ---- per-model card over all liquids, seeds and builders
    H("\n## Per-model EOS card (median over liquids, seeds and builders unless stated)\n")
    H("| model | BM residual E (meV/mol) | BM residual P (bar) | roughness P | largest P-hole (bar) | largest E-hole (meV/mol) | -dE/dV ÷ P_vir (median) | B0(P)/B_exp range | B' range | V0(P)/V_exp range | E_coh ÷ (dHvap-RT) range | committee dev U_coh max (meV) | committee dev P max (bar) |")
    H("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    dev_u, dev_p = {}, {}
    for builder, (cs, rows) in allrows.items():
        for liq in LIQUIDS:
            for s in sorted({k[2] for k in rows if k[0] == liq}):
                for m in MODELS:
                    if (liq, m, s) not in rows:
                        continue
                    others_u = [rows[(liq, o, s)]["U_coh"] for o in MODELS if o != m and (liq, o, s) in rows]
                    others_p = [rows[(liq, o, s)]["P_exp_bar"] for o in MODELS if o != m and (liq, o, s) in rows]
                    dev_u.setdefault(m, []).append(1e3 * (rows[(liq, m, s)]["U_coh"] - np.median(others_u)))
                    dev_p.setdefault(m, []).append(rows[(liq, m, s)]["P_exp_bar"] - np.median(others_p))
    for m in MODELS:
        rs = [r for _, (cs, rows) in allrows.items() for k, r in rows.items() if k[1] == m]
        if not rs:
            continue
        g = lambda q: np.array([r[q] for r in rs])
        b_ratio = [r["B0P"] / B_EXP_GPA[k[0]] for _, (cs, rows) in allrows.items() for k, r in rows.items() if k[1] == m]
        e_ratio = [-r["E_coh_fit"] * EV_TO_KJ / (HVAP_EXP[k[0]] - 0.0083145 * cs[k]["T"]) for _, (cs, rows) in allrows.items() for k, r in rows.items() if k[1] == m]
        H(f"| {SHORT[m]} | {np.median(g('resE')):.1f} | {np.median(g('resP')):.0f} | {np.median(g('rough_P')):.3f} | {g('hole_P').max():.0f} | {g('hole_E').max():.0f} | "
          f"{np.nanmedian(g('es_ratio')):.2f} | {min(b_ratio):.1f}-{max(b_ratio):.1f} | {g('BpP').min():.1f}-{g('BpP').max():.1f} | "
          f"{g('V0P_rel').min():.2f}-{g('V0P_rel').max():.2f} | {min(e_ratio):.2f}-{max(e_ratio):.2f} | "
          f"{max(dev_u[m], key=abs):+.0f} | {max(dev_p[m], key=abs):+.0f} |")
    H("\nReading: identical rows mean the EOS shape, smoothness and stiffness carry no model-specific information (as the bond "
      "scans did); the committee columns are where the models differ. A P-hole inside the thermal window would be a reachable "
      "condensed-phase defect; holes outside it matter only under external pressure.")

    # ---- figures: P(V) with BM fits, and the reduced energy curve
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cs, rows = allrows["orbmol_v2"]
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
        for j, liq in enumerate(LIQUIDS):
            axE, axP = axes[0, j], axes[1, j]
            for m in MODELS:
                k = (liq, m, 0)
                if k not in cs:
                    continue
                c, r = cs[k], rows[k]
                Vg = np.linspace(c["V"].min(), c["V"].max(), 200)
                axE.plot(c["f"], (c["E"] - r["E0"]) / c["n_mol"], "o", ms=3, color=COLOR[m], label=SHORT[m])
                axE.plot(Vg / c["V_exp"], (bm3_E(Vg, r["E0"], r["V0E"], r["B0E"] / EV_A3_TO_GPA, r["BpE"]) - r["E0"]) / c["n_mol"], "-", lw=1, color=COLOR[m])
                axP.plot(c["f"], c["P"] * EV_A3_TO_BAR / 1e3, "o", ms=3, color=COLOR[m])
                axP.plot(Vg / c["V_exp"], bm3_P(Vg, r["V0P"], r["B0P"] / EV_A3_TO_GPA, r["BpP"]) * EV_A3_TO_BAR / 1e3, "-", lw=1, color=COLOR[m])
            sig = thermal_window(next(c for kk, c in cs.items() if kk[0] == liq))
            for ax in (axE, axP):
                ax.axvspan(1 - 3 * sig, 1 + 3 * sig, color="0.9", zorder=0)
                ax.axvline(1.0, color="k", lw=0.6)
                ax.set_xlabel("V / V_exp")
            axP.axhline(0, color="k", lw=0.6)
            axE.set_title(f"{liq}: E - E0 per molecule, BM3 fit", fontsize=9)
            axP.set_title("virial pressure (kbar), BM3 fit; grey = 3-sigma thermal window", fontsize=9)
            axE.set_ylabel("eV/molecule"); axP.set_ylabel("kbar")
            if j == 0:
                axE.legend(fontsize=8)
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "box_scan_eos.png", dpi=130)
        plt.close(fig)
        # reduced curve: (E - E0)/|E_coh| vs V/V0 for every liquid and model, against one BM3 shape
        fig, ax = plt.subplots(figsize=(7, 5))
        markers = {"water": "o", "methanol": "s", "acetonitrile": "^", "carbon_tetrachloride": "D"}
        for k, c in cs.items():
            if k[2] != 0:
                continue
            r = rows[k]
            ecoh = abs(r["E_coh_fit"]) * c["n_mol"]
            ax.plot(c["V"] / r["V0E"], (c["E"] - r["E0"]) / ecoh, markers[k[0]], ms=4, color=COLOR[k[1]], alpha=0.8)
        x = np.linspace(0.68, 1.3, 200)
        for Bp, ls in ((4, ":"), (8, "--")):
            # dimensionless BM3 with B0 V0 / |E_coh| set to the median of the fits
            kk = np.median([rows[k]["B0E"] / EV_A3_TO_GPA * rows[k]["V0E"] / (abs(rows[k]["E_coh_fit"]) * cs[k]["n_mol"]) for k in rows if k[2] == 0])
            ax.plot(x, 9 * kk / 16 * ((x ** (-2 / 3) - 1) ** 3 * Bp + (x ** (-2 / 3) - 1) ** 2 * (6 - 4 * x ** (-2 / 3))), "k" + ls, lw=1, label=f"BM3 shape, B' = {Bp}")
        ax.set_xlabel("V / V0 (fit)"); ax.set_ylabel("(E - E0) / |E_coh|")
        ax.set_title("Reduced equation of state: 4 liquids (markers) x 5 models (colours)", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "box_scan_eos_reduced.png", dpi=130)
        plt.close(fig)
    except ImportError:
        pass
    text = "\n".join(lines)
    (B / "box_scan_eos_metrics.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
