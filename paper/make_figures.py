"""Figures for the paper draft, computed from the result files (nothing typed in by hand).

Usage: uv run --with numpy --with scipy --with matplotlib python make_figures.py
Writes paper/figures/*.pdf and figure_numbers.json.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts/bond_scans"))
from bsct485_analysis import fsd, load as load_scan   # noqa: E402

KEY = {"uma_s": "uma_s", "esen_sm_cons": "esen_sm_cons", "orbmol_v2": "orbmol_v2", "mace_omol": "mace_omol_f64",
       "mace_polar": "mace_polar_f64", "mace_off_l": "mace_off_l_f64"}
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR",
         "mace_off_l": "MACE-OFF23-L"}
COLOR = {"uma_s": "#2a78d6", "esen_sm_cons": "#eb6834", "orbmol_v2": "#1baf7a", "mace_omol": "#eda100", "mace_polar": "#e87ba4",
         "mace_off_l": "#008300"}                      # validated categorical palette, fixed order
MODELS = list(KEY)
KB = 8.617333e-5
WIN = {T: KB * T * np.log(1e5) for T in (2000, 3000, 5000)}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlesize": 9, "axes.titlecolor": INK, "pdf.fonttype": 42})

dft = load_scan("dft")
scan = {m: load_scan(KEY[m]) for m in MODELS}
keys = sorted(dft)

# ---- per-model FSD and near-equilibrium force error over the 485 scans
stat = {}
for m in MODELS:
    F_, e1 = [], []
    for k in keys:
        d = dft[k]; ok = np.isfinite(d["E"]); rel = d["E"][ok] - d["E"][ok].min()
        F = scan[m][k]["F"][ok].astype(float)
        F_.append(fsd(d["positions"][ok], d["r"][ok], F, d["F"][ok], d["E"][ok])[0])
        e1.append(np.mean(np.abs(F[rel <= 1.0] - d["F"][ok][rel <= 1.0])))
    bt = np.array([k.split("|")[0] for k in keys]); F_ = np.array(F_)
    # mean over the nine bond types, the convention of Liu et al. (reproduces their 62.1 for MACE-OFF23-L)
    stat[m] = dict(fsd=float(np.mean([np.nanmean(F_[bt == b]) for b in sorted(set(bt))])), f1=1e3 * float(np.mean(e1)), f1_lo=1e3 * float(np.percentile(e1, 10)), f1_hi=1e3 * float(np.percentile(e1, 90)))

# ---- Figure 1: one scan, all models, with the thermal windows
k = "C-O|38588"
d = dft[k]; ok = np.isfinite(d["E"]); r = d["r"][ok]
plt.rcParams.update({"font.size": 7})        # single-column figure
fig, ax = plt.subplots(figsize=(3.4, 2.75))
ax.plot(r, d["E"][ok] - d["E"][ok].min(), color=INK, lw=2.0, label="DFT reference", zorder=5)
for m in MODELS:
    E = scan[m][k]["E"][ok]
    ax.plot(r, E - E[np.argmin(d["E"][ok])], color=COLOR[m], lw=1.3, label=SHORT[m])
for T, w in WIN.items():
    ax.axhline(w, color=MUTED, lw=0.7, ls=":")
    ax.text(r.max(), w * 1.05, f"{T:,} K", ha="right", va="bottom", fontsize=5.5, color=INK2)
ax.axhspan(0, WIN[5000], color="#f0efe9", zorder=0)
ax.set_yscale("symlog", linthresh=1.0); ax.set_ylim(-0.3, 80)
ax.set_xlabel("C–O bond length (Å)"); ax.set_ylabel("energy above the reference minimum (eV)")
ax.legend(fontsize=5.5, ncol=2, loc="lower right", handlelength=1.4, columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_scan_example.pdf"); plt.close(fig)
plt.rcParams.update({"font.size": 8.5})

# ---- Figure 2: smoothness score vs near-equilibrium force error
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
order = sorted(MODELS, key=lambda m: stat[m]["fsd"])
y = np.arange(len(order))
for i, m in enumerate(order):
    axes[0].plot(stat[m]["fsd"], i, "o", ms=7, color=COLOR[m])
    axes[1].plot([stat[m]["f1_lo"], stat[m]["f1_hi"]], [i, i], "-", lw=1.5, color=COLOR[m], alpha=0.5)
    axes[1].plot(stat[m]["f1"], i, "o", ms=7, color=COLOR[m])
    axes[0].text(stat[m]["fsd"] * 1.18, i, f"{stat[m]['fsd']:.0f}", va="center", fontsize=7.5, color=INK2)
    axes[1].text(stat[m]["f1_hi"] + 2, i, f"{stat[m]['f1']:.0f}", va="center", fontsize=7.5, color=INK2)
axes[0].set_yticks(y); axes[0].set_yticklabels([SHORT[m] for m in order], color=INK)
axes[0].set_xscale("log"); axes[0].set_xlim(8, 420); axes[1].set_xlim(0, 60)
axes[0].set_xlabel("force smoothness deviation, full scan (Å$^{-1}$)")
axes[1].set_xlabel("force error within 1 eV of the minimum (meV/Å)")
axes[0].set_title("(a) smoothness score", loc="left"); axes[1].set_title("(b) accuracy where MD runs", loc="left")
fig.tight_layout(); fig.savefig(OUT / "fig_fsd_vs_error.pdf"); plt.close(fig)

# ---- Figure 3: what orders stability at 5,000 K
cat = json.load(open(R / "short_contact/catastrophe.json"))
md_models = [m for m in MODELS if (R / f"stability_md/md/{m}/T5000.npz").exists()]
blown, barrier = {}, {}
for m in md_models:
    g = np.load(R / f"stability_md/md/{m}/T5000.npz"); names = [str(x) for x in g["system_names"]]
    b = {}
    for n, s in zip(names, g["guard_step"]):
        b[n] = b.get(n, 0) + int(s >= 0)
    blown[m] = sum(v > 0 for v in b.values())
    barrier[m] = min(v[1] for kk, v in cat.items() if kk.split("|")[0] == m)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
# label positions set by hand, six fixed points per panel: "a" above, "b" below, "bl"/"br" below and to the left/right of a close pair
PLACE = ({"uma_s": "a", "orbmol_v2": "bl", "esen_sm_cons": "br", "mace_off_l": "a", "mace_omol": "b", "mace_polar": "a"},
         {"mace_off_l": "a", "mace_polar": "a", "mace_omol": "bl", "esen_sm_cons": "br", "uma_s": "a", "orbmol_v2": "b"})
POS = {"a": ((0, 8), "center", "bottom"), "b": ((0, -8), "center", "top"), "bl": ((-2, -8), "right", "top"), "br": ((4, -8), "left", "top")}
for ax, xs, place in ((axes[0], {m: stat[m]["fsd"] for m in md_models}, PLACE[0]), (axes[1], {m: barrier[m] for m in md_models}, PLACE[1])):
    for m in md_models:
        off, ha, va = POS[place[m]]
        ax.plot(xs[m], blown[m], "o", ms=8, color=COLOR[m], mec="white", mew=1.0, zorder=3)
        ax.annotate(SHORT[m], (xs[m], blown[m]), textcoords="offset points", xytext=off, ha=ha, va=va, fontsize=7.5, color=INK)
axes[1].axvline(WIN[5000], color=MUTED, lw=0.8, ls=":"); axes[1].text(WIN[5000] * 1.08, 16, "thermal reach\nat 5,000 K", fontsize=7, color=INK2)
for ax, ticks in ((axes[0], [20, 50, 100, 200]), (axes[1], [3, 5, 10, 20, 50, 100])):
    ax.set_xscale("log"); ax.set_ylim(-4.5, 28)
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axes[0].set_xlim(12, 400); axes[1].set_xlim(2, 200)
axes[0].set_ylabel("molecules that blew up at 5,000 K (of 39)")
axes[0].set_xlabel("force smoothness deviation (Å$^{-1}$)"); axes[1].set_xlabel("lowest barrier before short-range breakdown (eV)")
axes[0].set_title("(a) ordered by the smoothness score", loc="left"); axes[1].set_title("(b) ordered by reachability", loc="left")
fig.tight_layout(); fig.savefig(OUT / "fig_stability.pdf"); plt.close(fig)

# ---- Figure 4: liquids, enthalpy of vaporisation and the static box scan (single-precision error removed)
LIQ = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]; LAB = ["water", "methanol", "acetonitrile", "CCl$_4$"]
MD = ["uma_s", "orbmol_v2", "mace_omol", "mace_polar"]
HV = {"water": 44.0, "methanol": 37.6, "acetonitrile": 33.2, "carbon_tetrachloride": 32.4}
EV = 96.4853


def delta(m, liq, which):
    a = json.load(open(R / f"precision/{m}_float32.json")); b = json.load(open(R / f"precision/{m}_float64.json"))
    ks = [x for x in a if x.startswith(f"{liq}|{which}")]
    return float(np.mean([a[x]["E"] - b[x]["E"] for x in ks])) / a[ks[0]]["n_mol"], a[f"{liq}|monomer"]["E"] - b[f"{liq}|monomer"]["E"]


hv = {}
for liq in LIQ:
    for m in MD:
        h = json.load(open(R / "liquids" / m / liq / "summary.json"))["dHvap_kJ_mol"]
        hc = h
        if m.startswith("mace"):
            db, dm = delta(m, liq, "md"); hc = h + (db - dm) * EV
        hv[(liq, m)] = (h, hc)
boxes = np.load(R / "box_scan/orbmol_v2/static_boxes.npz", allow_pickle=True)


def ucoh(m, liq):
    res = np.load(R / f"box_scan/orbmol_v2/{m}_static.npz", allow_pickle=True)
    mono = json.load(open(R / f"box_scan/orbmol_v2/{m}_monomer.json"))[liq]["E_own"]
    meta = boxes[f"{liq}|symbols"].item(); n = len(meta["symbols"]) // meta["n_per_mol"]
    v = []
    for seed in (0, 1):
        u = res[f"{liq}|{seed}|1.00"].item()["E"] / n - mono
        if m.startswith("mace"):
            db, dm = delta(m, liq, f"static|{seed}|1.00"); u = u - db + dm
        v.append(u)
    return float(np.mean(v))


fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
ax = axes[0]
for j, liq in enumerate(LIQ):
    for i, m in enumerate(MD):
        x = j + (i - 1.5) * 0.17
        e0, e1 = 100 * (hv[(liq, m)][0] / HV[liq] - 1), 100 * (hv[(liq, m)][1] / HV[liq] - 1)
        if abs(e0 - e1) > 1:
            ax.plot([x, x], [e0, e1], "-", color=COLOR[m], lw=1, alpha=0.6)
            ax.plot(x, e0, "o", ms=6, mfc="none", mec=COLOR[m])
        ax.plot(x, e1, "o", ms=6, color=COLOR[m], label=SHORT[m] if j == 0 else None)
ax.axhline(0, color=AXIS, lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(LAB, color=INK)
ax.set_ylabel("error in enthalpy of vaporisation (%)")
ax.set_title("(a) NPT simulations; open = single precision", loc="left")
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax = axes[1]
mk = {"water": "o", "methanol": "s", "acetonitrile": "^", "carbon_tetrachloride": "D"}
for liq, lab in zip(LIQ, LAB):
    xs = np.array([-ucoh(m, liq) for m in MD]); ys = np.array([(hv[(liq, m)][1] - 0.0083145 * 298) / EV for m in MD])
    xs, ys = 1e3 * (xs - xs.mean()), 1e3 * (ys - ys.mean())
    for m, x, yv in zip(MD, xs, ys):
        ax.plot(x, yv, mk[liq], ms=6, color=COLOR[m])
    ax.plot([], [], mk[liq], ms=5, color=MUTED, label=lab)
lim = 75
ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.8)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("static box scan: cohesion relative to\nthe four-model mean (meV/molecule)")
ax.set_ylabel("NPT simulation, same quantity")
ax.set_title("(b) static scan against simulation", loc="left")
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_liquids.pdf"); plt.close(fig)

# ---- Figure: barrier in front of the short-range breakdown, per probe (from hcontact/catastrophe.json)
hscans = json.load(open(R / "short_contact/scans.json"))["scans"]
kinds = ["XH", "HH", "HX", "XX"]
fig, ax = plt.subplots(figsize=(6.8, 3.1))
for j, m in enumerate(MODELS):
    for kk, kd in enumerate(kinds):
        v = [cat[f"{m}|{i}"][1] for i, sc in enumerate(hscans) if sc["kind"] == kd and f"{m}|{i}" in cat]
        xs = kk + (j - (len(MODELS) - 1) / 2) * 0.13 + np.random.default_rng(j * 10 + kk).uniform(-0.035, 0.035, len(v))
        ax.scatter(xs, np.clip(v, 0.5, None), s=7, color=COLOR[m], alpha=0.8, linewidths=0, label=SHORT[m] if kk == 0 else None)
for T, w in WIN.items():
    ax.axhline(w, color=MUTED, lw=0.7, ls=":")
    ax.text(3.62, w, f"reach at {T:,} K", color=INK2, fontsize=6.5, va="center")
ax.set_yscale("log"); ax.set_ylim(1.0, 300); ax.set_xlim(-0.5, 4.25)
ax.set_xticks(range(4)); ax.set_xticklabels(["X–H bond", "H···H", "H···X", "X···X"], color=INK)
ax.set_ylabel("barrier before the breakdown (eV)")
ax.legend(fontsize=7, ncol=3, loc="upper left", markerscale=1.8)
fig.tight_layout(); fig.savefig(OUT / "fig_barriers.pdf"); plt.close(fig)

# ---- Figure 6 (Appendix F): C-Cl scan of CCl4 with the two MACE models in single and double precision
# (the same C-Cl scan in both precisions; liquid_bondscans and liquid_bondscans_f64)
from scipy.signal import savgol_filter
PREC = {"float32": (R / "liquid_bondscans", "single precision", "#eb6834"),
        "float64": (R / "liquid_bondscans_f64", "double precision", "#2a78d6")}
pscans = json.load(open(PREC["float32"][0] / "scans.json"))["scans"]
big = next(s for s in pscans if s["molecule"] == "carbon_tetrachloride")
kb = (big["molecule"], big["pair"])


def _resid(y):
    return y - savgol_filter(y, 9, 3)


def _force_slope(F, moving, g_num):
    Fm = F[:, moving, :].sum(axis=1)
    axis = np.linalg.svd(Fm - Fm.mean(0), full_matrices=False)[2][0]
    g = -(Fm @ axis)
    return -g if np.corrcoef(g, g_num)[0, 1] < 0 else g


fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.7), squeeze=False)
for i, m in enumerate(["mace_omol", "mace_polar"]):
    d = {}
    for prec, (folder, lab, col) in PREC.items():
        cur = {(x["molecule"], x["pair"]): x for x in json.load(open(folder / f"{m}.json"))}
        F = np.load(folder / f"{m}_forces.npz")[f"{kb[0]}|{kb[1]}"].astype(float)
        r, E = np.array(cur[kb]["r"]), np.array(cur[kb]["E"])
        g = np.gradient(E, r)
        d[prec] = dict(r=r, E=E, g=g, gF=_force_slope(F, big["moving"], g))
    E64 = d["float64"]["E"]; i0 = int(np.argmin(E64)); w = [i0]
    for step in (-1, 1):                                  # points within 5 eV of the minimum
        j = i0 + step
        while 0 <= j < len(E64) and E64[j] - E64[i0] <= 5.0:
            w.append(j); j += step
    w = np.array(sorted(w)); wi = w[(w > 0) & (w < len(E64) - 1)]
    lim = 0.0
    for prec, (folder, lab, col) in PREC.items():
        x = d[prec]; st = dict(color=col, lw=0.9 if prec == "float32" else 0.8, marker="o", ms=1.5 if prec == "float32" else 1.1, label=lab)
        axes[i, 0].plot(x["r"][w], x["E"][w] - x["E"].min(), **st)
        axes[i, 1].plot(x["r"][w], 1e3 * _resid(x["E"][w]), **st)
        rg, rf = _resid(x["g"][wi]), _resid(x["gF"][wi])
        axes[i, 2].plot(x["r"][wi], rg, **st); axes[i, 3].plot(x["r"][wi], rf, **st)
        lim = max(lim, np.abs(rg).max(), np.abs(rf).max())
    for ax in axes[i, 2:]:
        ax.set_ylim(-1.1 * lim, 1.1 * lim)             # (c) and (d) share their range
    axes[i, 0].set_ylabel(f"{SHORT[m]}\nCCl$_4$, C–Cl bond", color=INK)
    axes[i, 0].text(0.62, 0.95, f"|E| = {abs(E64).mean():,.0f} eV", transform=axes[i, 0].transAxes, ha="center", va="top",
                    color=INK2, fontsize=6.5)
for ax, t in zip(axes[0], ["(a) energy above\nthe minimum (eV)", "(b) energy minus\nsmooth curve (meV)",
                           "(c) slope from energies,\nminus smooth (eV/Å)", "(d) slope from forces,\nminus smooth (eV/Å)"]):
    ax.set_title(t, loc="left", fontsize=7.5)
for ax in axes[-1]:
    ax.set_xlabel("bond length (Å)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
fig.tight_layout(rect=[0, 0.05, 1, 1]); fig.savefig(OUT / "fig_float64.pdf"); plt.close(fig)
json.dump(dict(stat=stat, blown=blown, barrier=barrier, hv={f"{a}|{b}": v for (a, b), v in hv.items()}), open(OUT / "figure_numbers.json", "w"), indent=1)
print(json.dumps(dict(stat=stat, blown=blown, barrier=barrier), indent=1))
