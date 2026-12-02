"""Float32 vs float64 over the FULL bond scan (0.5-2 x covalent-radii sum), with the compressed end shown
separately: where the MACE-POLAR curves spike and kink under extreme compression.

Per bond, four panels: (1) the whole energy curve on a symmetric-log axis (linear within +-1 eV), relative
to the well minimum; (2) the compressed end only (bond below 0.8 x r_cov), same axis; (3) |E32 - E64| along
the scan on a log axis; (4) the force on the moving fragment along the bond, symmetric-log. Prints the
highest and lowest point of the compressed end and the largest float32 - float64 difference per bond.

Usage: uv run --with numpy --with scipy --with matplotlib python scripts/bond_scans/float64_farwall.py
Reads results/liquid_bondscans and results/liquid_bondscans_f64; writes
results/liquid_bondscans_f64/float64_farwall_<model>.png.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
FIG = R / "liquid_bondscans_f64"
D = {"float32": R / "liquid_bondscans", "float64": R / "liquid_bondscans_f64"}
MODELS = {"mace_polar": "MACE-POLAR", "mace_omol": "MACE-OMol"}
COL = {"float32": "#eb6834", "float64": "#2a78d6"}
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK, "legend.frameon": False})
scans = json.load(open(D["float32"] / "scans.json"))["scans"]
summary = []

for m, name in MODELS.items():
    cur = {p: {(x["molecule"], x["pair"]): x for x in json.load(open(d / f"{m}.json"))} for p, d in D.items()}
    F = {p: np.load(d / f"{m}_forces.npz") for p, d in D.items()}
    fig, axes = plt.subplots(len(scans), 4, figsize=(15.5, 2.3 * len(scans) + 0.9), squeeze=False)
    for i, s in enumerate(scans):
        k = (s["molecule"], s["pair"]); ax = axes[i]
        r = np.array(cur["float64"][k]["r"]); x = r / s["rcov_sum"]
        comp = x < 0.8
        E = {p: np.array(cur[p][k]["E"]) for p in D}
        e0 = E["float64"][~comp].min()                      # the real well, outside the compressed end
        u = np.array(r);
        for p in ("float32", "float64"):
            st = dict(color=COL[p], lw=1.6 if p == "float32" else 1.1, marker="o", ms=2.8 if p == "float32" else 2.0, label=p)
            ax[0].plot(x, E[p] - e0, **st)
            ax[1].plot(x[comp], (E[p] - e0)[comp], **st)
            Fm = F[p][f"{k[0]}|{k[1]}"].astype(float)[:, s["moving"], :].sum(axis=1)
            axis_ = np.linalg.svd(Fm - Fm.mean(0), full_matrices=False)[2][0]
            g = Fm @ axis_
            if p == "float32":
                ref_sign = np.sign(g[np.argmax(np.abs(g[~comp]))+ comp.sum()] ) or 1.0
            ax[3].plot(x, g * np.sign(g[-1] or 1.0) * -1, **st)   # positive = pushing the fragments apart
        d = np.abs(E["float32"] - E["float64"])
        ax[2].semilogy(x, np.maximum(d, 1e-6), color=INK2, lw=1.2, marker="o", ms=2.2)
        ax[2].axhline(1e-3, color=MUTED, lw=0.8, ls=":"); ax[2].text(1.98, 1.3e-3, "1 meV", ha="right", va="bottom", color=MUTED, fontsize=8)
        for a in (ax[0], ax[1], ax[3]):
            a.set_yscale("symlog", linthresh=1.0)
        for a in (ax[0], ax[2], ax[3]):
            a.axvspan(0.5, 0.8, color="#f0efe9", zorder=0)
        ax[0].set_ylabel(f"{k[0].replace('_', ' ')}\n{k[1]} bond", color=INK, fontsize=9)
        wall = {p: float((E[p] - e0)[comp].max()) for p in D}; low = {p: float((E[p] - e0)[comp].min()) for p in D}
        summary.append((name, k[0], k[1], wall["float32"], wall["float64"], low["float32"], low["float64"], float(d[comp].max()), float(d[~comp].max())))
        if i == 0:
            for a, t in zip(ax, ["Whole scan: energy above the well (eV, symlog)", "Compressed end only, below 0.8 × r_cov (eV, symlog)",
                                 "|E(float32) − E(float64)| (eV, log)", "Force along the bond (eV/Å, symlog)"]):
                a.set_title(t, fontsize=9.5, loc="left")
    for a in axes[-1]:
        a.set_xlabel("bond length / covalent-radii sum")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.995), fontsize=10)
    fig.suptitle(f"{name}: full bond scans in float32 and float64 (shaded: extreme compression, 0.5–0.8 × r_cov)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG / f"float64_farwall_{m}.png", dpi=130)
    plt.close(fig)

print("model | molecule | bond | highest point in compression f32 / f64 (eV) | lowest point in compression f32 / f64 (eV) | max |dE| compressed (eV) | max |dE| elsewhere (meV)")
for n, mol, pair, w32, w64, l32, l64, dc, dr in summary:
    print(f"{n:10s} {mol[:14]:14s} {pair:5s} {w32:10.1f} / {w64:10.1f}   {l32:10.1f} / {l64:10.1f}   {dc:10.2f}   {1e3 * dr:8.2f}")
