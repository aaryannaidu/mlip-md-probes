"""Float64 control for the kinks in the MACE energy curves: the same bond scans evaluated by the two MACE
models in float32 and in float64. If the kinks are float32 rounding of the total energy, then in float64
(a) the residual from a smooth curve drops to the level of the smooth models, (b) the energy-derived slope
becomes as smooth as the force-derived one, and (c) the float32 - float64 energy difference itself has the
size of the rounding (|E| x 3.4e-8 RMS for a uniformly rounded value) and is white.

Usage: uv run --with numpy --with scipy --with matplotlib python scripts/bond_scans/float64_control.py [f32_dir f64_dir]
Default dirs: results/liquid_bondscans and results/liquid_bondscans_f64. Writes float64_control.md into the
float64 dir and float64_control.png into results/liquid_bondscans_f64.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
FIG = R / "liquid_bondscans_f64"
D32 = Path(sys.argv[1]) if len(sys.argv) > 2 else R / "liquid_bondscans"
D64 = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "liquid_bondscans_f64"
MODELS = ["mace_omol", "mace_polar"]
SHORT = {"mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}


def resid(y, w=9, p=3):
    return y - savgol_filter(y, w, p)


def window(E, dE=5.0):
    i0 = int(np.argmin(E)); keep = [i0]
    for step in (-1, 1):
        i = i0 + step
        while 0 <= i < len(E) and E[i] - E[i0] <= dE:
            keep.append(i); i += step
    return np.array(sorted(keep))


def force_slope(F, s, g_num):
    Fm = F[:, s["moving"], :].sum(axis=1)
    axis = np.linalg.svd(Fm - Fm.mean(0), full_matrices=False)[2][0]
    g = -(Fm @ axis)
    return -g if np.corrcoef(g, g_num)[0, 1] < 0 else g


scans = json.load(open(D32 / "scans.json"))["scans"]
lines = ["# Float64 control: MACE bond scans in single and double precision", ""]
rows = []
for m in MODELS:
    c32 = {(x["molecule"], x["pair"]): x for x in json.load(open(D32 / f"{m}.json"))}
    c64 = {(x["molecule"], x["pair"]): x for x in json.load(open(D64 / f"{m}.json"))}
    F64 = np.load(D64 / f"{m}_forces.npz")
    lines += [f"\n## {SHORT[m]}\n",
              "| molecule | bond | \\|E\\| (eV) | rounding RMS (meV) | residual f32 (meV) | residual f64 (meV) | f32/f64 | RMS(E32 - E64) (meV) | lag-1 autocorr of E32 - E64 | slope roughness: energy f32 | energy f64 | force f64 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in scans:
        k = (s["molecule"], s["pair"])
        r = np.array(c32[k]["r"]); E32 = np.array(c32[k]["E"]); E64 = np.array(c64[k]["E"])
        w = window(E64)
        r32, r64 = resid(E32[w]), resid(E64[w])
        d = (E32 - E64)[w]; d = d - d.mean()
        g32, g64 = np.gradient(E32, r), np.gradient(E64, r)
        gF = force_slope(F64[f"{k[0]}|{k[1]}"].astype(float), s, g64)
        wi = w[(w > 0) & (w < len(r) - 1)]
        rms = np.sqrt(np.mean(g64[wi] ** 2))
        rough = lambda g: np.sqrt(np.mean(resid(g[wi]) ** 2)) / rms
        row = dict(model=m, mol=k[0], pair=k[1], E=abs(E64).mean(), round=abs(E64).mean() * 3.4e-8 * 1e3,
                   r32=1e3 * np.sqrt(np.mean(r32 ** 2)), r64=1e3 * np.sqrt(np.mean(r64 ** 2)), d=1e3 * np.sqrt(np.mean(d ** 2)),
                   ac=float(np.corrcoef(d[:-1], d[1:])[0, 1]) if d.std() > 0 else float("nan"),
                   ge32=rough(g32), ge64=rough(g64), gf=rough(gF))
        rows.append(row)
        lines.append(f"| {k[0]} | {k[1]} | {row['E']:.0f} | {row['round']:.3f} | {row['r32']:.3f} | {row['r64']:.3f} | {row['r32'] / row['r64']:.1f} | "
                     f"{row['d']:.3f} | {row['ac']:+.2f} | {row['ge32']:.4f} | {row['ge64']:.4f} | {row['gf']:.4f} |")
    mr = [x for x in rows if x["model"] == m]
    med = lambda q: float(np.median([x[q] for x in mr]))
    lines.append(f"\n- Median residual: float32 {med('r32'):.3f} meV, float64 {med('r64'):.3f} meV (ratio {np.median([x['r32'] / x['r64'] for x in mr]):.1f}). "
                 f"RMS(E32 - E64) over rounding RMS: median {np.median([x['d'] / x['round'] for x in mr]):.1f}; log-log slope of RMS(E32 - E64) vs |E| "
                 f"{np.polyfit(np.log([x['E'] for x in mr]), np.log([x['d'] for x in mr]), 1)[0]:+.2f}. "
                 f"Slope roughness, energy-derived over force-derived: float32 {med('ge32') / med('gf'):.1f}, float64 {med('ge64') / med('gf'):.1f}.")
text = "\n".join(lines)
(D64 / "float64_control.md").write_text(text)
print(text)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    big = max((x for x in rows), key=lambda x: x["E"])
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.5 * len(MODELS), 4), squeeze=False)
    for ax, m in zip(axes[0], MODELS):
        k = (big["mol"], big["pair"])
        c32 = next(x for x in json.load(open(D32 / f"{m}.json")) if (x["molecule"], x["pair"]) == k)
        c64 = next(x for x in json.load(open(D64 / f"{m}.json")) if (x["molecule"], x["pair"]) == k)
        r = np.array(c32["r"]); E32, E64 = np.array(c32["E"]), np.array(c64["E"]); w = window(E64)
        ax.plot(r[w], 1e3 * resid(E32[w]), "o-", ms=3, label="float32")
        ax.plot(r[w], 1e3 * resid(E64[w]), "s-", ms=3, label="float64")
        ax.set_title(f"{SHORT[m]}: {k[0]} {k[1]}, residual from a smooth curve", fontsize=10)
        ax.set_xlabel("bond length (Å)"); ax.set_ylabel("meV"); ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "float64_control.png", dpi=130)
except ImportError:
    pass
