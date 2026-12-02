"""Energy-window test of the compression roughness metric on the initial-study BSCT scans.

Restricts each model's compression branch to the points within dE of its own minimum
(1 eV, 5 eV, full branch), recomputes the detrended roughness of bsct_mlip_compare.py there,
and compares it with a DFT-referenced energy-shape error over the same DFT energy window.

Usage: uv run --with numpy --with scipy python scripts/initial_study/window_roughness.py results/initial_study/raw_results.json
Writes window_roughness.json next to the input file."""
import json, sys
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

def roughness(E, window=9, poly=3):
    # Same as _detrended_roughness in bsct_mlip_compare.py.
    n = len(E)
    w = min(window, n - (1 - n % 2))
    if w < poly + 2:
        return np.nan
    if w % 2 == 0:
        w -= 1
    return float(np.sqrt(np.mean((E - savgol_filter(E, w, poly)) ** 2)))

def compress_window(E, dE_max):
    """Indices from the minimum inward (towards short r) while E - E_min <= dE_max."""
    i0 = int(np.argmin(E))
    idx = [i0]
    for i in range(i0 - 1, -1, -1):
        if E[i] - E[i0] > dE_max:
            break
        idx.append(i)
    return np.array(sorted(idx)), i0

path = sys.argv[1]
d = json.load(open(path))["results"]
WINDOWS = [("1 eV", 1.0), ("5 eV", 5.0), ("full", np.inf)]
rows = []
for bt, systems in d.items():
    for sid, sysd in systems.items():
        r_dft, E_dft = np.array(sysd["dft"]["r"]), np.array(sysd["dft"]["E"])
        for model, md in sysd["models"].items():
            E = np.array(md["E"])
            row = dict(system=f"{bt}/{sid}", model=model, fsd=md["fsd_full"], fmae=md["forces_mae_eVA"])
            for label, dE in WINDOWS:
                idx, _ = compress_window(E, dE)
                row[f"rough_{label}"] = roughness(E[idx]) if len(idx) >= 5 else np.nan
                row[f"npts_{label}"] = len(idx)
                jdx, j0 = compress_window(E_dft, dE)
                shape = (E[jdx] - E[j0]) - (E_dft[jdx] - E_dft[j0])
                row[f"shape_err_{label}"] = float(np.sqrt(np.mean(shape ** 2)))
            # where the full-branch roughness lives: share of squared residual from points > 5 eV up the wall
            idx, i0 = compress_window(E, np.inf)
            Eb = E[idx]
            w = min(9, len(Eb) - (1 - len(Eb) % 2))
            res2 = (Eb - savgol_filter(Eb, w, 3)) ** 2
            high = (Eb - E[i0]) > 5.0
            row["share_above_5eV"] = float(res2[high].sum() / res2.sum()) if res2.sum() > 0 else np.nan
            rows.append(row)
        # DFT floor
        for label, dE in WINDOWS:
            jdx, _ = compress_window(E_dft, dE)
            rows.append(dict(system=f"{bt}/{sid}", model="DFT", **{f"rough_{label}": roughness(E_dft[jdx])}))

models = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar", "DFT"]
print(f"{'model':14s} {'rough<=1eV':>11s} {'rough<=5eV':>11s} {'rough full':>11s} {'shape<=1eV':>11s} {'shape<=5eV':>11s} {'share>5eV':>10s}")
for m in models:
    sub = [x for x in rows if x["model"] == m]
    med = lambda k: np.nanmedian([x.get(k, np.nan) for x in sub])
    print(f"{m:14s} {med('rough_1 eV'):11.4f} {med('rough_5 eV'):11.4f} {med('rough_full'):11.4f} "
          f"{med('shape_err_1 eV'):11.4f} {med('shape_err_5 eV'):11.4f} {med('share_above_5eV'):10.2f}")
mr = [x for x in rows if x["model"] != "DFT"]
print("\nmedian points per window (models):", {l: int(np.median([x[f'npts_{l}'] for x in mr])) for l, _ in WINDOWS})
print("\nSpearman over 60 model-molecule pairs (reference-free roughness vs DFT-based measures):")
for l, _ in WINDOWS:
    a = [x[f"rough_{l}"] for x in mr]
    out = {k: round(spearmanr(a, [x[k] for x in mr], nan_policy="omit")[0], 2)
           for k in (f"shape_err_{l}", "shape_err_1 eV", "fsd", "fmae")}
    print(f"  rough<= {l:5s} vs", out)
print("\nModel ranking (smoothest first) by window:")
for l, _ in WINDOWS:
    order = sorted(models[:-1], key=lambda m: np.nanmedian([x[f"rough_{l}"] for x in mr if x["model"] == m]))
    print(f"  {l:5s}:", " < ".join(order))
json.dump(rows, open(path.replace("raw_results.json", "window_roughness.json") if "raw_results" in path else "window_roughness.json", "w"), indent=1, default=float)
