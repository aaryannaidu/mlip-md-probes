"""Summarise the MD22 bond scans: model medians, per-molecule worst bond, and a check that
MACE-POLAR's float32 run gives the same scores as its float64 run on the 24 shared scans.

Reads results/md22/<model>.json and results/md22/run.log, the console output of
`md22_scans.py run` for the float64 mace_polar model (one line per finished scan).
Usage: python -I scripts/bond_scans/md22_report.py"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]

NAMES = ["Ac-Ala3-NHMe", "DHA", "stachyose", "AT-AT", "AT-AT-CG-CG",
         "buckyball-catcher", "double-walled_nanotube"]
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar_f32"]
COLS = [("rough_compress_le1eV", "cmp<=1eV"), ("rough_compress_le5eV", "cmp<=5eV"),
        ("detrended_roughness_compress", "cmp full"), ("rough_stretch_le5eV", "str<=5eV"),
        ("detrended_roughness_stretch", "str full")]

out = ROOT / "results" / "md22"
load = lambda m: {f"{r['molecule']}|{r['pair']}": r["metrics"] for r in json.load(open(out / f"{m}.json"))}
res = {m: load(m) for m in MODELS}
# The float64 MACE-POLAR run stopped before writing its JSON; its per-scan scores are in run.log.
res["mace_polar"] = {}
for line in open(out / "run.log"):
    if line.startswith("  mace_polar ") and ": {" in line:
        key, js = line[len("  mace_polar "):].split(": ", 1)
        res["mace_polar"][key] = json.loads(js)

print("MACE-POLAR float32 vs float64 on the scans both finished")
shared = sorted(set(res["mace_polar"]) & set(res["mace_polar_f32"]))
print(f"  {len(shared)} shared scans")
for key, label in COLS:
    if key not in next(iter(res["mace_polar"].values())):
        continue
    a = np.array([res["mace_polar"][k][key] for k in shared], float)
    b = np.array([res["mace_polar_f32"][k][key] for k in shared], float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0)
    print(f"  {label:9s} rank agreement {spearmanr(a[ok], b[ok])[0]:.2f}, median f32/f64 {np.median(b[ok] / a[ok]):.2f}")

print("\nMedian over the 25 scans (roughness in eV); spurious minima summed")
print(f"{'model':15s}" + "".join(f"{c:>10s}" for _, c in COLS) + f"{'spur.min':>10s}")
for m in MODELS:
    vals = [np.nanmedian([res[m][k].get(key, np.nan) for k in res[m]]) for key, _ in COLS]
    spur = sum(int(res[m][k].get("n_spurious_minima", 0)) for k in res[m])
    print(f"{m:15s}" + "".join(f"{v:10.4f}" for v in vals) + f"{spur:10d}")

print("\nWorst bond per molecule: compression roughness within 5 eV | whole compression branch")
print(f"{'molecule':24s}" + "".join(f"{m[:12]:>22s}" for m in MODELS))
for name in NAMES:
    cells = []
    for m in MODELS:
        ms = [v for k, v in res[m].items() if k.startswith(name + "|")]
        w = np.nanmax([x.get("rough_compress_le5eV", np.nan) for x in ms])
        f = np.nanmax([x.get("detrended_roughness_compress", np.nan) for x in ms])
        cells.append(f"{w:.4f} | {f:8.3f}")
    print(f"{name:24s}" + "".join(f"{c:>22s}" for c in cells))

print("\nScans whose minimum is not near the bond length (r_min/r_cov outside 0.75-1.25)")
for m in MODELS:
    odd = {k: round(v["r_min_over_rcov"], 2) for k, v in res[m].items() if not 0.75 <= v["r_min_over_rcov"] <= 1.25}
    print(f"  {m}: {odd}")

print("\nSpurious minima by branch (model: compress / stretch)")
for m in MODELS:
    rows = json.load(open(out / f"{m}.json"))
    br = {"compress": 0, "stretch": 0}
    for r in rows:
        for d in r["metrics"].get("spurious_minima_detail", []):
            br[d["branch"]] += 1
    print(f"  {m}: {br['compress']} / {br['stretch']}")
