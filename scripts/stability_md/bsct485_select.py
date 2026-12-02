"""Choose the molecules for the stability-failure MD from the 485-scan flags and write them
as xyz files (the DFT-minimum frame of each scan). Deterministic.

Set: the MACE-OFF23-L molecules with the deepest compress-side defect reachable at 5,000 K (16); the molecules
with a stretch-side defect reachable at 2,000 K for any core model (all of them); controls with no defect
reachable at 5,000 K for any of the six models, spread over bond types (16).
Inputs: results/bond_scans_485/flagged.json (bsct485_analysis.py) and dft.npz (bsct485_scan.py prepare).
Output: results/stability_md/md_set/<bond>_<id>.xyz and selection.json (existing .xyz files there are replaced).
Usage: uv run --with numpy --with ase python scripts/stability_md/bsct485_select.py
"""
import json
from pathlib import Path
import numpy as np
from ase import Atoms
import ase.io

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "bond_scans_485"
CORE = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol_f64", "mace_polar_f64"]
fl = json.load(open(R / "flagged.json"))
d = np.load(R / "dft.npz", allow_pickle=True)
keys = sorted(d.files)
comp = sorted([f for f in fl["mace_off_l_f64"] if f["side"] == "compress"], key=lambda f: -f["depth"])
sel_c = []
for f in comp:
    if f["scan"] not in sel_c:
        sel_c.append(f["scan"])
    if len(sel_c) == 16:
        break
sel_s = sorted({f["scan"] for m in CORE for f in fl[m] if f["side"] == "stretch" and f["T_min"] == 2000} - set(sel_c))
flagged_any = {f["scan"] for m in fl for f in fl[m]}
clean = [k for k in keys if k not in flagged_any]
rng = np.random.default_rng(20261111)
by_bond = {}
for k in clean:
    by_bond.setdefault(k.split("|")[0], []).append(k)
sel_n = []
while len(sel_n) < 16:
    for b in sorted(by_bond):
        if by_bond[b] and len(sel_n) < 16:
            sel_n.append(by_bond[b].pop(int(rng.integers(len(by_bond[b])))))
out = ROOT / "results" / "stability_md" / "md_set"; out.mkdir(exist_ok=True)
for f in out.glob("*.xyz"):
    f.unlink()
sel = {}
for group, ks in (("compress_flag_mace_off", sel_c), ("stretch_flag_core_2000K", sel_s), ("control", sel_n)):
    for k in ks:
        s = d[k].item(); ok = np.isfinite(s["E"]); i = int(np.argmin(s["E"][ok]))
        name = k.replace("|", "_")
        ase.io.write(out / f"{name}.xyz", Atoms(numbers=s["numbers"], positions=s["positions"][ok][i]))
        sel[name] = dict(scan=k, group=group, n_atoms=int(len(s["numbers"])),
                         flags={m: [dict(side=f["side"], depth=round(f["depth"], 3), barrier=round(f["barrier"], 3), T_min=f["T_min"]) for f in fl[m] if f["scan"] == k] for m in fl if m != "dft"})
json.dump(sel, open(out / "selection.json", "w"), indent=1)
print({g: sum(1 for v in sel.values() if v["group"] == g) for g in ("compress_flag_mace_off", "stretch_flag_core_2000K", "control")},
      "atoms total", sum(v["n_atoms"] for v in sel.values()), "clean pool", len(clean))
for g in ("compress_flag_mace_off", "stretch_flag_core_2000K"):
    print(g, [n for n, v in sel.items() if v["group"] == g])
