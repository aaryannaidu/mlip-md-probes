"""Is MACE-OMol's broken nanotube curve the model or a code path? Energy and largest force at
the nanotube starting geometry through the ASE path of bsct_mlip_compare.py (float32, float64)
and the TorchSim MD path of stability_md.py (cuEq), next to UMA-S as a sanity reference. Also
the largest force for each MD22 molecule from the saved scan forces at the scan point nearest
the starting bond length.

Needs results/md22/ from md22_scans.py prepare and run (the .xyz files and <model>_forces.npz).
Usage: python scripts/bond_scans/nanotube_check.py"""
import sys, json
from pathlib import Path
import numpy as np, torch, ase.io

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "initial_study")); sys.path.insert(0, str(ROOT / "scripts" / "stability_md"))
out = ROOT / "results" / "md22"
a0 = ase.io.read(out / "double-walled_nanotube.xyz")

def ase_eval(calc):
    a = a0.copy(); a.info = {"charge": 0, "spin": 1}; a.calc = calc
    return a.get_potential_energy(), np.linalg.norm(a.get_forces(), axis=1).max()

from bsct_mlip_compare import get_calculator
from mace.calculators import mace_omol
for label, make in [("UMA-S (ASE)", lambda: get_calculator("uma_s")),
                    ("MACE-OMol ASE float32 (scan path)", lambda: get_calculator("mace_omol")),
                    ("MACE-OMol ASE float64", lambda: mace_omol(model="extra_large", device="cuda", default_dtype="float64"))]:
    try:
        e, f = ase_eval(make())
        print(f"{label:36s} E {e:14.3f} eV   max|F| {f:9.2f} eV/A", flush=True)
    except Exception as ex:
        print(f"{label:36s} FAILED {type(ex).__name__}: {str(ex)[:120]}", flush=True)
    torch.cuda.empty_cache()
try:
    import stability_md as pm
    m = a0.copy(); m.set_cell([60.0] * 3); m.center(); m.pbc = False
    model = pm.load_model("mace_omol")
    o = model(pm.make_state([m]))
    print(f"{'MACE-OMol TorchSim cuEq (MD path)':36s} E {float(o['energy'][0]):14.3f} eV   max|F| {float(o['forces'].norm(dim=1).max()):9.2f} eV/A")
except Exception as ex:
    print(f"MACE-OMol TorchSim FAILED {type(ex).__name__}: {str(ex)[:160]}")

print("\nLargest atomic force at the scan point nearest each starting bond length (eV/A)")
scans = json.load(open(out / "scans.json"))["scans"]
models = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar_f32"]
F = {m: np.load(out / f"{m}_forces.npz") for m in models}
print(f"{'molecule':24s}" + "".join(f"{m[:12]:>14s}" for m in models))
for name in dict.fromkeys(s["molecule"] for s in scans):
    s = next(x for x in scans if x["molecule"] == name)
    k = int(np.argmin(np.abs(np.array(s["r"]) - s["d0"])))
    key = f"{name}|{s['pair']}"
    print(f"{name:24s}" + "".join(f"{np.linalg.norm(F[m][key][k], axis=1).max():14.2f}" for m in models))
