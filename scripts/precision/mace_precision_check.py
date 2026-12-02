"""Does float32 summation of the isolated-atom reference energies bias the MACE liquid energies?

MACE sums the per-atom reference energies E0 (C ~ -1,029 eV, Cl ~ -12,600 eV) with scatter_sum in the model's
dtype. In float32 a 600-atom CCl4 box totals -6.1e6 eV, where the spacing of representable numbers is 0.5 eV, so the
sum can be off by many eV: a constant for a given composition and atom order, which shifts every energy of that box
and produces no force. Supercells of the same box changed MACE's energy per cell by 45-165 eV
(periodic_invariance.py), while UMA-S, eSEN and OrbMol stayed within 0.003 eV.

This evaluates, in the precision set by LIQ_DTYPE (run once with float32 and once with float64):
  - the box-scan structures (OrbMol-built) at V/V_exp = 0.90, 1.00, 1.10, packings 0 and 1;
  - the model's own NPT frames 300 and 500 of the liquid runs (results/liquids/<model>/<liquid>/frames.npz,
    the boxes behind the MD enthalpies of vaporisation);
  - the box-scan monomer geometries (the cohesive-energy reference).
Usage: python scripts/precision/mace_precision_check.py mace_omol mace_polar
       LIQ_DTYPE=float64 python scripts/precision/mace_precision_check.py mace_omol mace_polar
Output: results/precision/<model>_<dtype>.json
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
import liquid_md as L
import torch
from ase import Atoms

LIQUIDS = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
OUT = L.OUT.parent / "precision"


def configs(model):
    d = np.load(L.OUT.parent / "box_scan/orbmol_v2/static_boxes.npz", allow_pickle=True)
    out = {}
    for liq in LIQUIDS:
        meta = d[f"{liq}|symbols"].item()
        for seed in (0, 1):
            for f in ("0.90", "1.00", "1.10"):
                b = d[f"{liq}|{seed}|{f}"].item()
                out[f"{liq}|static|{seed}|{f}"] = (Atoms(meta["symbols"], positions=b["positions"].astype(float), cell=b["cell"], pbc=True), meta["n_per_mol"])
        fr = np.load(L.OUT / model / liq / "frames.npz", allow_pickle=True)
        for k in (300, 500):
            out[f"{liq}|md|{k}"] = (Atoms([str(s) for s in fr["symbols"]], positions=fr["positions"][k].astype(float), cell=fr["cells"][k].astype(float), pbc=True), int(fr["n_per_mol"]))
    return out


def main(models):
    OUT.mkdir(parents=True, exist_ok=True)
    mono_geo = np.load(L.OUT.parent / "box_scan/orbmol_v2/monomers.npz", allow_pickle=True)
    for name in models:
        path = OUT / f"{name}_{L.DTYPE_NAME}.json"
        if path.exists():
            print(f"{name} {L.DTYPE_NAME}: already done", flush=True); continue
        t0 = time.perf_counter()
        model = L.load_model(name, stress=True)
        res = {}
        for key, (a, npm) in configs(name).items():
            o = model(L.make_state([a]))
            res[key] = dict(E=float(o["energy"][0]), n_mol=len(a) // npm, n_atoms=len(a),
                            P_vir_bar=float(-np.trace(o["stress"][0].detach().double().cpu().numpy()) / 3 * 1.602176634e6))
        del model; torch.cuda.empty_cache()
        mm = L.load_model(name, stress=False)
        for liq in LIQUIDS:
            g = mono_geo[liq].item()
            o = mm(L.make_state([Atoms(g["symbols"], positions=np.asarray(g["positions"], float))]))
            res[f"{liq}|monomer"] = dict(E=float(o["energy"][0]))
        del mm; torch.cuda.empty_cache()
        json.dump(res, open(path, "w"), indent=1)
        print(f"{name} {L.DTYPE_NAME}: {len(res)} energies in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["mace_omol", "mace_polar"])
