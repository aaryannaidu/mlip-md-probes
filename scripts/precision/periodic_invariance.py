"""Periodic-cell invariance of the five models on our liquid boxes.

Hänseroth & Dreßler (arXiv:2610.00585) report UMA-S-1p2 failing their supercell, cell-choice and translation
tests; our liquid MD and box scans use UMA-S-1p1 (and four other models) in periodic boxes. A correct model
gives the same energy per atom, forces and stress for physically identical periodic systems.

Boxes (8): the four static box-scan structures at V_exp (OrbMol-built, packing 0) and one UMA-S NPT
production frame per liquid (frame 500 of results/liquids/uma_s/<liquid>/frames.npz). Variants of each box:
the same box evaluated again (noise floor), a rigid translation, a random atom permutation, an equivalent cell
choice (a, a + b, c), a rotation of positions and cell, and 2x1x1 and 2x2x2 supercells.
Reported per (model, box, variant): energy per atom difference (meV/atom), largest and RMS force difference
(meV/A, after undoing the permutation or rotation), largest stress difference (bar, after rotating back).

Usage: python scripts/precision/periodic_invariance.py [model ...]       default: the five core models
Output: results/invariance/<model>.json and a printed table.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
import liquid_md as L
import torch
from ase import Atoms

MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
OUT = L.OUT.parent / "invariance"
EV_A3_TO_BAR = 1.602176634e6


def boxes():
    out = {}
    d = np.load(L.OUT.parent / "box_scan/orbmol_v2/static_boxes.npz", allow_pickle=True)
    for liq in LIQUIDS:
        meta, b = d[f"{liq}|symbols"].item(), d[f"{liq}|0|1.00"].item()
        out[f"{liq}|static"] = Atoms(meta["symbols"], positions=b["positions"].astype(float), cell=b["cell"], pbc=True)
    for liq in LIQUIDS:
        f = np.load(L.OUT / "uma_s" / liq / "frames.npz", allow_pickle=True)
        out[f"{liq}|md"] = Atoms([str(s) for s in f["symbols"]], positions=f["positions"][500].astype(float), cell=f["cells"][500].astype(float), pbc=True)
    return out


def rotation(rng):
    q = rng.normal(size=4); w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def variants(a, rng):
    """(name, atoms, multiplicity, permutation or None, rotation or None)."""
    n = len(a)
    out = [("repeat", a.copy(), 1, None, None)]
    t = a.copy(); t.positions += np.array([0.37, 0.61, 0.13]) @ a.cell.array; t.wrap()
    out.append(("translate", t, 1, None, None))
    p = rng.permutation(n)
    out.append(("permute", a[p], 1, p, None))
    c = a.copy(); cell = a.cell.array.copy(); c.set_cell([cell[0], cell[0] + cell[1], cell[2]], scale_atoms=False); c.wrap()
    out.append(("cell_choice", c, 1, None, None))
    R = rotation(rng)
    r = a.copy(); r.set_cell(a.cell.array @ R.T, scale_atoms=False); r.positions = a.positions @ R.T
    out.append(("rotate", r, 1, None, R))
    out.append(("super_2x1x1", a.repeat((2, 1, 1)), 2, None, None))
    out.append(("super_2x2x2", a.repeat((2, 2, 2)), 8, None, None))
    return out


def evaluate(model, atoms):
    o = model(L.make_state([atoms]))
    return (float(o["energy"][0]), o["forces"].detach().double().cpu().numpy(),
            o["stress"][0].detach().double().cpu().numpy())


def run(name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    if path.exists():
        print(f"{name}: already done", flush=True); return json.load(open(path))
    model = L.load_model(name, stress=True)
    rng = np.random.default_rng(20261112)
    res, t0 = {}, time.perf_counter()
    for key, a in boxes().items():
        n = len(a)
        E0, F0, S0 = evaluate(model, a)
        for vname, b, mult, perm, R in variants(a, rng):
            try:
                E, F, S = evaluate(model, b)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                res[f"{key}|{vname}"] = dict(error="out of memory"); continue
            if perm is not None:
                Fb = np.empty_like(F); Fb[perm] = F; F = Fb
            if R is not None:
                F = F @ R; S = R.T @ S @ R
            # supercells (ase.repeat orders the atoms image by image): every image must carry the original forces
            dF = np.linalg.norm(F.reshape(mult, n, 3) - F0[None], axis=2).ravel()
            res[f"{key}|{vname}"] = dict(dE_meV_atom=1e3 * (E / mult - E0) / n, dF_max_meV=1e3 * float(dF.max()),
                                         dF_rms_meV=1e3 * float(np.sqrt(np.mean(dF ** 2))), dS_max_bar=float(np.abs(S - S0).max() * EV_A3_TO_BAR),
                                         n_atoms=len(b))
        print(f"{name} {key}: " + "  ".join(f"{v} {res[f'{key}|{v}'].get('dE_meV_atom', float('nan')):+.3f} meV/at, "
                                            f"{res[f'{key}|{v}'].get('dF_max_meV', float('nan')):.1f} meV/A, {res[f'{key}|{v}'].get('dS_max_bar', float('nan')):.0f} bar"
                                            for v in ("repeat", "translate", "permute", "cell_choice", "rotate", "super_2x1x1", "super_2x2x2")), flush=True)
    json.dump(res, open(path, "w"), indent=1)
    print(f"{name}: done in {time.perf_counter() - t0:.0f} s", flush=True)
    del model
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    for m in sys.argv[1:] or MODELS:
        run(m)
