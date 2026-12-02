"""Short-contact scans of the 39 stability-test molecules: what blows MACE-OFF23-L up?

Its 5,000 K blow-ups are single-step force spikes from normal-looking geometries, far beyond the 0.1-2.5 eV
holes of the heavy-atom bond scans; BSCT scans no bond to hydrogen and stops at 0.5 x r_cov. Here single atoms
are pushed into short contacts that MD at 5,000 K can reach, on the DFT-minimum frame of each molecule (the
same geometry for every model):
  XH  per X-H bond type present (X = C, N, O, P, S; the bond nearest the centre of mass): the H alone moves along
      the bond, from 0.05 A to 2 x (r_cov,X + r_cov,H)
  HH  the closest H...H pair: one H moves toward the other, from 0.05 A to their distance
  HX  the closest H...heavy pair not bonded to each other: the H moves toward the heavy atom
  XX  the closest heavy...heavy pair not bonded to each other: the lighter atom moves toward the other
120 points per scan (40 from 0.05 to 0.6 A, 80 from 0.6 A outward), plus the unperturbed molecule as the energy
reference. Models through the MD wrappers of
stability_md.py (float32, boxed and charged exactly as in the MD); `mace_off_l_f64` is MACE-OFF23-L in float64
as a precision control. The molecules are results/stability_md/md_set/*.xyz (bsct485_select.py).

Usage: python scripts/short_contact/hcontact_scan.py prepare | run MODEL [MODEL ...]
Outputs: results/short_contact/scans.json, results/short_contact/<model>.npz
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stability_md"))
import stability_md as pm
import torch
import torch_sim as ts
import ase.io
from ase.data import covalent_radii

SET = ROOT / "results" / "stability_md" / "md_set"
OUT = ROOT / "results" / "short_contact"
BOND_SCALE = 1.25
CAP = {"orbmol_v2": 6000, "mace_omol": 3000, "esen_sm_cons": 6000, "uma_s": 6000, "mace_polar": 2500,
       "mace_off_l": 1500, "mace_off_l_f64": 1500}


def grid(d_hi):
    return np.concatenate([np.linspace(0.05, 0.6, 40, endpoint=False), np.linspace(0.6, d_hi, 80)])


def molecules():
    return pm.load_xyzdir(SET)          # boxed exactly as in the MD runs


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    mols, names = molecules()
    scans = []
    for name, a in zip(names, mols):
        Z, pos, sym, n = a.numbers, a.positions, a.get_chemical_symbols(), len(a)
        rc = covalent_radii[Z]
        D = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        bonded = (D < BOND_SCALE * (rc[:, None] + rc[None])) & ~np.eye(n, dtype=bool)
        com = a.get_center_of_mass()
        add = lambda kind, pair, fixed, mover, d_hi: scans.append(dict(
            molecule=name, kind=kind, pair=pair, fixed=int(fixed), mover=int(mover), d0=float(D[fixed, mover]),
            d=grid(d_hi).tolist()))
        best = {}
        for i in range(n):
            for j in range(n):
                if Z[i] != 1 and Z[j] == 1 and bonded[i, j]:
                    s = float(np.linalg.norm((pos[i] + pos[j]) / 2 - com))
                    if sym[i] not in best or s < best[sym[i]][0]:
                        best[sym[i]] = (s, i, j)
        for X, (_, i, j) in sorted(best.items()):
            add("XH", f"{X}-H", i, j, 2 * (rc[i] + rc[j]))
        H = np.where(Z == 1)[0]
        if len(H) >= 2:
            sub = D[np.ix_(H, H)] + 1e9 * np.eye(len(H))
            p, q = np.unravel_index(int(np.argmin(sub)), sub.shape)
            add("HH", "H...H", H[p], H[q], D[H[p], H[q]])
        cand = [(D[h, x], x, h) for h in H for x in range(n) if Z[x] != 1 and not bonded[h, x]]
        if cand:
            _, x, h = min(cand)
            add("HX", f"{sym[x]}...H", x, h, D[h, x])
        heavy = np.where(Z != 1)[0]
        cand = [(D[p, q], p, q) for k, p in enumerate(heavy) for q in heavy[k + 1:] if not bonded[p, q]]
        if cand:
            _, p, q = min(cand)
            fixed, mover = (p, q) if a[p].mass >= a[q].mass else (q, p)
            add("XX", f"{sym[fixed]}...{sym[mover]}", fixed, mover, D[p, q])
    json.dump(dict(scans=scans), open(OUT / "scans.json", "w"), indent=1)
    kinds = {}
    for s in scans:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    print(f"{len(scans)} scans over {len(names)} molecules: {kinds}", flush=True)


def load(name):
    if name != "mace_off_l_f64":
        return pm.load_model(name), torch.float32
    from mace.calculators import mace_off
    from torch_sim.models.mace import MaceModel
    calc = mace_off(model="large", device="cuda", default_dtype="float64")
    return MaceModel(calc.models[0], device=pm.DEV, dtype=torch.float64, compute_stress=False), torch.float64


def state(atoms_list, dtype):
    st = ts.initialize_state(atoms_list, pm.DEV, dtype)
    n = st.n_systems
    return ts.SimState.from_state(st, charge=torch.zeros(n, device=pm.DEV, dtype=dtype), spin=torch.ones(n, device=pm.DEV, dtype=dtype))


def evaluate(model, dtype, frames, cap):
    E, F, i = [], [], 0
    while i < len(frames):
        k = max(1, cap // len(frames[0]))
        try:
            o = model(state(frames[i:i + k], dtype))
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or cap <= len(frames[0]):
                raise
            torch.cuda.empty_cache(); cap //= 2
            continue
        E.extend(o["energy"].detach().double().cpu().numpy())
        F.append(o["forces"].detach().double().cpu().numpy().reshape(-1, len(frames[0]), 3))
        i += k
    return np.array(E), np.concatenate(F), cap


def run(name):
    path = OUT / f"{name}.npz"
    if path.exists():
        print(f"{name}: already done", flush=True); return
    scans = json.load(open(OUT / "scans.json"))["scans"]
    mols, names = molecules()
    mol = dict(zip(names, mols))
    t0 = time.perf_counter()
    model, dtype = load(name)
    cap, res = CAP[name], {}
    ref = {}
    for nm, a in mol.items():
        e, _, cap = evaluate(model, dtype, [a], cap)
        ref[nm] = float(e[0])
    for k, s in enumerate(scans):
        a = mol[s["molecule"]]
        u = a.positions[s["mover"]] - a.positions[s["fixed"]]; u /= np.linalg.norm(u)
        frames = []
        for d in s["d"]:
            b = a.copy()
            b.positions[s["mover"]] = a.positions[s["fixed"]] + d * u
            frames.append(b)
        E, F, cap = evaluate(model, dtype, frames, cap)
        res[str(k)] = dict(E=E, E_ref=ref[s["molecule"]], F_mover=F[:, s["mover"]], F_fixed=F[:, s["fixed"]],
                           Fmax=np.linalg.norm(F, axis=2).max(axis=1), u=u)
    np.savez_compressed(path, **{k: np.array(v, dtype=object) for k, v in res.items()})
    print(f"{name}: {len(scans)} scans in {time.perf_counter() - t0:.0f} s", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        for m in sys.argv[2:]:
            run(m)
