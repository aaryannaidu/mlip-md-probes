"""Bond scans of the four simulated liquid molecules (water, methanol, acetonitrile, CCl4), with the
protocol of the MD22 scans (md22_scans.py).

Geometry: the RDKit/MMFF monomer of nb_probes.build_monomer, the one the liquid boxes and the gas
phase used. One bond per element pair (the one nearest the centre of mass; all are equivalent by
symmetry here): water O-H; methanol C-O, O-H, C-H; acetonitrile C-C, C-N, C-H; CCl4 C-Cl. The bond
runs from 0.5x to 2x the covalent-radii sum in 100 points, the smaller fragment moving rigidly.
Energies and forces from the TorchSim wrappers of liquid_md.py (float32, charge 0, spin 1); the
100 points of a scan are evaluated in one batch. Output in the md22_scans format, so
scan_metrics_v2.py runs on it unchanged: OUT/scans.json, OUT/<molecule>.xyz, OUT/<model>.json,
OUT/<model>_forces.npz, plus OUT/monomers.json (single-point energy of the unperturbed monomer
per model). OUT = results/liquid_bondscans, or results/liquid_bondscans<LIQ_SCAN_TAG>.

Usage: python scripts/bond_scans/liquid_bondscans.py [model ...]     default: all five
       LIQ_DTYPE=float64 LIQ_SCAN_TAG=_f64 python scripts/bond_scans/liquid_bondscans.py mace_omol mace_polar
                                                                    (double-precision control, results/liquid_bondscans_f64)
"""
import json, os, sys, time
from collections import deque
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
sys.path.insert(0, str(ROOT / "scripts" / "nonbonded"))
import liquid_md as L
import torch
from nb_probes import build_monomer, load_liquids
from ase import Atoms
from ase.data import covalent_radii
import ase.io

MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["water", "methanol", "acetonitrile", "carbon tetrachloride"]
N_POINTS, SCALE_RANGE, BOND_SCALE = 100, (0.5, 2.0), 1.25
OUT = L.OUT.parent / ("liquid_bondscans" + os.environ.get("LIQ_SCAN_TAG", ""))   # e.g. _f64 with LIQ_DTYPE=float64


def fragment(adj, start, cut):
    a, b = cut
    seen, queue = {start}, deque([start])
    while queue:
        k = queue.popleft()
        for m in np.nonzero(adj[k])[0]:
            if {k, m} == {a, b} or m in seen:
                continue
            seen.add(m); queue.append(m)
    return seen


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    liqs = {l["name"]: l for l in load_liquids(L.LIQUIDS_CSV)}
    scans = []
    for name in LIQUIDS:
        atoms = build_monomer(liqs[name]["smiles"])
        tag = name.replace(" ", "_")
        ase.io.write(OUT / f"{tag}.xyz", atoms)
        n, pos, sym = len(atoms), atoms.positions, atoms.get_chemical_symbols()
        rc = covalent_radii[atoms.numbers]
        dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        adj = (dist < BOND_SCALE * (rc[:, None] + rc[None])) & ~np.eye(n, dtype=bool)
        com = atoms.get_center_of_mass()
        best = {}
        for i, j in zip(*np.nonzero(np.triu(adj))):
            i, j = int(i), int(j)
            pair = "-".join(sorted((sym[i], sym[j])))
            side_j = fragment(adj, j, (i, j))
            side_i = set(range(n)) - side_j
            fixed, moving = (i, side_j) if len(side_j) <= len(side_i) else (j, side_i)
            mover = j if fixed == i else i
            score = float(np.linalg.norm((pos[i] + pos[j]) / 2 - com))
            if pair not in best or score < best[pair]["score"]:
                best[pair] = dict(molecule=tag, pair=pair, fixed=fixed, mover=mover, moving=sorted(int(m) for m in moving),
                                  score=score, rcov_sum=float(rc[i] + rc[j]), d0=float(dist[i, j]))
        for pair in sorted(best):
            s = best[pair]
            s["r"] = (np.linspace(*SCALE_RANGE, N_POINTS) * s["rcov_sum"]).tolist()
            scans.append(s)
        print(f"{name}: {n} atoms, scans {sorted(best)}", flush=True)
    json.dump({"scans": scans, "ring_only_skipped": {}}, open(OUT / "scans.json", "w"), indent=1)
    return scans


def run(models):
    scans = json.load(open(OUT / "scans.json"))["scans"] if (OUT / "scans.json").exists() else prepare()
    mols = {s["molecule"]: ase.io.read(OUT / f"{s['molecule']}.xyz") for s in scans}
    monomers = json.load(open(OUT / "monomers.json")) if (OUT / "monomers.json").exists() else {}
    for model_name in models:
        if (OUT / f"{model_name}.json").exists():
            print(f"{model_name}: already done", flush=True); continue
        t0 = time.perf_counter()
        model = L.load_model(model_name, stress=False)
        rows, forces = [], {}
        for s in scans:
            base = mols[s["molecule"]]
            u = base.positions[s["mover"]] - base.positions[s["fixed"]]; u /= np.linalg.norm(u)
            frames = []
            for Lb in s["r"]:
                a = Atoms(base.get_chemical_symbols(), positions=base.positions.copy())
                a.positions[s["moving"]] += (Lb - s["d0"]) * u
                frames.append(a)
            st = L.make_state(frames)
            o = model(st)
            E = o["energy"].detach().double().cpu().numpy()
            F = o["forces"].detach().cpu().numpy()
            idx = st.system_idx.cpu().numpy()
            key = f"{s['molecule']}|{s['pair']}"
            rows.append(dict(molecule=s["molecule"], pair=s["pair"], r=list(s["r"]), E=E.tolist()))
            forces[key] = np.stack([F[idx == k] for k in range(len(frames))])
            print(f"  {model_name} {key}: wall {E[0] - E.min():.1f} eV, D {E[-1] - E.min():.2f} eV, "
                  f"min at {s['r'][int(np.argmin(E))] / s['rcov_sum']:.2f} x rcov", flush=True)
        st = L.make_state([Atoms(m.get_chemical_symbols(), positions=m.positions.copy()) for m in mols.values()])
        o = model(st)
        monomers[model_name] = dict(zip(mols.keys(), o["energy"].detach().double().cpu().numpy().tolist()))
        json.dump(rows, open(OUT / f"{model_name}.json", "w"))
        np.savez_compressed(OUT / f"{model_name}_forces.npz", **forces)
        json.dump(monomers, open(OUT / "monomers.json", "w"), indent=1)
        print(f"{model_name}: {len(rows)} scans in {time.perf_counter() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(sys.argv[1:] or MODELS)
