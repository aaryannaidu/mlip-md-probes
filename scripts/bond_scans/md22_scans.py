"""Reference-free bond scans on the 7 MD22 molecules, built the way BSCT-SPICE was, no DFT.

Each molecule's lowest-energy MD22 frame (PBE+MBD) is the common starting geometry for every
model. One bond per element pair is scanned: the bond is cut, and the smaller fragment moves
rigidly along the bond axis so the bond runs from 0.5x to 2x the covalent-radii sum in 100
steps. Where a pair has several bonds, the one whose midpoint is nearest the molecule's
centre of mass is used. Bonds that only occur in rings can't be cut and are skipped.
Energies and forces come from the ASE calculators of bsct_mlip_compare.py (charge 0, spin
multiplicity 1).

Metrics are the reference-free suite of the initial study (bsct_mlip_compare.reference_free_metrics)
plus roughness restricted to the points within 1 eV and 5 eV of each model's own minimum, on the
compression and stretch sides separately.

Usage (OUT_DIR = results/md22):
  python -I scripts/bond_scans/md22_scans.py prepare                pick frames and bonds -> OUT_DIR/scans.json, <molecule>.xyz
  python -I scripts/bond_scans/md22_scans.py run MODEL [MODEL ...]  evaluate -> OUT_DIR/<model>.json, <model>_forces.npz
                                                                    (MODEL_f32 = that model in float32)
  python -I scripts/bond_scans/md22_scans.py summary                per molecule x model table
MD22_DATA: folder with the public md22_<name>.npz files (default external/md22).
"""
import os, sys, json
from collections import deque
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "md22"
MD22_DATA = Path(os.environ.get("MD22_DATA", ROOT / "external" / "md22"))

NAMES = ["Ac-Ala3-NHMe", "DHA", "stachyose", "AT-AT", "AT-AT-CG-CG",
         "buckyball-catcher", "double-walled_nanotube"]
N_POINTS = 100
SCALE_RANGE = (0.5, 2.0)   # bond length / covalent-radii sum, as in BSCT-SPICE
BOND_SCALE = 1.25          # bonded if d < BOND_SCALE * (r_cov_i + r_cov_j)
WINDOWS = (1.0, 5.0)       # eV above the model's own scan minimum


def fragment(adj, start, cut):
    """Atoms reachable from `start` once the bond `cut` is removed."""
    a, b = cut
    seen, queue = {start}, deque([start])
    while queue:
        k = queue.popleft()
        for m in np.nonzero(adj[k])[0]:
            if {k, m} == {a, b} or m in seen:
                continue
            seen.add(m); queue.append(m)
    return seen


def prepare(data_dir, out_dir):
    import ase, ase.io
    from ase.data import covalent_radii
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    scans, skipped = [], {}
    for name in NAMES:
        d = np.load(Path(data_dir) / f"md22_{name}.npz", allow_pickle=False)
        k = int(np.argmin(d["E"].ravel()))
        atoms = ase.Atoms(numbers=d["z"], positions=d["R"][k])
        ase.io.write(out / f"{name}.xyz", atoms)
        n, pos, sym = len(atoms), atoms.positions, atoms.get_chemical_symbols()
        rc = covalent_radii[atoms.numbers]
        dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        adj = (dist < BOND_SCALE * (rc[:, None] + rc[None])) & ~np.eye(n, dtype=bool)
        com = atoms.get_center_of_mass()
        best, ring_only = {}, set()
        for i, j in zip(*np.nonzero(np.triu(adj))):
            i, j = int(i), int(j)
            pair = "-".join(sorted((sym[i], sym[j])))
            side_j = fragment(adj, j, (i, j))
            if i in side_j:
                ring_only.add(pair)
                continue
            side_i = set(range(n)) - side_j
            fixed, moving = (i, side_j) if len(side_j) <= len(side_i) else (j, side_i)
            mover = j if fixed == i else i
            score = float(np.linalg.norm((pos[i] + pos[j]) / 2 - com))
            if pair not in best or score < best[pair]["score"]:
                best[pair] = dict(molecule=name, pair=pair, fixed=fixed, mover=mover,
                                  moving=sorted(int(m) for m in moving), score=score,
                                  rcov_sum=float(rc[i] + rc[j]), d0=float(dist[i, j]))
        for pair in sorted(best):
            s = best[pair]
            s["r"] = (np.linspace(*SCALE_RANGE, N_POINTS) * s["rcov_sum"]).tolist()
            scans.append(s)
        skipped[name] = sorted(ring_only - set(best))
        print(f"{name}: {n} atoms, frame {k}, scans {sorted(best)}, ring-only (skipped) {skipped[name]}")
    json.dump({"scans": scans, "ring_only_skipped": skipped}, open(out / "scans.json", "w"), indent=1)
    print(f"{len(scans)} scans written")


def roughness(E, window=9, poly=3):
    from scipy.signal import savgol_filter
    n = len(E)
    w = min(window, n - (1 - n % 2))
    if w < poly + 2:
        return float("nan")
    if w % 2 == 0:
        w -= 1
    return float(np.sqrt(np.mean((E - savgol_filter(E, w, poly)) ** 2)))


def window_roughness(E, side, dE_max):
    i0 = int(np.argmin(E))
    step = -1 if side == "compress" else 1
    idx, i = [i0], i0 + step
    while 0 <= i < len(E) and E[i] - E[i0] <= dE_max:
        idx.append(i); i += step
    return roughness(E[sorted(idx)]) if len(idx) >= 5 else float("nan")


def run(out_dir, models):
    import time, ase.io
    sys.path.insert(0, str(ROOT / "scripts" / "initial_study"))
    from bsct_mlip_compare import get_calculator, reference_free_metrics
    out = Path(out_dir)
    scans = json.load(open(out / "scans.json"))["scans"]
    mols = {name: ase.io.read(out / f"{name}.xyz") for name in NAMES}
    for model in models:
        t0 = time.perf_counter()
        # "<key>_f32" runs a model of bsct_mlip_compare.py in float32 (MACE-POLAR's float64 default
        # runs out of GPU memory on the 370-atom nanotube); results are saved under the alias.
        calc = get_calculator(model[:-4], dtype="float32") if model.endswith("_f32") else get_calculator(model)
        rows, forces = [], {}
        for s in scans:
            base = mols[s["molecule"]]
            u = base.positions[s["mover"]] - base.positions[s["fixed"]]
            u /= np.linalg.norm(u)
            E, F = [], []
            for L in s["r"]:
                a = base.copy()
                a.positions[s["moving"]] += (L - s["d0"]) * u
                a.info = {"charge": 0, "spin": 1}
                a.calc = calc
                E.append(float(a.get_potential_energy())); F.append(a.get_forces().astype(np.float32))
            E = np.array(E); r = np.array(s["r"])
            m = reference_free_metrics(r, E)
            for side in ("compress", "stretch"):
                for w in WINDOWS:
                    m[f"rough_{side}_le{w:g}eV"] = window_roughness(E, side, w)
            m["r_min_over_rcov"] = float(r[np.argmin(E)] / s["rcov_sum"])
            key = f"{s['molecule']}|{s['pair']}"
            rows.append(dict(molecule=s["molecule"], pair=s["pair"], r=r.tolist(), E=E.tolist(), metrics=m))
            forces[key] = np.stack(F)
            print(f"  {model} {key}: {json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items() if k in ('detrended_roughness_compress', 'rough_compress_le5eV', 'detrended_roughness_stretch', 'n_spurious_minima', 'r_min_over_rcov')})}", flush=True)
        json.dump(rows, open(out / f"{model}.json", "w"))
        np.savez_compressed(out / f"{model}_forces.npz", **forces)
        print(f"{model}: {len(rows)} scans in {time.perf_counter() - t0:.0f} s", flush=True)
        calc = None
        import torch; torch.cuda.empty_cache()


def summary(out_dir):
    out = Path(out_dir)
    cols = [("rough_compress_le1eV", "cmp<=1eV"), ("rough_compress_le5eV", "cmp<=5eV"),
            ("detrended_roughness_compress", "cmp full"), ("rough_stretch_le5eV", "str<=5eV"),
            ("detrended_roughness_stretch", "str full"), ("n_spurious_minima", "spur.min")]
    results = {p.stem: json.load(open(p)) for p in sorted(out.glob("*.json")) if p.stem not in ("scans", "metrics_v2")}
    print("Worst scan per molecule (max over its bonds); roughness in eV")
    print(f"{'molecule':24s} {'model':14s} " + " ".join(f"{c:>9s}" for _, c in cols))
    for name in NAMES:
        for model, rows in results.items():
            ms = [r["metrics"] for r in rows if r["molecule"] == name]
            vals = [np.nanmax([m.get(k, np.nan) for m in ms]) for k, _ in cols]
            print(f"{name:24s} {model:14s} " + " ".join(f"{v:9.4f}" for v in vals))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(MD22_DATA, OUT_DIR)
    elif cmd == "run":
        run(OUT_DIR, sys.argv[2:])
    elif cmd == "summary":
        summary(OUT_DIR)
