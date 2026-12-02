"""The 485 BSCT-SPICE bond scans with the five OMol25-trained models and MACE-OFF23-L.

Data: github.com/ryanliu30/bsct, bsct_spice/<bond>/<id>/atoms_<i>.xyz (100 frames per molecule with the
wB97M-D3(BJ)/def2-TZVPPD energy and forces) and partition.npz. Only the data files are read; the
repository's code is not executed. BSCT_DATA points to the bsct_spice folder (default
external/bsct/bsct_spice).

Stages (OUT = results/bond_scans_485):
  prepare         read all frames once -> OUT/dft.npz (positions, numbers, DFT energy and forces, bond coordinate)
  run MODEL ...   batched energies and forces through the TorchSim wrappers of liquid_md.py -> OUT/<model>.npz
                  (charge 0, spin 1). Set LIQ_DTYPE=float64 for the MACE models (output <model>_f64.npz): their
                  float32 energies carry rounding kinks (float64_control.py, float64_farwall.py).
Usage: python scripts/bond_scans/bsct485_scan.py prepare | run <model> [--limit N]
       LIQ_DTYPE=float64 python scripts/bond_scans/bsct485_scan.py run mace_omol
"""
import os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BSCT_DATA", ROOT / "external" / "bsct" / "bsct_spice"))
OUT = ROOT / "results" / "bond_scans_485"
MAX_ATOMS = {"orbmol_v2": 6000, "mace_omol": 3000, "esen_sm_cons": 6000, "uma_s": 6000, "mace_polar": 2500, "mace_off_l": 1500}


def prepare():
    import ase.io
    OUT.mkdir(parents=True, exist_ok=True)
    out, t0 = {}, time.time()
    for bond in sorted(os.listdir(DATA)):
        for sid in sorted(os.listdir(DATA / bond)):
            d = DATA / bond / sid
            part = dict(np.load(d / "partition.npz"))
            lo, hi, n = part["perturb_range"][:3]; n = int(n)
            frames = [ase.io.read(d / f"atoms_{i}.xyz") for i in range(n)]
            E = np.array([f.get_potential_energy() for f in frames])
            out[f"{bond}|{sid}"] = dict(numbers=frames[0].numbers.copy(), positions=np.stack([f.positions for f in frames]),
                                        E=E, F=np.stack([f.get_forces() for f in frames]), r=np.linspace(lo, hi, n),
                                        smiles=str(frames[0].info.get("smiles", "")), partition={k: np.array(v) for k, v in part.items()})
    np.savez_compressed(OUT / "dft.npz", **{k: np.array(v, dtype=object) for k, v in out.items()})
    print(f"prepared {len(out)} scans in {time.time() - t0:.0f} s; partition keys {sorted(part)}", flush=True)


def run(name, limit=None):
    sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
    import liquid_md as L
    import torch
    from ase import Atoms
    d = np.load(OUT / "dft.npz", allow_pickle=True)
    keys = sorted(d.files)[:limit] if limit else sorted(d.files)
    tag = name + ("_f64" if L.DTYPE_NAME == "float64" else "")
    path = OUT / (f"{tag}_test.npz" if limit else f"{tag}.npz")
    if path.exists():
        print(f"{tag}: already done", flush=True); return
    part = path.with_suffix(".part.npz")          # resumable: an interrupted run continues from the last partial save
    res = {}
    if part.exists():
        p = np.load(part, allow_pickle=True); res = {k: p[k].item() for k in p.files}
        print(f"{tag}: resuming with {len(res)} scans done", flush=True)

    def save(target):
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: np.array(v, dtype=object) for k, v in res.items()})
        os.replace(tmp, target)

    if name == "mace_off_l":      # BSCT's published external baseline ("MACE Large, trained on SPICE"): MACE-OFF23 large
        from mace.calculators import mace_off
        from torch_sim.models.mace import MaceModel
        calc = mace_off(model="large", device=L.DEV.type, default_dtype=L.DTYPE_NAME)
        model = MaceModel(calc.models[0], device=L.DEV, dtype=L.DTYPE, compute_stress=False)
    else:
        model = L.load_model(name, stress=False)
    cap, t0, n_pts = MAX_ATOMS[name], time.time(), 0
    for j, k in enumerate(keys):
        if k in res:
            continue
        s = d[k].item()
        frames = [Atoms(numbers=s["numbers"], positions=p) for p in s["positions"]]
        E, F, i = [], [], 0
        while i < len(frames):
            n = max(1, cap // len(frames[0]))
            try:
                st = L.make_state(frames[i:i + n])
                o = model(st)
            except RuntimeError as exc:           # includes torch.OutOfMemoryError and TorchScript's wrapped OOM
                if "out of memory" not in str(exc).lower() or cap <= len(frames[0]):
                    raise
                torch.cuda.empty_cache(); cap = max(cap // 2, len(frames[0]))
                print(f"  OOM, batch limit now {cap} atoms", flush=True); continue
            E.extend(o["energy"].detach().double().cpu().numpy())
            F.append(o["forces"].detach().double().cpu().numpy().reshape(-1, len(frames[0]), 3))
            i += n
        res[k] = dict(E=np.array(E), F=np.concatenate(F).astype(np.float32))
        n_pts += len(frames)
        if (j + 1) % 50 == 0 or j + 1 == len(keys):
            print(f"{tag}: {j + 1}/{len(keys)} scans, {time.time() - t0:.0f} s ({1e3 * (time.time() - t0) / n_pts:.1f} ms/point)", flush=True)
            save(part)
    save(path)
    part.unlink(missing_ok=True)
    print(f"{tag}: done, {len(res)} scans in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
        for m in [a for a in sys.argv[2:] if not a.startswith("--") and not a.isdigit()]:
            run(m, lim)
