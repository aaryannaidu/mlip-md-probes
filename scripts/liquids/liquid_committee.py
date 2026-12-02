"""Condensed-phase committee on the frames of the liquid runs (liquid_md.py).

Every model evaluates energy, stress and forces on common frames taken from all four models'
trajectories of each liquid: 10 frames from the NVT stage at the experimental density (frames
30-48, cell fixed) and 10 from the NPT production half (frames >= 320). Per frame and model:
energy per molecule, virial pressure plus the classical kinetic term N k T / V at 298 K, and
per-atom forces. Output: results/liquids/committee/<model>.npz and committee.json. Needs the
frames.npz of the 16 liquid runs.

Usage: python scripts/liquids/liquid_committee.py [model ...]        default: all five models
       python scripts/liquids/liquid_committee.py --summary          tables from the saved files
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
import liquid_md as L   # sets PYTORCH_CUDA_ALLOC_CONF before importing torch
import torch
from torch_sim.units import MetalUnits

MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
SOURCES = ["uma_s", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["acetonitrile", "water", "carbon_tetrachloride", "methanol"]
NVT_FRAMES = list(range(30, 49, 2))              # 10 frames, steps 3100-4900: NVT at rho_exp
NPT_FRAMES = list(range(320, 541, 24))[:10]      # 10 frames, steps >= 32100: NPT production
KB = 8.617333e-5
T_K = 298.0
OUT = L.OUT / "committee"


def frames_of(source, liquid):
    f = np.load(L.OUT / source / liquid / "frames.npz", allow_pickle=True)
    return f["positions"], f["cells"], [str(s) for s in f["symbols"]], int(f["n_per_mol"])


def evaluate(model_name):
    from ase import Atoms
    model = L.load_model(model_name, stress=True)
    out = {}
    t0 = time.perf_counter()
    for liq in LIQUIDS:
        for src in SOURCES:
            pos, cells, sym, npm = frames_of(src, liq)
            for stage, idx in (("nvt", NVT_FRAMES), ("npt", NPT_FRAMES)):
                E, P, F = [], [], []
                for k in idx:
                    atoms = Atoms(sym, positions=pos[k].astype(float), cell=cells[k].astype(float), pbc=True)
                    s = L.make_state([atoms])
                    o = model(s)
                    vol = float(torch.det(s.cell[0]))
                    e = float(o["energy"][0])
                    p_vir = -float(torch.trace(o["stress"][0])) / 3
                    p = (p_vir + len(atoms) * KB * T_K / vol) / MetalUnits.pressure
                    E.append(e); P.append(p); F.append(o["forces"].detach().cpu().numpy().astype(np.float32))
                out[f"{liq}|{src}|{stage}"] = dict(E=np.array(E), P=np.array(P), F=np.stack(F), idx=np.array(idx), n_mol=len(sym) // npm)
            print(f"{model_name} {liq} {src}: done ({time.perf_counter() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{model_name}.npz", **{k: np.array(v, dtype=object) for k, v in out.items()})
    del model
    torch.cuda.empty_cache()


def load(model_name):
    d = np.load(OUT / f"{model_name}.npz", allow_pickle=True)
    return {k: d[k].item() for k in d}


def summary():
    res = {m: load(m) for m in MODELS if (OUT / f"{m}.npz").exists()}
    models = list(res)
    runs = {}
    for src in SOURCES:
        for liq in LIQUIDS:
            s = json.load(open(L.OUT / src / liq / "summary.json"))
            runs[(liq, src)] = s
    table = {}
    print(f"committee of {models}")
    print("\nA. energy per molecule on COMMON frames, relative to the median of the other models (eV/molecule); "
          "mean over the 4 x 20 frames of each liquid")
    print(f"{'liquid':22s}" + "".join(f"{m:>14s}" for m in models))
    for liq in LIQUIDS:
        keys = [f"{liq}|{src}|{st}" for src in SOURCES for st in ("nvt", "npt")]
        e = {m: np.concatenate([res[m][k]["E"] / res[m][k]["n_mol"] for k in keys]) for m in models}
        dev = {m: float(np.mean(e[m] - np.median(np.stack([e[o] for o in models if o != m]), axis=0))) for m in models}
        table[f"E_dev|{liq}"] = dev
        print(f"{liq:22s}" + "".join(f"{dev[m]:+14.4f}" for m in models))
    print("\nB. pressure on the NVT frames at the experimental density (bar; mean over 40 frames) vs the model's own NPT density error")
    print(f"{'liquid':22s}{'model':12s}{'P(rho_exp)':>12s}{'rho_NPT-rho_exp':>16s}{'sign ok':>8s}")
    hits, n, xs, ys = 0, 0, [], []
    for liq in LIQUIDS:
        for m in models:
            P = np.concatenate([res[m][f"{liq}|{src}|nvt"]["P"] for src in SOURCES])
            if (liq, m) in runs:
                d = runs[(liq, m)]["rho_mean"] - runs[(liq, m)]["rho_exp"]
                ok = (P.mean() < 0) == (d > 0)
                hits += ok; n += 1; xs.append(P.mean()); ys.append(d)
                print(f"{liq:22s}{m:12s}{P.mean():12.0f}{d:+16.4f}{'yes' if ok else 'NO':>8s}")
                table[f"P_exp|{liq}|{m}"] = float(P.mean())
            else:
                print(f"{liq:22s}{m:12s}{P.mean():12.0f}{'(no NPT run)':>16s}")
                table[f"P_exp|{liq}|{m}"] = float(P.mean())
    from scipy.stats import spearmanr
    print(f"   sign matches {hits}/{n}; Spearman(P at rho_exp, density error) {spearmanr(xs, ys)[0]:+.2f}")
    print("\nC. sanity: each model's pressure on its OWN NPT frames (bar; should be ~1 atm) and on the other models' NPT frames")
    for liq in LIQUIDS:
        row = []
        for m in models:
            own = res[m][f"{liq}|{m}|npt"]["P"].mean() if m in SOURCES else float("nan")
            others = np.concatenate([res[m][f"{liq}|{src}|npt"]["P"] for src in SOURCES if src != m]).mean()
            row.append(f"{m} own {own:6.0f} others {others:6.0f}")
        print(f"{liq:22s}" + " | ".join(row))
    print("\nD. force disagreement per element on the NVT frames: RMS over atoms of |F_model - median F of the others| (eV/A)")
    for liq in LIQUIDS:
        keys = [f"{liq}|{src}|nvt" for src in SOURCES]
        sym = frames_of(SOURCES[0], liq)[2]
        elems = sorted(set(sym))
        print(f"{liq:22s}" + "".join(f"{m:>22s}" for m in models))
        for el in elems:
            sel = np.array([s == el for s in sym])
            cells = []
            for m in models:
                devs = []
                for k in keys:
                    F = {o: res[o][k]["F"] for o in models}
                    med = np.median(np.stack([F[o] for o in models if o != m]), axis=0)
                    devs.append(np.sqrt(np.mean(np.sum((F[m][:, sel] - med[:, sel]) ** 2, axis=-1))))
                cells.append(f"{np.mean(devs):22.3f}")
            print(f"   {el:19s}" + "".join(cells))
    json.dump(table, open(OUT / "committee.json", "w"), indent=1)


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        for m in sys.argv[1:] or MODELS:
            if (OUT / f"{m}.npz").exists():
                print(f"{m}: already done", flush=True); continue
            evaluate(m)
        summary()
