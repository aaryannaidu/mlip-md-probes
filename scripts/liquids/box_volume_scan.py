"""Box-volume scan of the four simulated liquids: a static equation of state of packed liquid boxes,
evaluated by all five models on common configurations, with no MD.

Stages (everything is resumable and skips finished work; outputs in results/box_scan/<builder>/):
  prepare   Build boxes (liquid_md.build_box, the builder of the liquid runs: ~600 atoms, random insertion
            at 0.75 x rho_exp), minimise with the builder model (FIRE, fixed cell), compress stepwise to
            rho_exp (rigid-molecule scaling + FIRE), minimise again, then step the volume from the
            rho_exp structure along two branches (down to 0.70 V_exp, up to 1.25 V_exp), scaling the
            cell and the rigid molecular centres together and re-minimising at every volume. Also
            relaxes the monomer in vacuum. Output: <builder>/static_boxes.npz, <builder>/monomers.npz.
  thermal   Variant with thermal configurations (short builder-model NVT instead of minimisation): from
            the rho_exp minimum, 1 ps NVT Langevin at T_exp, then for each volume of two branches
            (1.00, 0.90, 0.80 and 1.10, 1.20, 1.30) 0.5 ps re-equilibration and 0.5 ps sampling (10
            frames). dt 2 fs, hydrogen mass 4 u, as in the liquid runs. Output: <builder>/thermal_boxes.npz.
  evaluate  Each model evaluates energy, stress and forces on every configuration of a set (single
            points), plus the monomer: energy on the builder-relaxed geometry and after its own FIRE
            relaxation. Output: <builder>/<model>_<set>.npz, <builder>/<model>_monomer.json.
Pressure, cohesive energy and the zero-pressure volume are computed without a GPU by box_scan_analysis.py.

Usage:
  python scripts/liquids/box_volume_scan.py prepare  [--builder orbmol_v2] [--seeds 0 1] [--liquids water ...] [--quick]
  python scripts/liquids/box_volume_scan.py thermal  [--builder orbmol_v2] [--seeds 0] [--quick]
  python scripts/liquids/box_volume_scan.py evaluate [model ...] [--builder orbmol_v2] [--set static|thermal]
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
sys.path.insert(0, str(ROOT / "scripts" / "nonbonded"))
import liquid_md as L          # sets PYTORCH_CUDA_ALLOC_CONF before importing torch
import torch
import torch_sim as ts
from torch_sim.units import MetalUnits
from ase import Atoms
from nb_probes import build_monomer, load_liquids

MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
LIQUIDS = ["water", "methanol", "acetonitrile", "carbon_tetrachloride"]
OUT = L.OUT.parent / "box_scan"
F_DOWN = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]      # volume / V_exp, from the rho_exp structure downward
F_UP = [1.05, 1.10, 1.15, 1.20, 1.25]
FIRE_START, FIRE_COMPRESS, FIRE_EXP, FIRE_STEP, FIRE_MONO = 200, 50, 400, 100, 200
N_COMPRESS_STAGES = 5
T_DOWN, T_UP = [0.90, 0.80], [1.10, 1.20, 1.30]   # thermal variant branches (1.00 is sampled first)
N_EQ0, N_EQ, N_SAMPLE, SAMPLE_EVERY = 500, 250, 250, 25   # steps: 1 ps, 0.5 ps, 0.5 ps, 10 frames


def liquids_by_tag():
    return {l["name"].replace(" ", "_"): l for l in load_liquids(L.LIQUIDS_CSV)}


def save_obj(path, d):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **{k: np.array(v, dtype=object) for k, v in d.items()})
    os.replace(tmp, path)


def load_obj(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k].item() for k in d}


def to_atoms(sym, positions, cell=None):
    if cell is None:
        return Atoms(sym, positions=np.asarray(positions, float))
    return Atoms(sym, positions=np.asarray(positions, float), cell=np.asarray(cell, float), pbc=True)


def fire_relax(model, atoms, n_steps):
    """FIRE at fixed cell; returns relaxed atoms, energy (eV), max |F| (eV/A)."""
    s = L.make_state([atoms])
    fire = ts.fire_init(s, model)
    for _ in range(n_steps):
        fire = ts.fire_step(fire, model)
    out = atoms.copy()
    out.positions = fire.positions.detach().cpu().numpy()
    if out.pbc.any():
        out.wrap()
    o = model(L.make_state([out]))
    return out, float(o["energy"][0]), float(o["forces"].detach().norm(dim=1).max())


def scaled(atoms, factor, npm):
    """Cell and rigid molecular centres scaled by `factor` (liquid_md.scale_box on a fresh state)."""
    s = L.scale_box(L.make_state([atoms]), factor, npm)
    return to_atoms(atoms.get_chemical_symbols(), s.positions.cpu().numpy(), s.cell[0].cpu().numpy())


def prepare(builder, seeds, liquids, quick):
    D = OUT / builder
    D.mkdir(parents=True, exist_ok=True)
    f_down, f_up = ([0.90], [1.10]) if quick else (F_DOWN, F_UP)
    n_start, n_comp, n_exp, n_step = (20, 10, 20, 20) if quick else (FIRE_START, FIRE_COMPRESS, FIRE_EXP, FIRE_STEP)
    liqs = liquids_by_tag()
    path = D / ("static_boxes_quick.npz" if quick else "static_boxes.npz")
    boxes = load_obj(path) if path.exists() else {}
    model = L.load_model(builder, stress=True)
    for tag in liquids:
        liq = liqs[tag]
        for seed in seeds:
            if f"{tag}|{seed}|1.00" in boxes and all(f"{tag}|{seed}|{f:.2f}" in boxes for f in f_down + f_up):
                print(f"{tag} seed {seed}: already prepared", flush=True); continue
            t0 = time.perf_counter()
            box, npm = L.build_box(liq, L.N_ATOMS, seed)
            sym = box.get_chemical_symbols()
            boxes[f"{tag}|symbols"] = dict(symbols=sym, n_per_mol=npm, T_K=float(liq["T_K"]), rho_exp=float(liq["rho_exp"]),
                                           mass_amu=float(box.get_masses().sum()))
            atoms, e, fmax = fire_relax(model, box, n_start)
            lin = float(box.info["start_frac"]) ** (1 / 3)        # L_target / L_start
            for _ in range(N_COMPRESS_STAGES):
                atoms, e, fmax = fire_relax(model, scaled(atoms, lin ** (1 / N_COMPRESS_STAGES), npm), n_comp)
            atoms, e, fmax = fire_relax(model, atoms, n_exp)
            rho = boxes[f"{tag}|symbols"]["mass_amu"] * L.AMU_A3_TO_G_CM3 / atoms.get_volume()
            print(f"{tag} seed {seed}: at rho_exp {rho:.4f} (target {liq['rho_exp']}), E {e:.2f} eV, fmax {fmax:.3f} eV/A, "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
            boxes[f"{tag}|{seed}|1.00"] = dict(positions=atoms.positions.astype(np.float32), cell=atoms.cell.array.copy(), E_builder=e, fmax=fmax)
            for branch in (f_down, f_up):
                cur, prev = atoms, 1.0
                for f in branch:
                    cur, e, fmax = fire_relax(model, scaled(cur, (f / prev) ** (1 / 3), npm), n_step)
                    prev = f
                    boxes[f"{tag}|{seed}|{f:.2f}"] = dict(positions=cur.positions.astype(np.float32), cell=cur.cell.array.copy(), E_builder=e, fmax=fmax)
                    print(f"  V/V_exp {f:.2f}: E {e:.2f} eV, fmax {fmax:.3f}", flush=True)
            save_obj(path, boxes)
            print(f"{tag} seed {seed}: done in {time.perf_counter() - t0:.0f} s", flush=True)
    del model
    torch.cuda.empty_cache()
    # Monomer relaxed by the builder in vacuum (common geometry for the cohesive-energy reference).
    mpath = D / "monomers.npz"
    mono = load_obj(mpath) if mpath.exists() else {}
    todo = [t for t in liquids if t not in mono]
    if todo:
        mm = L.load_model(builder, stress=False)
        for tag in todo:
            a0 = build_monomer(liqs[tag]["smiles"])
            a, e, fmax = fire_relax(mm, a0, FIRE_MONO)
            mono[tag] = dict(symbols=a.get_chemical_symbols(), positions=a.positions.copy(), E_builder=e, fmax=fmax)
            print(f"monomer {tag}: E {e:.3f} eV, fmax {fmax:.4f}", flush=True)
        save_obj(mpath, mono)
        del mm
        torch.cuda.empty_cache()


def thermal(builder, seeds, liquids, quick):
    D = OUT / builder
    static = load_obj(D / ("static_boxes_quick.npz" if quick else "static_boxes.npz"))
    path = D / ("thermal_boxes_quick.npz" if quick else "thermal_boxes.npz")
    out = load_obj(path) if path.exists() else {}
    t_down, t_up = ([0.90], [1.10]) if quick else (T_DOWN, T_UP)
    n_eq0, n_eq, n_sample, every = (20, 10, 20, 5) if quick else (N_EQ0, N_EQ, N_SAMPLE, SAMPLE_EVERY)
    model = L.load_model(builder, stress=True)
    dt = L.DT_FS * 1e-3 * MetalUnits.time
    for tag in liquids:
        meta = static[f"{tag}|symbols"]
        sym, npm, T = meta["symbols"], meta["n_per_mol"], meta["T_K"]
        kT = T * MetalUnits.temperature
        out[f"{tag}|symbols"] = meta
        for seed in seeds:
            keys = [f"{tag}|{seed}|{f:.2f}" for f in [1.0] + t_down + t_up]
            if all(k in out for k in keys):
                print(f"{tag} seed {seed}: thermal already done", flush=True); continue
            t0 = time.perf_counter()
            b = static[f"{tag}|{seed}|1.00"]
            s = L.make_state([to_atoms(sym, b["positions"], b["cell"])])
            s.masses = torch.where(s.atomic_numbers == 1, torch.full_like(s.masses, L.H_MASS), s.masses)
            s.rng = seed + 11
            md = ts.nvt_langevin_init(s, model, kT=kT)
            step = lambda m: ts.nvt_langevin_step(m, model, dt=dt, kT=kT, gamma=L.GAMMA_PS / MetalUnits.time)
            for _ in range(n_eq0):
                md = step(md)
            pos0, cell0, mom0 = md.positions.clone(), md.cell.clone(), md.momenta.clone()
            for branch in ([1.0] + t_down, t_up):
                md.positions, md.cell, md.momenta = pos0.clone(), cell0.clone(), mom0.clone()
                md = L.recompute(model, md)
                prev = 1.0
                for f in branch:
                    if f != 1.0:
                        md = L.recompute(model, L.scale_box(md, (f / prev) ** (1 / 3), npm))
                    prev = f
                    for _ in range(n_eq):
                        md = step(md)
                    P, C, E, TT = [], [], [], []
                    for k in range(n_sample):
                        md = step(md)
                        if (k + 1) % every == 0:
                            P.append(md.positions.detach().cpu().numpy().astype(np.float32))
                            C.append(md.cell[0].detach().cpu().numpy().copy())
                            E.append(float(md.energy[0]))
                            TT.append(float(ts.calc_kT(masses=md.masses, momenta=md.momenta, system_idx=md.system_idx)[0]) / MetalUnits.temperature)
                    out[f"{tag}|{seed}|{f:.2f}"] = dict(positions=np.stack(P), cells=np.stack(C), E_builder=np.array(E), T_K=np.array(TT))
                    print(f"{tag} seed {seed} V/V_exp {f:.2f}: T {np.mean(TT):.0f} K, E {np.mean(E):.2f} eV ({time.perf_counter() - t0:.0f} s)", flush=True)
            save_obj(path, out)
    del model
    torch.cuda.empty_cache()


def evaluate(models, builder, which, quick):
    D = OUT / builder
    boxes = load_obj(D / (f"{which}_boxes_quick.npz" if quick else f"{which}_boxes.npz"))
    mono_geo = load_obj(D / "monomers.npz")
    keys = [k for k in boxes if not k.endswith("|symbols")]
    for name in models:
        out_path = D / (f"{name}_{which}_quick.npz" if quick else f"{name}_{which}.npz")
        if out_path.exists():
            print(f"{name} {which}: already done", flush=True)
        else:
            t0 = time.perf_counter()
            model = L.load_model(name, stress=True)
            res = {}
            for key in keys:
                tag = key.split("|")[0]
                sym = boxes[f"{tag}|symbols"]["symbols"]
                b = boxes[key]
                if which == "static":
                    o = model(L.make_state([to_atoms(sym, b["positions"], b["cell"])]))
                    res[key] = dict(E=float(o["energy"][0]), stress=o["stress"][0].detach().cpu().numpy().astype(float),
                                    forces=o["forces"].detach().cpu().numpy().astype(np.float32))
                else:
                    E, S, F = [], [], []
                    for k in range(len(b["positions"])):
                        o = model(L.make_state([to_atoms(sym, b["positions"][k], b["cells"][k])]))
                        E.append(float(o["energy"][0])); S.append(o["stress"][0].detach().cpu().numpy().astype(float))
                        F.append(o["forces"].detach().cpu().numpy().astype(np.float32))
                    res[key] = dict(E=np.array(E), stress=np.stack(S), forces=np.stack(F))
            save_obj(out_path, res)
            print(f"{name} {which}: {len(keys)} configurations in {time.perf_counter() - t0:.0f} s", flush=True)
            del model
            torch.cuda.empty_cache()
        # Monomer references: one file per model and builder, filled for every liquid in monomers.npz
        # (a quick run writes a separate file, so it cannot leave a partial full one behind).
        mpath = D / (f"{name}_monomer_quick.json" if quick else f"{name}_monomer.json")
        mono = json.load(open(mpath)) if mpath.exists() else {}
        if any(tag not in mono for tag in mono_geo):
            mm = L.load_model(name, stress=False)
            for tag, g in mono_geo.items():
                if tag in mono:
                    continue
                a0 = to_atoms(g["symbols"], g["positions"])
                e_common = float(mm(L.make_state([a0]))["energy"][0])
                try:
                    a, e_own, fmax = fire_relax(mm, a0, FIRE_MONO)
                except Exception as exc:   # noqa: BLE001
                    print(f"  {name} monomer FIRE failed for {tag}: {exc}", flush=True)
                    e_own, fmax = float("nan"), float("nan")
                mono[tag] = dict(E_common=e_common, E_own=e_own, fmax_own=fmax)
                print(f"  {name} monomer {tag}: common {e_common:.4f}, own {e_own:.4f} eV (relaxation {1e3 * (e_common - e_own):.1f} meV)", flush=True)
            json.dump(mono, open(mpath, "w"), indent=1)
            del mm
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "thermal", "evaluate"])
    ap.add_argument("models", nargs="*")
    ap.add_argument("--builder", default="orbmol_v2")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--liquids", nargs="*", default=LIQUIDS)
    ap.add_argument("--set", default="static", choices=["static", "thermal"])
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny FIRE/MD lengths, two volumes")
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.builder, a.seeds, a.liquids, a.quick)
    elif a.stage == "thermal":
        thermal(a.builder, a.seeds, a.liquids, a.quick)
    else:
        evaluate(a.models or MODELS, a.builder, a.set, a.quick)


if __name__ == "__main__":
    main()
