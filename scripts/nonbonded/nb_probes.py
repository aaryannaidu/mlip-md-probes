"""Reference-free intermolecular probe: rigid dimer scans over random orientations.

Every molecule gets one geometry shared by all models (RDKit ETKDG + MMFF94, lowest of 10
conformers, centred on its centre of mass). Molecule B is a randomly rotated copy of A, moved
along a random direction until the closest A-B atom pair sits at each distance of D_GRID; the
same N_ORIENT orientations are used for every model, so model differences are paired.

Per model and configuration: interaction energy IE = E(AB) - 2 E(A) (kcal/mol) and g, the force
on B along the separation direction (kcal/mol/A). Evaluation is batched through the TorchSim
wrappers of stability_md.py (the same model setup as the MD runs, float32).

Summary quantities: second virial coefficient B2(T) from the orientation-averaged Mayer
integral, well depths, holes in the repulsive wall, energy-force consistency, the long-range
tail, and each model's deviation from the median of the others. For the 62 liquids of the
MACE-POLAR paper (SI Table 7) the summary compares B2 with the published NPT densities.

Liquids: data/liquids62_macepolar_table7.csv plus water. The module also provides build_monomer(),
random_rotation() and load_liquids(), which the liquid scripts import.
Usage:
  python scripts/nonbonded/nb_probes.py run [models...]   -> results/nonbonded/dimer_raw/ (configs.npz, <model>.npz)
  python scripts/nonbonded/nb_probes.py summary           -> results/nonbonded/nb_liquids_summary.json and printed tables
Environment: NB_GPU_FRACTION caps this process's share of GPU memory (for a GPU shared with other jobs).
"""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIQUIDS_CSV = ROOT / "data" / "liquids62_macepolar_table7.csv"
OUT_DIR = ROOT / "results" / "nonbonded" / "dimer_raw"
SUMMARY = ROOT / "results" / "nonbonded" / "nb_liquids_summary.json"

EV_TO_KCAL = 23.0605
KB_KCAL = 0.0019872041          # kcal/mol/K
A3_TO_CM3_MOL = 0.602214        # 1 A^3 per molecule = 0.602 cm^3/mol
MODELS = ["orbmol_v2", "mace_omol", "esen_sm_cons", "mace_polar", "uma_s"]
PUBLISHED = {"mace_omol": "rho_mace_omol", "mace_polar": "rho_mace_polar_1l", "uma_s": "rho_uma_s"}
N_ORIENT = 48
D_GRID = np.array([1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.25, 3.5,
                   3.75, 4.0, 4.5, 5.0, 6.0, 7.0, 8.5, 10.0])   # closest A-B contact, A
SEED = 20261021
MAX_ATOMS = {"orbmol_v2": 6000, "mace_omol": 12000, "esen_sm_cons": 8000, "mace_polar": 4000, "uma_s": 8000}
EXTRA = [dict(name="water", smiles="O", T_K="298.0", rho_exp="0.997")]
CONTACT = (D_GRID >= 2.4) & (D_GRID <= 3.25)   # typical first-shell contacts in a liquid
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def load_liquids(path):
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith("#")))
    return rows + EXTRA


def build_monomer(smiles, seed=0):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from ase import Atoms
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=10, randomSeed=seed))
    if not cids:
        cids = [AllChem.EmbedMolecule(m, randomSeed=seed, useRandomCoords=True)]
    res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=5000)
    best = cids[int(np.argmin([e for _, e in res]))]
    a = Atoms([x.GetSymbol() for x in m.GetAtoms()], positions=m.GetConformer(best).GetPositions())
    a.positions -= a.get_center_of_mass()
    return a


def random_rotation(rng):
    w, x, y, z = (q := rng.normal(size=4)) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def contact_offsets(pa, pb, u, targets):
    """For each target, the largest offset s of B along u with min |a - (b + s u)| = target."""
    diff = (pa[:, None] - pb[None]).reshape(-1, 3)
    d2, proj = (diff ** 2).sum(1), diff @ u
    dmin = lambda s: np.sqrt(np.min(d2[:, None] - 2 * s[None] * proj[:, None] + s[None] ** 2, axis=0))
    s_grid = np.arange(0.0, np.linalg.norm(pa, axis=1).max() + np.linalg.norm(pb, axis=1).max() + targets.max() + 1.0, 0.02)
    dm = dmin(s_grid)
    out = []
    for t in targets:
        below = np.where(dm < t)[0]
        i = below.max() if len(below) else 0
        lo, hi = s_grid[i], s_grid[i + 1]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dmin(np.array([mid]))[0] < t else (lo, mid)
        out.append(hi)
    return np.array(out)


def make_configs(liquids, out_dir):
    """Monomer geometries and dimer offsets, shared by all models (saved once)."""
    path = out_dir / "configs.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))["configs"].item()
    rng = np.random.default_rng(SEED)
    configs = {}
    for liq in liquids:
        a = build_monomer(liq["smiles"])
        R = np.stack([random_rotation(rng) for _ in range(N_ORIENT)])
        u = rng.normal(size=(N_ORIENT, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        pa = a.positions
        s = np.stack([contact_offsets(pa, pa @ R[o].T, u[o], D_GRID) for o in range(N_ORIENT)])
        configs[liq["name"]] = dict(symbols=a.get_chemical_symbols(), pos=pa, R=R, u=u, s=s)
    np.savez(path, configs=np.array(configs, dtype=object))
    return configs


def evaluate(model, atoms_list, max_atoms):
    """Energies (eV) and per-system forces (eV/A) for a list of molecules, in batches."""
    import torch
    import stability_md as pm
    E, F, i = [], [], 0
    while i < len(atoms_list):
        j, n = i, 0
        while j < len(atoms_list) and n + len(atoms_list[j]) <= max_atoms:
            n += len(atoms_list[j]); j += 1
        j = max(j, i + 1)
        try:
            state = pm.make_state(atoms_list[i:j])
            out = model(state)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            max_atoms = max(max_atoms // 2, 1)
            print(f"    OOM, batch limit now {max_atoms} atoms", flush=True)
            continue
        e = out["energy"].detach().double().cpu().numpy()
        f = out["forces"].detach().double().cpu().numpy()
        idx = state.system_idx.cpu().numpy()
        E.extend(e); F.extend(f[idx == k] for k in range(j - i))
        i = j
    return np.array(E), F, max_atoms


def run(liq_path, out_dir, models):
    import torch
    from ase import Atoms
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("NB_GPU_FRACTION", "1.0")))
    sys.path.insert(0, str(ROOT / "scripts" / "stability_md"))
    import stability_md as pm
    out_dir.mkdir(parents=True, exist_ok=True)
    liquids = load_liquids(liq_path)
    t0 = time.time()
    configs = make_configs(liquids, out_dir)
    print(f"configs for {len(configs)} molecules in {time.time() - t0:.0f} s", flush=True)
    for name in models:
        path = out_dir / f"{name}.npz"
        if path.exists():
            print(f"{name}: already done", flush=True); continue
        t0 = time.time()
        model, limit, res = pm.load_model(name), MAX_ATOMS[name], {}
        for mol, c in configs.items():
            sym, pa = c["symbols"], c["pos"]
            dimers = [Atoms(sym + sym, positions=np.vstack([pa, pa @ c["R"][o].T + c["s"][o, j] * c["u"][o]]))
                      for o in range(N_ORIENT) for j in range(len(D_GRID))]
            (e_mono,), _, limit = evaluate(model, [Atoms(sym, positions=pa)], limit)
            e, f, limit = evaluate(model, dimers, limit)
            n = len(sym)
            g = np.array([fi[n:].sum(0) for fi in f]).reshape(N_ORIENT, len(D_GRID), 3)
            res[mol] = dict(ie=(e.reshape(N_ORIENT, -1) - 2 * e_mono) * EV_TO_KCAL,
                            g=np.einsum("ojk,ok->oj", g, c["u"]) * EV_TO_KCAL, e_mono=e_mono)
        np.savez(path, res=np.array(res, dtype=object), wall_s=time.time() - t0)
        print(f"{name}: {len(res)} molecules in {time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


def b2(ie, s, T):
    """Second virial coefficient (cm^3/mol) from rigid-dimer scans along random orientations.

    B2 = -2 pi < int_0^inf (exp(-IE/kT) - 1) r^2 dr >_orientations, with r the centre-of-mass
    separation. Inside the closest grid point the overlap is complete (Mayer f = -1); beyond the
    last point IE = 0."""
    f = np.expm1(-np.clip(ie, -50, 50) / (KB_KCAL * T))
    rc = s[:, 0]
    inner = -rc ** 3 / 3
    outer = TRAPZ(f * s ** 2, s, axis=1)
    return float(np.mean(-2 * np.pi * (inner + outer)) * A3_TO_CM3_MOL)


def curve_metrics(ie, g, s):
    """Model-health checks along each orientation's path."""
    jmin = ie.argmin(axis=1)
    # Hole: energy rising while moving outward on the repulsive side of the well.
    rise = np.array([np.max(np.diff(ie[o, :jmin[o] + 1]), initial=0.0) for o in range(len(ie))])
    # Energy-force consistency between neighbouring points with moderate energies.
    slope = -np.diff(ie, axis=1) / np.diff(s, axis=1)
    gmid = 0.5 * (g[:, 1:] + g[:, :-1])
    ok = (np.abs(ie[:, 1:]) < 20) & (np.abs(ie[:, :-1]) < 20) & (np.abs(slope) > 0.2)
    efc = float(np.median(np.abs(gmid[ok] - slope[ok]) / np.abs(slope[ok]))) if ok.any() else np.nan
    return dict(well_max=float(-ie.min()), well_med=float(np.median(-ie.min(axis=1))),
                contact=float(ie[:, CONTACT].mean()),
                holes=int((rise > 0.5).sum()), collapse=int((ie[:, 0] < 0).sum()),
                efc=efc, tail=float(np.mean(np.abs(ie[:, -1]))))


def summary(liq_path, out_dir):
    from scipy.stats import spearmanr, pearsonr
    liquids = {l["name"]: l for l in load_liquids(liq_path)}
    configs = dict(np.load(out_dir / "configs.npz", allow_pickle=True))["configs"].item()
    models = [m for m in MODELS if (out_dir / f"{m}.npz").exists()]
    res = {m: dict(np.load(out_dir / f"{m}.npz", allow_pickle=True))["res"].item() for m in models}
    rows = {}
    for mol, c in configs.items():
        T = float(liquids[mol]["T_K"])
        ies = {m: res[m][mol]["ie"] for m in models}
        stack = np.stack([ies[m] for m in models])
        for m in models:
            others = np.median(np.stack([ies[o] for o in models if o != m]), axis=0)
            acc = np.median(stack, axis=0) < 3.0          # configurations reachable in a liquid
            rows[(mol, m)] = dict(B2=b2(ies[m], c["s"], T), dev=float(np.mean(np.abs(ies[m] - others)[acc])),
                                  **curve_metrics(ies[m], res[m][mol]["g"], c["s"]))
    json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(SUMMARY, "w"), indent=1)

    print("Model health over all molecules (sums or medians):")
    print(f"{'model':14s} {'holes':>6s} {'collapse':>8s} {'EF-cons':>8s} {'tail@10A':>9s} {'dev':>6s}")
    for m in models:
        r = [rows[(mol, m)] for mol in configs]
        print(f"{m:14s} {sum(x['holes'] for x in r):6d} {sum(x['collapse'] for x in r):8d} "
              f"{np.nanmedian([x['efc'] for x in r]):8.3f} {np.median([x['tail'] for x in r]):9.4f} "
              f"{np.median([x['dev'] for x in r]):6.3f}")

    pub = [m for m in PUBLISHED if m in models]
    if len(pub) >= 2:
        print(f"\nDimer statistics vs published NPT densities, models {pub}; each value minus the per-liquid mean of these models")
        mols = [mol for mol, liq in liquids.items() if PUBLISHED[pub[0]] in liq and mol in configs]
        dR = np.array([[float(liquids[mol][PUBLISHED[m]]) for m in pub] for mol in mols])
        dR -= dR.mean(axis=1, keepdims=True)
        for key, sign in (("B2", -1), ("well_med", 1), ("contact", -1)):
            dX = np.array([[rows[(mol, m)][key] for m in pub] for mol in mols])
            dX -= dX.mean(axis=1, keepdims=True)
            rho = spearmanr(dX.ravel(), dR.ravel()).correlation
            hits = int(np.sum(np.argmax(sign * dX, axis=1) == np.argmax(dR, axis=1)))
            print(f"  {key:9s} Spearman {rho:+.2f} (expected sign {'-' if sign < 0 else '+'}); "
                  f"the model it ranks most attractive is the densest in {hits}/{len(mols)} liquids (chance {len(mols) / len(pub):.0f})")
        order = np.argsort(-np.abs(dR.ravel()))[:12]
        print("largest published density deviations from the 3-model mean, with the dimer statistics' deviations:")
        dB = np.array([[rows[(mol, m)]["B2"] for m in pub] for mol in mols]); dB -= dB.mean(axis=1, keepdims=True)
        dW = np.array([[rows[(mol, m)]["well_med"] for m in pub] for mol in mols]); dW -= dW.mean(axis=1, keepdims=True)
        for k in order:
            i, j = divmod(k, len(pub))
            print(f"  {mols[i]:26s} {pub[j]:11s} drho {dR[i, j]:+.3f} g/cm3  dB2 {dB[i, j]:+8.1f} cm3/mol  dwell {dW[i, j]:+.2f} kcal/mol")
    print("\nB2 (cm^3/mol) per molecule:")
    print(f"{'molecule':26s}" + "".join(f"{m:>13s}" for m in models))
    for mol in configs:
        print(f"{mol[:26]:26s}" + "".join(f"{rows[(mol, m)]['B2']:13.0f}" for m in models))


if __name__ == "__main__":
    mode, liq_path, out_dir = sys.argv[1], LIQUIDS_CSV, OUT_DIR
    if mode == "run":
        run(liq_path, out_dir, sys.argv[2:] or MODELS)
    else:
        summary(liq_path, out_dir)
