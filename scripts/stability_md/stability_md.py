"""MD stability test in vacuum: a set of molecules x 3 velocity seeds, one model per process.

The model first relaxes the molecules (FIRE), then runs independent NVT Langevin stages at
2000, 3000 and 5000 K (the temperatures of the BSCT paper, 1 ps each), each starting from the
relaxed geometry. Every step records each system's kinetic temperature. Every GEOM_EVERY
steps it records potential energy, largest atomic force, shortest atom pair, largest bond
stretch, broken bonds and new close contacts. Positions are saved every FRAME_EVERY steps.
State and records are checkpointed every CKPT_EVERY steps, so rerunning after an interruption
resumes where it left off, and finished stages are skipped.

All molecules are neutral closed-shell, so every model gets charge 0 and spin multiplicity 1,
the same as the bond scans of bsct_mlip_compare.py (TorchSim's Orb and UMA wrappers would
otherwise use spin 0).

Molecule sets (--set):
  md22    the 7 MD22 molecules (the BSCT paper's MD test systems) at the frames used for the MD22
          bond scans: results/md22/<name>.xyz, written by md22_scans.py prepare.
  xyzdir  every PATH/*.xyz of --xyz-dir PATH (sorted; name = file stem), with the same stages;
          used for the 39 BSCT-SPICE molecules in results/stability_md/md_set (bsct485_select.py).
--stages keeps only the named stages; each keeps its own seed.
--seed-batches runs the seeds one batch at a time (a third of the GPU memory) and merges
the results into the same layout as a single batch.

A system whose relaxation runs away (RMSD > RELAX_MAX_RMSD or forces still > RELAX_MAX_F)
keeps its start geometry, and relax.json records that.

Usage:
  python scripts/stability_md/stability_md.py MODEL --set md22 [--seed-batches]   run or resume;
                                                            default output results/stability_md/md22/MODEL/
  python scripts/stability_md/stability_md.py MODEL --set xyzdir --xyz-dir results/stability_md/md_set [--stages T2000,T3000]
                                                            run or resume; default output results/stability_md/md/MODEL/
  python scripts/stability_md/stability_md.py MODEL --set md22 --check
                                                            compare with the ASE calculators of bsct_mlip_compare.py,
                                                            then a short MD test
  python scripts/stability_md/stability_md.py MODEL --set md22 --time-steps N
                                                            time N MD steps of the first (selected) stage (no output files)
Models: orbmol_v2, mace_omol, uma_s, esen_sm_cons, mace_polar, mace_off_l
ESEN_CHECKPOINT: path to esen_sm_conserving_all.pt (default external/esen_sm_conserving_all.pt).
"""
import os, sys, json, time, argparse
from pathlib import Path
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch
import ase.io
from ase.data import covalent_radii
import torch_sim as ts
from torch_sim.units import MetalUnits

ROOT = Path(__file__).resolve().parents[2]
ESEN_CHECKPOINT = os.environ.get("ESEN_CHECKPOINT", str(ROOT / "external" / "esen_sm_conserving_all.pt"))
DEV = torch.device("cuda")
DTYPE = torch.float32

MD22_NAMES = ["Ac-Ala3-NHMe", "DHA", "stachyose", "AT-AT", "AT-AT-CG-CG",
              "buckyball-catcher", "double-walled_nanotube"]
MD22_STAGES = [  # name, temperature (K), timestep (fs), steps: BSCT's temperatures, 1 ps each
    ("T2000", 2000.0, 0.25, 4000),
    ("T3000", 3000.0, 0.25, 4000),
    ("T5000", 5000.0, 0.2, 5000),
]
N_SEEDS = 3
GAMMA_PS = 5.0       # Langevin friction (1/ps)
GEOM_EVERY = 10
FRAME_EVERY = 100
CKPT_EVERY = 1000
BOND_SCALE = 1.25    # bonded if d < BOND_SCALE * (r_cov_i + r_cov_j) in the relaxed geometry
BROKEN_RATIO = 1.5   # a bond counts as broken beyond 1.5x its relaxed length
FORMED_SCALE = 1.0   # a new contact is an unbonded pair closer than FORMED_SCALE * (r_cov_i + r_cov_j)
# Numerical guard. A system that hits any of these is reset to its relaxed geometry with
# fresh velocities so the batch stays finite; its first guard step is recorded.
GUARD_T = 50000.0    # K
GUARD_F = 1.0e4      # eV/A
GUARD_D = 0.2        # A
RELAX_MAX_RMSD = 1.0  # A
RELAX_MAX_F = 10.0    # eV/A


class ChargeSpin(torch.nn.Module):
    """Supplies total_charge=0 and total_spin=1 to MACE (TorchSim's MaceModel omits them)."""
    def __init__(self, inner):
        super().__init__(); self.inner = inner
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)
    def forward(self, data, *args, **kwargs):
        n, ref = int(data["ptr"].numel() - 1), data["positions"]
        data.setdefault("total_charge", torch.zeros(n, dtype=ref.dtype, device=ref.device))
        data.setdefault("total_spin", torch.ones(n, dtype=ref.dtype, device=ref.device))
        return self.inner(data, *args, **kwargs)


def load_model(name, cueq=True):
    if name == "orbmol_v2":
        from orb_models.forcefield import pretrained
        from torch_sim.models.orb import OrbModel
        ff, adapter = pretrained.orbmol_v2(device=DEV, precision="float32-high")
        return OrbModel(ff, adapter, edge_method="knn_brute_force", device=DEV)
    if name == "mace_omol":
        from mace.calculators import mace_omol
        from torch_sim.models.mace import MaceModel
        calc = mace_omol(model="extra_large", device="cuda", default_dtype="float32", enable_cueq=cueq)
        return MaceModel(ChargeSpin(calc.models[0]), device=DEV, dtype=DTYPE, compute_stress=False)
    if name == "uma_s":
        from torch_sim.models.fairchem import FairChemModel
        return FairChemModel("uma-s-1p1", device=DEV, task_name="omol")
    if name == "esen_sm_cons":
        from torch_sim.models.fairchem import FairChemModel
        return FairChemModel(ESEN_CHECKPOINT, device=DEV, task_name="omol")
    if name == "mace_polar":
        # MACE's own TorchSim wrapper builds the electrostatics inputs and reads charge/spin
        # from the state. With pbc off the electrostatics are evaluated in real space and the
        # cell only sizes an unused k-vector grid; a 1 A cell keeps that grid tiny (the 40 A
        # box ran out of memory on 36 systems).
        from mace.calculators import mace_polar
        from mace.calculators.mace_torchsim import MaceTorchSimModel

        class MolecularPolar(MaceTorchSimModel):
            def _build_polar_data(self, sim_state, cell_3x3, n_systems, n_atoms):
                out = super()._build_polar_data(sim_state, cell_3x3, n_systems, n_atoms)
                if not bool(torch.as_tensor(sim_state.pbc).any()):
                    eye = torch.eye(3, device=cell_3x3.device, dtype=cell_3x3.dtype).expand_as(cell_3x3).contiguous()
                    out["cell"], out["rcell"] = eye, 2 * torch.pi * eye
                    out["volume"] = torch.ones_like(out["volume"])
                return out

        raw = mace_polar(model="polar-1-l", device="cuda", default_dtype="float32", return_raw_model=True)
        return MolecularPolar(raw, device=DEV, dtype=DTYPE, compute_stress=False, enable_cueq=cueq)
    if name == "mace_off_l":   # MACE-OFF23 large, the SPICE-trained baseline of the BSCT paper; no charge/spin inputs
        from mace.calculators import mace_off
        from torch_sim.models.mace import MaceModel
        calc = mace_off(model="large", device="cuda", default_dtype="float32")
        return MaceModel(calc.models[0], device=DEV, dtype=DTYPE, compute_stress=False)
    raise SystemExit(f"model {name} is not wired up in this script")


def load_md22():
    """The 7 MD22 molecules at the frames used for the MD22 bond scans, as isolated molecules."""
    mols = []
    for name in MD22_NAMES:
        m = ase.io.read(ROOT / "results" / "md22" / f"{name}.xyz")
        box = max(40.0, float(np.ptp(m.positions, axis=0).max()) + 30.0)
        m.set_cell([box] * 3); m.center(); m.pbc = False
        mols.append(m)
    return mols, list(MD22_NAMES)


def load_xyzdir(path):
    """Every *.xyz in path (sorted by filename), boxed as in load_md22; names are the file stems."""
    files = sorted(Path(path).expanduser().glob("*.xyz"))
    if not files:
        raise SystemExit(f"no .xyz files in {path}")
    mols = []
    for f in files:
        m = ase.io.read(f); m.calc = None; m.info = {}
        box = max(40.0, float(np.ptp(m.positions, axis=0).max()) + 30.0)
        m.set_cell([box] * 3); m.center(); m.pbc = False
        mols.append(m)
    return mols, [f.stem for f in files]


def make_state(atoms_list, spin=1.0):
    state = ts.initialize_state(atoms_list, DEV, DTYPE)
    n = state.n_systems
    return ts.SimState.from_state(state, charge=torch.zeros(n, device=DEV, dtype=DTYPE),
                                  spin=torch.full((n,), spin, device=DEV, dtype=DTYPE))


def time_md(model, mols, stage, n_steps):
    """Seconds per MD step for the whole batch (molecules x N_SEEDS) at a stage's settings."""
    name, T, dt_fs, _ = stage
    atoms = [m for m in mols for _ in range(N_SEEDS)]
    state = make_state(atoms); state.rng = 0
    kT = T * MetalUnits.temperature
    s = ts.nvt_langevin_init(state, model, kT=kT)
    dt, gamma = dt_fs * 1e-3 * MetalUnits.time, GAMMA_PS / MetalUnits.time
    torch.cuda.reset_peak_memory_stats()
    for i in range(n_steps + 5):
        if i == 5:
            torch.cuda.synchronize(); t = time.perf_counter()
        s = ts.nvt_langevin_step(s, model, dt=dt, kT=kT, gamma=gamma)
    torch.cuda.synchronize()
    ms = 1e3 * (time.perf_counter() - t) / n_steps
    print(json.dumps(dict(stage=name, n_systems=len(atoms), n_atoms=int(sum(len(a) for a in atoms)),
                          ms_per_step=round(ms, 1), peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)


def per_system(values, system_idx, n, reduce):
    init = {"amax": -torch.inf, "amin": torch.inf, "sum": 0.0}[reduce]
    out = torch.full((n,), init, device=values.device, dtype=values.dtype)
    return out.scatter_reduce(0, system_idx, values, reduce=reduce, include_self=True)


def positions_by_system(state):
    pos, idx = state.positions.detach().cpu().numpy(), state.system_idx.cpu().numpy()
    return [pos[idx == i] for i in range(state.n_systems)]


def relax(model, mols, names, outdir, max_steps=300, fmax=0.05):
    path = outdir / "relaxed.extxyz"
    if path.exists():
        return ase.io.read(path, ":")
    state = make_state(mols)
    n = state.n_systems
    fs = ts.fire_init(state, model)
    e0 = fs.energy.detach().clone()
    for step in range(1, max_steps + 1):
        fs = ts.fire_step(fs, model)
        f_sys = per_system(fs.forces.norm(dim=1), fs.system_idx, n, "amax")
        if bool((f_sys < fmax).all()):
            break
    assert fs.has_extras("spin"), "charge/spin extras were dropped during relaxation"
    relaxed = []
    info = {"steps": step, "fmax_eVA": [], "energy_drop_eV": [], "rmsd_A": [], "kept_start_geometry": []}
    for i, (m, p) in enumerate(zip(mols, positions_by_system(fs))):
        rmsd = float(np.sqrt(((p - m.positions) ** 2).sum(1).mean()))
        failed = (not np.isfinite(p).all()) or rmsd > RELAX_MAX_RMSD or float(f_sys[i]) > RELAX_MAX_F
        r = m.copy(); r.info = {"name": names[i]}
        if not failed:
            r.positions = p
        relaxed.append(r)
        info["fmax_eVA"].append(round(float(f_sys[i]), 4))
        info["energy_drop_eV"].append(round(float(e0[i] - fs.energy[i]), 4))
        info["rmsd_A"].append(round(rmsd, 4))
        info["kept_start_geometry"].append(bool(failed))
    ase.io.write(path, relaxed)
    json.dump(info, open(outdir / "relax.json", "w"), indent=1)
    print(f"relaxed in {step} FIRE steps; max force {max(info['fmax_eVA']):.3f} eV/A; max RMSD "
          f"{max(info['rmsd_A']):.3f} A; kept the start geometry for {sum(info['kept_start_geometry'])} systems", flush=True)
    return relaxed


class Geometry:
    """All intra-system atom pairs, with bonds taken from the relaxed geometry."""
    def __init__(self, atoms_list):
        pi, pj, ps, rc = [], [], [], []
        start = 0
        for s, a in enumerate(atoms_list):
            n = len(a)
            i, j = np.triu_indices(n, k=1)
            pi.append(i + start); pj.append(j + start); ps.append(np.full(len(i), s))
            radii = covalent_radii[a.numbers]
            rc.append(radii[i] + radii[j])
            start += n
        t = lambda x, dt: torch.as_tensor(np.concatenate(x), device=DEV, dtype=dt)
        self.i, self.j, self.sys = t(pi, torch.long), t(pj, torch.long), t(ps, torch.long)
        self.rcov = t(rc, DTYPE)
        self.n_sys = len(atoms_list)

    def set_reference(self, positions):
        d0 = (positions[self.i] - positions[self.j]).norm(dim=1)
        self.bonded = d0 < BOND_SCALE * self.rcov
        self.d0 = d0

    def measure(self, positions):
        d = (positions[self.i] - positions[self.j]).norm(dim=1)
        dmin = per_system(d, self.sys, self.n_sys, "amin")
        ratio = torch.where(self.bonded, d / self.d0, torch.zeros_like(d))
        smax = per_system(ratio, self.sys, self.n_sys, "amax")
        broken = (self.bonded & (d > BROKEN_RATIO * self.d0)).to(DTYPE)
        formed = (~self.bonded & (d < FORMED_SCALE * self.rcov)).to(DTYPE)
        return (dmin, smax, per_system(broken, self.sys, self.n_sys, "sum"),
                per_system(formed, self.sys, self.n_sys, "sum"))


def recompute(model, s):
    out = model(s)
    s.energy, s.forces = out["energy"].detach(), out["forces"].detach()
    return s


REC_KEYS = ("Epot_eV", "Fmax_eVA", "dmin_A", "stretch_max", "n_broken", "n_formed")


def run_batch(model, atoms, sys_names, stage, outdir, tag, seed, scale=1.0, stop_after=None):
    """One NVT stage for one batch of systems, saved as <tag>.npz; returns its arrays."""
    name, T, dt_fs, n_steps = stage
    n_steps = max(int(n_steps * scale), 2 * GEOM_EVERY)
    ckpt_every = CKPT_EVERY if scale == 1.0 else max(GEOM_EVERY, (n_steps // 4) // GEOM_EVERY * GEOM_EVERY)
    final, ckpt = outdir / f"{tag}.npz", outdir / f"{tag}.ckpt.pt"
    if final.exists():
        return np.load(final, allow_pickle=False)
    kT = T * MetalUnits.temperature
    dt = dt_fs * 1e-3 * MetalUnits.time
    gamma = GAMMA_PS / MetalUnits.time
    n_sys = len(atoms)
    state = make_state(atoms)
    state.rng = seed
    s = ts.nvt_langevin_init(state, model, kT=kT)
    assert s.has_extras("spin"), "charge/spin extras were dropped by nvt_langevin_init"
    ref_pos = s.positions.detach().clone()
    geom = Geometry(atoms); geom.set_reference(ref_pos)
    sqrt_mkt = torch.sqrt(s.masses * kT).unsqueeze(1)

    n_geo, n_frames = n_steps // GEOM_EVERY, n_steps // FRAME_EVERY
    rec = {"T_K": torch.zeros(n_steps, n_sys, device=DEV)}
    for k in REC_KEYS:
        rec[k] = torch.zeros(n_geo, n_sys, device=DEV)
    frames = np.zeros((n_frames, len(ref_pos), 3), dtype=np.float32)
    guard_step = np.full(n_sys, -1, dtype=np.int64)
    n_resets = np.zeros(n_sys, dtype=np.int64)
    step0 = 0
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=DEV, weights_only=False)
        step0 = ck["step"]
        s.positions, s.momenta = ck["positions"], ck["momenta"]
        for k in rec:
            rec[k] = ck["rec"][k].to(DEV)
        frames, guard_step, n_resets = ck["frames"], ck["guard_step"], ck["n_resets"]
        g = torch.Generator(device=DEV); g.set_state(ck["rng"].cpu()); s.rng = g
        s = recompute(model, s)
        print(f"{tag}: resumed at step {step0}", flush=True)

    def save_ckpt(step):
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"step": step, "positions": s.positions.detach(), "momenta": s.momenta.detach(),
                    "rec": {k: v.cpu() for k, v in rec.items()}, "frames": frames,
                    "guard_step": guard_step, "n_resets": n_resets, "rng": s.rng.get_state()}, tmp)
        os.replace(tmp, ckpt)

    t0, last = time.perf_counter(), step0
    for step in range(step0, n_steps):
        s = ts.nvt_langevin_step(s, model, dt=dt, kT=kT, gamma=gamma)
        Tk = ts.calc_kT(masses=s.masses, momenta=s.momenta, system_idx=s.system_idx) / MetalUnits.temperature
        rec["T_K"][step] = Tk
        bad = ~torch.isfinite(Tk) | (Tk > GUARD_T)
        if (step + 1) % GEOM_EVERY == 0:
            k = (step + 1) // GEOM_EVERY - 1
            pos = s.positions.detach()
            fmax = per_system(s.forces.detach().norm(dim=1), s.system_idx, n_sys, "amax")
            dmin, smax, nb, nf = geom.measure(pos)
            for key, v in zip(REC_KEYS, (s.energy.detach(), fmax, dmin, smax, nb, nf)):
                rec[key][k] = v
            bad |= ~torch.isfinite(fmax) | (fmax > GUARD_F) | (dmin < GUARD_D)
        if (step + 1) % FRAME_EVERY == 0:
            frames[(step + 1) // FRAME_EVERY - 1] = s.positions.detach().cpu().numpy()
        if bool(bad.any()):
            b = bad.cpu().numpy()
            guard_step[b & (guard_step < 0)] = step
            n_resets[b] += 1
            atom_bad = bad[s.system_idx].unsqueeze(1)
            noise = torch.randn(s.momenta.shape, device=DEV, dtype=DTYPE, generator=s.rng)
            s.positions = torch.where(atom_bad, ref_pos, s.positions.detach())
            s.momenta = torch.where(atom_bad, sqrt_mkt * noise, s.momenta.detach())
            s = recompute(model, s)
        if (step + 1) % ckpt_every == 0 and step + 1 < n_steps:
            save_ckpt(step + 1)
            el = time.perf_counter() - t0
            print(f"{tag}: step {step + 1}/{n_steps}  {1e3 * el / (step + 1 - last):.0f} ms/step  "
                  f"mean T {float(Tk.mean()):.0f} K  guarded systems {int((guard_step >= 0).sum())}", flush=True)
        if stop_after is not None and step + 1 - step0 >= stop_after:
            save_ckpt(step + 1)
            print(f"{tag}: stopping early at step {step + 1} (test)", flush=True)
            sys.exit(0)

    out = {k: v.cpu().numpy() for k, v in rec.items()}
    jump_steps = int(round(10.0 / dt_fs))
    Tr = out["T_K"]
    jump = (Tr[jump_steps:] - Tr[:-jump_steps]).max(axis=0) if n_steps > jump_steps else np.zeros(n_sys)
    out.update(frames=frames, guard_step=guard_step, n_resets=n_resets, max_T_jump_10fs=jump,
               system_names=np.array(sys_names),
               meta=json.dumps(dict(stage=name, T=T, dt_fs=dt_fs, n_steps=n_steps, gamma_ps=GAMMA_PS,
                                    geom_every=GEOM_EVERY, frame_every=FRAME_EVERY, seed=seed,
                                    wall_s=round(time.perf_counter() - t0, 1))))
    np.savez_compressed(final, **out)
    if ckpt.exists():
        ckpt.unlink()
    return out


def merge_parts(parts, atoms_per_mol):
    """Interleave per-seed batches into the single-batch layout (molecule-major, seed-minor)."""
    order = [(i, k) for i in range(len(atoms_per_mol)) for k in range(len(parts))]
    merged = {key: np.stack([parts[k][key][:, i] for i, k in order], axis=1) for key in ("T_K",) + REC_KEYS}
    for key in ("guard_step", "n_resets", "max_T_jump_10fs", "system_names"):
        merged[key] = np.array([parts[k][key][i] for i, k in order])
    off = np.concatenate([[0], np.cumsum(atoms_per_mol)])
    merged["frames"] = np.concatenate([parts[k]["frames"][:, off[i]:off[i + 1]] for i, k in order], axis=1)
    merged["meta"] = parts[0]["meta"]
    return merged


def write_summary(outdir, name, T, d, wall_s):
    Tr, jump, guard, names = d["T_K"], d["max_T_jump_10fs"], d["guard_step"], d["system_names"]
    summ = dict(stage=name, T_target=T, wall_s=round(wall_s, 1),
                mean_T_second_half=round(float(Tr[len(Tr) // 2:].mean()), 1),
                n_guarded=int((guard >= 0).sum()),
                guarded_molecules=sorted({str(names[i]) for i in np.where(guard >= 0)[0]}),
                median_max_T_jump_10fs=round(float(np.median(jump)), 1),
                max_T_jump_10fs=round(float(jump.max()), 1),
                min_pair_distance_A=round(float(d["dmin_A"].min()), 3),
                systems_with_broken_bond=int((d["n_broken"].max(axis=0) > 0).sum()),
                systems_with_new_contact=int((d["n_formed"].max(axis=0) > 0).sum()))
    sp = outdir / "summary.json"
    allsum = json.load(open(sp)) if sp.exists() else {}
    allsum[name] = summ
    json.dump(allsum, open(sp, "w"), indent=1)
    print(f"{name}: done  {json.dumps(summ)}", flush=True)


def run_stage(model, relaxed, names, stage, outdir, seed, scale=1.0, stop_after=None, seed_batches=False):
    name, T = stage[0], stage[1]
    final = outdir / f"{name}.npz"
    if final.exists():
        print(f"{name}: already done", flush=True)
        return
    t0 = time.perf_counter()
    if not seed_batches:
        atoms = [m for m in relaxed for _ in range(N_SEEDS)]
        data = run_batch(model, atoms, [names[i // N_SEEDS] for i in range(len(atoms))], stage, outdir, name, seed, scale, stop_after)
    else:
        parts = [run_batch(model, list(relaxed), list(names), stage, outdir, f"{name}.part{k}", seed + 101 * k, scale, stop_after)
                 for k in range(N_SEEDS)]
        data = merge_parts(parts, [len(m) for m in relaxed])
        np.savez_compressed(final, **data)
        for k in range(N_SEEDS):
            (outdir / f"{name}.part{k}.npz").unlink()
    write_summary(outdir, name, T, data, time.perf_counter() - t0)


def check(name, model, mols, names):
    """TorchSim vs the ASE calculators of bsct_mlip_compare.py on two molecules, then a short batched MD test."""
    sys.path.insert(0, str(ROOT / "scripts" / "initial_study"))
    from bsct_mlip_compare import get_calculator
    calc = get_calculator(name, dtype="float32")
    for idx in (0, len(mols) - 1):
        a = mols[idx].copy(); a.info = {"charge": 0, "spin": 1}; a.calc = calc
        e_ase, f_ase = a.get_potential_energy(), a.get_forces()
        rows = {}
        for spin in (1.0, 0.0):
            o = model(make_state([mols[idx]], spin=spin))
            rows[spin] = (float(o["energy"][0]), o["forces"].detach().cpu().numpy())
        e1, f1 = rows[1.0]
        print(f"{names[idx]}: |dE| torchsim-vs-ASE {abs(e1 - e_ase):.2e} eV, max|dF| {np.abs(f1 - f_ase).max():.2e} eV/A; "
              f"spin 0 instead of 1 shifts E by {rows[0.0][0] - e1:+.3f} eV", flush=True)
    atoms = [m for m in mols for _ in range(N_SEEDS)]
    state = make_state(atoms); state.rng = 0
    kT = 1000.0 * MetalUnits.temperature
    s = ts.nvt_langevin_init(state, model, kT=kT)
    dt, gamma = 0.5e-3 * MetalUnits.time, GAMMA_PS / MetalUnits.time
    for i in range(60):
        if i == 10:
            torch.cuda.synchronize(); t = time.perf_counter()
        s = ts.nvt_langevin_step(s, model, dt=dt, kT=kT, gamma=gamma)
    torch.cuda.synchronize()
    Tk = ts.calc_kT(masses=s.masses, momenta=s.momenta, system_idx=s.system_idx) / MetalUnits.temperature
    print(f"MD test: {1e3 * (time.perf_counter() - t) / 50:.0f} ms/step for {len(atoms)} systems; "
          f"extras kept: {s.has_extras('spin')}, spin values {sorted(set(s.spin.tolist()))}; "
          f"mean T after 60 steps {float(Tk.mean()):.0f} K; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-cueq", action="store_true")
    ap.add_argument("--set", choices=["md22", "xyzdir"], required=True)
    ap.add_argument("--xyz-dir", default=None, help="folder of .xyz files, for --set xyzdir")
    ap.add_argument("--stages", default=None, help="comma-separated stage names to run, e.g. T2000,T3000 (default: all)")
    ap.add_argument("--out", default=None, help="default: results/stability_md/md22/ (md22) or results/stability_md/md/ (xyzdir)")
    ap.add_argument("--seed-batches", action="store_true", help="run the seeds one batch at a time")
    ap.add_argument("--scale", type=float, default=1.0, help="stage-length factor, for tests")
    ap.add_argument("--stop-after", type=int, default=None, help="stop each stage after N steps, for tests")
    ap.add_argument("--time-steps", type=int, default=None, help="only time this many MD steps")
    args = ap.parse_args()
    if args.set == "xyzdir" and not args.xyz_dir:
        ap.error("--set xyzdir needs --xyz-dir")
    torch.manual_seed(0)
    model = load_model(args.model, cueq=not args.no_cueq)
    if args.set == "md22":
        (mols, names), stages, default_out = load_md22(), MD22_STAGES, "md22"
    elif args.set == "xyzdir":
        default_out = "md"
        (mols, names), stages = load_xyzdir(args.xyz_dir), MD22_STAGES
    # keep each stage's index in the full list, so its seed (1000 + k) does not depend on --stages
    selected = list(enumerate(stages))
    if args.stages:
        want = [s.strip() for s in args.stages.split(",")]
        unknown = set(want) - {s[0] for s in stages}
        if unknown:
            raise SystemExit(f"unknown stages {sorted(unknown)}; this set has {[s[0] for s in stages]}")
        selected = [(k, s) for k, s in selected if s[0] in want]
    if args.check:
        check(args.model, model, mols, names)
        return
    if args.time_steps:
        time_md(model, mols, selected[0][1], args.time_steps)
        return
    outdir = Path(args.out or ROOT / "results" / "stability_md" / default_out) / args.model
    outdir.mkdir(parents=True, exist_ok=True)
    relaxed = relax(model, mols, names, outdir)
    for k, stage in selected:
        run_stage(model, relaxed, names, stage, outdir, seed=1000 + k, scale=args.scale,
                  stop_after=args.stop_after, seed_batches=args.seed_batches)


if __name__ == "__main__":
    main()
