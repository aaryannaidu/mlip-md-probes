"""Liquid-box MD with TorchSim: density from NPT (C-rescale barostat) and frames for RDFs.

Follows the MACE-POLAR paper's 62-liquid test (SI Table 7: ~1000 atoms, NVT at the
experimental density, then NPT at 1 atm, density from the last 500 ps) at lower cost:
  1. Box of ~N_ATOMS atoms: the RDKit/MMFF monomer of nb_probes.py inserted at random positions
     and orientations at START_FRAC of the experimental density (lower if it will not fit); no
     intermolecular pair closer than VDW_FRAC x the sum of van der Waals radii (at least MIN_DIST).
  2. FIRE minimisation at fixed cell.
  3. NVT Langevin at T_exp for COMPRESS_PS, scaling molecular centres every 50 fs up to the
     experimental density, then NVT for NVT_PS more.
  4. NPT, C-rescale barostat at 1 atm (Bussi V-rescale thermostat), for --npt-ps (default 100 ps);
     density and energy are averaged over the second half, with standard errors from 5-ps blocks.
  5. Gas phase for the enthalpy of vaporisation: 32 copies of the molecule in vacuum, NVT at T_exp
     for 10 ps; dHvap = <U_gas> - <U_liq>/N + RT.
Production setting (checked against 1 fs / 2.014 u on OrbMol water: same density within noise, same
energy, same RDF; NVE drift <= 0.24 meV/atom/ps for all four models): dt = 2 fs with hydrogen mass
4.0 u. Densities, RDFs and dHvap are classical equilibrium properties and do not depend on the masses
(the density uses the real masses).
Charge 0 and spin 1 per box, as for the molecules. Checkpoints every CKPT_EVERY steps; rerunning
the same command resumes.

Liquids are named as in data/liquids62_macepolar_table7.csv (quote names with spaces, e.g.
"carbon tetrachloride"). The module also provides load_model() and make_state(), the TorchSim model
setup that the bond-scan, box-scan and precision scripts import.

Usage:
  python scripts/liquids/liquid_md.py <model> <liquid> [<liquid> ...] [--npt-ps 100] [--n-atoms 600] [--test-steps N]
  python scripts/liquids/liquid_md.py <model> --capability     # stress available? one short NPT step on a water box
  python scripts/liquids/liquid_md.py <model> water --quick     # speed test: every stage for a few hundred steps
Outputs: results/liquids/<model>/<liquid>/ (box.extxyz, log.npz, frames.npz, summary.json, gas.json).
Environment: LIQ_DTYPE (float32 or float64), LIQ_DEVICE, LIQ_CUEQ, LIQ_GPU_FRACTION; ESEN_CHECKPOINT, the path
to esen_sm_conserving_all.pt (default external/esen_sm_conserving_all.pt).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # fairchem checkpoints hold pickled slices
# Neighbour lists change size every step; without this the CUDA cache grows to tens of GB and
# starves Warp allocations (which bypass the cache).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch_sim as ts
from torch_sim.units import MetalUnits

ROOT = Path(__file__).resolve().parents[2]
ESEN_CHECKPOINT = os.environ.get("ESEN_CHECKPOINT", str(ROOT / "external" / "esen_sm_conserving_all.pt"))
DEV = torch.device(os.environ.get("LIQ_DEVICE", "cuda"))
CUEQ = DEV.type == "cuda" and os.environ.get("LIQ_CUEQ", "1") != "0"
# LIQ_DTYPE=float64 runs the MACE models in double precision (precision control, see float64_control.py);
# the Orb and FairChem wrappers keep their own precision.
DTYPE_NAME = os.environ.get("LIQ_DTYPE", "float32")
DTYPE = torch.float64 if DTYPE_NAME == "float64" else torch.float32
sys.path.insert(0, str(ROOT / "scripts" / "nonbonded"))
from nb_probes import build_monomer, random_rotation, load_liquids   # noqa: E402

LIQUIDS_CSV = ROOT / "data" / "liquids62_macepolar_table7.csv"
OUT = ROOT / "results" / "liquids"
N_ATOMS = 600
START_FRAC = 0.75
MIN_DIST = 1.7          # A, floor for the closest intermolecular pair at insertion
VDW_FRAC = 0.75         # insertion: pairs no closer than VDW_FRAC x (r_vdW,i + r_vdW,j)
DT_FS = 2.0
H_MASS = 4.0
GAMMA_PS = 1.0          # Langevin friction during NVT (1/ps)
COMPRESS_PS, NVT_PS = 5.0, 5.0
TAU_T_PS, TAU_P_PS = 0.1, 1.0
BETA_T_PER_BAR = 1.0e-4  # isothermal compressibility; sets only the barostat's relaxation rate
P_BAR = 1.01325
LOG_EVERY, FRAME_EVERY, CKPT_EVERY = 10, 100, 2000
AMU_A3_TO_G_CM3 = 1.66053907


# ----------------------------------------------------------------------------- models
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


def load_model(name, stress=True):
    """The five models; stress on for periodic boxes, off for molecules in vacuum."""
    if name == "orbmol_v2":
        from orb_models.forcefield import pretrained
        from torch_sim.models.orb import OrbModel
        ff, adapter = pretrained.orbmol_v2(device=DEV, precision="float32-high")
        return OrbModel(ff, adapter, device=DEV, **({} if stress else {"edge_method": "knn_brute_force"}))
    if name == "mace_omol":
        from mace.calculators import mace_omol
        from torch_sim.models.mace import MaceModel
        calc = mace_omol(model="extra_large", device=DEV.type, default_dtype=DTYPE_NAME, enable_cueq=CUEQ)
        return MaceModel(ChargeSpin(calc.models[0]), device=DEV, dtype=DTYPE, compute_stress=stress)
    if name in ("uma_s", "esen_sm_cons"):
        from torch_sim.models.fairchem import FairChemModel
        ckpt = "uma-s-1p1" if name == "uma_s" else ESEN_CHECKPOINT
        return FairChemModel(ckpt, device=DEV, task_name="omol", compute_stress=stress)
    if name == "mace_polar":
        from mace.calculators import mace_polar
        from mace.calculators.mace_torchsim import MaceTorchSimModel

        class MolecularPolar(MaceTorchSimModel):
            """With pbc off, a 1 A placeholder cell keeps the unused k-grid tiny (as in stability_md.py)."""
            def _build_polar_data(self, sim_state, cell_3x3, n_systems, n_atoms):
                out = super()._build_polar_data(sim_state, cell_3x3, n_systems, n_atoms)
                if not bool(torch.as_tensor(sim_state.pbc).any()):
                    eye = torch.eye(3, device=cell_3x3.device, dtype=cell_3x3.dtype).expand_as(cell_3x3).contiguous()
                    out["cell"], out["rcell"] = eye, 2 * torch.pi * eye
                    out["volume"] = torch.ones_like(out["volume"])
                return out

        raw = mace_polar(model="polar-1-l", device=DEV.type, default_dtype=DTYPE_NAME, return_raw_model=True)
        return MolecularPolar(raw, device=DEV, dtype=DTYPE, compute_stress=stress, enable_cueq=CUEQ)
    raise SystemExit(f"unknown model {name}")


# ----------------------------------------------------------------------------- boxes
def build_box(liq, n_atoms=N_ATOMS, seed=0):
    """Random insertion of rigid monomers at START_FRAC of the experimental density (0.65 or 0.55 if
    the molecules do not fit); intermolecular pairs no closer than max(MIN_DIST, VDW_FRAC x vdW sum)."""
    from ase import Atoms
    from ase.data import vdw_radii
    mono = build_monomer(liq["smiles"])
    n_mol = max(8, round(n_atoms / len(mono)))
    mass = mono.get_masses().sum() * n_mol
    r_vdw = vdw_radii[mono.numbers]
    d_min = np.maximum(MIN_DIST, VDW_FRAC * (r_vdw[:, None] + r_vdw[None]))      # (n_per_mol, n_per_mol)
    for frac in (START_FRAC, 0.65, 0.55):
        L = (mass / (frac * float(liq["rho_exp"]) / AMU_A3_TO_G_CM3)) ** (1 / 3)
        rng = np.random.default_rng(seed)
        placed = []
        for k in range(n_mol):
            for attempt in range(20000):
                p = mono.positions @ random_rotation(rng).T + rng.uniform(0, L, 3)
                if not placed:
                    break
                q = np.concatenate(placed).reshape(-1, len(mono), 3)
                d = p[None, :, None] - q[:, None]
                d -= L * np.round(d / L)
                if (np.sqrt((d ** 2).sum(-1)) > d_min[None]).all():
                    break
            else:
                break
            placed.append(p)
        if len(placed) == n_mol:
            break
        print(f"{liq['name']}: {len(placed)}/{n_mol} molecules fit at {frac:.2f} x exp density; retrying lower", flush=True)
    else:
        raise RuntimeError(f"could not build a box for {liq['name']}")
    box = Atoms(mono.get_chemical_symbols() * n_mol, positions=np.concatenate(placed), cell=[L] * 3, pbc=True)
    box.info["start_frac"] = frac
    box.wrap()
    return box, len(mono)


def make_state(atoms_list):
    state = ts.initialize_state(atoms_list, DEV, DTYPE)
    n = state.n_systems
    return ts.SimState.from_state(state, charge=torch.zeros(n, device=DEV, dtype=DTYPE),
                                  spin=torch.ones(n, device=DEV, dtype=DTYPE))


def molecule_centres(pos, cell_len, n_per_mol):
    """Centres of geometry of whole molecules in a cubic box (minimum image to each molecule's first atom)."""
    p = pos.reshape(-1, n_per_mol, 3)
    d = p - p[:, :1]
    d = d - cell_len * torch.round(d / cell_len)
    return (p[:, :1] + d).mean(dim=1)


def scale_box(state, factor, n_per_mol):
    """Scale molecular centres and the (cubic) cell by `factor`; molecules stay rigid.

    Molecules are made whole first (minimum image to their first atom): shifting wrapped atoms
    would move the parts of a molecule that straddles the boundary by different amounts once the
    box length changes, stretching its bonds."""
    L = state.cell[0, 0, 0]
    p = state.positions.reshape(-1, n_per_mol, 3)
    d = p - p[:, :1]
    whole = p[:, :1] + d - L * torch.round(d / L)
    whole = whole + (factor - 1.0) * whole.mean(dim=1, keepdim=True)
    L_new = L * factor
    state.positions = (whole - L_new * torch.floor(whole / L_new)).reshape(-1, 3)
    state.cell = state.cell * factor
    return state


# ----------------------------------------------------------------------------- run
def recompute(model, s):
    out = model(s)
    s.energy, s.forces = out["energy"].detach(), out["forces"].detach()
    if "stress" in out:
        s.stress = out["stress"].detach()
    return s


def pressure_bar(s):
    """Instantaneous pressure from the virial stress and the kinetic energy, in bar."""
    if getattr(s, "stress", None) is None:
        return float("nan")
    vol = torch.det(s.cell[0])
    ke = (s.momenta ** 2 / (2 * s.masses[:, None])).sum()
    p = (2 * ke / (3 * vol) - torch.trace(s.stress[0]) / 3) / MetalUnits.pressure
    return float(p)


def run_liquid(model, name, liq, outdir, npt_ps, n_atoms, test_steps=None, seed=0):
    done = outdir / "summary.json"
    if done.exists() and json.load(open(done)).get("status") == "done" and not test_steps:
        print(f"{name}: already done", flush=True)
        return json.load(open(done))
    outdir.mkdir(parents=True, exist_ok=True)
    T = float(liq["T_K"]); kT = T * MetalUnits.temperature
    dt = DT_FS * 1e-3 * MetalUnits.time
    box_path = outdir / "box.extxyz"
    import ase.io
    if box_path.exists():
        box = ase.io.read(box_path); n_per_mol = int(box.info["n_per_mol"])
    else:
        box, n_per_mol = build_box(liq, n_atoms, seed)
        box.info["n_per_mol"] = n_per_mol
        ase.io.write(box_path, box)
    real_mass = float(box.get_masses().sum())
    ckpt = outdir / "ckpt.pt"
    n_compress = int(COMPRESS_PS * 1000 / DT_FS); n_nvt = n_compress + int(NVT_PS * 1000 / DT_FS)
    n_total = n_nvt + int(npt_ps * 1000 / DT_FS)
    if test_steps:
        n_total = min(n_total, test_steps)

    state = make_state([box])
    state.masses = torch.where(state.atomic_numbers == 1, torch.full_like(state.masses, H_MASS), state.masses)
    log = {k: [] for k in ("step", "T_K", "Epot_eV", "density", "P_bar")}
    frames, step0, resume_momenta = [], 0, None
    if ckpt.exists():
        ck = torch.load(ckpt, weights_only=False)
        state.positions, state.cell = ck["positions"].to(DEV), ck["cell"].to(DEV)
        log, frames, step0, resume_momenta = ck["log"], ck["frames"], ck["step"], ck["momenta"].to(DEV)
        print(f"{name}: resumed at step {step0}", flush=True)
    else:
        # FIRE at fixed cell to remove insertion clashes.
        fire = ts.fire_init(state, model)
        for _ in range(200):
            fire = ts.fire_step(fire, model)
        state.positions = fire.positions.detach()
    state = recompute(model, state)
    state.rng = seed
    md = ts.nvt_langevin_init(state, model, kT=kT) if step0 < n_nvt else None
    if md is not None and resume_momenta is not None:
        md.momenta = resume_momenta
    rho_target = float(liq["rho_exp"])
    npt = None
    t0, t_last = time.perf_counter(), step0

    def save(step, s):
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"step": step, "positions": s.positions.detach().cpu(), "momenta": s.momenta.detach().cpu(),
                    "cell": s.cell.detach().cpu(), "log": log, "frames": frames}, tmp)
        os.replace(tmp, ckpt)

    for step in range(step0, n_total):
        if step < n_nvt:
            if step < n_compress and step % 50 == 0:
                vol = float(torch.det(md.cell[0]))
                rho_now = real_mass * AMU_A3_TO_G_CM3 / vol
                rho_next = rho_now + (rho_target - rho_now) * min(1.0, 50.0 / max(n_compress - step, 50))
                md = recompute(model, scale_box(md, (rho_now / rho_next) ** (1 / 3), n_per_mol))
            md = ts.nvt_langevin_step(md, model, dt=dt, kT=kT, gamma=GAMMA_PS / MetalUnits.time)
            s = md
        else:
            if npt is None:
                base = md if md is not None else state
                base.rng = seed + 1
                npt = ts.npt_crescale_init(base, model, kT=kT, dt=dt, tau_p=TAU_P_PS * MetalUnits.time,
                                           isothermal_compressibility=BETA_T_PER_BAR * 1602176.6208)
                if md is None and resume_momenta is not None:
                    npt.momenta = resume_momenta
                elif md is not None:
                    npt.momenta = md.momenta
            npt = ts.npt_crescale_isotropic_step(npt, model, dt=dt, kT=kT, external_pressure=P_BAR * MetalUnits.pressure,
                                                 tau=TAU_T_PS * MetalUnits.time)
            s = npt
        if (step + 1) % LOG_EVERY == 0:
            vol = float(torch.det(s.cell[0]))
            log["step"].append(step + 1)
            log["T_K"].append(float(ts.calc_kT(masses=s.masses, momenta=s.momenta, system_idx=s.system_idx)[0]) / MetalUnits.temperature)
            log["Epot_eV"].append(float(s.energy[0]))
            log["density"].append(real_mass * AMU_A3_TO_G_CM3 / vol)
            log["P_bar"].append(pressure_bar(s))
            if not np.isfinite(log["Epot_eV"][-1]) or log["T_K"][-1] > 5 * T:
                print(f"{name}: unstable at step {step + 1} (T {log['T_K'][-1]:.0f} K)", flush=True)
                save(step + 1, s)
                return dict(liquid=name, status="unstable", step=step + 1)
        if (step + 1) % FRAME_EVERY == 0:
            frames.append((s.positions.detach().cpu().numpy().astype(np.float32), s.cell[0].detach().cpu().numpy()))
        if (step + 1) % CKPT_EVERY == 0 and step + 1 < n_total:
            save(step + 1, s)
            el = time.perf_counter() - t0
            print(f"{name}: step {step + 1}/{n_total}  {1e3 * el / (step + 1 - t_last):.0f} ms/step  "
                  f"T {np.mean(log['T_K'][-100:]):.0f} K  rho {np.mean(log['density'][-100:]):.4f}  "
                  f"P {np.nanmean(log['P_bar'][-100:]):.0f} bar", flush=True)
    wall = time.perf_counter() - t0
    np.savez_compressed(outdir / "log.npz", **{k: np.array(v) for k, v in log.items()})
    np.savez_compressed(outdir / "frames.npz", positions=np.stack([f[0] for f in frames]) if frames else np.zeros(0),
                        cells=np.stack([f[1] for f in frames]) if frames else np.zeros(0),
                        symbols=np.array(box.get_chemical_symbols()), n_per_mol=n_per_mol)
    steps = np.array(log["step"]); dens = np.array(log["density"])
    prod = steps > n_nvt + (n_total - n_nvt) // 2
    n_mol = len(box) // n_per_mol
    u_liq = float(np.array(log["Epot_eV"])[prod].mean()) / n_mol if prod.any() else None

    def block_sem(x, block_ps=5.0):
        nb = int(len(x) * LOG_EVERY * DT_FS / 1000 // block_ps)
        if nb < 3:
            return None
        means = [b.mean() for b in np.array_split(x[: len(x) // nb * nb], nb)]
        return float(np.std(means, ddof=1) / np.sqrt(nb))
    summ = dict(liquid=name, T_K=T, rho_exp=rho_target, n_atoms=len(box), n_mol=n_mol, dt_fs=DT_FS, h_mass=H_MASS,
                npt_ps=npt_ps, U_liq_eV_per_mol=u_liq, rho_mean=float(dens[prod].mean()) if prod.any() else None,
                rho_std=float(dens[prod].std()) if prod.any() else None,
                rho_sem=block_sem(dens[prod]) if prod.any() else None,
                U_liq_sem_eV_per_mol=(block_sem(np.array(log["Epot_eV"])[prod]) or 0) / n_mol if prod.any() else None,
                P_mean_bar=float(np.nanmean(np.array(log["P_bar"])[prod])) if prod.any() else None,
                ms_per_step=round(1e3 * wall / max(n_total - step0, 1), 1), status="done")
    json.dump(summ, open(outdir / "summary.json", "w"), indent=1)
    if ckpt.exists():
        ckpt.unlink()
    print(f"{name}: done {json.dumps(summ)}", flush=True)
    return summ


GAS_COPIES, GAS_PS, GAS_EQUIL_PS = 32, 10.0, 2.0
EV_TO_KJ_MOL = 96.4853


def gas_phase(name, liq, outdir, seed=0):
    """<U_gas> per molecule: GAS_COPIES independent molecules in vacuum, NVT Langevin at T_exp for
    GAS_PS (deuterium masses, gamma 5/ps), averaged after GAS_EQUIL_PS. Saved as gas.json."""
    path = outdir / "gas.json"
    if path.exists():
        return json.load(open(path))
    from ase import Atoms
    model = load_model(name, stress=False)
    mono = build_monomer(liq["smiles"])
    T = float(liq["T_K"]); kT = T * MetalUnits.temperature
    dt = DT_FS * 1e-3 * MetalUnits.time
    s = make_state([Atoms(mono.get_chemical_symbols(), positions=mono.positions) for _ in range(GAS_COPIES)])
    s.masses = torch.where(s.atomic_numbers == 1, torch.full_like(s.masses, H_MASS), s.masses)
    s.rng = seed + 7
    md = ts.nvt_langevin_init(s, model, kT=kT)
    n_steps, n_eq = int(GAS_PS * 1000 / DT_FS), int(GAS_EQUIL_PS * 1000 / DT_FS)
    e_sum, n_rec = 0.0, 0
    for step in range(n_steps):
        md = ts.nvt_langevin_step(md, model, dt=dt, kT=kT, gamma=5.0 / MetalUnits.time)
        if step >= n_eq and step % LOG_EVERY == 0:
            e_sum += float(md.energy.mean()); n_rec += 1
    out = dict(U_gas_eV=e_sum / n_rec, copies=GAS_COPIES, ps=GAS_PS, T_K=T)
    json.dump(out, open(path, "w"), indent=1)
    del model
    torch.cuda.empty_cache()
    return out


def capability(name):
    """Does the model return stress for a periodic box, and how fast is one step on ~600 atoms?"""
    model = load_model(name)
    liq = dict(name="water", smiles="O", T_K="298", rho_exp="0.997")
    box, _ = build_box(liq, 600)
    s = make_state([box])
    out = model(s)
    print(f"{name}: keys {sorted(out)}; stress {'yes' if 'stress' in out else 'NO'}", flush=True)
    if "stress" in out:
        print(f"  stress diag (eV/A^3) {out['stress'][0].diagonal().tolist()}", flush=True)
    if DEV.type != "cuda":
        return
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5):
        model(s)
    torch.cuda.synchronize()
    print(f"  {1e3 * (time.perf_counter() - t) / 5:.0f} ms per energy+force(+stress) call, {len(box)} atoms; "
          f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def main():
    global COMPRESS_PS, NVT_PS, CKPT_EVERY, OUT, DT_FS, H_MASS
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("liquids", nargs="*")
    ap.add_argument("--npt-ps", type=float, default=100.0)
    ap.add_argument("--n-atoms", type=int, default=N_ATOMS)
    ap.add_argument("--test-steps", type=int, default=None)
    ap.add_argument("--capability", action="store_true")
    ap.add_argument("--quick", action="store_true", help="speed test: 200 + 100 NVT steps, 300 NPT steps")
    ap.add_argument("--dt-fs", type=float, default=DT_FS, help="time step (fs)")
    ap.add_argument("--h-mass", type=float, default=H_MASS, help="hydrogen mass (u); statics do not depend on it")
    ap.add_argument("--tag", default="", help="suffix for the run directory, e.g. _dt2")
    ap.add_argument("--gpu-fraction", type=float, default=float(os.environ.get("LIQ_GPU_FRACTION", "1.0")))
    a = ap.parse_args()
    if DEV.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_fraction)
    if a.capability:
        return capability(a.model)
    liqs = {l["name"]: l for l in load_liquids(LIQUIDS_CSV)}
    DT_FS, H_MASS = a.dt_fs, a.h_mass
    if a.quick:
        COMPRESS_PS, NVT_PS, CKPT_EVERY, a.npt_ps = 0.2, 0.1, 100, 0.3
        OUT = OUT.parent / "runs_liquids_speedtest"
    model = load_model(a.model)
    for name in a.liquids:
        outdir = OUT / a.model / (name.replace(" ", "_") + a.tag)
        summ = run_liquid(model, name, liqs[name], outdir, a.npt_ps, a.n_atoms, a.test_steps)
        if summ.get("status") != "done" or a.quick or a.test_steps or "dHvap_kJ_mol" in summ:
            continue
        gas = gas_phase(a.model, liqs[name], outdir)
        summ["U_gas_eV"] = gas["U_gas_eV"]
        # Enthalpy of vaporisation: <U_gas> - <U_liq>/N + RT (kinetic energies cancel classically).
        summ["dHvap_kJ_mol"] = (gas["U_gas_eV"] - summ["U_liq_eV_per_mol"]) * EV_TO_KJ_MOL + 0.0083145 * float(liqs[name]["T_K"])
        json.dump(summ, open(outdir / "summary.json", "w"), indent=1)
        print(f"{name}: dHvap {summ['dHvap_kJ_mol']:.2f} kJ/mol", flush=True)


if __name__ == "__main__":
    main()
