"""
bsct_mlip_compare.py
=====================
Run a handful of MLIPs against the real BSCT-SPICE DFT bond-scan dataset
(Liu et al., https://arxiv.org/html/2602.04861v2, data+code at
https://github.com/ryanliu30/bsct) and compare:

  1. The paper's own FSD metric (full/compress/stretch), computed with a REAL
     DFT reference trajectory — using their own compute_system_metrics(), not
     a reimplementation, so the numbers are exactly comparable to the paper.
  2. Energy / force MAE vs DFT (also via their own code).
  3. A reference-free PES-shape metric suite computed on each model's own
     predicted curve (no DFT needed) — detrended roughness (compression AND
     stretch), Spearman monotonicity, stretch-side inflection test, harmonic-
     runaway index, and persistence-weighted spurious-minima detection with a
     distance-scaled leniency (wells further from equilibrium are penalized
     less, since near-dissociation electronic effects can produce genuine
     local wells).

Produces a single self-contained HTML report (Plotly) with:
  - a dropdown to pick bond type + system
  - toggleable legend (click a model name to hide/show its curve)
  - the real DFT curve always shown as a thick reference line
  - a metrics table (FSD + reference-free) that updates with the selection

Models run (pass --models to choose):
  orbmol_v2, uma_s, mace_polar, esen_sm_cons, mace_omol

The module also provides get_calculator() (ASE calculators of the models) and
reference_free_metrics(), which other scripts import.

Usage
-----
  # first time: clone the dataset+code (auto-done if missing)
  python scripts/initial_study/bsct_mlip_compare.py --bond_types C-C C-O C-N --n_systems 4

  # rerun just a couple of models
  python scripts/initial_study/bsct_mlip_compare.py --models orbmol_v2 mace_polar

  # regenerate the HTML report from a previous run's saved JSON, no re-inference
  python scripts/initial_study/bsct_mlip_compare.py --replot

  # smoke test: DFT curves only, no models, no GPU needed (checks the report path)
  python scripts/initial_study/bsct_mlip_compare.py --models --n_systems 2

Environment
-----------
  BSCT_DATA         the bsct_spice data folder of a clone of github.com/ryanliu30/bsct
                    (default external/bsct/bsct_spice). The clone root is its parent folder:
                    this script also imports the BSCT evaluation code from <clone>/src, and
                    clones the repository there if it is missing.
  ESEN_CHECKPOINT   path to esen_sm_conserving_all.pt (default external/esen_sm_conserving_all.pt)

Outputs
-------
  results/initial_study/
    raw_results.json          - all curves + metrics, reusable with --replot
    bsct_mlip_report.html     - the interactive report
"""

import os, sys, json, argparse, subprocess, random
from collections import defaultdict
from pathlib import Path

import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
BSCT_REPO_URL = "https://github.com/ryanliu30/bsct"
BSCT_DATA = Path(os.environ.get("BSCT_DATA", ROOT / "external" / "bsct" / "bsct_spice"))
DEFAULT_BSCT_ROOT = str(BSCT_DATA.parent)
ESEN_CHECKPOINT = os.environ.get("ESEN_CHECKPOINT", str(ROOT / "external" / "esen_sm_conserving_all.pt"))
RESULTS_DIR = str(ROOT / "results" / "initial_study")
os.makedirs(RESULTS_DIR, exist_ok=True)


def ensure_bsct_repo(root):
    """Clone the BSCT repo (data + eval code) if not already present."""
    if os.path.exists(os.path.join(root, "bsct_spice")) and os.path.exists(
        os.path.join(root, "src", "bsct")
    ):
        return
    print(f"BSCT repo not found at {root} — cloning (this pulls the dataset, "
          f"~a few hundred MB) ...")
    subprocess.run(["git", "clone", "--depth", "1", BSCT_REPO_URL, root], check=True)


# ── model registry ───────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "orbmol_v2": {
        "label": "OrbMol-v2", "family": "orb",
        "loader": {"builder": "orbmol_v2"},
    },
    "uma_s": {
        "label": "UMA-S-1p1 (omol)", "family": "fairchem",
        "loader": {"predict_unit": "uma-s-1p1", "task_name": "omol"},
    },
    "mace_polar": {
        "label": "MACE-POLAR-1-L", "family": "mace",
        "loader": {"variant": "polar_1_l"},
    },
    "esen_sm_cons": {
        "label": "eSEN-sm-conserving", "family": "fairchem",
        "loader": {"checkpoint": "checkpoints/esen_sm_conserving_all.pt", "task_name": "omol"},
    },
    "mace_omol": {
        "label": "MACE-OMol-XL (f32)", "family": "mace",
        "loader": {"variant": "omol_xl", "force_dtype": "float32"},
    },
}
MODEL_LABELS = {k: v["label"] for k, v in MODEL_REGISTRY.items()}


def get_calculator(model_key, dtype="float64"):
    import torch
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = MODEL_REGISTRY[model_key]
    fam, ldr = spec["family"], spec["loader"]
    print(f"  loading {spec['label']} | family={fam} | {device}")
    if fam == "mace":
        return _load_mace(ldr, device, dtype)
    if fam == "fairchem":
        return _load_fairchem(ldr, device)
    if fam == "orb":
        return _load_orb(ldr, device)
    raise ValueError(f"unknown family {fam}")


def _load_mace(ldr, device, dtype):
    variant = ldr["variant"]
    if variant == "omol_xl":
        from mace.calculators import mace_omol
        return mace_omol(model="extra_large", device=device,
                          default_dtype=ldr.get("force_dtype", "float32"))
    if variant == "polar_1_l":
        from mace.calculators import mace_polar
        return mace_polar(model="polar-1-l", device=device, default_dtype=dtype)
    raise ValueError(f"unknown mace variant {variant}")


def _load_fairchem(ldr, device):
    from fairchem.core import FAIRChemCalculator
    if "predict_unit" in ldr:
        from fairchem.core import pretrained_mlip
        predictor = pretrained_mlip.get_predict_unit(
            ldr["predict_unit"], device=device, inference_settings="default")
    else:
        from fairchem.core.units.mlip_unit import load_predict_unit
        ckpt_name = ldr["checkpoint"]
        local = ESEN_CHECKPOINT
        if not os.path.exists(local):
            raise FileNotFoundError(
                f"Checkpoint not found at {local}\n"
                f"Download {ckpt_name} from huggingface.co/facebook/OMol25 "
                f"and set ESEN_CHECKPOINT to its path.")
        predictor = load_predict_unit(path=local, device=device)
    return FAIRChemCalculator(predictor, task_name=ldr["task_name"])


def _load_orb(ldr, device):
    from ase.calculators.calculator import Calculator, all_changes
    from orb_models.forcefield import pretrained

    builder = getattr(pretrained, ldr["builder"])
    out = builder(device=device, precision=ldr.get("precision", "float32-high"))
    orbff, atoms_adapter = out

    class OrbMolCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            graph = atoms_adapter.from_ase_atoms(atoms, device=device)
            result = orbff.predict(graph, split=False)
            e = result.get("energy")
            f = result.get("grad_forces", result.get("forces"))
            e_val = float(e.item() if hasattr(e, "item") else e)
            f_arr = np.asarray(f.detach().cpu().numpy() if hasattr(f, "detach") else f, dtype=float)
            self.results = {"energy": e_val, "forces": f_arr}

    return OrbMolCalculator()


# ── BSCT data loading + real FSD (reusing their own code, not reimplemented) ─

def load_system_with_calc(bsct_src_root, calc, dataset, system_id):
    """Read one BSCT system dir, evaluate `calc` on every frame, and return a
    bsct._infer.System (ground truth + model predictions) ready for
    bsct._eval.compute_system_metrics(). Mirrors the per-system logic inside
    bsct._infer.run_inference, scoped to a single system so we can pick a
    small subset instead of running the whole dataset."""
    sys.path.insert(0, os.path.join(bsct_src_root, "src"))
    from bsct._infer import System
    import ase.io

    system_dir = os.path.join(bsct_src_root, "bsct_spice", dataset, system_id)
    partition = np.load(os.path.join(system_dir, "partition.npz"))
    n = int(partition["perturb_range"][2])
    lincoords = np.linspace(*partition["perturb_range"][:2], num=n)

    positions, gt_energies, gt_forces_list = [], [], []
    calc_energies, calc_forces_list = [], []
    for i in range(n):
        fpath = os.path.join(system_dir, f"atoms_{i}.xyz")
        gt_atoms = ase.io.read(fpath)
        positions.append(gt_atoms.get_positions())
        gt_energies.append(gt_atoms.get_potential_energy())
        gt_forces_list.append(gt_atoms.get_forces())

        atoms = gt_atoms.copy()
        atoms.info["charge"] = int(gt_atoms.info.get("charge", 0))
        atoms.info["spin"] = int(gt_atoms.info.get("spin", 0)) or 1
        atoms.calc = calc
        try:
            e = float(atoms.get_potential_energy())
            f = np.asarray(atoms.get_forces(), float)
        except Exception as ex:
            e, f = np.nan, np.full_like(gt_forces_list[-1], np.nan)
        calc_energies.append(e)
        calc_forces_list.append(f)

    gt_energy = np.array(gt_energies)
    gt_forces = np.array(gt_forces_list)
    calc_energy = np.array(calc_energies)
    calc_forces = np.array(calc_forces_list)
    mask = ~(np.isnan(gt_energy) | np.isnan(calc_energy))

    return System(
        dataset=dataset, system_id=system_id,
        positions=np.array(positions)[mask],
        gt_energy=gt_energy[mask], gt_forces=gt_forces[mask],
        calc_energy=calc_energy[mask], calc_forces=calc_forces[mask],
        lincoords=lincoords[mask],
    )


# ── reference-free metric suite (no DFT needed) ──────────────────────────────

def _detrended_roughness(rb, Eb, window=9, poly=3):
    """RMS of the residual after a local Savitzky-Golay trend fit. Ignores a
    legitimately steep/curving trend (e.g. the repulsive wall); isolates
    local kinks/spikes that no smooth local cubic can absorb."""
    from scipy.signal import savgol_filter
    n = len(rb)
    w = min(window, n - (1 - n % 2))
    if w < poly + 2:
        return 0.0, np.zeros_like(Eb)
    if w % 2 == 0:
        w -= 1
    trend = savgol_filter(Eb, w, poly)
    residual = Eb - trend
    return float(np.sqrt(np.mean(residual ** 2))), residual


def _branch_derivs(rb, Eb):
    from scipy.interpolate import UnivariateSpline
    s = len(rb) * (0.02 * np.ptp(Eb)) ** 2 if np.ptp(Eb) > 1e-8 else 1e-6
    spl = UnivariateSpline(rb, Eb, k=4, s=s)
    return spl.derivative(1)(rb), spl.derivative(2)(rb), spl.derivative(3)(rb)


def reference_free_metrics(r, E):
    from scipy.stats import spearmanr
    from scipy.signal import argrelmin

    r, E = np.asarray(r, float), np.asarray(E, float)
    re_idx = int(np.argmin(E))
    re = r[re_idx]
    compress = r <= re
    stretch = r >= re
    out = {}

    for label, mask in [("compress", compress), ("stretch", stretch)]:
        rb, Eb = r[mask], E[mask]
        if mask.sum() < 6:
            continue
        rough_rms, _ = _detrended_roughness(rb, Eb)
        out[f"detrended_roughness_{label}"] = round(rough_rms, 5)
        rho, _ = spearmanr(rb, Eb)
        out[f"spearman_{label}"] = round(float(rho), 4)
        d1, d2, d3 = _branch_derivs(rb, Eb)
        out[f"jerk_L2_raw_{label}"] = round(float(np.trapezoid(d3 ** 2, rb)), 2)
        if label == "stretch":
            sign_changes = np.where(np.diff(np.sign(d2)) < 0)[0]
            out["has_stretch_inflection"] = bool(len(sign_changes) > 0)
            out["inflection_r_frac"] = (
                round(float((rb[sign_changes[0]] - re) / (rb[-1] - re)), 4)
                if len(sign_changes) > 0 else None
            )
            tail_w = (rb - re) / (rb[-1] - re)
            out["harmonic_runaway_index"] = round(
                float(np.trapezoid(np.maximum(0, d2) * tail_w ** 2, rb)), 4
            )

    # persistence-weighted spurious minima, distance-scaled leniency:
    # threshold grows with |r - r_e| so wells further out (more plausibly real
    # dissociation-regime electronic structure) are penalized less.
    minima_idx = [i for i in argrelmin(E, order=1)[0] if i != re_idx]
    span = max(r.max() - re, re - r.min(), 1e-6)
    persistences, minima_info = [], []
    for i in minima_idx:
        left = E[: i + 1].max() if i > 0 else E[i]
        right = E[i:].max()
        barrier = min(left, right) - E[i]
        dist_frac = abs(r[i] - re) / span
        branch = "stretch" if r[i] >= re else "compress"
        threshold = 0.03 + (0.12 * dist_frac if branch == "stretch" else 0.0)
        if barrier > threshold:
            persistences.append(barrier)
            minima_info.append({"r": round(float(r[i]), 4), "branch": branch,
                                 "barrier_eV": round(float(barrier), 4),
                                 "threshold_used_eV": round(float(threshold), 4)})
    out["n_spurious_minima"] = len(persistences)
    out["spurious_minima_energy_eV"] = round(sum(persistences), 4)
    out["spurious_minima_detail"] = minima_info
    return out


# ── main pipeline ────────────────────────────────────────────────────────────

def discover_systems(bsct_root, bond_types, n_systems, seed):
    rng = random.Random(seed)
    spice_root = os.path.join(bsct_root, "bsct_spice")
    available = sorted(os.listdir(spice_root))
    if bond_types:
        bond_types = [b for b in bond_types if b in available]
    else:
        bond_types = available
    picked = {}
    for bt in bond_types:
        sys_ids = [d for d in os.listdir(os.path.join(spice_root, bt))
                   if os.path.isdir(os.path.join(spice_root, bt, d))]
        rng.shuffle(sys_ids)
        picked[bt] = sys_ids[:n_systems]
    return picked


def run(args):
    ensure_bsct_repo(args.bsct_root)
    systems_by_bond = discover_systems(args.bsct_root, args.bond_types,
                                        args.n_systems, args.seed)
    total = sum(len(v) for v in systems_by_bond.values())
    print(f"Selected {total} systems across {len(systems_by_bond)} bond types: "
          f"{ {k: len(v) for k, v in systems_by_bond.items()} }")

    # results[bond_type][system_id] = {"dft": {...}, "models": {model_key: {...}}}
    results = defaultdict(dict)

    # always compute the DFT-only entry (r, E, reference-free metrics on real DFT)
    sys.path.insert(0, os.path.join(args.bsct_root, "src"))
    import ase.io
    from ase.data import covalent_radii

    for bt, sys_ids in systems_by_bond.items():
        for sid in sys_ids:
            system_dir = os.path.join(args.bsct_root, "bsct_spice", bt, sid)
            partition = np.load(os.path.join(system_dir, "partition.npz"))
            bond_index = partition["bond_index"]
            i_atom, j_atom = int(bond_index[0]), int(bond_index[1])
            n = int(partition["perturb_range"][2])

            frames = []
            for k in range(n):
                fpath = os.path.join(system_dir, f"atoms_{k}.xyz")
                if not os.path.exists(fpath):
                    continue
                atoms = ase.io.read(fpath)
                try:
                    E = atoms.get_potential_energy()
                except Exception:
                    continue
                r = atoms.get_distance(i_atom, j_atom)
                frames.append((r, E))
            if len(frames) < 10:
                print(f"  [skip] {bt}/{sid}: too few valid DFT frames")
                continue
            frames.sort(key=lambda x: x[0])
            r_arr = np.array([f[0] for f in frames])
            E_arr = np.array([f[1] for f in frames])
            E_arr = E_arr - E_arr.min()

            results[bt][sid] = {
                "dft": {
                    "r": r_arr.round(4).tolist(),
                    "E": E_arr.round(4).tolist(),
                    "metrics": reference_free_metrics(r_arr, E_arr),
                },
                "models": {},
            }
    print(f"DFT curves loaded for {sum(len(v) for v in results.values())} systems.\n")

    # run each model over the same selected systems
    for model_key in args.models:
        print(f"{'-'*60}\n{MODEL_LABELS.get(model_key, model_key)}\n{'-'*60}")
        try:
            calc = get_calculator(model_key, args.dtype)
        except Exception as e:
            print(f"  LOAD ERROR: {type(e).__name__}: {e}")
            continue

        from bsct._eval import compute_system_metrics

        for bt, sids in results.items():
            for sid in list(sids.keys()):
                try:
                    system = load_system_with_calc(args.bsct_root, calc, bt, sid)
                    fsd = compute_system_metrics(system)
                    r_arr = system.lincoords
                    E_model = system.calc_energy - system.calc_energy[np.argmin(system.gt_energy)]
                    ref_free = reference_free_metrics(r_arr, E_model - E_model.min())
                    results[bt][sid]["models"][model_key] = {
                        "r": r_arr.round(4).tolist(),
                        "E": (E_model - E_model.min()).round(4).tolist(),
                        "fsd_full": round(fsd["full_smoothness"], 4),
                        "fsd_compress": round(fsd["compress_smoothness"], 4),
                        "fsd_stretch": round(fsd["stretch_smoothness"], 4),
                        "energy_mae_eV": round(fsd["full_energy_mae"], 4),
                        "forces_mae_eVA": round(fsd["full_forces_mae"], 4),
                        "reference_free_metrics": ref_free,
                    }
                    print(f"  {bt}/{sid}: FSD={fsd['full_smoothness']:.3f}  "
                          f"E_MAE={fsd['full_energy_mae']:.3f} eV")
                except Exception as e:
                    print(f"  {bt}/{sid}: FAILED ({type(e).__name__}: {str(e)[:120]})")
                    results[bt][sid]["models"][model_key] = {"error": str(e)[:300]}

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = os.path.join(RESULTS_DIR, "raw_results.json")
    with open(out_path, "w") as f:
        json.dump({"results": results, "model_labels": MODEL_LABELS,
                    "models_run": args.models}, f, indent=2)
    print(f"\nSaved raw results -> {out_path}")
    return results


# ── HTML report ──────────────────────────────────────────────────────────────

REPORT_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>BSCT bond-scan comparison</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js@2.32.0/dist/plotly.min.js"></script>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; color: #222; }
  h1 { font-size: 20px; font-weight: 500; }
  .controls { display: flex; gap: 16px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }
  select { padding: 6px 10px; font-size: 14px; border-radius: 6px; border: 1px solid #ccc; }
  #chart { width: 100%; height: 560px; }
  table { border-collapse: collapse; width: 100%; margin-top: 20px; font-size: 13px; }
  th, td { border: 1px solid #ddd; padding: 6px 10px; text-align: right; }
  th { background: #f5f5f5; text-align: center; }
  td:first-child, th:first-child { text-align: left; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; }
  .ok { background: #e3f5e3; color: #1a6b1a; }
  .warn { background: #fdecea; color: #a3312a; }
  caption { text-align: left; font-weight: 500; margin-bottom: 6px; }
</style>
</head>
<body>
<h1>BSCT-SPICE bond scans: real DFT vs MLIPs</h1>
<div class="controls">
  <label>Bond type:
    <select id="bondSel"></select>
  </label>
  <label>System:
    <select id="sysSel"></select>
  </label>
  <span style="color:#777; font-size:13px;">Click a legend entry to toggle a curve on/off.</span>
</div>
<div id="chart"></div>

<table id="metricsTable">
  <caption>Metrics for the selected system (FSD = paper's Force Smoothness Deviation vs real DFT, lower = smoother; reference-free metrics use no DFT)</caption>
  <thead><tr id="metricsHead"></tr></thead>
  <tbody id="metricsBody"></tbody>
</table>

<script>
const DATA = __DATA_JSON__;
const MODEL_LABELS = __MODEL_LABELS_JSON__;
const MODEL_KEYS = __MODEL_KEYS_JSON__;
const COLORS = {
  "__DFT__": "#111111",
  0: "#2a78d6", 1: "#e34948", 2: "#eda100", 3: "#4a3aa7", 4: "#008300", 5: "#e87ba4"
};

const bondSel = document.getElementById("bondSel");
const sysSel = document.getElementById("sysSel");

function populateBondSelect() {
  bondSel.innerHTML = "";
  Object.keys(DATA).sort().forEach(bt => {
    const opt = document.createElement("option");
    opt.value = bt; opt.textContent = bt;
    bondSel.appendChild(opt);
  });
}

function populateSysSelect() {
  const bt = bondSel.value;
  sysSel.innerHTML = "";
  Object.keys(DATA[bt] || {}).forEach(sid => {
    const opt = document.createElement("option");
    opt.value = sid; opt.textContent = sid;
    sysSel.appendChild(opt);
  });
}

function fmt(v, d) {
  if (v === null || v === undefined) return "&mdash;";
  if (typeof v === "boolean") return v ? '<span class="badge ok">yes</span>' : '<span class="badge warn">no</span>';
  if (typeof v === "number") return v.toFixed(d === undefined ? 3 : d);
  return v;
}

function render() {
  const bt = bondSel.value;
  const sid = sysSel.value;
  const entry = (DATA[bt] || {})[sid];
  if (!entry) return;

  const traces = [];
  traces.push({
    x: entry.dft.r, y: entry.dft.E, mode: "lines", name: "DFT (ground truth)",
    line: { color: COLORS["__DFT__"], width: 3.5 }
  });

  MODEL_KEYS.forEach((mk, i) => {
    const m = entry.models[mk];
    if (!m || m.error) return;
    traces.push({
      x: m.r, y: m.E, mode: "lines", name: MODEL_LABELS[mk] || mk,
      line: { color: COLORS[i % 6] || COLORS[i], width: 2 }
    });
  });

  Plotly.newPlot("chart", traces, {
    title: `PES bond scan — ${bt} / ${sid}`,
    xaxis: { title: "r (Å)" },
    yaxis: { title: "E - E_min (eV)" },
    legend: { orientation: "h", y: -0.15 },
    margin: { t: 50 }
  }, { responsive: true });

  renderTable(entry);
}

function renderTable(entry) {
  const head = document.getElementById("metricsHead");
  const body = document.getElementById("metricsBody");
  head.innerHTML = "<th>metric</th><th>DFT</th>" +
    MODEL_KEYS.map(mk => `<th>${MODEL_LABELS[mk] || mk}</th>`).join("");

  const rows = [
    ["FSD (full)", e => e.fsd_full, 3],
    ["FSD (compress)", e => e.fsd_compress, 3],
    ["FSD (stretch)", e => e.fsd_stretch, 3],
    ["Energy MAE (eV)", e => e.energy_mae_eV, 3],
    ["Forces MAE (eV/Å)", e => e.forces_mae_eVA, 3],
    ["--- reference-free (no DFT) ---", null, null],
    ["Detrended roughness, compress", e => (e.reference_free_metrics || e.metrics || {}).detrended_roughness_compress, 5],
    ["Detrended roughness, stretch", e => (e.reference_free_metrics || e.metrics || {}).detrended_roughness_stretch, 5],
    ["Spearman ρ, compress (want -1)", e => (e.reference_free_metrics || e.metrics || {}).spearman_compress, 3],
    ["Spearman ρ, stretch (want +1)", e => (e.reference_free_metrics || e.metrics || {}).spearman_stretch, 3],
    ["Has stretch inflection", e => (e.reference_free_metrics || e.metrics || {}).has_stretch_inflection, null],
    ["Harmonic runaway index", e => (e.reference_free_metrics || e.metrics || {}).harmonic_runaway_index, 4],
    ["Spurious minima (count)", e => (e.reference_free_metrics || e.metrics || {}).n_spurious_minima, 0],
    ["Spurious minima energy (eV)", e => (e.reference_free_metrics || e.metrics || {}).spurious_minima_energy_eV, 4],
  ];

  body.innerHTML = "";
  rows.forEach(([label, fn, dec]) => {
    const tr = document.createElement("tr");
    if (fn === null) {
      tr.innerHTML = `<td colspan="${MODEL_KEYS.length + 2}" style="background:#fafafa;color:#888;">${label}</td>`;
      body.appendChild(tr);
      return;
    }
    let html = `<td>${label}</td>`;
    html += `<td>${fmt(fn(entry.dft), dec)}</td>`;
    MODEL_KEYS.forEach(mk => {
      const m = entry.models[mk];
      html += `<td>${m && !m.error ? fmt(fn(m), dec) : '<span class="badge warn">failed</span>'}</td>`;
    });
    tr.innerHTML = html;
    body.appendChild(tr);
  });
}

bondSel.addEventListener("change", () => { populateSysSelect(); render(); });
sysSel.addEventListener("change", render);

populateBondSelect();
populateSysSelect();
render();
</script>
</body>
</html>
"""


def build_html(results, model_labels, models_run, out_path):
    data_json = json.dumps(results)
    html = (REPORT_TEMPLATE
            .replace("__DATA_JSON__", data_json)
            .replace("__MODEL_LABELS_JSON__", json.dumps(model_labels))
            .replace("__MODEL_KEYS_JSON__", json.dumps(models_run)))
    with open(out_path, "w") as f:
        f.write(html)
    print(f"Report -> {out_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bsct_root", default=DEFAULT_BSCT_ROOT,
                   help="Where the bsct repo (data+code) lives/will be cloned")
    p.add_argument("--bond_types", nargs="*", default=["C-C", "C-O", "C-N"],
                   help="Bond-type subdirectories to sample from (empty = all available)")
    p.add_argument("--n_systems", type=int, default=4,
                   help="Systems (molecules) to sample per bond type")
    p.add_argument("--models", nargs="*", default=list(MODEL_REGISTRY.keys()),
                   choices=list(MODEL_REGISTRY.keys()),
                   help="Models to run. Pass with no values to skip models "
                        "(DFT-only smoke test of the report path).")
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--replot", action="store_true",
                   help="Skip inference; rebuild the HTML from a previous raw_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    if args.replot:
        with open(os.path.join(RESULTS_DIR, "raw_results.json")) as f:
            blob = json.load(f)
        build_html(blob["results"], blob["model_labels"], blob["models_run"],
                   os.path.join(RESULTS_DIR, "bsct_mlip_report.html"))
        return

    results = run(args)
    build_html(results, MODEL_LABELS, args.models,
               os.path.join(RESULTS_DIR, "bsct_mlip_report.html"))


if __name__ == "__main__":
    main()