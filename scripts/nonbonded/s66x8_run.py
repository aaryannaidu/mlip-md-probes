"""S66x8 interaction-energy curves with the five ωB97M-family models.

Geometries and references: DESRES DESS66x8 (zenodo.org/records/5676284). 66 neutral dimers x 8
separations (0.90-2.00 x equilibrium). Reference: the "reference" column (silver/bronze-standard
CCSD(T)/CBS, kcal/mol). Interaction energy = E(dimer) - E(A) - E(B), monomers frozen at their
dimer geometry, charge 0, spin 1. Models are the ASE calculators of bsct_mlip_compare.get_calculator
with its default dtype (float64; its registry fixes MACE-OMol to float32).

S66X8_DATA: the folder holding DESS66x8.csv from DESS66x8.zip of the DESRES record (default external/DESS66x8).
Usage:
  python scripts/nonbonded/s66x8_run.py run [models...]    -> results/nonbonded/<model>.json
  python scripts/nonbonded/s66x8_run.py summary            MAE, committee check (printed)
"""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S66X8_CSV = Path(os.environ.get("S66X8_DATA", ROOT / "external" / "DESS66x8")) / "DESS66x8.csv"
OUT_DIR = ROOT / "results" / "nonbonded"
EV_TO_KCAL = 23.0605
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
GPU_FRACTION = 0.3   # cap on this process's share of GPU memory (the GPU was shared with another run)


def load_rows(path):
    rows = []
    for r in csv.DictReader(open(path)):
        n0, n1 = int(r["natoms0"]), int(r["natoms1"])
        rows.append(dict(name=r["system_name"], k=int(r["k_index"]), n0=n0, n1=n1,
                         elements=r["elements"].split(),
                         xyz=np.array(r["xyz"].split(), float).reshape(-1, 3),
                         ref=float(r["reference"]), ccsdt_cbs=float(r["cbs_CCSD(T)_all"])))
    return rows


def run(csv_path, out_dir, models):
    import torch
    from ase import Atoms
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    sys.path.insert(0, str(ROOT / "scripts" / "initial_study"))
    from bsct_mlip_compare import get_calculator
    rows = load_rows(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        t0 = time.time()
        calc = get_calculator(model)

        def energy(sym, pos):
            a = Atoms(sym, positions=pos)
            a.info = {"charge": 0, "spin": 1}
            a.calc = calc
            return a.get_potential_energy()

        ie = []
        for r in rows:
            n0, s, p = r["n0"], r["elements"], r["xyz"]
            e = energy(s, p) - energy(s[:n0], p[:n0]) - energy(s[n0:], p[n0:])
            ie.append(e * EV_TO_KCAL)
        json.dump(dict(model=model, ie_kcal=ie, wall_s=round(time.time() - t0, 1)), open(out_dir / f"{model}.json", "w"))
        print(f"{model}: {len(ie)} curves points in {time.time() - t0:.0f} s", flush=True)
        del calc
        torch.cuda.empty_cache()


def summary(csv_path, out_dir):
    rows = load_rows(csv_path)
    ref = np.array([r["ref"] for r in rows])
    k = np.array([r["k"] for r in rows])
    idx = np.array([int(r["name"].split("_")[0]) for r in rows])
    cat = np.where(idx <= 23, "H-bond", np.where(idx <= 46, "dispersion", "mixed"))
    models = [m for m in MODELS if (out_dir / f"{m}.json").exists()]
    ie = {m: np.array(json.load(open(out_dir / f"{m}.json"))["ie_kcal"]) for m in models}
    sel = {"all": k > -99, "eq (1.00)": k == 0, "short (0.90-0.95)": k < 0, "long (1.05-2.00)": k > 0,
           "H-bond": cat == "H-bond", "dispersion": cat == "dispersion", "mixed": cat == "mixed"}
    print("MAE vs reference, kcal/mol")
    print(f"{'subset':20s}" + "".join(f"{m:>14s}" for m in models) + f"{'committee':>14s}")
    med = np.median(np.stack([ie[m] for m in models]), axis=0)
    for name, s in sel.items():
        print(f"{name:20s}" + "".join(f"{np.abs(ie[m][s] - ref[s]).mean():14.3f}" for m in models)
              + f"{np.abs(med[s] - ref[s]).mean():14.3f}")
    print(f"\nmean signed error at equilibrium (negative = overbinding)")
    print(f"{'':20s}" + "".join(f"{(ie[m][k == 0] - ref[k == 0]).mean():14.3f}" for m in models))
    # Reference-free signal: each model's deviation from the median of the others,
    # compared with its true error.
    print("\ncommittee check: |model - median(others)| vs |model - reference|")
    from scipy.stats import spearmanr
    for m in models:
        others = np.median(np.stack([ie[o] for o in models if o != m]), axis=0)
        dev, err = np.abs(ie[m] - others), np.abs(ie[m] - ref)
        rho = spearmanr(dev, err).correlation
        worst = np.argsort(-dev)[:3]
        print(f"{m:14s} mean dev {dev.mean():.3f}  mean err {err.mean():.3f}  Spearman(dev, err) {rho:.2f}  "
              f"largest dev: " + ", ".join(f"{rows[i]['name']}@{1 + rows[i]['k'] / 100:.2f} ({dev[i]:.2f})" for i in worst))
    # Spread of the committee as an uncertainty estimate for the consensus.
    spread = np.stack([ie[m] for m in models]).std(axis=0)
    print(f"\ncommittee spread (std across models) vs consensus error: Spearman "
          f"{spearmanr(spread, np.abs(med - ref)).correlation:.2f}; mean spread {spread.mean():.3f}")


if __name__ == "__main__":
    mode, csv_path, out_dir = sys.argv[1], S66X8_CSV, OUT_DIR
    if mode == "run":
        run(csv_path, out_dir, sys.argv[2:] or MODELS)
    else:
        summary(csv_path, out_dir)
