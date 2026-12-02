"""Per-molecule MD22 outcome table for finished models.

Reads results/stability_md/md22/<model>/T*.npz (stability_md.py --set md22).
Usage: python scripts/stability_md/md22_permol.py MODEL [MODEL ...]
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
root = ROOT / "results" / "stability_md" / "md22"
for m in sys.argv[1:]:
    for f in sorted((root / m).glob("T*.npz")):
        st = f.stem
        d = np.load(f, allow_pickle=True)
        names = [str(x) for x in d["system_names"]]
        meta = json.loads(str(d["meta"]))
        dt = meta["dt_fs"]; ge = meta["geom_every"]
        print(f"\n## {m} {st}  (dt {dt} fs, {meta['n_steps']} steps)")
        print(f"{'molecule':28s} {'guard':>5s} {'1st_guard_fs':>12s} {'Tjump10fs':>18s} {'brk_end':>12s} {'1st_brk_fs':>16s} {'dmin':>5s} {'Fmax':>8s} {'meanT2':>6s}")
        for nm in dict.fromkeys(names):
            idx = [i for i, x in enumerate(names) if x == nm]
            g = d["guard_step"][idx]
            jump = d["max_T_jump_10fs"][idx]
            nb = d["n_broken"][:, idx]
            first_brk = [(np.argmax(nb[:, j] > 0) + 1) * ge * dt if (nb[:, j] > 0).any() else np.nan for j in range(len(idx))]
            Tr = d["T_K"][:, idx]
            print(f"{nm[:28]:28s} {int((g >= 0).sum()):>5d} {str([int(x * dt) if x >= 0 else '-' for x in g]):>12s} "
                  f"{str([int(x) for x in jump]):>18s} {str([int(x) for x in nb[-1]]):>12s} "
                  f"{str([('-' if np.isnan(x) else int(x)) for x in first_brk]):>16s} "
                  f"{d['dmin_A'][:, idx].min():5.2f} {np.nanmax(d['Fmax_eVA'][:, idx]):8.1f} {Tr[len(Tr)//2:].mean():6.0f}")
