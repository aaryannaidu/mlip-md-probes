"""Model x temperature summary of the MD22 runs, non-failing systems separated from guard trips.

Reads results/stability_md/md22/<model>/T*.npz (stability_md.py --set md22).
Usage: python scripts/stability_md/md22_table.py MODEL [MODEL ...]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
root = ROOT / "results" / "stability_md" / "md22"
print(f"{'model':11s} {'stage':6s} {'blowups':>8s} {'medJump_ok':>10s} {'maxJump_ok':>10s} {'anyBreak_ok':>11s} {'brokenEnd_ok':>12s} {'dmin_ok':>7s} {'Fmax_ok':>7s}")
for m in sys.argv[1:]:
    for f in sorted((root / m).glob("T*.npz")):
        d = np.load(f, allow_pickle=True)
        g = d["guard_step"]; ok = g < 0
        nb = d["n_broken"][:, ok]
        print(f"{m:11s} {f.stem:6s} {f'{(~ok).sum()}/{len(g)}':>8s} {np.median(d['max_T_jump_10fs'][ok]):10.0f} {d['max_T_jump_10fs'][ok].max():10.0f} "
              f"{f'{int((nb.max(axis=0) > 0).sum())}/{ok.sum()}':>11s} {int(nb[-1].sum()):12d} {d['dmin_A'][:, ok].min():7.2f} {np.nanmax(d['Fmax_eVA'][:, ok]):7.1f}")
