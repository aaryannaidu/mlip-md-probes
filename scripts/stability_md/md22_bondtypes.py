"""Which bonds are broken / which new contacts exist in the last saved frame of each MD22 stage.

Reads results/stability_md/md22/<model>/ (stability_md.py --set md22): T*.npz and relaxed.extxyz.
Usage: python scripts/stability_md/md22_bondtypes.py STAGE MODEL [MODEL ...]     e.g. T5000 orbmol_v2 mace_omol
"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from ase.io import read
from ase.data import covalent_radii

BOND_SCALE, BROKEN_RATIO, FORMED_SCALE = 1.25, 1.5, 1.0   # same as stability_md.py
ROOT = Path(__file__).resolve().parents[2]
root = ROOT / "results" / "stability_md" / "md22"
stage = sys.argv[1]
for m in sys.argv[2:]:
    f = root / m / f"{stage}.npz"
    if not f.exists():
        continue
    mols = read(root / m / "relaxed.extxyz", index=":")
    d = np.load(f, allow_pickle=True)
    names = [str(x) for x in d["system_names"]]
    frames = d["frames"]                          # (n_frames, total_atoms, 3)
    nat = [len(mols[i // 3]) for i in range(len(names))]   # molecule-major, 3 seeds each
    off = np.concatenate([[0], np.cumsum(nat)])
    print(f"\n## {m} {stage}: broken bonds / new contacts in the last frame, summed over 3 seeds")
    for k in range(0, len(names), 3):
        a = mols[k // 3]; sym = a.get_chemical_symbols(); p0 = a.positions
        i, j = np.triu_indices(len(a), 1)
        rc = covalent_radii[a.numbers][i] + covalent_radii[a.numbers][j]
        d0 = np.linalg.norm(p0[i] - p0[j], axis=1); bonded = d0 < BOND_SCALE * rc
        brk, frm = Counter(), Counter()
        for s in range(k, k + 3):
            p = frames[-1, off[s]:off[s + 1]]
            dd = np.linalg.norm(p[i] - p[j], axis=1)
            for b in np.where(bonded & (dd > BROKEN_RATIO * d0))[0]:
                brk["-".join(sorted((sym[i[b]], sym[j[b]])))] += 1
            for b in np.where(~bonded & (dd < FORMED_SCALE * rc))[0]:
                frm["-".join(sorted((sym[i[b]], sym[j[b]])))] += 1
        print(f"{names[k][:24]:24s} broken {dict(brk.most_common())}  new {dict(frm.most_common())}")
