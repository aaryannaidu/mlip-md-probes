"""Is OrbMol's lack of translation invariance in periodic boxes a property of its neighbour search?

periodic_invariance.py found OrbMol's forces changing by up to 0.76 eV/A (RMS up to 93 meV/A) when a liquid box is
translated or its cell vectors are chosen differently; UMA-S, eSEN and the MACE models changed by < 7 meV/A. The
liquid runs built OrbMol with TorchSim's default edge method. This repeats the translation test with the default and
with the exact 'knn_brute_force' search: for each of the 8 liquid boxes of periodic_invariance.py, 4 random rigid
translations; reports the spread of the energy per atom, of the pressure (virial, bar) and the force changes.
Usage: python scripts/precision/orb_edge_check.py
Output: results/invariance/orb_edge_check.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "liquids"))
sys.path.insert(0, str(ROOT / "scripts" / "precision"))
import liquid_md as L
import torch
from periodic_invariance import boxes, OUT
from orb_models.forcefield import pretrained
from torch_sim.models.orb import OrbModel


def evaluate(model, a):
    o = model(L.make_state([a]))
    S = o["stress"][0].detach().double().cpu().numpy()
    return float(o["energy"][0]), o["forces"].detach().double().cpu().numpy(), float(-np.trace(S) / 3 * 1.602176634e6)


res = {}
for method in (None, "knn_brute_force"):
    ff, adapter = pretrained.orbmol_v2(device=L.DEV, precision="float32-high")
    model = OrbModel(ff, adapter, device=L.DEV, **({} if method is None else {"edge_method": method}))
    print(f"edge method {method}: resolved to {getattr(model, 'edge_method', '?')}; adapter max neighbours {getattr(adapter, 'max_num_neighbors', '?')}", flush=True)
    rng = np.random.default_rng(7)
    for key, a in boxes().items():
        E0, F0, P0 = evaluate(model, a)
        dE, dP, dFmax, dFrms = [], [], [], []
        for _ in range(4):
            t = a.copy(); t.positions += rng.uniform(0, 1, 3) @ a.cell.array; t.wrap()
            E, F, P = evaluate(model, t)
            d = np.linalg.norm(F - F0, axis=1)
            dE.append(1e3 * (E - E0) / len(a)); dP.append(P - P0); dFmax.append(1e3 * d.max()); dFrms.append(1e3 * np.sqrt(np.mean(d ** 2)))
        res[f"{method}|{key}"] = dict(P0=P0, dE_meV_atom_max=float(np.max(np.abs(dE))), dP_bar=[float(x) for x in dP],
                                      dF_max_meV=float(np.max(dFmax)), dF_rms_meV=float(np.max(dFrms)))
        print(f"  {key:28s} P {P0:8.0f} bar; translations change P by {', '.join(f'{x:+.0f}' for x in dP)} bar; "
              f"E by up to {np.max(np.abs(dE)):.3f} meV/atom; F by up to {np.max(dFmax):.0f} meV/A (RMS {np.max(dFrms):.1f})", flush=True)
    del model; torch.cuda.empty_cache()
json.dump(res, open(OUT / "orb_edge_check.json", "w"), indent=1)
