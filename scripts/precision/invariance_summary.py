"""Summarise periodic_invariance.py outputs (results/invariance/<model>.json).

Per model and variant, the worst case over the 8 liquid boxes: energy per atom (meV/atom), force (meV/A, largest
over atoms) and stress (bar, largest component) differences from the original box. "repeat" is the same box
evaluated again: the numerical noise floor. For scale: the model differences we report are 10-60 meV/atom in
cohesion (0.03-0.2 eV per molecule) and 300-1,500 bar in pressure. Writes results/invariance/invariance_summary.md.

Usage: uv run --with numpy python scripts/precision/invariance_summary.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "invariance"
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR"}
VARIANTS = ["repeat", "translate", "permute", "cell_choice", "rotate", "super_2x1x1", "super_2x2x2"]
lines = ["# Periodic-cell invariance on the liquid boxes (worst case over 8 boxes)", "",
         "| model | variant | energy (meV/atom) | largest force (meV/Å) | largest stress (bar) |", "|---|---|---|---|---|"]
for m in MODELS:
    p = R / f"{m}.json"
    if not p.exists():
        continue
    d = json.load(open(p))
    for v in VARIANTS:
        rows = [x for k, x in d.items() if k.endswith(f"|{v}")]
        if any("error" in x for x in rows):
            lines.append(f"| {SHORT[m]} | {v} | {sum('error' in x for x in rows)} box(es) out of memory | | |")
            rows = [x for x in rows if "error" not in x]
        if not rows:
            continue
        e = max(rows, key=lambda x: abs(x["dE_meV_atom"]))["dE_meV_atom"]
        lines.append(f"| {SHORT[m]} | {v} | {e:+.4f} | {max(x['dF_max_meV'] for x in rows):.2f} | {max(x['dS_max_bar'] for x in rows):.1f} |")
text = "\n".join(lines)
(R / "invariance_summary.md").write_text(text)
print(text)
