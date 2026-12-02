"""Intermolecular radial distribution functions from liquid_md.py frames.

g(r) between element pairs (e.g. O-O for water), counting only pairs in different molecules,
minimum image in the (cubic) box of each frame, averaged over the second half of the run.

Usage: python scripts/liquids/liquid_rdf.py <run_dir> [pairs...]      e.g. O-O O-H  (default: all element pairs)
       python scripts/liquids/liquid_rdf.py results/liquids/uma_s/water > results/liquids/uma_s/water/rdf_peaks.txt
Writes rdf.npz (r, g per pair) into the run directory and prints the first-peak position/height
(saved as rdf_peaks.txt for the runs in results/liquids/).
"""
import sys
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np

R_MAX, DR = 8.0, 0.02


def rdf(frames, cells, symbols, n_per_mol, a, b):
    sym = np.array(symbols)
    ia, ib = np.where(sym == a)[0], np.where(sym == b)[0]
    mol = np.arange(len(sym)) // n_per_mol
    same = mol[ia][:, None] == mol[ib][None]
    edges = np.arange(0, R_MAX + DR, DR)
    hist, rho_sum = np.zeros(len(edges) - 1), 0.0
    for pos, cell in zip(frames, cells):
        L = cell[0, 0]
        d = pos[ia][:, None] - pos[ib][None]
        d -= L * np.round(d / L)
        r = np.sqrt((d ** 2).sum(-1))[~same]
        r = r[(r > 0) & (r < min(R_MAX, L / 2))]
        hist += np.histogram(r, edges)[0]
        rho_sum += (len(ib) - same.sum(1).mean()) / L ** 3   # b atoms in other molecules
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = hist / (len(ia) * shell * rho_sum)        # rho averaged over frames via rho_sum
    return 0.5 * (edges[1:] + edges[:-1]), g


def main():
    run = Path(sys.argv[1])
    d = np.load(run / "frames.npz", allow_pickle=True)
    pos, cells, symbols, npm = d["positions"], d["cells"], list(d["symbols"]), int(d["n_per_mol"])
    half = len(pos) // 2
    pairs = sys.argv[2:] or [f"{a}-{b}" for a, b in combinations_with_replacement(sorted(set(symbols)), 2)]
    out = {}
    for p in pairs:
        a, b = p.split("-")
        r, g = rdf(pos[half:], cells[half:], symbols, npm, a, b)
        out[p] = g
        gs = np.convolve(g, np.ones(5) / 5, mode="same")           # light smoothing for peak finding
        peaks = [i for i in range(1, len(r) - 1) if r[i] > 1.4 and gs[i] > 1.0 and gs[i] >= gs[i - 1] and gs[i] > gs[i + 1]]
        k = peaks[0] if peaks else int(np.argmax(g))
        print(f"{run.parent.name}/{run.name} {p}: first peak {r[k]:.2f} A, height {g[k]:.2f}")
    np.savez(run / "rdf.npz", r=r, **out)


if __name__ == "__main__":
    main()
