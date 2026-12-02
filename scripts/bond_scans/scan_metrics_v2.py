"""Candidate reference-free scan metrics (v2) on the MD22 bond scans, from the saved
energies and forces. No DFT anywhere. The same metrics are computed for the bond scans of
the liquid molecules (liquid_bondscans.py writes the same format).

Per scan and model:
  holes        largest energy drop met while squeezing (compress_drop) or stretching
               (stretch_drop) away from the minimum, and the barrier before each drop
  windows      energy roughness within 1 eV and 5 eV of the model's own minimum, per side
  force        roughness of the generalized force along the scan within 5 eV, relative to
               its RMS (dimensionless, immune to float32 total-energy noise)
  consistency  |F_model - (-dE/dr)| / |dE/dr| within 5 eV: zero for conservative models
  net force    |sum of all atomic forces| (should vanish for an isolated molecule)
  bond         r_e, force constant k and a local-mode frequency from the curvature at the
               minimum, compared with textbook group-frequency ranges where they apply

Writes OUT_DIR/metrics_v2.json, then prints tables. The last table (MACE-OMol forces on the
double-walled nanotube) exists only for the MD22 set; on another set the script stops there.
Usage (from the repository root):
  python -I scripts/bond_scans/scan_metrics_v2.py results/md22
  python -I scripts/bond_scans/scan_metrics_v2.py results/liquid_bondscans uma_s esen_sm_cons orbmol_v2 mace_omol mace_polar"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
import ase.io
from ase.data import atomic_masses

MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar_f32"]
KB = 8.617333e-5                      # eV/K
EV_A2_TO_N_M, AMU, C_CM = 16.0218, 1.66053907e-27, 2.99792458e10
GROUP = {"C-H": (2850, 3100), "H-N": (3250, 3500), "H-O": (3200, 3700), "C=O": (1630, 1750)}


def rough(y, w=9, p=3):
    n = len(y); w = min(w, n - (1 - n % 2)); w -= (w % 2 == 0)
    if w < p + 2:
        return np.nan
    return float(np.sqrt(np.mean((y - savgol_filter(y, w, p)) ** 2)))


def window(E, side, dE):
    i0 = int(np.argmin(E)); step = -1 if side == "compress" else 1
    idx, i = [i0], i0 + step
    while 0 <= i < len(E) and E[i] - E[i0] <= dE:
        idx.append(i); i += step
    return np.array(sorted(idx))


def drops(E, side):
    """Largest energy drop met while walking away from the minimum, and the barrier before it."""
    i0 = int(np.argmin(E))
    seq = range(i0 - 1, -1, -1) if side == "compress" else range(i0 + 1, len(E))
    top, best, barrier = E[i0], 0.0, 0.0
    for i in seq:
        if E[i] > top:
            top = E[i]
        elif top - E[i] > best:
            best, barrier = top - E[i], top - E[i0]
    return float(best), float(barrier)


def bond_fit_force(r, g, i0, half=0.08):
    """r_e and k from the generalized force: g = dE/dL crosses zero at r_e with slope k."""
    m = np.abs(r - r[i0]) <= half
    x, y = r[m] - r[i0], g[m]
    p = np.polyfit(x, y, 3)
    roots = [z.real for z in np.roots(p) if abs(z.imag) < 1e-9 and x.min() <= z.real <= x.max()]
    if not roots:
        return np.nan, np.nan
    x_e = min(roots, key=abs)
    return float(r[i0] + x_e), float(np.polyval(np.polyder(p), x_e))


def bond_fit(r, E, half=0.08):
    i0 = int(np.argmin(E))
    m = np.abs(r - r[i0]) <= half
    if m.sum() < 7:
        m = np.abs(r - r[i0]) <= 1.5 * half
    x, y = r[m] - r[i0], E[m]
    p = np.polyfit(x, y, 4)
    roots = [z.real for z in np.roots(np.polyder(p)) if abs(z.imag) < 1e-9 and x.min() <= z.real <= x.max()]
    if not roots:
        return np.nan, np.nan
    x_e = min(roots, key=lambda z: np.polyval(p, z))
    return float(r[i0] + x_e), float(np.polyval(np.polyder(p, 2), x_e))


out = Path(sys.argv[1]); models = sys.argv[2:] or MODELS
scans = json.load(open(out / "scans.json"))["scans"]
mols = {s["molecule"]: ase.io.read(out / f"{s['molecule']}.xyz") for s in scans}
rows = []
for model in models:
    E_of = {(x["molecule"], x["pair"]): (np.array(x["r"]), np.array(x["E"])) for x in json.load(open(out / f"{model}.json"))}
    F_of = np.load(out / f"{model}_forces.npz")
    for s in scans:
        key = (s["molecule"], s["pair"]); r, E = E_of[key]; F = F_of[f"{key[0]}|{key[1]}"].astype(float)
        a = mols[s["molecule"]]
        u = a.positions[s["mover"]] - a.positions[s["fixed"]]; u /= np.linalg.norm(u)
        g_model = -(F[:, s["moving"], :] @ u).sum(axis=1)       # dE/dL implied by the forces
        g_num = np.gradient(E, r)                                # dE/dL from the energies
        w5 = np.union1d(window(E, "compress", 5.0), window(E, "stretch", 5.0))
        w5 = w5[(w5 > 0) & (w5 < len(E) - 1)]                    # drop the one-sided edges
        cd, cb = drops(E, "compress"); sd, sb = drops(E, "stretch")
        r_e, k = bond_fit(r, E)
        r_eF, kF = bond_fit_force(r, g_model, int(np.argmin(E)))
        mu = atomic_masses[a.numbers[s["fixed"]]] * atomic_masses[a.numbers[s["mover"]]] / (
            atomic_masses[a.numbers[s["fixed"]]] + atomic_masses[a.numbers[s["mover"]]])
        omega = np.sqrt(max(k, 0) * EV_A2_TO_N_M / (mu * AMU)) / (2 * np.pi * C_CM) if np.isfinite(k) else np.nan
        omegaF = np.sqrt(max(kF, 0) * EV_A2_TO_N_M / (mu * AMU)) / (2 * np.pi * C_CM) if np.isfinite(kF) else np.nan
        rows.append(dict(
            model=model, molecule=s["molecule"], pair=s["pair"],
            rough_c1=rough(E[window(E, "compress", 1.0)]), rough_c5=rough(E[window(E, "compress", 5.0)]),
            rough_s1=rough(E[window(E, "stretch", 1.0)]), rough_s5=rough(E[window(E, "stretch", 5.0)]),
            rough_c_full=rough(E[: int(np.argmin(E)) + 1]), rough_s_full=rough(E[int(np.argmin(E)):]),
            force_rough5=rough(g_model[w5]) / max(np.sqrt(np.mean(g_model[w5] ** 2)), 1e-9),
            consistency5=np.sqrt(np.mean((g_model[w5] - g_num[w5]) ** 2)) / max(np.sqrt(np.mean(g_num[w5] ** 2)), 1e-9),
            net_force_med=float(np.median(np.linalg.norm(F.sum(axis=1), axis=1)[w5])),
            net_force_max=float(np.linalg.norm(F.sum(axis=1), axis=1).max()),
            compress_drop=cd, compress_barrier=cb, stretch_drop=sd, stretch_barrier=sb,
            wall_eV=float(E[0] - E.min()), D_scan_eV=float(E[-1] - E.min()),
            r_e=r_e, r_e_over_rcov=r_e / s["rcov_sum"] if np.isfinite(r_e) else np.nan,
            k_mdyn_A=k * 0.160218 if np.isfinite(k) else np.nan, omega_cm=omega,
            kF_mdyn_A=kF * 0.160218 if np.isfinite(kF) else np.nan, omegaF_cm=omegaF, r_eF=r_eF,
            collapsed=bool(r_e / s["rcov_sum"] < 0.75) if np.isfinite(r_e) else True,
            fmax_start=float(np.linalg.norm(F[int(np.argmin(np.abs(r - s["d0"])))], axis=1).max()),
        ))

json.dump(rows, open(out / "metrics_v2.json", "w"), indent=1, default=float)
med = lambda m, key: np.nanmedian([x[key] for x in rows if x["model"] == m])
mx = lambda m, key: np.nanmax([x[key] for x in rows if x["model"] == m])

print("Energy roughness (eV) within windows of the model's own minimum, medians over 25 scans")
print(f"{'model':15s}{'cmp<=1':>8s}{'cmp<=5':>8s}{'cmp all':>8s}{'str<=1':>8s}{'str<=5':>8s}{'str all':>8s}")
for m in models:
    print(f"{m:15s}" + "".join(f"{med(m, k):8.4f}" for k in ("rough_c1", "rough_c5", "rough_c_full", "rough_s1", "rough_s5", "rough_s_full")))

print("\nForce-based (within 5 eV), medians | worst scan:   roughness of dE/dr relative to its RMS; "
      "energy-force consistency error; net force on the molecule (eV/A)")
print(f"{'model':15s}{'F-rough':>10s}{'worst':>8s}{'E-F err':>10s}{'worst':>8s}{'|sumF| med':>12s}{'max':>8s}")
for m in models:
    print(f"{m:15s}{med(m, 'force_rough5'):10.4f}{mx(m, 'force_rough5'):8.3f}{med(m, 'consistency5'):10.4f}{mx(m, 'consistency5'):8.3f}"
          f"{med(m, 'net_force_med'):12.4f}{mx(m, 'net_force_max'):8.3f}")

print("\nHoles: scans with an energy drop > 0.1 eV while squeezing (compress) or stretching; (drop eV @ barrier eV)")
for m in models:
    hits = [f"{x['molecule']}|{x['pair']} cmp {x['compress_drop']:.2f}@{x['compress_barrier']:.1f}" for x in rows if x["model"] == m and x["compress_drop"] > 0.1]
    hits += [f"{x['molecule']}|{x['pair']} str {x['stretch_drop']:.2f}@{x['stretch_barrier']:.1f}" for x in rows if x["model"] == m and x["stretch_drop"] > 0.1]
    print(f"  {m}: {hits if hits else 'none'}")

print("\nWall height at 0.5x r_cov and apparent dissociation energy at 2x (eV), medians | min wall")
for m in models:
    print(f"  {m:15s} wall {med(m, 'wall_eV'):7.1f} (min {np.nanmin([x['wall_eV'] for x in rows if x['model'] == m]):7.1f})   D_scan {med(m, 'D_scan_eV'):5.2f}")

print("\nBond force constants and local-mode frequencies at the minimum, FROM THE FORCES (k in mdyn/A, omega in cm^-1)")
print(f"{'scan':34s}" + "".join(f"{m[:13]:>17s}" for m in models) + "   reference range")
for s in scans:
    pair = s["pair"]
    label = "C=O" if (pair == "C-O" and s["molecule"] == "Ac-Ala3-NHMe") else pair
    if label not in GROUP:
        continue
    cells = []
    for m in models:
        x = next(x for x in rows if x["model"] == m and x["molecule"] == s["molecule"] and x["pair"] == pair)
        cells.append(f"{x['kF_mdyn_A']:5.2f} /{x['omegaF_cm']:6.0f}")
    print(f"{s['molecule'] + '|' + label:34s}" + "".join(f"{c:>17s}" for c in cells) + f"   {GROUP[label][0]}-{GROUP[label][1]}")

print("\nSame from the energies (noisy in float32), for comparison:")
for sc in scans:
    pair = sc["pair"]; label = "C=O" if (pair == "C-O" and sc["molecule"] == "Ac-Ala3-NHMe") else pair
    if label not in GROUP:
        continue
    cells = [f"{x['k_mdyn_A']:5.2f} /{x['omega_cm']:6.0f}" for m in models
             for x in rows if x["model"] == m and x["molecule"] == sc["molecule"] and x["pair"] == pair]
    print(f"{sc['molecule'] + '|' + label:34s}" + "".join(f"{c:>17s}" for c in cells))
print("\nCollapsed scans (minimum below 0.75 x covalent-radii sum):",
      {m: [f"{x['molecule']}|{x['pair']}" for x in rows if x["model"] == m and x["collapsed"]] for m in models})
print("Equilibrium bond length / covalent-radii sum (from forces), median per model:",
      {m: round(float(np.nanmedian([x["r_eF"] / next(t["rcov_sum"] for t in scans if (t["molecule"], t["pair"]) == (x["molecule"], x["pair"])) for x in rows if x["model"] == m])), 3) for m in models})

print("\nMACE-OMol forces on the nanotube at the start geometry (from the C-H scan point nearest d0):")
F = np.load(out / "mace_omol_forces.npz")["double-walled_nanotube|C-H"].astype(float)
s = next(s for s in scans if s["molecule"] == "double-walled_nanotube")
k = int(np.argmin(np.abs(np.array(s["r"]) - s["d0"]))); fn = np.linalg.norm(F[k], axis=1)
a = mols["double-walled_nanotube"]; sym = np.array(a.get_chemical_symbols())
for thr in (1, 10, 100, 1000):
    sel = fn > thr
    print(f"  |F| > {thr:5d} eV/A: {sel.sum():3d} atoms  ({dict(zip(*np.unique(sym[sel], return_counts=True)))})")
print(f"  sum of forces |sum F| = {np.linalg.norm(F[k].sum(axis=0)):.1f} eV/A")
pos = a.positions - a.positions.mean(axis=0)
axis = np.linalg.svd(pos, full_matrices=False)[2][0]
radial = np.linalg.norm(pos - np.outer(pos @ axis, axis), axis=1)
big = fn > 100
print(f"  tube radii: atoms with |F|>100 eV/A have radius {np.median(radial[big]):.1f} A (range {radial[big].min():.1f}-{radial[big].max():.1f}); "
      f"the others {np.median(radial[~big]):.1f} A (range {radial[~big].min():.1f}-{radial[~big].max():.1f})")

print("\nThermally reachable energy above the minimum, kT ln(N_eff), eV:")
print(f"{'T (K)':>8s}" + "".join(f"{f'N_eff={n:.0e}':>14s}" for n in (1e4, 1e5, 1e6)))
for T in (300, 1000, 2000, 3000, 5000):
    print(f"{T:8d}" + "".join(f"{KB * T * np.log(n):14.2f}" for n in (1e4, 1e5, 1e6)))
