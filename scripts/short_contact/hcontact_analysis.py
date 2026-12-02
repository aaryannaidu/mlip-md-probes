"""Analysis of the short-contact scans (hcontact_scan.py outputs in results/short_contact/).

Per (model, scan), walking inward from the unperturbed distance d0 toward 0.05 A:
  wall      the highest energy met on the way in (eV above the unperturbed molecule) and where it sits
  defect    the largest energy drop after a running maximum (depth) and the barrier before it; reachable at T
            if depth > 0.1 eV and barrier < kT ln 1e5 (2.0 / 3.0 / 5.0 eV at 2,000 / 3,000 / 5,000 K)
  reach     the closest approach before the running maximum exceeds kT ln 1e5
  force     the largest force on any atom inside the region reachable at 5,000 K, and anywhere on the scan
  pull      the most attractive force on the moving atom at d < 0.9 d0 (negative = pulled in), i.e. a wall that
            sucks the atoms together
Compared with the stability MD: MACE-OFF23-L's blown molecules at 3,000 and 5,000 K (results/stability_md/md/).
Writes results/short_contact/hcontact_summary.md and the figures hcontact_*.png there.

Usage: uv run --with numpy --with scipy --with matplotlib python scripts/short_contact/hcontact_analysis.py
catastrophe.json (first catastrophic point per scan) is written by catastrophe_table():
  uv run --with numpy --with scipy --with matplotlib python -c "import sys; sys.path.insert(0, 'scripts/short_contact'); import hcontact_analysis as h; h.catastrophe_table()"
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "stability_md"
H = ROOT / "results" / "short_contact"
FIG = H
MODELS = ["uma_s", "esen_sm_cons", "orbmol_v2", "mace_omol", "mace_polar", "mace_off_l", "mace_off_l_f64"]
SHORT = {"uma_s": "UMA-S", "esen_sm_cons": "eSEN", "orbmol_v2": "OrbMol", "mace_omol": "MACE-OMol", "mace_polar": "MACE-POLAR",
         "mace_off_l": "MACE-OFF23-L", "mace_off_l_f64": "MACE-OFF23-L (float64)"}
COLOR = {"uma_s": "#2a78d6", "esen_sm_cons": "#eb6834", "orbmol_v2": "#1baf7a", "mace_omol": "#eda100", "mace_polar": "#e87ba4",
         "mace_off_l": "#008300", "mace_off_l_f64": "#008300"}
KB = 8.617333e-5
WIN = {T: KB * T * np.log(1e5) for T in (2000, 3000, 5000)}


def load(m):
    d = np.load(H / f"{m}.npz", allow_pickle=True)
    return {k: d[k].item() for k in d.files}


def metrics(s, r):
    d = np.array(s["d"]); E = r["E"] - r["E_ref"]; u = r["u"]
    g = r["F_mover"] @ u                              # > 0: pushed outward (repulsive)
    i0 = int(np.argmin(np.abs(d - s["d0"])))
    path = np.arange(i0, -1, -1)                      # inward
    Ep = E[path] - E[i0]
    run = np.maximum.accumulate(Ep)
    drop = run - Ep
    k = int(np.argmax(drop))
    depth, barrier = float(drop[k]), float(run[k])
    out = dict(wall=float(run[-1]), wall_d=float(d[path][int(np.argmax(Ep))]), depth=depth, barrier=barrier,
               E_min_inner=float(Ep.min()), finite=bool(np.all(np.isfinite(E))))
    for T, w in WIN.items():
        ok = run <= w
        out[f"reach_{T}"] = float(d[path][ok].min())
        out[f"defect_{T}"] = bool(depth > 0.1 and barrier < w)
    ok5 = run <= WIN[5000]
    out["Fmax_reach5000"] = float(np.nanmax(r["Fmax"][path][ok5]))
    out["Fmax_all"] = float(np.nanmax(r["Fmax"]))
    inner = d[path] < 0.9 * s["d0"]
    out["pull"] = float(np.nanmin(g[path][inner])) if inner.any() else float("nan")
    out["pull_d"] = float(d[path][inner][int(np.nanargmin(g[path][inner]))]) if inner.any() else float("nan")
    return out


def main():
    scans = json.load(open(H / "scans.json"))["scans"]
    models = [m for m in MODELS if (H / f"{m}.npz").exists()]
    M = {m: [metrics(s, r) for s, r in zip(scans, [load(m)[str(i)] for i in range(len(scans))])] for m in models}
    kinds = ["XH", "HH", "HX", "XX"]
    L = ["# Short-contact scans of the 39 stability-test molecules", "",
         f"{len(scans)} scans: " + ", ".join(f"{k} {sum(s['kind'] == k for s in scans)}" for k in kinds) + ". Energies relative to the unperturbed molecule.", ""]
    A = L.append
    A("## Walls and reachable defects per model (medians over scans; counts out of the scans of that kind)\n")
    A("| model | kind | wall height, median (eV) | wall at (Å) | scans with a drop > 0.1 eV anywhere | reachable defect at 2,000 / 3,000 / 5,000 K | closest approach at 5,000 K, median (Å) | most attractive force at short range, min (eV/Å) | largest force inside the 5,000 K region (eV/Å) | largest force anywhere (eV/Å) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        for kd in kinds:
            idx = [i for i, s in enumerate(scans) if s["kind"] == kd]
            x = [M[m][i] for i in idx]
            if not x:
                continue
            g = lambda q: np.array([v[q] for v in x])
            A(f"| {SHORT[m]} | {kd} | {np.median(g('wall')):.1f} | {np.median(g('wall_d')):.2f} | {int(np.sum(g('depth') > 0.1))} | "
              f"{int(np.sum(g('defect_2000')))} / {int(np.sum(g('defect_3000')))} / {int(np.sum(g('defect_5000')))} of {len(x)} | "
              f"{np.median(g('reach_5000')):.2f} | {np.nanmin(g('pull')):.0f} | {np.nanmax(g('Fmax_reach5000')):.0f} | {np.nanmax(g('Fmax_all')):.3g} |")
    # comparison with the MD blow-ups
    sel = json.load(open(R / "md_set/selection.json"))
    md = R / "md"
    A("\n## Against the stability MD\n")
    for m in [x for x in models if (md / x.replace("_f64", "") / "T5000.npz").exists()]:
        for T in (3000, 5000):
            if not (md / m.replace("_f64", "") / f"T{T}.npz").exists():
                continue
            d = np.load(md / m.replace("_f64", "") / f"T{T}.npz")
            names = [str(x) for x in d["system_names"]]
            blown = {}
            for n, gs in zip(names, d["guard_step"]):
                blown[n] = blown.get(n, 0) + int(gs >= 0)
            mols = sorted(blown)
            flag = {n: any(M[m][i][f"defect_{T}"] for i, s in enumerate(scans) if s["molecule"] == n) for n in mols}
            y = np.array([blown[n] > 0 for n in mols]); f = np.array([flag[n] for n in mols])
            tp, fp, fn = int(np.sum(f & y)), int(np.sum(f & ~y)), int(np.sum(~f & y))
            A(f"- {SHORT[m]} at {T:,} K: {int(y.sum())} of {len(mols)} molecules blew up; {int(f.sum())} have a short-contact defect reachable at {T:,} K. "
              f"Flagged and blown {tp}, flagged not blown {fp}, blown not flagged {fn}" + (f"; precision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}" if y.any() else "") + ".")
            if T == 3000 and y.any():
                for n in [n for n in mols if blown[n]]:
                    A(f"  - blown at 3,000 K: {n}; its scans: " + "; ".join(f"{s['kind']} {s['pair']} wall {M[m][i]['wall']:.1f} eV, drop {M[m][i]['depth']:.2f} behind {M[m][i]['barrier']:.2f}"
                                                                         for i, s in enumerate(scans) if s["molecule"] == n))
    text = "\n".join(L)
    (H / "hcontact_summary.md").write_text(text)
    print(text)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#898781", "ytick.color": "#898781",
                         "axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb", "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    # one blown molecule's four scan kinds, all models
    blown_any = [n for n in sorted({s["molecule"] for s in scans})]
    target = max(blown_any, key=lambda n: sum(1 for s in scans if s["molecule"] == n))
    S = [(i, s) for i, s in enumerate(scans) if s["molecule"] == target]
    fig, axes = plt.subplots(2, len(S), figsize=(4.2 * len(S), 6.4), squeeze=False)
    for j, (i, s) in enumerate(S):
        for m in models:
            r = load(m)[str(i)]; d = np.array(s["d"]); E = r["E"] - r["E_ref"]; g = r["F_mover"] @ r["u"]
            st = dict(color=COLOR[m], lw=1.6 if m != "mace_off_l_f64" else 1.0, ls="-" if m != "mace_off_l_f64" else "--", label=SHORT[m])
            axes[0, j].plot(d, E, **st); axes[1, j].plot(d, g, **st)
        for T, w in WIN.items():
            axes[0, j].axhline(w, color="#898781", lw=0.7, ls=":")
        axes[0, j].set_yscale("symlog", linthresh=1.0); axes[1, j].set_yscale("symlog", linthresh=10.0)
        axes[0, j].set_title(f"{s['kind']} {s['pair']}: energy (eV, symlog)", fontsize=9, loc="left")
        axes[1, j].set_title("force on the moving atom along the approach (eV/Å; > 0 repulsive)", fontsize=8, loc="left")
        axes[1, j].set_xlabel("distance (Å)")
        axes[1, j].axhline(0, color="#c3c2b7", lw=0.8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Short contacts in {target}: dotted lines = kT ln 1e5 at 2,000 / 3,000 / 5,000 K", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "hcontact_example.png", dpi=130)
    plt.close(fig)
    # wall heights per model and kind
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, kd in enumerate(kinds):
        idx = [i for i, s in enumerate(scans) if s["kind"] == kd]
        for j, m in enumerate(models):
            w = np.array([M[m][i]["wall"] for i in idx])
            x = k + (j - (len(models) - 1) / 2) * 0.11 + np.random.default_rng(j).uniform(-0.03, 0.03, len(w))
            ax.scatter(x, np.clip(w, 1e-2, None), s=10, color=COLOR[m], alpha=0.75, label=SHORT[m] if k == 0 else None,
                       marker="o" if m != "mace_off_l_f64" else "x")
    for T, w in WIN.items():
        ax.axhline(w, color="#898781", lw=0.7, ls=":"); ax.text(len(kinds) - 0.45, w * 1.08, f"{T:,} K", color="#898781", fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(range(len(kinds))); ax.set_xticklabels(["X–H bond", "H···H", "H···X", "X···X"])
    ax.set_ylabel("highest energy on the way in (eV)"); ax.legend(fontsize=7, ncol=4)
    ax.set_title("How high is the wall against short contacts? One point per scan", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "hcontact_walls.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()


def catastrophe_figure():
    """Energy barrier in front of the first catastrophic point (force > 1,000 eV/A on any atom, the moving atom pulled
    in by > 50 eV/A, or a non-finite energy), per model and probe kind (post hoc criterion)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scans = json.load(open(H / "scans.json"))["scans"]
    models = [m for m in MODELS if m != "mace_off_l_f64" and (H / f"{m}.npz").exists()]
    kinds = ["XH", "HH", "HX", "XX"]; labels = ["X–H bond", "H···H", "H···X", "X···X"]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for j, m in enumerate(models):
        r = load(m)
        for k, kd in enumerate(kinds):
            vals = []
            for i, s in enumerate(scans):
                if s["kind"] != kd:
                    continue
                x = r[str(i)]; d = np.array(s["d"]); E = x["E"] - x["E_ref"]; g = x["F_mover"] @ x["u"]; Fm = x["Fmax"]
                i0 = int(np.argmin(np.abs(d - s["d0"]))); p = np.arange(i0, -1, -1)
                bad = (~np.isfinite(E[p])) | (~np.isfinite(Fm[p])) | (Fm[p] > 1000) | (g[p] < -50)
                if bad.any():
                    q = int(np.argmax(bad)); seg = E[p][:q + 1]
                    vals.append(float(np.max(seg[np.isfinite(seg)]) - E[i0]) if q > 0 else 0.0)
            xs = k + (j - (len(models) - 1) / 2) * 0.13 + np.random.default_rng(j * 10 + k).uniform(-0.035, 0.035, len(vals))
            ax.scatter(xs, np.clip(vals, 0.5, None), s=11, color=COLOR[m], alpha=0.8, label=SHORT[m] if k == 0 else None)
    for T, w in WIN.items():
        ax.axhline(w, color="#898781", lw=0.8, ls=":")
        ax.text(3.62, w, f"reach at {T:,} K", color="#52514e", fontsize=7.5, va="center")
    ax.set_yscale("log"); ax.set_ylim(0.5, 400); ax.set_xlim(-0.5, 4.1)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylabel("energy barrier before the catastrophe (eV)")
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")
    ax.set_title("What protects each model from its short-range catastrophe? One point per probe with a catastrophe", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "hcontact_catastrophe_barriers.png", dpi=130); plt.close(fig)


def catastrophe_table(write=True):
    """(distance, barrier) of the first catastrophic point walking inwards, for every model and scan that has one, with the
    criterion of catastrophe_figure(); the barrier B* includes the breakdown point itself. Writes
    results/short_contact/catastrophe.json (read by paper/make_figures.py)."""
    scans = json.load(open(H / "scans.json"))["scans"]
    out = {}
    for m in [m for m in MODELS if m != "mace_off_l_f64" and (H / f"{m}.npz").exists()]:
        r = load(m)
        for i, s in enumerate(scans):
            x = r[str(i)]; d = np.array(s["d"]); E = x["E"] - x["E_ref"]; g = x["F_mover"] @ x["u"]; Fm = x["Fmax"]
            i0 = int(np.argmin(np.abs(d - s["d0"]))); p = np.arange(i0, -1, -1)
            bad = (~np.isfinite(E[p])) | (~np.isfinite(Fm[p])) | (Fm[p] > 1000) | (g[p] < -50)
            if bad.any():
                q = int(np.argmax(bad)); seg = E[p][:q + 1]
                out[f"{m}|{i}"] = [float(d[p][q]), float(np.max(seg[np.isfinite(seg)]) - E[i0]) if q > 0 else 0.0]
    if write:
        json.dump(out, open(H / "catastrophe.json", "w"))
    return out


catastrophe_figure()
catastrophe_table()
