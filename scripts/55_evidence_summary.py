"""Stage 2c: table and figure for one row's evidence network.

Usage: python -I scripts/55_evidence_summary.py <data,comma>
Reads results/stage2/evidence/<data>/ (reference.json, result.json, fresh_sims.npz, nets/*.json, and if there
savage_dickey.json, edges.json, calibration_check.json, follow_up.json);
writes results/stage2/evidence_<data>.md and evidence_<data>.png.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paths  # noqa: E402
from desi_lik import evidence as ev  # noqa: E402
from desi_lik.simulator import LN_CUT  # noqa: E402

NAMES = {"bao": "DESI", "cmbprior": "CMB prior", "pantheonplus": "Pantheon+", "union3": "Union3", "desy5": "DES-SN5YR",
         "dovekie": "DES-Dovekie"}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"   # dataviz reference palette


def mark(ok):
    return "pass" if ok else "**MISS**"


def figure(ref, res, fresh, title, path):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.linewidth": 1})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax in (a, b):
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ex, nt, lab = np.array(ref["lnb_nautilus"], dtype=float), np.array(res["test_sets"]["lnb_net"]), np.array(ref["label"])
    use = np.abs(ex) <= 5
    lim = (-5.4, 5.4)
    a.plot(lim, lim, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
    a.annotate("network = exact", (1.6, 1.6), (12, -12), textcoords="offset points", color=MUTED, fontsize=9)
    for k, color, name in ((0, BLUE, "simulated in ΛCDM"), (1, ORANGE, "simulated in w0waCDM")):
        m = use & (lab == k)
        a.scatter(ex[m], nt[m], s=46, color=color, edgecolor="white", lw=1.1, label=f"{name} ({m.sum()})", zorder=3)
    r = res["real"]
    x0, y0 = r["stage1"] - LN_CUT, r["lnb_simulation_prior"]
    a.scatter([x0], [y0], s=110, marker="D", color=INK, edgecolor="white", lw=1.3, label="real data", zorder=4)
    a.set(xlim=lim, ylim=lim, aspect="equal", xlabel="exact ln B (nested sampling), simulation prior",
          ylabel="ln B from the networks, simulation prior")
    a.set_title(f"{title}: simulated test sets", loc="left", fontsize=11)
    a.legend(loc="upper left", frameon=False, fontsize=9)

    x, d = fresh["prior_exact"], fresh["prior_net"] - fresh["prior_exact"]
    edges = np.arange(-5, 5.01, 0.5)
    rows = [(0.5 * (lo + hi), *np.percentile(d[(x >= lo) & (x < hi)], [16, 50, 84])) for lo, hi in zip(edges[:-1], edges[1:])
            if ((x >= lo) & (x < hi)).sum() >= 20]
    c, lo, mid, hi = np.array(rows).T
    b.axhline(0, color=MUTED, lw=1)
    for s in (-0.3, 0.3):
        b.axhline(s, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    b.annotate("±0.3, the threshold on the RMS", (4.95, 0.3), (0, 5), textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    b.fill_between(c, lo, hi, color=BLUE, alpha=0.15, lw=0)
    b.plot(c, mid, color=BLUE, lw=2, solid_capstyle="round")
    b.annotate("median and 68% range", (c[len(c) // 2], hi[len(c) // 2]), (0, 10), textcoords="offset points", ha="center", color=INK, fontsize=9)
    b.set(xlim=(-5, 5), ylim=(-0.8, 0.8), xlabel="exact ln B (direct integration)", ylabel="network minus exact")
    b.set_title(f"{res['fresh']['n']:,} fresh simulations with |ln B| ≤ 5", loc="left", fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    data = sys.argv[1].split(",")
    tag = "_".join(data)
    folder = ev.OUT / tag
    ref, res = (json.loads((folder / f).read_text()) for f in ("reference.json", "result.json"))
    sd = json.loads((folder / "savage_dickey.json").read_text()) if (folder / "savage_dickey.json").exists() else None
    ed = json.loads((folder / "edges.json").read_text(encoding="utf-8")) if (folder / "edges.json").exists() else None
    fu = json.loads((folder / "follow_up.json").read_text()) if (folder / "follow_up.json").exists() else None
    nets = [json.loads(f.read_text()) for f in sorted((folder / "nets").glob("*.json"))]
    title = " + ".join(NAMES[d] for d in data)
    t, r, c, f, ag = res["test_sets"], res["real"], res["calibration"], res["fresh"], ref["agreement"]
    checks = [
        (f"Test sets, abs(ln B) ≤ 5 ({t['n']} of {len(ref['label'])}): RMS of network − nested sampling", f"{t['rms']:.3f}", "≤ 0.3", t["pass_rms"]),
        ("Test sets: slope of network against nested sampling", f"{t['slope']:.3f}", "0.9 to 1.1", t["pass_slope"]),
        ("Real data: network − stage 1 nested sampling", f"{r['diff']:+.3f}", f"within {r['limit']:.2f}", r["pass"]),
        ("Calibration: largest gap between predicted probability and fraction", f"{c['max_dev']:.3f}", "≤ 0.05", c["pass"]),
        (f"The two exact methods on {ref.get('n_sampled', len(ref['label']))} test sets: largest difference", f"{ag['max_abs_all']:.3f}", "≤ 0.05", ag["pass"]),
    ]
    miss = sum(not x[-1] for x in checks)
    L = [f"# Stage 2c, evidence network: {title}", "",
         "ln B is w0waCDM against ΛCDM: positive favours evolving dark energy. The network is a classifier trained only on labelled simulations; its output estimates ln B. Thresholds: README.md, Agreement limits. Built by `scripts/55_evidence_summary.py`.", "",
         f"{miss} of {len(checks)} checks miss.", "", "## Checks", "", "| Check | Result | Threshold | |", "|---|---|---|---|"]
    L += [f"| {n} | {v} | {th} | {mark(ok)} |" for n, v, th, ok in checks]
    if (folder / "calibration_check.json").exists():
        cc = json.loads((folder / "calibration_check.json").read_text())
        w = max(cc["same_simulations"], key=lambda b: abs(b["fraction"] - b["network"]))
        L += ["", f"The calibration gap is counting noise (`scripts/58_evidence_calibration_check.py`): in that bin, {w['n']} simulations with probability "
              f"{w['bin'] / 10:.1f}–{(w['bin'] + 1) / 10:.1f}, the networks' gap is {w['fraction'] - w['network']:+.3f} and that of the exact ln B "
              f"{w['fraction'] - w['exact']:+.3f}, with a counting error of {w['counting_error']:.3f}. On {cc['independent']['n']:,} independent simulations the "
              f"networks' largest gap is {cc['independent']['max_dev']:.3f}. The miss stands as recorded."]
    L += ["", "## Real data", "", "All with the stage 1 prior (the networks' own values lowered by 0.255).", "", "| Method | ln B |", "|---|---|",
          f"| Networks, mean of {len(r['each_stage1_prior'])} | {r['lnb_stage1_prior']:+.3f} |",
          f"| Each network | {', '.join(f'{v:+.3f}' for v in r['each_stage1_prior'])} |",
          f"| Nested sampling, stage 1 (mean ± spread of 3 runs) | {r['stage1']:+.3f} ± {r['stage1_sd']:.3f} |",
          f"| Direct integration | {r['grid_stage1_prior']:+.3f} |"]
    if "nested_stage1_prior" in ref["real"]:
        v = ref["real"]["nested_stage1_prior"]
        L.append(f"| Nested sampling over the simulation prior: torch theory (2 runs), simulator's own likelihood | {v['torch']:+.3f}, {v['simulator']:+.3f} |")
    if sd:
        L += [f"| 2b posterior networks, {k} input (Savage–Dickey) | {sd[k]['real_stage1_prior']:+.3f} |" for k in ("full", "score") if k in sd]
    L += ["", "## Simulated test sets", "", "| Estimate | RMS | slope | mean difference | largest difference |", "|---|---|---|---|---|",
          f"| Networks, mean of {len(t['each'])} | {t['rms']:.3f} | {t['slope']:.3f} | {t['mean_diff']:+.3f} | {t['max_abs_diff']:.3f} |"]
    L += [f"| Network {i + 1} alone | {e['rms']:.3f} | {e['slope']:.3f} | {e['mean_diff']:+.3f} | {e['max_abs_diff']:.3f} |" for i, e in enumerate(t["each"])]
    if sd:
        L += [f"| 2b posterior networks, {k} input (Savage–Dickey) | {sd[k]['rms']:.3f} | {sd[k]['slope']:.3f} | {sd[k]['mean_diff']:+.3f} | {sd[k]['max_abs_diff']:.3f} |"
              for k in ("full", "score") if k in sd]
    fresh = np.load(folder / "fresh_sims.npz")
    loss = [np.logaddexp(0, np.where(fresh["prior_label"] == 1, -b, b)) for b in (fresh["prior_net"], fresh["prior_exact"])]
    dl = loss[0] - loss[1]
    L += ["", f"## Where the error sits ({len(dl):,} fresh simulations from the prior, exact values by direct integration)", "",
          f"On the {f['n']:,} with abs(ln B) ≤ 5: RMS {f['rms']:.3f}, slope {f['slope']:.3f}. On all {len(dl):,}, the networks' cross-entropy minus that of the exact ln B, the lowest possible on average, is {dl.mean():+.1e} ± {dl.std() / np.sqrt(len(dl)):.0e}.", "",
          *([f"Near an edge of the shared prior ({ed.get('near_an_edge', 'h·r_d within 2 Mpc of 80 or 120, Ωm within 0.02 of 0.1 or 0.6')}) the RMS is {ed['edge']['rms']:.3f} and the largest difference {ed['edge']['max']:.2f} "
             f"({ed['edge']['n']:,} simulations); elsewhere {ed['elsewhere']['rms']:.3f} and {ed['elsewhere']['max']:.2f} ({ed['elsewhere']['n']:,}).", ""] if ed else []),
          *([f"Nested sampling confirms the exact value within {fu['nested_minus_integral_max']:.3f} on the {len(fu['worst'])} simulations with abs(ln B) ≤ 8 where the networks are furthest off (by up to {fu['largest_error']:.1f}), "
             f"so these errors are the networks' own. {fu['near_an_edge']} of the {len(fu['worst'])} lie near an edge (`scripts/63_evidence_cmb_checks.py`).", ""] if fu else []),
          "| exact ln B | simulations | mean difference | RMS |", "|---|---|---|---|"]
    L += [f"| {b['lo']:+d} to {b['lo'] + 1:+d} | {b['n']} | {b['mean_diff']:+.3f} | {b['rms']:.3f} |" for b in f["bins"]]
    L += ["", "Simulations at the two best fits to the real data:", "", "| Simulated at | inside abs(ln B) ≤ 5 | median ln B (95% range) | RMS | slope | mean difference |", "|---|---|---|---|---|---|"]
    for m, name in (("lcdm", "ΛCDM best fit"), ("w0wa", "w0waCDM best fit")):
        b = res["at_best_fit"][m]
        q = b["exact_quantiles"]
        L.append(f"| {name} | {b['n']} | {q[2]:+.2f} ({q[0]:+.2f} to {q[4]:+.2f}) | {b['rms']:.3f} | {b['slope']:.3f} | {b['mean_diff']:+.3f} |")
    chosen = "The setting was chosen on the validation cross-entropy alone (seed 0); seeds 1–4 are the final networks."
    if "cmbprior" in data:
        chosen = (f"The form of the input was chosen on the validation cross-entropy alone, with one network each at a fifth of the length (seed 0). \"linear\": the {res['inputs']} numbers as in the other rows; "
                  f"\"relative\": the same, after taking away from the BAO numbers what ΛCDM predicts from the three CMB numbers. Setting A uses \"{res['setting']['form']}\"; seeds 1–4 are the final networks.")
        if fu:
            a, b = fu["linear_minus_relative"], fu["relative_minus_final"]
            chosen += (f" The choice mattered little: on the same validation simulations \"linear\" is worse by {1e4 * a['mean']:.1f} ± {1e4 * a['error']:.1f} (in units of 1e-4), "
                       f"while the full training and the mean of four networks gained {1e4 * b['mean']:.1f} ± {1e4 * b['error']:.1f}.")
    L += ["", "## Settings tried and networks trained", "", chosen, "",
          "| Setting | seed | width × depth | batch | learning rate | steps | validation cross-entropy | minutes |", "|---|---|---|---|---|---|---|---|"]
    for n in nets:
        s = n["setting"]
        L.append(f"| {n['name']} | {n['seed']} | {s['width']} × {s['depth']} | {s['batch']} | {s['lr']:g} | {s['steps']:,}{f" (stopped at {n['stopped_at_step']:,})" if 'stopped_at_step' in n else ''} | {n['val']:.6f} | {n['seconds'] / 60:.0f} |")
    L += ["", "## Figure", "", "Both axes use the simulation prior, where the real data sit 0.255 higher than in the table above.", "",
          f"![Network against exact ln B](evidence_{tag}.png)", ""]
    out = (paths.TMP / "evidence_smoke" if ev.SMOKE else paths.RESULTS / "stage2") / f"evidence_{tag}.md"
    out.write_bytes("\n".join(L).encode("utf-8"))
    figure(ref, res, fresh, title, out.with_suffix(".png"))
    print(f"{out.name}: {miss} of {len(checks)} checks miss")


if __name__ == "__main__":
    main()
