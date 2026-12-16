"""Stage 2c: every row's evidence network at a glance.

Usage: python -I scripts/57_evidence_overview.py
Reads results/stage2/evidence/<data>/{result,reference,savage_dickey}.json and results/stage1/row_<data>.json (for the
published ln B of Ong et al.); writes results/stage2/evidence_overview.md and .png.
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

ROWS = {"bao": "DESI", "bao_cmbprior": "DESI + CMB prior", "bao_pantheonplus": "DESI + Pantheon+", "bao_union3": "DESI + Union3", "bao_desy5": "DESI + DES-SN5YR",
        "bao_dovekie": "DESI + DES-Dovekie"}
INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"   # dataviz reference palette


def load(tag):
    f = paths.RESULTS / "stage2" / "evidence" / tag
    if not (f / "result.json").exists():
        return None
    r = {k: json.loads((f / f"{k}.json").read_text()) for k in ("result", "reference")}
    for key, name in (("sd", "savage_dickey"), ("edges", "edges"), ("cc", "calibration_check")):
        r[key] = json.loads((f / f"{name}.json").read_text(encoding="utf-8")) if (f / f"{name}.json").exists() else {}
    r["ong"] = next(iter(json.loads((paths.RESULTS / "stage1" / f"row_{tag}.json").read_text()).get("check_lnB", {}).values()), {}).get("ong")
    return r


def figure(rows, path):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.linewidth": 1})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 0.75 * len(rows) + 2.2), layout="constrained", sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax in (a, b):
        ax.grid(True, axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    a.axvline(0, color=MUTED, lw=1)
    series = {"networks": (BLUE, "o", 0.0), "exact (direct integration)": (INK, "|", 0.0), "nested sampling, stage 1": (ORANGE, "o", -0.22),
              "Ong et al. (published)": (AQUA, "o", -0.40)}
    for y, r in zip(ys, rows.values()):
        x = r["result"]["real"]
        a.scatter([x["lnb_stage1_prior"]], [y], s=70, color=BLUE, edgecolor="white", lw=1, zorder=4)
        a.plot([x["grid_stage1_prior"]] * 2, [y - 0.14, y + 0.14], color=INK, lw=2, zorder=5)
        a.errorbar([x["stage1"]], [y - 0.22], xerr=[x["stage1_sd"]], fmt="o", ms=6, color=ORANGE, lw=1.5, mec="white", mew=0.8, zorder=3)
        if r["ong"] is not None:
            a.errorbar([r["ong"]], [y - 0.40], xerr=[0.11 if r["ong"] == -1.47 else 0.12], fmt="o", ms=6, color=AQUA, lw=1.5, mec="white", mew=0.8, zorder=3)
        ex = np.array(r["reference"]["lnb_nautilus"], dtype=float)
        d = (np.array(r["result"]["test_sets"]["lnb_net"]) - ex)[np.abs(ex) <= 5]
        jit = np.random.default_rng(0).uniform(-0.22, 0.22, len(d))
        b.scatter(d, y + jit, s=16, color=BLUE, alpha=0.55, lw=0, zorder=3)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", ms=8 if m == "o" else 12, mew=1 if m == "o" else 2, mec="white" if m == "o" else c)
               for c, m, _ in series.values()]
    a.legend(handles, series.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.11), ncols=2, frameon=False, fontsize=9)
    a.set(yticks=ys, yticklabels=list(rows.keys()), ylim=(-0.75, len(rows) - 0.5), xlabel="ln B, stage 1 prior  (positive favours evolving dark energy)")
    a.set_title("Real data", loc="left", fontsize=11)
    lim = max(0.35, 1.1 * max(abs(v) for v in b.get_xlim()))
    b.axvline(0, color=MUTED, lw=1)
    for s in (-0.3, 0.3):
        b.axvline(s, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    b.annotate("limit on the RMS", (0.3, -0.7), (-4, 0), textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    b.set(xlim=(-lim, lim), xlabel="network minus nested sampling")
    b.set_title("Simulated test sets with |ln B| ≤ 5", loc="left", fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    rows = {name: r for tag, name in ROWS.items() if (r := load(tag)) is not None}
    ok = lambda v: "" if v else " **MISS**"  # noqa: E731
    L = ["# Stage 2c, evidence networks: all rows", "",
         "ln B is w0waCDM against ΛCDM; positive favours evolving dark energy. Networks trained only on labelled simulations, compared with exact values. Thresholds: README.md, Agreement limits. Built by `scripts/57_evidence_overview.py`.", ""]
    n = sum(5 for _ in rows)
    miss = sum((not r["result"]["test_sets"]["pass_rms"]) + (not r["result"]["test_sets"]["pass_slope"]) + (not r["result"]["real"]["pass"])
               + (not r["result"]["calibration"]["pass"]) + (not r["reference"]["agreement"]["pass"]) for r in rows.values())
    L += [f"{miss} of {n} checks miss.", "", "## Simulated data sets", "",
          "| Data | test sets with abs(ln B) ≤ 5 | RMS of network − nested sampling (≤ 0.3) | slope (0.9–1.1) | calibration gap (≤ 0.05) | the two exact methods (≤ 0.05) | fresh simulations: RMS away from / near the prior edges |",
          "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        t, c, a = r["result"]["test_sets"], r["result"]["calibration"], r["reference"]["agreement"]
        L.append(f"| {name} | {t['n']} | {t['rms']:.3f}{ok(t['pass_rms'])} | {t['slope']:.3f}{ok(t['pass_slope'])} | {c['max_dev']:.3f}{ok(c['pass'])} | "
                 f"{a['max_abs_all']:.3f}{ok(a['pass'])} | " + (f"{r['edges']['elsewhere']['rms']:.3f} / {r['edges']['edge']['rms']:.3f}" if r["edges"] else "—") + " |")
    for name, r in rows.items():
        if r["cc"]:
            w = max(r["cc"]["same_simulations"], key=lambda b: abs(b["fraction"] - b["network"]))
            L += ["", f"The calibration miss of {name} is counting noise: in its bin ({w['n']} simulations) the exact ln B shows the same gap ({w['fraction'] - w['exact']:+.3f}, networks "
                  f"{w['fraction'] - w['network']:+.3f}), and on {r['cc']['independent']['n']:,} independent simulations the networks' largest gap is {r['cc']['independent']['max_dev']:.3f}."]
    L += ["", "## Real data, ln B with the stage 1 prior", "",
          "| Data | networks | exact (direct integration) | nested sampling, stage 1 | 2b posterior networks (score input) | Ong et al. | network − stage 1 (limit) |", "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        x = r["result"]["real"]
        sd = f"{r['sd']['score']['real_stage1_prior']:+.2f}" if "score" in r["sd"] else "—"
        L.append(f"| {name} | {x['lnb_stage1_prior']:+.3f} | {x['grid_stage1_prior']:+.3f} | {x['stage1']:+.3f} ± {x['stage1_sd']:.3f} | {sd} | {f"{r['ong']:+.2f}" if r['ong'] is not None else 'not published'} | "
                 f"{x['diff']:+.3f} ({x['limit']:.2f}){ok(x['pass'])} |")
    L += ["", "## ln B from the 2b posterior networks (Savage–Dickey), same test sets", "", "| Data | input | networks | RMS | slope | largest difference |", "|---|---|---|---|---|---|"]
    for name, r in rows.items():
        for k in ("full", "score"):
            if k in r["sd"]:
                s = r["sd"][k]
                L.append(f"| {name} | {k} | {s.get('networks', 4)} | {s['rms']:.3f} | {s['slope']:.3f} | {s['max_abs_diff']:.3f} |")
    L += ["", "![All rows](evidence_overview.png)", ""]
    out = paths.RESULTS / "stage2" / "evidence_overview.md"
    out.write_bytes("\n".join(L).encode("utf-8"))
    figure(rows, out.with_suffix(".png"))
    print(f"{out.name}: {len(rows)} rows, {miss} of {n} checks miss")


if __name__ == "__main__":
    main()
