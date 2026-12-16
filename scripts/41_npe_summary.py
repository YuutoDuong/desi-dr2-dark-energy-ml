"""Stage 2b: table of the NPE results for one row (both models, both inputs) against the stage 1 chains.

Usage: python -I scripts/41_npe_summary.py <data,comma>
Reads results/stage2/npe/<data>/*/result.json, writes results/stage2/npe_<data>.md.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402


def interval(s):
    """mean (+up -down) from a stats dict, the smaller error to 2 significant digits."""
    m, q = s["mean"], s["q"]
    up, dn = q["0.84"] - m, m - q["0.16"]
    small = min(abs(up), abs(dn))
    dec = max(0, 1 - int(math.floor(math.log10(small)))) if small > 0 else 3
    return f"{m:.{dec}f} (+{up:.{dec}f} −{dn:.{dec}f})"


def main():
    data = sys.argv[1].split(",")
    folder = paths.RESULTS / "stage2" / "npe" / "_".join(data)
    entries = [(f.parent, json.loads(f.read_text())) for f in sorted(folder.glob("*/result.json"))]
    results = [r for _, r in entries]
    for d, r in entries:
        r["label"] = r["input"] + (f", attempt {r['attempt']} ({r['members']} networks)" if r.get("attempt") and
                                   r["members"] > 1 else "")
        if r.get("attempt"):   # members train side by side: wall time = slowest member + evaluation
            r["seconds"] = max(json.loads(f.read_text())["seconds"] for f in d.glob("member*.json")) + r["seconds_eval"]
    fails_by = {}
    lines = [f"# Stage 2b: neural posterior estimation, {' + '.join(data)}", "",
             "Written by `scripts/41_npe_summary.py` from `results/stage2/npe/`. Pass criteria: README.md, Agreement limits "
             "(fixed before the first training). Intervals are means with equal-tailed 68% limits; Δ is in units of "
             "the chains' 68% half-width on the side of the difference; widths are NPE over chains, minus 1.", "",
             "| Model | Input | Parameter | NPE | Stage 1 chains | Δ (σ) | 68% width | 95% width | Pass |",
             "|---|---|---|---|---|---|---|---|---|"]
    fails = 0
    for r in results:
        for p, c in r["real"].items():
            fails += not c["pass"]
            fails_by[r.get("attempt", 1)] = fails_by.get(r.get("attempt", 1), 0) + (not c["pass"])
            lines.append(f"| {r['model']} | {r['label']} | {p} | {interval(c['npe'])} | {interval(c['exact'])} "
                         f"| {c['diff_sigma']:+.3f} | {c['w68_rel']:+.3f} | {c['w95_rel']:+.3f} "
                         f"| {'yes' if c['pass'] else 'NO'} |")
    lines += ["", "Coverage on 1000 simulated data sets (largest deviation from nominal over levels 0.01–0.99; "
              "limit 0.05):", "", "| Model | Input | Joint (highest density) | Per parameter | Epochs | Minutes | Pass |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        c = r["coverage"]
        fails += not c["pass"]
        fails_by[r.get("attempt", 1)] = fails_by.get(r.get("attempt", 1), 0) + (not c["pass"])
        per = ", ".join(f"{p} {d:.3f}" for p, d in zip(r["params"], c["max_dev_marginal"]))
        ep = r["training"]["epochs"]
        ep = "/".join(map(str, ep)) if isinstance(ep, list) else ep
        minutes = r["seconds"] / 60
        lines.append(f"| {r['model']} | {r['label']} | {c['max_dev_joint']:.3f} | {per} | {ep} "
                     f"| {minutes:.1f} | {'yes' if c['pass'] else 'NO'} |")
    diag = [(r, json.loads((d / "exact_summary_posterior.json").read_text())) for d, r in entries
            if (d / "exact_summary_posterior.json").exists()]
    if diag:
        lines += ["", "Diagnostic (`scripts/42_npe_score_exact.py`, not a pass criterion): the summaries are linear in the "
                  "data, so the exact posterior given them is a Gaussian-likelihood posterior, sampled with nautilus. "
                  "Columns: the score-input NPE against that posterior (the network's error), and that posterior "
                  "against the stage 1 chains (what the compression loses).", "",
                  "| Model | Parameter | NPE − exact given summaries: Δ (σ), 68%, 95% width "
                  "| Exact given summaries − chains: Δ (σ), 68%, 95% width |", "|---|---|---|---|"]
        for r, d in diag:
            for p, v in d["params"].items():
                a, b = v["npe_vs_exact_summary"], v["exact_summary_vs_full"]
                lines.append(f"| {r['model']}, {r['label']} | {p} | {a['diff_sigma']:+.3f}, {a['w68_rel']:+.3f}, {a['w95_rel']:+.3f} "
                             f"| {b['diff_sigma']:+.3f}, {b['w68_rel']:+.3f}, {b['w95_rel']:+.3f} |")
    ens = [r for r in results if r.get("members_real")]
    if ens:
        lines += ["", "Each ensemble member alone on the real data (diagnostic; Δ in σ / 68% width, NPE over chains "
                  "minus 1):", ""]
        for r in ens:
            for k, m in enumerate(r["members_real"]):
                lines.append(f"- {r['model']}, {r['label']}, member {k + 1}: "
                             + ", ".join(f"{p} {c['diff_sigma']:+.2f} / {c['w68_rel']:+.3f}" for p, c in m.items()))
    fid = [r for r in results if "fiducial" in r]
    if fid:
        lines += ["", "Score compression fiducials (the simulator's own best fit to the real data): "
                  + "; ".join(f"{r['model']}: " + ", ".join(f"{k} {v:.5g}" for k, v in r["fiducial"]["theta"].items())
                              + f", χ² {r['fiducial']['chi2']:.4f}" for r in fid) + "."]
    by = sorted(fails_by.items())
    lines += ["", "Checks failed: " + (", ".join(f"{n} in attempt {a}" for a, n in by) if len(by) > 1 else str(fails))
              + "."]
    (paths.RESULTS / "stage2" / f"npe_{'_'.join(data)}.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"{len(results)} configurations, checks failed: " + ", ".join(f"{n} in attempt {a}" for a, n in sorted(fails_by.items())))


if __name__ == "__main__":
    main()
