"""Stage 2b: one table of all NPE results, every row, model and input (each row's details are in npe_<row>.md).

Usage: python -I scripts/44_npe_overview.py
Reads results/stage2/npe/*/*/result.json and exact_summary_posterior.json, writes results/stage2/npe_overview.md.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

ROWS = {"bao": "DESI", "bao_cmbprior": "DESI + CMB prior", "bao_pantheonplus": "DESI + Pantheon+",
        "bao_union3": "DESI + Union3", "bao_desy5": "DESI + DES-SN5YR", "bao_dovekie": "DESI + DES-Dovekie"}


def main():
    base = paths.RESULTS / "stage2" / "npe"
    lines = ["# Stage 2b: neural posterior estimation, all rows", "",
             "Written by `scripts/44_npe_overview.py`. Networks trained only on simulations, compared with the stage 1 "
             "chains on the real data, and tested for coverage on 1000 simulated data sets. Pass criteria (README.md, Agreement limits): "
             "every mean within 0.1σ, 68% and 95% widths within 10%, coverage within 0.05 of nominal at every level. "
             "Entries are the largest deviation over the parameters. The diagnostic columns split the error of the "
             "score input into what the compression loses and what the network adds.", "",
             "| Row | Model | Input | Mean (σ) | 68% width | 95% width | Coverage | Misses | Compression loses "
             "(σ; 95% width) | Network adds (σ; 95% width) |", "|---|---|---|---|---|---|---|---|---|---|"]
    n_checks = n_miss = 0
    for row, name in ROWS.items():
        for f in sorted((base / row).glob("*/result.json")):
            r = json.loads(f.read_text())
            real = r["real"]
            miss = [f"{p} " + " + ".join(a for a, v in (("mean", c["diff_sigma"]), ("68% width", c["w68_rel"]),
                                                        ("95% width", c["w95_rel"])) if abs(v) > 0.1)
                    for p, c in real.items() if not c["pass"]]
            if not r["coverage"]["pass"]:
                miss.append("coverage")
            n_checks += len(real) + 1
            n_miss += len(miss)
            label = r["input"] + (f" ({r['members']} networks, attempt 2)" if r.get("members", 1) > 1 else
                                  " (attempt 1)" if row == "bao" and r["model"] == "w0wa" else "")
            exact = f.parent / "exact_summary_posterior.json"
            if exact.exists():
                d = json.loads(exact.read_text())["params"].values()
                loss = (f"{max(abs(v['exact_summary_vs_full']['diff_sigma']) for v in d):.3f}; "
                        f"{max(abs(v['exact_summary_vs_full']['w95_rel']) for v in d):.3f}")
                net = (f"{max(abs(v['npe_vs_exact_summary']['diff_sigma']) for v in d):.3f}; "
                       f"{max(abs(v['npe_vs_exact_summary']['w95_rel']) for v in d):.3f}")
            else:
                loss = net = "—"
            cov = max([r["coverage"]["max_dev_joint"], *r["coverage"]["max_dev_marginal"]])
            lines.append(f"| {name} | {'ΛCDM' if r['model'] == 'lcdm' else 'w0waCDM'} | {label} "
                         f"| {max(abs(c['diff_sigma']) for c in real.values()):.3f} "
                         f"| {max(abs(c['w68_rel']) for c in real.values()):.3f} "
                         f"| {max(abs(c['w95_rel']) for c in real.values()):.3f} | {cov:.3f} "
                         f"| {'; '.join(miss) if miss else 'none'} | {loss} | {net} |")
    lines += ["", f"{n_miss} of {n_checks} checks miss (one per parameter on the real data, one for coverage per "
              "configuration).", "",
              "Notes: in the CMB-prior row the compression column also contains the small difference between the "
              "simulator's fast theory and the CAMB used for the chains. The 95% width of Ωm in the supernova rows "
              "is set by a long tail towards low Ωm, which the stage 1 chains themselves pin down only to about 1% "
              "(Union3, Pantheon+), 2% (DES-SN5YR) and 6% (DES-Dovekie), from the scatter between their 4 runs."]
    (paths.RESULTS / "stage2" / "npe_overview.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"{n_miss} of {n_checks} checks miss")


if __name__ == "__main__":
    main()
