"""Stage 1: compare one recreated row with the published numbers, using the limits fixed before any run (README.md, Agreement limits).

Usage: python -I scripts/13_compare_row.py <data,comma>
Reads results/stage1/<model>/<data>/ (4 MCMC runs, bestfit.json, evidence_*.json) and writes
results/stage1/row_<data>.json and .md.

Published numbers: DESI DR2 (arXiv 2503.14738) Tables V and VI, marginalised means with 68% intervals;
ln B from Ong, Yallup & Handley (arXiv 2511.10631 v3) Table I; DES-Dovekie row from DES (arXiv
2511.07517 v3) Table 10, medians under DES's own priors (reference only).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from getdist import MCSamples  # noqa: E402
from scipy import stats  # noqa: E402

import paths  # noqa: E402

# value, +err, -err (errors positive); "upper68" = one-sided 68% upper limit
TARGETS = {
    # h*r_d for DESI alone from DESI's chain.margestats (cobaya/<model>/desi-bao-all/, read 2026-12-11)
    "bao": {"lcdm": {"omm": (0.2975, 0.0086, 0.0086), "hrdrag": (101.54, 0.73, 0.73)},
            "w0wa": {"omm": (0.352, 0.041, 0.018), "w": (-0.48, 0.35, 0.17), "wa": {"upper68": -1.34},
                     "hrdrag": (94.7, 2.2, 4.2)},
            "dchi2": -4.7, "sigma": 1.7, "lnB": (-1.47, 0.11),
            "reference_only": {"DES ln B, their priors (nautilus log_z in bao_*_nautilus.txt)": -1.712}},
    "bao_cmbprior": {"w0wa": {"omm": (0.353, 0.022, 0.022), "H0": (63.7, 1.7, 2.2),
                              "w": (-0.43, 0.22, 0.22), "wa": (-1.72, 0.64, 0.64)},
                     "dchi2": -8.0, "sigma": 2.4, "lnB": None},
    "bao_pantheonplus": {"w0wa": {"omm": (0.298, 0.025, 0.011), "w": (-0.888, 0.055, 0.064),
                                  "wa": (-0.17, 0.46, 0.46)},
                         "dchi2": -4.9, "sigma": 1.7, "lnB": (-2.77, 0.12)},
    "bao_union3": {"w0wa": {"omm": (0.328, 0.019, 0.014), "w": (-0.70, 0.11, 0.11),
                            "wa": (-0.99, 0.57, 0.57)},
                   "dchi2": -10.1, "sigma": 2.7, "lnB": (0.25, 0.12)},
    "bao_desy5": {"w0wa": {"omm": (0.319, 0.017, 0.011), "w": (-0.781, 0.067, 0.076),
                           "wa": (-0.72, 0.47, 0.47)},
                  "dchi2": -13.6, "sigma": 3.3, "lnB": (1.56, 0.12)},
    "bao_dovekie": {"w0wa": {}, "dchi2": None, "sigma": None, "lnB": (-1.63, 0.12),
                    "reference_only": {"DES (their priors, medians)": "Omega_m 0.313 +0.013 -0.016, "
                                       "w0 -0.843 +0.071 -0.065, wa -0.53 +-0.44, dchi2 -7.3",
                                       "DES ln B (nautilus log_z in dovekie_bao_*_nautilus.txt)": -1.118}},
}
RANGES = {"omm": [0.01, 0.99], "hrdrag": [10, 1000], "H0": [20, 100], "ombh2": [0.005, 0.1],
          "w": [-3, 1], "wa": [-3, 2]}


def load_runs(folder):
    chains, names = [], None
    for f in sorted(folder.glob("run*/chain.1.txt")):
        with open(f) as fh:
            cols = fh.readline().lstrip("#").split()
        arr = np.loadtxt(f)
        arr = arr[int(0.3 * len(arr)):]  # drop the first 30% (Cobaya writes from the start)
        params = [c for c in cols[2:] if c in RANGES]
        names = params
        chains.append(np.column_stack([arr[:, cols.index("weight")], arr[:, cols.index("minuslogpost")]]
                                      + [arr[:, cols.index(p)] for p in params]))
    samples = MCSamples(samples=[c[:, 2:] for c in chains], weights=[c[:, 0] for c in chains],
                        loglikes=[c[:, 1] for c in chains], names=names,
                        ranges={p: RANGES[p] for p in names}, settings={"ignore_rows": 0}, label=folder.name)
    return samples, names, [len(c) for c in chains]


def summarise(samples, names):
    out = {}
    ms = samples.getMargeStats()
    for p in names:
        par = ms.parWithName(p)
        lim = par.limits[0]  # 68%
        w = samples.weights
        x = samples[p]
        order = np.argsort(x)
        cdf = np.cumsum(w[order]) / w.sum()
        out[p] = {"mean": float(par.mean), "std": float(par.err), "lower68": float(lim.lower),
                  "upper68": float(lim.upper), "twotail": bool(lim.twotail),
                  "q68_upper": float(x[order][np.searchsorted(cdf, 0.68)])}
    return out


def check_param(ours, target):
    if isinstance(target, dict):  # one-sided upper limit
        diff = ours["q68_upper"] - target["upper68"]
        return {"ours": ours["q68_upper"], "paper": target["upper68"], "diff": diff, "pass": abs(diff) <= 0.1,
                "rule": "one-sided 68% limit within 0.1"}
    val, ep, em = target
    diff = ours["mean"] - val
    sig = ep if diff > 0 else em
    width_ours = ours["upper68"] - ours["lower68"]
    width_paper = ep + em
    wrel = width_ours / width_paper - 1
    return {"ours_mean": ours["mean"], "ours_68": [ours["lower68"] - ours["mean"], ours["upper68"] - ours["mean"]],
            "paper": target, "diff_sigma": diff / sig, "width_rel": wrel,
            "pass_mean": abs(diff / sig) <= 0.1, "pass_width": abs(wrel) <= 0.10}


def main():
    data = sys.argv[1].split(",")
    key = "_".join(data)
    tgt = TARGETS.get(key, {})
    res = {"data": data, "models": {}}
    for m in ["lcdm", "w0wa"]:
        folder = paths.RESULTS / "stage1" / m / key
        samples, names, lengths = load_runs(folder)
        theory = "fast" if "FastBG" in (folder / "run1" / "chain.input.yaml").read_text() else "camb"
        gr = float(samples.getGelmanRubin())
        st = summarise(samples, names)
        best = json.loads((folder / "bestfit.json").read_text())["best"]
        ev = [json.loads(f.read_text()) for f in sorted(folder.glob("evidence_*.json"))]
        res["models"][m] = {"theory_sampling": theory, "chain_lengths_after_burn": lengths, "Rminus1_between_runs": gr, "stats": st,
                            "chi2_MAP": best["chi2"], "best": best["best"],
                            "logz": {f"{e['sampler']}_{e['seed']}": [e["logz"], e["logzerr"]] for e in ev},
                            "checks": {p: check_param(st[p], t) for p, t in tgt.get(m, {}).items() if p in st}}
    dchi2 = res["models"]["w0wa"]["chi2_MAP"] - res["models"]["lcdm"]["chi2_MAP"]
    p = stats.chi2.cdf(-dchi2, 2)
    res["dchi2_MAP"] = dchi2
    res["sigma_wilks"] = float(stats.norm.ppf(0.5 + p / 2))
    lz0, lz1 = res["models"]["lcdm"]["logz"], res["models"]["w0wa"]["logz"]
    res["lnB"] = {k: lz1[k][0] - lz0[k][0] for k in lz1 if k in lz0}
    if tgt.get("dchi2") is not None:
        res["check_dchi2"] = {"ours": dchi2, "paper": tgt["dchi2"], "pass": abs(dchi2 - tgt["dchi2"]) <= 0.3}
    if tgt.get("lnB"):
        val, err = tgt["lnB"]
        res["check_lnB"] = {k: {"ours": v, "ong": val, "pass": abs(v - val) <= 0.3 + err} for k, v in res["lnB"].items()}
    out = paths.RESULTS / "stage1" / f"row_{key}.json"
    out.write_text(json.dumps(res, indent=1, default=float))

    lines = [f"# Stage 1 row: {' + '.join(data)}", ""]
    for m in ["lcdm", "w0wa"]:
        r = res["models"][m]
        lines.append(f"- {m}: sampled with {r['theory_sampling']}, best fit with camb; "
                     f"chi2_MAP = {r['chi2_MAP']:.3f}; R-1 between the 4 runs = {r['Rminus1_between_runs']:.4f}; "
                     f"samples after burn-in {r['chain_lengths_after_burn']}")
        for p, s in r["stats"].items():
            lines.append(f"  - {p}: mean {s['mean']:.4f}, 68% [{s['lower68']:.4f}, {s['upper68']:.4f}]"
                         f"{'' if s['twotail'] else ' (one-tailed)'}, 68th percentile {s['q68_upper']:.4f}")
        for p, c in r["checks"].items():
            lines.append(f"  - check {p}: {json.dumps(c, default=float)}")
        lines.append(f"  - ln Z: {json.dumps(r['logz'])}")
    lines.append(f"- Delta chi2_MAP = {dchi2:.3f} -> {res['sigma_wilks']:.2f} sigma (Wilks, 2 dof); "
                 f"paper {tgt.get('dchi2')} ({tgt.get('sigma')} sigma)")
    lines.append(f"- ln B (w0wa - lcdm): {json.dumps(res['lnB'])}; Ong et al. {tgt.get('lnB')}")
    for k, v in tgt.get("reference_only", {}).items():
        lines.append(f"- reference only: {k}: {v}")
    if "check_dchi2" in res:
        lines.append(f"- check Delta chi2: {res['check_dchi2']}")
    if "check_lnB" in res:
        lines.append(f"- check ln B: {res['check_lnB']}")
    (paths.RESULTS / "stage1" / f"row_{key}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
