"""Stage 3: everything in one table. Published numbers | exact (the networks' samples re-weighted with CAMB and the published
likelihood code) | networks, with the limits fixed before any run (README.md, Agreement limits).

  80_stage3_summary.py [TAG]     -> results/stage3/summary.json and summary.md

Published: DESI DR2 (arXiv 2503.14738) Tables V and VI, marginalised means with 68% intervals; ln B from Ong, Yallup & Handley
(arXiv 2511.10631 v3 / 2603.05472), who used other CMB data ("ong") and sampled H0 instead of theta_MC.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import paths  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402
from stage3_setup import PRIORS  # noqa: E402

OUT = paths.RESULTS / "stage3"
ROWS = ["none", "nolens", "pantheonplus", "union3", "desy5", "dovekie"]
LABEL = {"none": "DESI + CMB", "nolens": "DESI + CMB (no lensing)", "pantheonplus": "+ Pantheon+", "union3": "+ Union3", "desy5": "+ DES-SN5YR", "dovekie": "+ DES-Dovekie"}
# mean, +err, -err
DESI = {
    "none": dict(w0=(-0.42, 0.21, 0.21), wa=(-1.75, 0.58, 0.58), omm=(0.353, 0.021, 0.021), H0=(63.6, 1.6, 2.1), dchi2=-12.5, sigma=3.1),
    "nolens": dict(w0=(-0.43, 0.21, 0.21), wa=(-1.70, 0.60, 0.60), omm=(0.352, 0.021, 0.021), H0=(63.7, 1.7, 2.1), dchi2=-9.7, sigma=2.7),
    "pantheonplus": dict(w0=(-0.838, 0.055, 0.055), wa=(-0.62, 0.22, 0.19), omm=(0.3114, 0.0057, 0.0057), H0=(67.51, 0.59, 0.59), dchi2=-10.7, sigma=2.8),
    "union3": dict(w0=(-0.667, 0.088, 0.088), wa=(-1.09, 0.31, 0.27), omm=(0.3275, 0.0086, 0.0086), H0=(65.91, 0.84, 0.84), dchi2=-17.4, sigma=3.8),
    "desy5": dict(w0=(-0.752, 0.057, 0.057), wa=(-0.86, 0.23, 0.20), omm=(0.3191, 0.0056, 0.0056), H0=(66.74, 0.56, 0.56), dchi2=-21.0, sigma=4.2),
}
DIC = {"none": -8.7, "nolens": -5.9, "pantheonplus": -6.8, "union3": -13.5, "desy5": -17.2}          # Delta(DIC), Table 6; compared without a threshold
DESI_LCDM = {"none": dict(omm=(0.3027, 0.0036, 0.0036), H0=(68.17, 0.28, 0.28))}
ONG = {"none": (-0.57, 0.26), "nolens": (-0.38, 0.25), "pantheonplus": (-1.70, 0.26), "union3": (1.37, 0.27), "desy5": (3.32, 0.27), "dovekie": (-0.30, 0.19)}
EXPECTED = {"none": 1.4, "nolens": 0.1, "pantheonplus": -1.1, "union3": 2.9, "desy5": 4.1}          # scripts/74, written down before the run
RANGES = {"w0": [-3, 1], "wa": [-3, 2], "H0": [20, 100]}


def run_name(tag, cmb, row):
    return f"{tag}_{cmb}.none_none" if row == "nolens" else f"{tag}_{cmb}_{row}"


def n_sigma(dchi2):
    """DESI's eq. (22): two extra parameters."""
    return float(stats.norm.isf(0.5 * stats.chi2.sf(-dchi2, 2))) if dchi2 < 0 else 0.0


def quantities(x, h0):
    return {"w0": x[:, 6], "wa": x[:, 7], "omm": (x[:, 0] + x[:, 1] + cf.OMNU) / (h0 / 100) ** 2, "H0": h0}


def intervals(q, w, names):
    """Mean and 68% interval of each quantity, as GetDist (DESI's tool) defines it."""
    from getdist import MCSamples
    s = MCSamples(samples=np.column_stack([q[n] for n in names]), weights=w, names=names, ranges={n: RANGES[n] for n in names if n in RANGES},
                  settings={"ignore_rows": 0})
    ms, out = s.getMargeStats(), {}
    for n in names:
        p = ms.parWithName(n)
        out[n] = dict(mean=float(p.mean), std=float(p.err), lower=float(p.limits[0].lower), upper=float(p.limits[0].upper))
    return out


def compare(v, target):
    val, ep, em = target
    d = v["mean"] - val
    return dict(offset_sigma=d / (ep if d > 0 else em), width_rel=(v["upper"] - v["lower"]) / (ep + em) - 1)


def h0_prior_factor(x, h0):
    """ln of the factor that turns ln Z from a prior uniform in 100 theta_MC (DESI) into one uniform in H0 on 20-100 (Ong et al.):
    the posterior mean of |dH0 / d(100 theta_MC)| x 9.5 / 80. x, h0: equal-weight samples."""
    import torch
    g = cf.Geometry(None)
    p = torch.as_tensor(np.column_stack([x[:, 0] + x[:, 1], h0, x[:, 0], x[:, 6], x[:, 7]]))
    e = 1e-5 * h0
    q = p.clone()
    q[:, 1] += torch.as_tensor(e)
    slope = ((g.theta_mc(q) - g.theta_mc(p)) / torch.as_tensor(e)).numpy()
    a = PRIORS["theta"]
    return float(np.log(np.mean((a[1] - a[0]) / 80 / np.abs(slope))))


def fit(tag, cmb, sn, model):
    name = f"{run_name(tag, cmb, sn)}_{model}"
    with np.load(OUT / "fits" / f"{name}_gpu1.npz") as d:
        f = {k: d[k] for k in ("x", "H0", "w")}
        mean_post = float(d["w"] @ (-2 * d["lnL"] + (((d["nu"][:, 6:] - 1) / np.array([0.01, 0.01, 0.0025])) ** 2).sum(1)))
    out = {"gpu": json.loads((OUT / "fits" / f"{name}_gpu1.json").read_text())}
    out["mean_minus2lnpost"] = mean_post                           # for DIC = 2 <-2 ln P> - (-2 ln P at the maximum)
    n = OUT / "fits" / f"{name}_1.json"
    out["nested"] = json.loads(n.read_text()) if n.exists() else None
    c = OUT / "camb_check" / f"{name}.json"
    out["check"] = json.loads(c.read_text()) if c.exists() else None
    names = ["w0", "wa", "omm", "H0"] if model == "w0wa" else ["omm", "H0"]
    out["net"] = intervals(quantities(f["x"], f["H0"]), f["w"], names)
    if out["check"]:
        s, r = out["check"]["shift_sigma"], out["check"]["width_ratio"]
        out["exact"] = {}
        for k, v in out["net"].items():                            # the shift and the width from the re-weighted samples
            m = v["mean"] + s[k] * v["std"]
            out["exact"][k] = dict(mean=m, std=v["std"] * r[k], lower=m + (v["lower"] - v["mean"]) * r[k], upper=m + (v["upper"] - v["mean"]) * r[k])
    if cmb == "ong":
        i = np.searchsorted(np.cumsum(f["w"]), (np.arange(20_000) + 0.5) / 20_000)
        out["h0_factor"] = h0_prior_factor(f["x"][i], f["H0"][i])
    return out


def show(v, digits):
    return f"{v['mean']:.{digits}f} (+{v['upper'] - v['mean']:.{digits}f} −{v['mean'] - v['lower']:.{digits}f})"


def main(tag="final"):
    res, checks = {}, []

    def check(name, value, limit, ok):
        checks.append(dict(check=name, value=value, limit=limit, ok=bool(ok)))
    for cmb in cf.SETS:
        for sn in ROWS:
            r = {m: fit(tag, cmb, sn, m) for m in ("lcdm", "w0wa")}
            b = OUT / "bestfit" / f"{run_name(tag, cmb, sn)}.json"
            r["best"] = json.loads(b.read_text()) if b.exists() else None
            if r["best"]:
                r["ddic"] = 2 * (r["w0wa"]["mean_minus2lnpost"] - r["lcdm"]["mean_minus2lnpost"]) - r["best"]["dchi2_MAP"]
            r["lnB"] = r["w0wa"]["gpu"]["lnZ"] - r["lcdm"]["gpu"]["lnZ"]
            if r["w0wa"]["nested"] and r["lcdm"]["nested"]:
                r["lnB_nested"] = r["w0wa"]["nested"]["lnZ"] - r["lcdm"]["nested"]["lnZ"]
            if r["w0wa"]["check"] and r["lcdm"]["check"]:
                r["lnB_exact"] = r["lnB"] + r["w0wa"]["check"]["dlnZ"] - r["lcdm"]["check"]["dlnZ"]
            if cmb == "ong":
                r["h0_shift"] = r["w0wa"]["h0_factor"] - r["lcdm"]["h0_factor"]
                r["lnB_h0prior"] = r.get("lnB_exact", r["lnB"]) + r["h0_shift"]
            res[f"{cmb}_{sn}"] = r
            lab = f"{LABEL[sn]} ({cmb})"
            for m in ("lcdm", "w0wa"):
                f = r[m]
                if f["nested"]:
                    d = abs(f["nested"]["lnZ"] - f["gpu"]["lnZ"])
                    check(f"{lab} {m}: two samplers, ln Z", d, 0.05, d <= 0.05)
                check(f"{lab} {m}: weight at the edge of the box", f["gpu"]["weight_near_box_edge"], 0.001, f["gpu"]["weight_near_box_edge"] <= 0.001)
                if f["check"] and m == "w0wa":
                    for k in ("w0", "wa"):
                        s = abs(f["check"]["shift_sigma"][k])
                        check(f"{lab}: networks vs CAMB, {k}", s, 0.1, s <= 0.1)
                if cmb == "desi":
                    for k, t in {"w0wa": DESI, "lcdm": DESI_LCDM}[m].get(sn, {}).items():
                        if k in ("dchi2", "sigma"):
                            continue
                        c = compare(f.get("exact", f["net"])[k], t)
                        f.setdefault("vs_paper", {})[k] = c
                        check(f"{lab} {m}: mean of {k} vs DESI", abs(c["offset_sigma"]), 0.1, abs(c["offset_sigma"]) <= 0.1)
                        check(f"{lab} {m}: 68% width of {k} vs DESI", abs(c["width_rel"]), 0.10, abs(c["width_rel"]) <= 0.10)
            if cmb == "desi" and sn in DESI and r["best"]:
                d = abs(r["best"]["dchi2_MAP"] - DESI[sn]["dchi2"])
                check(f"{lab}: delta chi2_MAP vs DESI", d, 0.3, d <= 0.3)
            if cmb == "ong":
                d, lim = abs(r["lnB_h0prior"] - ONG[sn][0]), 0.3 + ONG[sn][1]
                check(f"{lab}: ln B vs Ong et al.", d, lim, d <= lim)
    em = json.loads((OUT / f"emulator_{tag}_test_train.json").read_text(encoding="utf-8"))
    check("Spectrum networks: largest error per multipole at 99% of the test spectra, in units of its experimental error", em["per_multipole_99"], 0.1,
          em["per_multipole_99"] <= 0.1)
    for cmb in cf.SETS:
        e = em[f"total_{cmb}"]["inner_q99"]
        check(f"Spectrum networks ({cmb}): chi2 between the networks' and CAMB's spectra at 99% of the reachable test points", e, 0.1, e <= 0.1)
    pub = json.loads((OUT / "likelihood_checks.json").read_text(encoding="utf-8")).get("desi_best", {})
    for sn, v in pub.items():                                      # our likelihoods at DESI's own best fits (scripts/75 desi_best)
        for k, d in v["difference_off_by"].items():
            check(f"{LABEL[sn]} (desi), {k}: chi2 at DESI's best fits, difference between the models", abs(d), 0.1, abs(d) <= 0.1)
            e = max(abs(v[m]["ours"][k] - v[m]["desi"][k]) for m in ("lcdm", "w0wa"))
            check(f"{LABEL[sn]} (desi), {k}: chi2 at DESI's best fits, the values", e, 1.0, e <= 1.0)
    L = ["# Stage 3: the full CMB", "", "Written by `scripts/80_stage3_summary.py`. \"Networks\": posterior obtained with the networks in place of CAMB. "
         "\"Exact\": the same samples re-weighted with CAMB and the published likelihood code. DESI: arXiv 2503.14738, Tables V and VI.", ""]
    L += ["## Evolving dark energy with DESI's CMB data", "", "| Data | | w0 | wa | Ωm | H0 |", "|---|---|---|---|---|---|"]
    dg = {"w0": 3, "wa": 2, "omm": 4, "H0": 2}
    for sn in ROWS:
        f = res[f"desi_{sn}"]["w0wa"]
        if sn in DESI:
            L.append(f"| {LABEL[sn]} | DESI | " + " | ".join(f"{DESI[sn][k][0]} (+{DESI[sn][k][1]} −{DESI[sn][k][2]})" for k in dg) + " |")
        for n, k in (("exact", "exact"), ("networks", "net")):
            if k in f:
                L.append(f"| {LABEL[sn]} | {n} | " + " | ".join(show(f[k][q], dg[q]) for q in dg) + " |")
    L += ["", "ΛCDM, DESI + CMB: " + "; ".join(f"{q} {show(res['desi_none']['lcdm'].get('exact', res['desi_none']['lcdm']['net'])[q], dg[q])}, DESI {DESI_LCDM['none'][q][0]} ± {DESI_LCDM['none'][q][1]}" for q in ("omm", "H0")) + ".", ""]
    L += ["## Best fits", "", "| Data | CMB data | Δχ²_MAP, DESI | Δχ²_MAP, CAMB and the published code | significance | Δχ²_MAP, networks alone | ΔDIC, ours | ΔDIC, DESI |", "|---|---|---|---|---|---|---|---|"]
    for cmb in cf.SETS:
        for sn in ROWS:
            b = res[f"{cmb}_{sn}"]["best"]
            if b:
                t = DESI.get(sn) if cmb == "desi" else None
                L.append(f"| {LABEL[sn]} | {'DESI' if cmb == 'desi' else 'Ong et al.'} | " + (f"{t['dchi2']} ({t['sigma']}σ)" if t else "—")
                         + f" | {b['dchi2_MAP']:.2f} | {n_sigma(b['dchi2_MAP']):.2f}σ | {b['dchi2_MAP_networks']:.2f} | {res[f'{cmb}_{sn}']['ddic']:.1f} | "
                         + (f"{DIC[sn]}" if cmb == "desi" and sn in DIC else "—") + " |")
    L += ["", "## ln B (w0waCDM against ΛCDM; positive favours evolving dark energy)", "",
          "| Data | CMB data | networks | nested sampling | exact | with a uniform prior on H0 | Ong et al. | expected before the run |", "|---|---|---|---|---|---|---|---|"]
    for cmb in cf.SETS:
        for sn in ROWS:
            r = res[f"{cmb}_{sn}"]
            g = lambda k: f"{r[k]:+.2f}" if k in r else "—"  # noqa: E731
            L.append(f"| {LABEL[sn]} | {'DESI' if cmb == 'desi' else 'Ong et al.'} | {r['lnB']:+.2f} | {g('lnB_nested')} | {g('lnB_exact')} | {g('lnB_h0prior')} | "
                     + (f"{ONG[sn][0]:+.2f} ± {ONG[sn][1]}" if cmb == "ong" else "—") + " | " + (f"{EXPECTED[sn]:+.1f}" if cmb == "desi" and sn in EXPECTED else "—") + " |")
    bad = [c for c in checks if not c["ok"]]
    L += ["", f"## Checks: {len(checks) - len(bad)} of {len(checks)} pass", ""]
    L += [f"- MISS: {c['check']}: {c['value']:.3g} (limit {c['limit']:.3g})" for c in bad]
    worst = {}
    for c in checks:
        k = c["check"].split(": ", 1)[1]
        worst[k] = max(worst.get(k, (0, 0, "")), (c["value"] / c["limit"], c["value"], c["check"]))
    L += ["", "| Check | worst value | limit | where |", "|---|---|---|---|"]
    L += [f"| {k} | {v[1]:.3g} | {v[1] / v[0] if v[0] else float('nan'):.3g} | {v[2].split(':')[0]} |" for k, v in worst.items()]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (OUT / "summary.json").write_text(json.dumps(dict(rows=res, checks=checks), indent=1), encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
