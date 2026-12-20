"""Stage 4: every form of dark energy on every data set in one place, against the published numbers and the limits of README.md, one folder up.

  96_forms_summary.py [TAG]      -> results/stage4/summary.json and summary.md

Exact: the networks' value moved by the re-weighting with CAMB (scripts/95). LCDM is that of stage 3. Published: DESI's companion
paper, arXiv 2503.14743 (Tables II, III and IV), and Wang, Wang and Zhang, arXiv 2609.10567 (Table II, means and standard deviations).
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

import de_forms as df  # noqa: E402
import paths  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402

_s = importlib.util.spec_from_file_location("summary3", paths.SCRIPTS / "80_stage3_summary.py")
S3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S3)
OUT, STAGE3 = df.OUT, paths.RESULTS / "stage3"
ROWS = ["none", "nolens", "pantheonplus", "union3", "desy5", "dovekie"]
MAIN = ["cpl", "ba", "exp", "log", "jbp", "mirage", "thawalg", "thawcal", "wcdm", "emergent"]
FORMS = MAIN[:5] + ["jbpwide"] + MAIN[5:]
SHORT = {"none": "DESI + CMB", "nolens": "no lensing", "pantheonplus": "+ Pantheon+", "union3": "+ Union3", "desy5": "+ DES-SN5YR", "dovekie": "+ DES-Dovekie"}
DESI_DCHI2 = {"cpl": dict(pantheonplus=-10.7, union3=-17.4, desy5=-21.0, none=-12.5, nolens=-9.7), "ba": dict(union3=-17.3), "exp": dict(union3=-17.5),
              "log": dict(union3=-17.6), "jbp": dict(union3=-13.6), "mirage": dict(pantheonplus=-10.5, union3=-16.2, desy5=-20.7),
              "thawalg": dict(pantheonplus=-2.9, union3=-6.9, desy5=-13.2), "thawcal": dict(pantheonplus=-1.6, union3=-2.5, desy5=-7.1),
              "emergent": dict(pantheonplus=-0.05, union3=-0.1, desy5=-1.5)}
DESI_DDIC = {"mirage": dict(pantheonplus=-9.1, union3=-13.8, desy5=-18.7), "thawalg": dict(pantheonplus=-1.0, union3=-4.6, desy5=-10.1),
             "thawcal": dict(pantheonplus=0.4, union3=-0.6, desy5=-5.8), "emergent": dict(pantheonplus=2.1, union3=1.8, desy5=0.2),
             "cpl": dict(pantheonplus=-6.8, union3=-13.5, desy5=-17.2)}
DESI_LNB = dict(pantheonplus=(-0.66, 0.44), union3=(3.03, 0.44), desy5=(4.88, 0.44))                    # cpl, Table IV; H0 sampled, PolyChord
WWZ = {  # arXiv 2609.10567, Table II: (mean, standard deviation) of Om, H0, w0 (or w), wa
    "pantheonplus": {"wcdm": [(0.3046, 0.0051), (67.97, 0.57), (-0.994, 0.023)], "cpl": [(0.3113, 0.0056), (67.52, 0.59), (-0.838, 0.054), (-0.619, 0.202)],
                     "ba": [(0.3111, 0.0056), (67.54, 0.59), (-0.860, 0.047), (-0.307, 0.099)], "exp": [(0.3115, 0.0057), (67.53, 0.60), (-0.850, 0.050), (-0.472, 0.156)],
                     "log": [(0.3115, 0.0058), (67.54, 0.60), (-0.854, 0.050), (-0.441, 0.149)], "jbpwide": [(0.3101, 0.0057), (67.55, 0.60), (-0.807, 0.079), (-1.164, 0.467)]},
    "union3": {"wcdm": [(0.3043, 0.0060), (68.02, 0.69), (-0.997, 0.027)], "cpl": [(0.3274, 0.0086), (65.91, 0.84), (-0.666, 0.088), (-1.088, 0.289)],
               "ba": [(0.3262, 0.0083), (66.03, 0.82), (-0.720, 0.073), (-0.512, 0.133)], "exp": [(0.3266, 0.0085), (66.01, 0.83), (-0.702, 0.080), (-0.794, 0.216)],
               "log": [(0.3260, 0.0085), (66.09, 0.82), (-0.716, 0.078), (-0.725, 0.206)], "jbpwide": [(0.3284, 0.0093), (65.70, 0.91), (-0.528, 0.131), (-2.525, 0.696)]},
    "dovekie": {"wcdm": [(0.3061, 0.0048), (67.80, 0.53), (-0.988, 0.021)], "cpl": [(0.3135, 0.0054), (67.32, 0.55), (-0.804, 0.056), (-0.735, 0.220)],
                "ba": [(0.3129, 0.0053), (67.39, 0.54), (-0.838, 0.047), (-0.351, 0.104)], "exp": [(0.3132, 0.0054), (67.37, 0.55), (-0.825, 0.051), (-0.544, 0.168)],
                "log": [(0.3131, 0.0053), (67.39, 0.55), (-0.832, 0.049), (-0.502, 0.154)], "jbpwide": [(0.3140, 0.0055), (67.18, 0.56), (-0.725, 0.084), (-1.621, 0.506)]}}
# the same paper, Table VI (delta chi2_MAP) and Table IV (redshift at which w crosses -1); read after the fits had started, so without a limit
WWZ_DCHI2 = {"pantheonplus": dict(cpl=-10.48, ba=-10.40, exp=-11.00, log=-11.36, jbpwide=-6.65), "union3": dict(cpl=-16.06, ba=-16.24, exp=-16.53, log=-16.56, jbpwide=-12.76),
             "desy5": dict(cpl=-20.71, ba=-20.48, exp=-21.01, log=-20.75, jbpwide=-17.66), "dovekie": dict(cpl=-13.03, ba=-12.74, exp=-13.38, log=-13.42, jbpwide=-9.81)}
WWZ_CROSS = {"pantheonplus": dict(cpl=0.36, ba=0.38, exp=0.38, log=0.39, jbpwide=0.27), "union3": dict(cpl=0.44, ba=0.46, exp=0.47, log=0.48, jbpwide=0.33),
             "dovekie": dict(cpl=0.36, ba=0.38, exp=0.39, log=0.40, jbpwide=0.28)}
G_HALF = {"cpl": 0.5, "ba": 1.0, "exp": float(np.expm1(0.5)), "log": float(np.log(2)), "jbpwide": 0.25}                  # g(a) at z = 1
Z = np.concatenate([np.linspace(0, 1, 41), np.linspace(1.05, 3, 40)])


def jload(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def n_sigma(dchi2, k):
    return float(stats.norm.isf(0.5 * stats.chi2.sf(-dchi2, k))) if dchi2 < 0 else 0.0


def lcdm(row):
    which, sn = ("desi.none", "none") if row == "nolens" else ("desi", row)
    name = f"final_{which}_{sn}_lcdm"
    with np.load(STAGE3 / "fits" / f"{name}_gpu1.npz") as d:
        post = float(d["w"] @ (-2 * d["lnL"] + (((d["nu"][:, 6:] - 1) / S3_SIG) ** 2).sum(1)))
        x, h, w = d["x"], d["H0"], d["w"]
    return dict(lnZ=jload(STAGE3 / "fits" / f"{name}_gpu1.json")["lnZ"], dlnZ=jload(STAGE3 / "camb_check" / f"{name}.json")["dlnZ"], post=post, x=x, H0=h, w=w)


S3_SIG = np.array([0.01, 0.01, 0.0025])


def equal(w, n, seed=3):
    return np.searchsorted(np.cumsum(w) / w.sum(), (np.random.default_rng(seed).random() + np.arange(n)) / n)


def history(form, x, h0):
    """w(z) at Z for every sample, and where it last crosses -1 from below (z < 3), nan if it does not."""
    f = df.FORMS[form]
    ph, t = df.PHYSICS[f.physics], lambda v: torch.as_tensor(v)[:, None]  # noqa: E731
    lna = torch.as_tensor(-np.log1p(Z))
    om = t(x[:, 0] + x[:, 1] + cf.OMNU)
    ode = (t(h0) / 100) ** 2 - om - 4.184e-5                        # radiation as in the geometry, enough for z_t
    w = ph.onepw(torch.exp(lna), lna, t(x[:, 6]), t(x[:, 7]), ode, om).numpy() - 1
    s = np.sign(w + 1)
    cross = np.full(len(w), np.nan)
    for i in range(len(Z) - 1, 0, -1):
        j = (s[:, i - 1] > 0) & (s[:, i] < 0)
        cross[j] = (Z[i - 1] + (Z[i] - Z[i - 1]) * (w[:, i - 1] + 1) / (w[:, i - 1] - w[:, i]))[j]
    return w, cross


def intervals(q, w, names, ranges):
    from getdist import MCSamples
    s = MCSamples(samples=np.column_stack([q[n] for n in names]), weights=w, names=names, ranges=ranges, settings={"ignore_rows": 0})
    ms = s.getMargeStats()
    return {n: dict(mean=float(ms.parWithName(n).mean), std=float(ms.parWithName(n).err), lower=float(ms.parWithName(n).limits[0].lower),
                    upper=float(ms.parWithName(n).limits[0].upper)) for n in names}


def one(form, row, base):
    name, f = f"{form}_{row}", df.FORMS[form]
    g = jload(OUT / "fits" / f"{name}_gpu1.json")
    if g is None:
        return None
    with np.load(OUT / "fits" / f"{name}_gpu1.npz") as d:
        x, q, nu, h, w, ll = (d[k] for k in ("x", "q", "nu", "H0", "w", "lnL"))
    w = w / w.sum()
    om = (x[:, 0] + x[:, 1] + cf.OMNU) / (h / 100) ** 2
    par = dict(zip(f.params, q.T), omm=om, H0=h)
    out = dict(fit=g, nested=jload(OUT / "fits" / f"{name}_1.json"), check=jload(OUT / "camb_check" / f"{name}.json"), best=jload(OUT / "bestfit" / f"{name}.json"))
    ranges = {p: list(b) for p, b in zip(f.params, f.box)}
    if form in ("wcdm", "mirage", "thawcal"):
        ranges = {}
    out["net"] = intervals(par, w, f.params + ["omm", "H0"], ranges)
    out["lnB"] = g["lnZ"] - base["lnZ"]
    if out["check"]:
        out["lnB_exact"] = out["lnB"] + out["check"]["dlnZ"] - base["dlnZ"]
        s, r = out["check"]["shift_sigma"], out["check"]["width_ratio"]
        out["exact"] = {k: dict(mean=v["mean"] + s[k] * v["std"], std=v["std"] * r[k], lower=v["mean"] + s[k] * v["std"] + (v["lower"] - v["mean"]) * r[k],
                                upper=v["mean"] + s[k] * v["std"] + (v["upper"] - v["mean"]) * r[k]) for k, v in out["net"].items()}
    if out["nested"]:
        out["lnB_nested"] = out["nested"]["lnZ"] - base["lnZ"]
    if out["best"]:
        post = float(w @ (-2 * ll + (((nu[:, 6:] - 1) / S3_SIG) ** 2).sum(1)))
        out["ddic"] = 2 * (post - base["post"]) - out["best"]["dchi2_MAP"]
        out["sigma"] = n_sigma(out["best"]["dchi2_MAP"], f.k)
    if form in G_HALF:                                             # priors matched in w today and w at z = 1 over cpl's region
        g2, width = G_HALF[form], f.box[1][1] - f.box[1][0]
        lo, hi = -1.5 / g2, 1.0 / g2
        share = float(w[(q[:, 1] > lo) & (q[:, 1] < hi)].sum())
        out["lnB_matched"] = out.get("lnB_exact", out["lnB"]) + float(np.log(width / (hi - lo)) + np.log(share))
        out["matched_share"] = share
    i = equal(w, 20_000)
    ww, cross = history(form, x[i], h[i])
    out["w_bands"] = np.quantile(ww, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0).round(4).tolist()
    ok = np.isfinite(cross)
    out["crossing"] = dict(share=float(ok.mean()), median=float(np.median(cross[ok])) if ok.any() else None,
                           low=float(np.quantile(cross[ok], 0.16)) if ok.any() else None, high=float(np.quantile(cross[ok], 0.84)) if ok.any() else None)
    out["w_today"] = np.quantile(ww[:, 0], [0.16, 0.5, 0.84]).tolist()
    return out


LINES = {"mirage": 3.66, "thawcal": 1.58, "wcdm": 0.0}                # wa = -s (1 + w0) in the plane of cpl


def contained(form, row):
    """ln Z of a form that is part of a wider one, read off the wider one's posterior, which is a run of its own: (from the form's own
    run, from the wider run, limit), or None if fewer than 1000 of the wider run's 100 000 samples lie near the line. On a line
    Z / Z_cpl = p(u = 0 | data) (1 / 4) / (1 / 20) with u = wa + s (1 + w0); jbp is the part of jbpwide inside the smaller box."""
    wide, f = ("jbpwide", df.FORMS["jbpwide"]) if form == "jbp" else ("cpl", df.FORMS["cpl"])
    own = jload(OUT / "fits" / f"{form}_{row}_gpu1.json")["lnZ"]
    with np.load(OUT / "fits" / f"{wide}_{row}_gpu1.npz") as d:
        q, w = d["q"], d["w"] / d["w"].sum()
    z = jload(OUT / "fits" / f"{wide}_{row}_gpu1.json")["lnZ"]
    if form == "jbp":
        a, b = df.FORMS["jbp"].box[1]
        return own, z + float(np.log(f.volume / df.FORMS["jbp"].volume * w[(q[:, 1] > a) & (q[:, 1] < b)].sum())), 0.05
    u = q[:, 1] + LINES[form] * (1 + q[:, 0])
    h = 0.1 * np.sqrt(w @ (u - w @ u) ** 2)
    if 1e5 * w[np.abs(u) < h].sum() < 1000:
        return None
    with np.load(OUT / "fits" / f"{form}_{row}_gpu1.npz") as d:    # mirage leaves cpl's prior where wa < -3
        e = d["x"][:, 7]
        own += float(np.log(d["w"][(e > f.box[1][0]) & (e < f.box[1][1])].sum() / d["w"].sum()))
    p0 = float(w @ np.exp(-0.5 * (u / h) ** 2)) / (h * np.sqrt(2 * np.pi))
    return own, z + float(np.log(f.volume / df.FORMS[form].volume * p0)), 0.1


def lcdm_inside(form, row, own):
    """The same for LCDM inside a form with one parameter: Z_LCDM / Z_form = the form's posterior density at LCDM's value x the prior's width."""
    f = df.FORMS[form]
    with np.load(OUT / "fits" / f"{form}_{row}_gpu1.npz") as d:
        u, w = d["q"][:, 0] - (0 if form == "emergent" else -1), d["w"] / d["w"].sum()
    h = 0.1 * np.sqrt(w @ (u - w @ u) ** 2)
    if 1e5 * w[np.abs(u) < h].sum() < 1000:
        return None
    p0 = float(w @ np.exp(-0.5 * (u / h) ** 2)) / (h * np.sqrt(2 * np.pi))
    return own, jload(OUT / "fits" / f"{form}_{row}_gpu1.json")["lnZ"] + float(np.log(f.volume * p0)), 0.1


def h0_prior(rows):
    """ln B of cpl with a uniform prior on H0 in place of theta_MC, as DESI's Table IV (scripts/80 h0_prior_factor)."""
    out = {}
    for row in rows:
        v = {}
        for m in ("lcdm", "w0wa"):
            with np.load(STAGE3 / "fits" / f"final_desi_{row}_{m}_gpu1.npz") as d:
                i = equal(d["w"], 20_000)
                v[m] = S3.h0_prior_factor(d["x"][i], d["H0"][i])
        out[row] = v["w0wa"] - v["lcdm"]
    return out


def main(tag="forms"):
    base = {r: lcdm(r) for r in ROWS}
    res = {f: {r: one(f, r, base[r]) for r in ROWS} for f in FORMS}
    res = {f: {r: v for r, v in d.items() if v} for f, d in res.items()}
    s3 = jload(STAGE3 / "summary.json")["rows"]
    test = jload(OUT / f"emulator_{tag}_test.json") or {}
    checks = []

    def check(group, name, value, limit):
        checks.append(dict(group=group, check=name, value=float(value), limit=limit, ok=bool(value <= limit)))
    for ph, t in test.items():
        check("networks, largest error per multipole at 99% of the test spectra (in experimental errors)", ph, t["per_multipole_99"], 0.1)
        check("networks, chi2 against CAMB's spectra at 99% of the reachable test points", ph, t["total"]["reachable_q99"], 0.1)
    for f in FORMS:
        for r, v in res[f].items():
            lab = f"{f}, {SHORT[r]}"
            if v["check"]:
                for p in df.FORMS[f].params:
                    check("networks against CAMB: shift of a dark energy parameter (sigma)", f"{lab}: {p}", abs(v["check"]["shift_sigma"][p]), 0.1)
                check("networks against CAMB: ln B", lab, abs(v["lnB_exact"] - v["lnB"]), 0.05)
            if v["nested"]:
                check("two samplers, ln Z", lab, abs(v["nested"]["lnZ"] - v["fit"]["lnZ"]), 0.05)
            check("weight at the edge of the CMB parameters' box", lab, v["fit"]["weight_near_box_edge"], 0.001)
            check("weight at the edge of the networks' region", lab, v["fit"]["weight_near_region_edge"], 0.001)
            if v["best"] and r in DESI_DCHI2.get(f, {}):
                check("delta chi2_MAP against DESI", lab, abs(v["best"]["dchi2_MAP"] - DESI_DCHI2[f][r]), 0.3)
            t = WWZ.get(r, {}).get(f)
            if t:
                for p, (m, s) in zip(["omm", "H0"] + df.FORMS[f].params, t):
                    e = v.get("exact", v["net"])[p]
                    check("mean against arXiv 2609.10567 (its standard deviations)", f"{lab}: {p}", abs(e["mean"] - m) / s, 0.1)
                    check("standard deviation against arXiv 2609.10567 (relative)", f"{lab}: {p}", abs(e["std"] / s - 1), 0.10)
    for r, v in res["cpl"].items():                                # the control: cpl with the new networks against stage 3
        o = s3[f"desi_{r}"]
        for p, p3 in (("w0", "w0"), ("wa", "wa"), ("omm", "omm"), ("H0", "H0")):
            a, b = v["net"][p], o["w0wa"]["net"][p3]
            check("cpl through the new networks against stage 3: means (sigma)", f"{SHORT[r]}: {p}", abs(a["mean"] - b["mean"]) / b["std"], 0.02)
        check("cpl through the new networks against stage 3: ln B", SHORT[r], abs(v["lnB"] - o["lnB"]), 0.05)
    for f in ("mirage", "thawcal", "wcdm", "jbp"):
        for r in res[f]:
            v = contained(f, r) if res["cpl"].get(r) and res["jbpwide"].get(r) else None
            if v:
                check("ln Z against the wider form that contains this one", f"{f}, {SHORT[r]}", abs(v[0] - v[1]), v[2])
    for f in ("wcdm", "emergent", "thawcal", "mirage"):
        for r in res[f]:
            v = lcdm_inside(f, r, base[r]["lnZ"])
            if v:
                check("ln Z against the wider form that contains this one", f"LCDM in {f}, {SHORT[r]}", abs(v[0] - v[1]), v[2])
    shift = h0_prior(DESI_LNB)
    lnb4 = {r: dict(desi=DESI_LNB[r], ours=s3[f"desi_{r}"]["lnB_exact"], ours_h0=s3[f"desi_{r}"]["lnB_exact"] + shift[r]) for r in DESI_LNB}

    def g(v, d=2, s=True):
        if v is None:
            return "—"
        v = round(v, d) + 0.0                                      # no minus sign before a zero
        return (f"{v:+.{d}f}" if s else f"{v:.{d}f}").replace("-", "−")
    L = ["# Stage 4: other forms of dark energy", "", "Written by `scripts/96_forms_summary.py`. Data: DESI DR2 BAO + DESI's CMB data, with each supernova sample. "
         "Exact: CAMB and the published likelihood code.", ""]
    for key, title in (("dchi2", "Δχ²_MAP against ΛCDM (significance by Wilks' rule with the number of extra parameters), DESI's value in brackets"),
                       ("lnB", "ln B against ΛCDM, exact (positive favours the form)"), ("matched", "ln B with matched priors"), ("ddic", "ΔDIC, DESI's value in brackets"),
                       ("cross", "Share of the posterior in which w crosses −1 from below at z < 3, and the redshift")):
        L += [f"## {title}", "", "| Form | " + " | ".join(SHORT[r] for r in ROWS) + " |", "|---|" + "---|" * len(ROWS)]
        for f in FORMS:
            cells = []
            for r in ROWS:
                v = res[f].get(r)
                if not v:
                    cells.append("")
                elif key == "dchi2":
                    b, t = v["best"], DESI_DCHI2.get(f, {}).get(r)
                    cells.append("" if not b else f"{g(b['dchi2_MAP'])} ({v['sigma']:.1f}σ)" + (f" [{g(t, 2 if t == -0.05 else 1)}]" if t is not None else ""))
                elif key == "lnB":
                    cells.append(g(v.get("lnB_exact", v["lnB"])))
                elif key == "matched":
                    cells.append(g(v.get("lnB_matched")) if "lnB_matched" in v else "")
                elif key == "ddic":
                    t = DESI_DDIC.get(f, {}).get(r)
                    cells.append((g(v.get("ddic"), 1) if "ddic" in v else "") + (f" [{g(t, 1)}]" if t is not None else ""))
                else:
                    c = v["crossing"]
                    cells.append(f"{100 * c['share']:.0f}%" + (f", {c['median']:.2f} ({c['low']:.2f} to {c['high']:.2f})" if c["median"] is not None and c["share"] > 0.05 else ""))
            if any(cells) and not (key == "matched" and f not in G_HALF):
                L.append(f"| {df.FORMS[f].label} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Parameters, exact (mean and 68% interval)", "", "| Form | Data | dark energy | Ωm | H0 |", "|---|---|---|---|---|"]
    for f in FORMS:
        for r, v in res[f].items():
            e = v.get("exact", v["net"])
            s = lambda p, d: f"{g(e[p]['mean'], d, False)} (+{e[p]['upper'] - e[p]['mean']:.{d}f} −{e[p]['mean'] - e[p]['lower']:.{d}f})"  # noqa: E731
            L.append(f"| {df.FORMS[f].label} | {SHORT[r]} | " + ", ".join(f"{p} {s(p, 1 if p == 'p' else 3)}" for p in df.FORMS[f].params) + f" | {s('omm', 4)} | {s('H0', 2)} |")
    L += ["", "## ln B of cpl against DESI's own (Table IV)", "", "| Data | DESI (H0 sampled, PolyChord) | ours | ours with a uniform prior on H0 | difference | limit of 0.3 plus the error |", "|---|---|---|---|---|---|"]
    for r, v in lnb4.items():
        d = v["ours_h0"] - v["desi"][0]
        L.append(f"| {SHORT[r]} | {g(v['desi'][0])} ± {v['desi'][1]} | {g(v['ours'])} | {g(v['ours_h0'])} | {g(d)} | {0.3 + v['desi'][1]:.2f}, {'within' if abs(d) <= 0.3 + v['desi'][1] else 'MISS'} |")
    bad = [c for c in checks if not c["ok"]]
    L += ["", f"## Checks: {len(checks) - len(bad)} of {len(checks)} pass", ""] + [f"- MISS: {c['group']}: {c['check']}: {c['value']:.3g} (limit {c['limit']:.3g})" for c in bad]
    L += ["", "| Check | number | worst value | limit | misses |", "|---|---|---|---|---|"]
    for k in dict.fromkeys(c["group"] for c in checks):
        c = [x for x in checks if x["group"] == k]
        m = max(c, key=lambda x: x["value"] / x["limit"])
        L.append(f"| {k} | {len(c)} | {m['value']:.3g} ({m['check']}) | {m['limit']:.3g} | {sum(not x['ok'] for x in c)} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (OUT / "summary.json").write_text(json.dumps(dict(z=Z.tolist(), rows=res, checks=checks, desi_table4=lnb4), indent=1), encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
