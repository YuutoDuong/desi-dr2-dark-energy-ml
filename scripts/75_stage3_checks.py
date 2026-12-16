"""Stage 3: checks of the likelihood code before any network is trained (pass criteria: README.md, Agreement limits).

  geometry   H0 from theta_MC, r_d, distances and the BAO and supernova chi2 of cmb_full.Geometry against CAMB
  reduced    the reduced CMB likelihoods against Cobaya's own code, on spectra of the pilot
  cobaya     the pieces put together here against one complete Cobaya model with CAMB, DESI's recipe
  desi_best  our chi2 at DESI's published best fits against DESI's own
  desi_best_nolens  the row without lensing again, with the default accuracy DESI used for it

Each writes its part of results/stage3/likelihood_checks.json. Run:
  python -I scripts/75_stage3_checks.py geometry
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402
from desi_lik.fast_theory import C_KMS  # noqa: E402

OUT = paths.RESULTS / "stage3" / "likelihood_checks.json"
PILOT = paths.DATA_RAW.parent / "sims" / "stage3_pilot.npz"
SN = ("pantheonplus", "union3", "desy5", "dovekie")


def save(key, value):
    d = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    d[key] = value
    OUT.write_text(json.dumps(d, indent=1), encoding="utf-8", newline="\n")


def geometry(n_camb=60):
    import camb
    out = {}
    with np.load(PILOT) as f:
        x, h0 = f["x_test"], f["H0_test"]
        xt, ht = f["x_train"], f["H0_train"]
    x, h0 = np.concatenate([x, xt]), np.concatenate([h0, ht])
    geo = {s: cf.Geometry(s).to("cuda") for s in (None,) + SN}
    g = geo[None]
    xx = torch.tensor(x, device="cuda")
    p = g.points(xx)
    err = p[:, 1].cpu().numpy() / h0 - 1
    th = np.abs(g.theta_mc(p).cpu().numpy() / x[:, 2] - 1).max()
    q = np.quantile(np.abs(err), [0.5, 0.99, 1])
    print(f"H0 from theta_MC on {len(x)} pilot points: relative error median {q[0]:.1e}, 99% {q[1]:.1e}, largest {q[2]:.1e}; "
          f"theta_MC reproduced within {th:.1e}", flush=True)
    out["H0_relative_error"] = dict(median=q[0], q99=q[1], max=q[2], n=len(x))
    # r_d, distances and chi2 with CAMB's own background
    rows, sims = [], {s: geo[s].sim for s in SN}
    z_all = np.unique(np.concatenate([g.sim.parts["bao"].z] + [sims[s].parts["sn"].zcmb for s in SN]))
    t0 = time.perf_counter()
    for k in range(n_camb):
        r = camb.get_background(cf.camb_params(x[k]))
        da = r.angular_diameter_distance(z_all)
        hub = r.hubble_parameter(z_all)
        rd = r.get_derived_params()["rdrag"]

        def at(z, v):
            return v[np.searchsorted(z_all, z)][None]
        bao = g.sim.parts["bao"]
        c = [bao.chi2(bao.obs, bao.theory(at(bao.z, da), at(bao.z, hub), np.array([rd])))[0]]
        for s in SN:
            part = sims[s].parts["sn"]
            c.append(part.chi2(part.obs, part.theory(at(part.zcmb, da)))[0])
        rows.append([rd] + c)
    rows = np.array(rows)
    print(f"CAMB backgrounds: {time.perf_counter() - t0:.0f} s for {n_camb}", flush=True)
    pk = p[:n_camb]
    rd = g._early(pk, g._distances(pk)[0][:, -1:])[0][:, 0].cpu().numpy()
    w = x[:n_camb, 6] + x[:n_camb, 7]
    e = np.abs(rd / rows[:, 0] - 1)
    print(f"r_d: largest relative error {e.max():.1e}; {e[w < -0.5].max():.1e} where w0 + wa < -0.5", flush=True)
    out["rdrag_relative_error"] = dict(max=e.max(), max_below_m0p5=e[w < -0.5].max())
    for i, s in enumerate(SN):
        cb, cs = (v.cpu().numpy() for v in geo[s].chi2(pk))
        db, ds = np.abs(cb - rows[:, 1]), np.abs(cs - rows[:, 2 + i])
        near = rows[:, 1] < 50
        print(f"{s:13s} {geo[s].ks} directions; |dchi2| BAO {db.max():.1e} (below {50} in chi2: {db[near].max():.1e}), "
              f"supernovae {ds.max():.1e} of up to {rows[:, 2 + i].max():.0f}", flush=True)
        out[s] = dict(directions=geo[s].ks, dchi2_bao=db.max(), dchi2_bao_where_below_50=db[near].max(), dchi2_sn=ds.max())
    save("geometry", json.loads(json.dumps(out, default=float)))


def reduced(n=100):
    """Cobaya's own likelihood code against cmb_full.High/Reduced/lens_maps on n CAMB spectra of the pilot's test set, each with
    random foregrounds and calibrations. The spectra themselves serve as the basis, so no compression enters."""
    with np.load(PILOT) as f:
        y, x = f["y_test"][:n].astype(float), f["x_test"][:n]
    rng = np.random.default_rng(0)
    nu = np.column_stack([rng.uniform(0, 50, (n, 3)), rng.uniform(0, 5, (n, 3)), 1 + 0.01 * rng.standard_normal((n, 2)),
                          1 + 0.0025 * rng.standard_normal((n, 1))])
    out = {}
    for which in cf.SETS:
        off = cf.Official(which)
        ll = [off.loglikes(y[i], dict(zip(cf.NUISANCE, nu[i]))) for i in range(n)]
        t0, T, U = cf.lens_maps(off)
        r = cf.Reduced(dict(cf.High(off.high).reduce(cf.stack(y).T), lens_t0=t0, **cf.low_tables(off)))
        yt, nt = torch.tensor(y, device="cuda"), torch.tensor(nu, device="cuda")
        u, v = (torch.tensor(np.einsum("isl,nsl->ni", m, y), device="cuda") for m in (T, U))
        mine = {"highl": r.high(torch.eye(n, dtype=torch.float64, device="cuda"), nt), "lensing": r.lens(u, v, nt[:, 8]),
                "lowTT": r.low_tt(yt[:, cf.TT, 2:30], nt[:, 8]), "lowEE": r.low_ee(yt[:, cf.EE, 2:30], nt[:, 8])}
        out[which] = {}
        for k, m in mine.items():
            o, m = np.array([q[k] for q in ll]), m.cpu().numpy()
            fin = np.isfinite(o)
            same = bool(np.array_equal(fin, np.isfinite(m)))
            d = float(np.abs(o - m)[fin].max())
            out[which][k] = dict(largest_difference=d, same_rejected_points=same, n_finite=int(fin.sum()), lnL_min=float(o[fin].min()),
                                 lnL_max=float(o[fin].max()))
            print(f"{which:5s} {k:8s} largest |difference| in ln L {d:.1e} (ln L from {o[fin].min():.0f} to {o[fin].max():.1f}; "
                  f"{int(fin.sum())} of {n} points allowed, same ones: {same})", flush=True)
        del off
    save("reduced", out)


def cobaya(only=None, n=4):
    """One complete Cobaya model per CMB data set, DESI's recipe with CAMB, against our own CAMB call followed by the reduced
    likelihoods and Geometry. Points: near the Planck values, two with w0 = -1, wa = 0 and the others with evolving dark energy."""
    from cobaya.likelihoods.base_classes import planck_2018_CamSpec_python as camspec
    from cobaya.model import get_model
    from stage3_setup import TERMS, make_info
    camspec.use_cache = False
    with np.load(PILOT) as f:
        chol = f["chol"]
    rng = np.random.default_rng(5)
    x = np.column_stack([cf.CENTRE + rng.standard_normal((n, 6)) @ chol.T, np.full(n, -1.0), np.zeros(n)])
    x[n // 2:, 6:] = [(-0.45 + 0.3 * i, -1.6 + 1.0 * i) for i in range(n - n // 2)]
    nu = np.column_stack([rng.uniform(5, 20, (n, 3)), rng.uniform(0.5, 2, (n, 3)), 1 + 0.01 * rng.standard_normal((n, 2)),
                          1 + 0.0025 * rng.standard_normal((n, 1))])
    pars = [cf.camb_params(v) for v in x]
    y = np.array([cf.spectra(p)[0] for p in pars])
    yt, nt, xt = (torch.tensor(v, device="cuda") for v in (y, nu, x))
    out = json.loads(OUT.read_text(encoding="utf-8")).get("cobaya", {}) if OUT.exists() else {}
    for which, sn in (("desi", "desy5"), ("ong", "pantheonplus")):
        if only and which != only:                                 # both in one process need more than 7 GB
            continue
        model = get_model(make_info("w0wa", which, sn))
        names = list(model.parameterization.sampled_params())
        t0, T, U = cf.lens_maps(off := cf.Official(which))
        r = cf.Reduced(dict(cf.High(off.high).reduce(cf.stack(y).T), lens_t0=t0, **cf.low_tables(off)))
        u, v = (torch.tensor(np.einsum("isl,nsl->ni", m, y), device="cuda") for m in (T, U))
        geo = cf.Geometry(sn).to("cuda")
        p = geo.points(xt)
        bao, s = geo.chi2(p)
        mine = {"highl": r.high(torch.eye(n, dtype=torch.float64, device="cuda"), nt), "lensing": r.lens(u, v, nt[:, 8]),
                "lowTT": r.low_tt(yt[:, cf.TT, 2:30], nt[:, 8]), "lowEE": r.low_ee(yt[:, cf.EE, 2:30], nt[:, 8]),
                "bao": -0.5 * bao, "sn": -0.5 * s}
        mine = {k: v.cpu().numpy() for k, v in mine.items()}
        rows = []
        for i in range(n):
            pt = dict(zip(cf.NAMES, map(float, x[i])), **dict(zip(cf.NUISANCE, map(float, nu[i]))))
            t1 = time.perf_counter()
            post = model.logposterior({k: pt[k] for k in names}, as_dict=True)
            sec = time.perf_counter() - t1
            theirs = {TERMS[k]: v for k, v in post["loglikes"].items()}
            h0 = post["derived"]["H0"]
            row = {k: [theirs[k], float(mine[k][i]), float(mine[k][i]) - theirs[k]] for k in mine}
            rows.append(dict(x=x[i].tolist(), H0=[h0, float(p[i, 1])], seconds=sec, **row))
            print(f"{which:5s} point {i}: H0 {h0:.4f}/{float(p[i, 1]):.4f}; ours - Cobaya in ln L: "
                  + ", ".join(f"{k} {row[k][2]:+.1e}" for k in mine) + f"; {sec:.2f} s", flush=True)
        out[which] = rows
        print(f"{which}: sampled parameters {names}", flush=True)
        del model, off
    save("cobaya", out)


def desi_best():
    """Our likelihoods at DESI's own published best fits (inputs/desi_published_bestfits.json: their bestfit.minimum.txt,
    read in the browser). Limits: the difference in chi2 between the two models within 0.1 of DESI's for each likelihood, the
    chi2 values within 1, up to a constant for the low-l ones."""
    from importlib.util import module_from_spec, spec_from_file_location
    sp = spec_from_file_location("bestfit", Path(__file__).with_name("78_stage3_bestfit.py"))
    bf = module_from_spec(sp)
    sp.loader.exec_module(bf)
    from desi_lik.simulator import Simulator
    pub = json.loads((paths.ROOT / "inputs" / "desi_published_bestfits.json").read_text(encoding="utf-8"))["rows"]
    off, out = cf.Official("desi"), {}
    for row, models in pub.items():
        sn = "none" if row == "nolens" else row
        sim = Simulator(["bao"] + ([] if sn == "none" else [sn]), "w0wa")
        res = {}
        for m, d in models.items():
            v = np.array([d["params"].get(k, {"w": -1.0, "wa": 0.0}.get(k)) for k in bf.NAMES], dtype=float)
            terms, der = bf.official_terms(off, sim, v)
            res[m] = dict(ours=terms, desi=d["chi2"], H0=[der["H0"], d["derived"].get("H0")], prior=float((((v[14:] - 1) / bf.SIG) ** 2).sum()))
        ks = [k for k in res["lcdm"]["desi"] if k in res["lcdm"]["ours"]]
        print(row, flush=True)
        for k in ks:
            a = {m: res[m]["ours"][k] - res[m]["desi"][k] for m in res}
            dd = a["w0wa"] - a["lcdm"]
            print(f"  {k:8s} ours - DESI: LCDM {a['lcdm']:+9.3f}, w0waCDM {a['w0wa']:+9.3f}; difference between the models off by {dd:+.3f}"
                  f"  {'ok' if abs(dd) <= 0.1 else 'MISS'}", flush=True)
        res["difference_off_by"] = {k: (res["w0wa"]["ours"][k] - res["w0wa"]["desi"][k]) - (res["lcdm"]["ours"][k] - res["lcdm"]["desi"][k]) for k in ks}
        tot = {m: sum(res[m]["ours"][k] for k in ks) + res[m]["prior"] for m in ("lcdm", "w0wa")}
        res["dchi2_at_their_points"] = tot["w0wa"] - tot["lcdm"]
        print(f"  Delta chi2_MAP with our likelihoods at their two points: {res['dchi2_at_their_points']:.3f}", flush=True)
        out[row] = res
    save("desi_best", json.loads(json.dumps(out, default=float)))


def desi_best_nolens():
    """The row without lensing at DESI's best fits once more, with the CAMB settings DESI used for that row: their input files
    (bestfit.minimize.input.yaml, read 2026-12-15) ask for no extra accuracy there, so CAMB runs with Cobaya's defaults."""
    from cobaya.likelihoods.base_classes import planck_2018_CamSpec_python as camspec
    from cobaya.model import get_model
    from stage3_setup import make_info
    camspec.use_cache = False
    pub = json.loads((paths.ROOT / "inputs" / "desi_published_bestfits.json").read_text(encoding="utf-8"))["rows"]["nolens"]
    out = {}
    info = make_info("w0wa", "desi", None)
    del info["likelihood"]["act_dr6_lenslike.ACTDR6LensLike"]
    for k in ("halofit_version", "lmax", "lens_potential_accuracy"):
        del info["theory"]["camb"]["extra_args"][k]
    model = get_model(info)
    names = list(model.parameterization.sampled_params())
    for m in ("lcdm", "w0wa"):
        q = dict({"w": -1.0, "wa": 0.0}, **pub[m]["params"])
        ll = model.logposterior({k: q[k] for k in names}, as_dict=True)["loglikes"]
        c = -2 * next(v for k, v in ll.items() if "CamSpec" in k)
        out[m] = dict(highl=c, desi=pub[m]["chi2"]["highl"], difference=c - pub[m]["chi2"]["highl"])
        print(f"{m}: high-l chi2 with DESI's settings {c:.3f}, DESI {pub[m]['chi2']['highl']:.3f}, difference {out[m]['difference']:+.3f}", flush=True)
    out["difference_between_models_off_by"] = out["w0wa"]["difference"] - out["lcdm"]["difference"]
    print(f"difference between the models off by {out['difference_between_models_off_by']:+.3f} (limit 0.1)")
    save("desi_best_nolens_default_accuracy", out)


if __name__ == "__main__":
    globals()[sys.argv[1]](*(int(a) if a.isdigit() else a for a in sys.argv[2:]))
