"""Stage 2a: checks of the simulator (scripts/desi_lik/simulator.py) for every stage 1 row and both models.

Usage: python -I scripts/30_check_simulator.py
Writes results/stage2/simulator_checks.json and .md.

Pass criteria, fixed 2026-12-12 before the first run (N = degrees of freedom of the row: 13 BAO numbers,
plus n_SN - 1 supernovae or 3 CMB-prior numbers):
 A. Noise-free simulation, chi2 from Cobaya's own likelihood code at the true point, 20 prior points per row
    and model. With the FastBG theory: |chi2| < 1e-6. With CAMB: |chi2| < 1e-4 on the rows without the CMB
    prior (FastBG's distances agree with CAMB to 4e-9); reported only on the CMB-prior row, where FastBG's
    tabulated z_d and z_* are approximate near w0 + wa = 0 (stage 1b).
 B. chi2 at the true point follows chi2 with N degrees of freedom: 100 000 simulations scored with the
    simulator's chi2 and 2000 scored with Cobaya's code; for each, KS p > 0.001 and |mean - N| < 4 sqrt(2N/n).
 C. Noise and chi2 agree: for each part, G = F^T P F (F F^T = noise covariance, P = the likelihood's inverse
    covariance) is a projection, max |G G - G| < 1e-6, with trace within 1e-4 of the part's degrees of freedom.
 D. The simulator's chi2 equals Cobaya's (FastBG) on noisy simulations at points other than the truth:
    200 pairs per row and model, |difference| < 1e-6 max(1, chi2).
 E. Real data at the stage 1 best fits: the simulator's chi2 equals Cobaya's FastBG chi2 within
    1e-6 max(1, chi2), and the stage 1 CAMB chi2_MAP within 0.002 on the rows without the CMB prior
    (reported only on the CMB-prior row).
 F. Every stage 1 posterior lies inside the simulation prior: chain weight outside < 1e-4 (first 30% of each
    chain dropped).
Also timed: simulations per second (prediction + noise), in batches of 10 000.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from cobaya.model import get_model  # noqa: E402
from scipy import stats  # noqa: E402

import paths  # noqa: E402
from desi_lik.simulator import BOX, OMCB, Simulator  # noqa: E402
from desi_setup import make_info  # noqa: E402

ROWS = [["bao"], ["bao", "cmbprior"], ["bao", "pantheonplus"], ["bao", "union3"], ["bao", "desy5"],
        ["bao", "dovekie"]]
OUT = paths.RESULTS / "stage2"


def one(x, i):
    return {k: v[i] for k, v in x.items()}


def check_a(sim, rng):
    theta = sim.sample_prior(rng, 20)
    mu = sim.predict(theta)
    camb_model = get_model(make_info(sim.model, sim.data, theory="camb"))
    fast = np.array([sim.cobaya_chi2(t, one(mu, i))["total"] for i, t in enumerate(theta)])
    camb = np.array([sim.cobaya_chi2(t, one(mu, i), model=camb_model)["total"] for i, t in enumerate(theta)])
    _, _, _, w0, wa, _ = sim.physical(theta)
    far = w0 + wa < -0.5
    res = {"n": len(theta), "fast_max_abs": float(np.max(np.abs(fast))),
           "camb_failed": int(np.sum(~np.isfinite(camb))),
           "camb_max_abs": float(np.nanmax(np.abs(camb))),
           "camb_max_abs_w0wa_below_-0.5": float(np.nanmax(np.abs(camb[far]))) if far.any() else None,
           "camb_values": camb.tolist(), "w0_plus_wa": (w0 + wa).tolist()}
    res["pass_fast"] = res["fast_max_abs"] < 1e-6
    res["pass_camb"] = None if sim.cmb else bool(res["camb_failed"] == 0 and res["camb_max_abs"] < 1e-4)
    return res


def check_b(sim, rng, n_own=100_000, n_cobaya=2000, batch=10_000):
    own = []
    for _ in range(n_own // batch):
        mu = sim.predict(sim.sample_prior(rng, batch))
        e = sim.noise(rng, batch)
        own.append(sim.chi2_given_mean({k: mu[k] + e[k] for k in mu}, mu)["total"])
    own = np.concatenate(own)
    theta = sim.sample_prior(rng, n_cobaya)
    x = sim.simulate(theta, rng)
    cob = np.array([sim.cobaya_chi2(t, one(x, i))["total"] for i, t in enumerate(theta)])
    res = {"dof": sim.dof}
    for name, c in (("own", own), ("cobaya", cob)):
        ks = stats.kstest(c, "chi2", args=(sim.dof,))
        se = np.sqrt(2 * sim.dof / len(c))
        res[name] = {"n": len(c), "mean": float(c.mean()), "var": float(c.var(ddof=1)),
                     "mean_minus_dof_in_se": float((c.mean() - sim.dof) / se), "ks_p": float(ks.pvalue)}
        res[name]["pass"] = bool(ks.pvalue > 1e-3 and abs(c.mean() - sim.dof) < 4 * se)
    return res


def check_c(sim):
    res = {}
    for name, part in sim.parts.items():
        icov = part.P if name == "sn" else part.icov
        g = part.F.T @ icov @ part.F
        idem = float(np.max(np.abs(g @ g - g)))
        tr = float(np.trace(g))
        res[name] = {"max_abs_GG_minus_G": idem, "trace": tr, "dof": part.dof,
                     "pass": bool(idem < 1e-6 and abs(tr - part.dof) < 1e-4)}
    return res


def check_d(sim, rng, n=200):
    truth = sim.sample_prior(rng, n)
    x = sim.simulate(truth, rng)
    other = sim.sample_prior(rng, n)
    near = truth + 0.01 * (sim.hi - sim.lo) * rng.standard_normal(truth.shape)
    near = np.where(sim.in_support(near)[:, None], near, truth)
    theta = np.where((np.arange(n) % 2 == 0)[:, None], other, near)     # half far, half near the truth
    own = sim.chi2(theta, x)["total"]
    cob = np.array([sim.cobaya_chi2(t, one(x, i))["total"] for i, t in enumerate(theta)])
    rel = np.abs(own - cob) / np.maximum(1.0, np.abs(cob))
    return {"n": n, "max_rel_diff": float(rel.max()), "chi2_range": [float(cob.min()), float(cob.max())],
            "pass": bool(rel.max() < 1e-6)}


def check_e(sim):
    bf = json.loads((paths.RESULTS / "stage1" / sim.model / "_".join(sim.data) / "bestfit.json").read_text())
    theta = np.array([bf["best"]["best"][p] for p in sim.params])
    own = float(sim.chi2(theta, sim.observed())["total"][0])
    cob = sim.cobaya_chi2(theta, {k: p.raw for k, p in sim.parts.items()})["total"]
    camb = float(bf["best"]["chi2"])
    res = {"chi2_simulator": own, "chi2_cobaya_fast": cob, "chi2_stage1_camb": camb,
           "pass_fast": bool(abs(own - cob) < 1e-6 * max(1.0, abs(cob)))}
    res["pass_camb"] = None if sim.cmb else bool(abs(own - camb) < 0.002)
    return res


def check_f(sim):
    folder = paths.RESULTS / "stage1" / sim.model / "_".join(sim.data)
    theta, weight = [], []
    for f in sorted(folder.glob("run*/chain.1.txt")):
        with open(f) as fh:
            names = fh.readline().lstrip("#").split()
        a = np.loadtxt(f)
        a = a[int(0.3 * len(a)):]
        theta.append(a[:, [names.index(p) for p in sim.params]])
        weight.append(a[:, 0])
    theta, weight = np.vstack(theta), np.concatenate(weight)
    out = float(weight[~sim.in_support(theta)].sum() / weight.sum())
    return {"n_rows": len(weight), "weight_outside": out,
            "min": dict(zip(sim.params, theta.min(0).tolist())), "max": dict(zip(sim.params, theta.max(0).tolist())),
            "pass": out < 1e-4}


def timing(sim, rng, n=10_000):
    theta = sim.sample_prior(rng, n)
    t0 = time.perf_counter()
    sim.simulate(theta, rng)
    return n / (time.perf_counter() - t0)


def passes(r):
    flags = [r["A"]["pass_fast"], r["A"]["pass_camb"], r["B"]["own"]["pass"], r["B"]["cobaya"]["pass"],
             *[v["pass"] for v in r["C"].values()], r["D"]["pass"], r["E"]["pass_fast"], r["E"]["pass_camb"],
             r["F"]["pass"]]
    return [f for f in flags if f is not None]


def write_md(results):
    lines = ["# Stage 2a: simulator checks", "",
             "Written by `scripts/30_check_simulator.py`. Criteria A–F are in the script's docstring "
             "(fixed before the first run). N is the number of degrees of freedom of the row.", "",
             f"Simulation prior: {', '.join(f'{k} [{a:g}, {b:g}]' for k, (a, b) in BOX.items())}; w0 + wa < 0; "
             f"ω_cb in [{OMCB[0]:g}, {OMCB[1]:g}] on the CMB-prior row.", "",
             "| Row | Model | N | A: noise-free χ² (FastBG / CAMB) | B: χ² at truth, mean − N in s.e., KS p (own / Cobaya) "
             "| C: max abs(GG − G) | D: max rel. diff. | E: real data, simulator − Cobaya / − stage 1 | F: posterior weight outside "
             "| Sims/s | Pass |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        a, b, e = r["A"], r["B"], r["E"]
        lines.append(
            f"| {'+'.join(r['data'])} | {r['model']} | {r['dof']} | {a['fast_max_abs']:.1e} / {a['camb_max_abs']:.1e} "
            f"| {b['own']['mean_minus_dof_in_se']:+.2f}, {b['own']['ks_p']:.2f} / {b['cobaya']['mean_minus_dof_in_se']:+.2f}, "
            f"{b['cobaya']['ks_p']:.2f} | {max(v['max_abs_GG_minus_G'] for v in r['C'].values()):.1e} "
            f"| {r['D']['max_rel_diff']:.1e} | {e['chi2_simulator'] - e['chi2_cobaya_fast']:+.1e} / "
            f"{e['chi2_simulator'] - e['chi2_stage1_camb']:+.4f} | {r['F']['weight_outside']:.0e} "
            f"| {r['sims_per_s']:,.0f} | {'yes' if all(passes(r)) else 'NO'} |")
    cmb = [r for r in results if "cmbprior" in r["data"]]
    lines += ["", "On the CMB-prior row, CAMB's χ² for noise-free FastBG simulations is reported, not tested: "
              + "; ".join(f"{r['model']}: max {r['A']['camb_max_abs']:.2g} over all 20 points, "
                          f"{r['A']['camb_max_abs_w0wa_below_-0.5']:.2g} where w0 + wa < −0.5" if r["A"]["camb_max_abs_w0wa_below_-0.5"] is not None
                          else f"{r['model']}: max {r['A']['camb_max_abs']:.2g}" for r in cmb) + ".",
              "", f"Checks failed: {sum(not f for r in results for f in passes(r))}."]
    (OUT / "simulator_checks.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for k, data in enumerate(ROWS):
        for j, model in enumerate(("lcdm", "w0wa")):
            t0 = time.time()
            sim = Simulator(data, model)
            rng = np.random.default_rng(1000 + 10 * k + j)
            r = {"data": data, "model": model, "params": sim.params, "dof": sim.dof,
                 "n_data": sum(p.n for p in sim.parts.values())}
            r["C"] = check_c(sim)
            r["E"] = check_e(sim)
            r["F"] = check_f(sim)
            r["A"] = check_a(sim, rng)
            r["D"] = check_d(sim, rng)
            r["B"] = check_b(sim, rng)
            r["sims_per_s"] = timing(sim, rng)
            r["seconds"] = time.time() - t0
            r["pass"] = all(passes(r))
            results.append(r)
            print(f"{model:5s} {'+'.join(data):18s} N={sim.dof:5d}  A {r['A']['fast_max_abs']:.1e}/{r['A']['camb_max_abs']:.1e}"
                  f"  B {r['B']['own']['mean_minus_dof_in_se']:+.2f} p={r['B']['own']['ks_p']:.3f} | "
                  f"{r['B']['cobaya']['mean_minus_dof_in_se']:+.2f} p={r['B']['cobaya']['ks_p']:.3f}"
                  f"  D {r['D']['max_rel_diff']:.1e}  E {r['E']['chi2_simulator']:.4f} vs {r['E']['chi2_stage1_camb']:.4f}"
                  f"  F {r['F']['weight_outside']:.1e}  {r['sims_per_s']:,.0f}/s  {r['seconds']:.0f} s  "
                  f"{'pass' if r['pass'] else 'FAIL'}", flush=True)
            (OUT / "simulator_checks.json").write_text(json.dumps(results, indent=1))
    write_md(results)
    print(f"checks failed: {sum(not f for r in results for f in passes(r))}")


if __name__ == "__main__":
    main()
