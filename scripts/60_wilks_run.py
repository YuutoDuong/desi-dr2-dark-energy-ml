"""Stage 2d for one row: do DESI's significances survive in simulated LCDM universes?

Usage: python -I scripts/60_wilks_run.py <data,comma>
1. Simulate universes at the stage 1 LCDM best fit and fit both models to each on the GPU.
2. Check the fitter. If a check fails, the script stops there and no p-value is computed.
3. p-value of the real data's T = chi2(LCDM) - chi2(w0waCDM), against Wilks' rule.
4. ln B of every universe from the networks of 2c, and the exact value for some of them (grid, or evidence_cmb.Integral).
5. Diagnostics: other limits on w0 and wa, shifted LCDM truths.
Writes results/stage2/wilks/<data>/result.json and universes.npz.
"""
import importlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                      # worker processes are the parallelism
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

import paths  # noqa: E402
from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik import wilks as wk  # noqa: E402
from desi_lik.simulator import LN_CUT, Simulator  # noqa: E402

SEED, CHUNK, MODELS = 888, 1000, ("lcdm", "w0wa")
N, N_DIAG, N_SIM, N_MINUIT, N_NODES = 100_000, 50_000, 1000, 200, 10_000
N_EXACT, N_TOP, SETTING, SEEDS = 2000, 1000, "A", (1, 2, 3, 4)
LIMITS = {"real": 0.01, "simulator": 0.001, "lower": 0.01, "ks": 0.001}         # README.md, Agreement limits
OUT = (paths.TMP / "evidence_smoke" if ev.SMOKE else paths.RESULTS / "stage2") / "wilks"
if ev.SMOKE:
    N, N_DIAG, N_MINUIT, N_NODES, N_EXACT, N_TOP = 2000, 1000, 10, 200, 50, 20


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sigma(p):
    """Two-sided Gaussian N sigma of a p-value, DESI's eq. (22)."""
    return float(stats.norm.isf(p / 2))


def pvalue(T, t):
    """How often T >= t, with the 95% Clopper-Pearson interval."""
    n, k = len(T), int((T >= t).sum())
    p = (1 + k) / (1 + n)
    lo, hi = stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return {"n": n, "exceed": k, "p": p, "ci95": [float(lo), float(hi)], "sigma": sigma(p),
            "sigma_ci95": [sigma(hi), sigma(lo) if lo > 0 else None]}


def minuit_chi2(sim, theory, x, p0, model):
    """Lowest chi2 of one data set with iminuit on the simulator's likelihood. w0waCDM uses (w0, w0 + wa), so that the
    edge w0 + wa = 0 is a plain limit; outside DESI's wa range the distance is punished."""
    from iminuit import Minuit
    k, (box_w, box_wa) = theory.shared, wk.DESI_BOX

    def chi2(q):
        p, extra = np.concatenate([q[:k], [-1.0, 0.0]]), 0.0
        if model == "w0wa":
            wa = np.clip(q[k + 1] - q[k], *box_wa)
            p[k:], extra = (q[k], wa), 1e4 * (q[k + 1] - q[k] - wa) ** 2
        p = p if model == "w0wa" else p[:k]
        return float(sim.chi2(theory.theta(p, sim.params), x)["total"][0]) + extra

    best = np.inf
    starts = [p0[:k]] if model == "lcdm" else [np.append(p0[:k], w) for w in ((-1.0, -1.0), (-0.5, -2.0), (-1.05, -0.1))]
    for s in starts:
        m = Minuit(chi2, s)
        m.errors = list(np.abs(p0[:k]) * 0.01) + ([0.1, 0.1] if model == "w0wa" else [])
        m.limits = [(wk.OMM[0], wk.OMM[1]) if not theory.cmb and i == 0 else (0.5 * v, 2 * v) for i, v in enumerate(p0[:k])] \
            + ([box_w, (-6.0, -1e-9)] if model == "w0wa" else [])
        m.errordef, m.strategy = Minuit.LEAST_SQUARES, 1
        m.migrad(ncall=3000)
        best = min(best, m.fval)
    return best


def lowest_node(g, d, nb, batch=16):
    """Lowest chi2 of each data set over the nodes of the 2c grid, with h r_d at its best value for every node."""
    gb, gs = (torch.as_tensor(v, device="cuda") for v in (g[:, :nb], g[:, nb:]))
    a, half = (gb * gb).sum(1), 0.5 * (gs * gs).sum(1)
    out = []
    for i in range(0, len(d), batch):
        di = torch.as_tensor(d[i:i + batch], device="cuda")
        y, z = di[:, :nb], di[:, nb:-1]
        score = (gb @ y.float().T).pow_(2).div_(2 * a[:, None])
        if gs.shape[1]:
            score += gs @ z.float().T
            score -= half[:, None]
        k = score.argmax(0)                                # float32 finds the node, float64 scores it
        b, s = gb[k].double(), gs[k].double()
        out.append(((y * y).sum(1) - (b * y).sum(1) ** 2 / (b * b).sum(1) + ((z - s) ** 2).sum(1) + di[:, -1]).cpu().numpy())
    return np.concatenate(out)


def main():
    data = sys.argv[1].split(",")
    tag, t0 = "_".join(data), time.time()
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    sims = {m: Simulator(data, m) for m in MODELS}
    theory, cmb = wk.Theory(sims["w0wa"]), sims["w0wa"].cmb
    stage1 = {m: json.loads((paths.RESULTS / "stage1" / m / tag / "bestfit.json").read_text())["best"] for m in MODELS}
    p0, k = theory.point(stage1["lcdm"]["best"]), theory.shared
    start = torch.as_tensor(p0)[None]

    # LCDM truths 2 sigma away along the direction the data constrain least
    J = wk.jacobian(wk.at_w(theory), start[:, :k])[1][0].numpy()
    cov = np.linalg.inv(J.T @ J)
    sd = np.sqrt(np.diag(cov))
    val, vec = np.linalg.eigh(cov / np.outer(sd, sd))
    shift = np.append(2 * np.sqrt(val[-1]) * vec[:, -1] * sd, [0.0, 0.0])
    truths = {"base": (p0, N), "plus": (p0 + shift, N_DIAG), "minus": (p0 - shift, N_DIAG)}

    # everything that needs worker processes, before the GPU is touched (they are forked)
    trained, nets = paths.RESULTS / "stage2" / "evidence" / tag, None
    if (trained / "result.json").exists():
        refs, nets = json.loads((trained / "result.json").read_text()), ev.Networks(sims, trained / "nets", SETTING, SEEDS)
    if not cmb:
        gd = ev.GridData(sims)
        grid = {"lcdm": ev.Grid(sims["lcdm"], gd, d_omm=1e-4), "w0wa": ev.Grid(sims["w0wa"], gd)}
        g = {"lcdm": grid["lcdm"].predictions(), "w0wa": grid["w0wa"].predictions(paths.ROOT / "data" / "sims" / f"grid_{tag}_w0wa.npy")}
    mean = {name: sims["lcdm"].predict(theory.theta(p[:k], sims["lcdm"].params)) for name, (p, _) in truths.items()}

    def simulate(task):
        name, seed, raw = task
        x = {part: mean[name][part] + e for part, e in sims["lcdm"].noise(np.random.default_rng(seed), CHUNK).items()}
        more = name == "base" and not cmb
        return (*theory.reduce(x), nets.reduce(x) if more else None, gd.data(x) if more else None, x if raw else None)

    seeds = iter(np.random.SeedSequence([SEED] + [ord(c) for c in tag]).spawn((N + 2 * N_DIAG) // CHUNK))
    tasks = [(name, next(seeds), name == "base" and i == 0) for name, (_, n) in truths.items() for i in range(n // CHUNK)]
    made = ev.parallel(simulate, tasks)
    ys = {name: np.concatenate([m[0] for t, m in zip(tasks, made) if t[0] == name]) for name in truths}
    rest = np.concatenate([m[1] for t, m in zip(tasks, made) if t[0] == "base"])
    raw = made[0][4]
    if not cmb:
        proj, dat = (np.concatenate([m[i] for t, m in zip(tasks, made) if t[0] == "base"]) for i in (2, 3))
    else:
        proj = dat = ys["base"]                            # networks and integral both start from the whitened numbers
    log(f"{tag}: {sum(len(y) for y in ys.values())} universes, {ys['base'].shape[1]} numbers each, {time.time() - t0:.0f} s")
    minuit = np.array(ev.parallel(lambda t: minuit_chi2(sims[t[1]], theory, {name: v[t[0]] for name, v in raw.items()}, p0, t[1]),
                                  [(i, m) for m in MODELS for i in range(N_MINUIT)])).reshape(2, -1)
    log(f"iminuit on {N_MINUIT} universes and both models, {time.time() - t0:.0f} s")

    # fits
    theory.to("cuda")
    y_real, rest_real = theory.reduce(sims["lcdm"].observed())
    real = {m: wk.fit(theory, y_real, p0, m) for m in MODELS}
    t_real = float(real["lcdm"]["chi2"][0] - real["w0wa"]["chi2"][0])
    fits = {m: wk.fit(theory, ys["base"], p0, m) for m in MODELS}
    T = fits["lcdm"]["chi2"] - fits["w0wa"]["chi2"]
    log(f"both models fitted to {N} universes, {time.time() - t0:.0f} s; stopped before convergence: "
        f"{[int((~fits[m]['converged']).sum()) for m in MODELS]}")

    # checks of the fitter
    res = {"data": data, "n": N, "T_real": t_real, "truth": dict(zip(sims["lcdm"].params, theory.theta(p0[:k], sims["lcdm"].params)[0].tolist())),
           "real_fit": {m: {"chi2": float(real[m]["chi2"][0] + rest_real[0]), "chi2_stage1": stage1[m]["chi2"]} for m in MODELS}}
    t_s1 = stage1["lcdm"]["chi2"] - stage1["w0wa"]["chi2"]
    c = res["checks"] = {"real": {"T": t_real, "T_stage1": t_s1, "pass": abs(t_real - t_s1) <= LIMITS["real"]}}
    point = {m: theory.theta(fits[m]["p"][:N_SIM, :k + 2 * (m == "w0wa")], sims[m].params) for m in MODELS}
    off = {m: np.abs(sims[m].chi2(point[m], raw)["total"] - fits[m]["chi2"][:N_SIM] - rest[:N_SIM]) for m in MODELS}
    c["simulator"] = {"max": {m: float(v.max()) for m, v in off.items()}, "pass": max(v.max() for v in off.values()) <= LIMITS["simulator"]}
    above = np.array([fits[m]["chi2"][:N_MINUIT] + rest[:N_MINUIT] for m in MODELS]) - minuit
    c["minuit"] = {"fit_above_minuit_max": float(above.max()), "minuit_above_fit_by_0.01": int((above < -0.01).sum()), "n": int(above.size),
                   "pass": above.max() <= LIMITS["lower"]}
    if not cmb:
        node = lowest_node(g["w0wa"], dat[:N_NODES], gd.nb)
        above = fits["w0wa"]["chi2"][:N_NODES] + rest[:N_NODES] - node
        c["grid_nodes"] = {"nodes": len(g["w0wa"]), "n": len(node), "fit_above_node_max": float(above.max()),
                           "node_above_fit_median": float(np.median(-above)), "pass": above.max() <= LIMITS["lower"]}
        torch.cuda.empty_cache()
    val, J = wk.jacobian(theory, start.to("cuda"))
    q = torch.linalg.qr(J[0])[0][:, k:].cpu().numpy()      # what w0 and wa add to the shared parameters
    T_lin = (((ys["base"] - val.cpu().numpy()) @ q) ** 2).sum(1)
    ks = stats.kstest(T_lin, stats.chi2(2).cdf)
    c["linear"] = {"ks": float(ks.statistic), "ks_p": float(ks.pvalue), "pass": ks.pvalue > LIMITS["ks"]}
    for name, v in c.items():
        log(f"check {name}: {'pass' if v['pass'] else 'MISS'}  " + ", ".join(f"{a} {b}" for a, b in v.items() if a != "pass"))
    save = {"T": T, "T_lin": T_lin, "p_lcdm": fits["lcdm"]["p"][:, :k], "p_w0wa": fits["w0wa"]["p"], "chi2_w0wa": fits["w0wa"]["chi2"] + rest}

    def finish():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()))
        np.savez_compressed(out / "universes.npz", **{a: np.asarray(v, dtype=np.float32) for a, v in save.items()})

    if not all(v["pass"] for v in c.values()):
        finish()
        raise SystemExit("a check of the fitter failed: no p-value computed")

    # the answer
    p_w = float(stats.chi2(2).sf(t_real))
    res["wilks"] = {"p": p_w, "sigma": sigma(p_w)}
    res["simulated"] = pvalue(T, t_real)
    res["holds"] = abs(res["simulated"]["sigma"] - res["wilks"]["sigma"]) <= 0.1
    res["distribution"] = {"mean": float(T.mean()), "ks": float(stats.kstest(T, stats.chi2(2).cdf).statistic),
                           "quantiles": {str(a): [float(np.quantile(T, a)), float(stats.chi2(2).ppf(a))] for a in (0.5, 0.9, 0.95, 0.99, 0.999)},
                           "on_edge": dict(zip(fits["w0wa"]["names"], fits["w0wa"]["edge"].mean(0).tolist()))}
    s, w = res["simulated"], res["wilks"]
    log(f"T of the real data {t_real:.3f}: Wilks p {w['p']:.5f} ({w['sigma']:.2f} sigma), simulated p {s['p']:.5f} [{s['ci95'][0]:.5f}, "
        f"{s['ci95'][1]:.5f}] ({s['sigma']:.2f} sigma), {s['exceed']} universes: {'holds' if res['holds'] else 'DOES NOT HOLD'}")
    d = res["distribution"]
    log(f"T over the universes: mean {d['mean']:.3f} (2 expected), KS distance {d['ks']:.4f}, quantiles against chi2: "
        + ", ".join(f"{a}: {b[0]:.2f}/{b[1]:.2f}" for a, b in d["quantiles"].items()))
    log("share of best fits on an edge: " + ", ".join(f"{a} {b:.4f}" for a, b in d["on_edge"].items() if b > 0))
    if tag == "bao":
        res["ong"] = {"T": 4.7, "theirs": 0.066, **pvalue(T, 4.7)}
        res["ong"]["pass"] = abs(res["ong"]["p"] - 0.066) <= 0.01
        log(f"Ong et al. at T = 4.7: p 0.066, here {res['ong']['p']:.4f}: {'pass' if res['ong']['pass'] else 'MISS'}")
    finish()

    if nets:
        # ln B of every universe from the networks, and the exact value for the first ones and those with the largest T
        nets.to("cuda")
        lnb, lnb_real = nets(proj).mean(0) + LN_CUT, float(nets(nets.reduce(sims["lcdm"].observed())).mean()) + LN_CUT
        pick = np.union1d(np.arange(N_EXACT), np.argsort(T)[-N_TOP:])
        if cmb:
            lnz = dict(zip(MODELS, ec.integral(sims["w0wa"], h=0.1, halvings=4)(dat[pick], log=log)["lnz"].T))
        else:
            if refs.get("thinned_grid", {}).get("used"):   # the DESI-alone pilot of 2c did not record this: full grid
                grid["w0wa"], g["w0wa"] = grid["w0wa"].thinned(g["w0wa"])
            lnz = {m: grid[m].lnz(g[m], dat[pick])[:, 0] for m in MODELS}
        exact = lnz["w0wa"] - lnz["lcdm"] + LN_CUT
        a = importlib.import_module("53_evidence_eval").agreement(lnb[pick], exact)
        res["lnb"] = {"real_net": lnb_real, "real_grid": refs["real"]["grid_stage1_prior"], "agreement": a,
                      "pass": a["rms"] <= 0.3 and 0.9 <= a["slope"] <= 1.1, "p_net": pvalue(lnb, lnb_real),
                      "share_positive": float((lnb > 0).mean()), "quantiles": np.quantile(lnb, [0.025, 0.16, 0.5, 0.84, 0.975]).tolist()}
        top = np.argsort(T)[-N_TOP:]
        res["lnb"]["agreement_top"] = float(np.sqrt(np.mean((lnb[top] - exact[np.searchsorted(pick, top)]) ** 2)))
        save.update(lnb=lnb, exact_index=pick, exact=exact)
        log(f"ln B, networks against the exact values on {len(pick)} universes: rms {a['rms']:.3f}, slope {a['slope']:.3f}, {a['n']} with |ln B| <= 5 -> "
            f"{'pass' if res['lnb']['pass'] else 'MISS'}; on the {N_TOP} largest T: rms {res['lnb']['agreement_top']:.3f}")
        log(f"real data ln B {lnb_real:+.3f}: a LCDM universe reaches it with p {res['lnb']['p_net']['p']:.5f} ({res['lnb']['p_net']['sigma']:.2f} sigma); "
            f"ln B > 0 in {100 * res['lnb']['share_positive']:.2f}% of the universes")
        finish()

    # diagnostics
    res["diagnostics"], own = {}, fits["w0wa"]["p"][:N_DIAG]
    for name, kw in {"wide": dict(box=wk.DES_BOX), "open": dict(box=wk.DES_BOX, sum_negative=False)}.items():
        if name == "open" and cmb:
            continue                                       # FastBG has no early universe where w0 + wa > 0
        r = wk.fit(theory, ys["base"][:N_DIAG], p0, own=own, **kw)
        own, rr = r["p"], wk.fit(theory, y_real, p0, own=real["w0wa"]["p"], **kw)
        tr = float(real["lcdm"]["chi2"][0] - rr["chi2"][0])
        save[f"T_{name}"] = fits["lcdm"]["chi2"][:N_DIAG] - r["chi2"]
        res["diagnostics"][name] = {"T_real": tr, "wilks_p": float(stats.chi2(2).sf(tr)), "same_T": pvalue(save[f"T_{name}"], t_real),
                                    **pvalue(save[f"T_{name}"], tr), "on_edge": dict(zip(r["names"], r["edge"].mean(0).tolist())),
                                    "best_fit_real": theory.theta(rr["p"], sims["w0wa"].params)[0].tolist()}
    for name in ("plus", "minus"):
        f = {m: wk.fit(theory, ys[name], truths[name][0], m) for m in MODELS}
        save[f"T_{name}"] = f["lcdm"]["chi2"] - f["w0wa"]["chi2"]
        res["diagnostics"][name] = {"truth": theory.theta(truths[name][0][:k], sims["lcdm"].params)[0].tolist(), **pvalue(save[f"T_{name}"], t_real)}
    res["diagnostics"]["same_universes"] = pvalue(T[:N_DIAG], t_real)
    for name, v in res["diagnostics"].items():
        log(f"diagnostic {name}: p {v['p']:.5f} [{v['ci95'][0]:.5f}, {v['ci95'][1]:.5f}] ({v['sigma']:.2f} sigma)"
            + (f", T of the real data {v['T_real']:.3f}" if "T_real" in v else ""))
    res["seconds"] = time.time() - t0
    finish()
    log(f"done in {res['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
