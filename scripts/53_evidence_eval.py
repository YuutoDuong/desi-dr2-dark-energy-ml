"""Stage 2c: the final evidence networks against exact ln B (criteria: README.md, Agreement limits).

Usage: python -I scripts/53_evidence_eval.py <data,comma> <setting>
Needs nets/<setting>_s1..4.pt (52), the simulations' basis (51), and grid.json and reference.json (50). Writes
results/stage2/evidence/<data>/result.json and fresh_sims.npz (network and grid ln B of the diagnostic simulations).
"""
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik import npe  # noqa: E402
from desi_lik.simulator import LN_CUT, Simulator  # noqa: E402

SEEDS, LIMIT = (1, 2, 3, 4), 5.0
N_CAL, N_GRID, N_BEST, BINS, CHUNK = 100_000, 10_000, 2_500, 10, 5_000       # sizes per model
N_GRID_CMB, FLOOR = 5_000, -60.0              # the CMB-prior row: fewer exact values, none for w0waCDM if ln Z(LCDM) < FLOOR
MODELS = ("lcdm", "w0wa")
STEPS = {"lcdm": {"d_omm": 1e-4}, "w0wa": {}}
if ev.SMOKE:
    SEEDS, N_CAL, N_GRID, N_GRID_CMB, N_BEST, CHUNK = (1, 2), 2_000, 100, 100, 50, 1_000
    STEPS = {"lcdm": {"d_omm": 1e-3}, "w0wa": {"d_omm": 0.01, "h": 0.05}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def agreement(net, exact):
    """RMS difference, mean difference and least-squares slope of net on exact, over abs(exact) <= LIMIT (NaN = not
    computed, left out)."""
    use = np.abs(exact) <= LIMIT
    d = net[use] - exact[use]
    return {"n": int(use.sum()), "rms": float(np.sqrt(np.mean(d ** 2))), "mean_diff": float(d.mean()),
            "max_abs_diff": float(np.abs(d).max()), "slope": float(np.polyfit(exact[use], net[use], 1)[0]),
            "correlation": float(np.corrcoef(exact[use], net[use])[0, 1])}


def calibration(lnb, label):
    """Fraction of w0waCDM against the mean predicted probability in ten equal bins of probability."""
    p = 1 / (1 + np.exp(-lnb))
    k = np.minimum((p * BINS).astype(int), BINS - 1)
    cnt = np.bincount(k, minlength=BINS)
    mean_p = np.bincount(k, weights=p, minlength=BINS) / cnt
    frac = np.bincount(k, weights=label, minlength=BINS) / cnt
    return {"count": cnt.tolist(), "mean_p": mean_p.tolist(), "fraction": frac.tolist(),
            "error": np.sqrt(mean_p * (1 - mean_p) / cnt).tolist(), "max_dev": float(np.abs(frac - mean_p).max())}


def main():
    data, setting = sys.argv[1].split(","), sys.argv[2]
    tag, dev, t0 = "_".join(data), torch.device("cuda"), time.time()
    out = ev.OUT / tag
    ref = json.loads((out / "reference.json").read_text())
    if not ref["agreement"]["pass"] and not ev.SMOKE:
        raise SystemExit("the two exact methods disagree: repair the reference first")
    sims, cmb = {m: Simulator(data, m) for m in MODELS}, "cmbprior" in data
    lnb_net = ev.Networks(sims, out / "nets", setting, SEEDS)       # (networks, N) ln B of data vectors reduced by project
    project = lnb_net.reduce
    if not cmb:
        gd = ev.GridData(sims)
    n_grid = N_GRID_CMB if cmb else N_GRID

    # fresh simulations with the simulator's own noise, reduced to what the networks and the exact integral need; made
    # before the GPU is touched, because the worker processes are forked
    def fresh(task):
        m, n, seed, keep, theta = task
        rng = np.random.default_rng(seed)
        theta = sims[m].sample_prior(rng, n) if theta is None else np.repeat(theta[None], n, 0)
        x = sims[m].simulate(theta, rng)
        p = project(x)
        return p, (p if cmb else gd.data(x)) if keep else None

    seeds = iter(np.random.SeedSequence(10_777).spawn(10_000))
    fits = {m: npe.fit_map(sims[m], sims[m].observed(), np.random.default_rng(0)) for m in MODELS}
    tasks = [("prior", (m, CHUNK, next(seeds), i < n_grid, None)) for m in MODELS for i in range(0, N_CAL, CHUNK)]
    tasks += [(m, (m, N_BEST, next(seeds), True, fits[m][0])) for m in MODELS]
    made = ev.parallel(fresh, [t for _, t in tasks])
    log(f"{2 * N_CAL + 2 * N_BEST} fresh simulations, {time.time() - t0:.0f} s")
    lnb_net.to(dev)
    res = {"data": data, "setting": {"name": setting, **lnb_net.setting}, "seeds": SEEDS, "inputs": lnb_net.k}

    # criterion 1: the test sets against nested sampling
    sets = np.load(out / "test_sets.npz")
    xs = {name: sets[f"x_{name}"] for name in sims["lcdm"].parts}
    exact = np.array(ref["lnb_nautilus"], dtype=float)
    each = lnb_net(project(xs))
    lnb = each.mean(0)
    a = agreement(lnb, exact)
    res["test_sets"] = {**a, "lnb_net": lnb.tolist(), "pass_rms": a["rms"] <= 0.3, "pass_slope": 0.9 <= a["slope"] <= 1.1,
                        "each": [agreement(e, exact) for e in each]}
    log(f"test sets, {a['n']} with |ln B| <= 5: rms {a['rms']:.3f} ({'pass' if a['rms'] <= 0.3 else 'MISS'}), slope "
        f"{a['slope']:.3f} ({'pass' if 0.9 <= a['slope'] <= 1.1 else 'MISS'}), mean {a['mean_diff']:+.3f}, max {a['max_abs_diff']:.3f}")
    log("each network alone, rms / slope: " + ", ".join(f"{e['rms']:.3f} / {e['slope']:.3f}" for e in res["test_sets"]["each"]))

    # criterion 2: the real data against stage 1
    real = lnb_net(project(sims["lcdm"].observed()))[:, 0]
    r, limit = ref["real"], 0.3 + ref["real"]["stage1_sd"]
    d = float(real.mean() + LN_CUT - r["stage1_mean"])
    res["real"] = {"lnb_simulation_prior": float(real.mean()), "lnb_stage1_prior": float(real.mean() + LN_CUT),
                   "each_stage1_prior": (real + LN_CUT).tolist(), "stage1": r["stage1_mean"], "stage1_sd": r["stage1_sd"],
                   "grid_stage1_prior": r["grid_stage1_prior"], "diff": d, "limit": limit, "pass": abs(d) <= limit}
    log(f"real data: network {real.mean() + LN_CUT:+.3f} (each {np.round(real + LN_CUT, 3).tolist()}), stage 1 {r['stage1_mean']:+.3f} "
        f"+- {r['stage1_sd']:.3f}, grid {r['grid_stage1_prior']:+.3f}: {'pass' if abs(d) <= limit else 'MISS'}")

    # criterion 3: calibration on the fresh simulations from the prior
    prior = {m: [v for (kind, t), v in zip(tasks, made) if kind == "prior" and t[0] == m] for m in MODELS}
    cal = calibration(lnb_net(np.concatenate([v[0] for m in MODELS for v in prior[m]])).mean(0), np.repeat([0.0, 1.0], N_CAL))
    res["calibration"] = {**cal, "pass": cal["max_dev"] <= 0.05}
    log(f"calibration, {2 * N_CAL} simulations: largest deviation {cal['max_dev']:.4f} ({'pass' if cal['max_dev'] <= 0.05 else 'MISS'})")

    # diagnostics: fresh simulations scored exactly, over the prior and at the best fits to the real data. For speed the
    # grid is thinned to every second node in w0 and wa (the lattice of the CMB-prior row starts with twice the step), unless
    # that moves the test sets by more than 0.01.
    near = np.abs(np.array(ref["lnb_grid"])) <= LIMIT
    if cmb:
        coarse = ec.integral(sims["w0wa"], h=0.1, halvings=4)

        def exact_lnb(y):
            r = coarse(y, floor=FLOOR, log=log)
            return np.where(np.isnan(r["lnz"][:, 1]), np.inf, r["lnz"][:, 1] - r["lnz"][:, 0]), r["halving"]

        again = project(xs)[near]
    else:
        grid = {m: ev.Grid(sims[m], gd, **STEPS[m]) for m in MODELS}
        g = {"lcdm": grid["lcdm"].predictions(), "w0wa": grid["w0wa"].predictions(ev.SIMS / f"grid_{tag}_w0wa.npy")}
        full = grid["w0wa"], g["w0wa"]
        grid["w0wa"], g["w0wa"] = grid["w0wa"].thinned(g["w0wa"])

        def exact_lnb(d):
            z = {m: grid[m].lnz(g[m], d) for m in MODELS}
            b = z["w0wa"] - z["lcdm"]
            return b[:, 0], np.abs(b[:, 0] - b[:, 1])

        again = gd.data(xs)[near]
    shift = np.abs(exact_lnb(again)[0] - np.array(ref["lnb_grid"])[near]).max()
    if shift > 0.01 and cmb:
        coarse = ec.integral(sims["w0wa"])
    elif shift > 0.01:
        grid["w0wa"], g["w0wa"] = full
    res["thinned_grid"] = {"max_shift": float(shift), "used": bool(shift <= 0.01)}
    log(f"coarser integral against the reference, {near.sum()} test sets: max {shift:.4f}; {'used' if shift <= 0.01 else 'the finer one used instead'}")

    ex, halving = exact_lnb(np.concatenate([v[1] for m in MODELS for v in prior[m] if v[1] is not None]))
    lab = np.repeat([0.0, 1.0], len(ex) // 2)
    nt = lnb_net(np.concatenate([v[0] for m in MODELS for v in prior[m] if v[1] is not None])).mean(0)
    inside = np.abs(ex) <= LIMIT
    log(f"exact values for {len(ex)} fresh simulations, {(time.time() - t0) / 60:.1f} min so far; with |ln B| <= 5: {inside.sum()}")
    ce = lambda b: float(np.mean(np.logaddexp(0, np.where(lab == 1, -b, b))))  # noqa: E731
    bins = []
    for lo in range(-6, 8):
        k = (ex >= lo) & (ex < lo + 1)
        if k.sum() >= 20:
            bins.append({"lo": lo, "n": int(k.sum()), "mean_diff": float((nt - ex)[k].mean()),
                         "rms": float(np.sqrt(np.mean((nt - ex)[k] ** 2)))})
    res["fresh"] = {**agreement(nt, ex), "cross_entropy_net": ce(nt), "cross_entropy_exact": ce(ex), "bins": bins,
                    "grid_halving_max": float(halving[inside].max())}
    f = res["fresh"]
    log(f"fresh simulations: rms {f['rms']:.3f}, slope {f['slope']:.3f}, mean {f['mean_diff']:+.3f}; cross-entropy network "
        f"{f['cross_entropy_net']:.5f}, exact {f['cross_entropy_exact']:.5f}")
    for b in bins:
        log(f"  ln B {b['lo']:+d} to {b['lo'] + 1:+d}: {b['n']:5d} sets, mean {b['mean_diff']:+.3f}, rms {b['rms']:.3f}")

    keep = {"prior_net": nt, "prior_exact": ex, "prior_label": lab}
    res["at_best_fit"] = {}
    for m, (p, dat) in zip(MODELS, made[-2:]):
        th, chi2 = fits[m]
        ex_b, nt_b = exact_lnb(dat)[0], lnb_net(p).mean(0)
        res["at_best_fit"][m] = {"theta": dict(zip(sims[m].params, th.tolist())), "chi2": chi2, **agreement(nt_b, ex_b),
                                 "exact_quantiles": np.quantile(ex_b, [0.025, 0.16, 0.5, 0.84, 0.975]).tolist()}
        keep[f"best_{m}_net"], keep[f"best_{m}_exact"] = nt_b, ex_b
        b = res["at_best_fit"][m]
        log(f"simulations at the {m} best fit: {b['n']} of {len(ex_b)} inside, rms {b['rms']:.3f}, slope {b['slope']:.3f}, mean {b['mean_diff']:+.3f}")
    np.savez(out / "fresh_sims.npz", **keep)

    res["pass"] = bool(res["test_sets"]["pass_rms"] and res["test_sets"]["pass_slope"] and res["real"]["pass"]
                       and res["calibration"]["pass"])
    res["seconds"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()))
    log(f"evaluation done in {res['seconds'] / 60:.1f} min: {'all pass' if res['pass'] else 'MISSES'}")


if __name__ == "__main__":
    main()
