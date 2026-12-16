"""Stage 2c: exact ln B of the 200 simulated test sets, by direct integration and by nested sampling.

Usage: python -I scripts/50_evidence_reference.py <data,comma> <grid|sets|check>
grid: draws the test sets (100 per model, seed 777: simulation prior and the simulator's own noise) and integrates both
models for them and for the real data: on the grid, or in the CMB-prior row with evidence_cmb.Integral.
sets: nautilus for both models on every set whose integral ln B lies within +-6 (a set further out cannot enter the
|ln B| <= 5 test); finished runs are kept in nautilus.jsonl, so a stopped run resumes. In the CMB-prior row the likelihood
is the torch theory, with two runs per set, and ten of the sets and the real data also get the simulator's own likelihood.
check: the agreement of the two (limit: within 0.05) and the real data against stage 1.
Writes results/stage2/evidence/<data>/: test_sets.npz, grid.json, nautilus.jsonl, reference.json.
(The DESI-alone pilot of 2026-12-13 ran nautilus on all 200 sets, before the grid.)
"""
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

import paths  # noqa: E402
from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik import wilks as wk  # noqa: E402
from desi_lik.simulator import LN_CUT, Simulator  # noqa: E402

SEED, N_EACH, TOL, REACH = 777, 100, 0.05, 6.0
MODELS = ("lcdm", "w0wa")
STEPS = {"lcdm": {}, "w0wa": {}}              # the Grid defaults
NAUTILUS = {}
if ev.SMOKE:
    N_EACH, STEPS, NAUTILUS = 4, {"lcdm": {"d_omm": 1e-3}, "w0wa": {"d_omm": 0.01, "h": 0.05}}, {"n_live": 200, "n_eff": 500}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def test_sets(sims, path):
    if path.exists():
        return dict(np.load(path))
    rng = np.random.default_rng(SEED)
    out = {"label": np.repeat([0, 1], N_EACH)}
    xs = {name: [] for name in sims["lcdm"].parts}
    for m in MODELS:
        theta = sims[m].sample_prior(rng, N_EACH)
        x = sims[m].simulate(theta, rng)
        out[f"theta_{m}"] = theta
        for name in xs:
            xs[name].append(x[name])
    out.update({f"x_{name}": np.concatenate(v) for name, v in xs.items()})
    np.savez(path, **out)
    return out


def main():
    data, mode = sys.argv[1].split(","), sys.argv[2]
    tag, cmb = "_".join(data), "cmbprior" in data
    out = ev.OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    sims = {m: Simulator(data, m) for m in MODELS}
    sets, obs = test_sets(sims, out / "test_sets.npz"), sims["lcdm"].observed()
    n = len(sets["label"])
    xs = {name: np.vstack([sets[f"x_{name}"], obs[name]]) for name in sims["lcdm"].parts}      # the real data last, as set n
    if cmb:
        theory = wk.Theory(sims["w0wa"])
        y = theory.reduce(xs)[0]
    # nautilus runs: (set, model, seed, whose likelihood)
    own, seeds = "torch" if cmb else "simulator", (1, 2) if cmb else (1,)
    jl = out / "nautilus.jsonl"
    done = {(r["set"], r["model"], r.get("seed", 1), r.get("likelihood", "simulator")): r["lnz"]
            for r in map(json.loads, jl.read_text().splitlines())} if jl.exists() else {}

    if mode == "grid":
        if cmb:
            t0 = time.time()
            r = ec.integral(sims["w0wa"])(y)
            lnz, halving, err, directions = dict(zip(MODELS, r["lnz"].T)), r["halving"], r["err"].max(1), 0
            log(f"integral for {n + 1} data sets in {time.time() - t0:.0f} s")
        else:
            gd = ev.GridData(sims)
            d, both = gd.data(xs), {}
            for m in MODELS:
                grid, t0 = ev.Grid(sims[m], gd, **STEPS[m]), time.time()
                g = grid.predictions(ev.SIMS / f"grid_{tag}_{m}.npy")
                log(f"{m}: {g.shape[0]} grid nodes, {gd.nb} BAO numbers and {gd.ks} supernova directions, {(time.time() - t0) / 60:.1f} min")
                both[m] = grid.lnz(g, d)
            lnz, directions = {m: v[:, 0] for m, v in both.items()}, gd.ks
            coarse = both["w0wa"][:, 1] - both["lcdm"][:, 1]
            halving, err = np.abs(lnz["w0wa"] - lnz["lcdm"] - coarse), np.zeros(n + 1)
        lnb = lnz["w0wa"] - lnz["lcdm"]
        near = np.append(np.abs(lnb[:-1]) <= REACH, True)
        (out / "grid.json").write_text(json.dumps(
            {"lnz": {m: v.tolist() for m, v in lnz.items()}, "lnb": lnb.tolist(), "halving": halving.tolist(), "err": err.tolist(),
             "supernova_directions": directions, "order": "test sets, then the real data"}, indent=1))
        log(f"ln B within +-{REACH:.0f}: {near.sum() - 1} of {n} sets; largest sampling error there {err[near].max():.4f}, largest change with the last "
            f"halving {halving[near].max():.4f}; real data {lnb[-1] + LN_CUT:+.3f} with the stage 1 prior")
        if err[near].max() > 0.01:
            raise SystemExit("the integral needs more draws")
        return

    grid = json.loads((out / "grid.json").read_text())
    lnb = np.array(grid["lnb"])
    near = [i for i in range(n) if abs(lnb[i]) <= REACH]
    if ev.SMOKE:
        near = near[:2]
    some = [near[k] for k in np.unique(np.linspace(0, len(near) - 1, 10).round().astype(int))] + [n] if cmb else []
    if mode == "sets":
        todo = [(i, m, 1, "simulator") for m in reversed(MODELS) for i in some] \
            + [(i, m, s, own) for m in reversed(MODELS) for i in near + [n] * cmb for s in seeds]
        todo = [t for t in todo if t not in done]
        log(f"{len(near)} sets within reach, {len(done)} nautilus runs done, {len(todo)} to do")
        t0 = time.time()

        def run(task):
            (i, m, seed, whose), t, chi2 = task, time.time(), None
            if whose == "torch":
                yi = torch.as_tensor(y[i])
                chi2 = lambda theta: ((yi - theory(torch.as_tensor(ec.points(theta, sims[m].params)))) ** 2).sum(1).numpy()  # noqa: E731
            return ev.nautilus_lnz(sims[m], {name: v[i] for name, v in xs.items()}, seed=seed, chi2=chi2, **NAUTILUS), round(time.time() - t, 1)

        with open(jl, "a") as f:
            for (i, m, seed, whose), (lnz, seconds) in ev.as_completed(run, todo):
                f.write(json.dumps({"set": i, "model": m, "lnz": lnz, "seconds": seconds, "seed": seed, "likelihood": whose}) + "\n")
                f.flush()
        log(f"nautilus runs finished in {(time.time() - t0) / 60:.1f} min")
        return
    if mode != "check":
        raise ValueError(mode)

    missing = [(i, m, s) for i in near for m in MODELS for s in seeds if (i, m, s, own) not in done]
    if missing:
        raise SystemExit(f"nautilus runs missing: {missing}")

    def nested(i, m, whose=own):
        """ln Z of one set, the mean of the runs."""
        return float(np.mean([z for (j, k, _, w), z in done.items() if (j, k, w) == (i, m, whose)]))

    both = [i for i in range(n) if all((i, m, s, own) in done for m in MODELS for s in seeds)]
    ns = np.full(n, np.nan)
    ns[both] = [nested(i, "w0wa") - nested(i, "lcdm") for i in both]
    diff, inside = (ns - lnb[:-1])[both], np.abs(ns[both]) <= 5
    each = {m: float(np.abs([nested(i, m) - grid["lnz"][m][i] for i in both]).max()) for m in MODELS}
    halving = np.array(grid["halving"])
    s1 = list(json.loads((paths.RESULTS / "stage1" / f"row_{tag}.json").read_text())["lnB"].values())
    res = {"data": data, "seed": SEED, "label": sets["label"].tolist(), "lnb_nautilus": [None if np.isnan(v) else v for v in ns.tolist()],
           "lnb_grid": lnb[:-1].tolist(), "grid_halving": halving[:-1].tolist(),
           "real": {"stage1_runs": s1, "stage1_mean": float(np.mean(s1)), "stage1_sd": float(np.std(s1, ddof=1)),
                    "grid_simulation_prior": float(lnb[-1]), "grid_stage1_prior": float(lnb[-1] + LN_CUT), "grid_halving": float(halving[-1])},
           "n_sampled": len(both), "n_inside": int(inside.sum()),
           "agreement": {"max_abs_inside": float(np.abs(diff[inside]).max()), "rms_inside": float(np.sqrt(np.mean(diff[inside] ** 2))),
                         "max_abs_all": float(np.abs(diff).max()), "max_abs_lnz": each,
                         "max_grid_halving_inside": float(halving[both][inside].max()), "pass": bool(np.abs(diff).max() <= TOL)}}
    a, lab = res["agreement"], sets["label"][both][inside]
    log(f"nested sampling on {len(both)} of {n} sets; ln B inside +-5: {inside.sum()} ({(lab == 0).sum()} LCDM, {(lab == 1).sum()} w0waCDM)")
    log(f"nautilus - integral: rms {a['rms_inside']:.4f}, max {a['max_abs_inside']:.4f} inside, max {a['max_abs_all']:.4f} over all sampled sets "
        f"-> {'pass' if a['pass'] else 'MISS'}; ln Z of one model: max {max(each.values()):.4f}")
    log(f"integral, change with the last halving of the steps: max {a['max_grid_halving_inside']:.4f} inside")
    r = res["real"]
    log(f"real data: integral {r['grid_stage1_prior']:.3f} with the stage 1 prior; stage 1 {r['stage1_mean']:.3f} +- {r['stage1_sd']:.3f}")
    if cmb:
        o = {m: np.array([nested(i, m, "simulator") - grid["lnz"][m][i] for i in some]) for m in MODELS}
        r["nested_stage1_prior"] = {w: nested(n, "w0wa", w) - nested(n, "lcdm", w) + LN_CUT for w in ("torch", "simulator")}
        a["own_likelihood"] = {"sets": some, "max_abs_lnz": {m: float(np.abs(v).max()) for m, v in o.items()}, "max_abs_lnb": float(np.abs(o["w0wa"] - o["lcdm"]).max())}
        log(f"with the simulator's own likelihood, {len(some)} data sets: ln B within {a['own_likelihood']['max_abs_lnb']:.4f} of the integral, each ln Z within "
            f"{max(a['own_likelihood']['max_abs_lnz'].values()):.4f}; real data " + ", ".join(f"{w} {v:+.3f}" for w, v in r["nested_stage1_prior"].items()))
    (out / "reference.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
