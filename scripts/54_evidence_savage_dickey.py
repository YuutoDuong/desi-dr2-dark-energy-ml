"""Stage 2c diagnostic: ln B read off the stage 2b posterior networks (Savage-Dickey ratio).

LCDM is w0waCDM at w0 = -1, wa = 0, and the two models share the same prior on the other parameters, which does not depend
on w0 and wa, so ln B (w0waCDM : LCDM) = ln pi(-1, 0) - ln p(-1, 0 | data), with pi and p the prior and posterior densities
of (w0, wa). Here p comes from the posterior networks of 2b: their density at w0 = -1, wa = 0, integrated over the shared
parameters on a grid placed on the LCDM posterior: Omega_m and h r_d on 71 x 71 points out to 7 sigma, or, with the CMB
prior, Omega_m, H0 and omega_b on 25 x 25 x 25 points out to 6 sigma. No likelihood enters except to place that grid.

Usage: python -I scripts/54_evidence_savage_dickey.py <data,comma> [full|score ...]
Writes results/stage2/evidence/<data>/savage_dickey.json: ln B (simulation prior) of the test sets with
nested-sampling |ln B| <= 5 and of the real data for each input, against nested sampling and stage 1.
"""
import gc
import json
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402
from desi_lik import evidence as ev  # noqa: E402
from desi_lik import npe  # noqa: E402
from desi_lik import wilks as wk  # noqa: E402
from desi_lik.simulator import LN_CUT, Simulator  # noqa: E402

agreement = import_module("53_evidence_eval").agreement
LN_PRIOR = -float(np.log(20.0) + LN_CUT)        # 1 / 15.5 per unit of w0 and wa


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_ensemble(folder, d, dev):
    members, comp = [], None
    for f in sorted(folder.glob("member*.pt")):
        saved = torch.load(f, weights_only=False, map_location=dev)
        s, st, comp = saved["state_dict"], saved["settings"], saved["compressor"]
        net = npe.NPE(saved["n_in"], d, s["in_mean"], s["in_std"], embed=st["embed"], hidden=st["hidden"], bins=st["bins"]).to(dev)
        net.load_state_dict(s)
        members.append(net.eval())
    return npe.MixtureNPE(members), comp


def main():
    data, inputs = sys.argv[1].split(","), sys.argv[2:] or ["full", "score"]
    tag, dev = "_".join(data), torch.device("cuda")
    out = ev.OUT / tag
    ref = json.loads((out / "reference.json").read_text())
    s1, s0 = Simulator(data, "w0wa"), Simulator(data, "lcdm")
    rep = npe.make_reparam(s1)
    sets = np.load(out / "test_sets.npz")
    obs = s0.observed()
    xs = {name: np.vstack([sets[f"x_{name}"], obs[name]]) for name in s0.parts}     # the real data last
    flat = s0.flatten(xs)
    exact, r = np.array(ref["lnb_nautilus"], dtype=float), ref["real"]
    use = [i for i in range(len(exact)) if abs(exact[i]) <= 5] + [len(exact)]        # the sets that count, and the real data

    # LCDM best fit and Fisher matrix of every data set: where to integrate over the shared parameters
    step, w, d = 1e-4 * (s0.hi - s0.lo), npe.weight_matrix(s0), len(s0.params)
    h, n = (0.2, 35) if d == 2 else (0.5, 12)
    zz = np.stack(np.meshgrid(*[np.arange(-n, n + 1) * h] * d, indexing="ij"), -1).reshape(-1, d)
    if s0.cmb:                          # its simulator is slow: LCDM fits with the torch theory, all at once
        theory = wk.Theory(s1)
        y = theory.reduce({name: v[use] for name, v in xs.items()})[0]
        fits = dict(zip(use, theory.theta(wk.fit(theory, y, theory.point(dict(zip(s0.params, (s0.lo + s0.hi) / 2))), "lcdm")["p"][:, :3], s0.params)))
    nodes, ln_cell = {}, {}
    for i in use:
        fit = fits[i] if s0.cmb else npe.fit_map(s0, {name: v[i] for name, v in xs.items()}, np.random.default_rng(i), starts=3)[0]
        fit = np.clip(fit, s0.lo + 2 * step, s0.hi - 2 * step)
        dmu = np.stack([(s0.flatten(s0.predict(fit + e)) - s0.flatten(s0.predict(fit - e)))[0] / (2 * step[j])
                        for j, e in enumerate(np.diag(step))], 1)
        chol = np.linalg.cholesky(np.linalg.inv(dmu.T @ w @ dmu))
        nodes[i] = fit + zz @ chol.T
        ln_cell[i] = np.log(np.linalg.det(chol) * h ** d)
    cols = [s0.params.index(p) if p in s0.params else None for p in s1.params]
    fixed = {"w": -1.0, "wa": 0.0}

    res = {"data": data, "ln_prior_density": LN_PRIOR}
    for inp in inputs:
        mix, comp = load_ensemble(paths.RESULTS / "stage2" / "npe" / tag / f"w0wa_{inp}_a2", len(s1.params), dev)
        x_in = flat if comp is None else flat @ np.asarray(comp["A"]).T + np.asarray(comp["b"])
        x_in = torch.as_tensor(x_in, dtype=torch.float32, device=dev)
        lnb = np.full(len(flat), np.nan)
        for k, (i, nd) in enumerate(nodes.items()):
            th = np.column_stack([nd[:, c] if c is not None else np.full(len(nd), fixed[p]) for c, p in zip(cols, s1.params)])
            ok = s1.in_support(th)
            lq = npe.log_q(mix, rep, x_in[i:i + 1].expand(int(ok.sum()), -1), th[ok])
            lnb[i] = LN_PRIOR - (np.logaddexp.reduce(lq) + ln_cell[i])
            if k % 20 == 0:
                gc.collect()
        a = agreement(lnb[:-1], exact)
        res[inp] = {"lnb_test_sets": [None if np.isnan(v) else v for v in lnb[:-1].tolist()], **a, "networks": len(mix.members), "real_simulation_prior": float(lnb[-1]),
                    "real_stage1_prior": float(lnb[-1] + LN_CUT), "stage1": r["stage1_mean"]}
        log(f"{inp} input: test sets with |ln B| <= 5: {a['n']}, rms {a['rms']:.3f}, slope {a['slope']:.3f}, mean "
            f"{a['mean_diff']:+.3f}; real data {lnb[-1] + LN_CUT:+.3f} against stage 1 {r['stage1_mean']:+.3f}")
    (out / "savage_dickey.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
