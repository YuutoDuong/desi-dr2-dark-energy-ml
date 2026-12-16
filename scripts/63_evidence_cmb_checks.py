"""Stage 2c, follow-up checks of the CMB-prior row, made after its evaluation. They change no verdict.

Usage: python -I scripts/63_evidence_cmb_checks.py
1. The ten fresh simulations of 53_evidence_eval.py with exact |ln B| <= 8 on which the networks are furthest off: is the
   exact value right there? Each is drawn again from its seed and scored by nested sampling and by the integral on its finer
   lattice.
2. The two forms of the input: paired difference of their validation cross-entropies, and what the full training gained.
3. Why ln B ranks the real data higher than delta chi2 does in this row: size of the (w0, wa) error ellipse in LCDM universes
   with the real data's delta chi2 (stage 2d, +- 0.5), for best fits with wa < 0 and with wa >= 0.
Writes results/stage2/evidence/bao_cmbprior/follow_up.json.
"""
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402
from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik import wilks as wk  # noqa: E402
from desi_lik.simulator import BOX, OMCB, Simulator  # noqa: E402

E = import_module("53_evidence_eval")
DATA, REACH, N = ["bao", "cmbprior"], 8.0, 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    tag = "_".join(DATA)
    out = ev.OUT / tag
    sims = {m: Simulator(DATA, m) for m in E.MODELS}
    theory, f = wk.Theory(sims["w0wa"]), np.load(out / "fresh_sims.npz")
    seeds, p, y = list(np.random.SeedSequence(10_777).spawn(10_000)), [], []
    for k, m in enumerate(E.MODELS):                       # the first chunk of each model, as 53_evidence_eval.py draws it
        rng = np.random.default_rng(seeds[k * (E.N_CAL // E.CHUNK)])
        t = sims[m].sample_prior(rng, E.CHUNK)
        y.append(theory.reduce(sims[m].simulate(t, rng))[0])
        p.append(ec.points(t, sims[m].params))
    p, y, net, exact = np.concatenate(p), np.concatenate(y), f["prior_net"], f["prior_exact"]
    off = np.where(np.abs(exact) <= REACH, np.abs(net - np.where(np.isfinite(exact), exact, 0)), 0)
    worst = [int(i) for i in np.argsort(-off)[:N]]

    def nested(task):
        i, m = task
        yi = torch.as_tensor(y[i])
        return ev.nautilus_lnz(sims[m], None, chi2=lambda t: ((yi - theory(torch.as_tensor(ec.points(t, sims[m].params)))) ** 2).sum(1).numpy())

    z = dict(ev.as_completed(nested, [(i, m) for m in ("w0wa", "lcdm") for i in worst]))
    fine = ec.integral(sims["w0wa"])(y[worst])["lnz"]
    limits = np.array([OMCB, BOX["H0"], BOX["ombh2"]])
    margin = 0.05 * (limits[:, 1] - limits[:, 0])
    res = {"worst": []}
    for k, i in enumerate(worst):
        r = {"simulation": i, "model": E.MODELS[i // E.CHUNK], "network": net[i], "integral": exact[i], "finer_integral": fine[k, 1] - fine[k, 0],
             "nested_sampling": z[i, "w0wa"] - z[i, "lcdm"], "omega_cb_H0_omega_b_w0_wa": p[i].tolist(),
             "near_an_edge": bool(((p[i, :3] < limits[:, 0] + margin) | (p[i, :3] > limits[:, 1] - margin)).any())}
        res["worst"].append(r)
        log(f"simulation {i}: network {r['network']:+.3f}, integral {r['integral']:+.3f} (finer lattice {r['finer_integral']:+.3f}), nested sampling "
            f"{r['nested_sampling']:+.3f}, near an edge: {r['near_an_edge']}")
    if abs(fine[0, 1] - fine[0, 0] - exact[worst[0]]) > 0.05:
        raise ValueError("these are not the simulations of the evaluation")
    res["largest_error"] = float(off.max())
    res["nested_minus_integral_max"] = float(max(abs(r["nested_sampling"] - r["integral"]) for r in res["worst"]))
    res["near_an_edge"] = sum(r["near_an_edge"] for r in res["worst"])

    val, loss = np.load(ev.SIMS / f"evidence_{tag}.npz"), {}
    for name, use in (("linear", (0,)), ("relative", (0,)), ("A", E.SEEDS)):
        n = ev.Networks(sims, out / "nets", name, use).to()
        loss[name] = np.concatenate([np.logaddexp(0, -n(val["val_w0wa"]).mean(0)), np.logaddexp(0, n(val["val_lcdm"]).mean(0))])
    for key, a, b in (("linear_minus_relative", "linear", "relative"), ("relative_minus_final", "relative", "A")):
        d = loss[a] - loss[b]
        res[key] = {"mean": d.mean(), "error": d.std() / np.sqrt(len(d))}
        log(f"validation cross-entropy, {key}: {res[key]['mean']:.2e} +- {res[key]['error']:.1e}")

    wilks = paths.RESULTS / "stage2" / "wilks" / tag
    u, t_real = np.load(wilks / "universes.npz"), json.loads((wilks / "result.json").read_text())["T_real"]
    near = np.abs(u["T"] - t_real) < 0.5
    fit = torch.as_tensor(u["p_w0wa"][near].astype(float))
    J = wk.jacobian(theory, fit)[1]
    area = torch.linalg.det(torch.linalg.inv(J.mT @ J)[:, 3:, 3:]).sqrt().numpy()
    neg = fit[:, 4].numpy() < 0
    res["ellipse"] = {"wa_negative": float(np.median(area[neg])), "wa_positive": float(np.median(area[~neg])), "n": [int(neg.sum()), int((~neg).sum())]}
    res["ellipse"]["ratio"] = res["ellipse"]["wa_negative"] / res["ellipse"]["wa_positive"]
    log(f"(w0, wa) error ellipse at T = {t_real:.1f} +- 0.5: {res['ellipse']['ratio']:.2f} times larger where wa < 0")
    (out / "follow_up.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
