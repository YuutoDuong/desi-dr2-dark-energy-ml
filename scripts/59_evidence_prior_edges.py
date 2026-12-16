"""Stage 2c diagnostic: the networks' error on the fresh simulations, near the edges of the simulation prior and elsewhere.

Usage: python -I scripts/59_evidence_prior_edges.py <data,comma>
The true parameters of the 20 000 fresh simulations of 53_evidence_eval.py are drawn again from the same seeds and
matched to the stored ln B values. Near an edge: h r_d within 2 Mpc of 80 or 120, or Omega_m within 0.02 of 0.10 or
0.60; with the CMB prior, H0, omega_cb or omega_b within 5% of its range. Writes results/stage2/evidence/<data>/edges.json.
"""
import json
import math
import os
import sys
from importlib import import_module
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik.simulator import BOX, OMCB, Simulator  # noqa: E402

E = import_module("53_evidence_eval")


def main():
    data = sys.argv[1].split(",")
    tag, n = "_".join(data), E.N_GRID_CMB if "cmbprior" in data else E.N_GRID
    out = ev.OUT / tag
    sims = {m: Simulator(data, m) for m in E.MODELS}
    f = np.load(out / "fresh_sims.npz")
    first = ev.Networks(sims, out / "nets", "A", (1,))
    project = first.reduce
    theta, p = [], []
    if tag == "bao":                                  # the pilot drew everything from one generator, model after model
        rng = np.random.default_rng(10_777)
        for m in E.MODELS:
            t = sims[m].sample_prior(rng, E.N_CAL)
            p.append(project(sims[m].simulate(t, rng))[:n])
            theta.append(t[:n, :2])
    else:
        seeds = list(np.random.SeedSequence(10_777).spawn(10_000))
        per_model = E.N_CAL // E.CHUNK
        for k, m in enumerate(E.MODELS):
            for i in range(math.ceil(n / E.CHUNK)):
                rng = np.random.default_rng(seeds[k * per_model + i])
                t = sims[m].sample_prior(rng, E.CHUNK)
                p.append(project(sims[m].simulate(t, rng)))
                theta.append(ec.points(t, sims[m].params)[:, :3] if sims[m].cmb else t[:, :2])
    theta, p = np.concatenate(theta), np.concatenate(p)
    if not sims["lcdm"].cmb and (sims["lcdm"].params != ["omm", "hrdrag"] or sims["w0wa"].params[:2] != ["omm", "hrdrag"]):
        raise ValueError("unexpected parameter order")
    # the first network alone, to prove that these are the same simulations: the mean of four follows it closely
    use = np.abs(f["prior_exact"]) <= E.LIMIT
    if np.median(np.abs(first.to()(p[use])[0] - f["prior_net"][use])) > 0.05:
        raise ValueError("these are not the simulations of the evaluation")
    d, inside = f["prior_net"] - f["prior_exact"], use
    if sims["lcdm"].cmb:
        limits = np.array([OMCB, BOX["H0"], BOX["ombh2"]])
        margin = 0.05 * (limits[:, 1] - limits[:, 0])
        what = "H0, ω_cb or ω_b within 5% of its range"
    else:
        limits, margin = np.array([BOX["omm"], BOX["hrdrag"]]), np.array([0.02, 2.0])
        what = "h·r_d within 2 Mpc of 80 or 120, Ωm within 0.02 of 0.1 or 0.6"
    edge = ((theta < limits[:, 0] + margin) | (theta > limits[:, 1] - margin)).any(1)
    res = {"data": data, "near_an_edge": what}
    for name, k in (("edge", inside & edge), ("elsewhere", inside & ~edge)):
        res[name] = {"n": int(k.sum()), "rms": float(np.sqrt(np.mean(d[k] ** 2))), "max": float(np.abs(d[k]).max())}
    (out / "edges.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{tag}: near an edge {res['edge']}, elsewhere {res['elsewhere']}")


if __name__ == "__main__":
    main()
