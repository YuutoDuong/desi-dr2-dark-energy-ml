"""Stage 2b diagnostic: the exact posterior given the score-compressed summaries, against the NPE trained on
them and against the exact posterior given the full data (stage 1 chains).

The summaries are linear in the data, t = A x + b, so their likelihood is exactly Gaussian:
t ~ N(A mu(theta) + b, A C A^T), with C the simulator's noise covariance. Sampling this posterior (nautilus,
simulation prior) separates the two sources of any NPE-score miss: the network's error (NPE against the
exact summary posterior) and the information the four summaries lose (exact summary posterior against the
full posterior).

Usage: python -I scripts/42_npe_score_exact.py <data,comma> <lcdm|w0wa> [score|score_a2]
Writes results/stage2/npe/<data>/<model>_<tag>/exact_summary_posterior.json (tag: score, the default, or score_a2
for the attempt-2 ensemble).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from nautilus import Prior, Sampler  # noqa: E402

import paths  # noqa: E402
from desi_lik import npe  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402


def main():
    data, model_name = sys.argv[1].split(","), sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "score"
    folder = paths.RESULTS / "stage2" / "npe" / "_".join(data) / f"{model_name}_{tag}"
    sim = Simulator(data, model_name)
    saved = torch.load(folder / ("npe.pt" if (folder / "npe.pt").exists() else "member1.pt"), weights_only=False,
                       map_location="cpu")   # CPU only
    a, b = saved["compressor"]["A"], saved["compressor"]["b"]
    sig_t = a @ npe.noise_covariance(sim) @ a.T
    sig_inv = np.linalg.inv(sig_t)
    t_obs = a @ sim.flatten(sim.observed())[0] + b

    def loglike(theta):
        theta = np.atleast_2d(theta)
        out = np.full(len(theta), -1e300)
        ok = sim.in_support(theta)
        if ok.any():
            r = t_obs - (sim.flatten(sim.predict(theta[ok])) @ a.T + b)
            out[ok] = -0.5 * np.einsum("ni,ij,nj->n", r, sig_inv, r)
        return out

    prior = Prior()
    for p, lo, hi in zip(sim.params, sim.lo, sim.hi):
        prior.add_parameter(p, dist=(lo, hi))
    sampler = Sampler(prior, loglike, n_live=2000, vectorized=True, pass_dict=False, seed=1)
    sampler.run(verbose=False)
    pts, logw, _ = sampler.posterior()
    w = np.exp(logw - logw.max())
    res = json.loads((folder / "result.json").read_text())
    out = {"t_obs": t_obs.tolist(), "ess": float(w.sum() ** 2 / (w ** 2).sum()), "params": {}}
    for j, p in enumerate(sim.params):
        s_sum = npe.stats(pts[:, j], w)
        s_npe, s_full = res["real"][p]["npe"], res["real"][p]["exact"]
        out["params"][p] = {"exact_summary": s_sum, "npe_vs_exact_summary": npe.compare(s_npe, s_sum),
                            "exact_summary_vs_full": npe.compare(s_sum, s_full)}
        c1, c2 = out["params"][p]["npe_vs_exact_summary"], out["params"][p]["exact_summary_vs_full"]
        print(f"{p:7s} NPE vs exact-summary: {c1['diff_sigma']:+.3f} sigma, widths {c1['w68_rel']:+.3f} "
              f"{c1['w95_rel']:+.3f} | exact-summary vs full: {c2['diff_sigma']:+.3f} sigma, widths "
              f"{c2['w68_rel']:+.3f} {c2['w95_rel']:+.3f}", flush=True)
    print(f"effective sample size {out['ess']:.0f}")
    (folder / "exact_summary_posterior.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
