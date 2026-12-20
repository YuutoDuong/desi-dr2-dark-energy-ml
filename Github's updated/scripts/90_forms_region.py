"""Stage 4: where are the networks needed? Our own fits of every new form (scripts/de_forms.py) to BAO + DESI's compressed CMB prior,
the widest of all data sets, give the centre and the spread of its dark energy parameters.

  90_forms_region.py            -> results/stage4/regions.json
Run: python -I "Github's updated/scripts/90_forms_region.py"
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import de_forms as df  # noqa: E402
from desi_lik import gpu_sampler as gs  # noqa: E402


def fit(physics, walkers=4096, seed=1):
    th = df.Distance(physics).to("cuda")
    forms = [f for f in df.FORMS.values() if f.physics == physics]
    k = forms[0].k
    box = [(min(f.box[i][0] for f in forms), max(f.box[i][1] for f in forms)) for i in range(k)]
    g = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn((walkers, 3 + k), generator=g, device="cuda", dtype=torch.float64)
    u = torch.rand((walkers, 3 + k), generator=g, device="cuda", dtype=torch.float64)
    start = torch.stack([0.1427 + 0.001 * z[:, 0], 67 + z[:, 1], 0.0223 + 1e-4 * z[:, 2]], 1)
    q = {"thawalg": lambda: torch.stack([-0.8 + 0.15 * (u[:, 3] - 0.5), 1 + 28 * u[:, 4]], 1), "emergent": lambda: 0.1 * z[:, 3:4]}.get(
        physics, lambda: torch.stack([-0.8 + 0.1 * z[:, 3], -0.6 + 0.2 * z[:, 4]], 1))()

    def logp(t):
        e = torch.cat([t[:, 3:], torch.zeros_like(t[:, :2 - k])], 1)
        ok = (t[:, 1] > 20) & (t[:, 1] < 100) & (t[:, 1] ** 2 / 1e4 > t[:, 0] + 0.01)
        for i in range(k):
            ok &= (e[:, i] > box[i][0]) & (e[:, i] < box[i][1])
        if physics not in ("thawalg", "emergent"):
            ok &= e.sum(1) < 0
        c = th.chi2(torch.cat([t[:, :3], e], 1))
        return torch.where(ok & torch.isfinite(c), -0.5 * c, -np.inf)
    chain, lp, acc = gs.mcmc(logp, torch.cat([start, q], 1), steps=4000, burn=2000, seed=seed, thin=10)
    s = chain.reshape(-1, 3 + k)[:, 3:].cpu().numpy()
    c = np.atleast_2d(np.cov(s.T))
    return dict(centre=s.mean(0).tolist(), chol=np.linalg.cholesky(c).tolist(), mean=s.mean(0).tolist(), std=s.std(0).tolist(),
                quantiles_0p1_99p9=np.quantile(s, [0.001, 0.999], axis=0).tolist(), best_chi2=float(-2 * lp.max()), acceptance=acc)


if __name__ == "__main__":
    df.OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for physics in df.NEW:
        t0 = time.perf_counter()
        out[physics] = fit(physics)
        r = out[physics]
        print(f"{physics:9s} mean {np.round(r['mean'], 3)}, sigma {np.round(r['std'], 3)}, 99.8% range {np.round(r['quantiles_0p1_99p9'], 2).tolist()}, "
              f"best chi2 {r['best_chi2']:.2f}, acceptance {r['acceptance']:.2f}, {time.perf_counter() - t0:.0f} s", flush=True)
    (df.OUT / "regions.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
