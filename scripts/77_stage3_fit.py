"""Stage 3: posterior and ln Z of one row with the networks in place of CAMB, by two independent methods.

  77_stage3_fit.py nested TAG CMB SN MODEL [seed] [n_live] [n_eff]      nested sampling (nautilus)
  77_stage3_fit.py gpu TAG CMB SN MODEL [seed]                          walkers, then importance sampling (desi_lik/gpu_sampler.py)
    TAG    emulator (results/stage3/emulator_TAG.pt)      CMB  desi | ong      SN  none | pantheonplus | union3 | desy5 | dovekie
    MODEL  lcdm | w0wa
Writes results/stage3/fits/TAG_CMB_SN_MODEL_seed.npz (weighted samples, ln L of every likelihood) and .json (ln Z); the names of
the second method end in _gpu<seed>.

Both work inside a box that holds the whole posterior; ln Z is normalised to DESI's full priors (stage3_setup.PRIORS,
w0-wa over the whole box of 20 as in stage 1; CAMB allows no w0 + wa >= 0). The box for the six CMB parameters is a cube in
whitened coordinates, centre and axes from results/stage3/region.npz (our own earlier fits) or, before it exists, from the
forecast of scripts/72.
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
from stage3_setup import PRIORS  # noqa: E402

OUT = paths.RESULTS / "stage3"
V6 = float(np.prod([np.ptp(PRIORS[k]) for k in cf.NAMES[:6]]))
FLOOR = -1e300


def region(half=6.0):
    f = OUT / "region.npz"
    if f.exists():
        with np.load(f) as d:
            return d["centre"], d["chol"], float(d["half"])
    with np.load(paths.DATA_RAW.parent / "sims" / "stage3_pilot.npz") as d:
        return cf.CENTRE, d["chol"], half


class Problem:
    def __init__(self, tag, which, sn, model):
        pack = torch.load(OUT / f"emulator_{tag}.pt", weights_only=False)
        self.like = cf.FullLike(pack, which, None if sn == "none" else sn)
        self.dark = model == "w0wa"
        self.centre, self.chol, self.half = region()
        if which.endswith(".none"):
            self.half = 7.0                                        # without lensing A_s and tau are looser: 0.15% of the weight was
                                                                   # at the edge of the first box, above the limit of 0.1%
        self.n = 17 if self.dark else 15
        self.calls = 0

    def split(self, t):
        """Sampler coordinates -> physical x (N, 8) and nuisance (N, 9)."""
        x6 = self.centre + t[:, :6] @ self.chol.T
        if self.dark:
            return np.column_stack([x6, t[:, 6:8]]), t[:, 8:]
        return np.column_stack([x6, np.full(len(t), -1.0), np.zeros(len(t))]), t[:, 6:]

    def terms(self, t, batch=4096):
        x, nu = self.split(np.atleast_2d(t))
        out = []
        for i in range(0, len(x), batch):
            r = self.like.terms(*(torch.as_tensor(v[i:i + batch], device="cuda") for v in (x, nu)))
            out.append({k: v.cpu().numpy() for k, v in r.items()})
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]}

    def loglike(self, t):
        t = np.atleast_2d(t)
        self.calls += len(t)
        ll = sum(self.terms(t).values())
        ll = np.where(np.isfinite(ll), ll, FLOOR)
        if self.dark:
            ll[t[:, 6] + t[:, 7] > cf.W_CUT] = FLOOR
        return ll

    def logpost(self, t):
        """ln(likelihood x DESI's prior density, in the measure of t), on the GPU. -inf outside the sampler's box."""
        if not hasattr(self, "gpu"):
            sig = np.array([0.01, 0.01, 0.0025])
            self.gpu = [torch.as_tensor(v, device="cuda") for v in (self.centre, self.chol, sig)]
            self.const = float(np.log(np.diag(self.chol)).sum() - np.log(V6) - 3 * np.log(50) - 3 * np.log(5)
                               - (np.log(20) if self.dark else 0) - np.log(sig).sum() - 1.5 * np.log(2 * np.pi))
        centre, chol, sig = self.gpu
        nu = t[:, 8 if self.dark else 6:]
        ok = ((t[:, :6].abs() < self.half).all(1) & (nu[:, :6] > 0).all(1) & (nu[:, :3] < 50).all(1) & (nu[:, 3:6] < 5).all(1)
              & (nu[:, 6:] > 0.5).all(1))
        x = centre + t[:, :6] @ chol.T
        if self.dark:
            w, wa = t[:, 6], t[:, 7]
            (a0, a1), (b0, b1) = cf.W_BOX
            ok &= (w > a0) & (w < a1) & (wa > b0) & (wa < b1) & (w + wa < cf.W_CUT)
            x = torch.cat([x, t[:, 6:8]], 1)
        else:
            x = torch.cat([x, torch.tensor([[-1.0, 0.0]], device=x.device, dtype=x.dtype).expand(len(x), 2)], 1)
        out = torch.full((len(t),), -np.inf, device=t.device, dtype=t.dtype)
        i = ok.nonzero()[:, 0]
        if len(i):
            self.calls += len(i)
            ll = self.like(x[i], nu[i])
            out[i] = torch.where(torch.isfinite(ll), ll, -np.inf) + self.const - 0.5 * (((nu[i, 6:] - 1) / sig) ** 2).sum(1)
        return out

    def prior(self):
        from nautilus import Prior
        from scipy.stats import norm
        p = Prior()
        for i in range(6):
            p.add_parameter(f"c{i}", dist=(-self.half, self.half))
        if self.dark:
            p.add_parameter("w", dist=cf.W_BOX[0])
            p.add_parameter("wa", dist=cf.W_BOX[1])
        for k in cf.NUISANCE:
            p.add_parameter(k, dist=(0, 50) if k.startswith("amp") else (0, 5) if k.startswith("n_")
                            else norm(1, 0.0025 if k == "A_planck" else 0.01))
        return p

    def ln_volume(self):
        """ln of the share of DESI's prior volume that the sampler's box covers."""
        v = 6 * np.log(2 * self.half) + np.log(np.diag(self.chol)).sum() - np.log(V6)
        return v + (np.log(np.ptp(cf.W_BOX[0]) * np.ptp(cf.W_BOX[1]) / 20) if self.dark else 0.0)


def store(name, pb, t, w, out):
    """Saves the samples that carry weight, with the ln L of every likelihood, and prints the result."""
    k = np.flatnonzero(w > 1e-7 * w.max())
    t, w = t[k], w[k] / w[k].sum()
    terms = pb.terms(t)
    x, nu = pb.split(t)
    h = np.concatenate([pb.like.geo.points(torch.as_tensor(x[i:i + 20_000], device="cuda"))[:, 1].cpu().numpy() for i in range(0, len(x), 20_000)])
    out["weight_near_box_edge"] = float(w[np.abs(t[:, :6]).max(1) > 0.97 * pb.half].sum())
    out["best_lnL"] = float(sum(terms.values()).max())
    f = OUT / "fits"
    f.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f / f"{name}.npz", x=x, nu=nu, H0=h, w=w, lnL=sum(terms.values()), **{f"term_{a}": v for a, v in terms.items()})
    (f / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    om = (x[:, 0] + x[:, 1] + cf.OMNU) / (h / 100) ** 2
    q = {"w0": x[:, 6], "wa": x[:, 7], "Om": om, "H0": h} if pb.dark else {"Om": om, "H0": h}
    print(f"{name}: ln Z {out['lnZ']:.3f}, {pb.calls} calls, {out['minutes']:.1f} min, ESS {out['n_eff']:.0f}, edge "
          f"{out['weight_near_box_edge']:.1e}; " + ", ".join(f"{a} {w @ v:.4f} +- {np.sqrt(w @ (v - w @ v) ** 2):.4f}" for a, v in q.items()),
          flush=True)


def nested(tag, which, sn, model, seed=1, n_live=2000, n_eff=10_000):
    from nautilus import Sampler
    t0 = time.perf_counter()
    lock = OUT / "fits" / f"{tag}_{which}_{sn}_{model}_{seed}.lock"        # two runners may share the list of runs
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        print(f"{lock.stem}: done or running elsewhere", flush=True)
        return
    pb = Problem(tag, which, sn, model)
    s = Sampler(pb.prior(), pb.loglike, n_live=int(n_live), vectorized=True, pass_dict=False, seed=int(seed), n_batch=1024)
    s.run(verbose=False, n_eff=int(n_eff), discard_exploration=True)
    t, lw, _ = s.posterior()
    w = np.exp(lw - lw.max())
    out = dict(method="nested", tag=tag, cmb=which, sn=sn, model=model, seed=int(seed), n_live=int(n_live), lnZ=float(s.log_z + pb.ln_volume()),
               lnZ_box=float(s.log_z), n_eff=float(w.sum() ** 2 / (w ** 2).sum()), calls=pb.calls, minutes=(time.perf_counter() - t0) / 60)
    store(f"{tag}_{which}_{sn}_{model}_{seed}", pb, t, w, out)


def gpu(tag, which, sn, model, seed=1, walkers=4096, draws=2_000_000):
    from desi_lik import gpu_sampler as gs
    t0, seed = time.perf_counter(), int(seed)
    pb = Problem(tag, which, sn, model)
    g = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn((walkers, pb.n), generator=g, device="cuda", dtype=torch.float64)
    u = torch.rand((walkers, pb.n), generator=g, device="cuda", dtype=torch.float64)
    start = z.clone()
    k = 8 if pb.dark else 6
    if pb.dark:
        start[:, 6], start[:, 7] = -0.75 + 0.1 * z[:, 6], -1.0 + 0.2 * z[:, 7]
    start[:, k:k + 3], start[:, k + 3:k + 6] = 5 + 15 * u[:, k:k + 3], 0.5 + 1.5 * u[:, k + 3:k + 6]
    start[:, k + 6:k + 8], start[:, k + 8] = 1 + 0.005 * z[:, k + 6:k + 8], 1 + 0.002 * z[:, k + 8]
    chain, lp, acc = gs.mcmc(pb.logpost, start, seed=seed)
    t1 = time.perf_counter()
    half = len(chain) // 2                                         # drift between the halves of the chain, in sigma
    a, b = chain[:half].reshape(-1, pb.n), chain[half:].reshape(-1, pb.n)
    drift = float(((a.mean(0) - b.mean(0)).abs() / b.std(0)).max())
    mix = gs.mixture(b[torch.randperm(len(b), device="cuda", generator=g)[:200_000]], seed=seed)
    lnz, err, ess, t, w = gs.importance(pb.logpost, *mix, n=int(draws), seed=seed)
    print(f"  walkers: acceptance {acc:.2f}, drift between halves {drift:.3f} sigma, {t1 - t0:.0f} s; importance sampling: ESS {ess:.0f} of "
          f"{len(w)}, ln Z {lnz:.4f} +- {err:.4f}", flush=True)
    out = dict(method="gpu", tag=tag, cmb=which, sn=sn, model=model, seed=seed, lnZ=lnz, lnZ_error=err, n_eff=ess, calls=pb.calls,
               acceptance=acc, drift_between_halves=drift, minutes=(time.perf_counter() - t0) / 60)
    t, w = t.numpy(), w.numpy()
    pick = np.searchsorted(np.cumsum(w), (np.random.default_rng(seed).random() + np.arange(100_000)) / 100_000)      # 100 000 equal weights
    j, n = np.unique(pick, return_counts=True)
    store(f"{tag}_{which}_{sn}_{model}_gpu{seed}", pb, t[j], n.astype(float), out)


if __name__ == "__main__":
    {"nested": nested, "gpu": gpu}[sys.argv[1]](*sys.argv[2:])
