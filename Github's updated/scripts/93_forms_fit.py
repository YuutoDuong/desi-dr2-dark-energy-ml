"""Stage 4: posterior and ln Z of one form of dark energy and one data set, with the networks in place of CAMB (as scripts/77).

  93_forms_fit.py gpu TAG FORM ROW [seed]         4096 walkers, then importance sampling
  93_forms_fit.py nested TAG FORM ROW [seed]      nested sampling (nautilus), the independent second method
  93_forms_fit.py many TAG ROW:FORM [...]         the first method for a list, one after the other; finished ones are skipped
    FORM  a name of de_forms.FORMS      ROW  none | nolens | pantheonplus | union3 | desy5 | dovekie, always with DESI's CMB data
Writes results/stage4/fits/FORM_ROW_gpu<seed>.npz and .json (nested: _<seed>). ln Z is normalised to the form's priors over their
whole box, as in stages 1 and 3.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import de_forms as df  # noqa: E402
import paths  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402
from stage3_setup import PRIORS  # noqa: E402

OUT = df.OUT
V6 = float(np.prod([np.ptp(PRIORS[k]) for k in cf.NAMES[:6]]))
SIG = np.array([0.01, 0.01, 0.0025])
FLOOR = -1e300
ROWS = ("none", "nolens", "pantheonplus", "union3", "desy5", "dovekie")
EDGE = 0.97                                                        # weight beyond this share of the sampling region is reported


def data(row):
    """CMB data and supernovae of a row, as names of de_forms.Like."""
    return ("desi.none", None) if row == "nolens" else ("desi", None if row == "none" else row)


class Problem:
    def __init__(self, tag, form, row, like=None):
        self.form, self.name, self.row = df.FORMS[form], form, row
        which, sn = data(row)
        pack = torch.load(OUT / f"emulator_{tag}.pt", weights_only=False)
        self.like = like or df.Like(pack, self.form.physics, sn, which)
        self.region = self.like.geo.region
        with np.load(paths.RESULTS / "stage3" / "region.npz") as d:
            self.centre, self.chol, self.half = d["centre"], d["chol"], float(d["half"])
        if row == "nolens":
            self.half = 7.0                                        # as in stage 3: without lensing A_s and tau are looser
        self.k = self.form.k
        self.n = 6 + self.k + 9
        self.calls = 0

    def split(self, t):
        """Sampler coordinates -> x (N, 8) with (q1, q2), nuisance (N, 9)."""
        x6 = self.centre + t[:, :6] @ self.chol.T
        return np.column_stack([x6, self.form.expand(t[:, 6:6 + self.k])]), t[:, 6 + self.k:]

    def terms(self, t, batch=4096):
        x, nu = self.split(np.atleast_2d(t))
        out = []
        for i in range(0, len(x), batch):
            r = self.like.terms(*(torch.as_tensor(v[i:i + batch], device="cuda") for v in (x, nu)))
            out.append({k: v.cpu().numpy() for k, v in r.items()})
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]}

    def logpost(self, t):
        """ln(likelihood x prior density), in the measure of t, on the GPU; -inf outside the sampling region."""
        if not hasattr(self, "gpu"):
            self.gpu = [torch.as_tensor(v, device="cuda") for v in (self.centre, self.chol, SIG)]
            self.const = float(np.log(np.diag(self.chol)).sum() - np.log(V6) - 3 * np.log(50) - 3 * np.log(5)
                               - np.log(self.form.volume) - np.log(SIG).sum() - 1.5 * np.log(2 * np.pi))
        centre, chol, sig = self.gpu
        q, nu = t[:, 6:6 + self.k], t[:, 6 + self.k:]
        e = self.form.expand(q)
        ok = ((t[:, :6].abs() < self.half).all(1) & (nu[:, :6] > 0).all(1) & (nu[:, :3] < 50).all(1) & (nu[:, 3:6] < 5).all(1)
              & (nu[:, 6:] > 0.5).all(1) & self.form.valid(q) & self.region.inside(e))
        out = torch.full((len(t),), -np.inf, device=t.device, dtype=t.dtype)
        i = ok.nonzero()[:, 0]
        if len(i):
            self.calls += len(i)
            ll = self.like(torch.cat([centre + t[i, :6] @ chol.T, e[i]], 1), nu[i])
            out[i] = torch.where(torch.isfinite(ll), ll, -np.inf) + self.const - 0.5 * (((nu[i, 6:] - 1) / sig) ** 2).sum(1)
        return out

    def start(self, z, u):
        """Walkers: the CMB parameters and calibrations near their centres, dark energy inside the middle of the region."""
        s = z.clone()
        rng = np.random.default_rng(1)
        pool = []
        while sum(map(len, pool)) < len(z):
            q = np.column_stack([rng.uniform(a, b, 200_000) for a, b in self.form.box])
            e = self.form.expand(q)
            pool.append(q[self.form.valid(q) & self.region.inside(e) & (self.region.radius(e) < (0.5 if self.form.physics != "cpl" else 0.8))])
        s[:, 6:6 + self.k] = torch.as_tensor(np.concatenate(pool)[:len(z)], device=z.device)
        j = 6 + self.k
        s[:, j:j + 3], s[:, j + 3:j + 6] = 5 + 15 * u[:, j:j + 3], 0.5 + 1.5 * u[:, j + 3:j + 6]
        s[:, j + 6:j + 8], s[:, j + 8] = 1 + 0.005 * z[:, j + 6:j + 8], 1 + 0.002 * z[:, j + 8]
        return s

    # nested sampling works on the same function in a box that holds the region
    def box(self):
        if self.form.physics == "cpl":
            lo, hi = np.array([b[0] for b in cf.W_BOX]), np.array([b[1] for b in cf.W_BOX])
        else:
            c, s = self.region.centre, np.sqrt((self.region.chol ** 2).sum(1)) * self.region.RADIUS
            lo, hi = c - s, c + s
        b = np.array(self.form.box)
        return np.maximum(b[:, 0], lo[:self.k]), np.minimum(b[:, 1], hi[:self.k])

    def prior(self):
        from nautilus import Prior
        from scipy.stats import norm
        p = Prior()
        for i in range(6):
            p.add_parameter(f"c{i}", dist=(-self.half, self.half))
        for i, (a, b) in enumerate(zip(*self.box())):
            p.add_parameter(f"q{i}", dist=(float(a), float(b)))
        for k in cf.NUISANCE:
            p.add_parameter(k, dist=(0, 50) if k.startswith("amp") else (0, 5) if k.startswith("n_")
                            else norm(1, 0.0025 if k == "A_planck" else 0.01))
        return p

    def ln_prior_density(self, t):
        """ln of the sampler's own prior density at t, to turn logpost into nautilus' likelihood."""
        lo, hi = self.box()
        nu = t[:, 6 + self.k:]
        return (-6 * np.log(2 * self.half) - np.log(hi - lo).sum() - 3 * np.log(50) - 3 * np.log(5) - np.log(SIG).sum() - 1.5 * np.log(2 * np.pi)
                - 0.5 * (((nu[:, 6:] - 1) / SIG) ** 2).sum(1))

    def loglike(self, t):
        t = np.atleast_2d(t)
        lp = np.concatenate([self.logpost(torch.as_tensor(t[i:i + 4096], device="cuda")).cpu().numpy() for i in range(0, len(t), 4096)])
        return np.where(np.isfinite(lp), lp - self.ln_prior_density(t), FLOOR)


def store(name, pb, t, w, out):
    """Saves the samples that carry weight, with the ln L of every likelihood, and prints the result."""
    k = np.flatnonzero(w > 1e-7 * w.max())
    t, w = t[k], w[k] / w[k].sum()
    terms = pb.terms(t)
    x, nu = pb.split(t)
    h = np.concatenate([pb.like.geo.points(torch.as_tensor(x[i:i + 20_000], device="cuda"))[:, 1].cpu().numpy() for i in range(0, len(x), 20_000)])
    q = t[:, 6:6 + pb.k]
    out["weight_near_box_edge"] = float(w[np.abs(t[:, :6]).max(1) > EDGE * pb.half].sum())
    out["weight_near_region_edge"] = float(w[pb.region.radius(x[:, 6:8]) > EDGE].sum())
    out["weight_near_prior_edge"] = {p: float(w[(q[:, i] < a + 0.01 * (b - a)) | (q[:, i] > b - 0.01 * (b - a))].sum())
                                     for i, (p, (a, b)) in enumerate(zip(pb.form.params, pb.form.box))}
    out["best_lnL"] = float(sum(terms.values()).max())
    f = OUT / "fits"
    f.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f / f"{name}.npz", x=x, q=q, nu=nu, H0=h, w=w, lnL=sum(terms.values()), **{f"term_{a}": v for a, v in terms.items()})
    om = (x[:, 0] + x[:, 1] + cf.OMNU) / (h / 100) ** 2
    show = dict(zip(pb.form.params, q.T), Om=om, H0=h)
    out["means"] = {a: [float(w @ v), float(np.sqrt(w @ (v - w @ v) ** 2))] for a, v in show.items()}
    (f / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"{name}: ln Z {out['lnZ']:.3f}, {pb.calls} calls, {out['minutes']:.1f} min, ESS {out['n_eff']:.0f}, weight at the edge of the CMB box "
          f"{out['weight_near_box_edge']:.1e}, of the region {out['weight_near_region_edge']:.1e}, of the prior {out['weight_near_prior_edge']}; "
          + ", ".join(f"{a} {m:.4f} +- {s:.4f}" for a, (m, s) in out["means"].items()), flush=True)


def gpu(tag, form, row, seed=1, walkers=4096, draws=2_000_000, like=None):
    from desi_lik import gpu_sampler as gs
    t0, seed = time.perf_counter(), int(seed)
    pb = Problem(tag, form, row, like)
    g = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn((walkers, pb.n), generator=g, device="cuda", dtype=torch.float64)
    u = torch.rand((walkers, pb.n), generator=g, device="cuda", dtype=torch.float64)
    chain, lp, acc = gs.mcmc(pb.logpost, pb.start(z, u), seed=seed)
    t1 = time.perf_counter()
    half = len(chain) // 2                                         # drift between the halves of the chain, in sigma
    a, b = chain[:half].reshape(-1, pb.n), chain[half:].reshape(-1, pb.n)
    drift = float(((a.mean(0) - b.mean(0)).abs() / b.std(0)).max())
    mix = gs.mixture(b[torch.randperm(len(b), device="cuda", generator=g)[:200_000]], seed=seed)
    lnz, err, ess, t, w = gs.importance(pb.logpost, *mix, n=int(draws), seed=seed)
    print(f"  walkers: acceptance {acc:.2f}, drift between halves {drift:.3f} sigma, {t1 - t0:.0f} s; importance sampling: ESS {ess:.0f} of "
          f"{len(w)}, ln Z {lnz:.4f} +- {err:.4f}", flush=True)
    out = dict(method="gpu", tag=tag, form=form, row=row, seed=seed, lnZ=lnz, lnZ_error=err, n_eff=ess, calls=pb.calls, acceptance=acc,
               drift_between_halves=drift, minutes=(time.perf_counter() - t0) / 60)
    t, w = t.numpy(), w.numpy()
    pick = np.searchsorted(np.cumsum(w), (np.random.default_rng(seed).random() + np.arange(100_000)) / 100_000)      # 100 000 equal weights
    j, n = np.unique(pick, return_counts=True)
    store(f"{form}_{row}_gpu{seed}", pb, t[j], n.astype(float), out)
    return pb.like


def many(tag, *jobs):
    import gc
    like, key = None, None
    for job in jobs:
        row, form = job.split(":")
        if (OUT / "fits" / f"{form}_{row}_gpu1.json").exists():
            print(f"{form}_{row}: done before", flush=True)
            continue
        new = (row, df.FORMS[form].physics)
        if new != key:
            like, key = None, new
            gc.collect()
            torch.cuda.empty_cache()
        like = gpu(tag, form, row, like=like)


def nested(tag, form, row, seed=1, n_live=2000, n_eff=10_000):
    from nautilus import Sampler
    t0 = time.perf_counter()
    pb = Problem(tag, form, row)
    s = Sampler(pb.prior(), pb.loglike, n_live=int(n_live), vectorized=True, pass_dict=False, seed=int(seed), n_batch=1024)
    s.run(verbose=False, n_eff=int(n_eff), discard_exploration=True)
    t, lw, _ = s.posterior()
    w = np.exp(lw - lw.max())
    out = dict(method="nested", tag=tag, form=form, row=row, seed=int(seed), n_live=int(n_live), lnZ=float(s.log_z),
               n_eff=float(w.sum() ** 2 / (w ** 2).sum()), calls=pb.calls, minutes=(time.perf_counter() - t0) / 60)
    store(f"{form}_{row}_{seed}", pb, t, w, out)


if __name__ == "__main__":
    {"gpu": gpu, "nested": nested, "many": many}[sys.argv[1]](*sys.argv[2:])
