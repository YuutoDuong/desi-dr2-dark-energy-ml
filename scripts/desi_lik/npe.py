"""Stage 2b: building blocks for neural posterior estimation (NPE) on the stage 2a simulator.

- Reparam: one-to-one map between the simulation prior's support and R^d (logit of each parameter's position
  between its limits; w0's upper limit is min(1, -wa), and in the CMB-prior row Omega_m's limits keep omega_cb in
  range), with its log-Jacobian.
- make_flow / NPE: embedding MLP + zuko flow (one affine autoregressive layer, then rational-quadratic splines).
- Compressor: score compression at a fiducial point, t = theta_fid + F^-1 dmu^T W (x - mu_fid).
- GPUNoise: the simulator's noise model on the GPU (fresh noise for every training batch).
- train, sample, coverage, weighted quantiles.
Pass criteria: README.md, Agreement limits.
"""
import copy
import gc
import math
import time
from functools import partial

import numpy as np
import torch
from scipy.linalg import block_diag
from scipy.optimize import minimize
from torch import nn
from zuko.distributions import DiagNormal
from zuko.flows import Flow, MaskedAutoregressiveTransform, UnconditionalDistribution
from zuko.transforms import MonotonicRQSTransform

LEVELS = np.round(np.arange(1, 100) / 100, 2)
QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)


class Reparam:
    """theta (N, d) <-> u (N, d) in R^d: the logit of each parameter's position between its lower and upper limit.
    Two limits depend on other parameters, which keeps every sample inside the simulation prior exactly:
    w0 < min(1, -wa), and in the CMB-prior row (omcb given) Omega_m between the values that put
    omega_cb = Omega_m h^2 - omega_nu at omcb[0] and omcb[1], within its box. All tensors float64 on the CPU."""

    def __init__(self, params, lo, hi, omcb=None, omnu=0.0):
        self.lo = torch.as_tensor(np.asarray(lo, dtype=float))
        self.hi = torch.as_tensor(np.asarray(hi, dtype=float))
        self.iw = params.index("w") if "w" in params else None
        self.iwa = params.index("wa") if "wa" in params else None
        self.omcb, self.omnu = omcb, omnu
        self.iom, self.ih = (params.index("omm"), params.index("H0")) if omcb is not None else (None, None)

    def _bounds(self, theta):
        lo = self.lo.expand_as(theta).clone()
        hi = self.hi.expand_as(theta).clone()
        if self.iw is not None:
            hi[:, self.iw] = torch.clamp(-theta[:, self.iwa], max=float(self.hi[self.iw]))
        if self.omcb is not None:
            h2 = (theta[:, self.ih] / 100.0) ** 2
            lo[:, self.iom] = torch.clamp((self.omcb[0] + self.omnu) / h2, min=float(self.lo[self.iom]))
            hi[:, self.iom] = torch.clamp((self.omcb[1] + self.omnu) / h2, max=float(self.hi[self.iom]))
        return lo, hi

    def forward(self, theta):
        """u and log |det du/dtheta| (N,). The map is triangular (w after wa, Omega_m after H0), so the
        determinant is the product of the one-dimensional derivatives."""
        theta = torch.as_tensor(np.asarray(theta, dtype=float))
        lo, hi = self._bounds(theta)
        width = hi - lo
        s = ((theta - lo) / width).clamp(1e-12, 1 - 1e-12)
        u = torch.log(s) - torch.log1p(-s)
        logdet = -(torch.log(width) + torch.log(s) + torch.log1p(-s)).sum(-1)
        return u, logdet

    def inverse(self, u):
        u = torch.as_tensor(u, dtype=torch.float64)
        s = torch.sigmoid(u)
        theta = self.lo + s * (self.hi - self.lo)      # right for the parameters with fixed limits
        lo, hi = self._bounds(theta)                   # limits that depend on them
        for i in (self.iw, self.iom):
            if i is not None:
                theta[:, i] = lo[:, i] + s[:, i] * (hi[:, i] - lo[:, i])
        return theta


def make_reparam(sim):
    """The map for one simulator, with the omega_cb limits in the CMB-prior row."""
    from desi_lik.simulator import OMCB, OMNU
    return Reparam(sim.params, sim.lo, sim.hi, omcb=OMCB if sim.cmb else None, omnu=OMNU)


def make_flow(d, context, splines=5, bins=8, hidden=(128, 128)):
    """One affine autoregressive layer next to the data (location and scale per data set), then splines."""
    orders = [torch.arange(d), torch.flipud(torch.arange(d))]
    layers = [MaskedAutoregressiveTransform(d, context, order=orders[0], hidden_features=hidden)]
    for i in range(splines):
        layers.append(MaskedAutoregressiveTransform(
            d, context, order=orders[(i + 1) % 2], univariate=partial(MonotonicRQSTransform, slope=1e-3),
            shapes=[(bins,), (bins,), (bins - 1,)], hidden_features=hidden))
    return Flow(layers, UnconditionalDistribution(DiagNormal, torch.zeros(d), torch.ones(d), buffer=True))


class NPE(nn.Module):
    """q(u | input): the input (data vector or summaries) is standardised, embedded, and conditions the flow."""

    def __init__(self, n_in, d, in_mean, in_std, embed=32, hidden=128, bins=8):
        super().__init__()
        self.register_buffer("in_mean", torch.as_tensor(in_mean, dtype=torch.float32))
        self.register_buffer("in_std", torch.as_tensor(in_std, dtype=torch.float32))
        self.embed = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                   nn.Linear(hidden, embed))
        self.flow = make_flow(d, embed, bins=bins, hidden=(hidden, hidden))

    def forward(self, inp):
        return self.flow(self.embed((inp - self.in_mean) / self.in_std))


class _Mixture:
    """Equal-weight mixture of the members' conditional distributions over u. Sampling draws a fixed share from
    each member (a stratified draw from the mixture); log_prob is log of the mean of the members' densities."""

    def __init__(self, dists):
        self.dists = dists

    def log_prob(self, u):
        return torch.logsumexp(torch.stack([d.log_prob(u) for d in self.dists]), 0) - math.log(len(self.dists))

    def rsample_and_log_prob(self, shape):
        n, k = shape[0], len(self.dists)
        u = torch.cat([d.rsample((n // k + (1 if i < n % k else 0),)) for i, d in enumerate(self.dists)])
        return u, self.log_prob(u)


class MixtureNPE:
    """An ensemble of trained NPE networks used like one: mix(inp) returns the mixture distribution."""

    def __init__(self, members):
        self.members = members

    def __call__(self, inp):
        return _Mixture([m(inp) for m in self.members])


def weight_matrix(sim):
    """Block-diagonal inverse covariance of the flattened data vector (Cobaya's P for supernovae)."""
    return block_diag(*[part.P if name == "sn" else part.icov for name, part in sim.parts.items()])


def noise_covariance(sim):
    """Block-diagonal covariance of the simulator's noise on the flattened data vector (supernova part with the
    offset projected out, as the simulator draws it)."""
    covs = []
    for name, part in sim.parts.items():
        c = part.F @ part.F.T
        if name == "sn":
            pi = np.eye(part.n) - np.outer(np.ones(part.n), part.w)
            c = pi @ c @ pi.T
        covs.append(c)
    return block_diag(*covs)


def fit_map(sim, x, rng, starts=20):
    """The simulator's best fit (minimum chi2, flat prior) to one data set x (dict of parts), searched in the
    unbounded coordinates from several prior draws with Nelder-Mead."""
    rep = make_reparam(sim)

    def f(u):
        th = rep.inverse(u[None]).numpy()
        if not sim.in_support(th)[0]:     # for extreme u the map rounds onto a limit, e.g. w0 + wa = 0
            return 1e300
        return float(sim.chi2(th, x)["total"][0])

    best = None
    for t0 in sim.sample_prior(rng, starts):
        r = minimize(f, rep.forward(t0[None])[0][0].numpy(), method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000, "maxfev": 20000})
        if best is None or r.fun < best.fun:
            best = r
    r = minimize(f, best.x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
    return rep.inverse(r.x[None]).numpy()[0], float(r.fun)


class Compressor:
    """Score compression at theta_fid: t(x) = theta_fid + F^-1 dmu^T W (x - mu_fid), a quasi maximum-likelihood
    estimate of the parameters, linear in the flattened data vector x."""

    def __init__(self, sim, theta_fid, rel_step=1e-4):
        theta_fid = np.asarray(theta_fid, dtype=float)
        mu0 = sim.flatten(sim.predict(theta_fid))[0]
        steps = rel_step * (sim.hi - sim.lo)
        dmu = np.empty((len(mu0), len(theta_fid)))
        for j, h in enumerate(steps):
            e = np.zeros_like(theta_fid)
            e[j] = h
            dmu[:, j] = (sim.flatten(sim.predict(theta_fid + e))[0] - sim.flatten(sim.predict(theta_fid - e))[0]) / (2 * h)
        w = weight_matrix(sim)
        self.fisher = dmu.T @ w @ dmu
        self.A = np.linalg.solve(self.fisher, dmu.T @ w)
        self.b = theta_fid - self.A @ mu0
        self.theta_fid = theta_fid

    def __call__(self, x):
        return x @ self.A.T + self.b

    def torch(self, device):
        a = torch.as_tensor(self.A.T, dtype=torch.float32, device=device)
        b = torch.as_tensor(self.b, dtype=torch.float32, device=device)
        return lambda x: x @ a + b


class GPUNoise:
    """Noise of the flattened data vector, as the simulator draws it (z F^T per part; supernova part projected)."""

    def __init__(self, sim, device):
        self.device, self.blocks = device, []
        for name, part in sim.parts.items():
            ft = torch.as_tensor(part.F.T, dtype=torch.float32, device=device)
            w = torch.as_tensor(part.w, dtype=torch.float32, device=device) if name == "sn" else None
            self.blocks.append((part.n, ft, w))

    def __call__(self, k):
        out = []
        for n, ft, w in self.blocks:
            e = torch.randn(k, n, device=self.device) @ ft
            if w is not None:
                e = e - (e @ w)[:, None]
            out.append(e)
        return torch.cat(out, dim=1)


def train(model, u_tr, mu_tr, u_va, x_va, noise, to_input, log, epochs=300, batch=2048, lr=1e-3, patience=15,
          lr_patience=5):
    """Maximum likelihood on (u, x) pairs; x = mu + fresh noise for every batch. Returns the loss history."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=lr_patience)
    best, best_state, bad, hist = np.inf, None, 0, []
    n = len(u_tr)
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=u_tr.device)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = -model(to_input(mu_tr[idx] + noise(len(idx)))).log_prob(u_tr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            va = float(torch.cat([-model(to_input(x_va[i:i + 4096])).log_prob(u_va[i:i + 4096])
                                  for i in range(0, len(u_va), 4096)]).mean())
        sched.step(va)
        hist.append({"epoch": epoch, "train": tot / n, "val": va, "lr": opt.param_groups[0]["lr"],
                     "seconds": time.time() - t0})
        log(f"epoch {epoch:3d}  train {tot / n:9.4f}  val {va:9.4f}  lr {opt.param_groups[0]['lr']:.1e}  "
            f"{time.time() - t0:5.1f} s")
        if epoch == 0 and torch.cuda.is_available():
            log(f"GPU memory after one epoch: peak reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
        if va < best - 1e-4:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def sample(model, rep, inp, n, chunk=20_000):
    """n samples for each of k inputs (k, n_in): theta (n, k, d) float64 and log q(theta) (n, k), on the CPU.
    zuko's flow objects form reference cycles that keep their GPU tensors alive until Python's garbage collector
    runs, which it seldom does here (it counts objects, not bytes): without the collection after every chunk an
    evaluation reserved 11 GB on the 4 GB card (2026-12-12)."""
    thetas, logqs = [], []
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        u, lq = model(inp).rsample_and_log_prob((m,))
        shape = u.shape
        th = rep.inverse(u.double().cpu().reshape(-1, shape[-1]))
        lq = lq.double().cpu().reshape(-1) + rep.forward(th)[1]
        thetas.append(th.reshape(shape))
        logqs.append(lq.reshape(shape[:-1]))
        del u, lq
        gc.collect()
    return torch.cat(thetas).numpy(), torch.cat(logqs).numpy()


@torch.no_grad()
def log_q(model, rep, inp, theta):
    """log q(theta | input) for k pairs."""
    u, logdet = rep.forward(theta)
    return model(inp).log_prob(u.float().to(inp.device)).double().cpu().numpy() + logdet.numpy()


def coverage(model, rep, inp, theta_true, n=2000, chunk=10):
    """Expected coverage on k simulated data sets: joint highest-density regions and central intervals per
    parameter, at LEVELS. Returns curves and the largest deviation from nominal."""
    alpha, ranks = [], []
    for s in range(0, len(theta_true), chunk):
        th, lq = sample(model, rep, inp[s:s + chunk], n)
        lt = log_q(model, rep, inp[s:s + chunk], theta_true[s:s + chunk])
        alpha.append((lq > lt[None]).mean(0))
        ranks.append((th < theta_true[None, s:s + chunk]).mean(0))
    alpha, ranks = np.concatenate(alpha), np.concatenate(ranks)
    joint = np.array([(alpha <= a).mean() for a in LEVELS])
    marg = np.array([[(2 * np.abs(ranks[:, j] - 0.5) <= a).mean() for a in LEVELS] for j in range(ranks.shape[1])])
    return {"levels": LEVELS.tolist(), "joint": joint.tolist(), "marginal": marg.tolist(),
            "max_dev_joint": float(np.abs(joint - LEVELS).max()),
            "max_dev_marginal": np.abs(marg - LEVELS[None]).max(1).tolist()}


def wquantiles(x, w, qs=QUANTILES):
    order = np.argsort(x)
    x, w = x[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, cdf, x)


def stats(x, w=None):
    w = np.ones(len(x)) if w is None else w
    q = wquantiles(x, w)
    return {"mean": float(np.average(x, weights=w)), "q": dict(zip(map(str, QUANTILES), q.tolist()))}


def compare(npe, exact):
    """NPE against the exact posterior for one parameter (limits: README.md, Agreement limits)."""
    qn, qe = npe["q"], exact["q"]
    diff = npe["mean"] - exact["mean"]
    side = (qe["0.84"] - exact["mean"]) if diff > 0 else (exact["mean"] - qe["0.16"])
    w68 = (qn["0.84"] - qn["0.16"]) / (qe["0.84"] - qe["0.16"]) - 1
    w95 = (qn["0.975"] - qn["0.025"]) / (qe["0.975"] - qe["0.025"]) - 1
    return {"diff_sigma": diff / side, "w68_rel": w68, "w95_rel": w95,
            "pass": bool(abs(diff / side) <= 0.1 and abs(w68) <= 0.1 and abs(w95) <= 0.1)}
