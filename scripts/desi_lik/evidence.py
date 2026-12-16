"""Stage 2c: building blocks for the evidence network, whose output is ln B (w0waCDM : LCDM), and for the exact
ln B it is compared with. Pass criteria: README.md, Agreement limits.

- SignalBasis: the network's input. Data whitened block by block and projected on the directions that carry
  signal over both priors, so nothing is lost anywhere in the prior.
- EvidenceNet, train, logits: the classifier and its training on labels alone. Networks: the trained ones of a row.
- nautilus_lnz: exact ln Z by nested sampling on the simulator's likelihood.
- Grid: the same ln Z by direct integration, for rows without the CMB prior (for that one see evidence_cmb.py).
Every ln Z and ln B here is normalised over the simulation prior (w0 + wa < 0); add simulator.LN_CUT to a ln B
before comparing it with stage 1.
"""
import math
import multiprocessing as mp
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

import paths
from desi_lik.simulator import BOX, LN_CUT

SMOKE = bool(os.environ.get("EV_SMOKE"))     # tiny sizes and output under tmp/, to test the code path only
OUT = paths.TMP / "evidence_smoke" if SMOKE else paths.RESULTS / "stage2" / "evidence"
SIMS = paths.TMP / "evidence_smoke" / "sims" if SMOKE else paths.ROOT / "data" / "sims"
H_REF = 100.0                       # h r_d [Mpc] at which predictions are stored; the BAO numbers go as 1/(h r_d)
H_LO, H_HI = BOX["hrdrag"]
WORKERS = 10


def parallel(fn, tasks, workers=WORKERS):
    """[fn(t) for t in tasks] over forked processes, in order. fn may use objects that exist before the call."""
    global _FN
    _FN = fn
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_call, tasks, chunksize=1)


def as_completed(fn, tasks, workers=WORKERS):
    """Yield (task, fn(task)) as the results arrive, so that the parent process alone can write them to a file:
    appends from several processes at once lost a line on the Windows drive (2026-12-13)."""
    global _FN
    _FN = fn
    with mp.get_context("fork").Pool(workers) as pool:
        yield from pool.imap_unordered(_call_labelled, tasks)


def _call(task):
    return _FN(task)


def _call_labelled(task):
    return task, _FN(task)


class Whitener:
    """F^-1 x block by block (F F^T = noise covariance), concatenated: unit noise in every direction the
    likelihood sees (for supernovae the simulator has already projected the magnitude offset out)."""

    def __init__(self, sim):
        self.inv = {name: np.linalg.inv(part.F) for name, part in sim.parts.items()}

    def __call__(self, x):
        return np.concatenate([np.atleast_2d(x[name]) @ w.T for name, w in self.inv.items()], axis=1)


def blocks(sim):
    """Column range of each part in the whitened vector."""
    out, s = {}, 0
    for name, part in sim.parts.items():
        out[name] = slice(s, s + part.n)
        s += part.n
    return out


class SignalBasis:
    """z = (V^T y - c) / scale for a whitened data vector y. V: per block, the leading singular vectors of the
    noise-free predictions over both priors, the fewest for which the left-out part stays below tol noise units for
    a fraction q of the draws. Before the scaling, the noise in every kept direction is N(0, 1)."""

    def __init__(self, sim, y, tol=0.05, q=0.999):
        n = y.shape[1]
        self.mean = y.mean(0)
        cols, self.kept, self.std_all, self.left_out = [], {}, {}, {}
        for name, sl in blocks(sim).items():
            d = y[:, sl] - self.mean[sl]
            ev, vec = np.linalg.eigh(d.T @ d / len(d))
            vec = vec[:, ::-1]
            rest = np.linalg.norm(d, axis=1)
            k = 0
            while np.quantile(rest, q) > tol:
                k += 1
                rest = np.linalg.norm(d @ vec[:, k:], axis=1)
            v = np.zeros((n, k))
            v[sl] = vec[:, :k]
            cols.append(v)
            self.kept[name], self.left_out[name] = k, float(np.quantile(rest, q))
            self.std_all[name] = np.sqrt(np.clip(ev[::-1], 0, None)).tolist()
        self.V = np.concatenate(cols, axis=1)
        self.c = self.mean @ self.V
        self.scale = np.sqrt(((y - self.mean) @ self.V).var(0) + 1.0)
        self.is_bao = np.concatenate([np.full(self.kept[name], name == "bao") for name in self.kept])

    def project(self, y):
        """V^T y, not centred: the form in which the BAO part can be rescaled to another h r_d."""
        return y @ self.V

    def __call__(self, y):
        return (self.project(y) - self.c) / self.scale

    def arrays(self):
        return {"V": self.V, "c": self.c, "scale": self.scale, "is_bao": self.is_bao}


class Projector:
    """x -> V^T F^-1 x for data vectors or predictions given part by part, V from a SignalBasis (uncentred, so that the
    BAO part can be rescaled to another h r_d). The same numbers as SignalBasis.project(Whitener(x)) without ever
    forming the whitened vector, which has ~1800 entries in the supernova rows."""

    def __init__(self, sim, v):
        self.a = {name: np.linalg.solve(sim.parts[name].F.T, v[sl]).T for name, sl in blocks(sim).items()}

    def __call__(self, x):
        return sum(np.atleast_2d(x[name]) @ a.T for name, a in self.a.items())


# --- the network ------------------------------------------------------------------------------------------------
class Block(nn.Module):
    """Residual block, x + f(x)."""

    def __init__(self, width):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.f(x)


class EvidenceNet(nn.Module):
    """One logit. At the minimum of the cross-entropy on balanced classes it equals ln B."""

    def __init__(self, k, width=256, depth=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, width), nn.SiLU(), *[Block(width) for _ in range(depth)],
                                 nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


def cross_entropy(l1, l0):
    """Balanced binary cross-entropy from the logits of w0waCDM (l1) and LCDM (l0) data sets."""
    return 0.5 * (softplus(-l1).mean() + softplus(l0).mean())


@torch.no_grad()
def logits(net, z, batch=100_000):
    return torch.cat([net(z[i:i + batch]) for i in range(0, len(z), batch)])


def stored_batches(p1, p0, basis, half):
    """For train: random draws from stored predictions (projected, p1 of w0waCDM and p0 of LCDM, at h r_d = H_REF), with fresh
    noise and a fresh h r_d every time."""
    dev = p1.device
    c, scale = (torch.as_tensor(basis[k], dtype=torch.float32, device=dev) for k in ("c", "scale"))
    bao = torch.as_tensor(basis["is_bao"], device=dev)

    def batch():
        p = torch.cat([p1[torch.randint(len(p1), (half,), device=dev)], p0[torch.randint(len(p0), (half,), device=dev)]])
        r = H_REF / (H_LO + (H_HI - H_LO) * torch.rand(len(p), 1, device=dev))
        p = torch.where(bao, p * r, p)
        return (p - c + torch.randn_like(p)) / scale
    return batch


def train(net, batch, val, setting, log):
    """Train on balanced batches: batch() returns the inputs of setting["batch"] simulations, first half w0waCDM, second half
    LCDM. val = (z1, z0), scored at ten points of the run. Returns the history."""
    dev, half, steps = val[0].device, setting["batch"] // 2, setting["steps"]
    opt = torch.optim.Adam(net.parameters(), lr=setting["lr"])
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0)))))
    hist, run, t0 = [], torch.zeros((), device=dev), time.time()
    every = max(steps // 10, 1)
    for step in range(steps):
        out = net(batch())
        loss = cross_entropy(out[:half], out[half:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        run += loss.detach()
        if (step + 1) % every == 0 or step == steps - 1:
            net.eval()
            va = float(cross_entropy(logits(net, val[0]).double(), logits(net, val[1]).double()))
            net.train()
            hist.append({"step": step + 1, "train": float(run) / every, "val": va, "seconds": time.time() - t0})
            run.zero_()
            log(f"step {step + 1:6d}  train {hist[-1]['train']:.5f}  validation {va:.6f}  {time.time() - t0:6.0f} s")
            if not math.isfinite(va):
                raise RuntimeError("the validation loss is not finite")
    net.eval()
    return hist


class Networks:
    """The trained networks of one row (52_evidence_train.py). reduce(x) turns data vectors (dict of parts) into the numbers the
    networks start from, in numpy, so that worker processes can do it; calling the object with those gives ln B over the
    simulation prior for every network, (networks, N). to() puts them on the GPU: not before the workers are forked."""

    def __init__(self, sims, folder, setting, seeds):
        self.saved = [torch.load(folder / f"{setting}_s{s}.pt", weights_only=False, map_location="cpu") for s in seeds]
        self.sim, self.setting, self.basis = sims["w0wa"], self.saved[0]["setting"], self.saved[0]["basis"]
        if any(not np.array_equal(s["basis"][k], v) for s in self.saved for k, v in self.basis.items()):
            raise ValueError("the networks were trained on different inputs")
        self.k = self.basis["V"].shape[1]
        if self.sim.cmb:
            from desi_lik.wilks import Theory
            theory = Theory(self.sim)
            self.reduce = lambda x: theory.reduce(x)[0]
        else:
            self.reduce = Projector(self.sim, self.basis["V"])

    def to(self, device="cuda"):
        self.nets = [EvidenceNet(self.k, s["setting"]["width"], s["setting"]["depth"]).to(device) for s in self.saved]
        for net, s in zip(self.nets, self.saved):
            net.load_state_dict(s["state_dict"])
            net.eval()
        if self.sim.cmb:
            from desi_lik import evidence_cmb as ec
            self.inputs = ec.Inputs(ec.fast_theory(self.sim, device), **self.basis)
        self.device = device
        return self

    def __call__(self, p):
        if self.sim.cmb:
            z = torch.cat([self.inputs(v) for v in torch.as_tensor(p, dtype=torch.float32, device=self.device).split(100_000)])
        else:
            z = torch.as_tensor((p - self.basis["c"]) / self.basis["scale"], dtype=torch.float32, device=self.device)
        return np.stack([logits(n, z).double().cpu().numpy() for n in self.nets])


# --- exact ln Z -------------------------------------------------------------------------------------------------
def nautilus_lnz(sim, x, seed=1, n_live=1000, n_eff=10_000, chi2=None):
    """ln Z of one data set (dict of parts) over the simulation prior, by nested sampling. chi2: a function of the parameters
    theta (N, d) to use in place of the simulator's, if that one is too slow."""
    from nautilus import Prior, Sampler

    def loglike(theta):
        theta = np.atleast_2d(theta)
        out = np.full(len(theta), -1e300)
        ok = sim.in_support(theta)
        if ok.any():
            out[ok] = -0.5 * (chi2(theta[ok]) if chi2 else sim.chi2(theta[ok], x)["total"])
        return out

    prior = Prior()
    for p, lo, hi in zip(sim.params, sim.lo, sim.hi):
        prior.add_parameter(p, dist=(lo, hi))
    s = Sampler(prior, loglike, n_live=n_live, n_networks=1, vectorized=True, pass_dict=False, seed=seed)
    s.run(verbose=False, n_eff=n_eff)
    # nautilus normalises over the whole box; the simulation prior leaves out w0 + wa >= 0 and, in the CMB-prior row, most of
    # the box in Omega_m and H0
    lnz = float(s.log_z) - (LN_CUT if sim.model == "w0wa" else 0.0)
    if sim.cmb:
        from desi_lik.evidence_cmb import ln_box_over_prior
        lnz += ln_box_over_prior()
    return lnz


def _trapezoid(n, h):
    w = np.full(n, h)
    w[0] = w[-1] = h / 2
    return w


def _coarse(n, h):
    """Weights of the trapezoid rule on every second node (zero on the others)."""
    w = np.zeros(n)
    w[::2] = _trapezoid((n + 1) // 2, 2 * h)
    return w


def _ln_truncated(m, sig, s1, s2):
    """ln of the integral over s1 < s < s2 of s^-2 N(s; m, sig^2), for sig << s1 (here sig / s is about 0.3%).
    s^-2 is expanded to second order around s0, the point of the interval closest to m. When m lies outside the
    interval the tail is written with erfcx and its factor exp(-t0^2 / 2) taken out, so nothing underflows however far
    out m is."""
    u1, u2 = (s1 - m) / sig, (s2 - m) / sig
    s0 = m.clamp(s1, s2)
    norm = 1 / math.sqrt(2 * math.pi)
    # peak inside: moments of the truncated normal about its peak
    f1, f2 = norm * torch.exp(-0.5 * u1 ** 2), norm * torch.exp(-0.5 * u2 ** 2)
    m0 = torch.special.ndtr(u2) - torch.special.ndtr(u1)
    j1, j2 = f1 - f2, m0 + u1 * f1 - u2 * f2
    # peak outside: the same moments about the nearer edge, at distance lo (the far edge is at hi), over exp(-lo^2 / 2)
    below = m < s1
    lo, hi = torch.where(below, u1, -u2).clamp(min=0), torch.where(below, u2, -u1).clamp(min=0)
    far = torch.exp(-0.5 * (hi ** 2 - lo ** 2).clamp(min=0))
    r2 = math.sqrt(0.5)
    t0 = 0.5 * (torch.special.erfcx(lo * r2) - torch.special.erfcx(hi * r2) * far)
    t1, t2 = norm * (1 - far), t0 + norm * (lo - hi * far)
    t1, t2 = t1 - lo * t0, t2 - 2 * lo * t1 + lo ** 2 * t0
    inside = (m >= s1) & (m <= s2)
    m0 = torch.where(inside, m0, t0)
    j1 = torch.where(inside, j1, torch.where(below, t1, -t1))
    j2 = torch.where(inside, j2, t2)
    eps = sig / s0
    val = m0 - 2 * eps * j1 + 3 * eps ** 2 * j2
    return torch.log(val.clamp(min=0)) + torch.log(sig) - 2 * torch.log(s0) - 0.5 * torch.where(inside, 0.0, lo ** 2)


class GridData:
    """What the grid needs from data and predictions of one row: the whitened BAO vector, and for supernovae the
    whitened vector projected on every direction in which the predictions of the two models vary (what is left out
    stays below tol noise units in all of 2 n prior draws). data() adds one column, the squared length of the data
    outside those directions: it is the same for every parameter value, but makes ln Z absolute."""

    def __init__(self, sims, n=5000, tol=0.005, seed=0):
        sim = sims["w0wa"]
        self.nb = sim.parts["bao"].n
        self.wb = np.linalg.inv(sim.parts["bao"].F)
        self.ks = 0
        if "sn" in sim.parts:
            rng = np.random.default_rng(seed)
            self.ws = np.linalg.inv(sim.parts["sn"].F)
            w = np.concatenate([m.predict(m.sample_prior(rng, n))["sn"] for m in sims.values()]) @ self.ws.T
            self.mean = w.mean(0)
            w -= self.mean
            vec = np.linalg.eigh(w.T @ w)[1][:, ::-1]
            while np.linalg.norm(w - (w @ vec[:, :self.ks]) @ vec[:, :self.ks].T, axis=1).max() > tol:
                self.ks += 1
            self.a = vec[:, :self.ks].T @ self.ws
            self.c = vec[:, :self.ks].T @ self.mean

    def model(self, mu):
        out = [mu["bao"] @ self.wb.T]
        if self.ks:
            out.append(mu["sn"] @ self.a.T - self.c)
        return np.concatenate(out, axis=1)

    def data(self, x):
        x = {name: np.atleast_2d(v) for name, v in x.items()}
        out = self.model(x)
        rest = np.zeros(len(out))
        if self.ks:
            rest = ((x["sn"] @ self.ws.T - self.mean) ** 2).sum(1) - (out[:, self.nb:] ** 2).sum(1)
        return np.column_stack([out, rest])


class Grid:
    """Exact ln Z of one model by direct integration, for rows without the CMB prior: trapezoid rule in Omega_m (and
    in w0 and wa up to w0 + wa = 0), with h r_d integrated analytically, because the whitened BAO predictions are
    G s with s = H_REF / (h r_d) and the likelihood is Gaussian in s (supernovae do not depend on h r_d). lnz returns
    the result of the full grid and of the grid with every second node, whose difference shows whether the steps are
    small enough. gd: the row's GridData."""

    def __init__(self, sim, gd, d_omm=None, h=0.025):
        if sim.cmb:
            raise NotImplementedError("the CMB prior needs nested sampling")
        self.sim, self.gd, self.d_omm, self.h = sim, gd, d_omm, h
        lo, hi = BOX["omm"]
        # LCDM: 5e-6, because data far from LCDM squeeze its posterior against the edge of the Omega_m prior
        d_omm = d_omm or (0.002 if sim.model == "w0wa" else 5e-6)
        n = round((hi - lo) / d_omm) + 1
        if n % 2 == 0 or round(1 / h) % 2:
            raise ValueError("every-second-node check needs an even number of steps")
        omm = np.linspace(lo, hi, n)
        wf, wc = _trapezoid(n, d_omm) / (hi - lo), _coarse(n, d_omm) / (hi - lo)
        if sim.model == "w0wa":
            nodes, vf, vc = [], [], []
            (a0, a1), (b0, b1) = BOX["w"], BOX["wa"]
            m = round((a1 - a0) / h) + 1
            uf, uc = _trapezoid(m, h), _coarse(m, h)
            for i, w0 in enumerate(np.linspace(a0, a1, m)):
                top = min(b1, -w0)
                k = round((top - b0) / h) + 1
                wa = np.minimum(np.linspace(b0, top, k), -w0 - 1e-9)     # the simulator needs w0 + wa < 0
                nodes.append(np.column_stack([np.full(k, w0), wa]))
                vf.append(uf[i] * _trapezoid(k, h))
                vc.append(uc[i] * _coarse(k, h) if uc[i] > 0 else np.zeros(k))
            nodes, vf, vc = np.concatenate(nodes), np.concatenate(vf), np.concatenate(vc)
            area = (a1 - a0) * (b1 - b0) * math.exp(LN_CUT)
            if abs(vf.sum() / area - 1) > 1e-9 or abs(vc.sum() / area - 1) > 1e-9:
                raise ValueError("the w0-wa weights do not add up to the prior area")
            self.phi = np.column_stack([np.repeat(omm, len(nodes)), np.tile(nodes, (n, 1))])
            self.plane = np.tile(vc > 0, n)              # every second node in w0 and wa, all in Omega_m
            wf, wc = np.kron(wf, vf / area), np.kron(wc, vc / area)
        else:
            self.phi = omm[:, None]
        with np.errstate(divide="ignore"):
            self.logw = np.log(np.column_stack([wf, wc]))

    def theta(self, phi):
        cols = {"omm": phi[:, 0], "hrdrag": np.full(len(phi), H_REF)}
        if self.sim.model == "w0wa":
            cols.update(w=phi[:, 1], wa=phi[:, 2])
        return np.column_stack([cols[p] for p in self.sim.params])

    def thinned(self, g):
        """The same model on every second node in w0 and wa, with its predictions picked out of g."""
        grid = Grid(self.sim, self.gd, d_omm=self.d_omm, h=2 * self.h)
        if not np.allclose(grid.phi, self.phi[self.plane], rtol=0, atol=1e-12):
            raise ValueError("the thinned grid is not a subset of this one")
        return grid, g[self.plane]

    def predictions(self, path=None):
        """GridData.model of the predictions at h r_d = H_REF for every node, float32, cached in path."""
        if path is not None and path.exists():
            g = np.load(path)
            if g.shape == (len(self.phi), self.gd.nb + self.gd.ks):
                return g
        parts = np.array_split(self.phi, max(len(self.phi) // 5_000, 1))
        g = np.concatenate(parallel(lambda q: self.gd.model(self.sim.predict(self.theta(q))).astype(np.float32), parts))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, g)
        return g

    def lnz(self, g, d, device="cuda", drop=30.0):
        """(N, 2): ln Z of each data set on the full and on the half-density grid. g: predictions(); d: GridData.data
        of the data sets. For each data set a float32 pass finds the nodes whose integrand is within exp(-drop) of the
        largest; only those are summed, in float64 (the others could add at most 1e-6 to ln Z)."""
        nb = self.gd.nb
        gb, gs = (torch.as_tensor(v, device=device) for v in (g[:, :nb], g[:, nb:]))
        a32, half32 = (gb * gb).sum(1), 0.5 * (gs * gs).sum(1)
        sig32 = a32.rsqrt()
        logw = torch.as_tensor(self.logw, dtype=torch.float64, device=device)
        d = torch.as_tensor(np.atleast_2d(d), dtype=torch.float64, device=device)
        s1, s2 = H_REF / H_HI, H_REF / H_LO
        const = math.log(H_REF / (H_HI - H_LO)) + 0.5 * math.log(2 * math.pi)      # d(h r_d) = H_REF ds / s^2
        out = []
        for di in d:
            y, z, rest = di[:nb], di[nb:-1], di[-1]
            b = gb @ y.float()
            m = b / a32
            edge = torch.maximum(s1 - m, m - s2).clamp(min=0) / sig32        # distance of the peak from the prior range
            e = 0.5 * (b * m - edge ** 2) + gs @ z.float() - half32
            keep = (e > e.max() - drop).nonzero().squeeze(1)
            gk, gz = gb[keep].double(), gs[keep].double()
            a = (gk * gk).sum(1)
            b = gk @ y
            li = (const + _ln_truncated(b / a, a.rsqrt(), s1, s2) - 0.5 * ((y * y).sum() - b * b / a)
                  - 0.5 * ((gz - z) ** 2).sum(1) - 0.5 * rest)
            out.append(torch.logsumexp(li[:, None] + logw[keep], 0))
        return torch.stack(out).cpu().numpy()
