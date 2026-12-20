"""Stage 4: dark energy with other forms of w(a). Forms, priors and limits: README.md, one folder up.

PHYSICS   how the density of dark energy evolves: ln f(a) = ln rho(a) / rho(1) and 1 + w(a), from two numbers (q1, q2)
FORMS     what is sampled: parameters, uniform priors (DESI, arXiv 2503.14743, Table I) and how they give (q1, q2); wcdm, mirage
          and thawcal are lines in the (w0, wa) plane of cpl and need no spectra of their own
Geometry  BAO, supernovae and H0 from theta_MC, as cmb_full.Geometry, for any form
Distance  BAO + DESI's compressed CMB prior for any form: used to find where the networks are needed
camb_params, run   CAMB with a table of w(a), many runs side by side
Like      the likelihood of stage 3 with one set of networks for all forms. Their inputs are the six CMB parameters and the
          principal components of two functions that every form has: ln(1 + dark energy / matter) and Omega_DE (1 + w)

Points x (N, 8) as cmb_full.NAMES, with (q1, q2) in place of (w, wa).
"""
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn.functional import softplus

import paths
from desi_lik import cmb_full as cf
from desi_lik import wilks

OUT = paths.RESULTS / "stage4"
LN10 = math.log(10)
B = 0.5                                                            # the constant of algebraic thawing
_EIN = [(-1) ** (k + 1) / (k * math.factorial(k)) for k in range(1, 23)]


# ------------------------------------------------------------------------------------------------------- the densities
def _ein(a):
    """sum over k of (-1)^(k + 1) a^k / (k k!) = E1(a) + gamma + ln a, for 0 <= a <= 1."""
    s = torch.zeros_like(a)
    for c in reversed(_EIN):
        s = (s + c) * a
    return s


_EIN1 = float(_ein(torch.tensor(1.0, dtype=torch.float64)))
# w = q1 + q2 g(a) gives ln f = -3 (1 + q1) ln a + 3 q2 G(a), with G(a) the integral of g / a from a to 1
G_SMALL = {"cpl": lambda a, x: 1 - a, "ba": lambda a, x: (1 - a) / (a ** 2 + (1 - a) ** 2), "exp": lambda a, x: torch.expm1(1 - a),
           "log": lambda a, x: -x, "jbp": lambda a, x: a * (1 - a)}
G_BIG = {"cpl": lambda a, x: -x - (1 - a), "ba": lambda a, x: 0.5 * torch.log1p((1 / a - 1) ** 2),
         "exp": lambda a, x: (1 - math.e) * x + math.e * (_ein(a) - _EIN1), "log": lambda a, x: 0.5 * x ** 2,
         "jbp": lambda a, x: 0.5 * (1 - a) ** 2}


def transition(D, ode, om):
    """log10(1 + z_t) of emergent dark energy, where its density equals that of matter."""
    lr = torch.log((ode / om).clamp(min=1e-12))
    s = lr / (3 * LN10)
    for _ in range(12):
        s = s + (lr + softplus(-2 * D * s) - math.log(2) - 3 * LN10 * s) / (2 * D * torch.sigmoid(-2 * D * s) + 3 * LN10)
    return s


class Physics:
    """a, lna: (M,) or (N, M); q1, q2, ode (omega of dark energy today) and om (of matter today): (N, 1)."""

    def __init__(self, name):
        self.name = name

    def lnf(self, a, lna, q1, q2, ode, om):
        if self.name in G_BIG:
            return -3 * (1 + q1) * lna + 3 * q2 * G_BIG[self.name](a, lna)
        if self.name == "thawalg":                                 # q = (w0, p)
            p = q2.clamp(min=1e-6)
            return -3 * (1 + q1) * (1 + B) / p * torch.expm1(p / 3 * torch.log((a ** 3 + B) / (1 + B)))
        if self.name == "emergent":                                # q1 = Delta
            st = transition(q1, ode, om)
            return softplus(-2 * q1 * st) - softplus(2 * q1 * (-lna / LN10 - st))
        raise ValueError(self.name)

    def onepw(self, a, lna, q1, q2, ode, om, st=None):
        """1 + w."""
        if self.name in G_SMALL:
            return 1 + q1 + q2 * G_SMALL[self.name](a, lna)
        if self.name == "thawalg":
            return (1 + q1) * a ** 3 * ((a ** 3 + B) / (1 + B)) ** (q2 / 3 - 1)
        st = transition(q1, ode, om) if st is None else st
        return -2 * q1 / (3 * LN10) * torch.sigmoid(2 * q1 * (-lna / LN10 - st))


PHYSICS = {k: Physics(k) for k in ("cpl", "ba", "exp", "log", "jbp", "thawalg", "emergent")}
NEW = ("ba", "exp", "log", "jbp", "thawalg", "emergent")           # those that need CAMB spectra of their own


class Form:
    def __init__(self, physics, params, box, label, expand=None, valid=None):
        self.physics, self.params, self.box, self.label = physics, params, box, label
        self._expand, self._valid, self.k = expand, valid, len(params)
        self.volume = float(np.prod([b - a for a, b in box]))

    def expand(self, q):
        """Sampled parameters (N, k), numpy or torch -> (q1, q2) as two columns."""
        c = [q[:, i] for i in range(self.k)]
        c = self._expand(*c) if self._expand else (c + [0 * c[0]])[:2]
        return torch.stack(list(c), 1) if torch.is_tensor(q) else np.column_stack(c)

    def valid(self, q):
        ok = (q[:, 0] > self.box[0][0]) & (q[:, 0] < self.box[0][1])
        for i in range(1, self.k):
            ok = ok & (q[:, i] > self.box[i][0]) & (q[:, i] < self.box[i][1])
        if self._valid:
            e = self.expand(q)
            ok = ok & self._valid(e[:, 0], e[:, 1])
        return ok


_BOX, _neg = [(-3.0, 1.0), (-3.0, 2.0)], lambda a, b: a + b < 0
FORMS = {
    "cpl": Form("cpl", ["w0", "wa"], _BOX, "CPL: w0 + wa(1 − a)", valid=_neg),
    "ba": Form("ba", ["w0", "wa"], _BOX, "BA", valid=_neg),
    "exp": Form("exp", ["w0", "wa"], _BOX, "EXP", valid=_neg),
    "log": Form("log", ["w0", "wa"], _BOX, "LOG", valid=_neg),
    "jbp": Form("jbp", ["w0", "wa"], _BOX, "JBP", valid=_neg),
    "jbpwide": Form("jbp", ["w0", "wa"], [(-3.0, 1.0), (-6.0, 6.0)], "JBP, wide prior", valid=_neg),
    "wcdm": Form("cpl", ["w0"], [(-3.0, 1.0)], "constant w", valid=_neg),
    "mirage": Form("cpl", ["w0"], [(-3.0, 1.0)], "mirage", lambda w: (w, -3.66 * (1 + w)), _neg),
    "thawcal": Form("cpl", ["w0"], [(-3.0, 1.0)], "thawing (calibrated)", lambda w: (w, -1.58 * (1 + w)), _neg),
    "thawalg": Form("thawalg", ["w0", "p"], [(-1.0, 1.0), (0.0, 30.0)], "thawing (algebraic)"),
    "emergent": Form("emergent", ["Delta"], [(-3.0, 10.0)], "emergent"),
}


# ------------------------------------------------------------------------------------------------- where the networks are valid
class Region:
    """The points (q1, q2) the networks of one physics are trained on. cpl: the box of stage 3 and, below its wa = -3, a second one
    (EXTRA) that mirage needs. The others: an ellipse of RADIUS sigma around our own BAO + compressed CMB fits, cut at the widest
    prior of the forms with this physics (results/stage4/regions.json). In all of them dark energy must stay below EARLY times the
    matter when the CMB forms: without this cut a few points with up to 25% spoiled the training (2026-12-19)."""
    RADIUS = 5.0
    EARLY = 0.03
    EXTRA = ((-0.7, 0.6), (-5.9, -2.6))

    def __init__(self, physics):
        self.physics = physics
        self.k = 1 if physics == "emergent" else 2
        self.boxes = [f.box for f in FORMS.values() if f.physics == physics]
        self.box = [(min(b[i][0] for b in self.boxes if len(b) > i), max(b[i][1] for b in self.boxes if len(b) > i)) for i in range(self.k)]
        if physics == "cpl":
            self.box = [(-3.0, 1.0), (self.EXTRA[1][0], 2.0)]      # mirage goes below wa = -3; the priors are the forms' own
        if physics != "cpl":
            d = json.loads((OUT / "regions.json").read_text(encoding="utf-8"))[physics]
            self.centre, self.chol = np.array(d["centre"]), np.array(d["chol"])

    def early(self, q):
        """Dark energy over matter at z = 1096 for (N, 2) points, numpy or torch, for a density ratio of 2.2 today."""
        t = q if torch.is_tensor(q) else torch.as_tensor(np.asarray(q, dtype=float))
        x, one = torch.full((1,), -7.0, device=t.device, dtype=t.dtype), torch.ones_like(t[:, :1])
        r = 2.2 * torch.exp(PHYSICS[self.physics].lnf(torch.exp(x), x, t[:, :1], t[:, 1:2], 2.2 * one, one) + 3 * x)[:, 0]
        return r if torch.is_tensor(q) else r.numpy()

    def radius(self, q):
        """How far out a point lies, 1 at the edge of the region (the box or ellipse, or the limit on early dark energy): numpy or
        torch (N, 2) -> (N,)."""
        r, e = self._radius(q), self.early(q) / self.EARLY
        return torch.maximum(r, e) if torch.is_tensor(q) else np.maximum(r, e)

    def _radius(self, q):
        if self.physics == "cpl":
            w, v = q[:, 0], q[:, 1]
            box = lambda b: [abs(2 * c - a0 - a1) / (a1 - a0) for c, (a0, a1) in zip((w, v), b)]  # noqa: E731
            main, extra = box(cf.W_BOX) + [1 + (w + v - cf.W_CUT)], box(self.EXTRA)
            if torch.is_tensor(q):
                return torch.minimum(torch.stack(main, 1).amax(1), torch.stack(extra, 1).amax(1))
            return np.minimum(np.max(main, 0), np.max(extra, 0))
        if torch.is_tensor(q):
            c, L = (torch.as_tensor(v, device=q.device, dtype=q.dtype) for v in (self.centre, np.linalg.inv(self.chol)))
            return ((q[:, :self.k] - c) @ L.T).norm(dim=1) / self.RADIUS
        return np.linalg.norm((q[:, :self.k] - self.centre) @ np.linalg.inv(self.chol).T, axis=1) / self.RADIUS

    def inside(self, q):
        ok = self.radius(q) < 1
        for i in range(self.k):
            ok = ok & (q[:, i] > self.box[i][0]) & (q[:, i] < self.box[i][1])
        if self.physics not in ("thawalg", "emergent"):
            ok = ok & (q[:, 0] + q[:, 1] < 0)
        return ok

    def draw(self, rng, n, power=2.5):
        """n points, denser in the middle than uniform."""
        out, have = [], 0
        while have < n:
            m = 4 * n
            if self.physics == "cpl":
                q = np.vstack([np.column_stack([rng.uniform(*b, m) for b in cf.W_BOX]),
                               np.column_stack([rng.uniform(*b, m // 4) for b in self.EXTRA])])
                rng.shuffle(q)
            else:
                z = rng.standard_normal((m, self.k))
                z *= (self.RADIUS * rng.random(m) ** (1 / (power if self.k == 2 else 1.5)) / np.linalg.norm(z, axis=1))[:, None]
                q = self.centre + z @ self.chol.T
                if self.k == 1:
                    q = np.column_stack([q, np.zeros(m)])
            q = q[self.inside(q)]
            out.append(q)
            have += len(q)
        return np.concatenate(out)[:n]


def draw_cmb(n, seed, radius=7.0):
    """The six CMB parameters as in stage 3 (scripts/76 draw): the ball of results/stage3/region.npz."""
    from scipy.stats import norm, qmc
    with np.load(paths.RESULTS / "stage3" / "region.npz") as d:
        centre, chol = d["centre"], d["chol"]
    u = qmc.Sobol(7, seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    z = norm.ppf(np.clip(u[:, :6], 1e-12, 1 - 1e-12))
    z *= (radius * u[:, 6] ** (1 / 3) / np.linalg.norm(z, axis=1))[:, None]
    return centre + z @ chol.T


# ------------------------------------------------------------------------------------------------------------------- geometry
class _AnyForm:
    """The density of the form inside wilks.Theory and cmb_full.Geometry."""

    def _a4e2(self, a, lna, nu, h2, ocb, q1, q2):
        ode = h2 - ocb - self.om_rad - self.om_nu0
        return ocb * a + self.om_rad + nu + ode * torch.exp(4 * lna + self.physics.lnf(a, lna, q1, q2, ode, ocb + self.om_nu0))


class Geometry(_AnyForm, cf.Geometry):
    def __init__(self, physics, sn=None):
        self.physics, self.region = PHYSICS[physics], Region(physics)
        super().__init__(sn)

    def _draws(self, rng, n=20_000):
        """Points all over the region, to find the directions in which the supernova part moves."""
        q = np.vstack([self.region.draw(rng, 2 * n), np.tile([[-1.0, 0.0]] if self.physics.name != "emergent" else [[0.0, 0.0]], (n, 1))])
        h0 = np.sqrt(0.1424 / rng.uniform(0.15, 0.6, 3 * n)) * 100
        return np.column_stack([rng.uniform(0.132, 0.153, 3 * n), h0, rng.uniform(0.0212, 0.0235, 3 * n), q])

    def points(self, x, steps=None):
        p = super().points(x, steps or (5 if getattr(self, "guess", None) is not None else 12))
        miss = (self.theta_mc(p) - x[:, 2]).abs() > 1e-6 * x[:, 2]           # no universe has this theta_MC: no H0, as in CAMB
        return torch.cat([p[:, :1], torch.where(miss, math.nan, p[:, 1])[:, None], p[:, 2:]], 1)

    def learn_guess(self, x):
        """As cmb_full.Geometry, from the points that have a solution for H0 at all, and for forms with one parameter, whose second
        column never changes."""
        self.guess = None
        h = self.points(x)[:, 1]
        ok = torch.isfinite(h) & (h > 21) & (h < 99)
        x, h = x[ok], h[ok]
        v = torch.stack([x[:, 0], x[:, 0] + x[:, 1], x[:, 2], x[:, 6], x[:, 7]], 1)
        sd = v.std(0)
        self.guess = [v.mean(0), torch.where(sd > 0, sd, torch.ones_like(sd)), None]
        A = self._cubic(x)
        G = A.T @ A
        self.guess[2] = torch.linalg.solve(G + 1e-10 * G.diagonal().mean() * torch.eye(len(G), device=G.device, dtype=G.dtype), A.T @ torch.log(h))

    def z_transition(self, p):
        """log10(1 + z_t), for emergent dark energy."""
        ode = (p[:, 1:2] / 100) ** 2 - p[:, :1] - self.om_rad - self.om_nu0
        return transition(p[:, 3:4], ode, p[:, :1] + self.om_nu0)[:, 0]

    def early(self, p):
        """Dark energy over matter at z = 1096 and z = 89, in per cent."""
        x = torch.tensor([-7.0, -4.5], device=p.device, dtype=p.dtype)
        om = p[:, :1] + self.om_nu0
        ode = ((p[:, 1:2] / 100) ** 2 - om - self.om_rad).clamp(min=1e-8)
        return 100 * ode / om * torch.exp(self.physics.lnf(torch.exp(x), x, p[:, 3:4], p[:, 4:5], ode, om) + 3 * x)

    def summary(self, p):
        """The two functions of the network input at the nodes: ln(1 + dark energy / matter), Omega_DE (1 + w); then early(p)."""
        x = torch.as_tensor(NODES, device=p.device)
        a, q1, q2 = torch.exp(x), p[:, 3:4], p[:, 4:5]
        om = p[:, :1] + self.om_nu0
        ode = ((p[:, 1:2] / 100) ** 2 - om - self.om_rad).clamp(min=1e-8)
        lr = torch.log(ode / om) + self.physics.lnf(a, x, q1, q2, ode, om) + 3 * x
        return torch.cat([softplus(lr), torch.sigmoid(lr) * self.physics.onepw(a, x, q1, q2, ode, om), self.early(p)], 1)


NODES = np.concatenate([np.array([-7.0, -4.5]), np.linspace(-3.0, -0.52, 32), np.linspace(-0.5, 0.0, 26)])


class Distance(_AnyForm, wilks.Theory):
    """BAO + DESI's compressed CMB prior, for the region of the networks only."""

    def __init__(self, physics):
        from desi_lik.simulator import Simulator
        self.physics = PHYSICS[physics]
        sim = Simulator(["bao", "cmbprior"], "w0wa")
        super().__init__(sim)
        y, rest = self.reduce(sim.observed())
        self.y, self.rest = y[0], float(rest[0])

    def chi2(self, p):
        return ((self(p) - torch.as_tensor(self.y, device=p.device)) ** 2).sum(1) + self.rest


# ----------------------------------------------------------------------------------------------------------------------- CAMB
def w_table(physics, q1, q2, st=None, n=3000):
    """a and w(a) for CAMB; st: log10(1 + z_t) of emergent dark energy."""
    a = np.logspace(-6, 0, n)
    a[-1] = 1.0
    t = torch.as_tensor(a)
    one = lambda v: torch.tensor([[float(v)]], dtype=torch.float64)  # noqa: E731
    v = PHYSICS[physics].onepw(t, torch.log(t), one(q1), one(q2), None, None, None if st is None else one(st))
    return a, v[0].numpy() - 1


def camb_params(physics, x, st=None):
    """cmb_full.camb_params for any form: the same settings, with a table of w(a) in place of w0 and wa."""
    if physics == "cpl":
        return cf.camb_params(x)
    import camb
    p = dict(zip(cf.NAMES, (float(v) for v in x)))
    cp = camb.CAMBparams()
    cp.set_dark_energy_w_a(*w_table(physics, p["w"], p["wa"], st), "ppf")
    out = camb.set_params(
        cp=cp, ombh2=p["ombh2"], omch2=p["omch2"], cosmomc_theta=p["theta"] / 100, theta_H0_range=[20, 100], H0=None,
        mnu=0.06, nnu=3.044, num_massive_neutrinos=1, omk=0, tau=p["tau"], As=1e-10 * np.exp(p["logA"]), ns=p["ns"],
        bbn_predictor="PArthENoPE_880.2_standard.dat", halofit_version="mead2016", NonLinear="NonLinear_both",
        recfast_approx_model="planck", lmax=4000, lens_potential_accuracy=4)
    out.set_matter_power(redshifts=[0.0])
    return out


def _run(job):
    """(spectra, H0, r_d, D_A(z_da), H(z_h)) at one point, or None if CAMB has no solution there."""
    physics, x, st, z_da, z_h, dtype = job
    from camb.baseconfig import CAMBError
    try:
        pars = camb_params(physics, x, st)
        y, r = cf.spectra(pars)
    except CAMBError:
        return None
    return (y.astype(dtype), pars.H0, r.get_derived_params()["rdrag"], None if z_da is None else r.angular_diameter_distance(z_da),
            None if z_h is None else r.hubble_parameter(z_h))


def run(jobs, z_da=None, z_h=None, dtype=np.float64, processes=3, threads=4, report=500, label=""):          # 0.8 GB per process
    """jobs: (physics, x, st). Yields (index, result) in order."""
    before = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = str(threads)                   # read by the new processes, not by this one
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as pool:
            for i, r in enumerate(pool.map(_run, ((k, np.asarray(x), st, z_da, z_h, dtype) for k, x, st in jobs), chunksize=1)):
                if report and (i + 1) % report == 0:
                    s = time.perf_counter() - t0
                    print(f"{label} {i + 1}/{len(jobs)} CAMB runs, {3600 * (i + 1) / s:.0f} per hour", flush=True)
                yield i, r
    finally:
        if before is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = before


# ------------------------------------------------------------------------------------------------------------------- networks
class Inputs:
    """Network inputs z and the polynomial they correct: whitened CMB parameters, powers of tau, the principal components of the two
    functions of Geometry.summary and the two shares of early dark energy. d: centre, chol, radius of the CMB region; mean, vec,
    scale of the components."""

    def __init__(self, d, device="cuda"):
        t = lambda v: torch.as_tensor(np.asarray(v), device=device)  # noqa: E731
        self.c, self.inv = t(d["centre"]), t(np.linalg.inv(d["chol"]) / d["radius"])
        self.mean, self.vec, self.scale = t(d["mean"]), t(d["vec"]), t(d["scale"])
        n = 8 + len(d["scale"])
        self.iu = torch.triu_indices(n, n, device=device)

    def __call__(self, x, s):
        z = torch.cat([(x[:, :6] - self.c) @ self.inv.T, ((s[:, :-2] - self.mean) @ self.vec) / self.scale, s[:, -2:]], 1)
        t = ((x[:, 5] - 0.0544) / 0.044)[:, None]
        poly = torch.cat([torch.ones_like(t), z, z[:, self.iu[0]] * z[:, self.iu[1]]] + [t ** k for k in range(3, 8)], 1)
        return torch.cat([z, t, t ** 2, t ** 3], 1).float(), poly


def components(s, tol=1e-6, most=16):
    """Principal components of the functions s (N, M), each function block in units of its spread. Returns mean, vec (M, K) and
    scale so that the K components have unit size on the training points."""
    half = s.shape[1] // 2
    w = np.concatenate([np.full(half, 1 / s[:, :half].std()), np.full(half, 1 / s[:, half:].std())])
    mean = s.mean(0)
    u, sv, v = np.linalg.svd((s - mean) * w, full_matrices=False)
    left = 1 - np.cumsum(sv ** 2) / (sv ** 2).sum()
    k = min(int(np.argmax(left < tol)) + 1, most)
    vec = (v[:k] * w).T
    scale = np.abs((s - mean) @ vec).max(0)
    return mean, vec, scale, float(left[k - 1])


def train(z, poly, c, seed, steps=30_000, batch=512, width=256, depth=3, warm=1000, label=""):
    """One network on the targets c: a quadratic fit plus a network for what is left (as cmb_full.train)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(z))
    va, tr = perm[:max(20, len(z) // 10)], perm[max(20, len(z) // 10):]
    beta = torch.linalg.lstsq(poly[tr], c[tr], driver="gels").solution
    res = c - poly @ beta
    scale = res[tr].std(0)
    t, w = (res / scale).float(), (scale ** 2).float()
    torch.manual_seed(seed)
    net = cf.mlp(z.shape[1], c.shape[1], width, depth).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * i / steps)))
    zt, tt, zv, tv = z[tr], t[tr], z[va], t[va]
    norm, best, state = w.sum(), math.inf, None
    for i in range(steps):
        b = torch.randint(len(zt), (batch,), device="cuda")
        loss = ((net(zt[b]) - tt[b]) ** 2 @ w).mean() / norm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 200 == 199:
            with torch.no_grad():
                v = float(((net(zv) - tv) ** 2 @ w).mean())
            if v < best:
                best, state = v, {k: a.clone() for k, a in net.state_dict().items()}
    print(f"  {label}seed {seed}: mean chi2 of the quadratic fit {float((res[va] ** 2).sum(1).mean()):.3g}, with the network {best:.3g}", flush=True)
    return dict(state={k: a.cpu() for k, a in state.items()}, beta=beta.cpu(), scale=scale.cpu(), width=width, depth=depth, val_chi2=best,
                n_in=z.shape[1], n_out=c.shape[1])


class Targets(cf.Targets):
    """cmb_full.Targets with the principal components from the smaller of the two possible matrices (the full decomposition of
    thousands of spectra is slow); the same components to rounding."""

    def __init__(self, x, y, ref, metric, maps, tol=2e-3):
        self.ref, self.maps = ref, maps
        self.L = np.linalg.cholesky(metric)
        self.stt, self.see = cf.sigma_low(ref)
        self.basis = {}
        for k, v in self.raw(x, y).items():
            mean = v.mean(0)
            v = v - mean
            if v.shape[1] <= len(v):
                w = np.linalg.svd(v, full_matrices=False)[2]
            else:
                lam, u = np.linalg.eigh(v @ v.T)
                keep = lam[::-1] > 1e-13 * lam[-1]
                w = np.linalg.qr(v.T @ u[:, ::-1][:, keep])[0].T
            left = np.sqrt(np.cumsum(((v @ w.T) ** 2)[:, ::-1], axis=1))[:, ::-1].max(0)
            n = int(np.argmax(np.append(left, 0.0) <= tol))
            self.basis[k] = (mean, w[:n])
        self.sizes = {k: len(w) for k, (_, w) in self.basis.items()}


class Emulator:
    """Mean of several networks: (x, summary functions) -> coefficients of cmb_full.Targets."""

    def __init__(self, members, inputs, device="cuda"):
        self.inputs, self.nets = Inputs(inputs, device), []
        for m in members:
            net = cf.mlp(m["n_in"], m["n_out"], m["width"], m["depth"]).to(device)
            net.load_state_dict(m["state"])
            self.nets.append((net.eval(), m["beta"].to(device), m["scale"].to(device)))

    @torch.no_grad()
    def __call__(self, x, s, every=False):
        z, poly = self.inputs(x, s)
        out = [poly @ beta + net(z).double() * scale for net, beta, scale in self.nets]
        return torch.stack(out) if every else sum(out) / len(out)


class Like(cf.FullLike):
    """cmb_full.FullLike for one physics, with DESI's CMB data ("desi", or "desi.none" without the lensing data)."""

    def __init__(self, pack, physics, sn=None, which="desi", device="cuda"):
        self.which, self.lens_set = which.split(".") if "." in which else (which, which)
        self.sn, self.device = sn, device
        self.em = Emulator(pack["members"], pack["inputs"], device)
        self.red = cf.Reduced(pack["red"], device)
        self.geo = Geometry(physics, sn).to(device)
        rng = np.random.default_rng(0)
        self.geo.learn_guess(torch.as_tensor(np.column_stack([draw_cmb(16_384, 1), self.geo.region.draw(rng, 16_384)]), device=device))
        self.slices, self.basis, i = {}, {}, 0
        for k, (m, w) in pack["basis"].items():
            self.slices[k] = slice(i, i + len(w))
            i += len(w)
            self.basis[k] = tuple(torch.as_tensor(v, device=device) for v in (m, w))
        self.ref = torch.as_tensor(pack["ref"], device=device)
        self.stt, self.see = (torch.as_tensor(v, device=device) for v in cf.sigma_low(pack["ref"]))
        self.proj = pack["proj"]

    def coefficients(self, x, p=None):
        p = self.geo.points(x) if p is None else p
        return self.em(x, self.geo.summary(p))

    def terms(self, x, nu, p=None, c=None, smooth=False):
        p = self.geo.points(x) if p is None else p
        return super().terms(x, nu, p=p, c=self.coefficients(x, p) if c is None else c, smooth=smooth)
