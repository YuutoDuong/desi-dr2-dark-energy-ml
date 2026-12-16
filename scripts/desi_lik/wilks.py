"""Stage 2d: best fits of LCDM and w0waCDM to many data sets at once, on the GPU. Pass criteria: README.md, Agreement limits.

- Theory: the noise-free numbers of simulator.Simulator.predict, whitened with the noise covariance, in torch. Densities
  and tables are those of fast_theory.Background; the integrals use Chebyshev or Gauss nodes instead of a fine Simpson
  grid, so a prediction is cheap and can be differentiated.
- minimise, fit: Levenberg-Marquardt for a batch of data sets. The limits of the prior are linear in the parameters, so
  the best step inside them is found exactly, by trying every set of limits that can hold at the same time.

Parameters p, one row per point: (omega_m, s) with s = 100 Mpc / (h r_d) without the CMB prior, (omega_cb, H0, omega_b)
with it, followed by (w0, wa). LCDM is the same theory with (w0, wa) held at (-1, 0).
"""
import itertools
import math

import numpy as np
import torch
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import linprog

from desi_lik.fast_theory import C_KMS
from desi_lik.simulator import OMNU
from desi_setup import H0_FIXED, OMBH2_FIXED

DESI_BOX = ((-3.0, 1.0), (-3.0, 2.0))          # w0, wa
DES_BOX = ((-10.0, 5.0), (-20.0, 10.0))        # the wider box of DES-SN5YR
H2_FIXED = (H0_FIXED / 100.0) ** 2
OMM = ((OMBH2_FIXED + OMNU) / H2_FIXED + 1e-6, 0.99)      # below the first value omega_c < 0 and CAMB gives no prediction
# (w0, wa) from which every fit starts: LCDM, both ends of the BAO degeneracy and a point off it; on the edge w0 + wa = 0
STARTS = ((-1.0, -0.05), (0.2, -2.8), (-1.4, 1.2), (-2.4, -1.2))
EDGE_STARTS = ((-1.0, 1.0), (-1.7, 1.7), (-0.3, 0.3))
BEYOND = ((-1.0, 1.6), (-1.6, 2.6), (-0.4, 1.2))         # more starts where w0 + wa > 0 is allowed


def _nodes(n, lo, hi):
    """Chebyshev nodes in (lo, hi), and the matrix that turns values at the nodes into Chebyshev coefficients."""
    t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    inv = 2.0 / n * cheb.chebvander(t, n - 1).T
    inv[0] /= 2
    return lo + (hi - lo) * (t + 1) / 2, inv


def _unit(x, lo, hi):
    return 2 * (x - lo) / (hi - lo) - 1


def _cubic_basis(t, x):
    """The cubic B-splines on the knots t that are not zero at x (N,): index of the first one (N,), values (N, 4)."""
    i = torch.searchsorted(t, x.detach().contiguous(), right=True).clamp(4, len(t) - 4) - 1      # t[i] <= x < t[i + 1]
    b = [torch.ones_like(x)]
    for k in (1, 2, 3):
        up = [(x - t[i - k + r]) / (t[i + r] - t[i - k + r]) for r in range(1, k + 1)]
        down = [(t[i + r + 1] - x) / (t[i + r + 1] - t[i - k + r + 1]) for r in range(k)]
        b = [(up[r - 1] * b[r - 1] if r > 0 else 0) + (down[r] * b[r] if r < k else 0) for r in range(k + 1)]
    return i - 3, torch.stack(b, 1)


class Theory:
    """f(p): whitened predictions (N, m) for points p (N, n). The BAO numbers come first, then the supernova part in the
    few directions along which the predictions move, then the three CMB numbers."""

    def __init__(self, sim, n_late=128, n_sn=64, n_early=48, tol=1e-3, seed=0):
        bg, bao, sn = sim.bg, sim.parts["bao"], sim.parts.get("sn")
        self.cmb, self.nb, self.shared = sim.cmb, bao.n, 3 if sim.cmb else 2
        self.om_rad, self.om_nu0, self.om_gamma = bg.om_rad, bg.om_nu0, bg.om_gamma
        nu = lambda lna: np.interp(lna, bg.lna_full, bg.nu_a4_full)  # noqa: E731
        t = self.t = {}                         # every array the prediction needs
        # late times: D_C = int c / (a H) d ln a from the integrand at Chebyshev nodes in ln a
        z = bao.z if sn is None else np.concatenate([bao.z, sn.zcmb])
        lo = -np.log1p(z.max()) - 1e-9
        x, inv = _nodes(n_late, lo, 0.0)
        y, inv_sn = _nodes(n_sn, lo, 0.0)
        at = np.concatenate([-np.log1p(bao.z), y if sn is not None else [], [lo]])
        prim = cheb.chebint(np.eye(n_late)) @ inv
        t["x"], t["nu_x"] = x, nu(x)
        t["w"] = -lo / 2 * (cheb.chebvander(1.0, n_late) - cheb.chebvander(_unit(at, lo, 0.0), n_late)) @ prim
        t["z"], t["x_bao"], t["nu_bao"] = bao.z, -np.log1p(bao.z), nu(-np.log1p(bao.z))
        t["is_dm"], t["is_dh"] = bao.kind == "DM_over_rs", bao.kind == "DH_over_rs"
        self.wb = t["wb"] = np.linalg.inv(bao.F)
        self.x_lo = lo
        if sim.cmb:
            self.wc = t["wc"] = np.linalg.inv(sim.parts["cmb"].F)
            t["g"], t["gw"] = (np.polynomial.legendre.leggauss(n_early)[0] + 1) / 2, np.polynomial.legendre.leggauss(n_early)[1] / 2
            self.lna0, self.dlna, t["nu"] = bg.lna_full[0], bg.lna_full[1] - bg.lna_full[0], bg.nu_a4_full
            ob, ocb, *splines = bg._tables()             # z_d and z_* as bicubic splines in (omega_b, omega_cb)
            self.ob, self.ocb = (ob[0], ob[-1]), (ocb[0], ocb[-1])
            (t["tb"], t["tcb"]), *_ = (s.get_knots() for s in splines)          # both splines have the same knots
            t["zd"], t["zs"] = (s.get_coeffs().reshape(len(t["tb"]) - 4, -1) for s in splines)
        # supernovae: 5 log10 D_C(z_i) (1 + z_hel,i) from ln D_C at n_sn nodes; ln(D_C / -ln a) is smooth down to z = 0
        self.ks = 0
        self.to("cpu")
        if sn is not None:
            xi = -np.log1p(sn.zcmb)
            b = cheb.chebvander(_unit(xi, lo, 0.0), n_sn - 1) @ inv_sn
            self.ws = np.linalg.inv(sn.F)
            g = 5 / math.log(10) * (self.ws - np.outer(self.ws.sum(1), sn.w))     # whitened, offset projected out
            a, c = g @ b, g @ (np.log(-xi) + np.log1p(sn.zhel) - b @ np.log(-y))
            q, r = np.linalg.qr(a)
            ln = np.log(self._distances(torch.as_tensor(self._draws(np.random.default_rng(seed))))[0][:, self.nb:-1].numpy())
            mid = ln.mean(0)
            u, _, _ = np.linalg.svd(r @ (ln - mid).T, full_matrices=False)
            move = (ln - mid) @ r.T @ u
            left = np.sqrt(np.cumsum(move[:, ::-1] ** 2, axis=1))[:, ::-1]        # what directions k, k+1, ... carry
            self.ks = int(np.argmax(np.append(left.max(0), 0.0) <= tol))
            self.v, self.mean = q @ u[:, :self.ks], a @ mid + c
            t["a"], t["mid"] = self.v.T @ a, mid
            self.to("cpu")

    def _draws(self, rng, n=20_000):
        """Points all over the allowed region, to find the directions in which the supernova part moves."""
        out = []
        for (a0, a1), (b0, b1) in (DESI_BOX, DES_BOX):
            w0, wa = rng.uniform(a0, a1, 10 * n), rng.uniform(b0, b1, 10 * n)
            k = np.nonzero(w0 + wa < 0)[0][:n]
            out.append(np.column_stack([rng.uniform(*OMM, n), np.ones(n), w0[k], wa[k]]))
        return np.concatenate(out + [np.column_stack([rng.uniform(*OMM, n), np.ones(n), np.full(n, -1.0), np.zeros(n)])])

    def to(self, device, dtype=torch.float64):
        """float32 is 2.5 times faster on the GPU and within 0.004 noise units; points must have the same dtype."""
        self.device = device
        self.T = {k: torch.tensor(np.array(v), device=device) for k, v in self.t.items()}
        self.T = {k: v.to(dtype) if v.is_floating_point() else v for k, v in self.T.items()}
        return self

    # --- prediction ------------------------------------------------------------------------------------------------
    def _unpack(self, p):
        if self.cmb:
            return (p[:, 1:2] / 100) ** 2, p[:, 0:1], p[:, 3:4], p[:, 4:5]
        return H2_FIXED, p[:, 0:1] * H2_FIXED - OMNU, p[:, 2:3], p[:, 3:4]

    def _a4e2(self, a, lna, nu, h2, ocb, w0, wa):
        """a^4 (H / 100)^2."""
        return (ocb * a + self.om_rad + nu
                + (h2 - ocb - self.om_rad - self.om_nu0) * torch.exp((1 - 3 * (w0 + wa)) * lna - 3 * wa * (1 - a)))

    def _distances(self, p):
        """D_C at the BAO redshifts, the supernova nodes and the start of the late-time range, and c / H at the BAO
        redshifts [Mpc]."""
        u, T = self._unpack(p), self.T
        a = torch.exp(T["x"])
        dc = (C_KMS / 100 * a / torch.sqrt(self._a4e2(a, T["x"], T["nu_x"], *u))) @ T["w"].T
        a = torch.exp(T["x_bao"])
        return dc, C_KMS / 100 * a ** 2 / torch.sqrt(self._a4e2(a, T["x_bao"], T["nu_bao"], *u))

    def _early(self, p, dc_lo):
        """r_d [Mpc] and theta_*, the integrals of Background.compute(early=True)."""
        T, u, ob = self.T, self._unpack(p), p[:, 2:3]
        ocb = u[1]

        i, bi = _cubic_basis(T["tb"], ob[:, 0].clamp(*self.ob))
        j, bj = _cubic_basis(T["tcb"], ocb[:, 0].clamp(*self.ocb))
        k = torch.arange(4, device=p.device)
        block = (i[:, None, None] + k[:, None], j[:, None, None] + k)          # the 4 x 4 coefficients in use

        def redshift(coef):
            return torch.einsum("nab,na,nb->n", coef[block], bi, bj)[:, None]

        def c_over_a2h(a):
            lna = torch.log(a)
            s = (lna - self.lna0) / self.dlna
            i = s.detach().floor().clamp(0, len(T["nu"]) - 2).long()
            nu = T["nu"][i] + (s - i) * (T["nu"][i + 1] - T["nu"][i])
            return C_KMS / 100 / torch.sqrt(self._a4e2(a, lna, nu, *u))

        def sound_horizon(a1):
            a0 = math.exp(self.lna0)
            a = a0 + (a1 - a0) * T["g"]
            return (a1 - a0) * ((c_over_a2h(a) / torch.sqrt(3 * (1 + 3 * ob * a / (4 * self.om_gamma)))) @ T["gw"])[:, None]

        ad, astar = 1 / (1 + redshift(T["zd"])), 1 / (1 + redshift(T["zs"]))
        r0, r1 = torch.sqrt(astar), math.exp(self.x_lo / 2)          # matter era, in sqrt(a)
        r = r0 + (r1 - r0) * T["g"]
        dm = dc_lo + (r1 - r0) * ((2 * r * c_over_a2h(r * r)) @ T["gw"])[:, None]
        return sound_horizon(ad), sound_horizon(astar) / dm

    def __call__(self, p):
        T, nb = self.T, self.nb
        dc, dh = self._distances(p)
        dm = dc[:, :nb]
        d = torch.where(T["is_dm"], dm, torch.where(T["is_dh"], dh, (dm ** 2 * dh * T["z"]) ** (1 / 3)))
        if self.cmb:
            rd, theta = self._early(p, dc[:, -1:])
            return torch.cat([(d / rd) @ T["wb"].T, torch.cat([theta, p[:, 2:3], p[:, 0:1]], 1) @ T["wc"].T], 1)
        out = [(d * p[:, 1:2] * math.sqrt(H2_FIXED) / 100) @ T["wb"].T]          # r_d = 100 Mpc / (s h)
        if self.ks:
            out.append((torch.log(dc[:, nb:-1]) - T["mid"]) @ T["a"].T)
        return torch.cat(out, 1)

    # --- data and parameters on the simulator's side ------------------------------------------------------------------
    def reduce(self, x):
        """Data vectors (dict of parts) -> y (N, m), comparable with f(p), and the part of chi2 that no parameter can
        change (supernova noise outside the kept directions)."""
        out, rest = [np.atleast_2d(x["bao"]) @ self.wb.T], np.zeros(len(np.atleast_2d(x["bao"])))
        if self.ks:
            w = np.atleast_2d(x["sn"]) @ self.ws.T - self.mean
            out.append(w @ self.v)
            rest = (w ** 2).sum(1) - (out[-1] ** 2).sum(1)
        if self.cmb:
            out.append(np.atleast_2d(x["cmb"]) @ self.wc.T)
        return np.concatenate(out, axis=1), rest

    def theta(self, p, params):
        """p -> the simulator's parameters, in the order params."""
        p, k = np.atleast_2d(p), self.shared
        if self.cmb:
            cols = {"omm": (p[:, 0] + OMNU) / (p[:, 1] / 100) ** 2, "H0": p[:, 1], "ombh2": p[:, 2]}
        else:
            cols = {"omm": p[:, 0], "hrdrag": 100 / p[:, 1]}
        if p.shape[1] > k:
            cols["w"], cols["wa"] = p[:, k], np.minimum(p[:, k + 1], -p[:, k] - 1e-9)      # strictly w0 + wa < 0
        return np.column_stack([cols[q] for q in params])

    def point(self, best):
        """A dict of Cobaya parameters -> p, with (w0, wa) = (-1, 0) if it has none."""
        w = [best.get("w", -1.0), best.get("wa", 0.0)]
        if self.cmb:
            return np.array([best["omm"] * (best["H0"] / 100) ** 2 - OMNU, best["H0"], best["ombh2"]] + w)
        return np.array([best["omm"], 100 / best["hrdrag"]] + w)


class Restricted:
    """The theory on the points p = E q + e. A limit C p <= b becomes C E q <= b - C e."""

    def __init__(self, theory, E, e):
        self.theory, self.cmb = theory, theory.cmb
        self.E, self.e = (torch.as_tensor(v, dtype=torch.float64, device=theory.device) for v in (E, e))

    def __call__(self, q):
        return self.theory(self.full(q))

    def full(self, q):
        return q @ self.E.T + self.e


def at_w(theory, w0=-1.0, wa=0.0):
    """The shared parameters alone, with w0 and wa held fixed: LCDM by default."""
    k = theory.shared
    return Restricted(theory, np.eye(k + 2, k), np.concatenate([np.zeros(k), [w0, wa]]))


def on_edge(theory):
    """The shared parameters and w0, on the edge w0 + wa = 0."""
    E = np.eye(theory.shared + 2, theory.shared + 1)
    E[-1, -1] = -1
    return Restricted(theory, E, np.zeros(len(E)))


def jacobian(f, p, first=None):
    """f(p) (N, m) and df/dp (N, m, n), by forward differentiation; first: only for that many leading parameters."""
    return torch.func.vmap(lambda e: torch.func.jvp(f, (p,), (e.expand_as(p),)), out_dims=(None, 2))(
        torch.eye(p.shape[1], dtype=p.dtype, device=p.device)[:first])


# --- limits of the prior ----------------------------------------------------------------------------------------------
def limits(theory, box=DESI_BOX, sum_negative=True):
    """(C, b, names) of the limits C p <= b. box: the (w0, wa) box. Omega_m is limited without the CMB prior; h r_d, H0 and
    the densities never get near DESI's limits."""
    k = theory.shared
    rows = [] if theory.cmb else [("omm low", {0: -1}, -OMM[0]), ("omm high", {0: 1}, OMM[1])]
    for name, i, (lo, hi) in (("w0", k, box[0]), ("wa", k + 1, box[1])):
        rows += [(f"{name} low", {i: -1}, -lo), (f"{name} high", {i: 1}, hi)]
    if sum_negative:
        rows.append(("w0 + wa", {k: 1, k + 1: 1}, 0.0))
    return np.array([[c.get(i, 0.0) for i in range(k + 2)] for _, c, _ in rows]), np.array([r[2] for r in rows]), [r[0] for r in rows]


def active_sets(C, b):
    """Every set of limits that can hold with equality at an allowed point (at most three here)."""
    out = [()]
    for r in (1, 2, 3):
        for s in itertools.combinations(range(len(C)), r):
            a = C[list(s)]
            if np.linalg.matrix_rank(a) == r and linprog(np.zeros(C.shape[1]), A_ub=C, b_ub=b, A_eq=a, b_eq=b[list(s)],
                                                         bounds=(None, None)).status == 0:
                out.append(s)
    return out


def bounded_step(M, g, slack, C, sets):
    """The d that minimises d.M.d / 2 - g.d under C d <= slack, for a batch. The minimum is unique (M is positive
    definite), and it is the lowest among the minima that hold one set of limits with equality and respect the others."""
    L = torch.linalg.cholesky_ex(M)[0]
    step = torch.cholesky_solve(g[..., None], L)[..., 0]
    over = step @ C.T - slack
    bad = (over > 1e-12).any(1).nonzero()[:, 0]
    if len(bad) == 0:
        return step
    free, v, s_bad = step[bad], over[bad], slack[bad]
    Y = torch.cholesky_solve(C.T.expand(len(bad), -1, -1), L[bad])           # M^-1 C^T
    G = C @ Y
    cost, best = torch.full_like(free[:, 0], math.inf), free.clone()
    for s in sets[1:]:
        s = list(s)
        mu = torch.linalg.solve_ex(G[:, s][:, :, s], v[:, s])[0]
        d = free - (Y[:, :, s] @ mu[..., None])[..., 0]
        extra = (mu * v[:, s]).sum(1)                                        # twice the cost of holding these limits
        ok = ((d @ C.T - s_bad) <= 1e-9).all(1) & (extra < cost)
        cost, best = torch.where(ok, extra, cost), torch.where(ok[:, None], d, best)
    step = step.clone()
    step[bad] = best
    return step


# --- fitting ----------------------------------------------------------------------------------------------------------
def minimise(f, y, p, C, b, sets, max_iter=80, tol=1e-6):
    """Levenberg-Marquardt from the points p (N, n) for the data sets y (N, m). Returns chi2 (N,), p (N, n) and whether
    the last full step promised less than tol in chi2. The few fits that stop at max_iter sit in nearly flat minima, within
    2e-5 of the bottom (10 000 universes each of DESI alone and + DES-SN5YR, against 2000 steps; 2026-12-13)."""
    p = p.clone()
    val, J = jacobian(f, p)
    r = y - val
    c = (r * r).sum(1)
    lam = torch.full_like(c, 1e-3)
    done, good = torch.zeros_like(c, dtype=torch.bool), torch.zeros_like(c, dtype=torch.bool)
    for _ in range(max_iter):
        i = (~done).nonzero()[:, 0]
        if len(i) == 0:
            break
        Ji, pi, li = J[i], p[i], lam[i]
        A, g = Ji.mT @ Ji, (Ji.mT @ r[i][..., None])[..., 0]
        slack = (b - pi @ C.T).clamp(min=0)
        d = bounded_step(A + torch.diag_embed(li[:, None] * torch.diagonal(A, dim1=1, dim2=2) + 1e-30), g, slack, C, sets)
        gain = 2 * (g * d).sum(1) - (d * (A @ d[..., None])[..., 0]).sum(1)  # decrease of chi2 if f were linear
        val, Jn = jacobian(f, pi + d)
        rn = y[i] - val
        cn = (rn * rn).sum(1)
        better = (cn <= c[i]) & ((d @ C.T - slack) <= 1e-8).all(1)          # False for nan
        j = i[better]
        p[j], J[j], r[j], c[j] = (pi + d)[better], Jn[better], rn[better], cn[better]
        lam[i] = torch.where(better, (li / 10).clamp(min=1e-10), li * 10)
        good[i] = (gain < tol) & (li <= 1)
        done[i] = good[i] | (li > 1e12)
    return c, p, good


class Problem:
    """What minimise needs: f, the limits on its points and the sets of limits that can hold together."""

    def __init__(self, f, C, b):
        if isinstance(f, Restricted):
            E, e = f.E.cpu().numpy(), f.e.cpu().numpy()
            C, b = C @ E, b - C @ e
            keep = np.abs(C).max(1) > 0
            C, b = C[keep], b[keep]
        dev = f.theory.device if isinstance(f, Restricted) else f.device
        self.f, self.sets = f, active_sets(C, b)
        self.C, self.b = torch.as_tensor(C, device=dev), torch.as_tensor(b, device=dev)

    def solve(self, y, p):
        return minimise(self.f, y, p, self.C, self.b, self.sets)

    def best(self, y, starts):
        """Lowest of the fits to y (N, m) from the points starts (N, S, n): chi2 (N,), p (N, n), every (N, S), converged."""
        N, S = starts.shape[:2]
        c, p, good = self.solve(y.repeat_interleave(S, 0), starts.reshape(N * S, -1))
        c, p, good = torch.where(torch.isfinite(c), c, math.inf).view(N, S), p.view(N, S, -1), good.view(N, S)
        k, rows = c.argmin(1), torch.arange(N, device=c.device)
        return c[rows, k], p[rows, k], c, good[rows, k]


def starting_points(theory, p0, starts):
    """One point per (w0, wa) in starts, with the shared parameters that fit the noise-free data of the point p0 best."""
    C, b, _ = limits(theory)
    q0, out = p0[None, :theory.shared], []
    for w0, wa in starts:
        line = at_w(theory, w0, wa)
        out.append(line.full(Problem(line, C, b).solve(theory(p0[None]), q0)[1]))
    return torch.cat(out)


def fit(theory, y, p0, model="w0wa", box=DESI_BOX, sum_negative=True, own=None, batch=40_000):
    """Best fit to each data set y (N, m) of model "lcdm" or "w0wa" inside the limits; p0: the point the data were simulated
    at (or any fair guess). w0waCDM starts from STARTS and from the best fit on the edge w0 + wa = 0, because a data set can
    have a second minimum there, and from its own point in own (N, n + 2), if given. Returns numpy arrays: chi2 (N,), p (N, n + 2), every (N, S) the chi2 from each start,
    converged (N,), and edge (N, K), the limits (names) the best fit sits on."""
    dev = theory.device
    p0 = torch.as_tensor(p0, dtype=torch.float64, device=dev)
    C, b, names = limits(theory, box, sum_negative)
    if model == "lcdm":
        line = at_w(theory)
        main, first, edge = Problem(line, C, b), p0[None, :theory.shared], None
    else:
        main, first, edge = Problem(theory, C, b), starting_points(theory, p0, STARTS + (() if sum_negative else BEYOND)), None
        if sum_negative:
            line = on_edge(theory)
            edge, edge_first = Problem(line, C, b), starting_points(theory, p0, EDGE_STARTS)[:, :-1]
    out = {"chi2": [], "p": [], "every": [], "converged": []}
    n = max(batch // (len(first) + 1), 1)
    for i in range(0, len(y), n):
        yi = torch.as_tensor(y[i:i + n], dtype=torch.float64, device=dev)
        starts = first[None].expand(len(yi), -1, -1)
        if edge is not None:
            q = edge.best(yi, edge_first[None].expand(len(yi), -1, -1))[1]
            starts = torch.cat([starts, line.full(q)[:, None]], 1)
        if own is not None:
            starts = torch.cat([starts, torch.as_tensor(own[i:i + n], dtype=torch.float64, device=dev)[:, None]], 1)
        c, p, every, good = main.best(yi, starts)
        for key, v in (("chi2", c), ("p", line.full(p) if model == "lcdm" else p), ("every", every), ("converged", good)):
            out[key].append(v.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["edge"], out["names"] = b - out["p"] @ C.T < 1e-6, names
    return out
