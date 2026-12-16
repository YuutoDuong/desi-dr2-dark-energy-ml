"""Stage 2c for the CMB-prior row: what takes the place of the grid, the stored simulations and the network input of
evidence.py. Everything rests on wilks.Theory, the simulator's predictions in torch. Pass criteria: README.md, Agreement limits.

- Integral, integral: exact ln Z of both models, for many data sets at once.
- draw_prior, simulate: points of the simulation prior, and data sets, made on the GPU.
- Inputs, fresh_batches: the network's input, and training data in which every example is a new simulation.

Coordinates as in wilks.py: p = (omega_cb, H0, omega_b, w0, wa), with LCDM at (w0, wa) = (-1, 0). A data set y is 16
whitened numbers: 13 for BAO, then the three of the CMB prior (theta_*, omega_b, omega_cb). The simulation prior is uniform
in (Omega_m, H0, omega_b), so its density in these coordinates goes as 1 / h^2.
"""
import math

import numpy as np
import torch

from desi_lik import wilks as wk
from desi_lik.simulator import BOX, LN_CUT, OMCB, OMNU

AREA = 20.0 * math.exp(LN_CUT)                      # prior area in (w0, wa) with w0 + wa < 0
HALF_LN_2PI = 0.5 * math.log(2 * math.pi)
# The limits Omega_m <= 0.6 and omega_cb >= 0.125 etc. in p: a box in (omega_cb, H0, omega_b), and, only for H0 between 50
# and H_TIE = 51.7, Omega_m <= 0.6. There it reads omega_cb - TIE * H0 <= TIE_MAX, to 4e-5 in omega_cb.
H_TIE = 100 * math.sqrt((OMCB[1] + OMNU) / BOX["omm"][1])
TIE = 1e-4 * BOX["omm"][1] * (BOX["H0"][0] + H_TIE)
TIE_MAX = OMCB[1] - TIE * H_TIE
LIMITS = (OMCB, BOX["H0"], BOX["ombh2"], (-math.inf, TIE_MAX))       # of omega_cb, H0, omega_b and omega_cb - TIE * H0


def lowest_h0(omcb):
    """H0 from which Omega_m <= 0.6 holds, if that is above the prior's 50. Omega_m >= 0.1 always holds."""
    return (100 * torch.sqrt((omcb + OMNU) / BOX["omm"][1])).clamp(min=BOX["H0"][0])


def ln_shared_volume():
    """ln of the volume of the simulation prior in (Omega_m, H0, omega_b), the integral of d omega_cb dH0 d omega_b / h^2."""
    omcb = torch.linspace(*OMCB, 20_001, dtype=torch.float64)
    return math.log(float(torch.trapezoid(1e4 / lowest_h0(omcb) - 1e4 / BOX["H0"][1], omcb)) * (BOX["ombh2"][1] - BOX["ombh2"][0]))


def ln_box_over_prior():
    """What nested sampling over the plain box of (Omega_m, H0, omega_b) misses, because it is normalised to the whole box."""
    return math.log(math.prod(BOX[p][1] - BOX[p][0] for p in ("omm", "H0", "ombh2"))) - ln_shared_volume()


def points(theta, params):
    """The simulator's parameters theta (N, d), in the order params, -> p (N, 5)."""
    q, n = dict(zip(params, np.atleast_2d(theta).T)), len(np.atleast_2d(theta))
    return np.column_stack([q["omm"] * (q["H0"] / 100) ** 2 - OMNU, q["H0"], q["ombh2"], q.get("w", np.full(n, -1.0)), q.get("wa", np.zeros(n))])


def draw_prior(n, model, device, dtype=torch.float32, gen=None):
    """n points p of the simulation prior. d Omega_m dH0 = d omega_cb dH0 / h^2 is uniform in omega_cb and 1 / H0."""
    def uniform(k, *limits):
        lo, hi = torch.tensor(limits, device=device, dtype=torch.float64).T
        return lo + (hi - lo) * torch.rand(k, len(limits), device=device, dtype=torch.float64, generator=gen)

    q = uniform(n + n // 8 + 1000, OMCB, (1 / BOX["H0"][1], 1 / BOX["H0"][0]), BOX["ombh2"])
    q[:, 1] = 1 / q[:, 1]
    q = q[(q[:, 1] >= lowest_h0(q[:, 0])).nonzero()[:n, 0]]                          # Omega_m > 0.6 takes 1.2% away
    w = torch.tensor([[-1.0, 0.0]], device=device, dtype=torch.float64).expand(n, 2)
    if model == "w0wa":
        w = uniform(2 * n + 1000, BOX["w"], BOX["wa"])
        w = w[(w.sum(1) < 0).nonzero()[:n, 0]]
    return torch.cat([q, w], 1).to(dtype)


class Guess:
    """A first guess of the shared parameters of data sets y at given (w0, wa): omega_b and omega_cb as measured, H0 from
    theta_*, read off a table of ln theta_* against H0 for every (w0, wa) in w."""

    def __init__(self, theory, w, n=16, d=0.03):
        self.w = w
        self.F = torch.linalg.inv(theory.T["wc"].double()).to(w.dtype)               # whitened -> (theta_*, omega_b, omega_cb)
        self.h0 = torch.linspace(BOX["H0"][0] - 2, BOX["H0"][1] + 3, n, device=w.device, dtype=w.dtype)
        self.mid = torch.tensor([np.mean(BOX["ombh2"]), np.mean(OMCB)], device=w.device, dtype=w.dtype)

        def ln_theta(fb, fcb):
            p = torch.zeros(len(w), n, 5, device=w.device, dtype=w.dtype)
            p[..., 0], p[..., 1], p[..., 2], p[..., 3:] = self.mid[1] * fcb, self.h0, self.mid[0] * fb, w[:, None]
            return torch.log(self.cmb(torch.cat([theory(v) for v in p.view(-1, 5).split(50_000)]))[:, 0]).view(len(w), n)

        slopes = [(ln_theta(1 + d * a, 1 + d * b) - ln_theta(1 - d * a, 1 - d * b)) / math.log((1 + d) / (1 - d)) for a, b in ((1, 0), (0, 1))]
        self.table = torch.stack([ln_theta(1, 1), *slopes], 1)

    def cmb(self, y):
        """(theta_*, omega_b, omega_cb) of data or predictions y."""
        return y[:, -3:] @ self.F.T

    def __call__(self, y, row, w=None):
        """p for each pair of a data set and a row of the table; w: the (w0, wa) to put there if not that of the row."""
        c, t = self.cmb(y), self.table[row]
        ob, ocb = c[:, 1].clamp(*BOX["ombh2"]), c[:, 2].clamp(*OMCB)
        d = t[:, 0] + t[:, 1] * torch.log(ob / self.mid[0])[:, None] + t[:, 2] * torch.log(ocb / self.mid[1])[:, None] - torch.log(c[:, :1])
        k = (d < 0).sum(1, keepdim=True).clamp(1, len(self.h0) - 1)                 # theta_* grows with H0
        d0, d1 = d.gather(1, k - 1), d.gather(1, k)
        h0 = (self.h0[k - 1] - d0 * (self.h0[1] - self.h0[0]) / (d1 - d0))[:, 0].clamp(*BOX["H0"])
        return torch.cat([torch.stack([ocb, h0, ob], 1), self.w[row] if w is None else w], 1)


# --- exact ln Z ---------------------------------------------------------------------------------------------------------
def truncated(u, a, b):
    """Normal deviates confined to (a, b) from uniform numbers u, and the log of the density they were drawn from. If the
    interval starts beyond 5 sigma, a Rayleigh tail is used in place of the normal's."""
    flip = a > 0
    lo, hi = torch.where(flip, -b, a), torch.where(flip, -a, b)                    # the interval now contains 0 or lies below it
    pl, ph = torch.special.ndtr(lo), torch.special.ndtr(hi)
    z = torch.special.ndtri(pl + u * (ph - pl))
    lng = -0.5 * z * z - HALF_LN_2PI - torch.log(ph - pl)
    cut = -torch.expm1(0.5 * (hi * hi - lo * lo))
    t = torch.sqrt(hi * hi - 2 * torch.log1p(-u * cut))
    far = hi < -5
    z, lng = torch.where(far, -t, z), torch.where(far, torch.log(t) + 0.5 * (hi * hi - t * t) - torch.log(cut), lng)
    return torch.where(flip, -z, z), lng


class Integral:
    """ln Z over the simulation prior for data sets y, on the GPU.

    At fixed (w0, wa) the likelihood is close to a Gaussian in the three shared parameters, cut by the prior. The theory,
    linearised at the best fit there, gives that Gaussian; drawing points from it and weighting them with the full theory gives
    the integral without any approximation (importance sampling). LCDM is one such integral. For w0waCDM the trapezoid rule
    runs over a lattice in (w0, wa), with points on the edge w0 + wa = 0: step h for every data set, then h / 2, h / 4, ...
    around the points that matter, until ln Z changes by less than tol. The draws are shared out among the lattice points in
    proportion to what each contributes. light: a faster version of the theory that only shapes the Gaussians; the weights
    always use the full one."""

    def __init__(self, theory, light=None, h=0.05, halvings=3, tol=0.003, drop=30.0, draws=4096, steps=3, wider=1.1, chunk=30_000):
        self.theory, self.light, self.dev = theory, light or theory, theory.device
        self.tol, self.drop, self.draws, self.steps, self.wider, self.chunk = tol, drop, draws, steps, wider, chunk
        self.lo, self.hi = torch.tensor(LIMITS, device=self.dev, dtype=torch.float64).T
        rows = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [1, -TIE, 0, 0, 0]], dtype=float)
        b = np.concatenate([[-lo for lo, _ in LIMITS[:3]], [hi for _, hi in LIMITS]])
        self.problem = wk.Problem(wk.at_w(self.light), np.concatenate([-rows[:3], rows]), b)        # LCDM best fits inside the prior
        self.C, self.b, self.sets = self.problem.C, self.problem.b, self.problem.sets
        self.norm = -ln_shared_volume()
        # the lattice, counted in units of its finest step
        self.s0, self.step = 2 ** halvings, h / 2 ** halvings
        (a0, a1), (b0, b1) = BOX["w"], BOX["wa"]
        self.ni, self.nj, self.diag = round((a1 - a0) / self.step) + 1, round((b1 - b0) / self.step) + 1, round(-(a0 + b0) / self.step)
        self.origin = torch.tensor([a0, b0], device=self.dev, dtype=torch.float64)
        self.lnw = torch.stack([self._weights(2 ** k) for k in range(halvings + 2)])
        ij = torch.cartesian_prod(torch.arange(0, self.ni, self.s0), torch.arange(0, self.nj, self.s0)).to(self.dev)
        self.first = ij[ij.sum(1) <= self.diag]
        self.row = torch.zeros(self.ni // self.s0 + 1, self.nj // self.s0 + 1, device=self.dev, dtype=torch.long)
        self.row[self.first[:, 0] // self.s0, self.first[:, 1] // self.s0] = torch.arange(len(self.first), device=self.dev)
        lcdm = torch.tensor([[-1.0, 0.0]], device=self.dev, dtype=torch.float64)
        self.guess = Guess(self.light, torch.cat([self.origin + self.step * self.first, lcdm]))     # LCDM is the last row

    def _weights(self, s):
        """ln of the trapezoid weights over (w0, wa), divided by the prior's area, for the lattice of every s-th point."""
        i, j, h = np.arange(0, self.ni, s), np.arange(0, self.nj, s), s * self.step
        top = np.minimum(self.nj - 1, self.diag - i)                                # the last wa on each line of fixed w0
        w = np.where(j[None] <= top[:, None], h * h, 0.0)
        w[:, 0] /= 2
        w[np.arange(len(i)), top // s] /= 2
        w[[0, -1]] /= 2
        if (top % s).any() or abs(w.sum() / AREA - 1) > 1e-9:
            raise ValueError("the w0-wa weights do not add up to the prior area")
        out = np.zeros((self.ni, self.nj))
        out[:len(i), :len(j)] = w / AREA
        return torch.log(torch.as_tensor(out, device=self.dev))

    # --- one (w0, wa) ---------------------------------------------------------------------------------------------------
    def gaussian(self, y, p, steps, s=None):
        """For each pair of a data set y and a point p: the Gaussian in the shared parameters at p's (w0, wa), after steps - 1
        Gauss-Newton steps from p. Returns ln of the integral in this approximation, and the Gaussian as draw needs it (order,
        mean, Cholesky factor). s: the number of the data set each pair belongs to; pairs whose chi2 lies far above the lowest
        of their data set after the first step are dropped (-inf)."""
        def linear(i):
            val, J = wk.jacobian(self.light, p[i], first=3)
            r = y[i] - val
            return r, J, J.mT @ J, (J.mT @ r[..., None])[..., 0]

        p, use = p.clone(), torch.arange(len(p), device=self.dev)
        for k in range(steps - 1):
            low = []
            for i in use.split(self.chunk):
                r, J, A, g = linear(i)
                d = wk.bounded_step(A, g, (self.b - p[i, :3] @ self.C.T).clamp(min=0), self.C, self.sets)
                p[i, :3] += d
                low.append((r * r).sum(1) - 2 * (g * d).sum(1) + (d * (A @ d[..., None])[..., 0]).sum(1))        # chi2 if f were linear
            if k == 0 and s is not None:
                low = torch.cat(low)
                best = torch.full((int(s.max()) + 1,), math.inf, device=self.dev, dtype=low.dtype).scatter_reduce(0, s, low, "amin")
                use = (low < best[s] + 4 * self.drop).nonzero()[:, 0]
        ln = torch.full((len(p),), -math.inf, device=self.dev, dtype=p.dtype)
        order, mean, L = (torch.zeros(len(p), *v, device=self.dev, dtype=t) for v, t in (((3,), torch.long), ((3,), p.dtype), ((3, 3), p.dtype)))
        for i in use.split(self.chunk):
            r, J, A, g = linear(i)
            cov = torch.cholesky_inverse(torch.linalg.cholesky(A))
            order[i], mean[i], L[i] = self.arrange(p[i, :3] + (cov @ g[..., None])[..., 0], cov)
            q, lnw = self.draw(torch.full_like(mean[i], 0.5), order[i], mean[i], L[i])
            lin = r - (J @ (q - p[i, :3])[..., None])[..., 0]
            ln[i] = lnw - 0.5 * (lin * lin).sum(1)
        return ln, order, mean, L

    def arrange(self, m, cov):
        """The order in which draw takes the parameters, and the Gaussian (m, cov) in that order: first the one whose limits cut
        furthest into the Gaussian, then the same choice for the other two, given the first. Drawn later, a limit that rules out
        most points would make the weights uneven. If Omega_m <= 0.6 cuts furthest, omega_cb - TIE * H0 (number 3) comes first."""
        def miss(m, sd):
            return torch.maximum((lo - m) / sd, (m - hi) / sd)                       # by how many sigma a mean misses the prior

        lo, hi = self.lo[:3].expand_as(m).clone(), self.hi[:3].expand_as(m).clone()
        t = torch.eye(3, device=self.dev, dtype=m.dtype).expand_as(cov).clone()
        sd3 = (cov[:, 0, 0] - 2 * TIE * cov[:, 0, 1] + TIE ** 2 * cov[:, 1, 1]).sqrt()
        tied = (m[:, 0] - TIE * m[:, 1] - TIE_MAX) / sd3 > miss(m, torch.diagonal(cov, dim1=1, dim2=2).sqrt()).max(1).values.clamp(min=-5)
        t[tied, 0, 1], lo[tied, 0], hi[tied, 0] = -TIE, self.lo[3], self.hi[3]
        m, cov = (t @ m[..., None])[..., 0], t @ cov @ t.mT
        sd = torch.diagonal(cov, dim1=1, dim2=2).sqrt()
        a = miss(m, sd).argmax(1, keepdim=True)
        c, var = cov.gather(2, a[:, :, None].expand(-1, 3, -1))[..., 0], (sd ** 2).gather(1, a)
        move = (torch.minimum(torch.maximum(m, lo), hi) - m).gather(1, a)            # the first one, brought inside its limits
        b = miss(m + c / var * move, (sd ** 2 - c ** 2 / var).clamp(min=1e-30).sqrt()).scatter(1, a, -math.inf).argmax(1, keepdim=True)
        o = torch.cat([a, b, 3 - a - b], 1)
        n = torch.arange(len(m), device=self.dev)[:, None, None]
        return torch.where(tied[:, None] & (o == 0), 3, o), m.gather(1, o), torch.linalg.cholesky(cov[n, o[:, :, None], o[:, None, :]])

    def draw(self, u, order, mean, L):
        """Points (omega_cb, H0, omega_b) of the Gaussian, confined to the prior one parameter after the other, for uniform
        numbers u (n, 3); and ln of the prior (over its norm) divided by the density they were drawn from."""
        x, z, lnw = torch.full((len(u), 4), math.nan, device=self.dev, dtype=u.dtype), [], 0.0
        for d in range(3):
            j = order[:, d:d + 1]
            centre, sd = mean[:, d] + sum(L[:, d, e] * z[e] for e in range(d)), L[:, d, d]
            lo, hi = self.lo[j[:, 0]], self.hi[j[:, 0]]
            if d > 0:                                   # the limits that join omega_cb and H0 act on the one drawn second
                omcb, h0, tie = x[:, 0], x[:, 1], x[:, 3]
                h0_second, omcb_second = j[:, 0] == 1, (j[:, 0] == 0) & ~h0.isnan()
                lo = torch.where(h0_second & ~omcb.isnan(), lowest_h0(omcb), lo)
                hi = torch.where(omcb_second, torch.minimum(hi, BOX["omm"][1] * (h0 / 100) ** 2 - OMNU), hi)
                after_tie = h0_second & ~tie.isnan()
                lo = torch.where(after_tie, torch.maximum(lo, (OMCB[0] - tie) / TIE), lo)
                hi = torch.where(after_tie, torch.minimum(hi, (OMCB[1] - tie) / TIE), hi)
            zd, lng = truncated(u[:, d], (lo - centre) / sd, (hi - centre) / sd)
            z.append(zd)
            x = x.scatter(1, j, torch.minimum(torch.maximum(centre + sd * zd, lo), hi)[:, None])
            lnw = lnw + torch.log(sd) - lng
        omcb = torch.where(x[:, 3].isnan(), x[:, 0], x[:, 3] + TIE * x[:, 1])
        lnw = torch.where(x[:, 1] < lowest_h0(omcb) - 1e-9, -math.inf, lnw - 2 * torch.log(x[:, 1] / 100))
        return torch.stack([omcb, x[:, 1], x[:, 2]], 1), lnw

    def weigh(self, y, w, g, order, mean, L, gen):
        """Importance sampling: ln of the mean weight of draws from Gaussians, and its standard error, for each data set y (n, 16).
        w, g, order, mean, L (n, draws, ...): (w0, wa) and Gaussian of each draw, with its own integral exp(g) already divided
        out of the weights. Quasi-random numbers, with a different start for every data set."""
        n, k = g.shape
        step = torch.tensor([1.2207440846 ** -d for d in (1, 2, 3)], device=self.dev, dtype=torch.float64)
        u = torch.rand(n, 1, 3, device=self.dev, dtype=torch.float64, generator=gen) + torch.arange(k, device=self.dev, dtype=torch.float64)[:, None] * step
        q, lnw = self.draw((u % 1.0).clamp(1e-12, 1 - 1e-12).view(-1, 3), order.reshape(-1, 3), mean.reshape(-1, 3), self.wider * L.reshape(-1, 3, 3))
        f = torch.cat([self.theory(v) for v in torch.cat([q, w.reshape(-1, 2)], 1).split(4 * self.chunk)]).view(n, k, -1)
        t = lnw.view(n, k) - 0.5 * ((y[:, None] - f) ** 2).sum(2) - g
        top = t.max(1).values
        v = torch.exp(t - top[:, None])
        return top + torch.log(v.mean(1)), v.std(1) / v.mean(1) / math.sqrt(k)

    # --- both models -----------------------------------------------------------------------------------------------------
    def _lcdm(self, y, gen):
        last = torch.full((len(y),), len(self.guess.w) - 1, device=self.dev)
        p = self.guess(y, last)
        p[:, :3] = self.problem.solve(y, p[:, :3])[1]
        v = [t[:, None].expand(-1, self.draws, *t.shape[1:]) for t in (p[:, 3:], *self.gaussian(y, p, 1))]
        ln, err = self.weigh(y, *v, gen)
        return v[1][:, 0] + ln + self.norm, err

    def _sum(self, s, ij, g, stride):
        """ln Z of each data set on its lattice of every stride-th point, from ln of the shared integrals g at the points ij of
        data sets s; and ln of each term (-inf off the lattice)."""
        k = stride[s]
        at = torch.where((ij % k[:, None] == 0).all(1)[:, None], ij // k[:, None], self.nj - 1)          # that corner has weight 0
        t = g + self.lnw[torch.log2(k.double()).round().long(), at[:, 0].clamp(max=self.ni - 1), at[:, 1]]
        top = torch.full((len(stride),), -math.inf, device=self.dev, dtype=t.dtype).scatter_reduce(0, s, t, "amax")
        return top + torch.log(torch.zeros_like(top).scatter_add(0, s, torch.exp(t - top[s]))), t

    def _w0wa(self, y, gen):
        n = len(y)

        def evaluate(s, ij, steps):
            near = (ij + self.s0 // 2) // self.s0                                   # closest point of the first lattice ...
            near[:, 1] = torch.minimum(near[:, 1], self.diag // self.s0 - near[:, 0])       # ... with w0 + wa <= 0
            p = self.guess(y[s], self.row[near[:, 0], near[:, 1]], self.origin + self.step * ij)
            return s, ij, *self.gaussian(y[s], p, steps, s)

        def key(s, ij):
            return (s * self.ni + ij[:, 0]) * self.nj + ij[:, 1]

        v = evaluate(torch.arange(n, device=self.dev).repeat_interleave(len(self.first)), self.first.repeat(n, 1), self.steps)
        stride = torch.full((n,), self.s0, device=self.dev)
        lnz, t = self._sum(*v[:3], stride)
        halving = (lnz - self._sum(*v[:3], 2 * stride)[0]).abs()
        around = torch.cartesian_prod(*[torch.arange(-2, 3, device=self.dev)] * 2)
        while (todo := (halving > self.tol) & (stride > 1)).any():
            stride = torch.where(todo, stride // 2, stride)
            k = todo[v[0]] & (t > (lnz - self.drop)[v[0]])
            s = v[0][k].repeat_interleave(len(around))
            ij = (v[1][k][:, None] + stride[v[0][k]][:, None, None] * around).view(-1, 2)
            ok = (ij >= 0).all(1) & (ij[:, 0] < self.ni) & (ij[:, 1] < self.nj) & (ij.sum(1) <= self.diag)
            new = torch.unique(key(s[ok], ij[ok]))
            new = new[~torch.isin(new, key(*v[:2]))]
            new = evaluate(new // (self.ni * self.nj), torch.stack([new // self.nj % self.ni, new % self.nj], 1), self.steps + 1)
            v = [torch.cat(c) for c in zip(v, new)]
            z, t = self._sum(*v[:3], stride)
            halving, lnz = torch.where(todo, (z - lnz).abs(), halving), z
        # the draws, shared out in proportion to the terms of the last sum
        o = torch.argsort(v[0], stable=True)
        share = torch.cumsum(torch.exp(t - lnz[v[0]])[o], 0)                         # grows by 1 over each data set
        place = torch.arange(n, device=self.dev)[:, None] + (torch.arange(self.draws, device=self.dev)
                                                             + torch.rand(n, 1, device=self.dev, dtype=torch.float64, generator=gen)) / self.draws
        pick = o[torch.searchsorted(share, place).clamp(max=len(o) - 1)]
        ln, err = self.weigh(y, self.origin + self.step * v[1][pick], *(c[pick] for c in v[2:]), gen)
        return lnz + ln + self.norm, err, halving, stride * self.step, torch.bincount(v[0], minlength=n)

    def __call__(self, y, batch=32, seed=0, floor=-math.inf, log=None):
        """Dict of numpy arrays for the data sets y (N, 16): lnz (N, 2) for LCDM and w0waCDM and its sampling error err (N, 2);
        halving (N,): change of ln Z(w0waCDM) with the last refinement of the lattice; step (N,), points (N,): its last step
        and number of points. Data sets whose ln Z(LCDM) lies below floor get nan for w0waCDM."""
        gen = torch.Generator(self.dev).manual_seed(seed)
        y = torch.as_tensor(np.atleast_2d(y), dtype=torch.float64, device=self.dev)
        z0, e0 = (torch.cat(v) for v in zip(*(self._lcdm(v, gen) for v in y.split(8 * batch))))
        use, parts = (z0 >= floor).nonzero()[:, 0], []
        for i in use.split(batch):
            parts.append(self._w0wa(y[i], gen))
            if log and len(parts) % 25 == 0:
                log(f"{len(parts) * batch} of {len(use)} data sets integrated")
        both = [torch.full((len(y),), math.nan, device=self.dev, dtype=torch.float64) for _ in range(5)]
        for v, new in zip(both, zip(*parts)):
            v[use] = torch.cat(new).double()
        z1, e1, *rest = both
        out = dict(zip(("halving", "step", "points"), rest), lnz=torch.stack([z0, z1], 1), err=torch.stack([e0, e1], 1))
        return {k: v.cpu().numpy() for k, v in out.items()}


def integral(sim, **kw):
    """The Integral for a row's w0waCDM simulator, on the GPU."""
    return Integral(wk.Theory(sim).to("cuda"), wk.Theory(sim, n_late=48, n_early=24).to("cuda"), **kw)


# --- the network's side --------------------------------------------------------------------------------------------------
def fast_theory(sim, device="cuda"):
    """The theory for simulations: fewer nodes and float32. Over the prior it stays within 0.02 noise units of the simulator,
    and within 0.003 for 99.9% of the draws."""
    return wk.Theory(sim, n_late=64, n_early=32).to(device, torch.float32)


class Inputs:
    """The network's input for whitened data sets y: z = (V^T y' - c) / scale, with V from evidence.SignalBasis. form "linear":
    y' = y, as in the other rows. form "relative": from the BAO numbers, take away what LCDM predicts for them when its
    parameters are read off the data set's own three CMB numbers. Those three stay in the input, so the two forms hold exactly
    the same information, but in the second one LCDM universes lie near zero instead of along a curved sheet."""

    def __init__(self, theory, form, V, c=None, scale=None):
        self.theory, self.form, self.nb = theory, form, theory.nb
        t = theory.T["wc"]
        self.V, self.c, self.scale = (None if v is None else torch.as_tensor(v, device=t.device, dtype=t.dtype) for v in (V, c, scale))
        self.guess = Guess(theory, torch.tensor([[-1.0, 0.0]], device=t.device, dtype=t.dtype), n=64)

    def project(self, y):
        if self.form == "relative":
            f = self.theory(self.guess(y, torch.zeros(len(y), dtype=torch.long, device=y.device)))
            y = torch.cat([y[:, :self.nb] - f[:, :self.nb], y[:, self.nb:]], 1)
        return y @ self.V

    def standardise(self, y1, y0):
        """Set c and scale from simulated data of both models: mean 0 and standard deviation 1."""
        x = torch.cat([self.project(y1), self.project(y0)])
        self.c, self.scale = x.mean(0), x.std(0)
        return self

    def __call__(self, y):
        return (self.project(y) - self.c) / self.scale

    def arrays(self):
        """What rebuilds this object next to a theory."""
        return {"form": self.form, **{k: getattr(self, k).cpu().numpy() for k in ("V", "c", "scale")}}


def simulate(n, model, theory, gen=None):
    """n data sets y with parameters from the simulation prior, in the theory's precision."""
    t = theory.T["wc"]
    f = torch.cat([theory(p) for p in draw_prior(n, model, t.device, t.dtype, gen).split(100_000)])
    return f + torch.randn(f.shape, device=t.device, dtype=t.dtype, generator=gen)


def fresh_batches(theory, inputs, half, pool=32):
    """For evidence.train: every example is a new simulation, used once. pool batches are made at a time, because the GPU is
    faster on large arrays."""
    ready = []

    def batch():
        if not ready:
            ready.extend(zip(*(inputs(simulate(pool * half, m, theory)).split(half) for m in ("w0wa", "lcdm"))))
        return torch.cat(ready.pop())
    return batch
