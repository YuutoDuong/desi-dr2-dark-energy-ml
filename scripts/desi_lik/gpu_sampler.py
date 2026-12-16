"""A second, independent way to the posterior and to ln Z, for posteriors that are cheap to evaluate in large batches on the GPU
(stage 3; the first way is nested sampling with nautilus).

1. mcmc        thousands of Metropolis walkers side by side; the proposal is learned from the walkers during the burn-in
2. mixture     a mixture of Gaussians fitted to half of the walkers' points (expectation-maximisation)
3. importance  ln Z and the posterior from draws of a Student-t version of that mixture, each weighted with posterior / proposal

f(t): ln(likelihood x prior density) for points t (N, d), -inf where the prior is zero.
"""
import math

import torch


@torch.no_grad()
def mcmc(f, start, steps=1500, burn=700, seed=0, thin=10):
    """start (n, d). Returns the kept points (m, d), their f and the acceptance rate after the burn-in."""
    g = torch.Generator(device=start.device).manual_seed(seed)
    t, n, d = start.clone(), *start.shape
    lp = f(t)
    if not bool(torch.isfinite(lp).all()):
        good = torch.isfinite(lp)
        t = t[good][torch.randint(int(good.sum()), (n,), generator=g, device=t.device)]
        lp = f(t)
    keep, keep_lp, acc = [], [], 0.0
    L = torch.linalg.cholesky(torch.cov(t.T) + 1e-12 * torch.diag(torch.var(t, 0)))
    for i in range(steps):
        if i < burn and i % 50 == 49:                              # learn the proposal from the walkers themselves
            L = torch.linalg.cholesky(torch.cov(t.T))
        size = 2.38 / math.sqrt(d) * (1.0 if i % 5 else 0.2)       # now and then a small step, for the curved directions
        new = t + size * torch.randn((n, d), generator=g, device=t.device, dtype=t.dtype) @ L.T
        ln = f(new)
        ok = torch.log(torch.rand(n, generator=g, device=t.device, dtype=t.dtype)) < ln - lp
        t, lp = torch.where(ok[:, None], new, t), torch.where(ok, ln, lp)
        if i >= burn:
            acc += float(ok.double().mean())
            if (i - burn) % thin == thin - 1:
                keep.append(t.clone())
                keep_lp.append(lp.clone())
    return torch.stack(keep), torch.stack(keep_lp), acc / (steps - burn)


@torch.no_grad()
def mixture(x, k=8, iters=60, seed=0):
    """Gaussian mixture by expectation-maximisation. x (N, d). Returns weights (k,), means (k, d), Cholesky factors (k, d, d)."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    n, d = x.shape
    L0 = torch.linalg.cholesky(torch.cov(x.T))
    m0 = x.mean(0)
    z = torch.linalg.solve_triangular(L0, (x - m0).T, upper=False).T
    mu = z[torch.randint(n, (k,), generator=g, device=x.device)]
    L = torch.eye(d, device=x.device, dtype=x.dtype).repeat(k, 1, 1)
    lw = torch.full((k,), -math.log(k), device=x.device, dtype=x.dtype)
    for _ in range(iters):
        lp = log_gauss(z, mu, L) + lw
        r = torch.softmax(lp, 1)
        s = r.sum(0) + 1e-9
        mu = (r.T @ z) / s[:, None]
        for j in range(k):
            y = z - mu[j]
            c = (y * r[:, j:j + 1]).T @ y / s[j]
            L[j] = torch.linalg.cholesky(c + 1e-3 * torch.eye(d, device=x.device, dtype=x.dtype))
        lw = torch.log(s / s.sum())
    return torch.exp(lw), m0 + mu @ L0.T, L0 @ L


def log_gauss(x, mu, L):
    """(N, k): ln of each Gaussian's density at x."""
    d, out = x.shape[1], []
    for j in range(len(mu)):
        y = torch.linalg.solve_triangular(L[j], (x - mu[j]).T, upper=False)
        out.append(-0.5 * (y ** 2).sum(0) - torch.log(torch.diagonal(L[j])).sum() - 0.5 * d * math.log(2 * math.pi))
    return torch.stack(out, 1)


def log_student(x, w, mu, L, nu):
    d, out = x.shape[1], []
    c = math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi)
    for j in range(len(mu)):
        y = torch.linalg.solve_triangular(L[j], (x - mu[j]).T, upper=False)
        out.append(c - 0.5 * (nu + d) * torch.log1p((y ** 2).sum(0) / nu) - torch.log(torch.diagonal(L[j])).sum())
    return torch.logsumexp(torch.stack(out, 1) + torch.log(w), 1)


@torch.no_grad()
def importance(f, w, mu, L, n=2_000_000, nu=12.0, batch=8192, seed=1):
    """ln Z = ln of the mean of f / proposal. Returns ln Z, its standard error, the effective sample size, and the points with
    their normalised weights."""
    dev, d = mu.device, mu.shape[1]
    g = torch.Generator(device=dev).manual_seed(seed)
    torch.manual_seed(seed)
    chi = torch.distributions.Chi2(torch.tensor(nu, dtype=mu.dtype, device=dev))
    xs, lws = [], []
    for _ in range(math.ceil(n / batch)):
        j = torch.multinomial(w, batch, replacement=True, generator=g)
        z = torch.randn((batch, d), generator=g, device=dev, dtype=mu.dtype) / torch.sqrt(chi.sample((batch,)) / nu)[:, None]
        x = mu[j] + torch.einsum("nij,nj->ni", L[j], z)
        xs.append(x.cpu())
        lws.append((f(x) - log_student(x, w, mu, L, nu)).cpu())
    x, lw = torch.cat(xs), torch.cat(lws)
    m = lw.max()
    r = torch.exp(lw - m)
    mean = r.mean()
    return (float(m + torch.log(mean)), float(r.std() / mean / math.sqrt(len(r))), float(r.sum() ** 2 / (r ** 2).sum()),
            x, r / r.sum())
