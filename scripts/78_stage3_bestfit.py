"""Stage 3: best fits (maximum of the posterior, as DESI's chi2_MAP), found with the networks and finished with CAMB itself.

  78_stage3_bestfit.py TAG CMB SN [TAG_OF_FITS]      both models of one row -> results/stage3/bestfit/TAG_CMB_SN.json

1. Networks: Newton's method from the best five samples of the fit (scripts/77), over all 17 (15) parameters inside DESI's limits;
   all derivatives and trial steps of one iteration are one batch on the GPU.
2. CAMB: the same with the slopes from CAMB's own spectra (central differences, 17 runs per iteration) and the curvature of step 1,
   which decides only how fast this converges, not where.
3. The published likelihood code scores the final point; these chi2 are the ones reported.
The low-l EE likelihood is a table with steps; both minimisations use it interpolated, the final score does not.
dchi2_MAP follows DESI's definition (arXiv 2503.14738, Section VII and Table 6): twice the difference of the negative log posteriors
at the two maxima, so it includes the Gaussian priors on the three calibrations. The likelihoods alone are listed as well.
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
NAMES = cf.NAMES + cf.NUISANCE
SIG = np.array([0.01, 0.01, 0.0025])
LIM = [PRIORS[k] for k in cf.NAMES] + [(0, 50)] * 3 + [(0, 5)] * 3 + [(0.9, 1.1)] * 2 + [(0.97, 1.03)]


class Objective:
    """-2 ln(posterior), up to a constant, at the 17 parameters; camb=True: with CAMB's spectra, remembered per x."""

    def __init__(self, like, dark, camb=False):
        self.like, self.dark, self.camb, self.calls, self.memory = like, dark, camb, 0, {}

    def full(self, v):
        v = np.asarray(v, dtype=float)
        return v if self.dark else np.concatenate([v[:6], [-1.0, 0.0], v[6:]])

    def coef(self, x):
        if not self.camb:
            return None
        key = x.tobytes()
        if key not in self.memory:
            self.calls += 1
            y, _ = cf.spectra(cf.camb_params(x))
            self.memory[key] = self.like.encode(x[None], y)
        return self.memory[key]

    def many(self, V, smooth=True):
        V = np.array([self.full(v) for v in np.atleast_2d(V)])
        x, nu = (torch.as_tensor(a, device="cuda") for a in (V[:, :8], V[:, 8:]))
        c = torch.cat([self.coef(v[:8].copy()) for v in V]) if self.camb else None
        ll = sum(self.like.terms(x, nu, c=c, smooth=smooth).values()).cpu().numpy()
        return -2 * ll + (((V[:, 14:] - 1) / SIG) ** 2).sum(1)

    def __call__(self, v):
        f = float(self.many(v)[0])
        return f if np.isfinite(f) else 1e8


def names(dark):
    return NAMES if dark else [n for n in NAMES if n not in ("w", "wa")]


def limits(dark):
    return [b for n, b in zip(NAMES, LIM) if dark or n not in ("w", "wa")]


def derivatives(f, v, step, second=True):
    """Value, slopes and (optionally) second derivatives of f at v by central differences, in one batch."""
    n, e = len(v), np.diag(step)
    pts = [v] + [v + s * e[i] for i in range(n) for s in (1, -1)]
    if second:
        pts += [v + a * e[i] + b * e[j] for i in range(n) for j in range(i) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    val = f(np.array(pts))
    f0, one = val[0], val[1:2 * n + 1].reshape(n, 2)
    g = (one[:, 0] - one[:, 1]) / (2 * step)
    if not second:
        return f0, g, None
    H = np.diag((one[:, 0] + one[:, 1] - 2 * f0) / step ** 2)
    two, k = val[2 * n + 1:].reshape(-1, 4), 0
    for i in range(n):
        for j in range(i):
            H[i, j] = H[j, i] = (two[k, 0] - two[k, 1] - two[k, 2] + two[k, 3]) / (4 * step[i] * step[j])
            k += 1
    return f0, g, H


def positive(H):
    w, e = np.linalg.eigh(H)
    return (e * np.maximum(np.abs(w), 1e-8 * np.abs(w).max())) @ e.T


def newton(f, v, sig, lim, iters=60, tol=1e-5):
    """Minimum of f (a batch function) inside the limits. The limits of a batch point are respected by moving it onto them."""
    clip = lambda u: np.clip(u, lim[:, 0], lim[:, 1])  # noqa: E731
    inside = lambda U: f(np.array([clip(u) for u in U]))  # noqa: E731
    alphas, calm = 2.0 ** np.arange(1, -12, -1), 0
    for it in range(iters):
        step = np.minimum(0.2 * sig, 0.2 * np.ptp(lim, axis=1))
        base = np.clip(v, lim[:, 0] + step, lim[:, 1] - step)      # differences stay inside the limits
        f0 = float(f(v[None])[0])
        _, g, H = derivatives(f, base, step)
        g = g + H @ (v - base)                                     # slopes at v itself, to second order
        held = ((v <= lim[:, 0]) & (g > 0)) | ((v >= lim[:, 1]) & (g < 0))
        i = np.flatnonzero(~held)
        d = np.zeros(len(v))
        S = np.outer(sig[i], sig[i])
        d[i] = -np.linalg.solve(positive(H[np.ix_(i, i)] * S), g[i] * sig[i]) * sig[i]
        trial = np.array([v + a * d for a in alphas])
        val = np.where(np.isfinite(t := inside(trial)), t, 1e300)
        k = int(val.argmin())
        gain = f0 - val[k]
        if gain > 0:
            v = clip(trial[k])
        calm = calm + 1 if gain < tol else 0
        if calm == 2:
            break
    return v, float(f(v[None])[0]), it + 1, held


def emulator_fit(like, dark, starts, sig):
    f, lim, best = Objective(like, dark), np.array(limits(dark), dtype=float), None
    got = []
    for v0 in starts:
        v, val, it, held = newton(f.many, v0, sig, lim)
        got.append(val)
        if best is None or val < best[1]:
            best = (v, val, held)
    print(f"  networks: minima from five starts {[round(a, 4) for a in got]}; held at a limit: {[names(dark)[i] for i in np.flatnonzero(best[2])]}", flush=True)
    return best[0], best[1], float(max(got) - min(got)), best[2]


def camb_fit(like, dark, v0, sig, held, iters=6, tol=2e-3):
    """Finish with CAMB, from the networks' best fit. Coordinates t: v = v0 + L t with L lower triangular, L L^T = 2 H^-1 (H from the
    networks) and the CMB parameters first, so that steps in foregrounds and calibrations need no CAMB run."""
    lim = np.array(limits(dark), dtype=float)
    free = np.flatnonzero(~held)
    emu, f = Objective(like, dark), Objective(like, dark, camb=True)
    step = np.minimum(0.2 * sig, 0.2 * np.ptp(lim, axis=1))
    base = np.clip(v0, lim[:, 0] + step, lim[:, 1] - step)
    H = positive(derivatives(emu.many, base, step)[2][np.ix_(free, free)] * np.outer(sig[free], sig[free])) / np.outer(sig[free], sig[free])
    L = np.linalg.cholesky(2 * np.linalg.inv(H))
    nc = 8 if dark else 6

    def put(t):
        v = v0.copy()
        v[free] = v0[free] + L @ t
        return np.clip(v, lim[:, 0], lim[:, 1])
    t, hist, size = np.zeros(len(free)), [], 0.3
    val = start = float(f.many(put(t)[None])[0])
    for _ in range(iters):
        e = size * np.eye(len(free))
        one = f.many(np.array([put(t + s * e[i]) for i in range(len(free)) for s in (1, -1)])).reshape(-1, 2)
        g = (one[:, 0] - one[:, 1]) / (2 * size)                   # in these coordinates the function is |t|^2 + const
        for a in (1.0, 0.5, 0.25):
            new = t - a * g / 2
            v_new = float(f.many(put(new)[None])[0])
            if v_new < val:
                break
        hist.append(round(val - v_new, 5))
        if v_new < val:
            t, val = new, v_new
        if hist[-1] < tol:
            break
    print(f"  CAMB: {start:.4f} at the networks' best fit, {val:.4f} after {f.calls} CAMB runs (gains {hist}); moved by {np.linalg.norm(t):.3f} "
          f"sigma", flush=True)
    return put(t), val, start, f.calls, float(np.linalg.norm(t)), nc


def official_terms(off, sim, v):
    """The published likelihood code at one point, with CAMB's spectra and distances."""
    y, r = cf.spectra(cf.camb_params(v[:8]))
    out = {k: -2 * a for k, a in off.loglikes(y, dict(zip(cf.NUISANCE, v[8:]))).items()}
    bao, sn = sim.parts["bao"], sim.parts.get("sn")
    d = r.get_derived_params()
    mu = bao.theory(r.angular_diameter_distance(bao.z)[None], r.hubble_parameter(bao.z)[None], np.array([d["rdrag"]]))
    out["bao"] = float(bao.chi2(bao.obs, mu)[0])
    if sn is not None:
        out["sn"] = float(sn.chi2(sn.obs, sn.theory(r.angular_diameter_distance(sn.zcmb)[None]))[0])
    h0 = r.Params.H0
    return out, dict(H0=h0, rdrag=d["rdrag"], omm=(v[0] + v[1] + cf.OMNU) / (h0 / 100) ** 2)


def main(tag, which, sn, fits=None, seed="gpu1"):
    t0 = time.perf_counter()
    target = OUT / "bestfit" / f"{tag}_{which}_{sn}.json"
    if target.exists() and target.stat().st_mtime > (OUT / f"emulator_{tag}.pt").stat().st_mtime:
        print(f"{target.name}: done before", flush=True)
        return
    pack = torch.load(OUT / f"emulator_{tag}.pt", weights_only=False)
    like = cf.FullLike(pack, which, None if sn == "none" else sn)
    off = cf.official(which)
    out = dict(tag=tag, cmb=which, sn=sn, models={})
    for model in ("lcdm", "w0wa"):
        dark = model == "w0wa"
        with np.load(OUT / "fits" / f"{fits or tag}_{which}_{sn}_{model}_{seed}.npz") as d:
            v, w = np.column_stack([d["x"], d["nu"]]), d["w"]
            post = d["lnL"] - 0.5 * (((d["nu"][:, 6:] - 1) / SIG) ** 2).sum(1)
        if not dark:
            v = np.delete(v, [6, 7], 1)
        sig = np.sqrt(np.average((v - np.average(v, 0, w)) ** 2, 0, w))
        starts = v[np.argsort(-post)[:5]]
        print(f"{tag} {which} {sn} {model}: best sample {-2 * post.max():.3f}", flush=True)
        v1, f1, spread, held = emulator_fit(like, dark, starts, sig)
        v2, f2, start, calls, moved, _ = camb_fit(like, dark, v1, sig, held)
        fixed = [names(dark)[i] for i in np.flatnonzero(held)]
        f = Objective(like, dark)
        chi2, derived = official_terms(off, like.geo.sim, f.full(v2))
        chi2_emu_point, _ = official_terms(off, like.geo.sim, f.full(v1))
        prior = float((((f.full(v2)[14:] - 1) / SIG) ** 2).sum())
        out["models"][model] = dict(
            params=dict(zip(NAMES, f.full(v2).tolist())), derived=derived, chi2=chi2, chi2_total=sum(chi2.values()), prior_calibrations=prior,
            networks=dict(params=dict(zip(NAMES, f.full(v1).tolist())), objective=f1, spread_of_starts=spread, chi2_total_published_code=sum(chi2_emu_point.values())),
            camb=dict(objective=f2, objective_at_networks_best_fit=start, runs=calls, moved_sigma=moved, held_at_limit=fixed))
        print(f"  chi2 {sum(chi2.values()):.3f} = " + " + ".join(f"{k} {a:.3f}" for k, a in chi2.items())
              + f"; calibrations {prior:.3f}; H0 {derived['H0']:.3f}", flush=True)
    a, b = out["models"]["lcdm"], out["models"]["w0wa"]
    out["dchi2_likelihoods"] = b["chi2_total"] - a["chi2_total"]
    out["dchi2_MAP"] = out["dchi2_likelihoods"] + b["prior_calibrations"] - a["prior_calibrations"]
    out["dchi2_MAP_networks"] = b["networks"]["objective"] - a["networks"]["objective"]
    out["minutes"] = (time.perf_counter() - t0) / 60
    (OUT / "bestfit").mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"{which} {sn}: dchi2_MAP {out['dchi2_MAP']:.3f} (likelihoods alone {out['dchi2_likelihoods']:.3f}; networks "
          f"{out['dchi2_MAP_networks']:.3f}); {out['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
