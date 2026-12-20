"""Stage 4: best fit (maximum of the posterior, DESI's chi2_MAP) of every form of dark energy, as scripts/78: Newton's method with the
networks, finished with slopes from CAMB itself, the final point scored with CAMB and the published likelihood code.

  94_forms_bestfit.py TAG ROW FORM [FORM ..]      -> results/stage4/bestfit/FORM_ROW.json
dchi2_MAP is relative to the LCDM best fit of stage 3 (results/stage3/bestfit/final_desi_ROW.json).
"""
import importlib.util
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


def module(name):
    s = importlib.util.spec_from_file_location("m_" + name[:2], next(p for p in (Path(__file__).with_name(name), paths.SCRIPTS / name) if p.exists()))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


S3, FIT = module("78_stage3_bestfit.py"), module("93_forms_fit.py")
SIG = S3.SIG


class Objective:
    """-2 ln(posterior), up to a constant, at v = (six CMB parameters, the form's parameters, nine nuisance parameters). camb: with
    CAMB's spectra, remembered per point."""

    def __init__(self, like, form, camb=False):
        self.like, self.form, self.camb, self.calls, self.memory = like, form, camb, 0, {}

    def split(self, V):
        V = np.atleast_2d(V)
        return np.column_stack([V[:, :6], self.form.expand(V[:, 6:6 + self.form.k])]), V[:, 6 + self.form.k:]

    def coef(self, x):
        key = x.tobytes()
        if key not in self.memory:
            self.calls += 1
            y, _ = cf.spectra(df.camb_params(self.form.physics, x, transition(self.like, self.form, x)))
            self.memory[key] = self.like.encode(x[None], y)
        return self.memory[key]

    def many(self, V, smooth=True):
        x, nu = self.split(V)
        c = torch.cat([self.coef(v.copy()) for v in x]) if self.camb else None
        ll = sum(self.like.terms(*(torch.as_tensor(a, device="cuda") for a in (x, nu)), c=c, smooth=smooth).values()).cpu().numpy()
        out = -2 * ll + (((nu[:, 6:] - 1) / SIG) ** 2).sum(1)
        return np.where(self.form.valid(V[:, 6:6 + self.form.k] if V.ndim > 1 else V[None, 6:6 + self.form.k]) & np.isfinite(out), out, 1e8)


def transition(like, form, x):
    """log10(1 + z_t) at x for emergent dark energy, otherwise None."""
    if form.physics != "emergent":
        return None
    p = like.geo.points(torch.as_tensor(np.atleast_2d(x), device="cuda"))
    return float(like.geo.z_transition(p)[0])


def limits(form):
    """The prior, with edges that are open in the prior moved in by a hair."""
    return np.array([PRIORS[k] for k in cf.NAMES[:6]] + [(a + 1e-9, b - 1e-9) for a, b in form.box] + [(0, 50)] * 3 + [(0, 5)] * 3
                    + [(0.9, 1.1)] * 2 + [(0.97, 1.03)], dtype=float)


def camb_fit(like, form, v0, cov, held, iters=6, tol=2e-3):
    """Finish with CAMB, from the networks' best fit, as scripts/78 camb_fit but sturdier: along the narrow curved valley of jbp in w0 and
    wa the function is far from a parabola. One step in t is one standard deviation of the posterior in directions that are not
    correlated, and the slopes are those of (CAMB - networks), which is small and smooth, plus the networks' own from small steps."""
    lim = limits(form)
    free = np.flatnonzero(~held)
    emu, f = Objective(like, form), Objective(like, form, camb=True)
    sig = np.sqrt(np.diag(cov))
    L = sig[free, None] * np.linalg.cholesky(np.linalg.inv(np.linalg.inv(cov / np.outer(sig, sig))[np.ix_(free, free)]))

    def put(t):
        v = v0.copy()
        v[free] = v0[free] + L @ t
        return np.clip(v, lim[:, 0], lim[:, 1])

    def slopes(fun, t, size):
        one = fun(np.array([put(t + s * size * e) for e in np.eye(len(free)) for s in (1, -1)])).reshape(-1, 2)
        return (one[:, 0] - one[:, 1]) / (2 * size)
    t, hist = np.zeros(len(free)), []
    val = start = float(f.many(put(t)[None])[0])
    for _ in range(iters):
        g = slopes(lambda U: f.many(U) - emu.many(U), t, 0.3) + slopes(emu.many, t, 0.05)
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
    print(f"  CAMB: {start:.4f} at the networks' best fit, {val:.4f} after {f.calls} CAMB runs (gains {hist}); moved by {np.linalg.norm(t):.3f} sigma", flush=True)
    return put(t), val, start, f.calls, float(np.linalg.norm(t))


def official_terms(off, like, form, v):
    """The published likelihood code at one point, with CAMB's spectra and distances."""
    x = Objective(like, form).split(v)[0][0]
    y, r = cf.spectra(df.camb_params(form.physics, x, transition(like, form, x)))
    out = {k: -2 * a for k, a in off.loglikes(y, dict(zip(cf.NUISANCE, v[6 + form.k:]))).items()}
    bao, sn = like.geo.sim.parts["bao"], like.geo.sim.parts.get("sn")
    d = r.get_derived_params()
    out["bao"] = float(bao.chi2(bao.obs, bao.theory(r.angular_diameter_distance(bao.z)[None], r.hubble_parameter(bao.z)[None], np.array([d["rdrag"]])))[0])
    if sn is not None:
        out["sn"] = float(sn.chi2(sn.obs, sn.theory(r.angular_diameter_distance(sn.zcmb)[None]))[0])
    h0 = r.Params.H0
    return out, dict(H0=h0, rdrag=d["rdrag"], omm=(x[0] + x[1] + cf.OMNU) / (h0 / 100) ** 2)


def main(tag, row, *forms):
    (df.OUT / "bestfit").mkdir(exist_ok=True)
    which, sn = FIT.data(row)
    off = cf.official(which)
    lcdm = json.loads((paths.RESULTS / "stage3" / "bestfit" / f"final_{which}_{sn or 'none'}.json").read_text(encoding="utf-8"))["models"]["lcdm"]
    base = lcdm["chi2_total"] + lcdm["prior_calibrations"]
    pack = torch.load(df.OUT / f"emulator_{tag}.pt", weights_only=False)
    likes = {}
    for name in forms:
        t0, target, form = time.perf_counter(), df.OUT / "bestfit" / f"{name}_{row}.json", df.FORMS[name]
        if target.exists():
            print(f"{target.name}: done before", flush=True)
            continue
        like = likes.setdefault(form.physics, df.Like(pack, form.physics, sn, which)) if form.physics not in likes else likes[form.physics]
        with np.load(df.OUT / "fits" / f"{name}_{row}_gpu1.npz") as d:
            V, w = np.column_stack([d["x"][:, :6], d["q"], d["nu"]]), d["w"]
            post = d["lnL"] - 0.5 * (((d["nu"][:, 6:] - 1) / SIG) ** 2).sum(1)
        cov, lim = np.cov(V.T, aweights=w, ddof=0), limits(form)
        sig = np.sqrt(np.diag(cov))
        f, best, got = Objective(like, form), None, []
        order = np.argsort(-post)
        starts = [order[0]] + list(order[1:200][np.random.default_rng(0).permutation(199)[:4]])
        for i in starts:
            v, val, _, _ = S3.newton(f.many, np.clip(V[i], lim[:, 0], lim[:, 1]), sig, lim)
            got.append(val)
            if best is None or val < best[1]:
                best = (v, val)
        hair = 1e-6 * np.ptp(lim, axis=1)                          # whatever ends on a limit stays there: a slope across the limit is wrong
        best = (*best, (best[0] <= lim[:, 0] + hair) | (best[0] >= lim[:, 1] - hair))
        names = cf.NAMES[:6] + form.params + cf.NUISANCE
        at = [names[i] for i in np.flatnonzero(best[2])]
        print(f"{name} {row}: best sample {-2 * post.max():.3f}; networks: minima from five starts {[round(a, 4) for a in got]}; held at a limit: {at}", flush=True)
        v2, f2, start, calls, moved = camb_fit(like, form, best[0], cov, best[2])
        chi2, derived = official_terms(off, like, form, v2)
        prior = float((((v2[6 + form.k:][6:] - 1) / SIG) ** 2).sum())
        out = dict(form=name, row=row, params=dict(zip(names, v2.tolist())), q=form.expand(v2[None, 6:6 + form.k])[0].tolist(), derived=derived, chi2=chi2,
                   chi2_total=sum(chi2.values()), prior_calibrations=prior, dchi2_MAP=sum(chi2.values()) + prior - base,
                   networks=dict(params=dict(zip(names, best[0].tolist())), objective=best[1], spread_of_starts=float(max(got) - min(got))),
                   camb=dict(objective=f2, objective_at_networks_best_fit=start, runs=calls, moved_sigma=moved, held_at_limit=at), minutes=(time.perf_counter() - t0) / 60)
        out["dchi2_MAP_networks"] = out["networks"]["objective"] - lcdm["networks"]["objective"]
        target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
        print(f"{name} {row}: dchi2_MAP {out['dchi2_MAP']:.3f} (networks {out['dchi2_MAP_networks']:.3f}); "
              + ", ".join(f"{k} {out['params'][k]:.3f}" for k in form.params) + f", H0 {derived['H0']:.2f}; {out['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
