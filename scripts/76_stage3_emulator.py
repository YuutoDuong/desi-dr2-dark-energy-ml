"""Stage 3: the networks that replace CAMB. Pass criteria: README.md, Agreement limits.

  maps          reads the published likelihoods once and stores what the GPU versions need -> data/sims/stage3_maps.npz
  region f..    where the posteriors are: centre and covariance of the CMB parameters over the fits f (our own, scripts/77)
                -> results/stage3/region.npz
  make N n n_t  CAMB spectra in that region, n for training and n_t for tests -> data/sims/stage3_N.npz
  train TAG f.. four networks on the CAMB spectra in the files f (data/sims/stage3_<f>.npz) -> results/stage3/emulator_TAG.pt
  test TAG f    errors of emulator TAG on the test spectra of file f -> results/stage3/emulator_TAG_test_f.json

Run: python -I scripts/76_stage3_emulator.py maps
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

SIMS = paths.DATA_RAW.parent / "sims"
MAPS = SIMS / "stage3_maps.npz"
OUT = paths.RESULTS / "stage3"


def load(name, part):
    with np.load(SIMS / f"stage3_{name}.npz") as f:
        return f[f"x_{part}"], f[f"y_{part}"].astype(np.float64), f[f"H0_{part}"]


def maps():
    out = {}
    for which in cf.SETS:
        t0 = time.perf_counter()
        off = cf.Official(which)
        h = cf.High(off.high)
        out[f"{which}_metric"] = h.metric()
        for k, v in zip(("t0", "T", "U"), cf.lens_maps(off)):
            out[f"{which}_lens_{k}"] = v
        print(f"{which}: {time.perf_counter() - t0:.0f} s", flush=True)
        del off, h
    np.savez(MAPS, **out)
    print("wrote", MAPS)


def read_maps():
    with np.load(MAPS) as f:
        d = {k: f[k] for k in f.files}
    return {w: d[f"{w}_metric"] for w in cf.SETS}, {w: tuple(d[f"{w}_lens_{k}"] for k in ("t0", "T", "U")) for w in cf.SETS}


def train(tag, *files):
    t0 = time.perf_counter()
    with np.load(SIMS / "stage3_pilot.npz") as f:                  # the reference spectrum only sets units
        chol, ref = f["chol"], f["ref"].astype(np.float64)
    centre, radius = cf.CENTRE, cf.RADIUS
    if tag != "pilot":
        with np.load(OUT / "region.npz") as d:
            centre, chol, radius = d["centre"], d["chol"], 7.0
    parts = [load(f, "train") for f in files]
    x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    metric, lens = read_maps()
    tg = cf.Targets(x, y, ref, metric["desi"], lens)
    c = tg.encode(x, y)
    print(f"{len(x)} training spectra; numbers per group {tg.sizes}; {time.perf_counter() - t0:.0f} s", flush=True)
    members = [cf.train(x, c, chol, seed, log=True, centre=centre, radius=radius) for seed in range(1, 5)]
    val = np.array([m["val_chi2"] for m in members])
    for i in np.flatnonzero(val > 5 * np.median(val)):             # a failed training would spoil the mean: train that one again
        print(f"  seed {i + 1} failed ({val[i]:.3g} against a median of {np.median(val):.3g}): again with seed {i + 11}", flush=True)
        members[i] = cf.train(x, c, chol, i + 11, log=True, centre=centre, radius=radius)
    val = np.array([m["val_chi2"] for m in members])
    if val.max() > 5 * np.median(val):
        raise RuntimeError(f"a network is still much worse than the others: {val}")
    print(f"four networks trained; {time.perf_counter() - t0:.0f} s", flush=True)
    red = {}
    for which in cf.SETS:
        off = cf.Official(which, lens=False)
        red[which] = dict(cf.High(off.high).reduce(tg.high_basis()), lens_t0=lens[which][0], **cf.low_tables(off))
        del off
    torch.save(dict(members=members, chol=chol, centre=centre, radius=radius, ref=ref, basis=tg.basis, proj=tg.projections(), red=red, files=files, n=len(x)),
               OUT / f"emulator_{tag}.pt")
    print(f"wrote {OUT / f'emulator_{tag}.pt'}; {time.perf_counter() - t0:.0f} s", flush=True)


def region(*fits, half=5.5):
    """Centre and covariance of the six CMB parameters, over the fits together with equal weight. half: half-width of the
    sampler's box in these units; the training points go out to a radius of 7."""
    m, c = [], []
    for f in fits:
        with np.load(OUT / "fits" / f"{f}.npz") as d:
            x, w = d["x"][:, :6], d["w"]
        m.append(w @ x)
        c.append(np.cov(x.T, aweights=w))
        print(f"{f}: " + ", ".join(f"{n} {a:.5f} +- {np.sqrt(v):.5f}" for n, a, v in zip(cf.NAMES, m[-1], np.diag(c[-1]))))
    m = np.array(m)
    centre = m.mean(0)
    cov = np.mean(c, 0) + (m - centre).T @ (m - centre) / len(m)
    chol = np.linalg.cholesky(cov)
    for f in fits:
        with np.load(OUT / "fits" / f"{f}.npz") as d:
            z, w = np.linalg.solve(chol, (d["x"][:, :6] - centre).T).T, d["w"]
        r = np.linalg.norm(z, axis=1)
        print(f"{f}: weight beyond radius 5, 6, 7: " + ", ".join(f"{w[r > a].sum():.1e}" for a in (5, 6, 7))
              + f"; beyond |z| = {half}: {w[np.abs(z).max(1) > half].sum():.1e}")
    np.savez(OUT / "region.npz", centre=centre, chol=chol, half=half, fits=np.array(fits))
    print("centre", dict(zip(cf.NAMES, centre.round(5))), "sigma", np.sqrt(np.diag(cov)))


def draw(n, seed, radius=7.0):
    """Points of the region: directions uniform, distance radius * u^(1/3) (denser in the middle than a uniform ball), w0 and wa
    uniform over the box of cmb_full with w0 + wa below its cut."""
    from scipy.stats import norm, qmc
    with np.load(OUT / "region.npz") as d:
        centre, chol = d["centre"], d["chol"]
    u = qmc.Sobol(9, seed=seed).random_base2(int(np.ceil(np.log2(4 * n))))
    z = norm.ppf(np.clip(u[:, :6], 1e-12, 1 - 1e-12))
    z *= (radius * u[:, 6] ** (1 / 3) / np.linalg.norm(z, axis=1))[:, None]
    (a0, a1), (b0, b1) = cf.W_BOX
    x = np.column_stack([centre + z @ chol.T, a0 + (a1 - a0) * u[:, 7], b0 + (b1 - b0) * u[:, 8]])
    return x[(x[:, 6] + x[:, 7] < cf.W_CUT) & (x[:, 5] > 0.011)]


def make(name, n_train, n_test):
    from desi_lik import camb_pool
    out = {}
    for part, n, seed in (("train", int(n_train), 11), ("test", int(n_test), 12)):
        pool = draw(n, seed)[:int(1.04 * n) + 10]                  # a few points have no H0 in DESI's range
        keep = [(pool[i], r) for i, r in camb_pool.run(pool, dtype=np.float32, label=part) if r is not None][:n]
        if len(keep) < n:
            raise RuntimeError(f"only {len(keep)} of {n} points have a CAMB solution")
        out[f"x_{part}"] = np.array([x for x, _ in keep])
        out[f"y_{part}"] = np.array([r[0] for _, r in keep])
        out[f"H0_{part}"] = np.array([r[1] for _, r in keep])
        out[f"rdrag_{part}"] = np.array([r[2] for _, r in keep])
    np.savez(SIMS / f"stage3_{name}.npz", **out)
    print(f"wrote {SIMS / f'stage3_{name}.npz'}")


def inner(x, h0):
    """Test points a posterior could reach: within the extremes of the widest stage 1 chain (DESI + CMB prior)."""
    return ((x[:, 6] > -1.35) & (x[:, 6] < 0.14) & (x[:, 7] < 0.84) & (x[:, 6] + x[:, 7] < -0.5) & (h0 > 57) & (h0 < 73))


def test(tag, name):
    pack = torch.load(OUT / f"emulator_{tag}.pt", weights_only=False)
    x, y, h0 = load(name, "test")
    metric, lens = read_maps()
    ref = pack["ref"]
    out = dict(n=len(x), inner=int(inner(x, h0).sum()))
    like = {w: cf.FullLike(pack, w, bao=False) for w in cf.SETS}
    xx = torch.as_tensor(x, device="cuda")
    c = like["desi"].em(xx)
    tt, ee = (v.cpu().numpy() for v in like["desi"].low(c, xx))
    # stacked spectra of the emulator and their errors
    tgt = cf.Targets.__new__(cf.Targets)
    tgt.basis, tgt.L = pack["basis"], np.linalg.cholesky(metric["desi"])
    amp = cf.amplitude(x)[:, None]
    cc = c.cpu().numpy()[:, like["desi"].slices["high"]]
    s_em = np.column_stack([np.ones(len(x)), cc]) @ tgt.high_basis().T * amp
    d = s_em - cf.stack(y)
    parts = {}
    for w in cf.SETS:
        parts[f"highl_{w}"] = np.einsum("ni,ni->n", d @ metric[w], d)
        u, v = like[w].lens_vectors(c)
        t = np.einsum("isl,nsl->ni", lens[w][1], y), np.einsum("isl,nsl->ni", lens[w][2], y)
        e = u.cpu().numpy() - t[0] + ((v.cpu().numpy() - t[1]) if v is not None else 0)
        parts[f"lensing_{w}"] = (e ** 2).sum(1)
    stt, see = cf.sigma_low(ref)
    ett = np.log(tt / y[:, cf.TT, 2:30]) / stt
    eee = (np.sqrt(ee) - np.sqrt(y[:, cf.EE, 2:30])) / np.exp((x[:, 4:5] - 3.044) / 2) / see
    parts["lowTT"], parts["lowEE"] = (ett ** 2).sum(1), (eee ** 2).sum(1)
    for w in cf.SETS:
        parts[f"total_{w}"] = parts[f"highl_{w}"] + parts[f"lensing_{w}"] + parts["lowTT"] + parts["lowEE"]
    # error per multipole: the error of one multipole with all others fixed, the strictest choice
    per = np.abs(d) * np.sqrt(np.diag(metric["desi"]))
    per = np.maximum(per.max(1), np.maximum(np.abs(ett).max(1), np.abs(eee).max(1)))
    ok = inner(x, h0)
    q = lambda a, p: float(np.quantile(a, p))  # noqa: E731
    out["per_multipole_99"] = q(per, 0.99)
    out["per_multipole_99_inner"] = q(per[ok], 0.99)
    for k, v in parts.items():
        out[k] = dict(median=q(v, 0.5), q99=q(v, 0.99), inner_median=q(v[ok], 0.5), inner_q99=q(v[ok], 0.99), inner_max=float(v[ok].max()))
        print(f"{k:14s} chi2 error: median {out[k]['median']:.2e}, 99% {out[k]['q99']:.2e} | inner: median "
              f"{out[k]['inner_median']:.2e}, 99% {out[k]['inner_q99']:.2e}, largest {out[k]['inner_max']:.2e}", flush=True)
    each = like["desi"].em(xx, every=True).cpu().numpy()
    truth = np.concatenate([like["desi"].encode(x[i:i + 50], y[i:i + 50]).cpu().numpy() for i in range(0, len(x), 50)])
    out["each_network_inner_median"] = [float(np.median(((e - truth)[ok] ** 2).sum(1))) for e in each]
    print("each network alone, inner median of the summed squared error: " + ", ".join(f"{v:.2e}" for v in out["each_network_inner_median"]), flush=True)
    print(f"largest error per multipole at 99% of the points: {out['per_multipole_99']:.3f} of the error of that multipole "
          f"({out['per_multipole_99_inner']:.3f} inner); {out['inner']} of {out['n']} points are inner", flush=True)
    np.savez(OUT / f"emulator_{tag}_test_{name}.npz", x=x, per=per, inner=ok, **parts)
    (OUT / f"emulator_{tag}_test_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
