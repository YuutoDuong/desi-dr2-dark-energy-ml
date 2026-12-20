"""Stage 4: one set of networks for the CMB spectra of every form of dark energy. Limits: README.md, one folder up.

  make PHYSICS n n_t    CAMB spectra of one new form, n for training and n_t for tests -> data/sims/stage4_PHYSICS.npz (cpl: only
                        the corner wa < -3 that mirage needs; stage 3 has the rest)
  train TAG [without PHYSICS]   four networks on all forms together, with stage 3's spectra for cpl -> results/stage4/emulator_TAG.pt
                        (with "without": one network, trained without that form, for the test of how far the networks carry over)
  test TAG [PHYSICS ..] errors on the test spectra, for each form separately -> results/stage4/emulator_TAG_test.json

Run: python -I "Github's updated/scripts/92_forms_emulator.py" make ba 800 100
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

SIMS = paths.DATA_RAW.parent / "sims"
STAGE3 = paths.RESULTS / "stage3"


def make(physics, n_train, n_test):
    seed = 100 + 10 * (df.NEW + ("cpl",)).index(physics)
    geo = df.Geometry(physics)                                     # on the processor: only H0 and z_t are needed here
    out = {}
    for part, n, s in (("train", int(n_train), seed), ("test", int(n_test), seed + 1)):
        m = int(1.6 * n) + 20                                      # some points have no H0 in DESI's range (20% for log)
        r = np.random.default_rng(s)
        x = np.column_stack([df.draw_cmb(m, s), geo.region.draw(r, m) if physics != "cpl"
                             else np.column_stack([r.uniform(*b, m) for b in df.Region.EXTRA])])     # stage 3 has the rest of cpl
        x = x[x[:, 5] > 0.011]
        p = geo.points(torch.as_tensor(x))
        st = geo.z_transition(p).numpy() if physics == "emergent" else [None] * len(x)
        h = p[:, 1].numpy()
        pool = [(physics, x[i], st[i]) for i in range(len(x)) if 20.5 < h[i] < 99.5][:int(1.04 * n) + 8]
        keep = []
        for i, r in df.run(pool, dtype=np.float32, label=f"{physics} {part}"):
            if r is not None:
                keep.append((pool[i][1], r))
            if len(keep) == n:
                break
        if len(keep) < n:
            raise RuntimeError(f"only {len(keep)} of {n} points have a CAMB solution")
        out[f"x_{part}"] = np.array([x for x, _ in keep])
        out[f"y_{part}"] = np.array([r[0] for _, r in keep])
        out[f"H0_{part}"] = np.array([r[1] for _, r in keep])
    np.savez(SIMS / f"stage4_{physics}.npz", **out)
    print(f"wrote {SIMS / f'stage4_{physics}.npz'}", flush=True)


def load(physics, part):
    x, y = [], []
    for f in (["stage3_train.npz"] if physics == "cpl" else []) + [f"stage4_{physics}.npz"]:
        with np.load(SIMS / f) as d:
            x.append(d[f"x_{part}"])
            y.append(d[f"y_{part}"])
    x, y = np.concatenate(x), np.concatenate(y)
    ok = df.Region(physics).early(x[:, 6:8]) < (1.3 if part == "train" else 1.0) * df.Region.EARLY       # see de_forms.Region
    return x[ok], y[ok]


def lens_maps():
    with np.load(SIMS / "stage3_maps.npz") as f:
        return f["desi_metric"], {"desi": tuple(f[f"desi_lens_{k}"] for k in ("t0", "T", "U"))}


def summaries(physics, x):
    """The functions the networks see (Geometry.summary), with H0 from our own geometry."""
    g = df.Geometry(physics).to("cuda")
    x = torch.as_tensor(x, device="cuda")
    return torch.cat([g.summary(g.points(x[i:i + 4096])) for i in range(0, len(x), 4096)]).cpu().numpy()


def train(tag, *args):
    t0 = time.perf_counter()
    leave = args[1] if args and args[0] == "without" else None
    use = [k for k in ("cpl",) + df.NEW if k != leave]
    with np.load(SIMS / "stage3_pilot.npz") as f:                  # the reference spectrum only sets units
        ref = f["ref"].astype(np.float64)
    with np.load(STAGE3 / "region.npz") as d:
        centre, chol = d["centre"], d["chol"]
    xs, ys = zip(*(load(k, "train") for k in use))
    x = np.concatenate(xs)
    s = np.concatenate([summaries(k, v) for k, v in zip(use, xs)])
    metric, lens = lens_maps()
    rng = np.random.default_rng(0)                                 # the basis from 3500 spectra of all forms, the 500 with the most
    first = np.argsort(-s[:, -2])[:500]                            # early dark energy among them; the rest is checked below
    rest = np.setdiff1d(np.arange(len(x)), first)
    pick = np.sort(np.concatenate([first, rng.choice(rest, min(3000, len(rest)), replace=False)]))
    y = np.concatenate(ys)
    tg = df.Targets(x[pick], y[pick].astype(np.float64), ref, metric, lens)
    c = []
    lost = 0.0
    for i in range(0, len(x), 500):
        a, b = x[i:i + 500], y[i:i + 500].astype(np.float64)
        c.append(tg.encode(a, b))
        raw, back = tg.raw(a, b), tg.decode_raw(c[-1])
        lost = max(lost, max(float(np.sqrt(((raw[k] - back[k]) ** 2).sum(1)).max()) for k in raw))
    c = np.concatenate(c)
    mean, vec, scale, left = df.components(s[:, :-2])
    inputs = dict(centre=centre, chol=chol, radius=7.0, mean=mean, vec=vec, scale=scale)
    print(f"{len(x)} training spectra of {', '.join(use)}; numbers per group {tg.sizes}, lost by the basis at most {lost:.1e}; {len(scale)} "
          f"components describe the expansion histories (share left out {left:.1e}); {time.perf_counter() - t0:.0f} s", flush=True)
    z, poly = df.Inputs(inputs)(torch.as_tensor(x, device="cuda"), torch.as_tensor(s, device="cuda"))
    ct = torch.as_tensor(c, device="cuda")
    members = [df.train(z, poly, ct, seed, label=f"without {leave}, " if leave else "") for seed in ((1,) if leave else (1, 2, 3, 4))]
    val = np.array([m["val_chi2"] for m in members])
    for i in np.flatnonzero(val > 5 * np.median(val)):             # a failed training would spoil the mean: train that one again
        print(f"  seed {i + 1} failed ({val[i]:.3g} against a median of {np.median(val):.3g}): again with seed {i + 11}", flush=True)
        members[i] = df.train(z, poly, ct, i + 11)
    val = np.array([m["val_chi2"] for m in members])
    if val.max() > 5 * np.median(val):
        raise RuntimeError(f"a network is still much worse than the others: {val}")
    off = cf.Official("desi", lens=False)
    red = dict(cf.High(off.high).reduce(tg.high_basis()), lens_t0=lens["desi"][0], **cf.low_tables(off))
    torch.save(dict(members=members, inputs=inputs, ref=ref, basis=tg.basis, proj=tg.projections(), red=red, forms=use, n=len(x)),
               df.OUT / f"emulator_{tag}.pt")
    print(f"wrote {df.OUT / f'emulator_{tag}.pt'}; {time.perf_counter() - t0:.0f} s", flush=True)


def reachable(physics, x, h0):
    """Test points a posterior could reach: for cpl as in stage 3, for the others within 3.5 sigma of the region's centre."""
    ok = (h0 > 57) & (h0 < 73)
    if physics == "cpl":                                           # and the mirage line in the corner below wa = -3
        mirage = (x[:, 7] < -3) & (np.abs(x[:, 7] + 3.66 * (1 + x[:, 6])) < 1)
        return ok & (((x[:, 6] > -1.35) & (x[:, 6] < 0.14) & (x[:, 7] < 0.84) & (x[:, 6] + x[:, 7] < -0.5) & (x[:, 7] > -3)) | mirage)
    return ok & (df.Region(physics).radius(x[:, 6:8]) < 0.7)


def test(tag, *only):
    pack = torch.load(df.OUT / f"emulator_{tag}.pt", weights_only=False)
    metric, lens = lens_maps()
    tgt = cf.Targets.__new__(cf.Targets)
    tgt.basis, tgt.L = pack["basis"], np.linalg.cholesky(metric)
    hb, diag, ref, out = tgt.high_basis(), np.sqrt(np.diag(metric)), pack["ref"], {}
    stt, see = cf.sigma_low(ref)
    q = lambda a, p: float(np.quantile(a, p))  # noqa: E731
    for physics in only or ("cpl",) + df.NEW:
        x, y = load(physics, "test")
        y = y.astype(np.float64)
        like = df.Like(pack, physics)
        xx = torch.as_tensor(x, device="cuda")
        p = like.geo.points(xx)
        c = like.coefficients(xx, p)
        tt, ee = (v.cpu().numpy() for v in like.low(c, xx))
        amp = cf.amplitude(x)[:, None]
        d = np.column_stack([np.ones(len(x)), c.cpu().numpy()[:, like.slices["high"]]]) @ hb.T * amp - cf.stack(y)
        u = like.lens_vectors(c)[0].cpu().numpy() - np.einsum("isl,nsl->ni", lens["desi"][1], y)
        ett = np.log(tt / y[:, cf.TT, 2:30]) / stt
        eee = (np.sqrt(ee) - np.sqrt(y[:, cf.EE, 2:30])) / np.exp((x[:, 4:5] - 3.044) / 2) / see
        parts = dict(highl=np.einsum("ni,ni->n", d @ metric, d), lensing=(u ** 2).sum(1), lowTT=(ett ** 2).sum(1), lowEE=(eee ** 2).sum(1))
        parts["total"] = sum(parts.values())
        per = np.maximum((np.abs(d) * diag).max(1), np.maximum(np.abs(ett).max(1), np.abs(eee).max(1)))
        ok = reachable(physics, x, p[:, 1].cpu().numpy())
        out[physics] = dict(n=len(x), reachable=int(ok.sum()), per_multipole_99=q(per, 0.99),
                            **{k: dict(median=q(v, 0.5), q99=q(v, 0.99), reachable_median=q(v[ok], 0.5), reachable_q99=q(v[ok], 0.99),
                                       reachable_max=float(v[ok].max())) for k, v in parts.items()})
        r = out[physics]
        print(f"{physics:9s} {r['reachable']} of {r['n']} test points reachable; error per multipole at 99% of the points {r['per_multipole_99']:.4f}; chi2 "
              f"error, reachable points: median {r['total']['reachable_median']:.1e}, 99% {r['total']['reachable_q99']:.1e} (high l "
              f"{r['highl']['reachable_q99']:.1e}, lensing {r['lensing']['reachable_q99']:.1e}, low l TT {r['lowTT']['reachable_q99']:.1e}, EE "
              f"{r['lowEE']['reachable_q99']:.1e}); all points 99% {r['total']['q99']:.1e}", flush=True)
    (df.OUT / f"emulator_{tag}_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
