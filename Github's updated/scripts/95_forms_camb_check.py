"""Stage 4: how far do the networks move the result? Samples of every posterior scored again with CAMB and the published likelihood
code, and re-weighted with L_CAMB / L_networks (as scripts/79).

  95_forms_camb_check.py watch N ROW:FORM [...]     works through the list as the fits (scripts/93) appear; finished ones are skipped
Writes results/stage4/camb_check/FORM_ROW.npz and .json. (Limit: every dark energy parameter within 0.1 sigma, ln B within 0.05.)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import de_forms as df  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402


def resample(w, n, seed):
    """n equal-weight draws by systematic resampling."""
    return np.searchsorted(np.cumsum(w) / w.sum(), (np.random.default_rng(seed).random() + np.arange(n)) / n)


def check(form, row, n, offs, sims):
    t0, name, sn = time.perf_counter(), f"{form}_{row}", None if row in ("none", "nolens") else row
    which = "desi.none" if row == "nolens" else "desi"
    if which not in offs:
        offs[which] = cf.official(which)
    if sn not in sims:
        sims[sn] = Simulator(["bao"] + ([sn] if sn else []), "w0wa").parts
    off, bao, s, f0 = offs[which], sims[sn]["bao"], sims[sn].get("sn"), df.FORMS[form]
    with np.load(df.OUT / "fits" / f"{name}_gpu1.npz") as d:
        f = {k: d[k] for k in d.files}
    i = resample(f["w"], int(n), 7)
    x, nu = f["x"][i], f["nu"][i]
    st = [None] * len(i)
    if f0.physics == "emergent":
        geo = df.Geometry("emergent")
        st = geo.z_transition(geo.points(torch.as_tensor(x))).numpy()
    z = np.unique(np.concatenate([bao.z, s.zcmb])) if s is not None else np.unique(bao.z)

    def at(zz, v):
        return v[np.searchsorted(z, zz)][None]
    terms = {k: np.full(len(i), -np.inf) for k in ("lowTT", "lowEE", "highl") + (() if off.lens is None else ("lensing",)) + ("bao",) + (("sn",) if s is not None else ())}
    h0 = np.full(len(i), np.nan)
    for k, r in df.run([(f0.physics, x[j], st[j]) for j in range(len(i))], z_da=z, z_h=bao.z, report=0):
        if r is None:
            continue
        y, h0[k], rd, da, hub = r
        for a, v in off.loglikes(y, dict(zip(cf.NUISANCE, nu[k]))).items():
            terms[a][k] = v
        terms["bao"][k] = -0.5 * bao.chi2(bao.obs, bao.theory(at(bao.z, da), hub[None], np.array([rd])))[0]
        if s is not None:
            terms["sn"][k] = -0.5 * s.chi2(s.obs, s.theory(at(s.zcmb, da)))[0]
    emu = {a: f[f"term_{a}"][i] for a in terms}
    dl = sum(terms.values()) - sum(emu.values())
    ok = np.isfinite(dl)
    w = np.where(ok, np.exp(dl - dl[ok].max()), 0)
    om = (x[:, 0] + x[:, 1] + cf.OMNU) / (f["H0"][i] / 100) ** 2
    q = dict(zip(f0.params, f["q"][i].T), omm=om, H0=f["H0"][i], ombh2=x[:, 0], omch2=x[:, 1], ns=x[:, 3], logA=x[:, 4], tau=x[:, 5])
    out = dict(name=name, n=len(i), n_without_camb_solution=int((~ok).sum()), minutes=(time.perf_counter() - t0) / 60,
               dlnL_mean=float(dl[ok].mean()), dlnL_std=float(dl[ok].std()), dlnL_absmax=float(np.abs(dl[ok]).max()),
               dlnZ=float(np.log(np.mean(np.where(ok, np.exp(dl - dl[ok].mean()), 0))) + dl[ok].mean()), ess=float(w.sum() ** 2 / (w ** 2).sum()),
               dterms_std={a: float((terms[a] - emu[a])[ok].std()) for a in terms}, shift_sigma={}, width_ratio={})
    for a, v in q.items():
        m0, m1 = v.mean(), (w * v).sum() / w.sum()
        out["shift_sigma"][a] = float((m1 - m0) / v.std())
        out["width_ratio"][a] = float(np.sqrt((w * (v - m1) ** 2).sum() / w.sum()) / v.std())
    np.savez_compressed(df.OUT / "camb_check" / f"{name}.npz", x=x, nu=nu, H0=h0, H0_networks=f["H0"][i], dlnL=dl,
                        **{f"camb_{a}": v for a, v in terms.items()}, **{f"net_{a}": v for a, v in emu.items()})
    (df.OUT / "camb_check" / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"{name}: ln L CAMB - networks {out['dlnL_mean']:+.4f} +- {out['dlnL_std']:.4f}, largest {out['dlnL_absmax']:.3f}; ln Z moves by {out['dlnZ']:+.4f}; "
          f"shifts in sigma " + ", ".join(f"{a} {v:+.4f}" for a, v in out["shift_sigma"].items() if a in f0.params + ["omm", "H0"])
          + f"; without a CAMB solution {out['n_without_camb_solution']}; {out['minutes']:.1f} min", flush=True)


def watch(n, *jobs):
    (df.OUT / "camb_check").mkdir(parents=True, exist_ok=True)
    offs, sims, todo, idle = {}, {}, [j.split(":") for j in jobs], time.perf_counter()
    while todo:
        ready = [j for j in todo if (df.OUT / "fits" / f"{j[1]}_{j[0]}_gpu1.json").exists()]
        if not ready:
            if time.perf_counter() - idle > 5400:
                raise RuntimeError(f"no new fit for 90 minutes; still missing {todo}")
            time.sleep(5)
            continue
        row, form = ready[0]
        todo.remove([row, form])
        if not (df.OUT / "camb_check" / f"{form}_{row}.json").exists():
            check(form, row, n, offs, sims)
        idle = time.perf_counter()


if __name__ == "__main__":
    {"watch": watch}[sys.argv[1]](*sys.argv[2:])
