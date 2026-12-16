"""Stage 3: how far do the networks move the result? Samples of the networks' posteriors scored again with CAMB itself and the
published likelihood code, and re-weighted with L_CAMB / L_networks. (Limit: w0 and wa within 0.1 sigma.)

  79_stage3_camb_check.py TAG CMB N SN:MODEL [SN:MODEL ...]           CMB: desi | ong | desi.none | ong.none (no lensing)
Writes results/stage3/camb_check/TAG_CMB_SN_MODEL.npz and .json, one after the other; finished ones are skipped.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import paths  # noqa: E402
from desi_lik import camb_pool  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

OUT = paths.RESULTS / "stage3"


def resample(w, n, seed):
    """n equal-weight draws by systematic resampling."""
    u = (np.random.default_rng(seed).random() + np.arange(n)) / n
    return np.searchsorted(np.cumsum(w) / w.sum(), u)


def derived(x, h0):
    om = (x[:, 0] + x[:, 1] + cf.OMNU) / (h0 / 100) ** 2
    return {"w0": x[:, 6], "wa": x[:, 7], "omm": om, "H0": h0, "ombh2": x[:, 0], "omch2": x[:, 1], "ns": x[:, 3], "logA": x[:, 4], "tau": x[:, 5]}


def main(tag, which, n, *rows):
    off, sims = None, {}
    (OUT / "camb_check").mkdir(exist_ok=True)
    for row in rows:
        sn, model = row.split(":")
        name = f"{tag}_{which}_{sn}_{model}"
        target = OUT / "camb_check" / f"{name}.json"
        lock = target.with_suffix(".lock")                         # two queues may work through the same list
        if not target.exists():
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                print(f"{name}: another process is on it, waiting", flush=True)
                while not target.exists():
                    time.sleep(10)
        if target.exists():
            print(f"{name}: done before", flush=True)
            continue
        t0 = time.perf_counter()
        off = off or cf.official(which)
        if sn not in sims:
            sims[sn] = Simulator(["bao"] + ([] if sn == "none" else [sn]), "w0wa").parts
        bao, s = sims[sn]["bao"], sims[sn].get("sn")
        with np.load(OUT / "fits" / f"{name}_gpu1.npz") as d:
            f = {k: d[k] for k in d.files}
        i = resample(f["w"], int(n), 7)
        x, nu = f["x"][i], f["nu"][i]
        z = np.unique(np.concatenate([bao.z, s.zcmb])) if s is not None else np.unique(bao.z)

        def at(zz, v):
            return v[np.searchsorted(z, zz)][None]
        terms = {k: np.full(len(i), -np.inf) for k in ("lowTT", "lowEE", "highl") + (() if off.lens is None else ("lensing",)) + ("bao",)
                 + (("sn",) if s is not None else ())}
        h0 = np.full(len(i), np.nan)
        for k, r in camb_pool.run(x, z_da=z, z_h=bao.z, label=name, report=250):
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
        w = np.exp(dl - dl[ok].max())
        w[~ok] = 0
        q = derived(x, f["H0"][i])
        out = dict(name=name, n=len(i), n_without_camb_solution=int((~ok).sum()), minutes=(time.perf_counter() - t0) / 60,
                   dlnL_mean=float(dl[ok].mean()), dlnL_std=float(dl[ok].std()), dlnL_absmax=float(np.abs(dl[ok]).max()),
                   dlnZ=float(np.log(np.mean(np.where(ok, np.exp(dl - dl[ok].mean()), 0))) + dl[ok].mean()),
                   ess=float(w.sum() ** 2 / (w ** 2).sum()), dterms_std={a: float((terms[a] - emu[a])[ok].std()) for a in terms},
                   dterms_mean={a: float((terms[a] - emu[a])[ok].mean()) for a in terms}, shift_sigma={}, width_ratio={})
        for a, v in q.items():
            if np.std(v) < 1e-9:
                continue
            m0, m1 = v.mean(), (w * v).sum() / w.sum()
            out["shift_sigma"][a] = float((m1 - m0) / v.std())
            out["width_ratio"][a] = float(np.sqrt((w * (v - m1) ** 2).sum() / w.sum()) / v.std())
        np.savez_compressed(OUT / "camb_check" / f"{name}.npz", x=x, nu=nu, H0=h0, H0_networks=f["H0"][i], dlnL=dl,
                            **{f"camb_{a}": v for a, v in terms.items()}, **{f"net_{a}": v for a, v in emu.items()})
        target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
        print(f"{name}: ln L CAMB - networks {out['dlnL_mean']:+.4f} +- {out['dlnL_std']:.4f}, largest {out['dlnL_absmax']:.3f}; ln Z moves by "
              f"{out['dlnZ']:+.4f}; shifts in sigma " + ", ".join(f"{a} {v:+.4f}" for a, v in out["shift_sigma"].items() if a in ("w0", "wa", "omm", "H0"))
              + f"; {out['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
