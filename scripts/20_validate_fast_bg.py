"""Stage 1b: validate the fast background (desi_lik/fast_theory.py) against CAMB.

Limits over the region the data allow: theta_* within 1e-5, r_d and distances within 1e-4
(relative). Checks:
 1. distances D_A(z) and H(z) at 0.01 < z < 2.5 for random points of DESI's no-CMB set-up (H0, omega_b
    fixed; Omega_m, w0, wa from the prior), whole prior and the region the data allow;
 2. r_d, 100 theta_*, z_d, z_* for random points around DESI's compressed CMB prior;
 3. where each code rejects points (w0 + wa >= 0, omega_c < 0);
 4. chi2 of the full Cobaya models (official likelihoods) with both theories at DESI's 10 best fits;
 5. time per evaluation.
Writes results/stage1b/validation.json. Run with python -I.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camb  # noqa: E402
import numpy as np  # noqa: E402
from cobaya.model import get_model  # noqa: E402

import paths  # noqa: E402
from desi_lik.fast_theory import CAMB_FIXED, Background  # noqa: E402
from desi_setup import FAST_TABLE, H0_FIXED, LIKELIHOODS, OMBH2_FIXED, make_info  # noqa: E402

rng = np.random.default_rng(20261211)
Z = np.concatenate([np.geomspace(0.01, 2.5, 120), [0.295, 0.51, 0.706, 0.934, 1.321, 1.484, 2.33]])


def camb_bg(h0, ombh2, omch2, w, wa, thermo):
    p = camb.set_params(H0=h0, ombh2=ombh2, omch2=omch2, w=w, wa=wa, **CAMB_FIXED)
    return camb.get_background(p, no_thermo=not thermo)


def main():
    out = {}
    bg = Background(table_path=FAST_TABLE)
    t0 = time.time()
    bg._tables()
    out["table_seconds"] = time.time() - t0

    # 1. distances, no-CMB set-up
    n = 600
    omm = rng.uniform(0.01, 0.99, n)
    w0 = rng.uniform(-3, 1, n)
    wa = rng.uniform(-3, 2, n)
    h = H0_FIXED / 100
    omch2 = omm * h ** 2 - 0.06 / 93.14 - OMBH2_FIXED
    rows = []
    reject = {"camb_fail_fast_ok": 0, "camb_ok_fast_fail": 0, "both_fail": 0, "both_ok": 0}
    for i in range(n):
        fast_ok = (w0[i] + wa[i] < 0) and (omch2[i] >= 0)
        try:
            r = camb_bg(H0_FIXED, OMBH2_FIXED, omch2[i], w0[i], wa[i], thermo=False)
            camb_ok = True
        except Exception:  # noqa: BLE001  (CAMBError and friends)
            camb_ok = False
        key = ("both_ok" if fast_ok else "camb_ok_fast_fail") if camb_ok else \
              ("camb_fail_fast_ok" if fast_ok else "both_fail")
        reject[key] += 1
        if not (camb_ok and fast_ok):
            continue
        f = bg.compute(h, OMBH2_FIXED, omch2[i], w0[i], wa[i], z_da=Z, z_h=Z)
        e_da = np.max(np.abs(f["DA"][0] / r.angular_diameter_distance(Z) - 1))
        e_h = np.max(np.abs(f["H"][0] / r.hubble_parameter(Z) - 1))
        rows.append((omm[i], w0[i], wa[i], e_da, e_h))
    rows = np.array(rows)
    allowed = (rows[:, 0] > 0.2) & (rows[:, 0] < 0.5) & (rows[:, 1] + rows[:, 2] < -0.1)
    out["distances"] = {"n_compared": len(rows), "rejections": reject,
                        "max_rel_err_DA_all": float(rows[:, 3].max()), "max_rel_err_H_all": float(rows[:, 4].max()),
                        "max_rel_err_DA_allowed": float(rows[allowed, 3].max()),
                        "max_rel_err_H_allowed": float(rows[allowed, 4].max()), "n_allowed": int(allowed.sum())}

    # 2. early-universe quantities around the compressed CMB prior
    m = 300
    h0 = rng.uniform(55, 80, m)
    omb = rng.uniform(0.0215, 0.0230, m)
    omcb = rng.uniform(0.137, 0.147, m)
    w0 = rng.uniform(-3, 1, m)
    wa = rng.uniform(-3, 2, m)
    keep = w0 + wa < -0.1
    errs = {"rdrag": [], "thetastar": [], "zdrag": [], "zstar": []}
    sums = []
    for i in np.flatnonzero(keep):
        der = camb_bg(h0[i], omb[i], omcb[i] - omb[i], w0[i], wa[i], thermo=True).get_derived_params()
        f = bg.compute(h0[i] / 100, omb[i], omcb[i] - omb[i], w0[i], wa[i], early=True)
        for k in errs:
            errs[k].append(float(f[k][0] / der[k] - 1))
        sums.append(w0[i] + wa[i])
    sums = np.array(sums)
    near = sums > -0.5
    out["early"] = {k: {"max_abs_rel_err": float(np.max(np.abs(v))),
                        "max_abs_rel_err_w0wa_sum_below_-0.5": float(np.max(np.abs(np.array(v)[~near])))}
                    for k, v in errs.items()}
    out["early"]["n"] = int(len(sums))

    # 3/4/5. full Cobaya models with both theories at DESI's best fits
    from importlib import import_module
    smoke = import_module("01_smoke_test")
    comp = []
    timing = {}
    for mname, data, point, _ in smoke.DESI_BEST:
        terms = {}
        for th in ("camb", "fast"):
            mod = get_model(make_info(mname, data, theory=th))
            res = mod.logposterior(point, as_dict=True)
            terms[th] = {k: -2 * v for k, v in res["loglikes"].items()}
            tt = []
            for _ in range(5):
                q = {k: v * (1 + 1e-5 * rng.standard_normal()) for k, v in point.items()}
                s = time.perf_counter()
                mod.logposterior(q)
                tt.append(time.perf_counter() - s)
            timing[f"{th} {mname} {'+'.join(data)}"] = float(np.median(tt))
        for d in data:
            name = LIKELIHOODS[d]
            comp.append({"model": mname, "data": data, "likelihood": d, "camb": terms["camb"][name],
                         "fast": terms["fast"][name], "diff": terms["fast"][name] - terms["camb"][name]})
    out["chi2_fast_minus_camb"] = comp
    out["max_abs_chi2_diff"] = float(max(abs(c["diff"]) for c in comp))
    out["timing_s"] = timing

    th = {"DA": out["distances"]["max_rel_err_DA_allowed"] <= 1e-4,
          "H": out["distances"]["max_rel_err_H_allowed"] <= 1e-4,
          "rdrag": out["early"]["rdrag"]["max_abs_rel_err_w0wa_sum_below_-0.5"] <= 1e-4,
          "thetastar": out["early"]["thetastar"]["max_abs_rel_err_w0wa_sum_below_-0.5"] <= 1e-5}
    out["pass"] = th
    dest = paths.RESULTS / "stage1b" / "validation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("distances", "early", "max_abs_chi2_diff", "pass")}, indent=1))
    print("chi2 (fast - camb):")
    for c in comp:
        print(f"  {c['model']:5s} {'+'.join(c['data']):20s} {c['likelihood']:13s} {c['diff']:+.5f}")
    print("time per evaluation (s):")
    for k, v in timing.items():
        print(f"  {k:40s} {v:.4f}")


if __name__ == "__main__":
    main()
