"""Stage 0 smoke test.

Evaluates our pipeline (Cobaya public likelihoods + CAMB + DESI's parameter set-up, desi_setup.py) at
DESI DR2's own published best-fit points and compares every chi2 term with DESI's value.
Pass: every term within 0.01. Also: the DES-Dovekie likelihood runs, what CAMB does when w0 + wa >= 0,
and the time of one evaluation per model.

Run:  python -I scripts/01_smoke_test.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from cobaya.model import get_model  # noqa: E402

import paths  # noqa: E402
from desi_setup import LIKELIHOODS, make_info  # noqa: E402

# DESI DR2 best fits, iminuit/<model>/<data>/bestfit.minimum.txt at
# data.desi.lbl.gov/public/papers/y3/bao-cosmo-params (read 2026-12-11).
DESI_BEST = [
    ("lcdm", ["bao"], {"omm": 0.29717787, "hrdrag": 101.54786}, {"bao": 10.282299}),
    ("lcdm", ["bao", "cmbprior"], {"omm": 0.30053701, "H0": 68.356605, "ombh2": 0.022411229},
     {"bao": 11.464598, "cmbprior": 3.6773555}),
    ("lcdm", ["bao", "pantheonplus"], {"omm": 0.30396152, "hrdrag": 101.01835},
     {"bao": 10.886637, "pantheonplus": 1405.2911}),
    ("lcdm", ["bao", "union3"], {"omm": 0.30345653, "hrdrag": 101.05754},
     {"bao": 10.800981, "union3": 28.048536}),
    ("lcdm", ["bao", "desy5"], {"omm": 0.31003961, "hrdrag": 100.55428},
     {"bao": 12.406634, "desy5": 1646.6177}),
    ("w0wa", ["bao"], {"omm": 0.38639626, "hrdrag": 91.242811, "w": -0.17835397, "wa": -2.716231},
     {"bao": 5.6184534}),
    ("w0wa", ["bao", "cmbprior"], {"omm": 0.35088616, "H0": 63.716753, "ombh2": 0.022249139,
                                   "w": -0.44553933, "wa": -1.6436436},
     {"bao": 7.0792402, "cmbprior": 0.05291573}),
    ("w0wa", ["bao", "pantheonplus"], {"omm": 0.30484014, "hrdrag": 99.710039, "w": -0.89034485,
                                       "wa": -0.21302906},
     {"bao": 8.6950979, "pantheonplus": 1402.5814}),
    ("w0wa", ["bao", "union3"], {"omm": 0.33059629, "hrdrag": 97.35879, "w": -0.69602839,
                                 "wa": -1.0037839},
     {"bao": 7.2911682, "union3": 21.489964}),
    ("w0wa", ["bao", "desy5"], {"omm": 0.32114421, "hrdrag": 98.519747, "w": -0.78241085,
                                "wa": -0.72387981},
     {"bao": 7.9648378, "desy5": 1637.4833}),
]
TOL = 0.01


def chi2_terms(model, point):
    res = model.logposterior(point, as_dict=True)
    return {name: -2.0 * ll for name, ll in res["loglikes"].items()}


def time_one(model, point, n=10):
    rng = np.random.default_rng(1)
    t = []
    for _ in range(n):
        p = {k: v * (1 + 1e-4 * rng.standard_normal()) for k, v in point.items()}
        t0 = time.perf_counter()
        model.logposterior(p)
        t.append(time.perf_counter() - t0)
    return float(np.median(t))


def main():
    out = {"checks": [], "timing_s": {}, "w0wa_sum_test": {}, "dovekie": {}}
    worst = 0.0
    models = {}
    print(f"{'model':5s} {'data':22s} {'likelihood':14s} {'ours':>12s} {'DESI':>12s} {'diff':>9s}")
    for mname, data, point, desi in DESI_BEST:
        key = (mname, tuple(data))
        if key not in models:
            models[key] = get_model(make_info(mname, data))
        ours = chi2_terms(models[key], point)
        for d, ref in desi.items():
            val = ours[LIKELIHOODS[d]]
            diff = val - ref
            worst = max(worst, abs(diff))
            print(f"{mname:5s} {'+'.join(data):22s} {d:14s} {val:12.5f} {ref:12.5f} {diff:9.5f}")
            out["checks"].append({"model": mname, "data": data, "likelihood": d, "ours": val,
                                  "desi": ref, "diff": diff})
        out["timing_s"][f"{mname} {'+'.join(data)}"] = time_one(models[key], point)
    out["worst_abs_diff"] = worst
    out["pass"] = bool(worst < TOL)
    print(f"\nworst |diff| = {worst:.5f}  ->  {'PASS' if out['pass'] else 'FAIL'} (tolerance {TOL})")

    # What CAMB does when w0 + wa >= 0 (DESI's run files have no explicit prior for it)
    m = models[("w0wa", ("bao",))]
    for w, wa in [(-0.5, 0.4), (-0.5, 0.6), (0.5, 0.0), (0.9, 1.0)]:
        res = m.logposterior({"omm": 0.3, "hrdrag": 100.0, "w": w, "wa": wa}, as_dict=True)
        out["w0wa_sum_test"][f"w0={w} wa={wa}"] = res["logpost"]
        print(f"w0={w:5.2f} wa={wa:5.2f} (sum {w + wa:+.2f}): logpost = {res['logpost']}")

    # DES-Dovekie: does it run, and its chi2 at DESI's DESI+DES-SN5YR w0waCDM best fit
    for mname, point in [("lcdm", {"omm": 0.31003961, "hrdrag": 100.55428}),
                         ("w0wa", {"omm": 0.32114421, "hrdrag": 98.519747, "w": -0.78241085,
                                   "wa": -0.72387981})]:
        md = get_model(make_info(mname, ["bao", "dovekie"]))
        terms = chi2_terms(md, point)
        out["dovekie"][mname] = terms
        out["timing_s"][f"{mname} bao+dovekie"] = time_one(md, point)
        print(f"Dovekie {mname}: " + ", ".join(f"{k}={v:.4f}" for k, v in terms.items()))

    print("\nmedian time per evaluation (s):")
    for k, v in out["timing_s"].items():
        print(f"  {k:28s} {v:.4f}")
    dest = paths.RESULTS / "stage0_smoke_test.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
