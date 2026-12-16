"""Stage 1: maximum a posteriori point with iminuit, started from the best sample of each MCMC chain
(as DESI did), for one model and data combination.

Usage: python -I scripts/11_bestfit.py <lcdm|w0wa> <data,comma>
Writes results/stage1/<model>/<data>/bestfit.json: best point, its chi2 per likelihood, and all starts.
With flat priors the MAP is the maximum-likelihood point inside the prior box, so chi2 here is DESI's
chi2_MAP (Table VI uses differences of it between models).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from cobaya.model import get_model  # noqa: E402
from iminuit import Minuit  # noqa: E402

import paths  # noqa: E402
from desi_setup import make_info  # noqa: E402

BAD = 1e30  # value of -2 log posterior where CAMB rejects the point (w0 + wa >= 0)


def read_chain(path):
    with open(path) as f:
        cols = f.readline().lstrip("#").split()
    return cols, np.loadtxt(path)


def main():
    model_name, data = sys.argv[1], sys.argv[2].split(",")
    model = get_model(make_info(model_name, data))
    names = list(model.parameterization.sampled_params())
    bounds = np.array(model.prior.bounds())
    folder = paths.RESULTS / "stage1" / model_name / "_".join(data)

    def m2logpost(x):
        lp = model.logposterior(dict(zip(names, x)), as_dict=True)["logpost"]
        return -2.0 * lp if np.isfinite(lp) else BAD

    starts = []
    for f in sorted(folder.glob("run*/chain.1.txt")):
        cols, arr = read_chain(f)
        i = int(np.argmin(arr[:, cols.index("minuslogpost")]))
        starts.append([float(arr[i, cols.index(p)]) for p in names])

    runs = []
    for s in starts:
        m = Minuit(m2logpost, np.array(s), name=names)
        m.limits = [tuple(b) for b in bounds]
        m.errordef = Minuit.LEAST_SQUARES
        m.strategy = 2
        m.migrad(ncall=20000)
        x = dict(zip(names, map(float, m.values)))
        res = model.logposterior(x, as_dict=True)
        terms = {k: -2.0 * v for k, v in res["loglikes"].items()}
        runs.append({"start": dict(zip(names, s)), "best": x, "m2logpost": float(m.fval),
                     "chi2": float(sum(terms.values())), "chi2_terms": terms, "valid": bool(m.valid)})
    best = min(runs, key=lambda r: r["m2logpost"])
    out = {"model": model_name, "data": data, "best": best, "all_runs": runs,
           "spread_chi2": float(max(r["chi2"] for r in runs) - min(r["chi2"] for r in runs))}
    (folder / "bestfit.json").write_text(json.dumps(out, indent=1))
    print(f"{model_name} {'+'.join(data)}: chi2_MAP = {best['chi2']:.4f} at "
          + ", ".join(f"{k}={v:.5g}" for k, v in best["best"].items())
          + f"  (spread over {len(runs)} starts: {out['spread_chi2']:.4f})")


if __name__ == "__main__":
    main()
