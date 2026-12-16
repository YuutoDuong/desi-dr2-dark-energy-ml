"""Stage 1: Bayesian evidence ln Z for one model and data combination, by nested sampling.

Usage: python -I scripts/12_evidence.py <lcdm|w0wa> <data,comma> <dynesty|nautilus> <seed> [camb|fast]
Writes results/stage1/<model>/<data>/evidence_<sampler>_<seed>.json.

Prior: DESI's uniform boxes, normalised over the whole box. Where CAMB rejects a point (w0 + wa >= 0)
the likelihood is zero, as in Cobaya and PolyChord runs, so ln Z(w0waCDM) carries the cut's prior
volume (15.5 of the box's 20 units in w0-wa).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from cobaya.model import get_model  # noqa: E402

import paths  # noqa: E402
from desi_setup import make_info  # noqa: E402

FLOOR = -1e300  # finite stand-in for log(0)


def main():
    model_name, data, which, seed = sys.argv[1], sys.argv[2].split(","), sys.argv[3], int(sys.argv[4])
    theory = sys.argv[5] if len(sys.argv) > 5 else "camb"
    model = get_model(make_info(model_name, data, theory=theory))
    names = list(model.parameterization.sampled_params())
    lo, hi = np.array(model.prior.bounds()).T
    ncalls = 0

    def loglike(x):
        nonlocal ncalls
        ncalls += 1
        ll = model.loglike(dict(zip(names, x)), return_derived=False)
        return float(ll) if np.isfinite(ll) else FLOOR

    t0 = time.time()
    if which == "dynesty":
        import dynesty
        sampler = dynesty.NestedSampler(loglike, lambda u: lo + u * (hi - lo), len(names), nlive=1000,
                                        bound="multi", sample="auto", rstate=np.random.default_rng(seed))
        sampler.run_nested(dlogz=0.01, print_progress=False)
        r = sampler.results
        logz, logzerr = float(r.logz[-1]), float(r.logzerr[-1])
    elif which == "nautilus":
        from nautilus import Prior, Sampler
        prior = Prior()
        for n, a, b in zip(names, lo, hi):
            prior.add_parameter(n, dist=(a, b))
        sampler = Sampler(prior, lambda p: loglike([p[n] for n in names]), n_live=2000, seed=seed)
        sampler.run(verbose=False)
        logz, logzerr = float(sampler.log_z), float("nan")  # nautilus gives no error estimate
    else:
        raise ValueError(which)
    out = {"model": model_name, "data": data, "sampler": which, "seed": seed, "theory": theory, "logz": logz,
           "logzerr": logzerr, "ncalls": ncalls, "seconds": time.time() - t0, "params": names,
           "prior_box": {n: [float(a), float(b)] for n, a, b in zip(names, lo, hi)}}
    folder = paths.RESULTS / "stage1" / model_name / "_".join(data)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"evidence_{which}_{seed}.json").write_text(json.dumps(out, indent=1))
    print(f"{model_name} {'+'.join(data)} {which} seed {seed}: ln Z = {logz:.3f} +- {logzerr:.3f} "
          f"({ncalls} calls, {out['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
