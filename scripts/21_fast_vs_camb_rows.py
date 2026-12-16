"""Stage 1b addendum: cost of one posterior call with one thread, CAMB against the fast background, for
every remaining stage 1 data set, and the largest log-posterior difference between the two at the same
points. Decides which theory code samples each row (run_stage1_rest.sh).

Usage: OMP_NUM_THREADS=1 python -I scripts/21_fast_vs_camb_rows.py
Points: DESI's starting distributions for Omega_m, h*r_d, H0, omega_b; w0 U[-1, -0.4], wa U[-2, 0].
Writes results/stage1b/fast_vs_camb_rows.json.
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

N = 40


def main():
    rng = np.random.default_rng(1)
    out = []
    for data in (["bao", "cmbprior"], ["bao", "pantheonplus"], ["bao", "union3"], ["bao", "desy5"],
                 ["bao", "dovekie"]):
        for model_name in ("lcdm", "w0wa"):
            models = {th: get_model(make_info(model_name, data, theory=th)) for th in ("camb", "fast")}
            names = list(models["camb"].parameterization.sampled_params())
            pts = []
            for _ in range(N + 3):
                p = dict(zip(names, models["camb"].prior.reference(random_state=rng)))
                if "w" in p:
                    p["w"], p["wa"] = rng.uniform(-1.0, -0.4), rng.uniform(-2.0, 0.0)
                pts.append(p)
            res = {}
            for th, m in models.items():
                for p in pts[:3]:  # warm-up
                    m.logpost(p)
                t0 = time.perf_counter()
                lp = [m.logpost(p) for p in pts[3:]]
                res[th] = ((time.perf_counter() - t0) / N * 1e3, np.array(lp))
            d = float(np.nanmax(np.abs(res["camb"][1] - res["fast"][1])))
            out.append({"model": model_name, "data": data, "ms_camb": res["camb"][0], "ms_fast": res["fast"][0],
                        "max_abs_dlogpost": d, "n_points": N})
            print(f"{model_name:5s} {'+'.join(data):18s} camb {res['camb'][0]:6.1f} ms   fast "
                  f"{res['fast'][0]:5.1f} ms   max |dlogpost| {d:.2e}", flush=True)
    (paths.RESULTS / "stage1b" / "fast_vs_camb_rows.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
