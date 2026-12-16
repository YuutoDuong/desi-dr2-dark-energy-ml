"""Stage 2c follow-up to a calibration miss: is the gap the networks' error or counting noise?

Usage: python -I scripts/58_evidence_calibration_check.py <data,comma> <setting>
1. The calibration simulations of 53_evidence_eval.py are drawn again (same seeds) and every one whose network
   probability lies between 0.1 and 0.9 is scored with the exact grid: a gap that the exact ln B shows as well, on the
   same simulations, is chance.
2. The networks' calibration on the validation simulations (400 000 per supernova row), which were drawn separately and
   never used to choose anything on these rows.
Writes results/stage2/evidence/<data>/calibration_check.json. It does not change the verdict of 53.
"""
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from desi_lik import evidence as ev  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

E = import_module("53_evidence_eval")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    data, setting = sys.argv[1].split(","), sys.argv[2]
    tag, out = "_".join(data), ev.OUT / "_".join(data)
    sims = {m: Simulator(data, m) for m in E.MODELS}
    gd = ev.GridData(sims)
    saved = [torch.load(out / "nets" / f"{setting}_s{s}.pt", weights_only=False, map_location="cpu") for s in E.SEEDS]
    basis = saved[0]["basis"]
    project = ev.Projector(sims["lcdm"], basis["V"])

    def fresh(task):                                           # the draws of 53_evidence_eval.py, in the same order
        m, seed = task
        rng = np.random.default_rng(seed)
        x = sims[m].simulate(sims[m].sample_prior(rng, E.CHUNK), rng)
        return project(x), gd.data(x)

    seeds = iter(np.random.SeedSequence(10_777).spawn(10_000))
    made = ev.parallel(fresh, [(m, next(seeds)) for m in E.MODELS for _ in range(0, E.N_CAL, E.CHUNK)])
    p, d = (np.concatenate([v[i] for v in made]) for i in (0, 1))
    label = np.repeat([0.0, 1.0], E.N_CAL)
    nets = []
    for s in saved:
        n = ev.EvidenceNet(basis["V"].shape[1], s["setting"]["width"], s["setting"]["depth"]).to("cuda")
        n.load_state_dict(s["state_dict"])
        nets.append(n.eval())

    def lnb_net(z):
        return np.mean([ev.logits(n, torch.as_tensor(z, dtype=torch.float32, device="cuda")).double().cpu().numpy() for n in nets], 0)

    b = lnb_net((p - basis["c"]) / basis["scale"])
    stored = json.loads((out / "result.json").read_text())["calibration"]
    again = E.calibration(b, label)
    if again["count"] != stored["count"]:
        raise ValueError("these are not the simulations of the evaluation")
    prob = 1 / (1 + np.exp(-b))
    mid = np.flatnonzero((prob >= 0.1) & (prob < 0.9))
    grid = {m: ev.Grid(sims[m], gd, **E.STEPS[m]) for m in E.MODELS}
    g = {"lcdm": grid["lcdm"].predictions(), "w0wa": grid["w0wa"].predictions(ev.SIMS / f"grid_{tag}_w0wa.npy")}
    grid["w0wa"], g["w0wa"] = grid["w0wa"].thinned(g["w0wa"])
    z = {m: grid[m].lnz(g[m], d[mid])[:, 0] for m in E.MODELS}
    exact = 1 / (1 + np.exp(-(z["w0wa"] - z["lcdm"])))
    rows = []
    log(f"{tag}: {len(mid)} of {len(b)} calibration simulations with probability 0.1-0.9 scored exactly")
    for k in range(1, 9):
        i = np.flatnonzero((prob[mid] >= k / 10) & (prob[mid] < (k + 1) / 10))
        frac, pn, pe = label[mid][i].mean(), prob[mid][i].mean(), exact[i].mean()
        err = float(np.sqrt(np.mean(exact[i] * (1 - exact[i])) / len(i)))
        rows.append({"bin": k, "n": len(i), "fraction": frac, "network": pn, "exact": pe, "counting_error": err})
        log(f"  bin {k / 10:.1f}-{(k + 1) / 10:.1f}: {len(i):5d} sets, fraction {frac:.4f} +- {err:.4f}, network {pn:.4f} (gap {frac - pn:+.4f}), "
            f"exact {pe:.4f} (gap {frac - pe:+.4f})")
    f = np.load(ev.SIMS / f"evidence_{tag}.npz")
    zv = np.vstack([f["val_lcdm"], f["val_w0wa"]])
    val = E.calibration(lnb_net(zv), np.repeat([0.0, 1.0], len(zv) // 2))
    log(f"  {len(zv)} independent simulations: largest gap {val['max_dev']:.4f}; per bin "
        + ", ".join(f"{a - m:+.3f}+-{e:.3f}" for a, m, e in zip(val["fraction"], val["mean_p"], val["error"])))
    (out / "calibration_check.json").write_text(json.dumps(
        {"data": data, "same_simulations": rows, "independent": {"n": len(zv), **val}}, indent=1, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
