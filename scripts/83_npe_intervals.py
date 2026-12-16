"""For the report: the posterior networks of stage 2b on the real data, summarised as DESI does it, i.e. mean and the shortest 68%
interval from GetDist (the stage 2b tables use equal-tailed intervals). Distance-only rows, w0waCDM, score input.

Writes results/stage2/npe/intervals_getdist.json. Run: python -I scripts/83_npe_intervals.py
"""
import json
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from getdist import MCSamples  # noqa: E402

import paths  # noqa: E402
from desi_lik import npe  # noqa: E402

A2 = import_module("43_npe_ensemble")
RANGES = {"omm": [0.01, 0.99], "hrdrag": [10, 1000], "H0": [20, 100], "ombh2": [0.005, 0.1], "w": [-3, 1], "wa": [-3, 2]}
dev, out = "cuda", {}
for data in ("bao", "bao,cmbprior", "bao,pantheonplus", "bao,union3", "bao,desy5", "bao,dovekie"):
    key = data.replace(",", "_")
    folder = paths.RESULTS / "stage2" / "npe" / key / "w0wa_score_a2"
    sim, rep, comp, to_input = A2.setup(data.split(","), "w0wa", "score", dev)
    members = []
    for f in sorted(folder.glob("member*.pt")):
        saved = torch.load(f, weights_only=False, map_location=dev)
        s = saved["state_dict"]
        net = npe.NPE(saved["n_in"], len(sim.params), s["in_mean"], s["in_std"], embed=A2.SET["embed"], hidden=A2.SET["hidden"],
                      bins=A2.SET["bins"]).to(dev)
        net.load_state_dict(s)
        members.append(net.eval())
    torch.manual_seed(0)
    x = to_input(torch.as_tensor(sim.flatten(sim.observed()), dtype=torch.float32, device=dev))
    th, _ = npe.sample(npe.MixtureNPE(members), rep, x, 200_000)
    th = np.asarray(th[:, 0], dtype=float)
    m = MCSamples(samples=th, names=sim.params, ranges={p: RANGES[p] for p in sim.params}, settings={"ignore_rows": 0}).getMargeStats()
    old = json.loads((folder / "result.json").read_text(encoding="utf-8"))["real"]
    out[key] = {"members": len(members)}
    for j, p in enumerate(sim.params):
        q = m.parWithName(p)
        out[key][p] = dict(mean=float(th[:, j].mean()), lower=float(q.limits[0].lower), upper=float(q.limits[0].upper),
                           upper68=float(np.quantile(th[:, j], 0.68)), mean_in_stage2b=old[p]["npe"]["mean"])
    print(key, {p: (round(v["mean"], 4), round(v["upper"] - v["mean"], 4), round(v["mean"] - v["lower"], 4), round(v["upper68"], 3), round(v["mean"] - v["mean_in_stage2b"], 4))
                for p, v in out[key].items() if p != "members"}, flush=True)
(paths.RESULTS / "stage2" / "npe" / "intervals_getdist.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
