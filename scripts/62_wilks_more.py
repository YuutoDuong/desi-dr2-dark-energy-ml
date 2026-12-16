"""Stage 2d: more universes for a row whose planned 100 000 leave the verdict open, because the 95% interval of the simulated
significance crosses the limit of 0.1 sigma. A labelled addition: the verdict of 60_wilks_run.py stays as it is.

Usage: python -I scripts/62_wilks_more.py <data,comma> <number of universes>
Same truth, fitter and networks as 60_wilks_run.py, new random numbers. Writes results/stage2/wilks/<data>/more.json.
"""
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
run = importlib.import_module("60_wilks_run")               # also limits the workers to one thread each
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402
from desi_lik import evidence as ev  # noqa: E402
from desi_lik import wilks as wk  # noqa: E402
from desi_lik.simulator import LN_CUT, Simulator  # noqa: E402

BLOCK = 100_000


def main():
    data, n = sys.argv[1].split(","), int(sys.argv[2])
    tag, t0 = "_".join(data), time.time()
    out = run.OUT / tag
    first = json.loads((out / "result.json").read_text())
    sims = {m: Simulator(data, m) for m in run.MODELS}
    theory = wk.Theory(sims["w0wa"])
    best = json.loads((paths.RESULTS / "stage1" / "lcdm" / tag / "bestfit.json").read_text())["best"]["best"]
    p0 = theory.point(best)
    saved = [torch.load(paths.RESULTS / "stage2" / "evidence" / tag / "nets" / f"{run.SETTING}_s{s}.pt", weights_only=False, map_location="cpu") for s in run.SEEDS]
    basis = saved[0]["basis"]
    project = ev.Projector(sims["lcdm"], basis["V"])
    mean = sims["lcdm"].predict(theory.theta(p0[:theory.shared], sims["lcdm"].params))

    def simulate(seed):
        x = {part: mean[part] + e for part, e in sims["lcdm"].noise(np.random.default_rng(seed), run.CHUNK).items()}
        return theory.reduce(x)[0], project(x)

    made = ev.parallel(simulate, np.random.SeedSequence([run.SEED + 1] + [ord(c) for c in tag]).spawn(n // run.CHUNK))
    y, proj = (np.concatenate([m[i] for m in made]) for i in (0, 1))
    run.log(f"{tag}: {len(y)} new universes, {time.time() - t0:.0f} s")

    theory.to("cuda")
    T = []
    for i in range(0, n, BLOCK):
        chi2 = {m: wk.fit(theory, y[i:i + BLOCK], p0, m)["chi2"] for m in run.MODELS}
        T.append(chi2["lcdm"] - chi2["w0wa"])
        run.log(f"{i + BLOCK} fitted, {(np.concatenate(T) >= first['T_real']).sum()} reach T = {first['T_real']:.3f}, {time.time() - t0:.0f} s")
    T, z = np.concatenate(T), torch.as_tensor((proj - basis["c"]) / basis["scale"], dtype=torch.float32, device="cuda")
    lnb = 0
    for v in saved:
        net = ev.EvidenceNet(basis["V"].shape[1], v["setting"]["width"], v["setting"]["depth"]).to("cuda")
        net.load_state_dict(v["state_dict"])
        lnb = lnb + ev.logits(net.eval(), z).double().cpu().numpy() / len(saved)
    res = {"n": n, "T": run.pvalue(T, first["T_real"]), "lnb": run.pvalue(lnb + LN_CUT, first["lnb"]["real_net"]), "wilks": first["wilks"]}
    res["within"] = abs(res["T"]["sigma"] - first["wilks"]["sigma"]) <= 0.1
    (out / "more.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()))
    for name in ("T", "lnb"):
        v = res[name]
        run.log(f"{name}: p {v['p']:.6f} [{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}], {v['sigma']:.3f} sigma [{v['sigma_ci95'][0]:.3f}, {v['sigma_ci95'][1]:.3f}]; "
                f"Wilks {first['wilks']['sigma']:.3f}")
    run.log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
