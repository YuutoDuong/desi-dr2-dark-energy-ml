"""Stage 2b, attempt 2: an ensemble of NPE networks for one row, model and input.

Usage:
  python -I scripts/43_npe_ensemble.py train <data,comma> <lcdm|w0wa> <full|score> <member>
  python -I scripts/43_npe_ensemble.py eval  <data,comma> <lcdm|w0wa> <full|score>
train: one member (seed = member number, its own simulations), saved as member<k>.pt and member<k>.json in
results/stage2/npe/<data>/<model>_<input>_a2/. eval: the equal-weight mixture of all members against the stage 1
chains and on the same 1000 calibration data sets as attempt 1; each member's real-data posterior as a
diagnostic. Writes result.json in the same folder.
"""
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402
from desi_lik import npe  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

A1 = import_module("40_npe")      # attempt 1: stage1_chains, gpu_memory, log, the calibration sizes
SET = {"n_train": 1_000_000, "n_val": 50_000, "hidden": 256, "embed": 64, "bins": 16, "batch": 4096, "lr": 1e-3,
       "lr_patience": 3, "patience": 8, "epochs": 100, "members": 4}
log = A1.log
SMOKE = bool(os.environ.get("NPE_SMOKE"))   # tiny sizes, output under tmp/, to test the code path only
if SMOKE:
    SET.update(n_train=20_000, n_val=2_000, epochs=2)
    A1.N_REAL, A1.N_COV, A1.N_COV_SAMPLES = 2_000, 20, 200


def setup(data, model_name, inp_kind, dev):
    sim = Simulator(data, model_name)
    rep = npe.make_reparam(sim)
    comp = None
    if inp_kind == "score":
        theta_fid, chi2_fid = npe.fit_map(sim, sim.observed(), np.random.default_rng(0))
        comp = npe.Compressor(sim, theta_fid)
        log(f"fiducial {np.round(theta_fid, 5)}, chi2 {chi2_fid:.4f}")
    to_input = comp.torch(dev) if comp is not None else (lambda x: x)
    return sim, rep, comp, to_input


def train(data, model_name, inp_kind, member, out, dev):
    rng = np.random.default_rng(member)
    torch.manual_seed(member)
    t0 = time.time()
    sim, rep, comp, to_input = setup(data, model_name, inp_kind, dev)
    n_tr, n_va = SET["n_train"], SET["n_val"]
    theta = sim.sample_prior(rng, n_tr + n_va)
    u = rep.forward(theta)[0].float().to(dev)
    if comp is not None:
        # Summaries are linear in the data, t = A x + b, so compressing noisy vectors is the same distribution as
        # compressing the predictions and adding noise N(0, A C A^T); this stores 4 numbers per draw, not n.
        means = np.concatenate([comp(sim.flatten(sim.predict(theta[i:i + 20_000])))
                                for i in range(0, len(theta), 20_000)])
        mu = torch.as_tensor(means, dtype=torch.float32, device=dev)
        lt = torch.as_tensor(np.linalg.cholesky(comp.A @ npe.noise_covariance(sim) @ comp.A.T).T,
                             dtype=torch.float32, device=dev)
        noise = lambda k: torch.randn(k, lt.shape[0], device=dev) @ lt  # noqa: E731
        to_input = lambda x: x  # noqa: E731
    else:
        mu = torch.as_tensor(sim.flatten(sim.predict(theta)), dtype=torch.float32, device=dev)
        noise = npe.GPUNoise(sim, dev)
    x_va = mu[n_tr:] + noise(n_va)
    with torch.no_grad():
        ref = to_input(mu[:n_va] + noise(n_va))
    net = npe.NPE(ref.shape[1], len(sim.params), ref.mean(0), ref.std(0), embed=SET["embed"], hidden=SET["hidden"],
                  bins=SET["bins"]).to(dev)
    log(f"member {member}: simulated {n_tr + n_va} draws in {time.time() - t0:.0f} s; "
        f"{sum(p.numel() for p in net.parameters())} weights")
    hist = npe.train(net, u[:n_tr], mu[:n_tr], u[n_tr:], x_va, noise, to_input, log, epochs=SET["epochs"],
                     batch=SET["batch"], lr=SET["lr"], patience=SET["patience"], lr_patience=SET["lr_patience"])
    torch.save({"state_dict": net.state_dict(), "n_in": ref.shape[1], "params": sim.params, "settings": SET,
                "compressor": {"A": comp.A, "b": comp.b} if comp is not None else None}, out / f"member{member}.pt")
    (out / f"member{member}.json").write_text(json.dumps(
        {"member": member, "epochs": len(hist), "best_val": min(h["val"] for h in hist), "history": hist,
         "seconds": time.time() - t0}, indent=1))
    log(A1.gpu_memory("after training"))
    log(f"member {member} done in {(time.time() - t0) / 60:.1f} min, {len(hist)} epochs")


def evaluate(data, model_name, inp_kind, out, dev):
    t0 = time.time()
    sim, rep, comp, to_input = setup(data, model_name, inp_kind, dev)
    members, files = [], sorted(out.glob("member*.pt"))
    for f in files:
        saved = torch.load(f, weights_only=False, map_location=dev)
        if comp is not None and not (np.allclose(saved["compressor"]["A"], comp.A, rtol=1e-6, atol=0)
                                     and np.allclose(saved["compressor"]["b"], comp.b, rtol=1e-6, atol=0)):
            raise ValueError(f"{f.name} was trained with a different compressor")
        s = saved["state_dict"]
        net = npe.NPE(saved["n_in"], len(sim.params), s["in_mean"], s["in_std"], embed=SET["embed"],
                      hidden=SET["hidden"], bins=SET["bins"]).to(dev)
        net.load_state_dict(s)
        net.eval()
        members.append(net)
    mix = npe.MixtureNPE(members)
    log(f"{len(members)} members: {[f.name for f in files]}")
    res = {"data": data, "model": model_name, "input": inp_kind, "attempt": 2, "members": len(members),
           "settings": SET, "params": sim.params,
           "training": {"epochs": [json.loads((out / f"member{i + 1}.json").read_text())["epochs"]
                                   for i in range(len(members))]}}
    if comp is not None:
        res["fiducial"] = {"theta": dict(zip(sim.params, comp.theta_fid.tolist())),
                           "chi2": float(sim.chi2(comp.theta_fid, sim.observed())["total"][0])}
    x_obs = torch.as_tensor(sim.flatten(sim.observed()), dtype=torch.float32, device=dev)
    inp_obs = to_input(x_obs)
    ch, w = A1.stage1_chains(sim)
    exact = {p: npe.stats(ch[:, j], w) for j, p in enumerate(sim.params)}

    th, _ = npe.sample(mix, rep, inp_obs, A1.N_REAL)
    res["real"] = {}
    for j, p in enumerate(sim.params):
        s_npe = npe.stats(th[:, 0, j])
        res["real"][p] = {"npe": s_npe, "exact": exact[p], **npe.compare(s_npe, exact[p])}
        c = res["real"][p]
        log(f"ensemble, real data {p:7s}: mean {s_npe['mean']:.4f} vs chains {exact[p]['mean']:.4f} "
            f"({c['diff_sigma']:+.3f} sigma); 68% width {c['w68_rel']:+.3f}, 95% width {c['w95_rel']:+.3f}"
            f"  {'pass' if c['pass'] else 'MISS'}")
    res["members_real"] = []
    for k, net in enumerate(members if len(members) > 1 else []):
        thk, _ = npe.sample(net, rep, inp_obs, A1.N_REAL)
        cmp = {p: npe.compare(npe.stats(thk[:, 0, j]), exact[p]) for j, p in enumerate(sim.params)}
        res["members_real"].append(cmp)
        log(f"member {k + 1} alone: " + ", ".join(f"{p} {c['diff_sigma']:+.2f}s/{c['w68_rel']:+.2f}"
                                                   for p, c in cmp.items()))

    rng_cov = np.random.default_rng(10_000 + 1)       # the same 1000 data sets as attempt 1 (seed 1)
    th_true = sim.sample_prior(rng_cov, A1.N_COV)
    x_cov = torch.as_tensor(sim.flatten(sim.simulate(th_true, rng_cov)), dtype=torch.float32, device=dev)
    cov = npe.coverage(mix, rep, to_input(x_cov), th_true, n=A1.N_COV_SAMPLES)
    cov["pass"] = bool(cov["max_dev_joint"] <= 0.05 and max(cov["max_dev_marginal"]) <= 0.05)
    res["coverage"] = cov
    log(f"ensemble coverage: largest deviation joint {cov['max_dev_joint']:.3f}, per parameter "
        f"{np.round(cov['max_dev_marginal'], 3).tolist()}  {'pass' if cov['pass'] else 'MISS'}")
    log(A1.gpu_memory("after evaluation"))
    res["pass"] = bool(cov["pass"] and all(v["pass"] for v in res["real"].values()))
    res["seconds_eval"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=1))
    log(f"evaluation done in {(time.time() - t0) / 60:.1f} min: {'all pass' if res['pass'] else 'MISSES'}")


def main():
    mode, data, model_name, inp_kind = sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4]
    if inp_kind not in ("full", "score") or mode not in ("train", "eval"):
        raise ValueError(sys.argv[1:])
    out = (paths.TMP / "npe_smoke" if SMOKE else paths.RESULTS / "stage2" / "npe") / "_".join(data) / f"{model_name}_{inp_kind}_a2"
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    if mode == "train":
        train(data, model_name, inp_kind, int(sys.argv[5]), out, dev)
    else:
        evaluate(data, model_name, inp_kind, out, dev)


if __name__ == "__main__":
    main()
