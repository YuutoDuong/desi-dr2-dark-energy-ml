"""Stage 2b: neural posterior estimation for one stage 1 row, model and input, trained only on simulations.

Usage: python -I scripts/40_npe.py <data,comma> <lcdm|w0wa> <full|score> [seed]
Writes results/stage2/npe/<data>/<model>_<input>/: result.json (real-data posterior against the stage 1
chains, coverage on 1000 simulated data sets, training history) and npe.pt (network weights and settings).
Pass criteria: README.md, Agreement limits. The stage 1 chains are read only to compare.
"""
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402
from desi_lik import npe  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

N_TRAIN, N_VAL, N_REAL, N_COV, N_COV_SAMPLES = 200_000, 20_000, 200_000, 1000, 2000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_memory(when):
    free, total = torch.cuda.mem_get_info()
    return (f"GPU memory {when}: this process peak reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, "
            f"reserved now {torch.cuda.memory_reserved() / 2**20:.0f} MiB; card {(total - free) / 2**20:.0f} of "
            f"{total / 2**20:.0f} MiB in use")


def stage1_chains(sim):
    """Pooled stage 1 chains for this row and model, first 30% of each dropped (as 13_compare_row.py)."""
    folder = paths.RESULTS / "stage1" / sim.model / "_".join(sim.data)
    theta, weight = [], []
    for f in sorted(folder.glob("run*/chain.1.txt")):
        with open(f) as fh:
            names = fh.readline().lstrip("#").split()
        a = np.loadtxt(f)
        a = a[int(0.3 * len(a)):]
        theta.append(a[:, [names.index(p) for p in sim.params]])
        weight.append(a[:, 0])
    return np.vstack(theta), np.concatenate(weight)


def main():
    data, model_name, inp_kind = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    if inp_kind not in ("full", "score"):
        raise ValueError(inp_kind)
    out = paths.RESULTS / "stage2" / "npe" / "_".join(data) / f"{model_name}_{inp_kind}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    t_start = time.time()

    sim = Simulator(data, model_name)
    rep = npe.make_reparam(sim)
    x_obs = sim.flatten(sim.observed())
    log(f"{model_name} {'+'.join(data)} {inp_kind}: params {sim.params}, data vector {x_obs.shape[1]}")

    res = {"data": data, "model": model_name, "input": inp_kind, "seed": seed, "params": sim.params}
    if inp_kind == "score":
        theta_fid, chi2_fid = npe.fit_map(sim, sim.observed(), rng)
        comp = npe.Compressor(sim, theta_fid)
        to_input = comp.torch(dev)
        res["fiducial"] = {"theta": dict(zip(sim.params, theta_fid.tolist())), "chi2": chi2_fid}
        log(f"fiducial (simulator best fit to the real data) {np.round(theta_fid, 5)}, chi2 {chi2_fid:.4f}")
    else:
        to_input = lambda x: x  # noqa: E731

    # training and validation sets: parameters from the simulation prior, noise-free predictions
    theta = sim.sample_prior(rng, N_TRAIN + N_VAL)
    mu = sim.flatten(sim.predict(theta))
    u = rep.forward(theta)[0].float().to(dev)
    mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    noise = npe.GPUNoise(sim, dev)
    u_tr, mu_tr, u_va = u[:N_TRAIN], mu[:N_TRAIN], u[N_TRAIN:]
    x_va = mu[N_TRAIN:] + noise(N_VAL)
    with torch.no_grad():
        ref = to_input(mu_tr[:N_VAL] + noise(N_VAL))
    net = npe.NPE(ref.shape[1], len(sim.params), ref.mean(0), ref.std(0)).to(dev)
    log(f"simulated {N_TRAIN + N_VAL} parameter draws in {time.time() - t_start:.0f} s; "
        f"{sum(p.numel() for p in net.parameters())} network weights")

    hist = npe.train(net, u_tr, mu_tr, u_va, x_va, noise, to_input, log)
    res["training"] = {"epochs": len(hist), "best_val": min(h["val"] for h in hist), "history": hist}
    net.eval()
    torch.save({"state_dict": net.state_dict(), "n_in": ref.shape[1], "params": sim.params,
                "compressor": {"A": comp.A, "b": comp.b} if inp_kind == "score" else None}, out / "npe.pt")
    (out / "training.json").write_text(json.dumps(res, indent=1))
    del u_tr, mu_tr, u_va, x_va, u, mu
    log(gpu_memory("after training"))
    torch.cuda.empty_cache()

    # Evaluation draws millions of samples; one process at a time, so the 4 GB card never overflows into
    # shared memory while other configurations are still training (seen 2026-12-12 in the first parallel run).
    lock = open(out.parent / ".evaluation.lock", "w")
    log("waiting for the evaluation lock")
    fcntl.flock(lock, fcntl.LOCK_EX)
    log("evaluating")

    # real data against the stage 1 chains
    inp_obs = to_input(torch.as_tensor(x_obs, dtype=torch.float32, device=dev))
    th, _ = npe.sample(net, rep, inp_obs, N_REAL)
    th = th[:, 0]
    ch, w = stage1_chains(sim)
    res["real"] = {}
    for j, p in enumerate(sim.params):
        s_npe, s_ex = npe.stats(th[:, j]), npe.stats(ch[:, j], w)
        res["real"][p] = {"npe": s_npe, "exact": s_ex, **npe.compare(s_npe, s_ex)}
        c = res["real"][p]
        log(f"real data {p:7s}: NPE mean {s_npe['mean']:.4f} vs chains {s_ex['mean']:.4f} "
            f"({c['diff_sigma']:+.3f} sigma); 68% width {c['w68_rel']:+.3f}, 95% width {c['w95_rel']:+.3f}"
            f"  {'pass' if c['pass'] else 'MISS'}")

    # calibration on simulated data sets, with the simulator's own (CPU) noise
    rng_cov = np.random.default_rng(10_000 + seed)
    th_true = sim.sample_prior(rng_cov, N_COV)
    x_cov = sim.flatten(sim.simulate(th_true, rng_cov))
    inp_cov = to_input(torch.as_tensor(x_cov, dtype=torch.float32, device=dev))
    cov = npe.coverage(net, rep, inp_cov, th_true, n=N_COV_SAMPLES)
    cov["pass"] = bool(cov["max_dev_joint"] <= 0.05 and max(cov["max_dev_marginal"]) <= 0.05)
    res["coverage"] = cov
    log(f"coverage: largest deviation joint {cov['max_dev_joint']:.3f}, per parameter "
        f"{np.round(cov['max_dev_marginal'], 3).tolist()}  {'pass' if cov['pass'] else 'MISS'}")

    log(gpu_memory("after evaluation"))
    fcntl.flock(lock, fcntl.LOCK_UN)
    res["pass"] = bool(cov["pass"] and all(v["pass"] for v in res["real"].values()))
    res["seconds"] = time.time() - t_start
    (out / "result.json").write_text(json.dumps(res, indent=1))
    log(f"done in {res['seconds'] / 60:.1f} min: {'all pass' if res['pass'] else 'MISSES, see result.json'}")


if __name__ == "__main__":
    main()
