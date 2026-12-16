"""Stage 2c: the evidence network's input basis and its training and validation simulations for one row.

Usage: python -I scripts/51_evidence_sims.py <data,comma>
Writes data/sims/evidence_<data>.npz: the basis (SignalBasis arrays), projected noise-free predictions of 2 000 000
w0waCDM and 500 000 LCDM prior draws at h r_d = H_REF on the rows without the CMB prior (noise and h r_d are drawn
fresh in training), and validation data sets in network input units with their own draws and the simulator's own noise:
1 000 000 from each model for DESI alone, where the settings were chosen on them, 200 000 for the other rows, which only
follow the training with them. Sizes were fixed before the first run.
The CMB-prior row makes its training data during the training: its file holds the basis, the standardisation of both forms
of the input (evidence_cmb.Inputs) and 200 000 validation data sets per model, as whitened numbers.
"""
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                      # worker processes are the parallelism
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik import wilks as wk  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

N_TRAIN, SEED = {"w0wa": 2_000_000, "lcdm": 500_000}, 2025
if ev.SMOKE:
    N_TRAIN = {"w0wa": 20_000, "lcdm": 10_000}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmb_row(data, sim, path, n_basis=20_000, n_val=200_000):
    import torch
    t0, gen = time.time(), torch.Generator("cuda").manual_seed(SEED)
    if ev.SMOKE:
        n_basis, n_val = 5_000, 10_000
    full, fast = wk.Theory(sim).to("cuda"), ec.fast_theory(sim)
    basis = ev.SignalBasis(sim, np.concatenate([full(ec.draw_prior(n_basis, m, "cuda", torch.float64, gen)).cpu().numpy() for m in ("w0wa", "lcdm")]))
    log(f"kept directions {basis.kept} of { {k: p.n for k, p in sim.parts.items()} }; left out at 99.9%: {basis.left_out['bao']:.4f} noise units")
    out = {"V": basis.V}
    for form in ("linear", "relative"):
        v = ec.Inputs(fast, form, basis.V).standardise(*(ec.simulate(n_val, m, fast, gen) for m in ("w0wa", "lcdm"))).arrays()
        out[f"c_{form}"], out[f"scale_{form}"] = v["c"], v["scale"]
        log(f"{form} input, scales {np.round(v['scale'], 2).tolist()} noise units")
    for m in ("w0wa", "lcdm"):
        out[f"val_{m}"] = ec.simulate(n_val, m, fast, gen).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".part.npz"), **out)
    path.with_suffix(".json").write_text(json.dumps({"data": data, "seed": SEED, "kept": basis.kept, "left_out_99.9%": basis.left_out,
                                                     "n_val_per_model": n_val, "seconds": time.time() - t0}, indent=1))
    path.with_suffix(".part.npz").replace(path)
    log(f"saved {path.name}, {path.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} s")


def main():
    data = sys.argv[1].split(",")
    t0 = time.time()
    path = ev.SIMS / f"evidence_{'_'.join(data)}.npz"
    if "cmbprior" in data:
        return cmb_row(data, Simulator(data, "w0wa"), path)
    sims = {m: Simulator(data, m) for m in ("w0wa", "lcdm")}
    pilot = data == ["bao"]
    n_basis, n_val, chunk = (50_000, 1_000_000, 10_000) if pilot else (20_000, 200_000, 5_000)
    if ev.SMOKE:
        n_basis, n_val = 5_000, 10_000
    seeds = iter(np.random.SeedSequence(SEED).spawn(100_000))

    def tasks(model, kind, n):
        return [(model, kind, min(chunk, n - i), next(seeds)) for i in range(0, n, chunk)]

    white = ev.Whitener(sims["w0wa"])

    def raw(task):                                                     # whitened predictions for the basis
        model, _, n, seed = task
        return white(sims[model].predict(sims[model].sample_prior(np.random.default_rng(seed), n)))

    basis = ev.SignalBasis(sims["w0wa"], np.concatenate(ev.parallel(raw, tasks("w0wa", "basis", n_basis) + tasks("lcdm", "basis", n_basis))))
    log(f"kept directions {basis.kept} of { {k: p.n for k, p in sims['w0wa'].parts.items()} }; left out at 99.9%: "
        f"{ {k: round(v, 4) for k, v in basis.left_out.items()} } noise units; scales {np.round(basis.scale, 2).tolist()}")
    project = ev.Projector(sims["w0wa"], basis.V)

    def make(task):
        model, kind, n, seed = task
        sim, rng = sims[model], np.random.default_rng(seed)
        theta = sim.sample_prior(rng, n)
        if kind == "train":
            theta[:, sim.params.index("hrdrag")] = ev.H_REF
            return project(sim.predict(theta)).astype(np.float32)
        return ((project(sim.simulate(theta, rng)) - basis.c) / basis.scale).astype(np.float32)

    out = basis.arrays()
    for model in ("w0wa", "lcdm"):
        for kind, n in (("train", N_TRAIN[model]), ("val", n_val)):
            out[f"{kind}_{model}"] = np.concatenate(ev.parallel(make, tasks(model, kind, n)))
            log(f"{model} {kind}: {out[f'{kind}_{model}'].shape}, {time.time() - t0:.0f} s")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **out)
    path.with_suffix(".json").write_text(json.dumps(
        {"data": data, "seed": SEED, "kept": basis.kept, "left_out_99.9%": basis.left_out,
         "signal_std": {k: v[:20] for k, v in basis.std_all.items()}, "n_train": N_TRAIN, "n_val_per_model": n_val,
         "seconds": time.time() - t0}, indent=1))
    tmp.replace(path)                         # the training waits for this name, so it appears only when complete
    log(f"saved {path.name}, {path.stat().st_size / 1e6:.0f} MB, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
