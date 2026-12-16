"""Stage 2c: train one evidence network.

Usage: python -I scripts/52_evidence_train.py <data,comma> <setting> <seed>
Reads data/sims/evidence_<data>.npz (51_evidence_sims.py) and nothing else: no exact ln B, no real data. Writes
results/stage2/evidence/<data>/nets/<setting>_s<seed>.pt and .json. Seed 0 is for choosing the setting, on the
validation cross-entropy alone; seeds 1-4 are the final networks.
In the CMB-prior row the settings "linear" and "relative" compare the two forms of the input at a fifth of the length (seed
0), and "A" takes the one with the lower validation cross-entropy. The training simulates its own data (evidence_cmb.py); it
uses the covariances of the official likelihoods, not their data.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from desi_lik import evidence as ev  # noqa: E402
from desi_lik import evidence_cmb as ec  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

SETTINGS = {   # at most six; steps x batch = simulations seen
    "A": {"width": 256, "depth": 4, "batch": 8192, "lr": 1e-3, "steps": 40_000},
    "B": {"width": 256, "depth": 4, "batch": 8192, "lr": 3e-3, "steps": 40_000},
    "C": {"width": 128, "depth": 8, "batch": 8192, "lr": 1e-3, "steps": 60_000},
}
SETTINGS.update({form: {**SETTINGS["A"], "steps": 8_000, "form": form} for form in ("linear", "relative")})       # CMB-prior row


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    data, name, seed = sys.argv[1].split(","), sys.argv[2], int(sys.argv[3])
    setting = {**SETTINGS[name], **({"steps": 500} if ev.SMOKE else {})}
    tag = "_".join(data)
    out = ev.OUT / tag / "nets"
    out.mkdir(parents=True, exist_ok=True)
    t0, dev = time.time(), torch.device("cuda")
    f, half = np.load(ev.SIMS / f"evidence_{tag}.npz"), setting["batch"] // 2
    z1, z0 = (torch.as_tensor(f[k], device=dev) for k in ("val_w0wa", "val_lcdm"))
    if "cmbprior" in data:
        if "form" not in setting:
            tried = {form: json.loads((out / f"{form}_s0.json").read_text())["val"] for form in ("linear", "relative")}
            setting["form"] = min(tried, key=tried.get)
            log(f"validation cross-entropy of the two forms of the input: {tried}")
        theory, form = ec.fast_theory(Simulator(data, "w0wa")), setting["form"]
        inputs = ec.Inputs(theory, form, f["V"], f[f"c_{form}"], f[f"scale_{form}"])
        basis, batch, source = inputs.arrays(), ec.fresh_batches(theory, inputs, half), "a new simulation for every example"
        z1, z0 = (torch.cat([inputs(v) for v in z.split(100_000)]) for z in (z1, z0))
    else:
        basis = {k: f[k] for k in ("V", "c", "scale", "is_bao")}
        p1, p0 = (torch.as_tensor(f[k], device=dev) for k in ("train_w0wa", "train_lcdm"))
        batch, source = ev.stored_batches(p1, p0, basis, half), f"{len(p1)} + {len(p0)} draws"
    torch.manual_seed(seed)
    net = ev.EvidenceNet(z1.shape[1], setting["width"], setting["depth"]).to(dev)
    log(f"{tag} setting {name} {setting} seed {seed}: {sum(p.numel() for p in net.parameters())} weights, {source}, ready in {time.time() - t0:.0f} s")
    hist = ev.train(net, batch, (z1, z0), setting, log)
    torch.save({"state_dict": net.state_dict(), "setting": setting, "basis": basis, "seed": seed}, out / f"{name}_s{seed}.pt")
    (out / f"{name}_s{seed}.json").write_text(json.dumps(
        {"data": data, "name": name, "setting": setting, "seed": seed, "val": hist[-1]["val"], "history": hist,
         "seconds": time.time() - t0}, indent=1))
    log(f"setting {name} seed {seed} done: validation {hist[-1]['val']:.6f}, {(time.time() - t0) / 60:.1f} min, "
        f"GPU peak {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
