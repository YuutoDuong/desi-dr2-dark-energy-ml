"""Stage 3 sizing: how long does one nested-sampling run over all 17 parameters take? No Planck, ACT or DESI data.

A stand-in with the right shape and cost: 6 CMB parameters and w0, wa with Gaussian errors as wide as published, three
foreground amplitudes with their slopes (curved degeneracies, DESI's priors), three calibrations with their Gaussian priors;
the GPU does the work a real call would need (a network with 4 x 512 units, then a 260 x 260 quadratic form in double
precision). Nested sampling runs inside the region of the emulator (scripts/72); the rest of the prior is a known factor.

Writes results/stage3/sampler_timing.json. Run:
  python -I scripts/73_stage3_sampler_timing.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import paths  # noqa: E402

SIG = np.array([0.00014, 0.0009, 0.00028, 0.0037, 0.014, 0.0070])           # ombh2, omch2, theta, ns, logA, tau
NET = torch.nn.Sequential(torch.nn.Linear(8, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(),
                          torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(),
                          torch.nn.Linear(512, 60)).cuda()
A = torch.randn(260, 260, dtype=torch.float64, device="cuda")
A = A @ A.T


def gpu_work(x):
    """What a real call costs: emulator and quadratic form. The result is thrown away."""
    with torch.no_grad():
        t = torch.tensor(x[:, :8], dtype=torch.float32, device="cuda")
        c = NET(t).double()
        v = torch.cat([c, c, c, c, c[:, :20]], 1)
        return ((v @ A) * v).sum(1).cpu().numpy()


CALLS = [0]


def loglike(x, dark):
    """x: 6 CMB parameters in units of their error, (w0, wa), 3 amplitudes, 3 slopes, 3 calibrations."""
    x = np.atleast_2d(x)
    CALLS[0] += len(x)
    gpu_work(np.column_stack([x[:, :6], x[:, 6:8] if dark else np.tile([-1.0, 0.0], (len(x), 1))]))
    ll = -0.5 * (x[:, :6] ** 2).sum(1)
    rest = x[:, 6:]
    if dark:
        u, v = (x[:, 6] + 0.42) / 0.21, (x[:, 7] + 1.75) / 0.60
        rho = -0.98
        ll -= 0.5 * (u ** 2 - 2 * rho * u * v + v ** 2) / (1 - rho ** 2)
        ll[x[:, 6] + x[:, 7] >= 0] = -1e300
        rest = x[:, 8:]
    amp, slope = rest[:, :3], rest[:, 3:6]
    ll -= 0.5 * (((amp * 1.2 ** slope - 14) / 2.5) ** 2 + ((slope - 1.2) / 0.5) ** 2).sum(1)
    return ll


def run(dark, seed, n_live):
    from nautilus import Prior, Sampler
    from scipy.stats import norm
    prior = Prior()
    for i in range(6):
        prior.add_parameter(f"c{i}", dist=(-6, 6))
    if dark:
        prior.add_parameter("w", dist=(-1.6, 0.3))
        prior.add_parameter("wa", dist=(-3.0, 1.3))
    for i in range(3):
        prior.add_parameter(f"amp{i}", dist=(0, 50))
    for i in range(3):
        prior.add_parameter(f"n{i}", dist=(0, 5))
    for n, s in (("calTE", 0.01), ("calEE", 0.01), ("A_planck", 0.0025)):
        prior.add_parameter(n, dist=norm(1, s))
    CALLS[0], t0 = 0, time.perf_counter()
    s = Sampler(prior, lambda x: loglike(x, dark), n_live=n_live, vectorized=True, pass_dict=False, seed=seed,
                n_batch=1024)
    s.run(verbose=False, n_eff=10_000)
    out = dict(model="w0wa" if dark else "lcdm", seed=seed, n_live=n_live, lnZ=float(s.log_z), n_eff=float(s.n_eff),
               calls=CALLS[0], minutes=(time.perf_counter() - t0) / 60)
    print(json.dumps(out), flush=True)
    return out


def main():
    x = np.random.default_rng(1).standard_normal((20_000, 8))
    gpu_work(x)
    t0 = time.perf_counter()
    for _ in range(5):
        gpu_work(x)
    us = 1e6 * (time.perf_counter() - t0) / 5 / len(x)
    print(f"one likelihood call in a batch of 20,000: {us:.2f} microseconds", flush=True)
    out = dict(call_us=us, runs=[run(True, 1, 2000), run(True, 2, 2000), run(False, 1, 2000)])
    f = paths.RESULTS / "stage3" / "sampler_timing.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("wrote", f)


if __name__ == "__main__":
    main()
