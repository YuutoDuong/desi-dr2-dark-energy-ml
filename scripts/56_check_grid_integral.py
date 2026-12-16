"""Stage 2c: tests of the grid integrator (desi_lik/evidence.py) that need no nested sampling.

Usage: python -I scripts/56_check_grid_integral.py
1. The analytic integral over h r_d (_ln_truncated) against Gauss-Legendre quadrature, with the likelihood's peak inside
   the prior range, at its edges and far outside: < 1e-6 at the width of the DESI data (sigma / s = 0.004).
2. ln Z of LCDM on the grid against a brute-force sum of the simulator's likelihood over Omega_m and h r_d, for a
   simulated data set in the middle of the prior and for one at the edge of the h r_d prior: < 1e-4.
"""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from desi_lik import evidence as ev  # noqa: E402
from desi_lik.simulator import Simulator  # noqa: E402

S1, S2 = ev.H_REF / ev.H_HI, ev.H_REF / ev.H_LO


def check_integral():
    nodes, weights = np.polynomial.legendre.leggauss(4000)
    worst = {}
    for m in (0.2, 0.5, 0.7, 0.80, 0.825, 0.8333, 0.834, 0.84, 0.9, 1.0, 1.2, 1.245, 1.2499, 1.2501, 1.26, 1.3, 1.6, 3.0):
        for rel in (0.002, 0.004):
            sig = rel * m
            s0 = min(max(m, S1), S2)
            d = abs(s0 - m)
            scale = min(sig, sig ** 2 / d) if d > 0 else sig          # decay length of the integrand from its maximum
            lo, hi = max(S1, s0 - 45 * scale), min(S2, s0 + 45 * scale)
            s = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
            e = -0.5 * ((s - m) ** 2 - (s0 - m) ** 2) / sig ** 2
            exact = (np.log((weights * np.exp(e) / s ** 2).sum() * 0.5 * (hi - lo) / np.sqrt(2 * np.pi))
                     - 0.5 * (s0 - m) ** 2 / sig ** 2)
            got = float(ev._ln_truncated(*(torch.tensor([v], dtype=torch.float64) for v in (m, sig)), S1, S2))
            worst[rel] = max(worst.get(rel, 0.0), abs(got - exact))
    for rel, w in worst.items():
        print(f"h r_d integral, sigma/s = {rel}: largest error {w:.1e}")
    return max(worst.values()) < 1e-6


def check_lcdm():
    sims = {m: Simulator(["bao"], m) for m in ("w0wa", "lcdm")}
    sim, gd = sims["lcdm"], ev.GridData(sims)
    grid, icov = ev.Grid(sim, gd, d_omm=1e-4), sim.parts["bao"].icov
    g = grid.predictions()
    om, hr = np.linspace(0.1, 0.6, 1001), np.linspace(80, 120, 6401)
    pred = sim.predict(np.column_stack([om, np.full(len(om), ev.H_REF)]))["bao"]
    ok = True
    for name, theta in (("middle of the prior", [0.3, 100.0]), ("edge of the h r_d prior", [0.3, 80.4])):
        x = sim.simulate(np.array([theta]), np.random.default_rng(5))["bao"][0]
        r = x - pred[None] * (ev.H_REF / hr)[:, None, None]
        ll = -0.5 * np.einsum("hni,ij,hnj->hn", r, icov, r)
        w = np.outer(ev._trapezoid(len(hr), 1.0), ev._trapezoid(len(om), 1.0)) / ((len(hr) - 1) * (len(om) - 1))
        brute = ll.max() + np.log((w * np.exp(ll - ll.max())).sum())
        got = grid.lnz(g, gd.data({"bao": x}), device="cpu")[0, 0]
        print(f"LCDM ln Z, {name}: grid {got:.6f}, brute force {brute:.6f}")
        ok &= abs(got - brute) < 1e-4
    return ok


if __name__ == "__main__":
    passed = check_integral() & check_lcdm()
    print("all pass" if passed else "MISS")
    sys.exit(0 if passed else 1)
