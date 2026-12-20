"""Stage 4: checks of the new forms (scripts/de_forms.py) before any network is trained.

  density    1 + w against the slope of ln f, by finite differences, for every form
  geometry   H0 from theta_MC, r_d, D_A and H of Geometry against CAMB with the table of w(a), 12 points per form inside its region
  speed      CAMB runs per hour for several splits of the processor (made-up points)
Writes results/stage4/checks_<name>.json. Run: python -I "Github's updated/scripts/91_forms_checks.py" density
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import de_forms as df  # noqa: E402


def save(name, d):
    df.OUT.mkdir(parents=True, exist_ok=True)
    (df.OUT / f"checks_{name}.json").write_text(json.dumps(d, indent=1), encoding="utf-8", newline="\n")


def density():
    x = torch.linspace(-9, -1e-4, 4001, dtype=torch.float64)
    one = lambda v: torch.tensor([[float(v)]], dtype=torch.float64)  # noqa: E731
    out, e = {}, 1e-4
    pts = {k: [(-0.7, -1.0), (-1.1, 0.3), (-0.4, -2.5)] for k in df.PHYSICS}
    pts["thawalg"], pts["emergent"] = [(-0.6, 1.0), (-0.3, 25.0), (-0.9, 0.0)], [(0.3, 0), (-0.8, 0), (5.0, 0)]
    for k, ph in df.PHYSICS.items():
        worst = 0.0
        for q in pts[k]:
            a = (one(q[0]), one(q[1]), one(0.31), one(0.143))
            up, lo = ph.lnf(torch.exp(x + e), x + e, *a), ph.lnf(torch.exp(x - e), x - e, *a)
            got = -(up - lo) / (2 * e) / 3                           # d ln f / d ln a = -3 (1 + w)
            worst = max(worst, float((got - ph.onepw(torch.exp(x), x, *a)).abs().max()))
            at1 = float(ph.lnf(torch.ones(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), *a))
            assert abs(at1) < 1e-12, (k, at1)
        out[k] = worst
        print(f"{k:9s} largest |slope of ln f - (1 + w)|: {worst:.1e}", flush=True)
    save("density", out)


def geometry(n=12):
    z = np.array([0.1, 0.295, 0.51, 0.706, 0.934, 1.321, 1.484, 2.33])
    jobs, mine = [], []
    for k in df.PHYSICS:
        g = df.Geometry(k)
        x = np.column_stack([df.draw_cmb(64, 3)[:n], g.region.draw(np.random.default_rng(4), n)])
        p = g.points(torch.as_tensor(x))
        st = g.z_transition(p).numpy() if k == "emergent" else [None] * n
        lna = torch.as_tensor(-np.log1p(z))
        nu = torch.as_tensor(np.interp(-np.log1p(z), g.sim.bg.lna_full, g.sim.bg.nu_a4_full))
        h = torch.sqrt(g._a4e2(torch.exp(lna), lna, nu, *g._unpack(p))) * 100 / torch.exp(2 * lna)
        dc = g._distances(p)[0]
        jobs += [(k, x[i], st[i]) for i in range(n)]
        mine += [(float(p[i, 1]), h[i].numpy(), dc[i, :g.nb].numpy(), float(g._early(p, dc[:, -1:])[0][i])) for i in range(n)]
        zb = g.sim.parts["bao"].z
    res = {}
    for i, r in df.run(jobs, z_da=zb, z_h=z, report=0):
        k = jobs[i][0]
        d = res.setdefault(k, {"H0": 0.0, "H": 0.0, "D": 0.0, "r_d": 0.0, "n": 0, "no_solution": 0})
        if r is None:
            d["no_solution"] += 1
            continue
        _, h0, rd, da, hub = r
        m = mine[i]
        d["n"] += 1
        for name, a, b in (("H0", m[0], h0), ("H", m[1], hub), ("D", m[2], da * (1 + zb)), ("r_d", m[3], rd)):
            d[name] = max(d[name], float(np.max(np.abs(np.asarray(a) / b - 1))))
    for k, d in res.items():
        print(f"{k:9s} {d['n']} points ({d['no_solution']} without a CAMB solution): largest relative difference from CAMB in H0 {d['H0']:.1e}, "
              f"H(z) {d['H']:.1e}, distances {d['D']:.1e}, r_d {d['r_d']:.1e}", flush=True)
    save("geometry", res)


def speed(n=48):
    x = np.column_stack([df.draw_cmb(64, 5)[:n], np.full(n, -0.7), np.full(n, -0.9)])
    for pr, th in ((3, 4), (6, 2), (6, 4), (9, 2), (12, 1)):
        t0 = time.perf_counter()
        k = sum(1 for _ in df.run([("ba", v, None) for v in x], processes=pr, threads=th, report=0))
        print(f"{pr} processes x {th} threads: {k} runs in {time.perf_counter() - t0:.0f} s (with the start of the processes)", flush=True)


if __name__ == "__main__":
    {"density": density, "geometry": geometry, "speed": speed}[sys.argv[1]]()
