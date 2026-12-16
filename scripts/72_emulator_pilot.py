"""Stage 3 sizing: how many CAMB spectra does an emulator need? A pilot without any Planck, ACT or DESI data.

  make N_TRAIN N_TEST   CAMB spectra at DESI's accuracy settings -> data/sims/stage3_pilot.npz (resumes if stopped)
  fit                   error of the emulator against the number of training spectra -> results/stage3/emulator_pilot.json

Region (8 parameters): the six CMB parameters uniform in a ball of 6 sigma around the Planck 2018 values, sigma and
correlations from a Fisher forecast with Planck's published noise (made here, not taken from any chain); w0 and wa
uniform in [-1.6, 0.3] x [-3, 1.3] with w0 + wa < -0.3, and H0 in DESI's range 20-100. Our widest stage 1 posterior
(DESI + CMB prior) reaches w0 from -1.35 to 0.14, wa from -3 (the prior's edge) to 0.84 and w0 + wa up to -0.51.

Errors are measured in two ways: per multipole, in units of Planck's error (the limit in README.md, Agreement limits), and as the
chi-square between the emulated and the true spectra. The square root of the latter is an upper limit, in sigma, on the
shift of any parameter, and is the stricter of the two, because small errors add up over thousands of multipoles.

Run: python -I scripts/72_emulator_pilot.py make 2000 300
"""
import json
import os
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import paths  # noqa: E402

LMAX = 3000
NAMES = ["ombh2", "omch2", "theta", "ns", "logA", "tau", "w", "wa"]
CENTRE = np.array([0.02237, 0.1200, 1.04092, 0.9649, 3.044, 0.0544])       # Planck 2018 TT,TE,EE+lowE+lensing
STEP = np.array([0.0002, 0.002, 0.0005, 0.01, 0.03, 0.01])
RADIUS = 6.0
W0, WA, CUT = (-1.6, 0.3), (-3.0, 1.3), -0.3
SIGMA_TAU = 0.0073                                                          # Planck 2018 low-l EE
FILE = paths.DATA_RAW.parent / "sims" / "stage3_pilot.npz"
OUT = paths.RESULTS / "stage3"


def camb_params(x):
    import camb
    p = dict(zip(NAMES, (float(v) for v in x)))
    return camb.set_params(
        ombh2=p["ombh2"], omch2=p["omch2"], cosmomc_theta=p["theta"] / 100, theta_H0_range=[20, 100], H0=None,
        mnu=0.06, nnu=3.044, num_massive_neutrinos=1, omk=0, tau=p["tau"], As=1e-10 * np.exp(p["logA"]), ns=p["ns"],
        bbn_predictor="PArthENoPE_880.2_standard.dat", dark_energy_model="ppf", w=p["w"], wa=p["wa"],
        halofit_version="mead2016", NonLinear="NonLinear_both", recfast_approx_model="planck",
        lmax=4000, lens_potential_accuracy=4)


def spectra(pars):
    """D_l of TT, EE, BB, TE in muK^2 and [L(L+1)]^2 C_L^phiphi / 2 pi, l = 0..LMAX; shape (5, LMAX + 1)."""
    import camb
    r = camb.get_results(pars)
    return np.vstack([r.get_total_cls(lmax=LMAX, CMB_unit="muK").T, r.get_lens_potential_cls(lmax=LMAX)[:, 0]])


# ---------------------------------------------------------------- noise: Knox formula with Planck's published noise levels
def knox(ref, fsky=0.6):
    """Inverse covariance of (TT, EE, TE) at each multipole, for D_l; shape (LMAX + 1, 3, 3). Multipoles 30-2500 for TT and
    30-2000 for EE and TE, as CamSpec, with the 143 and 217 GHz noise. Below 30 as Planck's low-l likelihoods: TT with cosmic
    variance on 86% of the sky, EE with the noise of the 100 x 143 GHz cross-spectrum (91 muK arcmin) on 50%, no TE."""
    ell = np.arange(LMAX + 1)
    low = ell < 30
    arcmin = np.pi / 180 / 60
    fac = ell * (ell + 1) / 2 / np.pi

    def noise(levels):
        w = sum(np.exp(-ell * (ell + 1) * (b * arcmin) ** 2 / 8 / np.log(2)) / (n * arcmin) ** 2 for n, b in levels)
        return fac / w
    tt = ref[0] + np.where(low, 0, noise([(33.0, 7.3), (46.8, 5.0)]))
    ee = ref[1] + np.where(low, noise([(91.0, 8.4)]), noise([(70.2, 7.3), (105.0, 5.0)]))
    te = ref[3]
    pre = 1 / ((2 * ell + 1) * fsky)
    c = np.empty((LMAX + 1, 3, 3))
    c[:, 0, 0], c[:, 1, 1], c[:, 2, 2] = 2 * tt ** 2, 2 * ee ** 2, te ** 2 + tt * ee
    c[:, 0, 1] = c[:, 1, 0] = 2 * te ** 2
    c[:, 0, 2] = c[:, 2, 0] = 2 * te * tt
    c[:, 1, 2] = c[:, 2, 1] = 2 * te * ee
    c *= pre[:, None, None]
    c[low, 0, 0] *= fsky / 0.86
    c[low, 1, 1] *= fsky / 0.50
    inv = np.zeros_like(c)
    inv[30:2001] = np.linalg.inv(c[30:2001])
    inv[2001:2501, 0, 0] = 1 / c[2001:2501, 0, 0]
    inv[2:30, 0, 0], inv[2:30, 1, 1] = 1 / c[2:30, 0, 0], 1 / c[2:30, 1, 1]
    sig = np.sqrt(np.stack([c[:, 0, 0], c[:, 1, 1], c[:, 2, 2]]))
    return inv, sig


def fisher(ref):
    """Cholesky factor of the Fisher covariance of the six CMB parameters in LambdaCDM."""
    inv, _ = knox(ref)
    d = []
    for i in range(6):
        pair = []
        for s in (1, -1):
            x = np.append(CENTRE, [-1.0, 0.0])
            x[i] += s * STEP[i]
            pair.append(spectra(camb_params(x))[[0, 1, 3]])
        d.append((pair[0] - pair[1]) / 2 / STEP[i])
    d = np.array(d)                                                        # (6, 3, l)
    use = np.arange(LMAX + 1) >= 30
    f = np.einsum("ial,lab,jbl->ij", d[:, :, use], inv[use], d[:, :, use])
    f[5, 5] += 1 / SIGMA_TAU ** 2
    cov = np.linalg.inv(f)
    print("Fisher sigmas", dict(zip(NAMES, np.sqrt(np.diag(cov)).round(6))), flush=True)
    return np.linalg.cholesky(cov)


def candidates(chol, n, seed):
    from scipy.stats import norm, qmc
    u = qmc.Sobol(9, seed=seed).random_base2(int(np.ceil(np.log2(n))))
    z = norm.ppf(np.clip(u[:, :6], 1e-12, 1 - 1e-12))
    z *= (RADIUS * u[:, 6] ** (1 / 6) / np.linalg.norm(z, axis=1))[:, None]
    x = np.column_stack([CENTRE + z @ chol.T, W0[0] + (W0[1] - W0[0]) * u[:, 7], WA[0] + (WA[1] - WA[0]) * u[:, 8]])
    return x[(x[:, 6] + x[:, 7] < CUT) & (x[:, 5] > 0.01)]


def make(n_train, n_test):
    from camb.baseconfig import CAMBError                     # no H0 in the range, or the trial universe collapses
    ref = spectra(camb_params(np.append(CENTRE, [-1.0, 0.0])))
    if FILE.exists():
        with np.load(FILE) as f:
            old = {k: f[k] for k in f.files}
        chol = old["chol"]
    else:
        old, chol = None, fisher(ref)
    out = dict(old) if old is not None else {}
    out.update(chol=chol, ref=ref.astype(np.float32))
    before = float(out.get("seconds", 0))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    t0, new = time.perf_counter(), 0

    def save():
        out["seconds"] = before + time.perf_counter() - t0
        tmp = FILE.with_suffix(".part.npz")
        np.savez(tmp, **out)
        tmp.replace(FILE)
    for part, n, seed in (("train", n_train, 1), ("test", n_test, 2)):
        x, h, y = [list(out.get(f"{k}_{part}", [])) for k in ("x", "H0", "y")]
        skipped = int(out.get(f"skipped_{part}", 0))

        def keep():
            out.update({f"x_{part}": np.array(x), f"H0_{part}": np.array(h), f"y_{part}": np.array(y),
                        f"skipped_{part}": skipped})
            save()
        pool = candidates(chol, 4 * n, seed)
        while len(x) < n:
            p = pool[len(x) + skipped]
            try:
                pars = camb_params(p)
            except CAMBError:
                skipped += 1
                continue
            x.append(p)
            h.append(pars.H0)
            y.append(spectra(pars).astype(np.float32))
            new += 1
            if new % 100 == 0:
                print(f"{part} {len(x)}/{n}  {3600 * new / (time.perf_counter() - t0):.0f} per hour", flush=True)
            if new % 500 == 0:
                keep()
        keep()
    seconds = time.perf_counter() - t0
    print(f"{new} new spectra in {seconds / 60:.1f} min ({3600 * new / max(seconds, 1):.0f} per hour); "
          f"points without a solution for H0: {out['skipped_train']} and {out['skipped_test']}; wrote {FILE}")


# ---------------------------------------------------------------- emulator
def features(x, chol, degree, tau_powers=False):
    """All monomials up to the given degree in the whitened parameters. tau_powers adds the optical depth to the powers 3 to
    7: the EE bump below l = 10 grows by a factor of 5 over the region, which a low degree cannot follow."""
    z = np.column_stack([np.linalg.solve(chol, (x[:, :6] - CENTRE).T).T / RADIUS,
                         (x[:, 6] - np.mean(W0)) / np.ptp(W0) * 2, (x[:, 7] - np.mean(WA)) / np.ptp(WA) * 2])
    cols = [np.ones(len(z))]
    for d in range(1, degree + 1):
        cols += [np.prod(z[:, c], axis=1) for c in map(list, combinations_with_replacement(range(8), d))]
    if tau_powers:
        t = (x[:, 5] - 0.0544) / 0.044
        cols += [t ** k for k in range(3, 8)]
        z = np.column_stack([z, t, t ** 2, t ** 3])
    return z, np.column_stack(cols)


class Scale:
    """Spectra <-> numbers of order one: logarithms of TT, EE, phiphi and TE relative to the reference, each in units
    of the error per multipole, then principal components."""

    def __init__(self, y, ref, sig, k):
        self.ref = ref
        with np.errstate(divide="ignore", invalid="ignore"):
            self.norm = np.sqrt(ref[0] * ref[1])
            err = np.stack([sig[0] / ref[0], sig[1] / ref[1], sig[2] / self.norm, np.full(LMAX + 1, 0.10)])
        self.err = err[:, 2:]
        t = self.forward(y)
        self.mean = t.mean(0)
        self.v = np.linalg.svd(t - self.mean, full_matrices=False)[2][:k]

    def forward(self, y):
        r, n = self.ref[:, 2:], self.norm[2:]
        t = np.stack([np.log(y[:, 0, 2:] / r[0]), np.log(y[:, 1, 2:] / r[1]), (y[:, 3, 2:] - r[3]) / n,
                      np.log(y[:, 4, 2:] / r[4])], axis=1)
        return (t / self.err).reshape(len(y), -1)

    def encode(self, y):
        return (self.forward(y) - self.mean) @ self.v.T

    def decode(self, c):
        t = (c @ self.v + self.mean).reshape(len(c), 4, -1) * self.err
        r, n = self.ref[:, 2:], self.norm[2:]
        out = np.stack([r[0] * np.exp(t[:, 0]), r[1] * np.exp(t[:, 1]), r[3] + n * t[:, 2], r[4] * np.exp(t[:, 3])], axis=1)
        return out                                                         # TT, EE, TE, phiphi from l = 2


def network(z, f, c, z_test, f_test, seed=0, steps=6000):
    """Polynomial of degree 2 plus a small network for what is left; 10% of the training set for early stopping."""
    import torch
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(z))
    va, tr = perm[:max(20, len(z) // 10)], perm[max(20, len(z) // 10):]
    beta = np.linalg.lstsq(f[tr], c[tr], rcond=None)[0]
    res = c - f @ beta
    scale = res[tr].std(0)
    weight = torch.tensor(scale ** 2 / (scale ** 2).mean(), dtype=torch.float32, device="cuda")
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, c.shape[1])).cuda()

    def gpu(a):
        return torch.tensor(a, dtype=torch.float32, device="cuda")
    x, y, xv, yv = gpu(z[tr]), gpu(res[tr] / scale), gpu(z[va]), gpu(res[va] / scale)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, state = np.inf, None
    for i in range(steps):
        b = torch.randint(len(x), (min(256, len(x)),), device="cuda")
        loss = (weight * (net(x[b]) - y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 100 == 99:
            with torch.no_grad():
                v = float((weight * (net(xv) - yv) ** 2).mean())
            if v < best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return f_test @ beta + net(gpu(z_test)).double().cpu().numpy() * scale


def errors(pred, true, inv, sig):
    """Per test point: largest error per multipole in units of the Planck error, chi-square of the CMB spectra, and the
    largest error of the lensing spectrum for L = 40-1000 (ACT + Planck measure its amplitude to about 2%)."""
    d = np.zeros((len(pred), 3, LMAX + 1))
    d[:, :, 2:] = pred[:, :3] - true[:, [0, 1, 3], 2:]
    chi2 = np.einsum("nal,lab,nbl->n", d, inv, d)
    per = np.abs(d) / np.where(sig > 0, sig, np.inf)
    per[:, 0, 2501:] = 0
    per[:, 1:, 2001:] = 0
    per[:, 2, :30] = 0                                                     # no TE below 30
    phi = np.abs(pred[:, 3, 38:999] / true[:, 4, 40:1001] - 1).max(1)
    return per.max((1, 2)), chi2, phi


def summary(e):
    p, c, f = e
    q = lambda a, x: float(np.quantile(a, x))  # noqa: E731
    return dict(per_l_99=q(p, 0.99), share_within_0p1=float((p < 0.1).mean()), chi2_median=q(c, 0.5), chi2_95=q(c, 0.95),
                chi2_99=q(c, 0.99), phi_median=q(f, 0.5), phi_99=q(f, 0.99))


def fit():
    with np.load(FILE) as f:
        d = {k: f[k] for k in f.files}
    ref, chol = d["ref"].astype(np.float64), d["chol"]
    y, yt = d["y_train"].astype(np.float64), d["y_test"].astype(np.float64)
    inv, sig = knox(ref)
    # test points a posterior could reach: w0, wa and H0 within the extremes of our widest stage 1 chain (DESI + CMB prior)
    xt, ht = d["x_test"], d["H0_test"]
    inner = ((xt[:, 6] > -1.35) & (xt[:, 6] < 0.14) & (xt[:, 7] < 0.84) & (xt[:, 6] + xt[:, 7] < -0.5)
             & (ht > 57) & (ht < 73))
    out = dict(n_test=len(yt), n_inner=int(inner.sum()), inner="w0, wa and H0 within the widest stage 1 posterior",
               camb_spectra_per_hour=float(3600 * (len(y) + len(yt)) / d["seconds"]), rows=[])
    sizes = [n for n in (125, 250, 500, 1000, 2000, 4000, 8000) if n <= len(y)]
    for n in sizes:
        sc = Scale(y[:n], ref, sig, min(60, n // 3))
        c = sc.encode(y[:n])
        e = errors(sc.decode(sc.encode(yt)), yt, inv, sig)
        rows = {"principal components only": e}
        for deg in (2, 3, 4):
            z, f = features(d["x_train"][:n], chol, deg)
            zt, ft = features(d["x_test"], chol, deg)
            if f.shape[1] < 0.7 * n:
                rows[f"polynomial of degree {deg}"] = errors(
                    sc.decode(ft @ np.linalg.lstsq(f, c, rcond=None)[0]), yt, inv, sig)
        if n >= 250:
            z, f = features(d["x_train"][:n], chol, 2)
            zt, ft = features(d["x_test"], chol, 2)
            rows["polynomial + network"] = errors(sc.decode(network(z, f, c, zt, ft)), yt, inv, sig)
            z, f = features(d["x_train"][:n], chol, 2, True)
            zt, ft = features(d["x_test"], chol, 2, True)
            t0 = time.perf_counter()
            mean = np.mean([network(z, f, c, zt, ft, seed, 20_000) for seed in range(4)], 0)
            rows["4 networks, powers of tau"] = errors(sc.decode(mean), yt, inv, sig)
            print(f"4 networks: {time.perf_counter() - t0:.0f} s", flush=True)
        for name, e in rows.items():
            s = dict(n=n, method=name, all=summary(e), inner=summary([a[inner] for a in e]))
            out["rows"].append(s)
            print(f"{n:5d} {name:27s} per-l 99% {s['all']['per_l_99']:7.3f}  chi2 median {s['all']['chi2_median']:8.4f} "
                  f"99% {s['all']['chi2_99']:8.3f} | inner: median {s['inner']['chi2_median']:8.4f} "
                  f"99% {s['inner']['chi2_99']:8.3f} | lensing 99% {100 * s['all']['phi_99']:.2f}%", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "emulator_pilot.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))
    if sys.argv[1] == "make":
        make(int(sys.argv[2]), int(sys.argv[3]))
    else:
        fit()
