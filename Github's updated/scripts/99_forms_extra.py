"""Stage 4: three follow-up checks that the report quotes. They print their results and write nothing; they need the fits and the best
fits (scripts/93 and 94).

  99_forms_extra.py thawing [ROW ..]   best fits of algebraic thawing at fixed w0 and p (networks): is there a better one anywhere?
  99_forms_extra.py emergent           w(z), density and transition redshift of emergent dark energy at its best fit with DES-SN5YR, computed
                                       again with scipy from the published formulas, against what CAMB was given
  99_forms_extra.py slope              best fits of cpl at fixed small wa with DES-SN5YR: how fast does chi2 change when w changes a little?
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import de_forms as df  # noqa: E402
import paths  # noqa: E402
from desi_lik import cmb_full as cf  # noqa: E402

_s = importlib.util.spec_from_file_location("bestfit94", Path(__file__).with_name("94_forms_bestfit.py"))
B = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B)


class Pinned:
    """Best fits of one model and data set over all parameters but a few held ones, with the networks; chi2 relative to LCDM's best fit."""

    def __init__(self, name, row):
        self.form = df.FORMS[name]
        which, sn = B.FIT.data(row)
        file = paths.RESULTS / "stage3" / "bestfit" / f"final_{which}_{sn or 'none'}.json"
        self.lcdm = json.loads(file.read_text(encoding="utf-8"))["models"]["lcdm"]["networks"]["objective"]
        like = df.Like(torch.load(df.OUT / "emulator_forms.pt", weights_only=False), self.form.physics, sn, which)
        self.f, self.lim = B.Objective(like, self.form), B.limits(self.form)
        with np.load(df.OUT / "fits" / f"{name}_{row}_gpu1.npz") as d:
            self.V, w = np.column_stack([d["x"][:, :6], d["q"], d["nu"]]), d["w"]
            post = d["lnL"] - 0.5 * (((d["nu"][:, 6:] - 1) / B.SIG) ** 2).sum(1)
        self.sig = np.sqrt(np.average((self.V - np.average(self.V, 0, w)) ** 2, 0, w))
        self.start = self.V[np.argmax(post)]

    def fit(self, pins, start=None):
        """pins: {column: value}; columns 0 to 5 are the CMB parameters, then come the model's. -> (parameters, delta chi2)."""
        keep = [i for i in range(self.V.shape[1]) if i not in pins]

        def g(U):
            X = np.empty((len(U := np.atleast_2d(U)), self.V.shape[1]))
            X[:, keep] = U
            for i, v in pins.items():
                X[:, i] = np.clip(v, *self.lim[i])
            return self.f.many(X)
        u, val, _, _ = B.S3.newton(g, (self.start if start is None else start)[keep], self.sig[keep], self.lim[keep])
        v = self.start.copy()
        v[keep] = u
        for i, x in pins.items():
            v[i] = x
        return v, val - self.lcdm


def thawing(*rows):
    w0, p = [-1, -0.9, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1], [1, 5, 10, 15, 20, 25, 30]
    for row in rows or ("none", "nolens", "pantheonplus", "union3", "desy5", "dovekie"):
        t0, f = time.perf_counter(), Pinned("thawalg", row)
        print(f"{row}: delta chi2_MAP of algebraic thawing at fixed w0 (columns) and p (rows)\n     " + " ".join(f"{x:8.2f}" for x in w0))
        for y in p:
            v, line = None, []
            for x in w0:                                           # every fit starts from its neighbour's
                v, c = f.fit({6: x, 7: y}, v)
                line.append(c)
            print(f"{y:4d} " + " ".join(f"{c:8.2f}" for c in line), flush=True)
        print(f"     {time.perf_counter() - t0:.0f} s")


def emergent():
    """w(z) as in arXiv 2503.14743, eq. 17; the density as in arXiv 2001.05103: rho / rho_0 = (1 - tanh(D L(z))) / (1 - tanh(D L(0)))."""
    import camb
    from scipy.integrate import quad
    from scipy.optimize import brentq
    d = json.loads((df.OUT / "bestfit" / "emergent_desy5.json").read_text(encoding="utf-8"))
    p, h = d["params"], d["derived"]["H0"] / 100
    D, om = p["Delta"], (p["ombh2"] + p["omch2"] + cf.OMNU) / h ** 2
    ode = 1 - om - 2.4728e-5 * (1 + 3.044 * 7 / 8 * (4 / 11) ** (4 / 3)) / h ** 2
    step = lambda z, zt: np.tanh(D * np.log10((1 + z) / (1 + zt)))  # noqa: E731
    zt = brentq(lambda z: ode / (1 - step(0, z)) - om * (1 + z) ** 3, 0, 5)
    w = lambda z: -1 - D / (3 * np.log(10)) * (1 + step(z, zt))  # noqa: E731
    x = np.array([p[k] for k in cf.NAMES[:6]] + [D, 0.0])
    geo = df.Geometry("emergent")
    lzt = float(geo.z_transition(geo.points(torch.as_tensor(x[None])))[0])
    r = camb.get_background(df.camb_params("emergent", x, lzt))
    print(f"Delta {D:.4f}, H0 {100 * h:.3f}; transition redshift {zt:.5f} with scipy, {10 ** lzt - 1:.5f} in the fit")
    print("    z   w: scipy     CAMB       density: scipy  CAMB     integral of w")
    for z in (0.0, 0.25, 0.5, 1.0, 2.0, 3.0):
        rho, wc = r.get_dark_energy_rho_w(1 / (1 + z))
        print(f"{z:5.2f}  {w(z):9.5f} {float(wc):9.5f}     {(1 - step(z, zt)) / (1 - step(0, zt)):9.5f} {float(rho):9.5f}     "
              f"{np.exp(3 * quad(lambda u: (1 + w(u)) / (1 + u), 0, z)[0]):9.5f}")


def slope():
    f, out = Pinned("cpl", "desy5"), {}
    f.start[6] = -0.97
    for wa in (0.0, -0.02, -0.01, 0.01, 0.02):
        v, out[wa] = f.fit({7: wa}, None if wa == 0 else near)
        near = v if wa == 0 else near
        print(f"wa {wa:+.2f}: best w0 {v[6]:.4f}, delta chi2_MAP {out[wa]:.3f}", flush=True)
    print(f"change of chi2 per 0.01 in wa: {(out[0.01] - out[-0.01]) / 2:.2f}")


if __name__ == "__main__":
    {"thawing": thawing, "emergent": emergent, "slope": slope}[sys.argv[1]](*sys.argv[2:])
