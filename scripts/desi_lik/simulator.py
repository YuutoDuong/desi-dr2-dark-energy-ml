"""Stage 2a simulator for one stage 1 row and model: data sets drawn as the fast-theory prediction plus
Gaussian noise with the published covariances.

Data vector, part by part, in the order of the official likelihoods (the parts present depend on the row):
- 'bao': DESI DR2's 13 numbers (D_V/r_d, D_M/r_d, D_H/r_d) and their covariance, from bao_data.
- 'sn': supernova distance moduli with the free magnitude offset projected out, y = m - (w.m) 1 with
  w = C^-1 1 / (1^T C^-1 1). Cobaya marginalises the offset analytically, which leaves chi2 = r^T P r with
  P = C^-1 - C^-1 1 (1^T C^-1 1)^-1 1^T C^-1, a matrix with 1 as its null vector; P is Cobaya's own matrix.
  So chi2 at the true point follows chi2 with n - 1 degrees of freedom for this part.
- 'cmb': (theta_*, omega_b, omega_bc) of DESI's compressed CMB prior.
The data and covariances are taken from the official Cobaya likelihood objects (same masks and error terms
as in stage 1), and the theory is the Background object of desi_lik.fast_theory.FastBG inside the same
Cobaya model, on the same ln a grid, so the simulator computes what the stage 1 fast likelihood computes.

Simulation prior (fixed 2026-12-12, before any network is trained): uniform. w0 and wa cover DESI's whole
box with w0 + wa < 0. The parameters both models share are truncated to BOX, and in the CMB-prior rows
omega_cb = omega_b + omega_c also to OMCB, the range of FastBG's z_d / z_* table. Every stage 1 posterior
lies inside (checked by scripts/30_check_simulator.py). A uniform truncation of shared parameters leaves
ln B unchanged wherever the likelihood vanishes outside it. The w0 + wa < 0 cut is renormalised here, while
stage 1 normalised the prior over the whole box: add LN_CUT = ln(15.5/20) to a ln B learned from these
simulations before comparing it with stage 1.
"""
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

import paths
from desi_setup import H0_FIXED, LIKELIHOODS, OMBH2_FIXED, make_info
from desi_lik.fast_theory import C_KMS, MNU

BOX = {"omm": (0.10, 0.60), "hrdrag": (80.0, 120.0), "H0": (50.0, 85.0), "ombh2": (0.0205, 0.0240),
       "w": (-3.0, 1.0), "wa": (-3.0, 2.0)}
OMCB = (0.125, 0.160)
LN_CUT = float(np.log(15.5 / 20.0))
OMNU = MNU / 93.14            # desi_setup: omch2 = omm h^2 - mnu/93.14 - ombh2
FAST = "desi_lik.fast_theory.FastBG"
DOVEKIE_INV = paths.SN_DATA / "DES-Dovekie" / "covtot_inv_000.npz"


def _quad(r, a):
    """r^T a r over the last axis."""
    return np.einsum("...i,...i->...", r @ a, r)


class BAOPart:
    def __init__(self, lik):
        self.lik = lik
        self.z = lik.data["z"].to_numpy(dtype=float)
        self.kind = lik.data["observable"].to_numpy(dtype=str)
        if not set(self.kind) <= {"DV_over_rs", "DM_over_rs", "DH_over_rs"} or lik.rs_rescale != 1:
            raise ValueError("unexpected BAO data layout")
        self.raw = lik.data["value"].to_numpy(dtype=float).copy()
        self.obs = self.raw.copy()
        self.icov = np.array(lik.invcov, dtype=float)
        self.F = cholesky(np.array(lik.cov, dtype=float), lower=True)    # F F^T = C
        self.n = self.dof = len(self.z)

    def theory(self, da, hub, rd):
        """Cobaya's BAO theory_fun: da, hub (K, n) at self.z; rd (K,)."""
        dm = (1.0 + self.z) * da
        dh = C_KMS / hub
        dv = np.cbrt(dm ** 2 * dh * self.z)
        d = np.where(self.kind == "DM_over_rs", dm, np.where(self.kind == "DH_over_rs", dh, dv))
        return d / rd[:, None]

    def noise(self, rng, k):
        return rng.standard_normal((k, self.n)) @ self.F.T

    def chi2(self, x, mu):
        return _quad(x - mu, self.icov)

    @staticmethod
    def inject(lik, x):
        lik.data["value"] = np.array(x, dtype=float)


class SNPart:
    def __init__(self, lik):
        self.lik = lik
        self.zcmb = np.array(lik.zcmb, dtype=float)
        self.zhel = np.array(lik.zhel, dtype=float)
        n = self.n = len(self.zcmb)
        if "mag" in lik.covs:   # Pantheon+, Union3, DES-SN5YR: Cobaya inverts C = cov + diag(pre_vars)
            self.F = cholesky(lik.covs["mag"] + np.diag(np.broadcast_to(lik.pre_vars, (n,))), lower=True)
            cinv1 = cho_solve((self.F, True), np.ones(n))
        else:                   # DES-Dovekie: Cobaya reads C^-1 = U U^T itself, so F = U^-T
            winv = lik._read_inv_covmat(str(DOVEKIE_INV))
            if winv.shape != (n, n):
                raise ValueError("DES-Dovekie inverse covariance does not match the data")
            u = cholesky(winv, lower=True)
            self.F = solve_triangular(u, np.eye(n), lower=True, trans="T")
            cinv1 = winv.sum(axis=1)
        self.w = cinv1 / cinv1.sum()
        self.P = np.array(lik.invcov, dtype=float)
        self.dof = n - 1
        self.raw = np.array(lik.mag, dtype=float).copy()
        self.obs = self.project(self.raw)

    def project(self, m):
        return m - (m @ self.w)[..., None]

    def theory(self, da):
        """Projected distance moduli, as Cobaya's SN.logp: 5 log10((1 + z_hel)(1 + z_cmb) D_A(z_cmb))."""
        return self.project(5.0 * np.log10((1.0 + self.zhel) * (1.0 + self.zcmb) * da))

    def noise(self, rng, k):
        return self.project(rng.standard_normal((k, self.n)) @ self.F.T)

    def chi2(self, x, mu):
        return _quad(x - mu, self.P)

    @staticmethod
    def inject(lik, x):
        lik.mag = np.array(x, dtype=float)


class CMBPart:
    def __init__(self, lik):
        self.lik = lik
        self.raw = np.array(lik.mean, dtype=float).copy()
        self.obs = self.raw.copy()
        self.icov = np.array(lik.invcov, dtype=float)
        self.F = cholesky(np.array(lik.covs, dtype=float), lower=True)
        self.n = self.dof = 3

    def theory(self, thetastar, omb, omc):
        return np.stack([thetastar / 100.0, omb, omb + omc], axis=-1)

    def noise(self, rng, k):
        return rng.standard_normal((k, self.n)) @ self.F.T

    def chi2(self, x, mu):
        return _quad(x - mu, self.icov)

    @staticmethod
    def inject(lik, x):
        lik.mean = np.array(x, dtype=float)


class Simulator:
    """One stage 1 row and model, e.g. Simulator(["bao", "desy5"], "w0wa"). Parameters (theta, shape (K, d))
    are in the order of self.params, Cobaya's sampled parameters for the same row and model."""

    def __init__(self, data, model):
        from cobaya.model import get_model
        self.data, self.model = list(data), model
        self.cobaya = get_model(make_info(model, self.data, theory="fast"))
        self.params = list(self.cobaya.parameterization.sampled_params())
        self.cmb = "cmbprior" in self.data
        fast = self.cobaya.theory[FAST]
        self.bg, self.early = fast.bg, bool(fast._early)   # the same Background and grid as FastBG
        self.parts = {}
        for d in self.data:
            lik = self.cobaya.likelihood[LIKELIHOODS[d]]
            name = {"bao": "bao", "cmbprior": "cmb"}.get(d, "sn")
            self.parts[name] = {"bao": BAOPart, "cmb": CMBPart, "sn": SNPart}[name](lik)
        self.likname = {name: LIKELIHOODS[d] for name, d in zip(self.parts, self.data)}
        if "bao" not in self.parts or (self.cmb and not self.early):
            raise ValueError("unexpected row")
        self.dof = sum(p.dof for p in self.parts.values())
        self.lo = np.array([BOX[p][0] for p in self.params])
        self.hi = np.array([BOX[p][1] for p in self.params])

    def physical(self, theta):
        """(h, omega_b, omega_c, w0, wa, r_d) as desi_setup derives them; r_d is None in the CMB-prior rows
        (it comes from the theory there)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        p = dict(zip(self.params, theta.T))
        k = len(theta)
        h = p["H0"] / 100.0 if self.cmb else np.full(k, H0_FIXED / 100.0)
        omb = p["ombh2"] if self.cmb else np.full(k, OMBH2_FIXED)
        omc = p["omm"] * h ** 2 - OMNU - omb
        w0 = p.get("w", np.full(k, -1.0))
        wa = p.get("wa", np.zeros(k))
        rd = None if self.cmb else p["hrdrag"] / h
        return h, omb, omc, w0, wa, rd

    def in_support(self, theta):
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        ok = np.all((theta >= self.lo) & (theta <= self.hi), axis=1)
        _, omb, omc, w0, wa, _ = self.physical(theta)
        ok &= (w0 + wa < 0) & (omc > 0)
        if self.cmb:
            ok &= (omb + omc >= OMCB[0]) & (omb + omc <= OMCB[1])
        return ok

    def sample_prior(self, rng, n):
        out, have = [], 0
        while have < n:
            t = self.lo + (self.hi - self.lo) * rng.random((max(2 * (n - have), 1000), len(self.params)))
            t = t[self.in_support(t)]
            out.append(t)
            have += len(t)
        return np.concatenate(out)[:n]

    def predict(self, theta, chunk=None):
        """Noise-free data vectors at theta: dict part -> (K, n)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        h, omb, omc, w0, wa, rd = self.physical(theta)
        if np.any(w0 + wa >= 0) or np.any(omc < 0):
            raise ValueError("w0 + wa >= 0 or omega_c < 0: CAMB and FastBG give no prediction there")
        bao, sn = self.parts["bao"], self.parts.get("sn")
        nb = len(bao.z)
        z_da = bao.z if sn is None else np.concatenate([bao.z, sn.zcmb])
        chunk = chunk or (8 if self.early else 64)       # 8 x 12001 or 64 x 2001 grid points fit in the CPU cache: with
        # ten processes, larger batches wait for memory and starve everything else (2026-12-13)
        out = {name: [] for name in self.parts}
        for s in range(0, len(theta), chunk):
            sl = slice(s, s + chunk)
            r = self.bg.compute(h[sl], omb[sl], omc[sl], w0[sl], wa[sl], z_da=z_da, z_h=bao.z, early=self.early)
            out["bao"].append(bao.theory(r["DA"][:, :nb], r["H"], r["rdrag"] if self.cmb else rd[sl]))
            if sn is not None:
                out["sn"].append(sn.theory(r["DA"][:, nb:]))
            if self.cmb:
                out["cmb"].append(self.parts["cmb"].theory(r["thetastar"], omb[sl], omc[sl]))
        return {name: np.concatenate(v) for name, v in out.items()}

    def noise(self, rng, k):
        return {name: part.noise(rng, k) for name, part in self.parts.items()}

    def simulate(self, theta, rng):
        mu = self.predict(theta)
        e = self.noise(rng, len(mu["bao"]))
        return {name: mu[name] + e[name] for name in mu}

    def chi2_given_mean(self, x, mu):
        out = {name: part.chi2(np.asarray(x[name], dtype=float), mu[name]) for name, part in self.parts.items()}
        out["total"] = sum(out.values())
        return out

    def chi2(self, theta, x):
        """chi2 per part and 'total' of data x (one data set, or K of them) at theta (K, d)."""
        return self.chi2_given_mean(x, self.predict(theta))

    def observed(self):
        """The real data, in the simulator's representation (supernova offset projected out)."""
        return {name: part.obs.copy() for name, part in self.parts.items()}

    def flatten(self, x):
        return np.concatenate([np.atleast_2d(x[name]) for name in self.parts], axis=-1)

    def cobaya_chi2(self, theta, x, model=None):
        """chi2 per part and 'total' from Cobaya's own likelihood code for one data set x injected into the
        likelihood objects, at one point theta. model: a Cobaya model for the same row and model (default
        self.cobaya, which uses FastBG). The real data are restored afterwards."""
        model = model or self.cobaya
        liks = {name: model.likelihood[self.likname[name]] for name in self.parts}
        try:
            for name, part in self.parts.items():
                part.inject(liks[name], x[name])
            ll = model.loglikes(dict(zip(self.params, map(float, theta))), as_dict=True,
                                return_derived=False, cached=False)
        finally:
            for name, part in self.parts.items():
                part.inject(liks[name], part.raw)
        out = {name: -2.0 * float(ll[self.likname[name]]) for name in self.parts}
        out["total"] = sum(out.values())
        return out
