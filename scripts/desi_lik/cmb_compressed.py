"""DESI DR2's early-universe CMB prior on (theta_*, omega_b, omega_bc), as a Cobaya likelihood.

The paper (arXiv 2503.14738, App. A, eqs. A1-A2) prints the mean rounded (theta_* = 0.01041, which is
up to 2 sigma off). The values below are the unrounded ones from DESI's own run file
  data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/cobaya/base_w_wa/
  desi-bao-all_CMB-compressed-theta-ombh2-ombch2/chain.updated.yaml   (read 2026-12-11)
where the likelihood takes ombh2 and omch2, i.e. omega_bc = omega_b + omega_c, without neutrinos.
"""
import numpy as np
from cobaya.likelihood import Likelihood


class CMBCompressedPR4(Likelihood):
    means = [0.01041027, 0.02223208, 0.14207901]
    covs = [[6.6209942e-12, 1.24442058e-10, -1.19287532e-09],
            [1.24442058e-10, 2.13441666e-08, -9.40008323e-08],
            [-1.19287532e-09, -9.40008323e-08, 1.48841714e-06]]

    def initialize(self):
        self.mean = np.array(self.means, dtype=float)
        self.invcov = np.linalg.inv(np.array(self.covs, dtype=float))

    def get_requirements(self):
        # CAMB's derived 'thetastar' is 100 * theta_*
        return {"thetastar": None, "ombh2": None, "omch2": None}

    def logp(self, **params_values):
        p = self.provider.get_param
        theta = p("thetastar") / 100.0
        d = np.array([theta, p("ombh2"), p("ombh2") + p("omch2")]) - self.mean
        return -0.5 * float(d @ self.invcov @ d)
