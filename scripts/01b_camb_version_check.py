"""Stage 0 follow-up: why the compressed-CMB chi2 differs from DESI's at DESI's best fits.

Prints CAMB's thermal-history quantities (theta_*, r_d, z_d, z_*, Y_He) at DESI's two CMB-prior best-fit
points next to the values in DESI's bestfit.minimum.txt files, and the theta_* shift that would explain
the chi2 difference. Run with python -I.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camb  # noqa: E402
import numpy as np  # noqa: E402

from desi_lik.cmb_compressed import CMBCompressedPR4  # noqa: E402

# DESI best fits (iminuit/<model>/desi-bao-all_CMB-compressed-theta-ombh2-ombch2/bestfit.minimum.txt)
POINTS = {
    "lcdm": dict(omm=0.30053701, H0=68.356605, ombh2=0.022411229, w=-1.0, wa=0.0,
                 desi=dict(rdrag=147.75499, chi2_cmb=3.6773555)),
    "w0wa": dict(omm=0.35088616, H0=63.716753, ombh2=0.022249139, w=-0.44553933, wa=-1.6436436,
                 desi=dict(rdrag=147.35376, chi2_cmb=0.05291573)),
}

mean = np.array(CMBCompressedPR4.means)
icov = np.linalg.inv(np.array(CMBCompressedPR4.covs))
print("camb", camb.__version__)
for name, p in POINTS.items():
    omch2 = p["omm"] * (p["H0"] / 100) ** 2 - 0.06 / 93.14 - p["ombh2"]
    pars = camb.set_params(H0=p["H0"], ombh2=p["ombh2"], omch2=omch2, mnu=0.06, nnu=3.044, omk=0,
                           num_massive_neutrinos=1, tau=0.0544, As=2.0821789e-9, ns=0.9649,
                           w=p["w"], wa=p["wa"], dark_energy_model="ppf",
                           bbn_predictor="PArthENoPE_880.2_standard.dat")
    res = camb.get_background(pars)
    d = res.get_derived_params()
    theta = d["thetastar"] / 100
    x = np.array([theta, p["ombh2"], p["ombh2"] + omch2]) - mean
    chi2 = float(x @ icov @ x)
    # theta_* shift that would turn our chi2 into DESI's (solve the quadratic in delta along theta_*)
    a, b, c = icov[0, 0], 2 * float(icov[0] @ x), chi2 - p["desi"]["chi2_cmb"]
    disc = b * b - 4 * a * c
    shifts = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)] if disc >= 0 else []
    shift = min(shifts, key=abs) if shifts else float("nan")
    print(f"\n{name}: Y_He = {pars.YHe:.6f}")
    print(f"  r_d     ours {d['rdrag']:.5f}   DESI {p['desi']['rdrag']:.5f}   ratio-1 {d['rdrag'] / p['desi']['rdrag'] - 1:+.2e}")
    print(f"  z_d {d['zdrag']:.4f}   z_* {d['zstar']:.4f}   100 theta_* {d['thetastar']:.7f}")
    print(f"  chi2_CMB ours {chi2:.5f}   DESI {p['desi']['chi2_cmb']:.5f}")
    print(f"  theta_* change that gives DESI's chi2: {shift:+.3e}  ({shift / theta:+.2e} relative, "
          f"{shift / np.sqrt(CMBCompressedPR4.covs[0][0]):+.3f} sigma)")
