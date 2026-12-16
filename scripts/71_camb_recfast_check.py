"""Is the small offset between our CAMB 2.0.5 and DESI's CAMB 1.5.4 (stage 0, scripts/01b) the recombination model?

CAMB 2 refitted RECFAST's fudge parameters to CosmoRec and ships the old ones as recfast_approx_model="planck"
("CAMB v1.x/RECFAST 1.5.2 Planck-era fudge parameters"). At DESI's two best fits with the compressed CMB prior this
compares r_d and chi2_CMB of both variants with DESI's published values, and it prints how much the lensed CMB
spectra differ between the variants, in units of cosmic variance per multipole.

No downloads. Writes results/stage3/recfast_check.json. Run:
  python -I scripts/71_camb_recfast_check.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camb  # noqa: E402
import numpy as np  # noqa: E402

import paths  # noqa: E402
from desi_lik.cmb_compressed import CMBCompressedPR4  # noqa: E402

# DESI best fits (iminuit/<model>/desi-bao-all_CMB-compressed-theta-ombh2-ombch2/bestfit.minimum.txt, read 2026-12-11)
POINTS = {
    "lcdm": dict(omm=0.30053701, H0=68.356605, ombh2=0.022411229, w=-1.0, wa=0.0, rdrag=147.75499, chi2=3.6773555),
    "w0wa": dict(omm=0.35088616, H0=63.716753, ombh2=0.022249139, w=-0.44553933, wa=-1.6436436, rdrag=147.35376,
                 chi2=0.05291573),
}
mean = np.array(CMBCompressedPR4.means)
icov = np.linalg.inv(np.array(CMBCompressedPR4.covs))


def pars(p, variant, **extra):
    omch2 = p["omm"] * (p["H0"] / 100) ** 2 - 0.06 / 93.14 - p["ombh2"]
    return omch2, camb.set_params(
        H0=p["H0"], ombh2=p["ombh2"], omch2=omch2, mnu=0.06, nnu=3.044, omk=0, num_massive_neutrinos=1, tau=0.0544,
        As=2.0821789e-9, ns=0.9649, w=p["w"], wa=p["wa"], dark_energy_model="ppf",
        bbn_predictor="PArthENoPE_880.2_standard.dat", recfast_approx_model=variant, **extra)


out = {"camb": camb.__version__}
for name, p in POINTS.items():
    cls = {}
    for variant in ("cosmorec", "planck"):
        omch2, cp = pars(p, variant)
        d = camb.get_background(cp).get_derived_params()
        x = np.array([d["thetastar"] / 100, p["ombh2"], p["ombh2"] + omch2]) - mean
        row = dict(rdrag=d["rdrag"], rdrag_ratio_minus_1=d["rdrag"] / p["rdrag"] - 1, theta_star_100=d["thetastar"],
                   chi2_cmb=float(x @ icov @ x), chi2_cmb_desi=p["chi2"])
        out[f"{name}_{variant}"] = row
        print(f"{name} {variant:8s} r_d/DESI-1 {row['rdrag_ratio_minus_1']:+.1e}  chi2_CMB {row['chi2_cmb']:.5f} "
              f"(DESI {p['chi2']:.5f}, difference {row['chi2_cmb'] - p['chi2']:+.5f})")
        _, cp = pars(p, variant, lmax=4000, lens_potential_accuracy=4, halofit_version="mead2016")
        cls[variant] = camb.get_results(cp).get_total_cls(lmax=4000)
    ell = np.arange(4001)
    a, b = cls["cosmorec"], cls["planck"]
    spec = {}
    for s, i in (("TT", 0), ("EE", 1)):
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = a[:, i] / b[:, i] - 1
        cv = np.sqrt(2 / (2 * ell + 1))
        spec[s] = {str(L): float(frac[L]) for L in (30, 500, 1000, 1500, 2000, 2500)}
        use = (ell >= 30) & (ell <= 2000)
        spec[s]["chi2_cosmic_variance_30_2000"] = float(((frac[use] / cv[use]) ** 2).sum())
    out[f"{name}_spectra_cosmorec_over_planck_minus_1"] = spec
    print(name, json.dumps(spec))
f = paths.RESULTS / "stage3" / "recfast_check.json"
f.parent.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print("wrote", f)
