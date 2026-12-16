"""Stage 3: the complete Cobaya models with the full CMB, as DESI ran them (their chain.input.yaml for
cobaya/<model>/desi-bao-all_planck2018-lowl-TT-clik_planck2018-lowl-EE-clik_planck-NPIPE-highl-CamSpec-TTTEEE_
planck-act-dr6-lensing, read 2026-12-14), with the public likelihoods in place of DESI's internal copies, Cobaya's Python
versions of the two low-l clik likelihoods, and the recombination fit of DESI's CAMB 1.5.4.

cmb: "desi" (DESI's data) or "ong" (CamSpec 2021 and Planck 2018 lensing, as Ong, Yallup & Handley).
"""
import paths
from desi_setup import CAMB_EXTRA, LIKELIHOODS

CMB_LIKES = {
    "desi": {"planck_2018_lowl.TT": None, "planck_2018_lowl.EE": None, "planck_NPIPE_highl_CamSpec.TTTEEE": None,
             "act_dr6_lenslike.ACTDR6LensLike": {"variant": "actplanck_baseline", "lens_only": False, "lmax": 4000,
                                                 "version": "v1.2"}},
    "ong": {"planck_2018_lowl.TT": None, "planck_2018_lowl.EE": None, "planck_2018_highl_CamSpec2021.TTTEEE": None,
            "planck_2018_lensing.native": None},
}
# Uniform priors of DESI's runs; the foreground and calibration priors come with the CamSpec likelihood itself
PRIORS = {"logA": (1.61, 3.91), "ns": (0.8, 1.2), "theta": (0.5, 10.0), "ombh2": (0.005, 0.1), "omch2": (0.001, 0.99),
          "tau": (0.01, 0.8), "w": (-3.0, 1.0), "wa": (-3.0, 2.0)}
CAMB_FULL = dict(CAMB_EXTRA, nnu=3.044, halofit_version="mead2016", lmax=4000, lens_potential_accuracy=4,
                 theta_H0_range=[20, 100], recfast_approx_model="planck")


def make_info(model, cmb="desi", sn=None, bao=True):
    u = {k: {"prior": {"min": a, "max": b}} for k, (a, b) in PRIORS.items()}
    params = {
        "logA": dict(u["logA"], drop=True), "As": {"value": "lambda logA: 1e-10*np.exp(logA)"}, "ns": u["ns"],
        "theta": dict(u["theta"], drop=True), "cosmomc_theta": {"value": "lambda theta: 1e-2*theta", "derived": False},
        "ombh2": u["ombh2"], "omch2": u["omch2"], "tau": u["tau"], "mnu": 0.06, "omk": 0.0,
        "H0": None, "omegam": None, "rdrag": None, "sigma8": None,
    }
    if model == "w0wa":
        params.update(w=u["w"], wa=u["wa"])
    elif model == "lcdm":
        params.update(w=-1.0, wa=0.0)
    else:
        raise ValueError(model)
    likes = dict(CMB_LIKES[cmb]) if cmb else {}
    if bao:
        likes[LIKELIHOODS["bao"]] = None
    if sn:
        likes[LIKELIHOODS[sn]] = None
    return {"theory": {"camb": {"extra_args": dict(CAMB_FULL), "stop_at_error": False}}, "likelihood": likes,
            "params": params, "packages_path": str(paths.PACKAGES)}


TERMS = {"planck_2018_lowl.TT": "lowTT", "planck_2018_lowl.EE": "lowEE", "planck_NPIPE_highl_CamSpec.TTTEEE": "highl",
         "planck_2018_highl_CamSpec2021.TTTEEE": "highl", "act_dr6_lenslike.ACTDR6LensLike": "lensing",
         "planck_2018_lensing.native": "lensing", LIKELIHOODS["bao"]: "bao",
         **{LIKELIHOODS[s]: "sn" for s in ("pantheonplus", "union3", "desy5", "dovekie")}}
