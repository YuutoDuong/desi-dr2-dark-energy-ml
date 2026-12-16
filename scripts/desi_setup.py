"""Cobaya settings that copy DESI DR2's own run files, with the public likelihoods in place of DESI's
internal copies. Source: data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/cobaya/<model>/<data>/
chain.input.yaml and chain.updated.yaml (read 2026-12-11):

- CAMB with PPF dark energy, one massive neutrino of 0.06 eV, N_eff = 3.044, the PArthENoPE BBN table;
  A_s, n_s, tau fixed (they do not affect background quantities).
- No CMB information: H0 = 67.36 and omega_b = 0.02237 are fixed inside CAMB, and r_d enters only
  through h*r_d, which is sampled with Omega_m.
- With the compressed CMB prior: H0, omega_b and Omega_m are sampled and r_d and theta_* come from CAMB.
- Priors: Omega_m U[0.01, 0.99], h*r_d U[10, 1000] Mpc, H0 U[20, 100], omega_b U[0.005, 0.1],
  w0 U[-3, 1], wa U[-3, 2]. DESI's files contain no explicit w0 + wa < 0 prior (see w0wa_cut).
"""
import paths  # noqa: F401

CAMB_EXTRA = {"bbn_predictor": "PArthENoPE_880.2_standard.dat", "dark_energy_model": "ppf",
              "num_massive_neutrinos": 1}

LIKELIHOODS = {
    "bao": "bao.desi_dr2.desi_bao_all",
    "cmbprior": "desi_lik.cmb_compressed.CMBCompressedPR4",
    "pantheonplus": "sn.pantheonplus",
    "union3": "sn.union3",
    "desy5": "sn.desy5",
    "dovekie": "sn.desdovekie",
}

H0_FIXED = 67.36
OMBH2_FIXED = 0.02237

# MCMC settings from DESI's run files
MCMC = {"Rminus1_stop": 0.01, "Rminus1_cl_stop": 0.02, "learn_proposal": True, "oversample_power": 0.4,
        "proposal_scale": 1.9, "max_tries": 1000, "drag": False, "output_every": "60s"}


def _ref(loc, scale):
    """Starting-point distribution, as DESI's 'ref' entries."""
    return {"dist": "norm", "loc": loc, "scale": scale}


FAST_TABLE = paths.RESULTS / "stage1b" / "camb_zdrag_zstar_table.npz"


def make_info(model, data, w0wa_cut=False, theory="camb"):
    """Cobaya info dict. model: 'lcdm' or 'w0wa'; data: keys of LIKELIHOODS.
    w0wa_cut=True adds the w0 + wa < 0 condition as an explicit prior.
    theory: 'camb' (DESI's) or 'fast' (desi_lik.fast_theory.FastBG, validated against CAMB)."""
    params = {
        "logA": {"value": 3.036, "drop": True},
        "As": {"value": "lambda logA: 1e-10*np.exp(logA)"},
        "ns": 0.9649, "tau": 0.0544, "mnu": 0.06, "nnu": 3.044, "omk": 0.0,
        "omm": {"prior": {"min": 0.01, "max": 0.99}, "ref": _ref(0.3152, 0.001), "proposal": 0.0005,
                "drop": True, "latex": r"\Omega_\mathrm{m}"},
        "omch2": {"value": "lambda omm, mnu, ombh2, H0: omm*(H0/100)**2 - mnu/93.14 - ombh2"},
    }
    if "cmbprior" in data:
        params["H0"] = {"prior": {"min": 20, "max": 100}, "ref": _ref(67.36, 0.01), "proposal": 0.5,
                        "latex": "H_0"}
        params["ombh2"] = {"prior": {"min": 0.005, "max": 0.1}, "ref": _ref(0.02237, 0.0001),
                           "proposal": 0.0001, "latex": r"\Omega_\mathrm{b}h^2"}
    else:
        params["H0"] = H0_FIXED
        params["ombh2"] = OMBH2_FIXED
        params["hrdrag"] = {"prior": {"min": 10, "max": 1000}, "ref": _ref(99.079, 1.0), "proposal": 1.0,
                            "latex": r"hr_\mathrm{d}"}
        params["rdrag"] = {"value": "lambda hrdrag, H0: 100*hrdrag/H0"}
    if model == "w0wa":
        params["w"] = {"prior": {"min": -3, "max": 1}, "ref": _ref(-1.0, 0.02), "proposal": 0.02,
                       "latex": "w_0"}
        params["wa"] = {"prior": {"min": -3, "max": 2}, "ref": _ref(0.0, 0.05), "proposal": 0.05,
                        "latex": "w_a"}
    elif model == "lcdm":
        params["w"] = -1.0
        params["wa"] = 0.0
    else:
        raise ValueError(model)
    if theory == "camb":
        th = {"camb": {"extra_args": dict(CAMB_EXTRA), "stop_at_error": False}}
    elif theory == "fast":
        th = {"desi_lik.fast_theory.FastBG": {"table_path": str(FAST_TABLE), "stop_at_error": False}}
    else:
        raise ValueError(theory)
    info = {
        "theory": th,
        "likelihood": {LIKELIHOODS[d]: None for d in data},
        "params": params,
        "packages_path": str(paths.PACKAGES),
    }
    if w0wa_cut and model == "w0wa":
        info["prior"] = {"early_matter": "lambda w, wa: 0.0 if w + wa < 0 else -np.inf"}
    return info
