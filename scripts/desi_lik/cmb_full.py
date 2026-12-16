"""Stage 3: the full CMB likelihoods, as published and in a form fast enough for millions of calls on the GPU.

Two CMB data sets:
  "desi"  Planck 2018 low-l TT and EE, Planck PR4 CamSpec TTTEEE, Planck + ACT DR6 lensing (DESI DR2's "CMB")
  "ong"   the same low-l files, CamSpec 2021 TTTEEE, Planck 2018 lensing (Ong, Yallup & Handley, arXiv 2603.05472)

Official   Cobaya's own likelihood objects, fed with spectra (the reference for everything else)
Reduced    the same likelihoods written as functions of few numbers: each is a Gaussian in a linear function of the spectra
           (CamSpec, both lensing likelihoods) or a product of one-dimensional functions (low l), so no approximation enters
Geometry   BAO and supernova predictions from (omega_b, omega_c, theta_MC, w0, wa), with theta_MC turned into H0 as CAMB does

Spectra everywhere: D_l = l(l+1) C_l / 2 pi of TT, EE, BB, TE in muK^2 and [L(L+1)]^2 C_L^phiphi / 2 pi, shape (N, 5, LMAX + 1).
Parameters x: NAMES, in this order; theta is 100 theta_MC. Pass criteria: README.md, Agreement limits.
"""
import itertools
import math

import numpy as np
import torch

import paths
from desi_lik import wilks
from desi_lik.fast_theory import C_KMS, CAMB_FIXED, TABLE_OMB, TABLE_OMCB
from desi_lik.simulator import OMNU, Simulator

LMAX = 3000
NAMES = ["ombh2", "omch2", "theta", "ns", "logA", "tau", "w", "wa"]
NUISANCE = ["amp_143", "amp_217", "amp_143x217", "n_143", "n_217", "n_143x217", "calTE", "calEE", "A_planck"]
TT, EE, BB, TE, PP = range(5)
PIVOT_FG = 1500.0
SETS = ("desi", "ong")


# ------------------------------------------------------------------------------------------------------------------- CAMB
def camb_params(x, transfer=True):
    """DESI's settings (their chain.input.yaml) for CAMB 2, with the recombination fit of their CAMB 1.5.4 (scripts/71).
    transfer: also prepare the matter power spectrum, as DESI's runs do because they report sigma_8. This makes CAMB sample
    the wavenumbers more finely and moves the spectra by up to 0.1% (0.027 in chi2 with CamSpec's covariance). With it ln L
    equals that of the complete Cobaya model to 5e-5 (scripts/75 cobaya); the pilot of scripts/72 lacked it."""
    import camb
    p = dict(zip(NAMES, (float(v) for v in x)))
    out = camb.set_params(
        ombh2=p["ombh2"], omch2=p["omch2"], cosmomc_theta=p["theta"] / 100, theta_H0_range=[20, 100], H0=None,
        mnu=0.06, nnu=3.044, num_massive_neutrinos=1, omk=0, tau=p["tau"], As=1e-10 * np.exp(p["logA"]), ns=p["ns"],
        bbn_predictor="PArthENoPE_880.2_standard.dat", dark_energy_model="ppf", w=p["w"], wa=p["wa"],
        halofit_version="mead2016", NonLinear="NonLinear_both", recfast_approx_model="planck",
        lmax=4000, lens_potential_accuracy=4)
    if transfer:
        out.set_matter_power(redshifts=[0.0])
    return out


def spectra(pars):
    """(5, LMAX + 1) array of spectra, and the CAMB results object."""
    import camb
    r = camb.get_results(pars)
    return np.vstack([r.get_total_cls(lmax=LMAX, CMB_unit="muK").T, r.get_lens_potential_cls(lmax=LMAX)[:, 0]]), r


# ----------------------------------------------------------------------------------------------------- published likelihoods
class Official:
    """Cobaya's likelihood objects of one CMB data set. loglikes(y, nuisance) returns ln L of each."""

    def __init__(self, which, lens=True, keep_cov=False):
        from cobaya.likelihoods.base_classes import planck_2018_CamSpec_python as camspec
        from cobaya.likelihoods.planck_2018_lowl.EE import EE as LowEE
        from cobaya.likelihoods.planck_2018_lowl.TT import TT as LowTT
        camspec.use_cache = False                                  # write nothing into data/raw
        p = dict(packages_path=str(paths.PACKAGES))
        self.which = which
        self.lowtt, self.lowee = LowTT(**p), LowEE(**p)
        if which == "desi":
            from act_dr6_lenslike.act_dr6_lenslike import ACTDR6LensLike
            from cobaya.likelihoods.planck_NPIPE_highl_CamSpec.TTTEEE import TTTEEE
            self.lens = ACTDR6LensLike({"variant": "actplanck_baseline", "lens_only": False, "lmax": 4000,
                                        "version": "v1.2"}, **p) if lens else None
        elif which == "ong":
            from cobaya.likelihoods.planck_2018_highl_CamSpec2021.TTTEEE import TTTEEE
            from cobaya.likelihoods.planck_2018_lensing import native
            self.lens = native(**p) if lens else None
        else:
            raise ValueError(which)
        self.high = TTTEEE(**p)
        if not keep_cov:
            del self.high.cov                                      # 0.8 GB that the likelihood does not need

    def lens_loglike(self, y, a_planck=1.0):
        ell = np.arange(LMAX + 1, dtype=float)
        if self.which == "desi":
            f = np.zeros(LMAX + 1)
            f[1:] = 2 * np.pi / (ell[1:] * (ell[1:] + 1))
            cl = {"ell": ell, "tt": y[TT] * f, "ee": y[EE] * f, "bb": y[BB] * f, "te": y[TE] * f,
                  "pp": y[PP] * f / np.maximum(ell * (ell + 1), 1)}
            return self.lens.loglike(cl)
        return self.lens.log_likelihood({"tt": y[TT], "ee": y[EE], "te": y[TE], "pp": y[PP]}, A_planck=a_planck)

    def loglikes(self, y, nuisance):
        """y (5, LMAX + 1), nuisance: dict of NUISANCE. ln L of each likelihood, with the names of Cobaya's classes."""
        y = np.asarray(y, dtype=float)
        n = dict(nuisance, use_fg_residual_model=0, cal0=1, cal2=1, amp_100=0, n_100=1)
        a = n["A_planck"]
        out = {"lowTT": float(self.lowtt.log_likelihood(y[TT], a)), "lowEE": float(self.lowee.log_likelihood(y[EE], a)),
               "highl": -0.5 * float(self.high.chi_squared(y[TT], y[TE], y[EE], n))}
        if self.lens is not None:
            out["lensing"] = float(self.lens_loglike(y, a))
        return out


def official(which):
    """Official objects for "desi", "ong", or either without its lensing data ("desi.none", "ong.none")."""
    a, _, lens = which.partition(".")
    if lens not in ("", "none"):
        raise ValueError(f"{which}: mixed data sets exist only as FullLike")
    return Official(a, lens=lens != "none")


# ------------------------------------------------------------------------------------------------- the same, in few numbers
def high_design(like):
    """CamSpec as chi2 = (d - P)^T W (d - P) with P = (C_TT + foreground) / A^2, C_TE / (calTE A^2), C_EE / (calEE A^2).
    Returns d, W, and for every datum its block (0 TT, 1 TE, 2 EE), its multipole and its foreground (0 143x143, 1 217x217,
    2 143x217, -1 none)."""
    block, ell, fg = [], [], []
    order = {1: 0, 2: 1, 3: 2}                                     # CamSpec's list: 100, 143, 217, 143x217, TE, EE
    for i, n in enumerate(like.used_sizes):
        if n:
            ls = np.array(like.ell_ranges[i], dtype=int)
            ell.append(ls)
            block.append(np.full(len(ls), {4: 1, 5: 2}.get(i, 0)))
            fg.append(np.full(len(ls), order.get(i, -1)))
    if like.used_sizes[0] or like.cl_names[1:4] != ["143x143", "217x217", "143x217"]:
        raise ValueError("unexpected CamSpec layout")
    return like.data_vector, like.covinv, np.concatenate(block), np.concatenate(ell), np.concatenate(fg)


def lens_maps(off):
    """A lensing likelihood as chi2 = |r|^2, r = t0 + sum_s T_s D_s + (sum_s U_s D_s) / A_planck^2 - so it is linear in the
    spectra. Returns t0 (n,), T (n, 5, LMAX + 1), U (same); whitened with the Cholesky factor of the inverse covariance."""
    ell = np.arange(LMAX + 1, dtype=float)
    if off.which == "desi":
        d = off.lens.data
        n = d["fiducial_cl_kk"].size                               # multipoles 0 .. n - 1
        f = np.zeros(LMAX + 1)
        f[1:] = 2 * np.pi / (ell[1:] * (ell[1:] + 1))
        fid = {s: d[f"fiducial_cl_{s}"] for s in ("kk", "tt", "ee", "bb", "te")}
        t0, maps = [], []
        for suff, b in (("", d["binmat_act"]), ("_planck", d["binmat_planck"])):
            m = np.zeros((len(b), 5, LMAX + 1))
            m[:, PP, :n] = (b + b @ d[f"dN1_kk{suff}"]) * (2 * np.pi / 4)     # kappa = [L(L+1)]^2 C^phiphi / 4
            const = -b @ (d[f"dN1_kk{suff}"] @ fid["kk"])
            fal = np.ones(n)
            fal[2:] = d[f"fAL{suff}"][2:]
            for i, s in enumerate(("tt", "ee", "bb", "te")):       # order of the matrices in dAL_dC
                k = (b * (fid["kk"] / fal)) @ (-2 * d[f"dAL_dC{suff}"][i]) + b @ d[f"dN1_{s}{suff}"]
                m[:, i, :n] = k * f[:n]                            # TT, EE, BB, TE have this order here too
                const = const - k @ fid[s]
            t0.append(const)
            maps.append(m)
        t0, T = np.concatenate(t0) - d["data_binned_clkk"], np.concatenate(maps)
        U, w = np.zeros_like(T), d["cinv"]
    else:
        lik = off.lens
        lo, hi = lik.pcl_lmin, lik.pcl_lmax
        nb = lik.nbins_used
        T, U = np.zeros((nb, 5, LMAX + 1)), np.zeros((nb, 5, LMAX + 1))
        col = {(0, 0): TT, (0, 1): TE, (1, 0): TE, (1, 1): EE, (2, 2): BB, (3, 3): PP}        # fields T, E, B, P
        t0 = -lik.fid_correction.T[:, 0] - lik.bandpowers[0]
        for win in (lik.bins, lik.linear_correction):
            for i, ((a, b), out) in enumerate(zip(win.cols_in.T, win.cols_out)):
                if out != 0:
                    raise ValueError("unexpected window")
                s = col[tuple(lik.map_cls[a, b].theory_ij)]
                (T if s == PP else U)[:, s, lo:hi + 1] += win.binning_matrix[i]
        w = lik.covinv
    r = np.linalg.cholesky(w).T                                    # w = r^T r
    return r @ t0, np.einsum("ij,jsl->isl", r, T), np.einsum("ij,jsl->isl", r, U)


def ppoly_table(lik):
    """Low-l TT: the spline x_l(D_l) and its derivative as piecewise cubics on a common number of pieces.
    Returns breaks (28, m + 1) and coefficients (28, m, 4), highest power first."""
    from scipy.interpolate import PPoly
    out = []
    for s in lik._spline:
        pp = PPoly.from_spline(s._eval_args)
        keep = np.diff(pp.x) > 0
        out.append((np.append(pp.x[:-1][keep], pp.x[-1]), pp.c[:, keep].T))
    m = max(len(c) for _, c in out)
    br, co = np.full((len(out), m + 1), np.inf), np.zeros((len(out), m, 4))
    for i, (b, c) in enumerate(out):
        br[i, :len(b)], co[i, :len(c)] = b, c
    return br, co


RANGES = ((TT, 30, 2500), (TE, 30, 2000), (EE, 30, 2000))          # the order of the blocks in a stacked spectrum
START = np.cumsum([0] + [hi - lo + 1 for _, lo, hi in RANGES])     # 0, 2471, 4442, 6413
LOW = np.arange(2, 30)


def amplitude(x):
    """A_s exp(-2 tau) in units of 1.88e-9: the common factor of all CMB spectra above l = 30."""
    return np.exp(x[:, 4] - 2 * x[:, 5]) / 18.8


def stack(y):
    return np.concatenate([y[:, s, lo:hi + 1] for s, lo, hi in RANGES], axis=1)


class High:
    """CamSpec in the stacked form: chi2 = (d - P)^T W (d - P), P = the stacked spectra picked by self.pos, calibrated, plus
    foregrounds. metric(): A^T W A, the inverse covariance of the stacked spectra for calibrations of one."""
    N_CHEB = 28

    def __init__(self, like):
        self.d, self.W, self.block, self.ell, self.fg = high_design(like)
        self.pos = self.ell - 30 + START[self.block]

    def metric(self):
        m = np.zeros((START[-1], START[-1]))
        cut = np.flatnonzero(np.diff(self.pos) != 1) + 1           # the five spectra are runs of consecutive multipoles
        runs = [slice(a, b) for a, b in zip(np.append(0, cut), np.append(cut, len(self.pos)))]
        for i in runs:
            for j in runs:
                m[self.pos[i][0]:self.pos[i][-1] + 1, self.pos[j][0]:self.pos[j][-1] + 1] += self.W[i, j]
        return m

    def reduce(self, basis, tol=1e-5):
        """The quadratic form for stacked spectra basis @ q (basis: START[-1] x n; q has n numbers) and the foregrounds.
        Everything the GPU needs: c0, g, G of chi2 = c0 - 2 e.g + e.G.e, where e = (q / A^2, q / (calTE A^2), q / (calEE A^2),
        the foreground numbers / A^2), and the matrices that turn Chebyshev polynomials of a slope into foreground numbers."""
        from scipy.special import ive
        n = basis.shape[1]
        cols = [np.where((self.block == b)[:, None], basis[self.pos], 0.0) for b in range(3)]
        fore = []
        for f in range(3):                                         # (l / 1500)^n = exp(2.5 L) exp(2.5 L t), t = n / 2.5 - 1
            z = 2.5 * np.log(self.ell / PIVOT_FG)
            k = np.arange(self.N_CHEB)
            t = np.exp(z + np.abs(z))[:, None] * ive(k, z[:, None]) * np.where(k == 0, 1, 2)
            t[self.fg != f] = 0
            s = np.sqrt(np.diag(self.W))[:, None]                  # a rank that is safe for an amplitude of 50 muK^2
            u, sv, v = np.linalg.svd(t * s, full_matrices=False)
            r = int((50 * sv > tol).sum())
            cols.append(u[:, :r] * sv[:r] / s)
            fore.append(v[:r])
        D = np.concatenate(cols, axis=1)
        WD = self.W @ D
        return dict(c0=self.d @ self.W @ self.d, g=WD.T @ self.d, G=D.T @ WD, fore=fore, n=n)


class Reduced:
    """ln L of one CMB data set on the GPU, from the numbers the networks predict (see Emulator). Exact for spectra inside the
    basis; scripts/75 and 76 measure what the basis leaves out."""

    def __init__(self, red, device="cuda"):
        self.device = device
        self.t = {k: torch.as_tensor(np.array(v), device=device) for k, v in red.items() if not isinstance(v, list)}
        self.fore = [torch.as_tensor(v, device=device) for v in red["fore"]]

    def high(self, q, nu):
        """q (N, n): coefficients of the basis. nu (N, 9) as NUISANCE."""
        a2 = nu[:, 8:9] ** 2
        e = [q / a2, q / (nu[:, 6:7] * a2), q / (nu[:, 7:8] * a2)]
        for f, v in enumerate(self.fore):
            t = nu[:, 3 + f:4 + f] / 2.5 - 1
            c = torch.cos(torch.arange(v.shape[1], device=q.device, dtype=q.dtype) * torch.acos(t.clamp(-1, 1)))
            e.append(nu[:, f:f + 1] / a2 * (c @ v.T))
        e = torch.cat(e, 1)
        return -0.5 * (self.t["c0"] - 2 * e @ self.t["g"] + ((e @ self.t["G"]) * e).sum(1))

    def low_tt(self, d, a):
        """d (N, 28): D_l^TT, l = 2-29."""
        T = self.t
        v = (d / a[:, None] ** 2).T.contiguous()                   # (28, N)
        ok = ((v >= T["tt_lo"][:, None]) & (v <= T["tt_hi"][:, None])).all(0)
        i = (torch.searchsorted(T["tt_x"], v, right=True) - 1).clamp(0, T["tt_c"].shape[1] - 1)
        c = torch.gather(T["tt_c"], 1, i[..., None].expand(-1, -1, 4))
        h = v - torch.gather(T["tt_x"], 1, i)
        x = ((c[..., 0] * h + c[..., 1]) * h + c[..., 2]) * h + c[..., 3]
        dx = (3 * c[..., 0] * h + 2 * c[..., 1]) * h + c[..., 2]
        ok &= (dx >= 0).all(0)
        r = x.T - T["tt_mu"]
        ll = torch.log(dx.clamp(min=1e-300)).sum(0) - 0.5 * ((r @ T["tt_icov"]) * r).sum(1) - T["tt_offset"]
        return torch.where(ok, ll, -math.inf)

    def low_ee(self, d, a, smooth=False):
        """d (N, 28): D_l^EE, l = 2-29, rounded down to the table's step as in Cobaya; smooth: interpolated between the steps
        instead, for the minimisers."""
        s, n = d / a[:, None] ** 2 / 1e-4, len(self.t["ee"])
        i = s.long()
        ok = ((i >= 0) & (i < n)).all(1)
        if smooth:                                                 # the table's values belong to the middles of the steps
            j = (s - 0.5).floor().long().clamp(0, n - 2)
            lo, hi = torch.gather(self.t["ee"], 0, j), torch.gather(self.t["ee"], 0, j + 1)
            ll = lo + (s - 0.5 - j) * (hi - lo)
        else:
            ll = torch.gather(self.t["ee"], 0, i.clamp(0, n - 1))
        return torch.where(ok, ll.sum(1), -math.inf)

    def lens(self, u, v, a):
        """u, v (N, n): the whitened predictions of the lensing likelihood without and with the calibration."""
        r = self.t["lens_t0"] + u + (v / a[:, None] ** 2 if v is not None else 0)
        return -0.5 * (r ** 2).sum(1)


def low_tables(off):
    """What Reduced needs for the two low-l likelihoods."""
    br, co = ppoly_table(off.lowtt)
    return dict(tt_x=br, tt_c=co, tt_lo=off.lowtt._prior_bounds[:, 0], tt_hi=off.lowtt._prior_bounds[:, 1],
                tt_mu=off.lowtt._mu, tt_icov=off.lowtt._covinv, tt_offset=float(off.lowtt._offset), ee=off.lowee.probEE)


# ------------------------------------------------------------------------------------------------------------ the networks
CENTRE = np.array([0.02237, 0.1200, 1.04092, 0.9649, 3.044, 0.0544])       # centre of the training region (scripts/72)
RADIUS = 6.0
W_BOX, W_CUT = ((-1.6, 0.3), (-3.0, 1.3)), -0.3


def whiten(x, chol):
    """The six CMB parameters in units of the forecast errors of scripts/72, whose Cholesky factor is chol."""
    return np.linalg.solve(chol, (x[:, :6] - CENTRE).T).T


class Features:
    """Network inputs and the polynomial they correct: whitened parameters, w0, wa, powers of tau (the EE bump)."""

    def __init__(self, chol, device="cuda", centre=CENTRE, radius=RADIUS):
        self.inv = torch.as_tensor(np.linalg.inv(chol) / radius, device=device)
        self.c = torch.as_tensor(centre, device=device)
        self.mid = torch.tensor([np.mean(b) for b in W_BOX], dtype=torch.float64, device=device)
        self.half = torch.tensor([np.ptp(b) / 2 for b in W_BOX], dtype=torch.float64, device=device)
        self.iu = torch.triu_indices(8, 8, device=device)

    def __call__(self, x):
        z = torch.cat([(x[:, :6] - self.c) @ self.inv.T, (x[:, 6:8] - self.mid) / self.half], 1)
        t = ((x[:, 5] - 0.0544) / 0.044)[:, None]
        quad = z[:, self.iu[0]] * z[:, self.iu[1]]
        poly = torch.cat([torch.ones_like(t), z, quad] + [t ** k for k in range(3, 8)], 1)
        return torch.cat([z, t, t ** 2, t ** 3], 1).float(), poly


def sigma_low(ref):
    """Rough errors of ln D_l^TT and of sqrt(D_l^EE / A_s) for l = 2-29, to weigh these numbers in the training: cosmic variance
    on 86% of the sky, and Planck's 100 x 143 GHz noise on 50% of it."""
    ell = LOW.astype(float)
    tt = np.sqrt(2 / (2 * ell + 1) / 0.86)
    arc = np.pi / 180 / 60
    noise = ell * (ell + 1) / 2 / np.pi * (91 * arc) ** 2 * np.exp(ell * (ell + 1) * (8.4 * arc) ** 2 / 8 / np.log(2))
    d = np.sqrt(2 / (2 * ell + 1) / 0.5) * (ref[EE, LOW] + noise)
    return tt, d / (2 * np.sqrt(ref[EE, LOW]))


class Targets:
    """Spectra -> the numbers the networks learn, all in units of the experimental errors, in four groups:
      high       stacked spectra / amplitude(x), in a basis that is orthonormal under the CamSpec inverse covariance
      lowtt      ln D_l^TT,   l = 2-29
      lowee      sqrt(D_l^EE / A_s), l = 2-29
      u_desi, u_ong, v_ong    the whitened predictions of the two lensing likelihoods (v: the part divided by A_planck^2)
    Every group is reduced to principal components until no training spectrum loses more than tol."""

    def __init__(self, x, y, ref, metric, maps, tol=2e-3):
        self.ref, self.maps = ref, maps
        self.L = np.linalg.cholesky(metric)
        self.stt, self.see = sigma_low(ref)
        self.basis = {}
        for k, v in self.raw(x, y).items():
            mean = v.mean(0)
            w = np.linalg.svd(v - mean, full_matrices=False)[2]
            left = np.sqrt(np.cumsum((((v - mean) @ w.T) ** 2)[:, ::-1], axis=1))[:, ::-1].max(0)
            n = int(np.argmax(np.append(left, 0.0) <= tol))
            self.basis[k] = (mean, w[:n])
        self.sizes = {k: len(w) for k, (_, w) in self.basis.items()}

    def raw(self, x, y):
        """The numbers before the reduction."""
        out = {"high": (stack(y) / amplitude(x)[:, None]) @ self.L,
               "lowtt": np.log(y[:, TT, 2:30] / self.ref[TT, 2:30]) / self.stt,
               "lowee": (np.sqrt(y[:, EE, 2:30] / np.exp(x[:, 4:5] - 3.044)) - np.sqrt(self.ref[EE, 2:30])) / self.see}
        for k, (which, i) in {"u_desi": ("desi", 1), "u_ong": ("ong", 1), "v_ong": ("ong", 2)}.items():
            if which in self.maps:
                out[k] = np.einsum("isl,nsl->ni", self.maps[which][i], y)
        return out

    def encode(self, x, y):
        raw = self.raw(x, y)
        return np.concatenate([(raw[k] - m) @ w.T for k, (m, w) in self.basis.items()], axis=1)

    def decode_raw(self, c):
        out, i = {}, 0
        for k, (m, w) in self.basis.items():
            out[k] = c[:, i:i + len(w)] @ w + m
            i += len(w)
        return out

    def projections(self):
        """Matrices that turn spectra into the coefficients directly (see FullLike.encode)."""
        out = {}
        for k, (m, w) in self.basis.items():
            if k == "high":
                out[k] = (self.L @ w.T, m @ w.T)
            elif k[:2] in ("u_", "v_"):
                which, i = {"u_desi": ("desi", 1), "u_ong": ("ong", 1), "v_ong": ("ong", 2)}[k]
                out[k] = (np.einsum("isl,ki->ksl", self.maps[which][i], w), m @ w.T)
        return out

    def high_basis(self):
        """(START[-1], 1 + n): mean and basis vectors as stacked spectra at amplitude one."""
        from scipy.linalg import solve_triangular
        m, w = self.basis["high"]
        return solve_triangular(self.L, np.vstack([m, w]).T, lower=True, trans="T")       # row z = row w L^-1


def mlp(n_in, n_out, width=256, depth=3):
    layers = [torch.nn.Linear(n_in, width), torch.nn.SiLU()]
    for _ in range(depth - 1):
        layers += [torch.nn.Linear(width, width), torch.nn.SiLU()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, n_out))


def train(x, c, chol, seed, steps=20_000, batch=256, width=256, depth=3, log=False, centre=CENTRE, radius=RADIUS, warm=1000):
    """One network on the coefficients c of the training points x: a quadratic fit plus a network for what is left, 10% held
    back for choosing the best step. The loss is the mean chi2 error. Returns a dict of plain tensors and numbers."""
    feat = Features(chol, centre=centre, radius=radius)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    va, tr = perm[:max(20, len(x) // 10)], perm[max(20, len(x) // 10):]
    z, poly = feat(torch.as_tensor(x, device="cuda"))
    y = torch.as_tensor(c, device="cuda")
    beta = torch.linalg.lstsq(poly[tr], y[tr], driver="gels").solution
    res = y - poly @ beta
    scale = res[tr].std(0)
    t, w = (res / scale).float(), (scale ** 2).float()
    torch.manual_seed(seed)
    net = mlp(z.shape[1], c.shape[1], width, depth).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    # a slow start and clipped slopes: without them one network in four stayed on the plateau where it predicts zero (2026-12-14)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * i / steps)))
    best, state = math.inf, None
    zt, tt, zv, tv = z[tr], t[tr], z[va], t[va]
    norm = w.sum()
    for i in range(steps):
        b = torch.randint(len(zt), (min(batch, len(zt)),), device="cuda")
        loss = ((net(zt[b]) - tt[b]) ** 2 @ w).mean() / norm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 100 == 99:
            with torch.no_grad():
                v = float(((net(zv) - tv) ** 2 @ w).mean())
            if v < best:
                best, state = v, {k: a.clone() for k, a in net.state_dict().items()}
    if log:
        print(f"  seed {seed}: mean chi2 of the quadratic fit {float((res[va] ** 2).sum(1).mean()):.3g}, "
              f"with the network {best:.3g}", flush=True)
    return dict(state={k: a.cpu() for k, a in state.items()}, beta=beta.cpu(), scale=scale.cpu(), width=width, depth=depth,
                val_chi2=best, n_in=z.shape[1], n_out=c.shape[1])


class Emulator:
    """Mean of several networks: parameters x (N, 8), double, on the GPU -> coefficients of Targets."""

    def __init__(self, members, chol, device="cuda", centre=CENTRE, radius=RADIUS):
        self.feat = Features(chol, device, centre, radius)
        self.nets = []
        for m in members:
            net = mlp(m["n_in"], m["n_out"], m["width"], m["depth"]).to(device)
            net.load_state_dict(m["state"])
            self.nets.append((net.eval(), m["beta"].to(device), m["scale"].to(device)))

    @torch.no_grad()
    def __call__(self, x, every=False):
        z, poly = self.feat(x)
        out = [poly @ beta + net(z).double() * scale for net, beta, scale in self.nets]
        return torch.stack(out) if every else sum(out) / len(out)


# --------------------------------------------------------------------------------------------------- geometry: BAO + supernovae
PLANCK_TABLE = paths.RESULTS / "stage3" / "camb_zdrag_zstar_planck_recfast.npz"


def recombination_table():
    """z_drag on the grid of fast_theory.Background, with the recombination fit used in stage 3."""
    if not PLANCK_TABLE.exists():
        import camb
        ob, ocb = np.linspace(*TABLE_OMB), np.linspace(*TABLE_OMCB)
        zd, zs = np.zeros((len(ob), len(ocb))), np.zeros((len(ob), len(ocb)))
        for i, b in enumerate(ob):
            for j, cb in enumerate(ocb):
                d = camb.get_background(camb.set_params(H0=67.36, ombh2=b, omch2=cb - b, recfast_approx_model="planck",
                                                        **CAMB_FIXED)).get_derived_params()
                zd[i, j], zs[i, j] = d["zdrag"], d["zstar"]
        PLANCK_TABLE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(PLANCK_TABLE, omb=ob, omcb=ocb, zdrag=zd, zstar=zs)
    return PLANCK_TABLE


class Geometry(wilks.Theory):
    """Whitened BAO and supernova predictions. sn: None, "pantheonplus", "union3", "desy5" or "dovekie".
    Points p = (omega_cb, H0, omega_b, w0, wa), as wilks.Theory with the CMB prior; here the three CMB numbers are left out
    and the supernovae are added. h0(x) inverts theta_MC."""

    def __init__(self, sn=None):
        sim = Simulator(["bao", "cmbprior"] + ([sn] if sn else []), "w0wa")
        sim.bg.table_path, sim.bg._tab = recombination_table(), None
        super().__init__(sim)
        y, rest = self.reduce(sim.observed())
        self.sim, self.rest = sim, float(rest[0])
        self.y = np.delete(y[0], np.s_[-3:])                       # without the compressed CMB numbers

    def _draws(self, rng, n=20_000):
        """Points all over the region where the CMB leaves any likelihood, to find the supernova directions."""
        w0, wa = rng.uniform(-3, 1, 20 * n), rng.uniform(-3, 2, 20 * n)
        k = np.nonzero(w0 + wa < 0)[0][:2 * n]
        w0, wa = np.append(w0[k], np.full(n, -1.0)), np.append(wa[k], np.zeros(n))
        h0 = np.sqrt(0.1424 / rng.uniform(0.15, 0.6, 3 * n)) * 100
        return np.column_stack([rng.uniform(0.132, 0.153, 3 * n), h0, rng.uniform(0.0212, 0.0235, 3 * n), w0, wa])

    def __call__(self, p):
        T, nb = self.T, self.nb
        dc, dh = self._distances(p)
        dm = dc[:, :nb]
        rd, _ = self._early(p, dc[:, -1:])
        d = torch.where(T["is_dm"], dm, torch.where(T["is_dh"], dh, (dm ** 2 * dh * T["z"]) ** (1 / 3)))
        out = [(d / rd) @ T["wb"].T]
        if self.ks:
            out.append((torch.log(dc[:, nb:-1]) - T["mid"]) @ T["a"].T)
        return torch.cat(out, 1)

    def theta_mc(self, p):
        """CosmoMC's approximation to 100 theta_*: the fit of Hu & Sugiyama for z_*, and R = 30000 a omega_b."""
        T, u, ob = self.T, self._unpack(p), p[:, 2:3]
        om = u[1] + OMNU
        z = (1048 * (1 + 0.00124 * ob ** -0.738)
             * (1 + 0.0783 * ob ** -0.238 / (1 + 39.5 * ob ** 0.763) * om ** (0.560 / (1 + 21.1 * ob ** 1.81))))
        a = torch.exp(T["x"])
        dc_lo = ((C_KMS / 100 * a / torch.sqrt(self._a4e2(a, T["x"], T["nu_x"], *u))) @ T["w"].T)[:, -1:]

        def c_over_a2h(a):
            lna = torch.log(a)
            s = (lna - self.lna0) / self.dlna
            i = s.detach().floor().clamp(0, len(T["nu"]) - 2).long()
            nu = T["nu"][i] + (s - i) * (T["nu"][i + 1] - T["nu"][i])
            return C_KMS / 100 / torch.sqrt(self._a4e2(a, lna, nu, *u))
        a1, a0 = 1 / (1 + z), 1e-8
        an = a0 + (a1 - a0) * T["g"]
        rs = (a1 - a0) * ((c_over_a2h(an) / torch.sqrt(3 * (1 + 3e4 * an * ob))) @ T["gw"])[:, None]
        r0, r1 = torch.sqrt(a1), math.exp(self.x_lo / 2)
        r = r0 + (r1 - r0) * T["g"]
        dm = dc_lo + (r1 - r0) * ((2 * r * c_over_a2h(r * r)) @ T["gw"])[:, None]
        return 100 * (rs / dm)[:, 0]

    def points(self, x, steps=None):
        """Parameters x (NAMES) -> p, solving theta_MC for H0 by Newton's method in ln H0, from a cubic polynomial as first guess if
        learn_guess has been called (then 3 steps are enough), otherwise from 67 km/s/Mpc."""
        ob, ocb, theta, w0, wa = x[:, 0], x[:, 0] + x[:, 1], x[:, 2], x[:, 6], x[:, 7]
        if getattr(self, "guess", None) is None:
            lnh, steps = torch.full_like(ob, math.log(67.0)), steps or 8
        else:
            lnh, steps = (self._cubic(x) @ self.guess[2]).clamp(math.log(40.0), math.log(95.0)), steps or 3
        for _ in range(steps):
            e = 1e-5
            p = torch.stack([ocb, torch.exp(lnh), ob, w0, wa], 1)
            q = torch.stack([ocb, torch.exp(lnh + e), ob, w0, wa], 1)
            t = self.theta_mc(p)
            slope = (self.theta_mc(q) - t) / e
            lnh = (lnh + ((theta - t) / slope).clamp(-0.3, 0.3)).clamp(math.log(20.0), math.log(100.0))
        return torch.stack([ocb, torch.exp(lnh), ob, w0, wa], 1)

    def _cubic(self, x):
        u = (torch.stack([x[:, 0], x[:, 0] + x[:, 1], x[:, 2], x[:, 6], x[:, 7]], 1) - self.guess[0]) / self.guess[1]
        cols = [torch.ones_like(u[:, 0])]
        for d in (1, 2, 3):
            cols += [torch.stack([u[:, i] for i in c]).prod(0) for c in itertools.combinations_with_replacement(range(5), d)]
        return torch.stack(cols, 1)

    def learn_guess(self, x):
        """Fit the first guess of points() to the exact solutions at the points x (N, 8)."""
        self.guess = None
        lnh = torch.log(self.points(x, 12)[:, 1])
        v = torch.stack([x[:, 0], x[:, 0] + x[:, 1], x[:, 2], x[:, 6], x[:, 7]], 1)
        self.guess = [v.mean(0), v.std(0), None]
        self.guess[2] = torch.linalg.lstsq(self._cubic(x), lnh[:, None], driver="gels").solution[:, 0]

    def chi2(self, p):
        """chi2 of the BAO numbers and of the supernovae."""
        r = self(p) - torch.as_tensor(self.y, device=p.device, dtype=p.dtype)
        c = r ** 2
        return c[:, :self.nb].sum(1), c[:, self.nb:].sum(1) + self.rest


# ------------------------------------------------------------------------------------------------------- everything together
class FullLike:
    """ln L of one CMB data set + DESI BAO + (optionally) supernovae, for many points at once on the GPU.
    pack: what scripts/76 saves. x (N, 8) as NAMES, nu (N, 9) as NUISANCE, both double.
    which: "desi" or "ong"; or "a.b" for CamSpec of data set a with the lensing data of b, where b may be "none"."""

    def __init__(self, pack, which, sn=None, device="cuda", bao=True):
        which, self.lens_set = which.split(".") if "." in which else (which, which)
        self.which, self.sn, self.device = which, sn, device
        self.em = Emulator(pack["members"], pack["chol"], device, pack.get("centre", CENTRE), pack.get("radius", RADIUS))
        self.red = Reduced(pack["red"][which], device)
        if self.lens_set not in (which, "none"):
            self.red.t["lens_t0"] = torch.as_tensor(pack["red"][self.lens_set]["lens_t0"], device=device)
        self.geo = Geometry(sn).to(device) if bao else None
        if bao:
            self.geo.learn_guess(self._spread(pack))
        self.slices, i = {}, 0
        self.basis = {}
        for k, (m, w) in pack["basis"].items():
            self.slices[k] = slice(i, i + len(w))
            i += len(w)
            self.basis[k] = tuple(torch.as_tensor(v, device=device) for v in (m, w))
        self.ref = torch.as_tensor(pack["ref"], device=device)
        self.stt, self.see = (torch.as_tensor(v, device=device) for v in sigma_low(pack["ref"]))
        self.proj = pack.get("proj")

    def _spread(self, pack, n=20_000):
        """Points all over the region of the networks."""
        rng = np.random.default_rng(0)
        z = rng.standard_normal((n, 6))
        z *= (pack.get("radius", RADIUS) * rng.random(n) ** (1 / 3) / np.linalg.norm(z, axis=1))[:, None]
        (a0, a1), (b0, b1) = W_BOX
        x = np.column_stack([pack.get("centre", CENTRE) + z @ pack["chol"].T, rng.uniform(a0, a1, n), rng.uniform(b0, b1, n)])
        return torch.as_tensor(x[x[:, 6] + x[:, 7] < W_CUT], device=self.device)

    def encode(self, x, y):
        """Coefficients of true spectra y (N, 5, LMAX + 1) at x: the likelihood of CAMB itself, up to what the basis leaves out
        (below 0.002 noise units per group)."""
        x, y = np.atleast_2d(x), np.asarray(y, dtype=float).reshape(-1, 5, LMAX + 1)
        stt, see = sigma_low(ref := self.ref.cpu().numpy())
        out = []
        for k, (m, w) in self.basis.items():
            m, w = m.cpu().numpy(), w.cpu().numpy()
            if k == "high":
                a, b = self.proj[k]
                out.append((stack(y) / amplitude(x)[:, None]) @ a - b)
            elif k == "lowtt":
                out.append((np.log(y[:, TT, 2:30] / ref[TT, 2:30]) / stt - m) @ w.T)
            elif k == "lowee":
                out.append(((np.sqrt(y[:, EE, 2:30] / np.exp(x[:, 4:5] - 3.044)) - np.sqrt(ref[EE, 2:30])) / see - m) @ w.T)
            else:
                a, b = self.proj[k]
                out.append(np.einsum("ksl,nsl->nk", a, y) - b)
        return torch.as_tensor(np.concatenate(out, 1), device=self.device)

    def low(self, c, x):
        """D_l^TT and D_l^EE for l = 2-29."""
        def dec(k):
            m, w = self.basis[k]
            return c[:, self.slices[k]] @ w + m
        tt = self.ref[TT, 2:30] * torch.exp(dec("lowtt") * self.stt)
        ee = (dec("lowee") * self.see + torch.sqrt(self.ref[EE, 2:30])) ** 2 * torch.exp(x[:, 4:5] - 3.044)
        return tt, ee

    def lens_vectors(self, c):
        def dec(k):
            m, w = self.basis[k]
            return c[:, self.slices[k]] @ w + m
        return (dec("u_desi"), None) if self.lens_set == "desi" else (dec("u_ong"), dec("v_ong"))

    def cmb_terms(self, x, nu, c=None, smooth=False):
        c = self.em(x) if c is None else c
        a = nu[:, 8]
        s = (torch.exp(x[:, 4] - 2 * x[:, 5]) / 18.8)[:, None]
        tt, ee = self.low(c, x)
        q = torch.cat([s, s * c[:, self.slices["high"]]], 1)
        out = {"lowTT": self.red.low_tt(tt, a), "lowEE": self.red.low_ee(ee, a, smooth), "highl": self.red.high(q, nu)}
        if self.lens_set != "none":
            out["lensing"] = self.red.lens(*self.lens_vectors(c), a)
        return out

    def terms(self, x, nu, p=None, c=None, smooth=False):
        """ln L of every likelihood. p: points of Geometry, c: coefficients, if known already."""
        out = self.cmb_terms(x, nu, c, smooth)
        if self.geo is not None:
            p = self.geo.points(x) if p is None else p
            bao, sn = self.geo.chi2(p)
            out["bao"] = -0.5 * bao
            if self.sn:
                out["sn"] = -0.5 * sn
        return out

    def __call__(self, x, nu):
        v = sum(self.terms(x, nu).values())
        return torch.where(torch.isfinite(v), v, -math.inf)
