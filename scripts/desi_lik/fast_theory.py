"""Fast flat-w0waCDM background for this project (stage 1b), replacing CAMB in nested sampling and in the
stage 2 simulator. Two parts:

- Background: H(z), D_A(z), r_d and theta_*, vectorised over many parameter points. The photon,
  massless-neutrino and massive-neutrino (one state, 0.06 eV, N_eff = 3.044) densities are read once from
  CAMB, so the radiation treatment is CAMB's own. Dark energy: rho_DE(a) = rho_DE0 a^(-3(1+w0+wa))
  exp(-3 wa (1-a)) (CPL; CAMB's PPF has the same background). The drag and recombination redshifts z_d
  and z_* come from CAMB, tabulated on an (omega_b, omega_cb) grid (they depend on the early universe
  only, so the table is exact up to dark energy at z ~ 1000, which matters only near w0 + wa = 0).
- FastBG: a Cobaya Theory providing the same quantities as Cobaya's CAMB wrapper ('angular_diameter_distance',
  'Hubble', and the derived 'rdrag', 'thetastar' = 100 theta_*, 'zdrag', 'zstar'), so the official BAO and
  supernova likelihood code runs unchanged on top of it. Points with w0 + wa >= 0 are rejected, as CAMB does.
Validated against CAMB by scripts/20_validate_fast_bg.py.
"""
import numpy as np
from cobaya.theory import Theory
from scipy.integrate import cumulative_simpson
from scipy.interpolate import RectBivariateSpline

C_KMS = 299792.458
MNU, NNU = 0.06, 3.044
CAMB_FIXED = dict(mnu=MNU, nnu=NNU, num_massive_neutrinos=1, omk=0.0, tau=0.0544, As=2.0821789e-9,
                  ns=0.9649, dark_energy_model="ppf", bbn_predictor="PArthENoPE_880.2_standard.dat")
# (omega_b, omega_cb) region of the z_d / z_* table: about +-15 sigma around DESI's compressed CMB prior.
# Outside it the CMB prior is > 100 in chi2, so clamping there changes nothing that matters.
TABLE_OMB = (0.0200, 0.0245, 31)
TABLE_OMCB = (0.125, 0.160, 31)


def _lagrange4(grid, x):
    """Indices (len(x), 4) and weights of 4-point Lagrange interpolation on a uniform grid."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    h = grid[1] - grid[0]
    i0 = np.clip(np.floor((x - grid[0]) / h).astype(int) - 1, 0, len(grid) - 4)
    idx = i0[:, None] + np.arange(4)[None, :]
    xn = grid[idx]
    w = np.ones((len(x), 4))
    for j in range(4):
        for m in range(4):
            if m != j:
                w[:, j] *= (x - xn[:, m]) / (xn[:, j] - xn[:, m])
    return idx, w


class Background:
    def __init__(self, table_path=None, n_late=2001, n_full=12001):
        import camb
        pars = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.12, **CAMB_FIXED)
        res = camb.get_background(pars, no_thermo=True)
        conv = 1.0 / (3.0 * (100.0 / C_KMS) ** 2)    # 8 pi G a^4 rho [Mpc^-2]  ->  omega * a^4
        self.lna_full = np.linspace(np.log(1e-9), 0.0, n_full)
        self.lna_late = np.linspace(np.log(1.0 / 3.6), 0.0, n_late)   # down to z = 2.6
        d = res.get_background_densities(np.exp(self.lna_full), vars=["photon", "neutrino", "nu"])
        self.om_rad = float((d["photon"][-1] + d["neutrino"][-1]) * conv)   # photons + massless nu
        self.om_gamma = float(d["photon"][-1] * conv)
        self.nu_a4_full = d["nu"] * conv                 # omega_nu,massive(a) * a^4
        self.om_nu0 = float(self.nu_a4_full[-1])
        self.nu_a4_late = np.interp(self.lna_late, self.lna_full, self.nu_a4_full)
        self._tab = None
        self.table_path = table_path

    # --- tables of z_d and z_* from CAMB -------------------------------------------------------------
    def build_table(self):
        import camb
        ob = np.linspace(*TABLE_OMB)
        ocb = np.linspace(*TABLE_OMCB)
        zd = np.zeros((len(ob), len(ocb)))
        zs = np.zeros_like(zd)
        for i, b in enumerate(ob):
            for j, cb in enumerate(ocb):
                p = camb.set_params(H0=67.36, ombh2=b, omch2=cb - b, **CAMB_FIXED)
                der = camb.get_background(p).get_derived_params()
                zd[i, j], zs[i, j] = der["zdrag"], der["zstar"]
        return ob, ocb, zd, zs

    def _tables(self):
        if self._tab is None:
            if self.table_path is not None and self.table_path.exists():
                t = np.load(self.table_path)
                ob, ocb, zd, zs = t["omb"], t["omcb"], t["zdrag"], t["zstar"]
            else:
                ob, ocb, zd, zs = self.build_table()
                if self.table_path is not None:
                    self.table_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(self.table_path, omb=ob, omcb=ocb, zdrag=zd, zstar=zs)
            self._tab = (ob, ocb, RectBivariateSpline(ob, ocb, zd, kx=3, ky=3),
                         RectBivariateSpline(ob, ocb, zs, kx=3, ky=3))
        return self._tab

    def z_drag_star(self, omb, omcb):
        ob, ocb, szd, szs = self._tables()
        b = np.clip(omb, ob[0], ob[-1])
        cb = np.clip(omcb, ocb[0], ocb[-1])
        return szd(b, cb, grid=False), szs(b, cb, grid=False)

    # --- background ----------------------------------------------------------------------------------
    def hubble_on(self, lna, h, omcb, w0, wa, nu_a4):
        """H [km/s/Mpc] on a ln a grid; parameters are arrays of shape (N, 1)."""
        a = np.exp(lna)[None, :]
        om_de0 = h ** 2 - omcb - self.om_rad - self.om_nu0
        f_de = a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))
        e2 = omcb / a ** 3 + (self.om_rad + nu_a4[None, :]) / a ** 4 + om_de0 * f_de
        return 100.0 * np.sqrt(e2)

    def hubble_at(self, z, h, omcb, w0, wa):
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        nu = np.interp(np.log(a), self.lna_full, self.nu_a4_full)
        return self.hubble_on(np.log(a), h, omcb, w0, wa, nu)

    def compute(self, h, omb, omc, w0, wa, z_da=(), z_h=(), early=False):
        """Vectorised over N points (1-d arrays or scalars). Returns a dict with
        'DA' (N, len(z_da)) [Mpc], 'H' (N, len(z_h)) [km/s/Mpc], and with early=True also
        'rdrag' [Mpc], 'thetastar' (100 theta_*), 'zdrag', 'zstar' (N,)."""
        h, omb, omc, w0, wa = (np.atleast_1d(np.asarray(v, dtype=float))[:, None] for v in (h, omb, omc, w0, wa))
        omcb = omb + omc
        out = {}
        z_da = np.atleast_1d(np.asarray(z_da, dtype=float))
        if early:
            lna, nu = self.lna_full, self.nu_a4_full
        else:
            lna, nu = self.lna_late, self.nu_a4_late
        hub = self.hubble_on(lna, h, omcb, w0, wa, nu)
        a = np.exp(lna)[None, :]
        integrand = C_KMS / (a * hub)                         # d D_C / d ln a  [Mpc]
        cum = cumulative_simpson(integrand, x=lna, axis=1, initial=0.0)
        dc_grid = cum[:, -1:] - cum                           # D_C(a) = int_a^1
        if len(z_da):
            idx, wts = _lagrange4(lna, np.log(1.0 / (1.0 + z_da)))
            dc = np.einsum("nij,ij->ni", dc_grid[:, idx], wts)
            out["DA"] = dc / (1.0 + z_da)[None, :]
        if len(z_h):
            out["H"] = self.hubble_at(z_h, h, omcb, w0, wa)
        if early:
            zd, zs = self.z_drag_star(omb[:, 0], omcb[:, 0])
            r = 3.0 * omb * a / (4.0 * self.om_gamma)
            cs_int = integrand / np.sqrt(3.0 * (1.0 + r))      # d r_s / d ln a
            rs_grid = cumulative_simpson(cs_int, x=lna, axis=1, initial=0.0)
            res = {}
            for name, zz in (("drag", zd), ("star", zs)):
                idx, wts = _lagrange4(lna, np.log(1.0 / (1.0 + zz)))
                rows = np.arange(len(zz))[:, None]
                res[name] = ((rs_grid[rows, idx] * wts).sum(1), (dc_grid[rows, idx] * wts).sum(1))
            out["rdrag"] = res["drag"][0]
            out["thetastar"] = 100.0 * res["star"][0] / res["star"][1]
            out["zdrag"], out["zstar"] = zd, zs
        return out


class FastBG(Theory):
    """Cobaya theory with the interface of Cobaya's CAMB wrapper for background quantities."""
    table_path = None   # set from the yaml/info: path to the z_d/z_* table (.npz)

    def initialize(self):
        from pathlib import Path
        self.bg = Background(table_path=Path(self.table_path) if self.table_path else None)
        self._z = {"angular_diameter_distance": np.zeros(0), "Hubble": np.zeros(0)}
        self._early = False

    def get_can_support_params(self):
        return ["As", "ns", "tau", "H0", "ombh2", "omch2", "mnu", "nnu", "w", "wa", "omk"]

    def get_can_provide(self):
        return ["angular_diameter_distance", "Hubble"]

    def get_can_provide_params(self):
        return ["rdrag", "thetastar", "zdrag", "zstar"]

    def must_provide(self, **requirements):
        for k, v in requirements.items():
            if k in self._z:
                self._z[k] = np.unique(np.concatenate([self._z[k], np.atleast_1d(v["z"])]))
            elif k in ("rdrag", "thetastar", "zdrag", "zstar"):
                self._early = True
        return {}

    def calculate(self, state, want_derived=True, **p):
        if abs(p["mnu"] - MNU) > 1e-12 or abs(p["nnu"] - NNU) > 1e-12 or p["omk"] != 0:
            raise ValueError("FastBG supports only mnu=0.06, nnu=3.044, omk=0")
        if p["w"] + p["wa"] >= 0 or p["omch2"] < 0:      # CAMB rejects these points too
            return False
        r = self.bg.compute(p["H0"] / 100.0, p["ombh2"], p["omch2"], p["w"], p["wa"],
                            z_da=self._z["angular_diameter_distance"], z_h=self._z["Hubble"],
                            early=self._early)
        state["DA"] = r["DA"][0] if "DA" in r else None
        state["H"] = r["H"][0] if "H" in r else None
        state["derived"] = ({k: float(r[k][0]) for k in ("rdrag", "thetastar", "zdrag", "zstar")}
                            if self._early else {})
        return True

    def _lookup(self, key, z):
        grid = self._z[key]
        z = np.atleast_1d(np.asarray(z, dtype=float))
        i = np.searchsorted(grid, z)
        if np.any(i >= len(grid)) or np.any(np.abs(grid[np.minimum(i, len(grid) - 1)] - z) > 1e-12):
            raise ValueError(f"{key} requested at a redshift that was not announced")
        return i

    def get_angular_diameter_distance(self, z):
        return self.current_state["DA"][self._lookup("angular_diameter_distance", z)]

    def get_Hubble(self, z, units="km/s/Mpc"):
        h = self.current_state["H"][self._lookup("Hubble", z)]
        if units == "km/s/Mpc":
            return h
        if units == "1/Mpc":
            return h / C_KMS
        raise ValueError(units)
