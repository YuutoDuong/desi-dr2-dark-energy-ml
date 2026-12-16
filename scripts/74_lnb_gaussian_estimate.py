"""Stage 3 sizing: what ln B should DESI's own CMB data give? A rough estimate from published numbers only.

Ong, Yallup and Handley's ln B for the rows with the full CMB use other CMB data than DESI (2021 CamSpec and the Planck
2018 lensing in place of PR4 CamSpec and Planck + ACT lensing; arXiv 2603.05472, Table 1). With a Gaussian posterior
  ln B = -dchi2 / 2 + ln(2 pi sqrt(det C) / A),
C being the covariance of (w0, wa) and A = 20 the area of DESI's uniform prior. C comes from DESI's public chain.covmat
files (about 7 kB of text each, read online, not saved) and dchi2 from DESI DR2's Table 6 (our own value where we have
one). The four rows whose exact ln B we know from stages 1 and 2c test the approximation.

Writes results/stage3/lnb_gaussian_estimate.json. These numbers are an expectation, not a threshold, and no network sees
them. Run: python -I scripts/74_lnb_gaussian_estimate.py
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import paths  # noqa: E402

BASE = "https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/cobaya/base_w_wa/"
CMB = "planck2018-lowl-TT-clik_planck2018-lowl-EE-clik_planck-NPIPE-highl-CamSpec-TTTEEE_planck-act-dr6-lensing"
ROWS = [  # label, folder, dchi2, ln B known exactly, ln B of Ong et al., their CMB data differ from DESI's
    ("DESI + CMB prior", "desi-bao-all_CMB-compressed-theta-ombh2-ombch2", -8.03, -0.62, None, False),
    ("DESI + Pantheon+", "desi-bao-all_pantheonplus", -4.90, -2.80, -2.77, False),
    ("DESI + Union3", "desi-bao-all_union3", -10.07, 0.23, 0.25, False),
    ("DESI + DES-SN5YR", "desi-bao-all_desy5sn", -13.58, 1.53, 1.56, False),
    ("DESI + CMB, no lensing", f"desi-bao-all_{CMB.removesuffix('_planck-act-dr6-lensing')}", -9.7, None, -0.38, True),
    ("DESI + CMB", f"desi-bao-all_{CMB}", -12.5, None, -0.57, True),
    ("DESI + CMB + Pantheon+", f"desi-bao-all_pantheonplus_{CMB}", -10.7, None, -1.70, True),
    ("DESI + CMB + Union3", f"desi-bao-all_union3_{CMB}", -17.4, None, 1.37, True),
    ("DESI + CMB + DES-SN5YR", f"desi-bao-all_desy5sn_{CMB}", -21.0, None, 3.32, True),
]


def covariance(folder):
    with urllib.request.urlopen(f"{BASE}{folder}/chain.covmat", timeout=60) as r:
        lines = r.read().decode().splitlines()
    names = lines[0].lstrip("#").split()
    m = np.array([[float(v) for v in line.split()] for line in lines[1:] if line.strip()])
    i = [names.index("w"), names.index("wa")]
    return m[np.ix_(i, i)]


out = []
for label, folder, dchi2, exact, ong, other in ROWS:
    c = covariance(folder)
    s = np.sqrt(np.diag(c))
    est = float(-dchi2 / 2 + np.log(2 * np.pi * np.sqrt(np.linalg.det(c)) / 20))
    out.append(dict(row=label, dchi2=dchi2, sigma_w0=float(s[0]), sigma_wa=float(s[1]), rho=float(c[0, 1] / s[0] / s[1]),
                    estimate=est, exact=exact, ong=ong, ong_uses_other_cmb_data=other))
    print(f"{label:24s} dchi2 {dchi2:7.2f}  estimate {est:+.2f}  " + (f"exact {exact:+.2f}  " if exact is not None else "")
          + (f"Ong et al. {ong:+.2f}{' (other CMB data)' if other else ''}" if ong is not None else ""))
f = paths.RESULTS / "stage3" / "lnb_gaussian_estimate.json"
f.parent.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print("wrote", f)
