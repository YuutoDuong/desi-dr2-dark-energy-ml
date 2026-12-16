"""Where things are: ROOT is this repository, and every script builds its paths from these names.

The four folders the scripts write into are made here if they do not exist yet.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
PACKAGES = DATA_RAW / "cobaya_packages"          # Cobaya's packages_path
BAO_DATA = PACKAGES / "data" / "bao_data"        # bao_data v2.6 layout
SN_DATA = PACKAGES / "data" / "sn_data"          # sn_data v1.8 layout
DES_REPO = DATA_RAW / "des_sn5yr"                # files from des-science/DES-SN5YR (comparison only)
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
TMP = ROOT / "tmp"

for _folder in (RESULTS, LOGS, TMP, ROOT / "data" / "sims"):
    _folder.mkdir(parents=True, exist_ok=True)
