"""The folders of the repository, from scripts/paths.py of the main code, which also goes on the import path."""
import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.append(str(SCRIPTS))
_s = importlib.util.spec_from_file_location("main_paths", SCRIPTS / "paths.py")
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if k.isupper()})
