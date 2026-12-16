#!/bin/bash
# Stage 0: create a venv (~/desienv, or the folder in $VENV) and install the pinned packages. Run:
#   bash scripts/00_setup_env.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$HOME/desienv}"
if [ -e "$VENV" ]; then echo "$VENV exists already; not touching it" >&2; exit 1; fi

python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$ROOT/requirements.txt"
"$VENV/bin/pip" freeze > "$ROOT/requirements.installed.txt"

"$VENV/bin/python" - <<'EOF'
import importlib.metadata as md
import torch
for p in ["cobaya", "camb", "getdist", "zuko", "nautilus-sampler", "dynesty", "iminuit", "torch", "numpy", "scipy"]:
    print(f"{p:18s} {md.version(p)}")
print("CUDA", torch.cuda.is_available(), torch.version.cuda,
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
echo "setup done"
