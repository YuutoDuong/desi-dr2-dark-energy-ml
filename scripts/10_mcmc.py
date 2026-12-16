"""Stage 1: one Cobaya MCMC chain with DESI's settings, for one model and data combination.

Usage:
  OMP_NUM_THREADS=1 python -I scripts/10_mcmc.py <lcdm|w0wa> <data,comma> <chain number> [camb|fast]
Writes results/stage1/<model>/<data>/run<n>/chain.* (Cobaya output) and resumes if they exist.
Cobaya's single-process convergence test splits the chain in 4 (Rminus1_single_split); the 4 chains
are compared with each other afterwards in 13_compare_row.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cobaya.run import run  # noqa: E402

import paths  # noqa: E402
from desi_setup import MCMC, make_info  # noqa: E402


def main():
    model, data, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
    theory = sys.argv[4] if len(sys.argv) > 4 else "camb"
    info = make_info(model, data, theory=theory)
    out = paths.RESULTS / "stage1" / model / "_".join(data) / f"run{n}"
    out.mkdir(parents=True, exist_ok=True)
    info["output"] = str(out / "chain")
    info["sampler"] = {"mcmc": dict(MCMC, seed=1000 + n)}
    info["resume"] = True
    run(info)


if __name__ == "__main__":
    main()
