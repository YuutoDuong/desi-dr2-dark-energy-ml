"""Many CAMB runs side by side (stage 3). Each worker process gets its own share of the processor's threads; scripts/70 found
three processes of four threads to be the fastest split on the laptop used here. Standard settings: cmb_full.camb_params."""
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROCESSES, THREADS = 3, 4


def _run(job):
    """One parameter point: (spectra (5, LMAX + 1), H0, r_d, D_A(z_da), H(z_h)), or None if CAMB has no solution there."""
    x, z_da, z_h, dtype = job
    from camb.baseconfig import CAMBError

    from desi_lik import cmb_full as cf
    try:
        pars = cf.camb_params(x)
        y, r = cf.spectra(pars)
    except CAMBError:                                              # no H0 in 20-100, or a trial universe collapses
        return None
    out = [y.astype(dtype), pars.H0, r.get_derived_params()["rdrag"]]
    out.append(r.angular_diameter_distance(z_da) if z_da is not None else None)
    out.append(r.hubble_parameter(z_h) if z_h is not None else None)
    return tuple(out)


def run(points, z_da=None, z_h=None, dtype=np.float64, processes=PROCESSES, threads=THREADS, report=500, label=""):
    """Yields (index, result) in order."""
    before = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = str(threads)                   # read by the new processes, not by this one
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as pool:
            for i, r in enumerate(pool.map(_run, ((np.asarray(x), z_da, z_h, dtype) for x in points), chunksize=1)):
                if report and (i + 1) % report == 0:
                    s = time.perf_counter() - t0
                    print(f"{label} {i + 1}/{len(points)} CAMB runs, {3600 * (i + 1) / s:.0f} per hour", flush=True)
                yield i, r
    finally:
        if before is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = before
