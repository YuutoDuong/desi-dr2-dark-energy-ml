"""Stage 3 sizing, no downloads: how long do the two expensive pieces of a full-CMB analysis take on the laptop used here?

1. CAMB spectra at the accuracy settings of DESI's own runs (chain.input.yaml of
   cobaya/base_w_wa/desi-bao-all_planck2018-lowl-TT-clik_..._planck-act-dr6-lensing, read 2026-12-14),
   for several numbers of threads and of parallel processes.
2. The CamSpec chi-square, a 9915 x 9915 matrix product (143x143 TT 30-2000, 143x217 and 217x217 TT 500-2500,
   TE and EE 30-2000), with a made-up matrix of that size: Cobaya's routine on the CPU, and batches on the GPU.

Writes results/stage3/timing.json. Run:
  python -I scripts/70_stage3_timing.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

N_CAMSPEC = 1971 + 2 * 2001 + 2 * 1971

# "desi": DESI's settings as CAMB 2 wants them. DESI ran CAMB 1.5.4 with lens_margin=1250, which CAMB 2 replaced by
# lens_output_margin (default 200): it now extends the lensing integrals beyond lmax by itself (arXiv 2607.14854).
SETTINGS = {
    "desi": dict(lmax=4000, lens_potential_accuracy=4),
    "desi_margin1250": dict(lmax=4000, lens_output_margin=1250, lens_potential_accuracy=4),
    "lmax3000": dict(lmax=3000, lens_potential_accuracy=4),
}
# Centre: DESI's published best fit for DESI + CMB in w0waCDM; half-widths about 6 sigma of Planck, wide in w0 and wa
CENTRE = dict(ombh2=0.02222, omch2=0.1190, theta=1.0409, ns=0.9650, logA=3.040, tau=0.0550, w=-0.75, wa=-1.0)
HALF = dict(ombh2=0.0009, omch2=0.0070, theta=0.0018, ns=0.0250, logA=0.080, tau=0.0350, w=0.75, wa=2.0)


def draw(rng, n):
    """n random points of the box with w0 + wa < -0.1."""
    out = []
    while len(out) < n:
        p = {k: CENTRE[k] + HALF[k] * rng.uniform(-1, 1) for k in CENTRE}
        if p["w"] + p["wa"] < -0.1:
            out.append(p)
    return out


def camb_params(p, setting):
    """As DESI's runs: theta_MC sampled, PPF dark energy, one neutrino of 0.06 eV, HMcode 2016."""
    import camb
    import numpy as np
    s = SETTINGS[setting]
    return camb.set_params(
        ombh2=p["ombh2"], omch2=p["omch2"], cosmomc_theta=p["theta"] / 100, theta_H0_range=[20, 100], H0=None,
        mnu=0.06, nnu=3.044, num_massive_neutrinos=1, omk=0, tau=p["tau"], As=1e-10 * np.exp(p["logA"]), ns=p["ns"],
        bbn_predictor="PArthENoPE_880.2_standard.dat", dark_energy_model="ppf", w=p["w"], wa=p["wa"],
        halofit_version="mead2016", NonLinear="NonLinear_both",
        AccuracyBoost=1, lSampleBoost=1, lAccuracyBoost=1, **s)


def spectra(p, setting):
    import camb
    r = camb.get_results(camb_params(p, setting))
    lmax = SETTINGS[setting]["lmax"]
    return r.get_total_cls(lmax=lmax, CMB_unit="muK"), r.get_lens_potential_cls(lmax=lmax)[:, 0]


def allowed(p, setting):
    """False where no H0 in DESI's range 20-100 gives this theta_MC (their prior excludes such points too)."""
    from camb.baseconfig import CAMBParamRangeError
    try:
        camb_params(p, setting)
        return True
    except CAMBParamRangeError:
        return False


def worker(setting, n, seed):
    import numpy as np
    pts = [p for p in draw(np.random.default_rng(seed), 4 * (n + 1)) if allowed(p, setting)][:n + 1]
    assert len(pts) == n + 1
    spectra(pts[0], setting)                      # warm-up, not counted
    print("ready", flush=True)
    sys.stdin.readline()
    t = []
    for p in pts[1:]:
        t0 = time.perf_counter()
        spectra(p, setting)
        t.append(time.perf_counter() - t0)
    print(json.dumps(t), flush=True)


def run(setting, procs, threads, n):
    """Start procs workers with threads threads each, let them begin together, return the timings."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    ws = [subprocess.Popen([sys.executable, "-I", __file__, "worker", setting, str(n), str(100 * procs + i)],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) for i in range(procs)]
    for w in ws:
        assert w.stdout.readline().strip() == "ready"
    t0 = time.perf_counter()
    for w in ws:
        w.stdin.write("go\n")
        w.stdin.flush()
    times = [json.loads(w.stdout.readline()) for w in ws]
    wall = time.perf_counter() - t0
    for w in ws:
        w.wait()
    flat = [x for t in times for x in t]
    out = dict(setting=setting, processes=procs, threads=threads, spectra=len(flat), wall_s=wall,
               mean_s=sum(flat) / len(flat), max_s=max(flat), spectra_per_hour=3600 * len(flat) / wall)
    print(f"{setting:17s} {procs:2d} x {threads:2d} threads: {out['mean_s']:6.2f} s each, "
          f"{out['spectra_per_hour']:6.0f} per hour", flush=True)
    return out


def chi_square():
    import camb
    import numpy as np
    import torch
    from camb.mathutils import chi_squared
    rng = np.random.default_rng(1)
    a = rng.standard_normal((N_CAMSPEC, N_CAMSPEC))
    a += a.T
    d = rng.standard_normal(N_CAMSPEC)
    out = dict(n=N_CAMSPEC)
    chi_squared(a, d)
    t0 = time.perf_counter()
    for _ in range(20):
        chi_squared(a, d)
    out["cpu_ms"] = 1e3 * (time.perf_counter() - t0) / 20
    out["cpu_threads"] = camb.config.ThreadNum or os.cpu_count()
    m = torch.tensor(a, dtype=torch.float32, device="cuda")
    for b in (64, 256, 1024):
        x = torch.randn(b, N_CAMSPEC, device="cuda")
        ((x @ m) * x).sum(1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            ((x @ m) * x).sum(1)
        torch.cuda.synchronize()
        out[f"gpu_batch{b}_ms_each"] = 1e3 * (time.perf_counter() - t0) / 10 / b
    out["gpu_memory_GB"] = torch.cuda.max_memory_allocated() / 1e9
    return out


def main():
    out = {"camb": [], "chi_square": chi_square()}
    print(out["chi_square"], flush=True)
    for setting, procs, threads, n in [
            ("desi", 1, 1, 2), ("desi", 1, 2, 3), ("desi", 1, 3, 3), ("desi", 1, 6, 4), ("desi", 1, 12, 4),
            ("desi", 12, 1, 2), ("desi", 6, 2, 3), ("desi", 6, 1, 3), ("desi", 4, 3, 4), ("desi", 3, 4, 4),
            ("desi_margin1250", 6, 2, 3), ("lmax3000", 6, 2, 3)]:
        out["camb"].append(run(setting, procs, threads, n))
    f = paths.RESULTS / "stage3" / "timing.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("wrote", f)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
