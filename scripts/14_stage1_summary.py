"""Stage 1 summary: every recreated row against the published numbers, in one file.

Usage: python -I scripts/14_stage1_summary.py
Reads results/stage1/row_*.json (written by 13_compare_row.py) and writes results/stage1/summary.md.
Rows that have not run yet are skipped.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

_spec = importlib.util.spec_from_file_location("compare_row", HERE / "13_compare_row.py")
_compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_compare)
TARGETS = _compare.TARGETS
_spec = importlib.util.spec_from_file_location("smoke", HERE / "01_smoke_test.py")
_smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smoke)
# DESI's own iminuit chi2_MAP (sum of its likelihood terms), from bestfit.minimum.txt via 01_smoke_test.py
DESI_CHI2 = {(m, "_".join(d)): sum(terms.values()) for m, d, _, terms in _smoke.DESI_BEST}

ROWS = {"bao": "DESI", "bao_cmbprior": "DESI + CMB prior", "bao_pantheonplus": "DESI + Pantheon+",
        "bao_union3": "DESI + Union3", "bao_desy5": "DESI + DES-SN5YR", "bao_dovekie": "DESI + DES-Dovekie"}
PNAME = {"omm": "Ωm", "hrdrag": "h·r_d", "H0": "H0", "ombh2": "ωb", "w": "w0", "wa": "wa"}
MINUS = "−"


def num(x, d):
    s = f"{x:.{d}f}"
    return s.replace("-", MINUS)


def interval(mean, ep, em):
    """Value with 68% errors, rounded so the smaller error keeps two significant digits."""
    d = max(0, 1 - math.floor(math.log10(min(ep, em))))
    a, b = num(ep, d), num(em, d)
    return f"{num(mean, d)} ± {a}" if a == b else f"{num(mean, d)} (+{a} {MINUS}{b})"


def paper_interval(t):
    return interval(*t)  # same rounding rule reproduces the paper's own digits for every target


def main():
    rows = {k: json.loads((paths.RESULTS / "stage1" / f"row_{k}.json").read_text())
            for k in ROWS if (paths.RESULTS / "stage1" / f"row_{k}.json").exists()}
    out = ["# Stage 1 summary: DESI DR2 background-only rows, recreated", "",
           f"Rows done: {len(rows)} of {len(ROWS)}. Thresholds fixed before any run: means within 0.1σ "
           "(the paper's error on the same side), one-sided limits within 0.1, 68% widths within 10%, "
           "Δχ²_MAP within 0.3, ln B within 0.3 plus Ong et al.'s error.", "",
           "## Posteriors (marginalised means and 68% intervals)", "",
           "| Data | Model | Parameter | Ours | Paper | Off by | Width | Pass |", "|---|---|---|---|---|---|---|---|"]
    fails = 0
    for k, r in rows.items():
        for m in ("lcdm", "w0wa"):
            st = r["models"][m]["stats"]
            for p, t in TARGETS[k].get(m, {}).items():
                s = st[p]
                if isinstance(t, dict):  # one-sided upper limit
                    c = r["models"][m]["checks"][p]
                    ok = c["pass"]
                    out.append(f"| {ROWS[k]} | {m} | {PNAME[p]} | < {num(s['q68_upper'], 3)} (68%) | "
                               f"< {num(t['upper68'], 2)} | {num(c['diff'], 3)} | | {'yes' if ok else 'NO'} |")
                else:
                    c = r["models"][m]["checks"][p]
                    ok = c["pass_mean"] and c["pass_width"]
                    ours = interval(s["mean"], s["upper68"] - s["mean"], s["mean"] - s["lower68"])
                    out.append(f"| {ROWS[k]} | {m} | {PNAME[p]} | {ours} | {paper_interval(t)} | "
                               f"{num(c['diff_sigma'], 3)}σ | {num(100 * c['width_rel'], 1)}% | {'yes' if ok else 'NO'} |")
                fails += not ok
    out += ["", "## Model comparison", "",
            "| Data | Δχ²_MAP ours (Wilks σ) | Paper | ln B ours: mean (dynesty 1, dynesty 2, nautilus) | "
            "Ong et al. | Pass |", "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        t = TARGETS[k]
        lnb = r["lnB"]
        vals = [lnb[x] for x in ("dynesty_1", "dynesty_2", "nautilus_1") if x in lnb]
        mean = sum(vals) / len(vals)
        paper = f"{num(t['dchi2'], 1)} ({t['sigma']}σ)" if t.get("dchi2") is not None else "not published"
        ong = f"{num(t['lnB'][0], 2)} ± {t['lnB'][1]}" if t.get("lnB") else "not published"
        ok = [r["check_dchi2"]["pass"]] if "check_dchi2" in r else []
        ok += [v["pass"] for v in r.get("check_lnB", {}).values()]
        fails += not all(ok)
        out.append(f"| {ROWS[k]} | {num(r['dchi2_MAP'], 3)} ({r['sigma_wilks']:.2f}σ) | {paper} | {num(mean, 2)} "
                   f"({', '.join(num(v, 2) for v in vals)}) | {ong} | {'yes' if all(ok) else 'NO'} |")
    out += ["", "## Rows without a paper target (reference only, under other priors)", ""]
    for k, r in rows.items():
        for name, val in TARGETS[k].get("reference_only", {}).items():
            out.append(f"- {ROWS[k]}: {name}: {val}")
        if not TARGETS[k].get("w0wa"):
            st = r["models"]["w0wa"]["stats"]
            out.append(f"- {ROWS[k]}, ours (DESI's priors): " + ", ".join(
                f"{PNAME[p]} {interval(s['mean'], s['upper68'] - s['mean'], s['mean'] - s['lower68'])}"
                for p, s in st.items()) + f"; Δχ²_MAP {num(r['dchi2_MAP'], 2)}")
    out += ["", "## Run checks", "", "| Data | Sampled with | R−1 between 4 chains (ΛCDM, w0waCDM) | χ²_MAP ours (ΛCDM, w0waCDM) | "
            "χ²_MAP DESI's best fits |", "|---|---|---|---|---|"]
    for k, r in rows.items():
        ms = r["models"]
        desi = [DESI_CHI2.get((m, k)) for m in ("lcdm", "w0wa")]
        desi = ", ".join(f"{x:.3f}" for x in desi) if None not in desi else "not published"
        out.append(f"| {ROWS[k]} | {ms['w0wa'].get('theory_sampling', 'camb')} (best fits: camb) | "
                   f"{ms['lcdm']['Rminus1_between_runs']:.4f}, {ms['w0wa']['Rminus1_between_runs']:.4f} | "
                   f"{ms['lcdm']['chi2_MAP']:.3f}, {ms['w0wa']['chi2_MAP']:.3f} | {desi} |")
    out += ["", f"Checks failed: {fails}."]
    (paths.RESULTS / "stage1" / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
