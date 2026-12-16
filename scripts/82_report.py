"""Builds report/REPORT.md from scripts/report_template.md: fills in the tables, which come straight from the result files, and copies
the figures next to it, so that the folder report/ can be moved as a whole.

  82_report.py
Placeholders in the source: {{main}}, {{cmb}}, {{fits}}, {{lnb}}, {{checks}}, {{swap}}.
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

_s = importlib.util.spec_from_file_location("summary", Path(__file__).with_name("80_stage3_summary.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)
R, REP = paths.RESULTS, paths.ROOT / "report"
# distances only: key, label, DESI's w0, wa (arXiv 2503.14738, Tables V and VI), delta chi2, sigma
DIST = [("bao", "DESI", "−0.48 (+0.35 −0.17)", "below −1.34", -4.7, 1.7), ("bao_cmbprior", "DESI + CMB prior", "−0.43 ± 0.22", "−1.72 ± 0.64", -8.0, 2.4),
        ("bao_pantheonplus", "DESI + Pantheon+", "−0.888 (+0.055 −0.064)", "−0.17 ± 0.46", -4.9, 1.7),
        ("bao_union3", "DESI + Union3", "−0.70 ± 0.11", "−0.99 ± 0.57", -10.1, 2.7),
        ("bao_desy5", "DESI + DES-SN5YR", "−0.781 (+0.067 −0.076)", "−0.72 ± 0.47", -13.6, 3.3), ("bao_dovekie", "DESI + DES-Dovekie", "—", "—", None, None)]
NAME = {"none": "DESI + CMB", "nolens": "DESI + CMB, no lensing", "pantheonplus": "DESI + CMB + Pantheon+", "union3": "DESI + CMB + Union3",
        "desy5": "DESI + CMB + DES-SN5YR", "dovekie": "DESI + CMB + DES-Dovekie"}


def num(x, d, sign=False):
    return f"{x:+.{d}f}".replace("-", "−") if sign else f"{x:.{d}f}".replace("-", "−")


def pm(mean, up, down, d):
    """mean ± error, or (+a −b) if the two sides differ after rounding."""
    a, b = f"{up:.{d}f}", f"{down:.{d}f}"
    return f"{num(mean, d)} ± {a}" if a == b else f"{num(mean, d)} (+{a} −{b})"


def jload(p):
    return json.loads(p.read_text(encoding="utf-8"))


def npe(key):
    """The posterior networks on the real data, with DESI's definition of the interval (scripts/83)."""
    r = jload(R / "stage2" / "npe" / "intervals_getdist.json")[key]
    out = {p: (r[p]["mean"], r[p]["upper"] - r[p]["mean"], r[p]["mean"] - r[p]["lower"]) for p in ("w", "wa")}
    return out, r["wa"]["upper68"]


def pub(t, d):
    return pm(t[0], t[1], t[2], d)


def main_table(res):
    L = ["| Data | w0, DESI | w0, networks | wa, DESI | wa, networks | significance, DESI | significance, ours | ln B, networks |", "|---|---|---|---|---|---|---|---|"]
    for key, lab, w0, wa, d, s in DIST:
        (n, up), row = npe(key), jload(R / "stage1" / f"row_{key}.json")
        wan = f"below {num(up, 2)}" if key == "bao" else pm(*n["wa"], 2)
        e = jload(R / "stage2" / "evidence" / key / "result.json")["real"]
        L.append(f"| {lab} | {w0} | {pm(*n['w'], 3 if 'pan' in key or 'de' in key[4:] or 'dov' in key else 2)} | {wa} | {wan} | "
                 + (f"{s}σ" if s else "—") + f" | {S.n_sigma(row['dchi2_MAP']):.1f}σ | {num(e['lnb_stage1_prior'], 2, True)} |")
    for sn in S.ROWS:
        r = res[f"desi_{sn}"]
        f, t = r["w0wa"]["net"], S.DESI.get(sn)
        d = 2 if sn in ("none", "nolens") else 3
        v = {k: pm(f[k]["mean"], f[k]["upper"] - f[k]["mean"], f[k]["mean"] - f[k]["lower"], d if k == "w0" else 2) for k in ("w0", "wa")}
        L.append(f"| {NAME[sn]} | {pub(t['w0'], d) if t else '—'} | {v['w0']} | {pub(t['wa'], 2) if t else '—'} | {v['wa']} | "
                 + (f"{t['sigma']}σ" if t else "—") + f" | {S.n_sigma(r['best']['dchi2_MAP']):.1f}σ | {num(r['lnB'], 2, True)} |")
    return "\n".join(L)


def cmb_table(res):
    L = ["| Data | | w0 | wa | Ωm | H0 |", "|---|---|---|---|---|---|"]
    for sn in S.ROWS:
        r, t = res[f"desi_{sn}"]["w0wa"], S.DESI.get(sn)
        dg = {"w0": 3, "wa": 2, "omm": 4, "H0": 2}
        if t:
            dt = {"w0": 2 if sn in ("none", "nolens") else 3, "wa": 2, "omm": 3 if sn in ("none", "nolens") else 4, "H0": 1 if sn in ("none", "nolens") else 2}
            L.append(f"| {NAME[sn]} | DESI | " + " | ".join(pub(t[k], dt[k]) for k in dg) + " |")
        for lab, key in (("exact", "exact"), ("networks", "net")):
            if key in r:
                L.append(f"| {NAME[sn]} | {lab} | " + " | ".join(pm(r[key][k]["mean"], r[key][k]["upper"] - r[key][k]["mean"], r[key][k]["mean"] - r[key][k]["lower"], dg[k]) for k in dg) + " |")
    return "\n".join(L)


def fits_table(res):
    L = ["| Data | Δχ², DESI | Δχ², ours | significance, ours | Δχ², networks alone | ΔDIC, DESI | ΔDIC, ours |", "|---|---|---|---|---|---|---|"]
    for sn in S.ROWS:
        r, t = res[f"desi_{sn}"], S.DESI.get(sn)
        b = r["best"]
        L.append(f"| {NAME[sn]} | " + (f"{num(t['dchi2'], 1)} ({t['sigma']}σ)" if t else "—") + f" | {num(b['dchi2_MAP'], 2)} | {S.n_sigma(b['dchi2_MAP']):.2f}σ | "
                 f"{num(b['dchi2_MAP_networks'], 2)} | " + (num(S.DIC[sn], 1) if sn in S.DIC else "—") + f" | {num(r['ddic'], 1)} |")
    return "\n".join(L)


def lnb_table(res):
    L = ["| Data | DESI's CMB data: networks | exact | Ong et al.'s CMB data: networks | exact | exact, uniform prior on H0 | Ong et al., published |", "|---|---|---|---|---|---|---|"]
    for sn in S.ROWS:
        a, b = res[f"desi_{sn}"], res[f"ong_{sn}"]
        g = lambda r, k: num(r[k], 2, True) if k in r else "—"  # noqa: E731
        L.append(f"| {NAME[sn]} | {g(a, 'lnB')} | {g(a, 'lnB_exact')} | {g(b, 'lnB')} | {g(b, 'lnB_exact')} | {g(b, 'lnB_h0prior')} | {num(S.ONG[sn][0], 2, True)} ± {S.ONG[sn][1]} |")
    return "\n".join(L)


def checks_table(checks):
    worst, n = {}, {}
    for c in checks:
        k = c["check"].split(": ", 1)[1]
        for a, b in ((" of w0", " of every parameter"), (" of wa", " of every parameter"), (" of omm", " of every parameter"), (" of H0", " of every parameter"), (", w0", ", w0 and wa"), (", wa", ", w0 and wa")):
            k = k.replace(a, b) if k.endswith(a) or (a + " vs") in k else k
        n[k] = n.get(k, 0) + 1
        q = (c["value"] / c["limit"], c["value"], c["limit"], c["check"].split(":")[0])
        worst[k] = max(worst.get(k, q), q)
    L = ["| Check | number | worst value | limit | misses |", "|---|---|---|---|---|"]
    miss = {}
    for c in checks:
        pass
    for k, v in worst.items():
        bad = sum(1 for c in checks if not c["ok"] and v[2] == c["limit"] and _same(k, c["check"]))
        L.append(f"| {k} | {n[k]} | {v[1]:.3g} ({v[3]}) | {v[2]:.3g} | {bad} |")
    return "\n".join(L)


def _same(k, name):
    s = name.split(": ", 1)[1]
    head = k.split(" of every")[0].split(", w0 and")[0]
    return s.startswith(head)


def swap_table():
    """ln B of DESI + CMB for every pairing of CamSpec version and lensing data (networks)."""
    f = R / "stage3" / "fits"

    def b(c):
        z = {m: f / f"final_{c}_none_{m}_gpu1.json" for m in ("w0wa", "lcdm")}
        return num(jload(z["w0wa"])["lnZ"] - jload(z["lcdm"])["lnZ"], 2, True) if all(p.exists() for p in z.values()) else "—"
    L = ["| ln B, DESI + CMB | no lensing | Planck 2018 lensing | Planck + ACT lensing |", "|---|---|---|---|"]
    L.append(f"| CamSpec 2021 (PR3 maps) | {b('ong.none')} | {b('ong')} | {b('ong.desi')} |")
    L.append(f"| CamSpec PR4 (NPIPE maps) | {b('desi.none')} | {b('desi.ong')} | {b('desi')} |")
    return "\n".join(L)


def main():
    d = jload(R / "stage3" / "summary.json")
    res, checks = d["rows"], d["checks"]
    t = Path(__file__).with_name("report_template.md").read_text(encoding="utf-8")
    for k, v in {"main": main_table(res), "cmb": cmb_table(res), "fits": fits_table(res), "lnb": lnb_table(res), "checks": checks_table(checks), "swap": swap_table()}.items():
        t = t.replace("{{" + k + "}}", v)
    if "{{" in t:
        raise RuntimeError("unfilled placeholder: " + t[t.index("{{"):][:60])
    fig = REP / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    for src in list((R / "stage3").glob("fig_*.png")) + [R / "stage2" / "evidence_overview.png", R / "stage2" / "wilks_overview.png"]:
        shutil.copy2(src, fig / src.name)
    (REP / "REPORT.md").write_text(t, encoding="utf-8", newline="\n")
    print("wrote", REP / "REPORT.md", len(t.split()), "words")


if __name__ == "__main__":
    main()
