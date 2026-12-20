"""Builds the report of this folder, report/REPORT.md, from its template scripts/report_template.md: the tables come straight from
results/stage4/summary.json (scripts/96) and the networks' tests, and the figures (scripts/97) are copied next to it.

  98_forms_report.py
Placeholders: {{dchi2}}, {{lnb}}, {{matched}}, {{params}}, {{others}}, {{others_dchi2}}, {{cross}}, {{networks}}, {{desi_lnb}}, {{checks}}.
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import de_forms as df  # noqa: E402
import paths  # noqa: E402

_s = importlib.util.spec_from_file_location("s96", Path(__file__).with_name("96_forms_summary.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)
TEMPLATE, REPORT = Path(__file__).with_name("report_template.md"), Path(__file__).resolve().parents[1] / "report" / "REPORT.md"
NAMES = {"cpl": "CPL", "ba": "BA", "exp": "EXP", "log": "LOG", "jbp": "JBP", "jbpwide": "JBP, wa from −6 to 6", "mirage": "mirage", "thawalg": "thawing, algebraic",
         "thawcal": "thawing, calibrated", "wcdm": "constant w", "emergent": "emergent"}
PHYS = {"cpl": "CPL, constant w, mirage, calibrated thawing", "ba": "BA", "exp": "EXP", "log": "LOG", "jbp": "JBP", "thawalg": "thawing, algebraic",
        "emergent": "emergent"}


def num(x, d=2, sign=False):
    x = round(x, d) + 0.0                                          # no minus sign before a zero
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-", "−")


def pm(e, d):
    """mean ± error, or (+a −b) if the two sides differ after rounding."""
    a, b = f"{e['upper'] - e['mean']:.{d}f}", f"{e['mean'] - e['lower']:.{d}f}"
    return f"{num(e['mean'], d)} ± {a}" if a == b else f"{num(e['mean'], d)} (+{a} −{b})"


def grid(res, cell, forms=S.MAIN, rows=S.ROWS, head=None):
    L = ["| Model | extra parameters | " + " | ".join(S.SHORT[r].replace("no lensing", "DESI + CMB, no lensing") for r in rows) + " |", "|---|---|" + "---|" * len(rows)]
    for f in forms:
        L.append(f"| {NAMES[f]} | {df.FORMS[f].k} | " + " | ".join(cell(f, r, res[f][r]) for r in rows) + " |")
    return "\n".join(L)


def dchi2_cell(f, r, v):
    t = S.DESI_DCHI2.get(f, {}).get(r)
    return f"{num(v['best']['dchi2_MAP'], 1)} ({v['sigma']:.1f}σ)" + (f" [{num(t, 2 if abs(t) < 0.1 else 1)}]" if t is not None else "")


def lnb_cell(f, r, v):
    return num(v.get("lnB_exact", v["lnB"]), 2, True)


def params(res):
    L = ["| Model | parameter | " + " | ".join(S.SHORT[r].replace("no lensing", "DESI + CMB, no lensing") for r in S.ROWS) + " |", "|---|---|" + "---|" * len(S.ROWS)]
    for f in S.MAIN:
        for p in df.FORMS[f].params:
            cells = []
            for r in S.ROWS:
                e = res[f][r].get("exact", res[f][r]["net"])[p]
                wide = e["std"] > 3 or (e["upper"] - e["lower"]) > 0.6 * (df.FORMS[f].box[df.FORMS[f].params.index(p)][1] - df.FORMS[f].box[df.FORMS[f].params.index(p)][0])
                cells.append(("not constrained" if p == "p" and wide else pm(e, 1 if p == "p" else 3 if e["std"] < 0.15 else 2)))
            L.append(f"| {NAMES[f]} | {p.replace('Delta', 'Δ')} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def others(res):
    """Our means and standard deviations against arXiv 2609.10567."""
    L = ["| Data | Model | w0, published | w0, ours | wa, published | wa, ours | Ωm, published | Ωm, ours |", "|---|---|---|---|---|---|---|---|"]
    for r in ("pantheonplus", "union3", "dovekie"):
        for f, t in S.WWZ[r].items():
            e = res[f][r].get("exact", res[f][r]["net"])
            g = lambda v, s, d: f"{num(v, d)} ± {s:.{d}f}"  # noqa: E731
            p = df.FORMS[f].params
            L.append(f"| DESI + CMB {S.SHORT[r]} | {NAMES[f]} | {g(*t[2], 3)} | {g(e[p[0]]['mean'], e[p[0]]['std'], 3)} | "
                     + (f"{g(*t[3], 3)} | {g(e['wa']['mean'], e['wa']['std'], 3)}" if len(t) > 3 else "— | —")
                     + f" | {g(*t[0], 4)} | {g(e['omm']['mean'], e['omm']['std'], 4)} |")
    return "\n".join(L)


def others_dchi2(res):
    """Ours, with the values of arXiv 2609.10567 in brackets."""
    rows = list(S.WWZ_DCHI2)
    L = ["| Model | " + " | ".join(S.SHORT[r] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for f in S.WWZ_DCHI2["union3"]:
        L.append(f"| {NAMES[f]} | " + " | ".join(f"{num(res[f][r]['best']['dchi2_MAP'], 1)} [{num(S.WWZ_DCHI2[r][f], 1)}]" for r in rows) + " |")
    return "\n".join(L)


def cross(res):
    """In brackets: arXiv 2609.10567."""
    def cell(f, r):
        c, t = res[f][r]["crossing"], S.WWZ_CROSS.get(r, {}).get(f)
        s = f"{100 * c['share']:.1f}%"
        if c["median"] is not None and c["share"] > 0.05:
            s += f", z = {c['median']:.2f} ({c['low']:.2f} to {c['high']:.2f})"
        return s + (f" [{t:.2f}]" if t else "")
    L = ["| Model | " + " | ".join(S.SHORT[r].replace("no lensing", "DESI + CMB, no lensing") for r in S.ROWS) + " |", "|---|" + "---|" * len(S.ROWS)]
    for f in ("cpl", "ba", "exp", "log", "jbp", "jbpwide"):
        L.append(f"| {NAMES[f]} | " + " | ".join(cell(f, r) for r in S.ROWS) + " |")
    return "\n".join(L)


def size(x):
    """One digit for small numbers, none behind the point for large ones."""
    return f"{float(f'{x:.2g}'):,.0f}" if x >= 1 else np.format_float_positional(x, precision=1, unique=False, fractional=False, trim="-")


def networks(res):
    t = json.loads((df.OUT / "emulator_forms_test.json").read_text(encoding="utf-8"))
    L = ["| Model | test spectra | largest error per multipole, 99% of the spectra | χ² error, 99% of the reachable spectra | the same, trained without this model |", "|---|---|---|---|---|"]
    for k, v in t.items():
        p = df.OUT / f"emulator_without_{k}_test.json"
        w = json.loads(p.read_text(encoding="utf-8"))[k]["total"]["reachable_q99"] if p.exists() else None
        L.append(f"| {PHYS[k]} | {v['n']} | {v['per_multipole_99']:.4f} | {size(v['total']['reachable_q99'])} | " + (size(w) if w is not None else "—") + " |")
    return "\n".join(L)


def desi_lnb(t):
    L = ["| Data | DESI's ln B | ours | ours, uniform prior on H0 as DESI | difference | limit |", "|---|---|---|---|---|---|"]
    for r, v in t.items():
        d, lim = v["ours_h0"] - v["desi"][0], 0.3 + v["desi"][1]
        L.append(f"| DESI + CMB {S.SHORT[r]} | {num(v['desi'][0], 2, True)} ± {v['desi'][1]} | {num(v['ours'], 2, True)} | {num(v['ours_h0'], 2, True)} | {num(d, 2, True)} | {lim:.2f}, "
                 + ("within" if abs(d) <= lim else "missed") + " |")
    return "\n".join(L)


def checks(c):
    L = ["| Check | number | worst value | limit | misses |", "|---|---|---|---|---|"]
    for k in dict.fromkeys(x["group"] for x in c):
        g = [x for x in c if x["group"] == k]
        m = max(g, key=lambda x: x["value"] / x["limit"])
        L.append(f"| {k} | {len(g)} | {m['value']:.2g} ({m['check']}) | {m['limit']:.2g} | {sum(not x['ok'] for x in g)} |")
    return "\n".join(L)


def main():
    d = json.loads((df.OUT / "summary.json").read_text(encoding="utf-8"))
    res, t = d["rows"], TEMPLATE.read_text(encoding="utf-8")
    matched = ["cpl", "ba", "exp", "log", "jbpwide"]
    fill = {"dchi2": grid(res, dchi2_cell), "lnb": grid(res, lnb_cell), "matched": grid(res, lambda f, r, v: num(v["lnB_matched"], 2, True), matched).replace(NAMES["jbpwide"], NAMES["jbp"]),
            "params": params(res), "others": others(res), "others_dchi2": others_dchi2(res), "cross": cross(res), "networks": networks(res), "desi_lnb": desi_lnb(d["desi_table4"]), "checks": checks(d["checks"])}
    for k, v in fill.items():
        t = t.replace("{{" + k + "}}", v)
    if "{{" in t:
        raise RuntimeError("unfilled placeholder: " + t[t.index("{{"):][:60])
    fig = REPORT.parent / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    for f in df.OUT.glob("fig_forms_*.png"):
        shutil.copy2(f, fig / f.name)
    REPORT.write_text(t, encoding="utf-8", newline="\n")
    print("wrote", REPORT, len(t.split()), "words")


if __name__ == "__main__":
    main()
