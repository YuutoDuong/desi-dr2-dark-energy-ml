"""Figures of stage 4, from results/stage4/summary.json (scripts/96) and the networks' tests.

  97_forms_figures.py      -> results/stage4/fig_forms_dchi2.png, fig_forms_lnb.png, fig_forms_w.png, fig_forms_networks.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

import paths  # noqa: E402

OUT = paths.RESULTS / "stage4"
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"          # as the report's other figures (scripts/81)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.linewidth": 1, "figure.dpi": 170, "axes.unicode_minus": True})
ROWS = {"none": "DESI + CMB", "nolens": "DESI + CMB, no lensing", "pantheonplus": "+ Pantheon+", "union3": "+ Union3", "desy5": "+ DES-SN5YR", "dovekie": "+ DES-Dovekie"}
NAMES = {"cpl": "CPL: w0 + wa(1 − a)", "ba": "BA", "exp": "EXP", "log": "LOG", "jbp": "JBP", "mirage": "mirage (1)", "thawalg": "thawing, algebraic",
         "thawcal": "thawing, calibrated (1)", "wcdm": "constant w (1)", "emergent": "emergent (1)"}


def clean(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def dchi2(d, published):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), layout="constrained", sharey=True, sharex=True)
    y = np.arange(len(NAMES))[::-1]
    for ax, (r, title) in zip(axes.flat, ROWS.items()):
        clean(ax)
        v = np.array([-d[f][r]["best"]["dchi2_MAP"] for f in NAMES])
        ax.hlines(y, 0, v, color="#84b9f3", lw=2, zorder=2)
        ax.plot(v, y, "o", ms=7, color=BLUE, mec="white", mew=1, zorder=4)
        p = [(-published[f][r], y[i]) for i, f in enumerate(NAMES) if r in published.get(f, {})]
        if p:
            ax.plot(*zip(*p), "D", ms=6, mfc="none", mec=ORANGE, mew=1.6, zorder=5)
        for f, a, b in zip(NAMES, v, y):                           # the number stands to the right of both marks
            ax.annotate(f"{a:.1f}", (max(a, -published.get(f, {}).get(r, 0)), b), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=MUTED)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlim(-0.5, 25.5)
    axes[0, 0].set_yticks(y, list(NAMES.values()))
    for ax in axes[1]:
        ax.set_xlabel("−Δχ² (better fit than ΛCDM →)")
    fig.legend([plt.Line2D([], [], color=BLUE, marker="o", mec="white", lw=2), plt.Line2D([], [], color=ORANGE, marker="D", mfc="none", mew=1.6, lw=0)],
               ["ours (networks, finished with CAMB)", "DESI, published"], loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "fig_forms_dchi2.png")


def lnb(d):
    m = np.array([[d[f][r].get("lnB_exact", d[f][r]["lnB"]) for r in ROWS] for f in NAMES])
    cmap = LinearSegmentedColormap.from_list("d", ["#f79a69", "#fbd3bf", "#f4f4f4", "#b8d6f8", "#6fadf0"])
    fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
    im = ax.imshow(m, cmap=cmap, norm=TwoSlopeNorm(0, -max(5, np.abs(m).max()), max(5, np.abs(m).max())), aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            x = round(m[i, j], 1)
            ax.text(j, i, f"{x:+.1f}".replace("-", "−") if x else "0.0", ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks(range(len(ROWS)), [t.replace("DESI + CMB, no lensing", "DESI + CMB,\nno lensing") for t in ROWS.values()], color=INK)
    ax.set_yticks(range(len(NAMES)), list(NAMES.values()))
    ax.set_xticks(np.arange(len(ROWS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(NAMES) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=MUTED)
    cb.set_label("ln B: favours ΛCDM (−), favours the model (+)")
    fig.savefig(OUT / "fig_forms_lnb.png")


def histories(d, z):
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), layout="constrained", sharex=True, sharey=True)
    z = np.array(z)
    for ax, (f, name) in zip(axes.flat, NAMES.items()):
        clean(ax, "both")
        ax.axhline(-1, color=INK, lw=1, ls=(0, (4, 3)), zorder=3)
        for r, c, light in (("union3", BLUE, "#84b9f3"), ("dovekie", ORANGE, "#f9b594")):
            b = np.array(d[f][r]["w_bands"])
            ax.fill_between(z, b[1], b[3], color=light, alpha=0.55, lw=0, zorder=2)
            ax.plot(z, b[2], color=c, lw=1.8, zorder=4)
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlim(0, 2.5)
        ax.set_ylim(-2.1, 0.1)
    for ax in axes[1]:
        ax.set_xlabel("redshift z")
    for ax in axes[:, 0]:
        ax.set_ylabel("w(z)")
    axes[0, 0].annotate("ΛCDM: w = −1", (2.45, -1), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    h = [plt.Line2D([], [], color=c, lw=2) for c in (BLUE, ORANGE)]
    fig.legend(h, ["DESI + CMB + Union3 (median and 68%)", "DESI + CMB + DES-Dovekie (median and 68%)"], loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "fig_forms_w.png")


def networks(d):
    test = json.loads((OUT / "emulator_forms_test.json").read_text(encoding="utf-8"))
    phys = list(test)
    label = {"cpl": "CPL and the models\nin its plane", "ba": "BA", "exp": "EXP", "log": "LOG", "jbp": "JBP", "thawalg": "thawing, algebraic", "emergent": "emergent"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained", sharey=True)
    y = np.arange(len(phys))[::-1]
    for ax in (a, b):
        clean(ax)
    a.plot([test[k]["total"]["reachable_q99"] for k in phys], y, "o", ms=7, color=BLUE, mec="white", mew=1, zorder=4)
    left = {k: json.loads(p.read_text(encoding="utf-8"))[k]["total"]["reachable_q99"] for k in phys if (p := OUT / f"emulator_without_{k}_test.json").exists()}
    if left:
        a.plot(list(left.values()), [y[phys.index(k)] for k in left], "D", ms=6.5, mfc="none", mec=ORANGE, mew=1.6, zorder=4)
    a.axvline(0.1, color=INK, lw=1, ls=(0, (4, 3)))
    a.set_ylim(-0.5, y[0] + 0.7)
    a.annotate("limit", (0.1, y[0] + 0.45), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    a.set_xscale("log")
    a.set_yticks(y, [label[k] for k in phys])
    a.set_xlabel("χ² between the networks' and CAMB's spectra,\n99% of the reachable test points")
    fig.legend([plt.Line2D([], [], color=BLUE, marker="o", mec="white", lw=0), plt.Line2D([], [], color=ORANGE, marker="D", mfc="none", mew=1.6, lw=0)],
               ["trained with this model", "trained without it"], loc="outside lower left", ncols=2, frameon=False)
    of = {k: [f for f in d if f != "jbpwide" and {"mirage": "cpl", "thawcal": "cpl", "wcdm": "cpl"}.get(f, f) == k] for k in phys}
    for k, yy in zip(phys, y):
        v = [c["check"]["dlnL_std"] for f in of[k] for c in d[f].values() if c["check"]]
        b.plot(v, np.full(len(v), yy), "o", ms=6, color=BLUE, mec="white", mew=1, alpha=0.8, zorder=4)
    b.set_xlim(0, 1.06 * b.get_xlim()[1])
    b.set_xlabel("spread of ln L(CAMB) − ln L(networks)\nover the samples of one posterior")
    fig.savefig(OUT / "fig_forms_networks.png")


if __name__ == "__main__":
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    import importlib.util
    sp = importlib.util.spec_from_file_location("s96", Path(__file__).with_name("96_forms_summary.py"))
    S = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(S)
    dchi2(s["rows"], S.DESI_DCHI2)
    lnb(s["rows"])
    histories(s["rows"], s["z"])
    networks(s["rows"])
    print("four figures written")
