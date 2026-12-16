"""Figures of stage 3 and of the report, from results/stage3/summary.json (scripts/80), the fits and stage 1's rows.

  81_stage3_figures.py [TAG]   -> results/stage3/fig_contours.png, fig_parameters.png, fig_significance.png, fig_lnb.png, fig_networks.png
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import paths  # noqa: E402

_s = importlib.util.spec_from_file_location("summary", Path(__file__).with_name("80_stage3_summary.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)
OUT = paths.RESULTS / "stage3"
INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"          # dataviz reference palette
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.linewidth": 1, "figure.dpi": 170, "axes.unicode_minus": True})
NAME = {"none": "DESI + CMB", "nolens": "DESI + CMB, no lensing", "pantheonplus": "DESI + CMB + Pantheon+", "union3": "DESI + CMB + Union3", "desy5": "DESI + CMB + DES-SN5YR",
        "dovekie": "DESI + CMB + DES-Dovekie"}


def clean(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def levels(h):
    v = np.sort(h.ravel())[::-1]
    c = np.cumsum(v) / v.sum()
    return [v[np.searchsorted(c, 0.95)], v[np.searchsorted(c, 0.68)], v[0] * 1.001]


def contours(tag, res):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), layout="constrained", sharex=True, sharey=True)
    for ax, sn in zip(axes.flat, S.ROWS):
        clean(ax)
        with np.load(OUT / "fits" / f"{S.run_name(tag, 'desi', sn)}_w0wa_gpu1.npz") as d:
            x, w = d["x"], d["w"]
        h, a, b = np.histogram2d(x[:, 6], x[:, 7], bins=(170, 170), range=((-1.35, 0.35), (-3.0, 0.75)), weights=w)
        h = gaussian_filter(np.pad(h, ((6, 6), (0, 6)), mode="constant"), 2.6 if sn in ("none", "nolens") else 1.9, mode="nearest")[6:-6, :-6]
        ac, bc = (a[1:] + a[:-1]) / 2, (b[1:] + b[:-1]) / 2
        lv = levels(h)
        ax.contourf(ac, bc, h.T, levels=lv, colors=["#cce3fd", "#84b9f3"], zorder=2)
        ax.contour(ac, bc, h.T, levels=lv[:2], colors=BLUE, linewidths=1.2, zorder=3)
        ax.plot([-1], [0], marker="+", ms=11, mew=1.6, color=INK, zorder=5)
        t = S.DESI.get(sn)
        if t:
            ax.errorbar([t["w0"][0]], [t["wa"][0]], xerr=[[t["w0"][2]], [t["w0"][1]]], yerr=[[t["wa"][2]], [t["wa"][1]]], fmt="o", ms=5.5,
                        color=ORANGE, mec="white", mew=1, lw=1.6, zorder=6)
        if sn == "dovekie":                                        # DES with Planck + ACT + SPT, arXiv 2511.07517 v3
            ax.errorbar([-0.803], [-0.72], xerr=[0.054], yerr=[0.21], fmt="o", ms=5.5, color=INK, mec="white", mew=1, lw=1.6, zorder=6)
        ax.set_title(NAME[sn], fontsize=10, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("w0")
    for ax in axes[:, 0]:
        ax.set_ylabel("wa")
    axes[0, 0].annotate("ΛCDM", (-1, 0), xytext=(6, 5), textcoords="offset points", fontsize=8.5, color=MUTED)
    h1 = plt.Rectangle((0, 0), 1, 1, fc="#84b9f3", ec=BLUE)
    h2 = plt.Rectangle((0, 0), 1, 1, fc="#cce3fd", ec=BLUE)
    h3 = plt.Line2D([], [], color=ORANGE, marker="o", mec="white", lw=1.6)
    h4 = plt.Line2D([], [], color=INK, marker="o", mec="white", lw=1.6)
    fig.legend([h1, h2, h3, h4], ["our networks, 68%", "our networks, 95%", "DESI, published mean and 68% interval", "DES, published, with other CMB data"],
               loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(OUT / "fig_contours.png")
    plt.close(fig)


def parameters(res):
    rows = list(S.DESI)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained", sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax, (k, lab) in zip(axes, (("w0", "w0"), ("wa", "wa"), ("omm", "Ωm"), ("H0", "H0 (km/s/Mpc)"))):
        clean(ax, "x")
        ax.spines["left"].set_visible(False)
        for y, sn in zip(ys, rows):
            f = res[f"desi_{sn}"]["w0wa"]
            m, p, q = S.DESI[sn][k]
            ax.errorbar([m], [y + 0.24], xerr=[[q], [p]], fmt="o", ms=6, color=INK, lw=1.8, mec="white", mew=1)
            for key, c, dy in (("exact", ORANGE, 0.0), ("net", BLUE, -0.24)):
                if key in f:
                    v = f[key][k]
                    ax.errorbar([v["mean"]], [y + dy], xerr=[[v["mean"] - v["lower"]], [v["upper"] - v["mean"]]], fmt="o", ms=6, color=c, lw=1.8, mec="white", mew=1)
        ax.set_xlabel(lab)
        ax.set_ylim(-0.6, len(rows) - 0.4)
    axes[0].set_yticks(ys, [NAME[r].replace("DESI + CMB + ", "+ ") for r in rows], color=INK)
    hs = [plt.Line2D([], [], color=c, marker="o", mec="white", lw=1.8) for c in (INK, ORANGE, BLUE)]
    fig.legend(hs, ["DESI, published", "ours, exact (CAMB)", "ours, networks"], loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(OUT / "fig_parameters.png")
    plt.close(fig)


def significance(res):
    """Published against recreated sigma, all rows of stages 1 and 3."""
    rows = []
    for key, name in (("bao", "DESI"), ("bao_cmbprior", "DESI + CMB prior"), ("bao_pantheonplus", "DESI + Pantheon+"), ("bao_union3", "DESI + Union3"),
                      ("bao_desy5", "DESI + DES-SN5YR"), ("bao_dovekie", "DESI + DES-Dovekie")):
        r = json.loads((paths.RESULTS / "stage1" / f"row_{key}.json").read_text(encoding="utf-8"))
        paper = {"bao": -4.7, "bao_cmbprior": -8.0, "bao_pantheonplus": -4.9, "bao_union3": -10.1, "bao_desy5": -13.6}.get(key)
        rows.append((name, paper, r["dchi2_MAP"]))
    for sn in S.ROWS:
        b = res[f"desi_{sn}"]["best"]
        if b:
            rows.append((NAME[sn], S.DESI.get(sn, {}).get("dchi2"), b["dchi2_MAP"]))
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(rows) + 1.4), layout="constrained")
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    ys = np.arange(len(rows))[::-1]
    for y, (n, p, o) in zip(ys, rows):
        if p is not None:
            ax.plot([S.n_sigma(p)] * 2, [y - 0.28, y + 0.28], color=INK, lw=2.2, zorder=4)
        ax.scatter([S.n_sigma(o)], [y], s=70, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(f"{S.n_sigma(o):.2f}σ", (S.n_sigma(o), y), xytext=(10, -3.5), textcoords="offset points", fontsize=9, color=INK)
    ax.axhline(len(S.ROWS) - 0.5, color=GRID, lw=1)
    ax.set_yticks(ys, [r[0] for r in rows], color=INK)
    ax.set_xlim(1.2, 4.7)
    ax.set_xlabel("preference for evolving dark energy over ΛCDM, in σ (from Δχ², Wilks' rule)")
    hs = [plt.Line2D([], [], color=INK, lw=0, marker="|", ms=12, mew=2.2), plt.Line2D([], [], color=BLUE, lw=0, marker="o", ms=8, mec="white")]
    ax.legend(hs, ["DESI, published", "recreated here"], frameon=False, loc="upper right")
    fig.savefig(OUT / "fig_significance.png")
    plt.close(fig)


def lnb(res):
    fig, ax = plt.subplots(figsize=(8.6, 4.3), layout="constrained")
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    ys = np.arange(len(S.ROWS))[::-1]
    ax.axvline(0, color=MUTED, lw=1)
    for y, sn in zip(ys, S.ROWS):
        a, b = res[f"desi_{sn}"], res[f"ong_{sn}"]
        ax.scatter([a.get("lnB_exact", a["lnB"])], [y + 0.22], s=70, color=BLUE, edgecolor="white", lw=1.5, zorder=4)
        ax.scatter([b["lnB_h0prior"]], [y], s=70, color=ORANGE, edgecolor="white", lw=1.5, zorder=4)
        m, e = S.ONG[sn]
        ax.errorbar([m], [y - 0.22], xerr=[e], fmt="o", ms=7, color=INK, lw=1.8, mec="white", mew=1.2, zorder=3)
    ax.set_yticks(ys, [NAME[s] for s in S.ROWS], color=INK)
    ax.set_ylim(-0.6, len(S.ROWS) - 0.2)
    ax.set_xlabel("ln B (w0waCDM against ΛCDM)")
    ax.text(-0.08, len(S.ROWS) - 0.52, "favours ΛCDM", ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ax.text(0.08, len(S.ROWS) - 0.52, "favours evolving dark energy", ha="left", va="bottom", fontsize=8.5, color=MUTED)
    hs = [plt.Line2D([], [], color=c, lw=0, marker="o", ms=8, mec="white") for c in (BLUE, ORANGE)] + [plt.Line2D([], [], color=INK, lw=1.8, marker="o", mec="white", ms=7)]
    fig.legend(hs, ["ours, DESI's CMB data", "ours, Ong et al.'s CMB data", "Ong et al., published"], loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(OUT / "fig_lnb.png")
    plt.close(fig)


def networks(tag, res):
    """How good the networks are: chi2 error on test spectra, and ln L differences on posterior samples."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    with np.load(OUT / f"emulator_{tag}_test_train.npz") as d:
        inner, tot = d["inner"], d["total_desi"]
    for ax in (a, b):
        clean(ax, "x" if ax is a else "y")
    v = np.sort(tot[inner])
    u = np.sort(tot)
    a.plot(u, 100 * np.arange(1, len(u) + 1) / len(u), color=ORANGE, lw=2, label=f"all {len(u)} test spectra")
    a.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=BLUE, lw=2, label=f"the {len(v)} a posterior can reach")
    a.axvline(0.1, color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
    a.text(0.1, 3, " limit 0.1", fontsize=9, color=MUTED, va="bottom")
    a.set_xscale("log")
    a.set_xlim(1e-6, 1)
    a.set_ylim(0, 101)
    a.grid(True, axis="y", color=GRID, lw=0.8)
    a.set_xlabel("χ² between the networks' and CAMB's spectra")
    a.set_ylabel("share of test spectra below (%)")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.82, 0.06))
    ys = []
    for i, sn in enumerate(S.ROWS):
        f = OUT / "camb_check" / f"{S.run_name(tag, 'desi', sn)}_w0wa.npz"
        if f.exists():
            with np.load(f) as d:
                x = d["dlnL"][np.isfinite(d["dlnL"])]
            j = np.random.default_rng(0).uniform(-0.28, 0.28, len(x))
            b.scatter(i + j, x, s=6, color=BLUE, alpha=0.35, lw=0)
            ys.append(i)
    b.axhline(0, color=MUTED, lw=1)
    b.set_xticks(range(len(S.ROWS)), [NAME[s].replace("DESI + CMB + ", "+ ").replace("DESI + CMB, ", "").replace("DES-", "DES-\n") for s in S.ROWS], color=INK, fontsize=9)
    b.set_xlim(-0.5, len(S.ROWS) - 0.5)
    b.set_ylabel("ln L from CAMB − ln L from the networks")
    fig.savefig(OUT / "fig_networks.png")
    plt.close(fig)


def main(tag="final"):
    res = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["rows"]
    contours(tag, res)
    parameters(res)
    significance(res)
    lnb(res)
    networks(tag, res)
    print("wrote", *(p.name for p in sorted(OUT.glob("fig_*.png"))))


if __name__ == "__main__":
    main(*sys.argv[1:])
