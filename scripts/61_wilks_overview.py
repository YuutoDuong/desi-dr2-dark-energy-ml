"""Stage 2d: every row of the Wilks calibration at a glance.

Usage: python -I scripts/61_wilks_overview.py
Reads results/stage2/wilks/<data>/{result.json,universes.npz}; writes results/stage2/wilks_overview.md, wilks_overview.png
(the answer, and ln B against delta chi2) and wilks_tails.png (the simulated distributions against Wilks' rule).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import paths  # noqa: E402

ROWS = {"bao": "DESI", "bao_cmbprior": "DESI + CMB prior", "bao_pantheonplus": "DESI + Pantheon+", "bao_union3": "DESI + Union3",
        "bao_desy5": "DESI + DES-SN5YR", "bao_dovekie": "DESI + DES-Dovekie"}
OUT = paths.RESULTS / "stage2"
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"          # dataviz reference palette
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.linewidth": 1, "figure.dpi": 170})


def clean(ax, axis):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def interval(v, key="ci95"):
    lo, hi = v[key]
    return lo, hi


def answer(rows, path):
    """Left: the real data's significance by the three routes. Right: ln B against T in the simulated universes."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained", width_ratios=(1, 1.15))
    ys = np.arange(len(rows))[::-1]
    clean(a, "x")
    a.spines["left"].set_visible(False)
    for y, (name, (r, _)) in zip(ys, rows.items()):
        a.plot([r["wilks"]["sigma"]] * 2, [y - 0.30, y + 0.30], color=INK, lw=2, zorder=3)
        for v, color, dy in ((r["simulated"], BLUE, 0.13), (r.get("lnb", {}).get("p_net"), ORANGE, -0.13)):
            if v:
                lo, hi = interval(v, "sigma_ci95")
                a.plot([lo, hi], [y + dy] * 2, color=color, lw=2, solid_capstyle="round", zorder=4)
                a.scatter([v["sigma"]], [y + dy], s=52, color=color, edgecolor="white", lw=1, zorder=5)
    a.set(yticks=ys, yticklabels=list(rows), ylim=(-0.6, len(rows) - 0.4), xlim=(1.4, 3.6), xticks=np.arange(1.5, 3.6, 0.5), xlabel="significance against ΛCDM (σ)")
    a.tick_params(axis="y", colors=INK)
    a.set_title("Real data: how rare is it in a ΛCDM universe?", loc="left", fontsize=11)
    h = [plt.Line2D([], [], color=INK, marker="|", ls="", ms=13, mew=2), *(plt.Line2D([], [], color=c, marker="o", ms=7, mec="white", lw=2) for c in (BLUE, ORANGE))]
    a.legend(h, ["Wilks' rule, as DESI quotes it", "simulated universes, Δχ²", "simulated universes, ln B of the networks"],
             loc="upper center", bbox_to_anchor=(0.4, -0.13), ncols=1, frameon=False, fontsize=9)

    clean(b, "both")
    edges = np.arange(0, 18.1, 1.0)
    for name, (r, u) in rows.items():
        if "lnb" not in r:
            continue
        T, lnb = u["T"], u["lnb"]
        mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (T >= lo) & (T < hi)
            if k.sum() >= 50:
                mid.append(T[k].mean())
                med.append(np.median(lnb[k]))
        b.plot(mid, med, color=BLUE, lw=1.5, alpha=0.8, zorder=2)
        b.scatter([r["T_real"]], [r["lnb"]["real_net"]], s=64, color=ORANGE, edgecolor="white", lw=1, zorder=5)
        dx, dy, ha = LABELS.get(name, (8, -4, "left"))
        b.annotate(name, (r["T_real"], r["lnb"]["real_net"]), (dx, dy), textcoords="offset points", ha=ha, fontsize=9, zorder=6)
    b.axhline(0, color=MUTED, lw=1)
    t = [float(stats.chi2(2).isf(2 * stats.norm.sf(s))) for s in (1, 2, 3)]
    b.set(xlim=(0, 18.8), ylim=(-6, 4), xticks=[0, *t], xticklabels=["0", *(f"{v:.1f}\n({s}σ)" for s, v in enumerate(t, 1))],
          xlabel="Δχ² in favour of evolving dark energy (σ by Wilks' rule)", ylabel="ln B  (positive favours evolving dark energy)")
    b.set_title("The same data, two verdicts: ln B against Δχ²", loc="left", fontsize=11)
    h = [plt.Line2D([], [], color=BLUE, lw=1.5), plt.Line2D([], [], color=ORANGE, marker="o", ls="", ms=8, mec="white")]
    b.legend(h, ["simulated ΛCDM universes, median per data set", "real data"], loc="upper left", frameon=False, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


LABELS = {"DESI": (-9, 5, "right"), "DESI + CMB prior": (25, -9, "left"), "DESI + Pantheon+": (9, -9, "left"), "DESI + Union3": (6, -17, "left"), "DESI + DES-SN5YR": (9, -5, "left"),
          "DESI + DES-Dovekie": (9, -9, "left")}           # where each name sits next to its point


def tails(rows, path):
    """P(T >= t) in the simulated universes of each row against exp(-t / 2)."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), layout="constrained", sharex=True, sharey=True)
    t = np.linspace(0, 16, 300)
    for ax, (name, (r, u)) in zip(axes.flat, rows.items()):
        clean(ax, "both")
        T = np.sort(u["T"])
        n = len(T) - np.searchsorted(T, t)
        ok = n >= 5
        lo, hi = stats.beta.ppf(0.025, np.maximum(n, 1), len(T) - n + 1), stats.beta.ppf(0.975, n + 1, np.maximum(len(T) - n, 1))
        ax.fill_between(t[ok], lo[ok], hi[ok], color=BLUE, alpha=0.2, lw=0)
        ax.plot(t[ok], n[ok] / len(T), color=BLUE, lw=2)
        ax.plot(t, np.exp(-t / 2), color=INK, lw=1.2, ls=(0, (5, 3)))
        ax.plot([r["T_real"]] * 2, [3e-5, r["simulated"]["p"]], color=ORANGE, lw=1.5)
        ax.scatter([r["T_real"]], [r["simulated"]["p"]], s=52, color=ORANGE, edgecolor="white", lw=1, zorder=5)
        ax.set(yscale="log", xlim=(0, 16), ylim=(3e-5, 1.3), xticks=range(0, 17, 4))
        ax.set_title(name, loc="left", fontsize=10.5)
        ax.annotate(f"Wilks {r['wilks']['sigma']:.2f}σ\nsimulated {r['simulated']['sigma']:.2f}σ", (0.97, 0.95), xycoords="axes fraction", ha="right", va="top",
                    fontsize=9)
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3))), plt.Line2D([], [], color=ORANGE, marker="o", lw=1.5, ms=7, mec="white")]
    fig.legend(h, ["100,000 simulated ΛCDM universes", "Wilks' rule: χ² with 2 degrees of freedom", "real data"], loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Δχ² in favour of evolving dark energy")
    fig.supylabel("share of ΛCDM universes with at least this Δχ²", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def main():
    rows = {}
    for tag, name in ROWS.items():
        f = OUT / "wilks" / tag
        if (f / "result.json").exists():
            rows[name] = (json.loads((f / "result.json").read_text()), np.load(f / "universes.npz"))
    ok = lambda v: "" if v else " **MISS**"  # noqa: E731
    done = {n: r for n, (r, _) in rows.items() if "simulated" in r}
    checks = [v["pass"] for r, _ in rows.values() for v in r["checks"].values()] + [r["lnb"]["pass"] for r in done.values() if "lnb" in r] \
        + [r["ong"]["pass"] for r in done.values() if "ong" in r]
    P = lambda v: f"{v['p']:.5f} ({v['ci95'][0]:.5f}–{v['ci95'][1]:.5f})"  # noqa: E731
    L = ["# Stage 2d: do the quoted significances hold in simulated ΛCDM universes?", "",
         f"DESI turns Δχ²_MAP into Nσ with Wilks' rule. Here {next(iter(done.values()))['n']:,} ΛCDM universes per row were simulated at the ΛCDM best fit and fitted with both models, inside DESI's priors. T = −Δχ²_MAP. "
         "Limits: README.md, Agreement limits. Built by `scripts/61_wilks_overview.py`.", "",
         f"Checks of the method: {checks.count(False)} of {len(checks)} miss.", "", "## Answer", "",
         "| Data | T of the real data | Wilks' rule | simulated, 95% interval | p by Wilks | p simulated, 95% interval | universes with T ≥ real | within 0.1σ |", "|---|---|---|---|---|---|---|---|"]
    for n, r in done.items():
        s, w = r["simulated"], r["wilks"]
        L.append(f"| {n} | {r['T_real']:.3f} | {w['sigma']:.2f}σ | {s['sigma']:.2f}σ ({s['sigma_ci95'][0]:.2f}–{s['sigma_ci95'][1]:.2f}) | {w['p']:.5f} | {P(s)} | {s['exceed']:,} | {'yes' if r['holds'] else '**no**'} |")
    for tag, n in ROWS.items():
        f = OUT / "wilks" / tag / "more.json"
        if f.exists():
            v = json.loads(f.read_text())
            L += ["", f"Added after the planned run, because the interval of {n} reaches the 0.1σ limit: {v['n']:,} further universes give p = {v['T']['p']:.5f} ({v['T']['ci95'][0]:.5f}–{v['T']['ci95'][1]:.5f}), {v['T']['sigma']:.2f}σ "
                  f"({v['T']['sigma_ci95'][0]:.2f}–{v['T']['sigma_ci95'][1]:.2f}), {'within' if v['within'] else 'not within'} 0.1σ of Wilks' rule; with the networks' ln B as the test {v['lnb']['sigma']:.2f}σ."]
    for r in done.values():
        if "ong" in r:
            L += ["", f"Published comparison, DESI alone at T = 4.7: p = {r['ong']['p']:.4f} here, 0.066 by Ong, Yallup and Handley (arXiv 2603.05472){ok(r['ong']['pass'])}."]
    L += ["", "## The networks' ln B as the test", "", "How often a ΛCDM universe gives a ln B at least as large as the real data's (networks of 2c, prior of stage 1). The last columns compare the networks with the exact ln B on these universes.", "",
          "| Data | ln B of the real data: networks, exact | p, 95% interval | σ | universes with ln B > 0 | T at which ln B = 0 | network − exact: RMS (≤ 0.3) | slope (0.9–1.1) | RMS on the 1000 largest T |", "|---|---|---|---|---|---|---|---|---|"]
    for n, r in done.items():
        if "lnb" in r:
            v, u = r["lnb"], rows[n][1]
            even = float(np.median(u["T"][np.abs(u["lnb"]) < 0.25]))         # typical T of the universes with ln B near 0
            L.append(f"| {n} | {v['real_net']:+.2f}, {v['real_grid']:+.2f} | {P(v['p_net'])} | {v['p_net']['sigma']:.2f}σ | {100 * v['share_positive']:.2f}% | {even:.1f} ({stats.norm.isf(np.exp(-even / 2) / 2):.1f}σ by Wilks) | {v['agreement']['rms']:.3f} | {v['agreement']['slope']:.3f}{ok(v['pass'])} | {v['agreement_top']:.3f} |")
    fu = OUT / "evidence" / "bao_cmbprior" / "follow_up.json"
    why = (f" The gap is widest with the CMB prior: there the error ellipse of (w0, wa) is {json.loads(fu.read_text())['ellipse']['ratio']:.1f} times larger on that side, so the penalty for the two extra parameters is smaller "
           "(`scripts/63_evidence_cmb_checks.py`).") if fu.exists() else ""
    L += ["", f"At the same Δχ², ln B is higher where the best fit has wa < 0, the side on which the real data of every row lie, so the two tests can rank the same data differently.{why} "
          "Median ln B of the universes whose T lies within 0.5 of the real data's (number of universes):", "",
          "| Data | real data | universes with wa < 0 | with wa ≥ 0 | σ with Δχ² as the test | σ with ln B |", "|---|---|---|---|---|---|"]
    for n, r in done.items():
        if "lnb" in r:
            u = rows[n][1]
            near, neg = np.abs(u["T"] - r["T_real"]) < 0.5, u["p_w0wa"][:, -1] < 0
            L.append(f"| {n} | {r['lnb']['real_net']:+.2f} | " + " | ".join(f"{np.median(u['lnb'][near & k]):+.2f} ({(near & k).sum():,})" for k in (neg, ~neg)) + f" | {r['simulated']['sigma']:.2f}σ | {r['lnb']['p_net']['sigma']:.2f}σ |")
    L += ["", "![Answer](wilks_overview.png)", "", "## Shape of the distribution of T", "",
          "| Data | mean (2) | KS distance to χ² | 90% quantile (4.61) | 99% (9.21) | 99.9% (13.82) | best fits on w0 + wa = 0 | on wa = −3 |", "|---|---|---|---|---|---|---|---|"]
    for n, r in done.items():
        d, q = r["distribution"], r["distribution"]["quantiles"]
        L.append(f"| {n} | {d['mean']:.3f} | {d['ks']:.4f} | {q['0.9'][0]:.2f} | {q['0.99'][0]:.2f} | {q['0.999'][0]:.2f} | {100 * d['on_edge']['w0 + wa']:.1f}% | {100 * d['on_edge']['wa low']:.1f}% |")
    L += ["", "![Tails](wilks_tails.png)", "", "## Where Wilks' rule fails", "",
          "Share of universes with T at least as large as in the real data, split by the side on which the best fit lies, next to the same share for the model linearised at the truth, which obeys Wilks' rule exactly. The real data lie on the side wa < 0.", "",
          "| Data | wa < 0: simulated | linearised | wa ≥ 0: simulated | linearised |", "|---|---|---|---|---|"]
    for n, (r, u) in rows.items():
        if n in done:
            T, lin, neg = u["T"], u["T_lin"], u["p_w0wa"][:, -1] < 0
            L.append(f"| {n} | " + " | ".join(f"{(v[k] >= r['T_real']).mean():.5f}" for k in (neg, ~neg) for v in (T, lin)) + " |")
    L += ["", "## Diagnostics: simulated σ under other choices", "",
          "Wider box: w0 from −10 to 5 and wa from −20 to 10, as DES uses. All from 50,000 universes, so the first column differs a little from the answer above.", "",
          "| Data | DESI's limits | wider box | wider box, w0 + wa free | truth shifted by +2σ | by −2σ |", "|---|---|---|---|---|---|"]
    for n, r in done.items():
        d = r.get("diagnostics", {})
        cell = lambda k: f"{d[k]['sigma']:.2f}σ ({d[k]['sigma_ci95'][0]:.2f}–{d[k]['sigma_ci95'][1]:.2f})" if k in d else "—"  # noqa: E731,B023
        L.append(f"| {n} | " + " | ".join(cell(k) for k in ("same_universes", "wide", "open", "plus", "minus")) + " |")
    L += ["", "## Checks of the fitter", "",
          "| Data | real data: T − stage 1 (≤ 0.01) | χ² against the simulator (≤ 0.001) | fit above iminuit (≤ 0.01) | iminuit stuck higher | fit above the best grid node (≤ 0.01) | linearised model: KS p (> 0.001) |", "|---|---|---|---|---|---|---|"]
    for n, (r, _) in rows.items():
        c = r["checks"]
        g = c.get("grid_nodes")
        L.append(f"| {n} | {c['real']['T'] - c['real']['T_stage1']:+.5f}{ok(c['real']['pass'])} | {max(c['simulator']['max'].values()):.1e}{ok(c['simulator']['pass'])} | {c['minuit']['fit_above_minuit_max']:.1e}{ok(c['minuit']['pass'])} | "
                 f"{c['minuit']['minuit_above_fit_by_0.01']} of {c['minuit']['n']} | " + (f"{g['fit_above_node_max']:.1e}{ok(g['pass'])}" if g else "—") + f" | {c['linear']['ks_p']:.3f}{ok(c['linear']['pass'])} |")
    (OUT / "wilks_overview.md").write_bytes(("\n".join(L) + "\n").encode("utf-8"))
    show = {n: rows[n] for n in done}
    answer(show, OUT / "wilks_overview.png")
    tails(show, OUT / "wilks_tails.png")
    print(f"wilks_overview.md: {len(done)} rows, {checks.count(False)} of {len(checks)} checks miss")


if __name__ == "__main__":
    main()
