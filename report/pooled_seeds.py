"""Pooled risk-set hazards across every training seed - one estimate, all data.

The overlay figure (overlay_seeds.py) draws four fits side by side to show they
agree. This one instead asks what the answer *is* once all four seeds are used,
by pooling the risk sets:

    h(bin) = sum_seeds N_events / sum_seeds t_at_risk

Pooling the counts, not averaging the four per-seed ratios. A hazard is a ratio
of an event count to the time actually spent at risk, and those denominators
differ sharply between seeds and bins - a 5d agent that sits in contact has
almost no gap time to initiate from. Averaging ratios would weight a bin
estimated from 20 at-risk steps the same as one estimated from 1500 and would
not be an unbiased estimate of the underlying hazard; summing numerator and
denominator separately is the standard pooled estimator and is what the
per-seed code already does across episodes within a seed.

The payoff is precision: roughly 4x the risk set per bin, so Wilson intervals
tighten by about half. It is not a licence to admit bins that were too thin to
trust per seed - the inclusion threshold scales with the pooling, so a bin must
still cover the same fraction of episode time (see --min_risk).

Usage:
    python report/pooled_seeds.py --seeds 101 102 103 104
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hazard_stats import fit_decay, fit_line, wilson_ci

COND_COLOR = {"0d": "#86b6ef", "1d": "#3987e5", "3d": "#256abf", "5d": "#104281"}
CONDS = ["0d", "1d", "3d", "5d"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#dcdcd8"

# The per-seed panels' --min_risk default; the pooled default is this x n_seeds.
PER_SEED_MIN_RISK = 30


def load(seeds, panel_root):
    out = {}
    for s in seeds:
        path = os.path.join(f"{panel_root}_seed_{s}", "summary.json")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} - run liu_figures.py for seed {s} first")
        with open(path) as fh:
            out[s] = json.load(fh)
    return out


def pool(data, seeds, min_risk):
    """Sum events and at-risk steps across seeds, then take the ratio."""
    pooled = {}
    for cond in CONDS:
        pooled[cond] = {}
        for key in ("init", "term"):
            centers = None
            ev = at = None
            for s in seeds:
                b = data[s]["hazard"]["by_condition"][cond]["bins"][key]
                c = np.asarray(b["center"], float)
                if centers is None:
                    centers, ev, at = c, np.zeros_like(c), np.zeros_like(c)
                elif not np.array_equal(centers, c):
                    raise SystemExit(
                        f"bin centers differ between seeds for {cond}/{key}; "
                        "pooling requires the same --hazard_bins and episode length"
                    )
                ev = ev + np.asarray(b["events"], float)
                at = at + np.asarray(b["at_risk_steps"], float)

            h = np.full_like(centers, np.nan)
            lo = np.full_like(centers, np.nan)
            hi = np.full_like(centers, np.nan)
            for i in range(len(centers)):
                if at[i] > 0:
                    h[i], lo[i], hi[i] = wilson_ci(ev[i], at[i])

            fit = (fit_decay if key == "init" else fit_line)(centers, h, at, min_risk)
            pooled[cond][key] = {
                "center": centers, "events": ev, "at_risk": at,
                "h": h, "lo": lo, "hi": hi, "fit": fit,
            }
    return pooled


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)


def panel(ax, pooled, key, min_risk, logy=False):
    """Draw one hazard panel; returns the count of points left off the axis."""
    for cond in CONDS:
        d = pooled[cond][key]
        color = COND_COLOR[cond]
        solid = (d["at_risk"] >= min_risk) & np.isfinite(d["h"])

        # vlines rather than errorbar: a Wilson interval is not centred on p,
        # so it cannot be written as a +/- pair without misplacing one end.
        ax.vlines(d["center"][solid], d["lo"][solid], d["hi"][solid],
                  color=color, lw=1.0, alpha=0.55, zorder=2)
        ax.plot(d["center"][solid], d["h"][solid], linestyle="none", marker="o",
                markersize=5.5, color=color, alpha=0.9, markeredgecolor=SURFACE,
                markeredgewidth=0.9, zorder=3)

        # Under-powered bins stay visible but hollow. Even pooled, the 3d/5d
        # agents have almost no early gap time, and hiding those bins would
        # hide the reason their h_g is unestimable there.
        thin = ~solid & np.isfinite(d["h"])
        ax.scatter(d["center"][thin], d["h"][thin], s=30, facecolors="none",
                   edgecolors=color, linewidths=0.9, alpha=0.65, zorder=2)

        fit = d["fit"]
        if fit is not None:
            t = np.linspace(fit["t_min"], fit["t_max"], 200)
            if key == "init":
                y = fit["floor"] + fit["amp"] * np.exp(-t / fit["tau"])
            else:
                y = fit["intercept"] + fit["slope_per_100"] / 100.0 * t
            ax.plot(t, y, color=color, lw=2.0, alpha=0.95, zorder=4,
                    solid_capstyle="round")

    # Scale to the estimable bins only, as the per-seed panels do. The 0d
    # termination bin at t=12 sits at h = 0.98 on 41 at-risk steps; left to set
    # the axis it flattens every curve that is actually supported by data. What
    # falls off is counted and reported rather than quietly dropped.
    ok = [(d["at_risk"] >= min_risk) & np.isfinite(d["h"]) for d in
          (pooled[c][key] for c in CONDS)]
    solid_hi = np.concatenate([pooled[c][key]["hi"][m] for c, m in zip(CONDS, ok)])
    solid_h = np.concatenate([pooled[c][key]["h"][m] for c, m in zip(CONDS, ok)])
    top = float(np.nanmax(solid_hi)) * 1.35
    off = sum(int(np.sum(np.isfinite(pooled[c][key]["h"]) & ~m & (pooled[c][key]["h"] > top)))
              for c, m in zip(CONDS, ok))

    if logy:
        floor = float(np.nanmin(solid_h[solid_h > 0])) if np.any(solid_h > 0) else 1e-3
        ax.set_ylim(floor * 0.5, top)
    else:
        ax.set_ylim(0, top)

    _style(ax)
    ax.set_xlabel("Reunion time (steps)", color=INK_2, fontsize=9)
    return off


def build(pooled, seeds, min_risk):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(wspace=0.22)

    axes[0].set_yscale("log")
    off_init = panel(axes[0], pooled, "init", min_risk, logy=True)
    axes[0].set_ylabel("Contact initiation probability, $h_g$  (log)", color=INK_2, fontsize=9)
    axes[0].set_title("Initiation hazard  $h_g = N_{init}/\\Sigma t_{gap}$",
                      color=INK, fontsize=11, loc="left", pad=8)

    off_term = panel(axes[1], pooled, "term", min_risk)
    axes[1].set_ylabel("Contact termination probability, $h_c$", color=INK_2, fontsize=9)
    axes[1].set_title("Termination hazard  $h_c = N_{term}/\\Sigma t_{contact}$",
                      color=INK, fontsize=11, loc="left", pad=8)

    handles = [plt.Line2D([], [], color=COND_COLOR[c], lw=2.6, label=c) for c in CONDS]
    # Below the panels, not top-right: the subtitle runs the full width, and a
    # top-anchored legend lands on top of it.
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               frameon=False, ncol=4, fontsize=10, labelcolor=INK_2,
               columnspacing=2.2, handlelength=1.6)

    fig.suptitle("Risk-set hazards, pooled over all training seeds", x=0.055, y=1.05,
                 ha="left", color=INK, fontsize=14)
    fig.text(0.055, 0.975,
             f"Events and at-risk steps summed over seeds {', '.join(str(s) for s in seeds)} "
             f"before taking the ratio. Bars are 95% Wilson intervals; hollow points are bins "
             f"under {min_risk} pooled at-risk steps and are excluded from the fits.",
             ha="left", color=INK_2, fontsize=9.5)

    for ax, off in ((axes[0], off_init), (axes[1], off_term)):
        if off:
            ax.text(0.985, 0.965, f"{off} under-powered point{'s' if off > 1 else ''} above axis",
                    transform=ax.transAxes, ha="right", va="top",
                    color=INK_2, fontsize=8.5, style="italic")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    p.add_argument("--panel_root", type=str, default="report/liu_panels")
    # Scales with the pooling: default is PER_SEED_MIN_RISK * n_seeds, so a bin
    # must still cover the same *fraction* of episode time as it did per seed.
    #
    # A fixed 30 is wrong here, and not only cosmetically. The 0d termination
    # bin at t=12 holds 41 pooled at-risk steps - hollow in every per-seed panel,
    # but solid against a fixed 30 - and it sits at h = 0.98, because 0d agents
    # are barely ever in contact that early and break it at once when they are.
    # Admitting it flips the fitted 0d slope from ~0 to -0.011 and, being the
    # largest solid upper bound, it also sets the y-axis and flattens every
    # curve that is actually supported. Same standard, more data.
    p.add_argument("--min_risk", type=int, default=None,
                   help="default: 30 * n_seeds")
    p.add_argument("--out_dir", type=str, default="report/liu_panels_pooled")
    args = p.parse_args()

    min_risk = args.min_risk if args.min_risk is not None else PER_SEED_MIN_RISK * len(args.seeds)
    data = load(args.seeds, args.panel_root)
    pooled = pool(data, args.seeds, min_risk)

    os.makedirs(args.out_dir, exist_ok=True)
    out_png = os.path.join(args.out_dir, "11_hazard_pooled.png")
    build(pooled, args.seeds, min_risk).savefig(
        out_png, dpi=170, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out_png}")

    print(f"\npooled over {len(args.seeds)} seeds: {args.seeds}")
    print(f"\n{'cond':>5} {'h_g tau':>9} {'h_g floor':>10} {'h_g r2':>8} "
          f"{'h_c slope/100':>14} {'bins fit':>9} {'risk steps':>11}")
    print("-" * 72)
    out = {"seeds": args.seeds, "min_risk": min_risk, "by_condition": {}}
    for cond in CONDS:
        fi = pooled[cond]["init"]["fit"]
        ft = pooled[cond]["term"]["fit"]
        risk = int(pooled[cond]["init"]["at_risk"].sum() + pooled[cond]["term"]["at_risk"].sum())
        print(f"{cond:>5} {fi['tau']:>9.0f} {fi['floor']:>10.4f} {fi['r2']:>8.2f} "
              f"{ft['slope_per_100']:>14.4f} {ft['n_bins_used']:>9d} {risk:>11d}")
        out["by_condition"][cond] = {
            "initiation": fi,
            "termination": ft,
            "bins": {
                k: {kk: v[kk].tolist() for kk in ("center", "events", "at_risk", "h", "lo", "hi")}
                for k, v in pooled[cond].items()
            },
        }

    out_json = os.path.join(args.out_dir, "summary.json")
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
