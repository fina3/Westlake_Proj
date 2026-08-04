"""Overlay the risk-set hazards of every training seed on one sheet.

The per-seed sheets (report/liu_panels_seed_*/09_hazard.png) each answer "what
do h_g and h_c look like for this policy". This one answers the different
question of whether that shape is a property of the model or of the seed, so it
draws the four seeds together and adds the fitted parameters as strips: if the
result replicates, each colour is a tight bundle rather than a fan.

Fitted curves rather than per-bin estimates, on purpose. Sixteen sets of binned
points with Wilson intervals is unreadable, and the per-bin view already exists
per seed; what carries here is whether the summaries agree.

Usage:
    python report/overlay_seeds.py --seeds 101 102 103 104
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Mirrors COND_COLOR/SURFACE in liu_figures.py rather than importing them: that
# module pulls in ray and gym at import time, which is a heavy dependency for a
# script that only reads JSON. Keep the two in step if the ramp changes.
COND_COLOR = {"0d": "#86b6ef", "1d": "#3987e5", "3d": "#256abf", "5d": "#104281"}
CONDS = ["0d", "1d", "3d", "5d"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#dcdcd8"


def load(seeds, panel_root):
    """summary.json per seed, keyed by seed."""
    out = {}
    for s in seeds:
        path = os.path.join(f"{panel_root}_seed_{s}", "summary.json")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} - run liu_figures.py for seed {s} first")
        with open(path) as fh:
            out[s] = json.load(fh)
    return out


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)


def curve_panel(ax, data, seeds, kind):
    """Fitted hazard curves, one thin line per seed, coloured by condition."""
    for cond in CONDS:
        for s in seeds:
            fit = data[s]["hazard"]["by_condition"][cond][
                "initiation" if kind == "init" else "termination"
            ]
            t0, t1 = float(fit["t_min"]), float(fit["t_max"])
            t = np.linspace(t0, t1, 200)
            if kind == "init":
                y = float(fit["floor"]) + float(fit["amp"]) * np.exp(-t / float(fit["tau"]))
            else:
                y = float(fit["intercept"]) + float(fit["slope_per_100"]) / 100.0 * t
            ax.plot(t, y, color=COND_COLOR[cond], lw=1.3, alpha=0.8, zorder=3,
                    solid_capstyle="round")
    _style(ax)
    ax.set_xlabel("Reunion time (steps)", color=INK_2, fontsize=9)


def strip_panel(ax, data, seeds, getter, ylabel, zero_base=True):
    """One dot per seed per condition - the spread IS the answer.

    Baselined at zero by default. These panels are read as "flat" or "ordered",
    and an axis cropped to the data range makes a 0.004 spread look like a
    trend; anchoring at zero keeps the eye honest about the effect size.
    """
    lo, hi = [], []
    for i, cond in enumerate(CONDS):
        vals = [getter(data[s]["hazard"]["by_condition"][cond]) for s in seeds]
        lo.append(min(vals))
        hi.append(max(vals))
        # Jitter is deterministic, not random: evenly spread so overlapping
        # seeds stay countable without a reproducibility caveat.
        offs = np.linspace(-0.13, 0.13, len(vals))
        ax.scatter([i + o for o in offs], vals, s=52, color=COND_COLOR[cond],
                   edgecolor=SURFACE, linewidth=0.9, zorder=3)
        ax.hlines(np.mean(vals), i - 0.27, i + 0.27, color=COND_COLOR[cond],
                  lw=2.0, zorder=2, alpha=0.55)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(CONDS)
    ax.set_xlim(-0.5, len(CONDS) - 0.5)
    if zero_base:
        ax.set_ylim(min(0.0, min(lo) * 1.15), max(hi) * 1.15)
    _style(ax)
    ax.set_xlabel("Isolation condition", color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def build(data, seeds):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), facecolor=SURFACE)
    fig.subplots_adjust(hspace=0.42, wspace=0.26)

    curve_panel(axes[0][0], data, seeds, "init")
    axes[0][0].set_yscale("log")
    # The 0d decay fit is ill-conditioned (there is barely a decay to fit, r2
    # runs 0.04-0.51), and one seed's curve dives four decades in the first few
    # steps. Unclipped it owns the log axis and flattens the part that carries
    # the result - the shared floor the other conditions settle onto.
    axes[0][0].set_ylim(5e-3, 5e-1)
    axes[0][0].set_ylabel("Initiation probability, $h_g$  (log)", color=INK_2, fontsize=9)
    axes[0][0].set_title("Initiation hazard $h_g$ - decays to a shared floor",
                         color=INK, fontsize=10.5, loc="left", pad=8)

    curve_panel(axes[0][1], data, seeds, "term")
    axes[0][1].set_ylabel("Termination probability, $h_c$", color=INK_2, fontsize=9)
    axes[0][1].set_title("Termination hazard $h_c$ - stays graded by isolation",
                         color=INK, fontsize=10.5, loc="left", pad=8)

    strip_panel(axes[1][0], data, seeds,
                lambda e: float(e["initiation"]["floor"]), "$h_g$ floor")
    axes[1][0].set_title("Fitted $h_g$ floor - flat across conditions",
                         color=INK, fontsize=10.5, loc="left", pad=8)

    strip_panel(axes[1][1], data, seeds,
                lambda e: float(e["termination"]["slope_per_100"]), "$h_c$ slope per 100 steps")
    axes[1][1].axhline(0.0, color=INK_2, lw=0.8, ls=(0, (4, 3)), alpha=0.7, zorder=1)
    axes[1][1].set_title("Fitted $h_c$ slope - ordered 0d < 1d < 3d < 5d",
                         color=INK, fontsize=10.5, loc="left", pad=8)

    handles = [plt.Line2D([], [], color=COND_COLOR[c], lw=2.6, label=c) for c in CONDS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985),
               frameon=False, ncol=4, fontsize=9.5, labelcolor=INK_2,
               columnspacing=1.4, handlelength=1.5)

    fig.suptitle("Risk-set hazards replicate across training seeds", x=0.055, y=0.985,
                 ha="left", color=INK, fontsize=14)
    fig.text(0.055, 0.945,
             f"{len(seeds)} independently seeded runs (seeds {', '.join(str(s) for s in seeds)}), "
             "identical rollout seed. Top row: one fitted curve per seed. "
             "Bottom row: one dot per seed, bar = mean.",
             ha="left", color=INK_2, fontsize=9.5)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    p.add_argument("--panel_root", type=str, default="report/liu_panels")
    p.add_argument("--out", type=str, default="report/liu_panels_overlay/10_hazard_seeds.png")
    args = p.parse_args()

    data = load(args.seeds, args.panel_root)
    fig = build(data, args.seeds)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {args.out}")

    # The numbers behind the strips, so the figure is checkable without reopening
    # four summary.json files.
    print(f"\n{'cond':>5} {'h_g floor mean+-sd':>22} {'h_c slope mean+-sd':>22} {'monotone':>9}")
    for cond in CONDS:
        fl = np.array([float(data[s]["hazard"]["by_condition"][cond]["initiation"]["floor"])
                       for s in args.seeds])
        sl = np.array([float(data[s]["hazard"]["by_condition"][cond]["termination"]["slope_per_100"])
                       for s in args.seeds])
        print(f"{cond:>5} {fl.mean():>12.4f} +- {fl.std(ddof=1):.4f} "
              f"{sl.mean():>12.4f} +- {sl.std(ddof=1):.4f}")
    ok = all(
        all(float(data[s]["hazard"]["by_condition"][CONDS[i]]["termination"]["slope_per_100"])
            < float(data[s]["hazard"]["by_condition"][CONDS[i + 1]]["termination"]["slope_per_100"])
            for i in range(len(CONDS) - 1))
        for s in args.seeds
    )
    print(f"\nh_c ordering 0d<1d<3d<5d holds in all {len(args.seeds)} seeds: {ok}")


if __name__ == "__main__":
    main()
