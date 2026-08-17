"""Need by isolation condition, across arms, as a figure rather than a line chart.

TensorBoard draws scalars as a connected line whatever the step axis means, so
the by_day tags come out with segments running through 2d and 4d - conditions
that do not exist. Fine for reading a value off the tooltip, wrong on a slide.

This renders the same three numbers with the conditions on a categorical axis,
markers where there is data, error bars from the 60 episodes behind each point,
and the set point drawn in. The dotted connector is a reading aid between
ordered conditions, not an interpolation: there is nothing between 3d and 5d.

    conda activate marl && python report/need_by_day_figure.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from liu_figures import AXIS, GRID, INK_SECONDARY, MUTED, SURFACE
from social_need import CONDS, SETTLE_WINDOW, need_table

# The arms are ordered by K, so they take the same light -> dark ramp the
# conditions use elsewhere; the control is outside that order and sits in grey.
ARMS = [
    ("control k_s=.01", "report/liu_panels_setpoint_seed_101", "#898781"),
    ("K=25", "report/liu_panels_K_25", "#86b6ef"),
    ("K=50", "report/liu_panels_K_50", "#3987e5"),
    ("K=100", "report/liu_panels_K_100", "#104281"),
]

PANELS = [
    ("mean_need", None, "Mean need over the episode",
     "Averages the recovery descent in with everything after it"),
    ("settled_mean", "settled_sem", f"Settled need (last {SETTLE_WINDOW} steps)",
     "After every arm has recovered: regulation quality alone"),
    ("final_need", "final_sem", "Final need",
     "The last step of the episode"),
]


def main(out="report/liu_panels_by_day_overlay/00_need_by_day.png"):
    # Written into a panel dir so tb_publish picks it up the way it picks up
    # kb_overlay and ks_overlay, and the figure sits in TensorBoard next to the
    # by_day scalars it is the honest version of.
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # Paths are repo-relative, like every other script here: run from the root.
    tables = {name: need_table(d) for name, d, _ in ARMS if os.path.exists(d)}
    if not tables:
        raise SystemExit(
            "no panel dirs found - run from the repo root, not from report/"
        )
    x = np.arange(len(CONDS))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharex=True)
    for ax, (key, sem_key, title, subtitle) in zip(axes, PANELS):
        set_point = None
        for name, _, color in ARMS:
            if name not in tables:
                continue
            t = tables[name]
            set_point = t[CONDS[0]]["set_point"]
            y = [t[c][key] for c in CONDS]
            err = [t[c][sem_key] for c in CONDS] if sem_key else None
            ax.errorbar(
                x, y, yerr=err, color=color, lw=1.2, ls=":", marker="o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2,
                capsize=3, elinewidth=1.2, label=name, zorder=3,
            )
        ax.axhline(set_point, color=MUTED, lw=1.0, ls="--", zorder=1)
        ax.annotate(
            f"set point {set_point:g}", (len(CONDS) - 1, set_point),
            textcoords="offset points", xytext=(4, 4), color=MUTED, fontsize=9,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("d", "") for c in CONDS])
        ax.set_xlim(-0.35, len(CONDS) - 0.45)
        ax.set_xlabel("Isolation duration (days)")
        ax.set_title(title, loc="left", pad=14)
        ax.annotate(
            subtitle, (0, 1), xycoords="axes fraction",
            textcoords="offset points", xytext=(0, 6), fontsize=9,
            color=INK_SECONDARY,
        )
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)

    axes[0].set_ylabel("Social need N")
    # Error bars only where there is a spread to show: the episode mean's own
    # spread is dominated by the starting need, which is fixed by condition,
    # so an interval there would describe the draw and not the policy.
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
