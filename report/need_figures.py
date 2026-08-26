"""Graphs of the social need N over an episode, for the recovering-clock arms.

report/social_need.py replays N(t) exactly from the cached rollouts and reports
it as two numbers per arm - the episode mean and its distance from the set
point. Those numbers say an arm is worse without saying how: a mean N of 0.58
is the same number whether N rode high all episode or spiked once and came
back. Slide 67 is about the shape, so this draws it.

Two figures, both replayed - no new episodes are run:

  need_<arm>.png        one arm, the four isolation conditions overlaid, so the
                        reunion transient is readable per condition.
  need_overlay_<c>.png  one condition, the arms overlaid, so what the recovery
                        constant R does to the whole trajectory is readable.

The arms are an ordinal series (R = none -> 5 -> 25 is an increasingly
persistent clock), so they get one hue light->dark, validated as an ordinal
ramp with scripts/validate_palette.js --ordinal --mode light. The flat control
is not a fourth step of that series - it is the baseline the series is measured
against - so it is drawn as a dashed near-black reference instead of a fourth
hue. Isolation duration keeps the blue ramp it has everywhere else in the
report; the arms are amber so the two orderings never read as one.

    conda activate marl && python report/need_figures.py
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from social_need import CONDS, need_trace, run_constants

# Mirrored from report/liu_figures.py rather than imported: that module pulls in
# ray, torch and the env at import time to *run* rollouts, and nothing here runs
# any - this reads the same cached npz social_need.py does.
COND_COLOR = {"0d": "#86b6ef", "1d": "#3987e5", "3d": "#256abf", "5d": "#104281"}

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "legend.frameon": False,
        "figure.dpi": 130,
    }
)

# Ordinal amber ramp: steps of one hue, light -> dark as the clock's memory gets
# longer. node scripts/validate_palette.js "#dfa52b,#b4780f,#7a4e05" --ordinal
# --mode light --surface "#fcfcfb" -> all checks pass (monotone lightness,
# adjacent dL >= 0.06, light end 2.14:1 on the surface, hue spread 9 deg).
ARMS = [
    # label,        panel dir,                            color,     dashes
    ("flat k_s (control)", "report/liu_panels_setpoint_seed_101", INK, (0, (5, 3))),
    ("K=25, no recovery", "report/liu_panels_K_25", "#dfa52b", None),
    ("K=25, R=5", "report/liu_panels_R_5", "#b4780f", None),
    ("K=25, R=25", "report/liu_panels_R_25", "#7a4e05", None),
]


def tidy(ax):
    """Recessive chrome: hairline y-grid, no top/right spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linewidth=1.0, color=GRID)
    ax.set_axisbelow(True)


def need_traces(panel_dir):
    """Per condition, the (episodes x steps) matrix of replayed N.

    social_need.need_table collapses this to a mean; the bands here need the
    episodes kept, so the replay is repeated rather than the table reused. The
    env check it reports is repeated too - a drifted replay must not be drawn.
    """
    c = run_constants(panel_dir)
    z = np.load(os.path.join(panel_dir, "rollouts.npz"))
    out = {}
    for cond in CONDS:
        key = cond.rstrip("d")
        contacts = z[f"contact_{key}"].astype(bool)
        distances = z[f"distance_{key}"]
        initial = z[f"initial_social_need_{key}"]
        final = z[f"final_social_need_{key}"]
        traces = np.stack(
            [
                need_trace(contacts[i], distances[i], initial[i], c)
                for i in range(contacts.shape[0])
            ]
        )
        err = float(np.abs(traces[:, -1] - final).max())
        if err > 1e-9:
            raise SystemExit(
                f"{panel_dir} {cond}: replay drifted from the env by {err:.2e} - "
                "the series would not be the need the policy was trained on"
            )
        out[cond] = traces
    return out, c


def mean_band(traces):
    """Mean over episodes and the half-width of a 95% CI on that mean."""
    m = traces.mean(axis=0)
    n = traces.shape[0]
    ci = 1.96 * traces.std(axis=0, ddof=1) / np.sqrt(n)
    return m, ci


def set_point_rule(ax, set_point):
    """The set point, labelled outside the axes.

    Inside would collide: the 0 d condition opens AT the set point and the
    converged arms end on it, so there is no in-plot spot the label can take
    that some series does not already occupy.
    """
    ax.axhline(set_point, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        f"set point\n{set_point:g}",
        xy=(1.0, set_point),
        xycoords=("axes fraction", "data"),
        xytext=(8, 0),
        textcoords="offset points",
        color=MUTED,
        fontsize=9.5,
        va="center",
        ha="left",
        linespacing=1.4,
        annotation_clip=False,
    )


def label_at(ax, series, k, text, color):
    """Direct-label a series at step k, on whichever side its own curve leaves free.

    A fixed offset puts the label on the curve whenever the local slope runs
    towards it, which is how the rising 0 d condition ends up underlined by its
    own line. So the side follows the slope: label below a rising segment,
    above a falling one.
    """
    lo = max(0, k - 5)
    hi = min(series.size - 1, k + 5)
    rising = series[hi] > series[lo]
    ax.annotate(
        text,
        (k, series[k]),
        textcoords="offset points",
        xytext=(7, -11 if rising else 6),
        color=color,
        fontsize=10,
        fontweight="bold",
        zorder=5,
        annotation_clip=False,
    )


def spread_index(series):
    """(step, gap) where the lines are furthest apart, for direct labels.

    Largest MINIMUM gap rather than largest spread: early in the episode the
    high-isolation conditions sit on top of each other while the spread is at
    its widest, and labels placed there would land on the same point.

    The gap is returned as well because on some panels there is no good step -
    in the 0 d condition three of the four arms sit on the set point for the
    whole episode. The caller drops the labels there and lets the legend carry
    identity alone, rather than stacking four labels on one line.
    """
    stacked = np.vstack(series)
    if stacked.shape[0] < 2:
        return stacked.shape[1] // 2, np.inf
    gaps = np.min(np.diff(np.sort(stacked, axis=0), axis=0), axis=0)
    # Keep the label off the right edge so it has room to sit.
    gaps = gaps[: int(stacked.shape[1] * 0.88)]
    k = int(np.argmax(gaps))
    return k, float(gaps[k])


# In data units on a 0-1 y-axis: roughly the height of a 10pt label on these
# figures, so anything tighter would have labels overlapping their neighbours.
LABEL_MIN_GAP = 0.05


def fig_by_condition(name, panel_dir):
    """One arm: N(t) per isolation condition."""
    traces, c = need_traces(panel_dir)
    steps = np.arange(traces["0d"].shape[1])

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    means = {}
    for cond in CONDS:
        m, ci = mean_band(traces[cond])
        means[cond] = m
        ax.fill_between(steps, m - ci, m + ci, color=COND_COLOR[cond], alpha=0.15, lw=0)
        ax.plot(steps, m, color=COND_COLOR[cond], lw=2.0, label=f"{cond[0]} d", zorder=3)

    k, gap = spread_index([means[c_] for c_ in CONDS])
    if gap >= LABEL_MIN_GAP:
        for cond in CONDS:
            label_at(ax, means[cond], k, f"{cond[0]} d", COND_COLOR[cond])

    set_point_rule(ax, c["social_set_point"])

    ax.set_xlim(-4, steps[-1])
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, steps[-1] + 1, 50))
    ax.set_xlabel("Time from reunion (episode steps)")
    ax.set_ylabel("Social need $N$")
    ax.set_title(f"Social need across reunion — {name}", loc="left", pad=46)
    ax.annotate(
        f"{describe(c)}  ·  {traces['0d'].shape[0]} episodes per condition\n"
        "band is 95% CI across episodes of ONE trained policy — not across seeds",
        xy=(0, 1.015),
        xycoords="axes fraction",
        fontsize=9.5,
        color=MUTED,
        va="bottom",
        linespacing=1.5,
    )
    ax.legend(
        title="Prior isolation",
        loc="upper right",
        ncol=4,
        columnspacing=1.1,
        handlelength=1.4,
        fontsize=10,
        title_fontsize=10,
        labelcolor=INK_SECONDARY,
    )
    tidy(ax)
    return fig


def fig_overlay(cond, arms):
    """One condition: N(t) per arm."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    means, drawn = {}, []
    set_point = None
    for name, panel_dir, color, dashes in arms:
        traces, c = need_traces(panel_dir)
        set_point = c["social_set_point"]
        m, ci = mean_band(traces[cond])
        means[name] = m
        drawn.append((name, color))
        steps = np.arange(m.size)
        ax.fill_between(steps, m - ci, m + ci, color=color, alpha=0.12, lw=0)
        ax.plot(
            steps,
            m,
            color=color,
            lw=2.0,
            ls="-" if dashes is None else dashes,
            label=name,
            zorder=3,
        )

    k, gap = spread_index([means[n] for n, _ in drawn])
    if gap >= LABEL_MIN_GAP:
        for name, color in drawn:
            label_at(ax, means[name], k, name, color)

    set_point_rule(ax, set_point)

    steps_n = means[drawn[0][0]].size
    ax.set_xlim(-4, steps_n - 1)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, steps_n, 50))
    ax.set_xlabel("Time from reunion (episode steps)")
    ax.set_ylabel("Social need $N$")
    ax.set_title(
        f"Social need across reunion — {cond[0]} d isolation", loc="left", pad=46
    )
    ax.annotate(
        "recovering clock: $k_{s,eff} = k_s e^{-\\ell/K}$, "
        "$\\ell$ decaying by $e^{-1/R}$ per step apart\n"
        "band is 95% CI across episodes of ONE trained policy — not across seeds",
        xy=(0, 1.015),
        xycoords="axes fraction",
        fontsize=9.5,
        color=MUTED,
        va="bottom",
        linespacing=1.5,
    )
    ax.legend(
        loc="upper right",
        ncol=2,
        columnspacing=1.1,
        handlelength=1.8,
        fontsize=10,
        labelcolor=INK_SECONDARY,
    )
    tidy(ax)
    return fig


def describe(c):
    bits = [f"$k_s$={c['social_satiation_rate']:g}", f"$k_b$={c['social_build_rate_reunion']:g}"]
    bits.append("flat $k_s$" if c["social_satiation_decay_scale"] is None
                else f"K={c['social_satiation_decay_scale']:g}")
    if c["social_satiation_recovery_scale"] is not None:
        bits.append(f"R={c['social_satiation_recovery_scale']:g}")
    return "  ·  ".join(bits)


def slug(name):
    return (
        name.replace(" (control)", "").replace("$", "").replace(",", "")
        .replace(" ", "_").replace("=", "").lower()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=str, default="report/need_panels")
    p.add_argument(
        "--overlay_conds",
        nargs="+",
        default=["5d", "0d"],
        help="conditions to draw the arm overlay for",
    )
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    arms = [a for a in ARMS if os.path.exists(os.path.join(a[1], "rollouts.npz"))]
    missing = [a[0] for a in ARMS if a not in arms]
    if missing:
        print("skipped, no cached rollouts: " + ", ".join(missing))

    for name, panel_dir, _, _ in arms:
        fig = fig_by_condition(name, panel_dir)
        path = os.path.join(args.out_dir, f"need_{slug(name)}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")

    for cond in args.overlay_conds:
        fig = fig_overlay(cond, arms)
        path = os.path.join(args.out_dir, f"need_overlay_{cond}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
