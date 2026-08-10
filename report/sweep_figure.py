"""One sheet comparing the k_s arms across the four isolation conditions.

Slide 37 sweeps the satiation rate k_s over {.01, .005, .0025} and asks what it
does to behaviour and to the initiation hazard. Each arm's answer already
exists as its own report/liu_panels*/ sheet, but a panel cannot be laid over
another panel, so reading the sweep meant opening three summary.json files and
building the table by hand.

This is the overlay. One line per arm, deprivation day on the x-axis, so the
question the sweep asks - does lowering k_s move this metric, and in which
direction - is answered by whether the three lines separate and in what order.

Deliberately a static sheet rather than TensorBoard scalars. That was tried and
reverted: each series here is four values at days 0, 1, 3 and 5, and a step
slider renders four points against an unevenly spaced categorical axis as a
time series it is not - drawing ticks where no data exists and interpolating
between the vertices. See report/tb_publish.py.

Colour carries the arm, not the condition, which is the opposite of
overlay_seeds.py: there the question was whether seeds agree, here it is
whether arms differ. The control is grey because it is the reference the other
two are read against.

Usage:
    python report/ks_sweep_figure.py
    python report/ks_sweep_figure.py --arms 0.01=report/liu_panels_setpoint_seed_101 ...
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Style comes from overlay_seeds rather than a second copy of the palette. That
# module is pure json/numpy/matplotlib - unlike liu_figures, which pulls in ray
# and gym at import time - so importing it here stays cheap.
from overlay_seeds import GRID, INK, INK_2, SURFACE, _style

CONDS = ["0d", "1d", "3d", "5d"]
DAYS = [0, 1, 3, 5]

# The control is held at neutral grey - it is the shipped rate the other arms
# depart from, not a third treatment - and the rest take the warm ramp in the
# order given. Assigned by position rather than by a fixed label->colour map,
# because the control is not always at one end: the k_s ladder brackets it at
# the top (.01 / .005 / .0025) while the k_b ladder brackets it in the middle
# (.001 / .002 / .004), and a map keyed by value cannot express that.
CONTROL_COLOR = "#8a8a85"
TREATMENT_RAMP = ["#d08b2c", "#a8442a", "#5b7f5a", "#7a4b86"]

SWEEPS = {
    "ks": {
        "arms": [("0.01", "report/liu_panels_setpoint_seed_101"),
                 ("0.005", "report/liu_panels_ks_0.005"),
                 ("0.0025", "report/liu_panels_ks_0.0025")],
        "control": "0.01",
        "symbol": "k_s",
        "out": "report/liu_panels_ks_overlay/11_ks_sweep.png",
    },
    "kb": {
        "arms": [("0.001", "report/liu_panels_kb_0.001"),
                 ("0.002", "report/liu_panels_kb_0.002"),
                 ("0.004", "report/liu_panels_kb_0.004")],
        "control": "0.002",
        "symbol": "k_{b,reunion}",
        "out": "report/liu_panels_kb_overlay/11_kb_sweep.png",
    },
}


def arm_colors(arms, control):
    ramp = iter(TREATMENT_RAMP)
    return {label: (CONTROL_COLOR if label == control else next(ramp))
            for label, _ in arms}

# (summary.json key, axis label, panel title)
BEHAVIOR = [
    ("total_contact", "steps per episode", "Total contact"),
    ("mean_bout_duration", "steps", "Mean bout duration"),
    ("bout_count", "bouts per episode", "Bout count"),
    ("mean_distance", "grid cells", "Mean partner distance"),
]

# (getter, axis label, panel title) against the fitted initiation hazard.
HAZARD = [
    (lambda f: float(f["r2"]), "$r^2$", "Initiation fit quality"),
    (lambda f: float(f["tau"]), "steps", r"Initiation $\tau$"),
    (lambda f: float(f["floor"]), "per-step probability", "Initiation floor"),
]


def load(arms):
    """summary.json per arm, keyed by the arm label."""
    out = {}
    for label, panel_dir in arms:
        path = os.path.join(panel_dir, "summary.json")
        if not os.path.exists(path):
            raise SystemExit(
                f"missing {path} - run liu_figures.py for the {label} arm first")
        with open(path) as fh:
            out[label] = json.load(fh)
    return out


def _day_axis(ax):
    # Categorical positions, not the day values. Plotted at their true spacing
    # the 1d-to-3d gap is twice the 0d-to-1d gap and the eye reads a slope that
    # is an artefact of the ladder, not of the data.
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(CONDS)
    ax.set_xlim(-0.3, len(CONDS) - 0.7)
    _style(ax)
    ax.set_xlabel("Isolation condition", color=INK_2, fontsize=9)


def behavior_panel(ax, data, arms, colors, metric, ylabel, title):
    """One line per arm with its 95% CI as a band."""
    for label, _ in arms:
        s = data[label]["summary"]
        mean = np.array([s[c][metric]["mean"] for c in CONDS])
        ci = np.array([s[c][metric]["ci95"] for c in CONDS])
        x = np.arange(len(CONDS))
        # The band is drawn even where it is thinner than the line: 60 episodes
        # per condition makes most of these intervals invisible, and that
        # tightness is itself the reason the arm ordering can be trusted.
        ax.fill_between(x, mean - ci, mean + ci, color=colors[label],
                        alpha=0.18, lw=0, zorder=2)
        ax.plot(x, mean, color=colors[label], lw=1.8, marker="o", ms=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=3)
    _day_axis(ax)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left", pad=8)


def hazard_panel(ax, data, arms, colors, getter, ylabel, title):
    """Fitted initiation-hazard parameters, with unfittable conditions marked.

    A gap in a line here is a finding, not a hole in the data: at k_s = 0.0025
    the 5d arm stays in contact so persistently that no hazard bin clears the
    at-risk floor. Dropping the point silently would leave a line that simply
    stops, which reads as an incomplete run, so the position is marked hollow
    on the axis and called out in the caption.
    """
    missing = []
    for label, _ in arms:
        by_cond = data[label]["hazard"]["by_condition"]
        xs, ys = [], []
        for i, c in enumerate(CONDS):
            fit = by_cond[c].get("initiation")
            if fit is None:
                missing.append((i, label))
                continue
            xs.append(i)
            ys.append(getter(fit))
        ax.plot(xs, ys, color=colors[label], lw=1.8, marker="o", ms=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=3)
    _day_axis(ax)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left", pad=8)

    lo, hi = ax.get_ylim()
    for i, label in missing:
        ax.scatter([i], [lo + 0.04 * (hi - lo)], s=46, facecolor="none",
                   edgecolor=colors[label], linewidth=1.4, zorder=4)
    ax.set_ylim(lo, hi)
    return missing


def build(data, arms, cfg):
    colors, sym, control = cfg["colors"], cfg["symbol"], cfg["control"]
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.6), facecolor=SURFACE)
    fig.subplots_adjust(hspace=0.44, wspace=0.30)

    for ax, (metric, ylabel, title) in zip(axes[0], BEHAVIOR):
        behavior_panel(ax, data, arms, colors, metric, ylabel, title)

    # Every hazard panel reports the same unfittable cells, so collapse them:
    # the caption names each one once, not once per panel that drew it hollow.
    missing = []
    for ax, (getter, ylabel, title) in zip(axes[1], HAZARD):
        for cell in hazard_panel(ax, data, arms, colors, getter, ylabel, title):
            if cell not in missing:
                missing.append(cell)

    # Fourth cell of the hazard row carries the initiation event counts, which
    # is what tells a clean fit from one with nothing under it - the k_s=0.0025
    # 5d cell is unfittable because it has 64 events against the control's 238,
    # and without this panel that looks like a modelling choice.
    ax = axes[1][3]
    for label, _ in arms:
        by_cond = data[label]["hazard"]["by_condition"]
        counts = [float(sum(by_cond[c]["bins"]["init"]["events"])) for c in CONDS]
        ax.plot(range(len(CONDS)), counts, color=colors[label], lw=1.8,
                marker="o", ms=4.5, markeredgecolor=SURFACE,
                markeredgewidth=0.9, zorder=3)
    _day_axis(ax)
    ax.set_ylim(0, None)
    ax.set_ylabel("initiation events (60 episodes)", color=INK_2, fontsize=9)
    ax.set_title("Events behind each fit", color=INK, fontsize=10.5, loc="left", pad=8)

    handles = [plt.Line2D([], [], color=colors[l], lw=2.6,
                          label=f"${sym}$ = {l}" + (" (control)" if l == control else ""))
               for l, _ in arms]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985),
               frameon=False, ncol=len(arms), fontsize=9.5, labelcolor=INK_2,
               columnspacing=1.4, handlelength=1.5)

    fig.suptitle(cfg["title"], x=0.045, y=0.985, ha="left", color=INK, fontsize=14)
    # The checkpoint is in the caption because the fit-quality panel changes
    # conclusion without it. Read at the control's best-over-4000-iterations
    # checkpoint, r2 rose monotonically with slower satiation; matched to the
    # arms' budget the control gains 0.86/0.93/0.93 and the ordering is gone.
    # A sheet that shows the panel without saying which checkpoint it came from
    # is one that can be read either way.
    ckpts = {os.path.basename(str(data[l]["checkpoint"]).rstrip("/")) for l, _ in arms}
    stamp = ckpts.pop() if len(ckpts) == 1 else "MIXED CHECKPOINTS - not comparable"
    note = ("One seed (101) per arm, 60 episodes per condition, rolled out under each "
            f"arm's own trained dynamics, all at {stamp}. Bands are 95% CIs. "
            "Conditions are drawn at equal spacing, not at their true day values.")
    if missing:
        note += ("  Hollow marks: no fittable initiation hazard - "
                 + ", ".join(f"${sym}$={l} at {CONDS[i]}" for i, l in missing)
                 + " stays in contact, so no bin clears the at-risk floor.")
    fig.text(0.045, 0.942, note, ha="left", color=INK_2, fontsize=9.5)
    return fig


TITLES = {
    "ks": "Slower satiation raises contact; it does not clean up the initiation fit",
    "kb": "Faster reunion rebuild raises the initiation hazard at every condition",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", choices=sorted(SWEEPS), default="ks",
                   help="which sweep to draw; selects arms, control and symbol")
    p.add_argument("--arms", type=str, nargs="+", default=None,
                   help="label=panel_dir pairs, ordered; overrides --sweep's arms")
    p.add_argument("--control", type=str, default=None,
                   help="label of the reference arm, drawn grey; overrides --sweep's")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    spec = SWEEPS[args.sweep]
    arms = [tuple(a.split("=", 1)) for a in args.arms] if args.arms else spec["arms"]
    control = args.control or spec["control"]
    if control not in {label for label, _ in arms}:
        raise SystemExit(f"control '{control}' is not one of the arms")
    if len(arms) > len(TREATMENT_RAMP) + 1:
        raise SystemExit(f"only {len(TREATMENT_RAMP) + 1} arms have colours")

    cfg = {"colors": arm_colors(arms, control), "control": control,
           "symbol": spec["symbol"], "title": TITLES[args.sweep]}
    out = args.out or spec["out"]

    data = load(arms)
    fig = build(data, arms, cfg)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
