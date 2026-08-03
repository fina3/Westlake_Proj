"""Liu-parallel behavioural panels for the social homeostasis policy.

Rolls the trained policy out with the isolation condition *forced* (so every
condition gets the same episode count) and renders the eight panels that
parallel Liu et al. Figures 1c/1d/1e/1j, plus the bout and latency panels and
the model-internal initial-need curve.

Everything is computed from the per-step contact and distance traces the
environment already records (env.contact_history, env.distance_history), not
from the aggregate custom_metrics in progress.csv, so each rollout episode is
one point on the scatter panels.

Figures are written twice: as PNGs for slides, and as TensorBoard image
summaries under --logdir so they sit alongside the training curves.

    conda activate marl
    python report/liu_figures.py --checkpoint_dir results/social_homeostasis_solitude_fix

Conventions that the panels depend on, stated once here:
  * Contact is exact cell co-occupancy (env.detect_contact), so "distance 0"
    and "in contact" are the same event.
  * Distance is Manhattan distance in GRID CELLS on the 8x8 arena. There is no
    centimetre conversion in this environment, so the axis is never labelled cm.
  * A bout starts at any step where contact goes 0 -> 1, and also at t=1 if the
    episode opens in contact. That last case is why this counts from t=1 rather
    than t=2: an episode that opens in contact really does contain a bout.
  * Latency for an episode that never makes contact is assigned the episode
    length (300). The count of such episodes is printed and annotated on the
    panel, since that convention otherwise hides them inside the distribution.
"""

import argparse
import json
import os
import random
import sys

# Run from anywhere: the env, the config and the eval helpers all live in the
# repo root, which is this file's parent.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import ray
import torch
from matplotlib.patches import Patch
from ray.rllib.agents.ppo import PPOTrainer

from analyze_social_policy import find_best_checkpoint, force_condition
from current_config_xy import get_config, resolve_seed
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS,
    SocialHomeostasis_fullobs,
)

STAY = 4

# Ordinal ramp, not a categorical one: isolation duration is an ordered
# magnitude, so the four conditions read light -> dark in one hue. Steps 250 /
# 400 / 500 / 650 of the blue ramp; validated with
# scripts/validate_palette.js --ordinal --mode light (monotone lightness,
# all adjacent gaps >= 0.06, light end 2.06:1 on the surface, hue spread 3deg).
COND_COLOR = {0: "#86b6ef", 1: "#3987e5", 3: "#256abf", 5: "#104281"}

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


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--num_gpus", type=float, default=0)
    p.add_argument("--checkpoint_dir", type=str, required=True)
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="specific checkpoint path; default picks best by pooled reward",
    )
    p.add_argument("--condition", type=str, default="SocialHomeostasis_fullobs")
    p.add_argument("--episodes", type=int, default=60, help="per condition")
    p.add_argument("--raster_episodes", type=int, default=30, help="rows per raster panel")
    # 15 bins of 20 steps. Liu's 1j uses 5 bins of 2 min over a 10 min reunion,
    # but this policy satiates inside the first fifth of the episode, so mirroring
    # their bin count compresses the whole effect into a single point. Finer bins
    # resolve the decay; the timescale difference is itself a result.
    p.add_argument("--bins", type=int, default=15, help="time bins for the satiation panel")
    # Coarser than the satiation bins on purpose: a hazard is a ratio over the
    # steps actually spent at risk, so each bin needs enough of them to be
    # estimable. 12 bins of 25 steps keeps most bins in the hundreds.
    p.add_argument("--hazard_bins", type=int, default=12, help="time bins for the hazard panel")
    p.add_argument(
        "--min_risk",
        type=int,
        default=30,
        help="at-risk steps a hazard bin needs to be fitted rather than drawn hollow",
    )
    p.add_argument("--out_dir", type=str, default="report/liu_panels")
    p.add_argument(
        "--logdir",
        type=str,
        default="results/liu_panels",
        help="TensorBoard run directory for the image summaries",
    )
    # Must match the trained model, or the restored weights will not load.
    p.add_argument("--l2_curr", type=float, default=0.01)
    p.add_argument("--l2_inp", type=float, default=0)
    p.add_argument("--coop_window", type=int, default=2)
    p.add_argument("--randomize_loc", type=bool, default=True)
    p.add_argument("--randomize_miss", type=bool, default=False)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--reuse",
        action="store_true",
        help="replot from the cached rollouts in --out_dir instead of rolling out again",
    )
    return p.parse_args()


CACHE_NAME = "rollouts.npz"
# The per-episode env aggregates the cache has to carry for episode_stats() and
# the trace-vs-env cross-check to work identically on a cached replot.
CACHED_INFO_KEYS = (
    "initial_social_need",
    "final_social_need",
    "final_solitude_need",
    "total_contact_duration",
    "contact_bout_count",
)


def save_cache(path, episodes_by_cond):
    arrays = {}
    for cond, eps in episodes_by_cond.items():
        arrays[f"contact_{cond}"] = np.stack([e["contact"] for e in eps])
        arrays[f"distance_{cond}"] = np.stack([e["distance"] for e in eps])
        for key in CACHED_INFO_KEYS:
            arrays[f"{key}_{cond}"] = np.asarray(
                [e["info"][key] for e in eps], dtype=float
            )
    np.savez_compressed(path, **arrays)


def load_cache(path):
    z = np.load(path)
    episodes_by_cond = {}
    for cond in ISOLATION_CONDITIONS:
        contact = z[f"contact_{cond}"]
        distance = z[f"distance_{cond}"]
        infos = {k: z[f"{k}_{cond}"] for k in CACHED_INFO_KEYS}
        episodes_by_cond[cond] = [
            {
                "isolation": cond,
                "contact": contact[i],
                "distance": distance[i],
                "info": {k: infos[k][i] for k in CACHED_INFO_KEYS},
            }
            for i in range(contact.shape[0])
        ]
    return episodes_by_cond


# ---------------------------------------------------------------------- #
# rollout                                                                #
# ---------------------------------------------------------------------- #


def run_episode(env, agent, isolation_duration):
    """One rollout with the isolation condition forced, returning per-step traces."""
    env.reset()
    force_condition(env, isolation_duration)
    # The forced need has to be visible to the policy on its first decision.
    obs = env._get_obs()

    state1 = [np.zeros(256, np.float32) for _ in range(2)]

    while True:
        a1, state1, _ = agent.compute_single_action(
            observation=obs["agent1"], state=state1, policy_id="policy1"
        )
        # policy2 is never queried: the env discards agent2's action.
        obs, _, dones, info = env.step({"agent1": a1, "agent2": STAY})
        if dones["__all__"]:
            break

    return {
        "isolation": isolation_duration,
        "contact": np.asarray(env.contact_history, dtype=int),
        "distance": np.asarray(env.distance_history, dtype=float),
        "social_need": np.asarray(env.social_need_history, dtype=float),
        "solitude_need": np.asarray(env.solitude_need_history, dtype=float),
        "info": dict(info["agent1"]),
    }


def episode_stats(ep, episode_length):
    """Per-episode scalars, computed from the trace rather than read from info.

    The env's own aggregates are recomputed here so the panels and the
    cross-check in main() are independent of each other; a disagreement is a
    bug worth seeing rather than something to paper over.
    """
    c = ep["contact"]
    total_contact = int(c.sum())

    starts = int(c[0] == 1) + int(np.sum((c[:-1] == 0) & (c[1:] == 1)))
    mean_bout = (total_contact / starts) if starts else np.nan

    first = np.flatnonzero(c == 1)
    made_contact = first.size > 0
    latency = int(first[0]) + 1 if made_contact else episode_length

    return {
        "isolation": ep["isolation"],
        "total_contact": total_contact,
        "mean_distance": float(ep["distance"].mean()),
        "bout_count": starts,
        "mean_bout_duration": mean_bout,
        "latency": latency,
        "made_contact": made_contact,
        "initial_social_need": float(ep["info"]["initial_social_need"]),
        "final_social_need": float(ep["info"]["final_social_need"]),
        "final_solitude_need": float(ep["info"]["final_solitude_need"]),
    }


# ---------------------------------------------------------------------- #
# plot helpers                                                           #
# ---------------------------------------------------------------------- #


def tidy(ax, ygrid=True):
    """Recessive chrome: hairline y-grid, no top/right spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, linewidth=1.0, color=GRID)
        ax.set_axisbelow(True)


def mean_ci(values):
    """Mean and half-width of a 95% normal-approximation CI on the mean."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return np.nan, np.nan
    if v.size == 1:
        return float(v[0]), 0.0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(v.size))


def strip_panel(ax, by_cond, key, title, ylabel, note=None, fmt="{:.1f}"):
    """One point per episode, jittered, with the condition mean and 95% CI.

    The x positions are evenly spaced by condition rather than placed at the
    true day values: 0/1/3/5 is an ordered set of experimental conditions, and
    spacing them evenly keeps the 3d and 5d clouds from overlapping. The tick
    labels still carry the real durations.
    """
    rng = np.random.default_rng(0)
    positions = np.arange(len(ISOLATION_CONDITIONS))

    for x, cond in zip(positions, ISOLATION_CONDITIONS):
        vals = np.asarray(
            [s[key] for s in by_cond[cond] if np.isfinite(s[key])], dtype=float
        )
        if vals.size == 0:
            continue
        jitter = rng.uniform(-0.13, 0.13, size=vals.size)
        ax.scatter(
            x + jitter,
            vals,
            s=26,
            color=COND_COLOR[cond],
            alpha=0.55,
            linewidths=1.2,
            edgecolors=SURFACE,  # 2px-equivalent surface ring on overlapping marks
            zorder=2,
        )
        m, ci = mean_ci(vals)
        ax.errorbar(
            x,
            m,
            yerr=ci,
            fmt="_",
            markersize=26,
            markeredgewidth=2.4,
            color=INK,
            ecolor=INK,
            elinewidth=1.6,
            capsize=6,
            capthick=1.6,
            zorder=3,
        )
        ax.annotate(
            fmt.format(m),
            (x, m),
            textcoords="offset points",
            xytext=(16, 6),
            color=INK,
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{d} d" for d in ISOLATION_CONDITIONS])
    ax.set_xlim(-0.5, len(positions) - 0.5)
    ax.set_xlabel("Prior isolation duration (days)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=12)
    if note:
        ax.annotate(
            note,
            xy=(0, 1.005),
            xycoords="axes fraction",
            fontsize=9.5,
            color=MUTED,
            va="bottom",
        )
    tidy(ax)


def save(fig, name, out_dir, writer, tb_tag):
    path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(path, bbox_inches="tight")
    if writer is not None:
        writer.add_figure(tb_tag, fig, global_step=0, close=False)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- #
# the eight panels                                                       #
# ---------------------------------------------------------------------- #


def fig_total_contact(by_cond, ep_len):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    strip_panel(
        ax,
        by_cond,
        "total_contact",
        "Total social contact vs prior isolation",
        f"Total contact per episode (steps of {ep_len})",
        note="Liu Fig. 1d  ·  one point per rollout episode  ·  bars are mean ± 95% CI",
    )
    return fig


def fig_mean_distance(by_cond):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    strip_panel(
        ax,
        by_cond,
        "mean_distance",
        "Mean distance to partner vs prior isolation",
        "Mean Manhattan distance (grid cells)",
        note="Liu Fig. 1e  ·  8×8 arena, no cm conversion exists  ·  mean ± 95% CI",
        fmt="{:.2f}",
    )
    return fig


def fig_raster(episodes_by_cond, n_rows, ep_len):
    fig, axes = plt.subplots(
        len(ISOLATION_CONDITIONS),
        1,
        figsize=(9.6, 7.0),
        sharex=True,
        gridspec_kw={"hspace": 0.30, "top": 0.86, "right": 0.80, "left": 0.13},
    )
    for ax, cond in zip(axes, ISOLATION_CONDITIONS):
        eps = episodes_by_cond[cond][:n_rows]
        mat = np.stack([ep["contact"] for ep in eps])
        # Two-colour map: surface = apart, condition colour = in contact.
        ax.imshow(
            mat,
            aspect="auto",
            interpolation="nearest",
            cmap=matplotlib.colors.ListedColormap([SURFACE, COND_COLOR[cond]]),
            vmin=0,
            vmax=1,
            extent=[0.5, ep_len + 0.5, len(eps) + 0.5, 0.5],
        )
        ax.set_ylabel(f"{cond} d", rotation=0, ha="right", va="center", labelpad=14,
                      color=INK, fontweight="bold")
        ax.set_yticks([1, len(eps)])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        density = mat.mean()
        # Outside the axes on the right, so it never lands on top of a mark.
        ax.annotate(
            f"{density:.0%} of steps\nin contact",
            xy=(1.015, 0.5),
            xycoords="axes fraction",
            ha="left",
            va="center",
            fontsize=9.5,
            color=MUTED,
        )
    axes[-1].set_xlabel("Episode time step")
    fig.text(
        0.13,
        0.955,
        "Contact raster — each row is one episode, marks are steps in contact",
        fontsize=13,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    fig.text(
        0.13,
        0.925,
        f"Liu Fig. 1c  ·  first {n_rows} episodes per condition  ·  blank = apart",
        fontsize=9.5,
        color=MUTED,
        ha="left",
    )
    fig.text(
        0.028,
        0.45,
        "Prior isolation duration",
        rotation=90,
        va="center",
        ha="center",
        color=INK_SECONDARY,
        fontsize=11,
    )
    return fig


def fig_bout_count(by_cond):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    strip_panel(
        ax,
        by_cond,
        "bout_count",
        "Contact-bout count vs prior isolation",
        "Contact bouts per episode",
        # Plain ASCII arrow: the matplotlib sans fallback has no glyph for U+2192
        # and renders it as a tofu box.
        note="a bout starts on any 0 -> 1 transition, or at t=1 if the episode opens in contact",
    )
    return fig


def fig_bout_duration(by_cond, n_excluded):
    note = "mean bout duration = total contact ÷ bout count"
    if n_excluded:
        note += f"  ·  {n_excluded} episode(s) with no bout excluded"
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    strip_panel(
        ax,
        by_cond,
        "mean_bout_duration",
        "Mean contact-bout duration vs prior isolation",
        "Mean bout duration (steps)",
        note=note,
    )
    return fig


def fig_latency(by_cond, ep_len, n_no_contact):
    note = f"episodes that never made contact are assigned the episode length ({ep_len})"
    if n_no_contact:
        note += f"  ·  {n_no_contact} such episode(s)"
    else:
        note += "  ·  none occurred"
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    strip_panel(
        ax,
        by_cond,
        "latency",
        "Latency to first contact vs prior isolation",
        "Latency to first contact (steps)",
        note=note,
    )
    return fig


def satiation_curves(episodes_by_cond, n_bins, ep_len):
    """Mean contact STEPS per time bin, per condition, with a 95% CI.

    Steps rather than a fraction so the y-axis carries the same "amount of
    contact per bin" meaning as Liu's seconds-per-2-min-interval, with a
    readable ceiling (the bin width) instead of an abstract 0-1 scale.
    """
    edges = np.linspace(0, ep_len, n_bins + 1).astype(int)
    centers = (edges[:-1] + edges[1:]) / 2
    width = int(edges[1] - edges[0])

    out = {}
    for cond in ISOLATION_CONDITIONS:
        mat = np.stack([ep["contact"] for ep in episodes_by_cond[cond]])
        means, cis = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m, ci = mean_ci(mat[:, lo:hi].sum(axis=1))
            means.append(m)
            cis.append(ci)
        out[cond] = (np.asarray(means), np.asarray(cis))
    return centers, width, out


def fig_satiation(episodes_by_cond, n_bins, ep_len):
    centers, width, curves = satiation_curves(episodes_by_cond, n_bins, ep_len)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for cond in ISOLATION_CONDITIONS:
        means, cis = curves[cond]
        ax.fill_between(
            centers, means - cis, means + cis, color=COND_COLOR[cond], alpha=0.15, lw=0
        )
        ax.plot(
            centers,
            means,
            color=COND_COLOR[cond],
            lw=2.0,
            marker="o",
            markersize=5.5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label=f"{cond} d",
            zorder=3,
        )
    # Direct-label each line at the bin where the conditions are furthest apart,
    # rather than at the start: all four open near the bin ceiling, so labels
    # placed there would sit on top of each other.
    # Criterion is the largest MINIMUM gap between conditions, not the largest
    # spread: spread is maximised early, where 3d and 5d are both pinned to the
    # bin ceiling and their labels would land on the same point.
    stacked = np.vstack([curves[c][0] for c in ISOLATION_CONDITIONS])
    min_gap = np.min(np.diff(np.sort(stacked, axis=0), axis=0), axis=0)
    k = int(np.argmax(min_gap))
    for cond in ISOLATION_CONDITIONS:
        ax.annotate(
            f"{cond} d",
            (centers[k], curves[cond][0][k]),
            textcoords="offset points",
            xytext=(9, -3),
            color=COND_COLOR[cond],
            fontsize=10,
            fontweight="bold",
            zorder=4,
        )

    # The bin ceiling, so "how satiated" is readable against a real maximum the
    # way Liu's seconds-per-interval is against its interval length. Kept on the
    # left so it never fights the legend.
    ax.axhline(width, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        f"bin ceiling — {width} steps = continuous contact",
        xy=(2, width),
        xytext=(0, 5),
        textcoords="offset points",
        ha="left",
        color=MUTED,
        fontsize=9.5,
    )

    ax.set_xticks(np.arange(0, ep_len + 1, 50))
    ax.set_xlim(-6, ep_len)
    ax.set_ylim(0, width * 1.35)
    ax.set_xlabel("Time from reunion (episode steps)")
    ax.set_ylabel(f"Contact steps per {width}-step bin")
    ax.set_title("Satiation across reunion time", loc="left", pad=46)
    ax.annotate(
        f"Liu Fig. 1j  ·  {width}-step bins\n"
        "band is 95% CI across episodes of ONE trained policy — not across seeds",
        xy=(0, 1.015),
        xycoords="axes fraction",
        fontsize=9.5,
        color=MUTED,
        va="bottom",
        linespacing=1.5,
    )
    ax.legend(title="Prior isolation", loc="upper right", ncol=4, columnspacing=1.1,
              handlelength=1.4, fontsize=10, title_fontsize=10, labelcolor=INK_SECONDARY)
    tidy(ax)
    return fig


def fig_initial_need(by_cond, set_point):
    positions = np.arange(len(ISOLATION_CONDITIONS))
    means = [
        float(np.mean([s["initial_social_need"] for s in by_cond[c]]))
        for c in ISOLATION_CONDITIONS
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.plot(positions, means, color="#256abf", lw=2.0, zorder=2)
    for x, cond, m in zip(positions, ISOLATION_CONDITIONS, means):
        ax.scatter(
            [x], [m], s=90, color=COND_COLOR[cond], edgecolors=SURFACE,
            linewidths=1.8, zorder=3
        )
        ax.annotate(
            f"{m:.2f}",
            (x, m),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            color=INK,
            fontsize=10,
            fontweight="bold",
        )
    ax.axhline(set_point, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        f"set point {set_point:g}",
        xy=(len(positions) - 0.55, set_point),
        xytext=(0, 6),
        textcoords="offset points",
        color=MUTED,
        fontsize=9.5,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{d} d" for d in ISOLATION_CONDITIONS])
    ax.set_xlim(-0.5, len(positions) - 0.5)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Prior isolation duration (days)")
    ax.set_ylabel("Initial social need at reunion")
    ax.set_title("Initial social need vs isolation duration", loc="left", pad=12)
    ax.annotate(
        "model-internal: deterministic given the condition, not a behavioural measure",
        xy=(0, 1.005),
        xycoords="axes fraction",
        fontsize=9.5,
        color=MUTED,
        va="bottom",
    )
    tidy(ax)
    return fig


# ---------------------------------------------------------------------- #
# risk-set hazards                                                       #
# ---------------------------------------------------------------------- #


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion.

    Wilson rather than the normal approximation used elsewhere in this file:
    the early bins carry very few at-risk steps - a 5d agent is in contact
    almost continuously right after reunion, so its *initiation* risk set is
    nearly empty there - and a normal interval on p ~ 0 runs outside [0, 1].
    """
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def hazard_curves(episodes_by_cond, n_bins, ep_len):
    """Risk-set hazards for contact initiation and termination, per time bin.

    Discrete-time hazards over transition pairs (t, t+1):

        h_g(bin) = N_init / sum t_gap       at risk only while NOT in contact
        h_c(bin) = N_term / sum t_contact   at risk only while IN contact

    Every step contributes to exactly one risk set, so the two hazards rest on
    disjoint denominators. That is the whole point of the risk-set form: it
    separates "how eagerly does it re-approach" from "how readily does it
    leave", which the raw contact fraction confounds. The final step of an
    episode has no successor and is dropped from both denominators.

    Units are per-step probabilities, not per-second rates: one step is one
    policy decision, so h = 0.03 means a 3% chance of the transition on each
    step spent at risk.
    """
    edges = np.linspace(0, ep_len, n_bins + 1).astype(int)
    centers = 0.5 * (edges[:-1] + edges[1:])

    out = {}
    for cond in ISOLATION_CONDITIONS:
        c = np.stack([e["contact"] for e in episodes_by_cond[cond]])
        cur, nxt = c[:, :-1], c[:, 1:]
        step = np.arange(cur.shape[1])

        rec = {k: {"k": [], "n": [], "h": [], "lo": [], "hi": []} for k in ("init", "term")}
        for b in range(n_bins):
            in_bin = (step >= edges[b]) & (step < edges[b + 1])
            at_risk = {
                "init": (cur[:, in_bin] == 0, nxt[:, in_bin] == 1),
                "term": (cur[:, in_bin] == 1, nxt[:, in_bin] == 0),
            }
            for key, (risk, event) in at_risk.items():
                k, n = int((risk & event).sum()), int(risk.sum())
                h, lo, hi = wilson_ci(k, n)
                for name, val in zip(("k", "n", "h", "lo", "hi"), (k, n, h, lo, hi)):
                    rec[key][name].append(val)

        out[cond] = {
            key: {name: np.asarray(vals, dtype=float) for name, vals in rec[key].items()}
            for key in rec
        }
    return centers, edges[1] - edges[0], out


def fit_decay(t, h, n, min_risk):
    """Fit h(t) = C + A exp(-t / tau) by risk-weighted least squares.

    Weighted by sqrt(risk-set size): a bin estimated from 1500 at-risk steps
    should not be outvoted by one estimated from 20. Bins below min_risk are
    dropped outright rather than downweighted - at that count the estimate is
    noise, and it sits at the start of the episode where it would otherwise
    dominate the decay constant.
    """
    ok = (n >= min_risk) & np.isfinite(h)
    if ok.sum() < 4:
        return None
    t_ok, h_ok, w = t[ok], h[ok], np.sqrt(n[ok])

    def model(x, amp, tau, floor):
        return floor + amp * np.exp(-x / tau)

    span = float(t_ok.max() - t_ok.min()) or 1.0
    try:
        from scipy.optimize import curve_fit

        popt, _ = curve_fit(
            model,
            t_ok,
            h_ok,
            p0=[h_ok[0] - h_ok[-1], span / 3.0, h_ok[-1]],
            sigma=1.0 / w,
            bounds=([-1.0, 1.0, 0.0], [1.0, 10.0 * span, 1.0]),
            maxfev=20000,
        )
    except Exception:  # pragma: no cover - scipy-free or degenerate fit
        return None

    amp, tau, floor = (float(v) for v in popt)
    resid = h_ok - model(t_ok, amp, tau, floor)
    ss_res = float(np.sum(w * resid**2))
    ss_tot = float(np.sum(w * (h_ok - np.average(h_ok, weights=w)) ** 2))
    return {
        "amp": amp,
        "tau": tau,
        "floor": floor,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "n_bins_used": int(ok.sum()),
        # Drawn range, so the curve is never extrapolated past the bins that
        # constrained it: tau here is ~10 steps, and back-extrapolating such a
        # fit to t=0 puts the curve near 1.0 on no evidence at all.
        "t_min": float(t_ok.min()),
        "t_max": float(t_ok.max()),
    }


def fit_line(t, h, n, min_risk):
    """Risk-weighted straight-line fit; slope reported per 100 steps."""
    ok = (n >= min_risk) & np.isfinite(h)
    if ok.sum() < 3:
        return None
    w = np.sqrt(n[ok])
    slope, intercept = np.polyfit(t[ok], h[ok], 1, w=w)
    return {
        "slope_per_100": float(slope) * 100.0,
        "intercept": float(intercept),
        "n_bins_used": int(ok.sum()),
        "t_min": float(t[ok].min()),
        "t_max": float(t[ok].max()),
    }


def hazard_fits(centers, curves, min_risk):
    """Decay fit for initiation, linear fit for termination, per condition.

    The forms are not symmetric on purpose: initiation falls towards a floor as
    the need is met, which an exponential with an asymptote describes; the
    termination hazard rises roughly linearly to a plateau over this window,
    so a slope is the honest summary rather than a decay constant with the
    sign flipped.
    """
    fits = {}
    for cond in ISOLATION_CONDITIONS:
        fits[cond] = {
            "init": fit_decay(centers, curves[cond]["init"]["h"], curves[cond]["init"]["n"], min_risk),
            "term": fit_line(centers, curves[cond]["term"]["h"], curves[cond]["term"]["n"], min_risk),
        }
    return fits


def _hazard_axis(ax, centers, curves, fits, key, min_risk, ep_len, logy=False):
    """One hazard panel: per-bin estimates with Wilson CIs, plus the fit."""
    off_scale = 0
    for cond in ISOLATION_CONDITIONS:
        d = curves[cond][key]
        solid = d["n"] >= min_risk
        color = COND_COLOR[cond]

        # vlines, not errorbar: a Wilson interval is not centred on p, so it
        # cannot be expressed as a +/- offset pair without misplacing one end.
        ax.vlines(
            centers[solid],
            d["lo"][solid],
            d["hi"][solid],
            color=color,
            lw=1.0,
            alpha=0.55,
            zorder=2,
        )
        ax.plot(
            centers[solid],
            d["h"][solid],
            linestyle="none",
            marker="o",
            markersize=5.0,
            color=color,
            alpha=0.85,
            markeredgecolor=SURFACE,
            markeredgewidth=0.9,
            zorder=3,
        )
        # Under-powered bins stay visible but hollow: dropping them silently
        # would hide that the 3d/5d agents have almost no gap time early on,
        # which is itself the reason their initiation hazard is unestimable
        # there.
        thin = ~solid & np.isfinite(d["h"])
        ax.scatter(
            centers[thin],
            d["h"][thin],
            s=30,
            facecolors="none",
            edgecolors=color,
            linewidths=1.1,
            alpha=0.55,
            zorder=2,
        )

        fit = fits[cond][key]
        if fit is None:
            label = f"{cond} d  (no fit)"
        else:
            grid = np.linspace(fit["t_min"], fit["t_max"], 200)
            if key == "init":
                ax.plot(grid, fit["floor"] + fit["amp"] * np.exp(-grid / fit["tau"]),
                        color=color, lw=2.0, zorder=4)
                # A negative amplitude is a rise to the floor, not a decay from
                # it - 0d starts with almost no drive to approach and builds up.
                # Same time constant, opposite sign, so the arrow says which.
                arrow = "\\downarrow" if fit["amp"] >= 0 else "\\uparrow"
                label = f"{cond} d   $\\tau{arrow}$={fit['tau']:.0f} steps"
            else:
                ax.plot(grid, fit["intercept"] + grid * fit["slope_per_100"] / 100.0,
                        color=color, lw=2.0, zorder=4)
                label = f"{cond} d   {fit['slope_per_100']:+.3f}/100 steps"
        ax.plot([], [], color=color, lw=2.0, marker="o", markersize=5.0,
                markeredgecolor=SURFACE, label=label)

    # Scale to the estimable bins only. One 2-step risk set sitting at h = 1.0
    # would otherwise set the axis and flatten everything that is actually
    # supported by data; the count of what fell off is reported instead.
    solid_hi = np.concatenate(
        [curves[c][key]["hi"][curves[c][key]["n"] >= min_risk] for c in ISOLATION_CONDITIONS]
    )
    solid_lo = np.concatenate(
        [curves[c][key]["h"][curves[c][key]["n"] >= min_risk] for c in ISOLATION_CONDITIONS]
    )
    top = float(np.nanmax(solid_hi)) * 1.35
    for cond in ISOLATION_CONDITIONS:
        d = curves[cond][key]
        off_scale += int(np.sum(np.isfinite(d["h"]) & (d["n"] < min_risk) & (d["h"] > top)))

    if logy:
        floor = float(np.nanmin(solid_lo[solid_lo > 0])) if np.any(solid_lo > 0) else 1e-3
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.5, top)
    else:
        ax.set_ylim(0, top)

    ax.set_xlim(-6, ep_len)
    ax.set_xticks(np.arange(0, ep_len + 1, 50))
    ax.set_xlabel("Time from reunion (episode steps)")
    ax.legend(loc="upper right", fontsize=9.5, handlelength=1.6, labelspacing=0.35)
    tidy(ax)
    return off_scale


def fig_hazard(episodes_by_cond, n_bins, ep_len, min_risk):
    """Risk-set hazards, h_g and h_c, as two panels on one sheet."""
    centers, width, curves = hazard_curves(episodes_by_cond, n_bins, ep_len)
    fits = hazard_fits(centers, curves, min_risk)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
    fig.subplots_adjust(wspace=0.24)

    # Log y on initiation only: it spans 0.002 to 0.30, and on a linear axis the
    # whole post-onset range collapses onto the baseline. Termination stays
    # linear - it lives inside one decade, and a slope is what is being read.
    off_init = _hazard_axis(
        axes[0], centers, curves, fits, "init", min_risk, ep_len, logy=True
    )
    axes[0].set_ylabel("Contact initiation probability, $h_g$   (log)")
    axes[0].set_title("Initiation hazard  ·  $h_g = N_{init} / \\Sigma t_{gap}$",
                      loc="left", pad=26)
    axes[0].annotate(
        "at risk only while NOT in contact",
        xy=(0, 1.02), xycoords="axes fraction", fontsize=9.5, color=MUTED, va="bottom",
    )

    off_term = _hazard_axis(axes[1], centers, curves, fits, "term", min_risk, ep_len)
    axes[1].set_ylabel("Contact termination probability, $h_c$")
    axes[1].set_title("Termination hazard  ·  $h_c = N_{term} / \\Sigma t_{contact}$",
                      loc="left", pad=26)
    axes[1].annotate(
        "at risk only while IN contact",
        xy=(0, 1.02), xycoords="axes fraction", fontsize=9.5, color=MUTED, va="bottom",
    )

    fig.suptitle("Risk-set hazards across reunion time", x=0.045, y=1.16,
                 ha="left", fontsize=15, fontweight="bold", color=INK)
    off_note = (
        f"  ·  {off_init + off_term} under-powered bin(s) fall above the axis"
        if off_init + off_term
        else ""
    )
    fig.text(
        0.045, 1.015,
        f"{width}-step bins  ·  vertical bars are 95% Wilson CIs  ·  hollow marks have "
        f"<{min_risk} at-risk steps and are excluded from the fits{off_note}\n"
        "bins pool steps across episodes of ONE trained policy — not across seeds",
        ha="left", va="bottom", fontsize=9.5, color=MUTED,
    )
    return fig


def fig_overview(by_cond, episodes_by_cond, n_bins, ep_len):
    """The six main-slide panels on one sheet."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.28)

    strip_panel(axes[0][0], by_cond, "total_contact", "Total contact",
                "Steps in contact per episode")
    strip_panel(axes[0][1], by_cond, "mean_distance", "Mean partner distance",
                "Manhattan distance (grid cells)", fmt="{:.2f}")
    strip_panel(axes[0][2], by_cond, "bout_count", "Contact-bout count",
                "Bouts per episode")
    strip_panel(axes[1][0], by_cond, "mean_bout_duration", "Mean bout duration",
                "Steps per bout")
    strip_panel(axes[1][1], by_cond, "latency", "Latency to first contact",
                "Steps until first contact")

    ax = axes[1][2]
    centers, width, curves = satiation_curves(episodes_by_cond, n_bins, ep_len)
    for cond in ISOLATION_CONDITIONS:
        means, cis = curves[cond]
        ax.fill_between(centers, means - cis, means + cis, color=COND_COLOR[cond],
                        alpha=0.15, lw=0)
        ax.plot(centers, means, color=COND_COLOR[cond], lw=2.0, marker="o",
                markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=f"{cond} d")
    ax.axhline(width, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(np.arange(0, ep_len + 1, 100))
    ax.set_xlim(0, ep_len)
    ax.set_ylim(0, width * 1.12)
    ax.set_xlabel("Time from reunion (episode steps)")
    ax.set_ylabel(f"Contact steps per {width}-step bin")
    ax.set_title("Satiation across reunion", loc="left", pad=12)
    ax.legend(title="Prior isolation", ncol=2, fontsize=9, title_fontsize=9,
              labelcolor=INK_SECONDARY)
    tidy(ax)

    return fig


# ---------------------------------------------------------------------- #


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.logdir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, CACHE_NAME)

    reusing = args.reuse and os.path.exists(cache_path)
    if args.reuse and not reusing:
        print(f"no cache at {cache_path}; rolling out instead")

    if reusing:
        # Replot-only path: no ray, no policy, no rollouts. Seconds instead of
        # minutes, and the figures are byte-identical to the run that cached.
        episodes_by_cond = load_cache(cache_path)
        ep_len = int(episodes_by_cond[ISOLATION_CONDITIONS[0]][0]["contact"].size)
        n_eps = len(episodes_by_cond[ISOLATION_CONDITIONS[0]])
        ckpt = f"(cached rollouts from {cache_path})"
        set_point = 0.2
        seed = None
        print(f"\nreplotting {n_eps} cached episodes per condition, length {ep_len}\n")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        ray.init(log_to_driver=False, ignore_reinit_error=True)

        # RLlib's config `seed` only reaches its own rollout workers. This
        # script drives the env directly and calls compute_single_action
        # itself, and that path draws from three *global* RNGs: stdlib random
        # (start positions), np.random (freeze counts) and torch (the policy's
        # action sampling). Seed all three here or the cached rollouts cannot
        # be reproduced - the same failure that cost the 2026-07-26 run.
        seed = resolve_seed(args)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"\nrollout seed          : {seed}")

        config, env_config = get_config(args)
        env = SocialHomeostasis_fullobs(config=env_config)
        ep_len = env.timestep_limit
        set_point = env.social_set_point

        agent = PPOTrainer(config=config)
        ckpt = args.checkpoint or find_best_checkpoint(args.checkpoint_dir)
        agent.restore(ckpt)

        print(f"\ncheckpoint            : {ckpt}")
        print(f"episodes per condition: {args.episodes}")
        print(f"episode length        : {ep_len}")
        print(f"conditions            : {ISOLATION_CONDITIONS}\n")

        episodes_by_cond = {c: [] for c in ISOLATION_CONDITIONS}
        for cond in ISOLATION_CONDITIONS:
            for _ in range(args.episodes):
                episodes_by_cond[cond].append(run_episode(env, agent, cond))
            print(f"  {cond}d done ({args.episodes} episodes)")

        save_cache(cache_path, episodes_by_cond)
        print(f"\ncached rollouts to {cache_path} (replot with --reuse)")

    by_cond = {
        c: [episode_stats(ep, ep_len) for ep in episodes_by_cond[c]]
        for c in ISOLATION_CONDITIONS
    }

    # Cross-check the trace-derived scalars against the env's own aggregates.
    # These are computed independently, so a mismatch means one of them is wrong.
    mismatches = 0
    for cond in ISOLATION_CONDITIONS:
        for ep, st in zip(episodes_by_cond[cond], by_cond[cond]):
            if st["total_contact"] != int(ep["info"]["total_contact_duration"]):
                mismatches += 1
            if st["bout_count"] != int(ep["info"]["contact_bout_count"]):
                mismatches += 1
    print(
        f"\ntrace-vs-env cross-check: {mismatches} mismatch(es) "
        f"over {sum(len(v) for v in by_cond.values())} episodes"
    )

    n_no_contact = sum(
        1 for c in ISOLATION_CONDITIONS for s in by_cond[c] if not s["made_contact"]
    )
    n_no_bout = sum(
        1
        for c in ISOLATION_CONDITIONS
        for s in by_cond[c]
        if not np.isfinite(s["mean_bout_duration"])
    )

    writer = None
    try:
        import glob

        from torch.utils.tensorboard import SummaryWriter

        # Every panel is logged at global_step 0, so event files from earlier
        # runs do not version the images - TensorBoard merges them and shows one
        # copy per stale run under the same tag. Each run is authoritative.
        stale = glob.glob(os.path.join(args.logdir, "events.out.tfevents.*"))
        for path in stale:
            os.remove(path)
        if stale:
            print(f"removed {len(stale)} superseded event file(s) from {args.logdir}")

        writer = SummaryWriter(log_dir=args.logdir)
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"\nTensorBoard writer unavailable ({exc}); writing PNGs only")

    panels = [
        ("01_total_contact", "liu/1d_total_contact", fig_total_contact(by_cond, ep_len)),
        ("02_mean_distance", "liu/1e_mean_distance", fig_mean_distance(by_cond)),
        (
            "03_contact_raster",
            "liu/1c_contact_raster",
            fig_raster(episodes_by_cond, args.raster_episodes, ep_len),
        ),
        ("04_bout_count", "liu/bout_count", fig_bout_count(by_cond)),
        ("05_bout_duration", "liu/bout_duration", fig_bout_duration(by_cond, n_no_bout)),
        ("06_latency", "liu/latency", fig_latency(by_cond, ep_len, n_no_contact)),
        (
            "07_satiation",
            "liu/1j_satiation",
            fig_satiation(episodes_by_cond, args.bins, ep_len),
        ),
        (
            "08_initial_need",
            "liu/initial_social_need",
            fig_initial_need(by_cond, set_point),
        ),
        (
            "09_hazard",
            "hazard/risk_set",
            fig_hazard(episodes_by_cond, args.hazard_bins, ep_len, args.min_risk),
        ),
        (
            "00_overview",
            "liu/00_overview_six_panels",
            fig_overview(by_cond, episodes_by_cond, args.bins, ep_len),
        ),
    ]

    print()
    for name, tag, fig in panels:
        print("wrote", save(fig, name, args.out_dir, writer, tag))

    # Summary table, and the same numbers as JSON for the deck.
    print(f"\n{'cond':>5} {'contact':>9} {'dist':>7} {'bouts':>7} {'bout_len':>9} "
          f"{'latency':>8} {'init_need':>10}")
    print("-" * 62)
    summary = {}
    for cond in ISOLATION_CONDITIONS:
        s = by_cond[cond]
        row = {
            k: mean_ci([x[k] for x in s])
            for k in (
                "total_contact",
                "mean_distance",
                "bout_count",
                "mean_bout_duration",
                "latency",
                "initial_social_need",
            )
        }
        summary[f"{cond}d"] = {k: {"mean": v[0], "ci95": v[1]} for k, v in row.items()}
        print(
            f"{cond:>4}d {row['total_contact'][0]:>9.1f} {row['mean_distance'][0]:>7.2f} "
            f"{row['bout_count'][0]:>7.2f} {row['mean_bout_duration'][0]:>9.1f} "
            f"{row['latency'][0]:>8.1f} {row['initial_social_need'][0]:>10.2f}"
        )

    # Hazard fits, recomputed here so the JSON carries the numbers the panel
    # draws rather than a second, separately-binned estimate.
    hz_centers, hz_width, hz_curves = hazard_curves(
        episodes_by_cond, args.hazard_bins, ep_len
    )
    hz_fits = hazard_fits(hz_centers, hz_curves, args.min_risk)
    print(f"\n{'cond':>5} {'h_g tau':>9} {'h_g floor':>10} {'h_c slope/100':>14} {'bins fit':>9}")
    print("-" * 52)
    hazard = {}
    for cond in ISOLATION_CONDITIONS:
        init, term = hz_fits[cond]["init"], hz_fits[cond]["term"]
        hazard[f"{cond}d"] = {
            "initiation": init,
            "termination": term,
            "bins": {
                key: {
                    "center": hz_centers.tolist(),
                    "events": hz_curves[cond][key]["k"].tolist(),
                    "at_risk_steps": hz_curves[cond][key]["n"].tolist(),
                    "hazard": hz_curves[cond][key]["h"].tolist(),
                }
                for key in ("init", "term")
            },
        }
        print(
            f"{cond:>4}d {(init['tau'] if init else float('nan')):>9.0f} "
            f"{(init['floor'] if init else float('nan')):>10.3f} "
            f"{(term['slope_per_100'] if term else float('nan')):>14.3f} "
            f"{(init['n_bins_used'] if init else 0):>9}"
        )

    meta = {
        "checkpoint": ckpt,
        "rollout_seed": seed,
        "episodes_per_condition": len(by_cond[ISOLATION_CONDITIONS[0]]),
        "episode_length": ep_len,
        "conditions": list(ISOLATION_CONDITIONS),
        "no_contact_episodes": n_no_contact,
        "no_bout_episodes": n_no_bout,
        "trace_vs_env_mismatches": mismatches,
        "latency_convention": f"no-contact episodes assigned {ep_len}",
        "distance_units": "Manhattan distance in grid cells (8x8 arena)",
        "summary": summary,
        "hazard": {
            "bin_width_steps": int(hz_width),
            "min_risk_steps": args.min_risk,
            "definition": "h_g = N_init / sum t_gap, h_c = N_term / sum t_contact; "
            "per-step probabilities over (t, t+1) transition pairs",
            "by_condition": hazard,
        },
    }
    meta_path = os.path.join(args.out_dir, "summary.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"\nwrote {meta_path}")

    if writer is not None:
        writer.add_text("liu/provenance", json.dumps(meta, indent=2), global_step=0)
        writer.close()
        print(f"TensorBoard images written to {args.logdir}")

    if not reusing:
        ray.shutdown()


if __name__ == "__main__":
    main()
