"""Publish rendered panel PNGs to TensorBoard, one run per panel directory.

liu_figures.py writes its own image summaries, but only to a single --logdir,
and it deletes stale event files there on start. Running it for several seeds
without overriding --logdir therefore has the seeds race: they wipe each
other's events and land under one merged run with identical tags, so the
per-seed images are indistinguishable in the UI.

This republishes from the PNGs already on disk - no rollouts are re-run - into
one run directory per source, so TensorBoard's run selector becomes the seed
selector.

What this deliberately does NOT publish is the per-condition summary numbers as
scalars. That was tried and reverted. A panel summarises one checkpoint rolled
out per condition, so each series has exactly four values, at deprivation days
0, 1, 3 and 5. Putting those on TensorBoard's step axis reads as a time series
and is not one: the axis draws ticks at 0.5 and 1.5 where no data exists, the
segments between the four vertices are interpolation, and every affordance
built around step - smoothing, the step readout, wall-time - is meaningless or
actively misleading. Four points against an unevenly spaced categorical axis is
a table or a static sheet; report/ks_sweep_figure.py is the sheet.

The per-bin hazard curves stay, because their step axis is time from reunion in
episode steps - a genuine within-episode series with twelve bins, where the
slider means what it usually means.

Training curves are a separate thing entirely and are NOT here: RLlib already
writes them, per condition and per iteration, into each trial directory. Point
TensorBoard at those directly, on another port so the two step axes never share
a slider:

    tensorboard --port 6007 --logdir_spec ks_0.01=<trial dir>,ks_0.005=<trial dir>

Usage:
    python report/tb_publish.py                       # every report/liu_panels* dir
    python report/tb_publish.py --dirs report/liu_panels_overlay
    python report/tb_publish.py --no_scalars          # images only, no hazard curves
"""

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

# report/liu_panels -> "baseline"; report/liu_panels_seed_101 -> "seed_101".
BASELINE_RUN = "baseline"


def run_name(panel_dir):
    base = os.path.basename(os.path.normpath(panel_dir))
    suffix = base[len("liu_panels"):].lstrip("_")
    return suffix or BASELINE_RUN


def write_scalars(writer, summary):
    """summary.json -> the hazard curves, stepped by time from reunion.

    Only the curves. The per-condition summary numbers are four values against
    an unevenly spaced categorical axis and belong on a sheet, not a step
    slider - see the module docstring.

    Reports fits it could not find rather than passing over them: at
    k_s = 0.0025 the 5d arm stays in contact so persistently that no bin clears
    the at-risk floor, which is a result about that arm and not a missing file.
    """
    tags, skipped = set(), []

    # Two writers produce these files. liu_figures.py nests the hazard under
    # "hazard" and names its bin arrays at_risk_steps/hazard; pooled_seeds.py
    # puts by_condition at the top level and names them at_risk/h. Same
    # quantities either way, so normalise here rather than exclude the pooled
    # estimate - it is the one run backed by all four seeds.
    by_condition = summary.get("hazard", {}).get("by_condition") \
        or summary.get("by_condition", {})
    for cond, entry in by_condition.items():
        if entry.get("initiation") is None:
            skipped.append(f"{cond} initiation fit")
        if entry.get("termination") is None:
            skipped.append(f"{cond} termination fit")

        bins = entry.get("bins", {})
        for kind in ("init", "term"):
            if kind not in bins:
                continue
            b = bins[kind]
            curve = b["hazard"] if "hazard" in b else b["h"]
            curve_tag = f"hazard_curve_{kind}/{cond}"
            for center, h in zip(b["center"], curve):
                writer.add_scalar(curve_tag, h, global_step=int(center))
            tags.add(curve_tag)

    # Provenance that decides whether two runs are comparable at all. Logged as
    # text because the checkpoint is the thing you actually need to read, and a
    # mismatched iteration count invalidates the overlay it sits next to.
    for key in ("checkpoint", "rollout_seed", "episodes_per_condition",
                "episode_length", "no_contact_episodes", "no_bout_episodes",
                "trace_vs_env_mismatches"):
        if key in summary:
            writer.add_text(f"provenance/{key}", str(summary[key]), global_step=0)
    return tags, skipped


def write_within_bout(writer, panel_dir):
    """The hazard on the axis the slide-57 change acts on, from the rollouts.

    The h_c above bins by time from reunion. That is the right axis for "does
    the agent leave more readily later in the episode" and the wrong one for
    "does it leave more readily the longer this bout has lasted", which is what
    a k_s decaying in bout time predicts. Both belong here, under names that
    say which is which.

    The step axis is elapsed steps within the bout, in bins of 5 - a genuine
    within-bout series, so the slider means what it usually means. The fitted
    slope, the bout counts and the one-step-gap fraction are single numbers per
    condition and go in as text rather than as four points on a step axis, for
    the same reason the per-condition summaries do.
    """
    cache = os.path.join(panel_dir, "rollouts.npz")
    if not os.path.exists(cache):
        return set()

    from within_bout_hazard import CONDS, bout_table

    table = bout_table(panel_dir)
    tags = set()
    for cond in CONDS:
        r = table[cond]
        tag = f"within_bout_hazard_term/{cond}"
        for center, h in zip(r["centers"], r["hazard"]):
            if np.isfinite(h):
                writer.add_scalar(tag, float(h), global_step=int(center))
        tags.add(tag)

        slope = "n/a" if r["slope"] is None else f"{r['slope']:+.3f}"
        writer.add_text(
            f"within_bout/{cond}",
            f"slope per 100 steps {slope} over {r['n_bins']} bins | "
            f"{r['n_bouts']} bouts, median {r['median_bout']:.0f} steps | "
            f"one-step gaps {100 * r['one_step_gap_frac']:.1f}%, "
            f"median gap {r['median_gap']:.0f} steps",
            global_step=0,
        )
    return tags


def write_contact_memory(writer, panel_dir):
    """The satiation clock and the rate it leaves, along episode time.

    The state the decaying k_s reads, replayed from the cached contact traces -
    see report/contact_memory.py. Its step axis is time from reunion in episode
    steps, the same genuine within-episode series as the hazard curves, so it
    overlays on them directly.

    Both are published because they answer different questions: the clock is
    what the environment is doing, and the retained fraction is what the agent
    gets for it - the number a flicker exists to protect.
    """
    if not os.path.exists(os.path.join(panel_dir, "rollouts.npz")):
        return set()

    from contact_memory import CONDS, memory_table

    table = memory_table(panel_dir)
    tags = set()
    for cond in CONDS:
        r = table[cond]
        for tag, series in (("contact_memory", r["clock"]),
                            ("satiation_rate_frac", r["rate_frac"])):
            full = f"{tag}/{cond}"
            for step, value in enumerate(series):
                writer.add_scalar(full, float(value), global_step=step)
            tags.add(full)

    r = table["5d"]
    writer.add_text(
        "contact_memory/constants",
        f"k_s {r['k_s']:g} | K {r['K']} | R {r['R']} | "
        f"5d peak clock {r['peak_clock']:.1f} steps | "
        f"mean rate while in contact {100 * r['rate_frac_in_contact']:.0f}% of k_s",
        global_step=0,
    )
    return tags


def write_social_need(writer, panel_dir):
    """N itself along episode time, plus the mean-need score per condition.

    The training callbacks only ever published the endpoints - initial need at
    reunion and final need at the last step - and RLlib's "_mean" on those is a
    mean across episodes, not across the episode. This is the other one: mean N
    over every step, on the same episode-time axis as the hazard and clock
    curves so all three overlay.

    Replayed from the cached contact traces, exactly - see report/social_need.py,
    which checks itself against the env's own final need per episode. The check
    goes in as text with the score, because a series whose replay has drifted is
    worth knowing about at the point of reading it.
    """
    if not os.path.exists(os.path.join(panel_dir, "rollouts.npz")):
        return set()

    from social_need import CONDS, SETTLE_WINDOW, need_table

    table = need_table(panel_dir)
    tags = set()
    for cond in CONDS:
        r = table[cond]
        full = f"social_need/{cond}"
        for step, value in enumerate(r["need"]):
            writer.add_scalar(full, float(value), global_step=step)
        tags.add(full)

        writer.add_text(
            f"social_need_score/{cond}",
            f"mean N {r['mean_need']:.4f} | mean |N - set point| "
            f"{r['mean_abs_error']:.4f} | initial {r['initial_need']:.4f} -> "
            f"final {r['final_need']:.4f} +/- {r['final_sem']:.4f} "
            f"(n={r['n_episodes']}) | set point {r['set_point']:g} | "
            f"settled {r['settled_mean']:.4f} over the last {SETTLE_WINDOW} "
            f"steps | recovery {r['recovery_steps']:.0f} steps "
            f"({r['n_never_recovered']} episodes never) | "
            f"replay err {r['max_final_err']:.1e}",
            global_step=0,
        )

    # The same score on the axis the experiment varies: one point per isolation
    # condition, stepped by the day itself (0, 1, 3, 5), so a run is a single
    # line across days rather than four separate cards. This is the mean-need
    # counterpart of the 08_initial_need panel, which plots only where N
    # started. The step axis is days here and episode steps above - the tag
    # names say which, and the two never share a card.
    for tag, key in (("mean_social_need/by_day", "mean_need"),
                     ("mean_social_need_abs_error/by_day", "mean_abs_error"),
                     # The episode mean rises with the day because N starts
                     # further from the set point, not because regulation
                     # degrades; these two say so. The settled mean is flat
                     # across days, and the recovery time carries the rise.
                     ("settled_social_need/by_day", "settled_mean"),
                     ("recovery_steps/by_day", "recovery_steps"),
                     # The quotable version of what the training curve's
                     # final_social_need_mean gestures at: same quantity, but
                     # split by condition, at a checkpoint matched across arms,
                     # over a fixed 60 episodes rather than a trailing window.
                     ("final_social_need/by_day", "final_need")):
        for cond in CONDS:
            writer.add_scalar(
                tag, float(table[cond][key]), global_step=int(cond.rstrip("d"))
            )
        tags.add(tag)
    return tags


def publish(panel_dir, tb_root, scalars=True):
    pngs = sorted(glob.glob(os.path.join(panel_dir, "*.png")))
    summary_path = os.path.join(panel_dir, "summary.json")
    has_summary = scalars and os.path.exists(summary_path)
    if not pngs and not has_summary:
        return None
    name = run_name(panel_dir)
    logdir = os.path.join(tb_root, name)
    # Same rationale as liu_figures: every panel is logged at step 0, so old
    # event files would show as a duplicate stale run under the same tags.
    for path in glob.glob(os.path.join(logdir, "events.out.tfevents.*")):
        os.remove(path)
    os.makedirs(logdir, exist_ok=True)

    writer = SummaryWriter(log_dir=logdir)
    for png in pngs:
        tag = os.path.splitext(os.path.basename(png))[0]
        img = np.array(Image.open(png).convert("RGB"))
        writer.add_image(f"panels/{tag}", img, global_step=0, dataformats="HWC")

    tags, skipped = set(), []
    if has_summary:
        with open(summary_path) as fh:
            tags, skipped = write_scalars(writer, json.load(fh))
    if scalars:
        tags |= write_within_bout(writer, panel_dir)
        tags |= write_contact_memory(writer, panel_dir)
        tags |= write_social_need(writer, panel_dir)
    writer.close()
    return name, len(pngs), len(tags), skipped, logdir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dirs", type=str, nargs="+", default=None,
                   help="panel dirs; default is every report/liu_panels* with PNGs")
    p.add_argument("--tb_root", type=str, default="results/tb")
    p.add_argument("--no_scalars", action="store_true",
                   help="publish panel images only, skipping the hazard curves")
    args = p.parse_args()

    dirs = args.dirs or sorted(d for d in glob.glob("report/liu_panels*") if os.path.isdir(d))
    published = []
    for d in dirs:
        got = publish(d, args.tb_root, scalars=not args.no_scalars)
        if got is None:
            print(f"skipped {d} (no PNGs, no summary.json)")
            continue
        name, n, n_tags, skipped, logdir = got
        published.append(name)
        print(f"{name:<22} {n:>2} panels  {n_tags:>2} curve tags -> {logdir}")
        # Surfaced, not silent: an arm missing a fit is a result about that arm.
        for s in skipped:
            print(f"{'':<22} no fit: {s}")

    if published:
        print(f"\n{len(published)} run(s) published under {args.tb_root}")
        print(f"view with:  tensorboard --logdir {args.tb_root}")


if __name__ == "__main__":
    main()
