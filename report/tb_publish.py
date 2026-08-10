"""Publish rendered panel PNGs and their summary scalars to TensorBoard, one
run per panel directory.

liu_figures.py writes its own image summaries, but only to a single --logdir,
and it deletes stale event files there on start. Running it for several seeds
without overriding --logdir therefore has the seeds race: they wipe each
other's events and land under one merged run with identical tags, so the
per-seed images are indistinguishable in the UI.

This republishes from the PNGs already on disk - no rollouts are re-run - into
one run directory per source, so TensorBoard's run selector becomes the seed
selector.

Alongside the images it publishes summary.json as scalars. A PNG is one arm's
answer and cannot be overlaid on another's, so comparing a sweep meant reading
numbers out of several summary.json files by hand. As scalars the comparison is
the run selector: tick the three k_s arms and every metric draws three lines.

The step axis for those scalars is deprivation days, not training iteration.
Days are the independent variable every panel is read against, and the runs
being compared are single checkpoints, so there is no iteration axis to plot.
Consequence worth knowing at the UI: these scalars share a step axis with
nothing else, and pointing TensorBoard at both this root and a trial directory
puts "step 5" = 5 days on the same slider as "step 5" = iteration 5.

The per-bin hazard curves go in as their own series stepped by time from
reunion, which is a genuine within-episode axis - that is the one place here
where the step slider means what it usually means.

Usage:
    python report/tb_publish.py                       # every report/liu_panels* dir
    python report/tb_publish.py --dirs report/liu_panels_overlay
    python report/tb_publish.py --no_scalars          # images only, as before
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

# summary.json keys its conditions "0d", "1d", ... ; the integer is the step.
def _days(cond):
    return int(cond.rstrip("d"))


def run_name(panel_dir):
    base = os.path.basename(os.path.normpath(panel_dir))
    suffix = base[len("liu_panels"):].lstrip("_")
    return suffix or BASELINE_RUN


def write_scalars(writer, summary):
    """summary.json -> scalars stepped by deprivation days. Returns tags written.

    Skips rather than imputes where a fit is absent: at k_s = 0.0025 the 5d arm
    withdraws so rarely that no hazard bin clears the at-risk floor, and
    liu_figures records that as a null fit. A zero there would read as "tau
    collapsed to nothing" - the opposite of the truth, which is that the agent
    stayed in contact.
    """
    tags, skipped = set(), []
    for cond, metrics in summary.get("summary", {}).items():
        for metric, stat in metrics.items():
            tag = f"behavior/{metric}"
            writer.add_scalar(tag, stat["mean"], global_step=_days(cond))
            tags.add(tag)
            # The CI is the reason to trust or discount a gap between arms, so
            # it travels with the mean rather than living only in the JSON.
            writer.add_scalar(f"behavior_ci95/{metric}", stat["ci95"],
                              global_step=_days(cond))

    # Two writers produce these files. liu_figures.py nests the hazard under
    # "hazard" and names its bin arrays at_risk_steps/hazard; pooled_seeds.py
    # puts by_condition at the top level and names them at_risk/h. Same
    # quantities either way, so normalise here rather than exclude the pooled
    # estimate - it is the one run backed by all four seeds.
    by_condition = summary.get("hazard", {}).get("by_condition") \
        or summary.get("by_condition", {})
    for cond, entry in by_condition.items():
        day = _days(cond)
        init = entry.get("initiation")
        if init is None:
            skipped.append(f"{cond} initiation fit")
        else:
            for key in ("tau", "r2", "floor", "amp"):
                writer.add_scalar(f"hazard_init/{key}", init[key], global_step=day)
                tags.add(f"hazard_init/{key}")
        term = entry.get("termination")
        if term is None:
            skipped.append(f"{cond} termination fit")
        else:
            for key in ("slope_per_100", "intercept"):
                writer.add_scalar(f"hazard_term/{key}", term[key], global_step=day)
                tags.add(f"hazard_term/{key}")

        # Event counts are how you tell a clean fit from one with nothing under
        # it: 64 initiations over 60 episodes is a different claim than 238.
        bins = entry.get("bins", {})
        for kind in ("init", "term"):
            if kind not in bins:
                continue
            b = bins[kind]
            writer.add_scalar(f"hazard_events/{kind}",
                              float(sum(b["events"])), global_step=day)
            tags.add(f"hazard_events/{kind}")
            # The curve itself, on its own within-episode step axis.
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
    writer.close()
    return name, len(pngs), len(tags), skipped, logdir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dirs", type=str, nargs="+", default=None,
                   help="panel dirs; default is every report/liu_panels* with PNGs")
    p.add_argument("--tb_root", type=str, default="results/tb")
    p.add_argument("--no_scalars", action="store_true",
                   help="publish panel images only, skipping summary.json scalars")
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
        print(f"{name:<22} {n:>2} panels  {n_tags:>2} scalar tags -> {logdir}")
        # Surfaced, not silent: an arm missing a fit is a result about that arm.
        for s in skipped:
            print(f"{'':<22} no fit: {s}")

    if published:
        print(f"\n{len(published)} run(s) published under {args.tb_root}")
        print(f"view with:  tensorboard --logdir {args.tb_root}")


if __name__ == "__main__":
    main()
