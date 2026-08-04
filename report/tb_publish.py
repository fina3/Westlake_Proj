"""Publish rendered panel PNGs to TensorBoard, one run per panel directory.

liu_figures.py writes its own image summaries, but only to a single --logdir,
and it deletes stale event files there on start. Running it for several seeds
without overriding --logdir therefore has the seeds race: they wipe each
other's events and land under one merged run with identical tags, so the
per-seed images are indistinguishable in the UI.

This republishes from the PNGs already on disk - no rollouts are re-run - into
one run directory per source, so TensorBoard's run selector becomes the seed
selector.

Usage:
    python report/tb_publish.py                       # every report/liu_panels* dir
    python report/tb_publish.py --dirs report/liu_panels_overlay
"""

import argparse
import glob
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


def publish(panel_dir, tb_root):
    pngs = sorted(glob.glob(os.path.join(panel_dir, "*.png")))
    if not pngs:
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
    writer.close()
    return name, len(pngs), logdir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dirs", type=str, nargs="+", default=None,
                   help="panel dirs; default is every report/liu_panels* with PNGs")
    p.add_argument("--tb_root", type=str, default="results/tb")
    args = p.parse_args()

    dirs = args.dirs or sorted(d for d in glob.glob("report/liu_panels*") if os.path.isdir(d))
    published = []
    for d in dirs:
        got = publish(d, args.tb_root)
        if got is None:
            print(f"skipped {d} (no PNGs)")
            continue
        name, n, logdir = got
        published.append(name)
        print(f"{name:<12} {n:>2} panels -> {logdir}")

    if published:
        print(f"\n{len(published)} run(s) published under {args.tb_root}")
        print(f"view with:  tensorboard --logdir {args.tb_root}")


if __name__ == "__main__":
    main()
