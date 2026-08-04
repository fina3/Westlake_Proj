"""Run the seed sweep sequentially in its own session.

Detaching matters: launched as a plain background job the trainers sit in the
launching shell's process group, so whatever kills that shell takes 16 hours of
training with it - which is exactly how the 2026-08-04 run died at iteration
240. os.setsid() puts this runner in a fresh session so a signal to the parent
group does not reach it. macOS has no setsid(1), hence a Python wrapper.

Sequential rather than parallel: four concurrent trials ran at ~15 s/iter
against ~3.7 s/iter for one, on a machine that was already at 12/16 GiB. The
total is much the same, but the box stays usable and seed 101's panels land
after one run instead of after all four. The seeds are independent, so nothing
about the results depends on this choice.

    conda activate marl
    python run_seeds.py                     # 101 102 103 104, 4000 iters each
    python run_seeds.py --seeds 101 --train_iter 100
"""

import argparse
import datetime
import os
import subprocess
import sys

CONDITION = "SocialHomeostasis_fullobs"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    p.add_argument("--train_iter", type=int, default=4000)
    p.add_argument(
        "--results_root",
        default="./results/seeds_nosolitude",
        help="one subdirectory per seed is created under here",
    )
    p.add_argument(
        "--no_detach",
        action="store_true",
        help="stay in the caller's session, e.g. to watch a short run",
    )
    return p.parse_args()


def stamp():
    return datetime.datetime.now().strftime("%H:%M:%S")


def main():
    args = parse_args()

    if not args.no_detach:
        # Fails with EPERM if we are already a session leader, which is fine -
        # that is the state we wanted.
        try:
            os.setsid()
        except OSError:
            pass

    os.makedirs(args.results_root, exist_ok=True)
    summary_path = os.path.join(args.results_root, "run_seeds.log")

    with open(summary_path, "a", buffering=1) as summary:
        summary.write(f"[{stamp()}] pid {os.getpid()} sid {os.getsid(0)} "
                      f"seeds {args.seeds} x {args.train_iter} iters\n")

        for seed in args.seeds:
            out_dir = os.path.join(args.results_root, f"seed_{seed}")
            os.makedirs(out_dir, exist_ok=True)
            log_path = os.path.join(out_dir, "train.log")

            cmd = [
                sys.executable, "train.py",
                "--condition", CONDITION,
                "--output_dir", out_dir,
                "--train_iter", str(args.train_iter),
                "--num_gpus", "0",
                "--seed", str(seed),
                "--checkpoint_frequency", "10",
            ]

            summary.write(f"[{stamp()}] seed {seed} start -> {log_path}\n")
            with open(log_path, "w") as log:
                code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            summary.write(f"[{stamp()}] seed {seed} exit {code}\n")

            # Keep going: one seed dying should not cost the remaining runs.
            # train.py calls ray.init(log_to_driver=False), so the reason is in
            # the trial's error.txt rather than in train.log.
            if code != 0:
                summary.write(f"[{stamp()}] seed {seed} FAILED, continuing\n")

        summary.write(f"[{stamp()}] all seeds done\n")


if __name__ == "__main__":
    main()
