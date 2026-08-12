"""Wait for a running sweep to finish, then run the TwoDynamic sweeps.

The kdecay sweep owns the machine until it is done, and two trainers on one
8-core laptop measured ~15 s/iter against ~3.7 s/iter for one - so these arms
wait rather than compete. This script is the waiter: it watches a pid, and when
that pid is gone it runs the k_b and k_s sweeps in the TwoDynamic condition,
one arm at a time, by calling run_seeds.py with --no_detach so each sweep is
finished before the next begins.

    conda activate marl
    python queue_two_dynamic.py --wait_for 3661
    python queue_two_dynamic.py --wait_for 3661 --dry_run   # print, don't run

Detaching is the same double fork run_seeds.py uses and for the same reason:
a plain background job sits in the launching shell's process group and dies
with it, which is how the 2026-08-04 sweep was lost. See run_seeds.detach.

Sleep is the other way a run like this dies - not by crashing but by taking
six times as long. The kdecay K=25 arm ran 2000 iterations in 12h30m against a
median iteration time of 3.8 s, which is 2.1h of actual compute: 16 iterations
between 83 and 268 absorbed 10.4h of wall clock because the machine slept from
01:21 until a caffeinate was attached at 10:50. So this script asserts a
caffeinate is holding before it queues anything, and refuses to start without
one. Attach it to this waiter's own pid, which outlives every arm:

    caffeinate -dims -w <pid of this script>
"""

import argparse
import datetime
import os
import subprocess
import sys
import time

from run_seeds import TWO_DYNAMIC_CONDITION, detach, stamp

# The two sweeps to re-run against a moving, regulating partner, in order.
# Arms and iteration count match the static-partner runs they are compared
# against - results/kb_sweep and results/ks_sweep - because an arm only means
# something next to the same arm in the other condition.
SWEEPS = (
    {
        "flag": "--kb",
        "arms": ["0.001", "0.002", "0.004"],
        "results_root": "./results/two_dynamic_kb_sweep",
        "note": "slide 44, k_b,reunion, against results/kb_sweep",
    },
    {
        "flag": "--ks",
        "arms": ["0.005", "0.0025"],
        "results_root": "./results/two_dynamic_ks_sweep",
        "note": "slide 40, k_s, against results/ks_sweep",
    },
)

TRAIN_ITER = "2000"
SEEDS = ["101"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--wait_for",
        type=int,
        default=None,
        help="pid to wait on before starting - the run_seeds.py runner of the "
        "sweep currently on the machine. Omit to start immediately.",
    )
    p.add_argument(
        "--poll",
        type=int,
        default=60,
        help="seconds between checks on that pid",
    )
    p.add_argument(
        "--log",
        default="./results/two_dynamic_queue.log",
        help="where this waiter records what it started and when",
    )
    p.add_argument(
        "--no_detach",
        action="store_true",
        help="stay in the caller's session",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="print the commands and exit without waiting or training",
    )
    p.add_argument(
        "--allow_sleep",
        action="store_true",
        help="skip the caffeinate check. Only for a short test - an unheld "
        "machine turned a 2.1h arm into 12.5h on 2026-08-12.",
    )
    return p.parse_args()


def sweep_command(sweep):
    return [
        sys.executable, "run_seeds.py",
        "--condition", TWO_DYNAMIC_CONDITION,
        sweep["flag"], *sweep["arms"],
        "--seeds", *SEEDS,
        "--train_iter", TRAIN_ITER,
        "--results_root", sweep["results_root"],
        # This process is already detached and must block until the sweep is
        # done, or both sweeps would land on the CPU together.
        "--no_detach",
    ]


def pid_alive(pid):
    """Signal 0 checks for existence without delivering anything."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists, owned by somebody else. Not ours to wait on, but alive.
        return True
    return True


def caffeinate_is_holding():
    """True if anything is asserting against system sleep right now."""
    try:
        out = subprocess.run(
            ["pmset", "-g", "assertions"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    for line in out.splitlines():
        if "PreventUserIdleSystemSleep" in line and "caffeinate" in line:
            return True
    return False


def main():
    args = parse_args()

    if args.dry_run:
        for sweep in SWEEPS:
            print(f"# {sweep['note']}")
            print(" ".join(sweep_command(sweep)))
        return

    if not args.allow_sleep and not caffeinate_is_holding():
        sys.exit(
            "no caffeinate assertion found - the machine can sleep, and a "
            "sleeping machine turned a 2.1h arm into 12.5h on 2026-08-12. "
            "Start this, note the printed pid, and run "
            "'caffeinate -dims -w <pid>' against it; or pass --allow_sleep."
        )

    if not args.no_detach:
        detach(os.path.splitext(args.log)[0] + ".runner.log")

    with open(args.log, "a", buffering=1) as log:
        log.write(
            f"[{stamp()}] queue pid {os.getpid()} sid {os.getsid(0)} "
            f"condition {TWO_DYNAMIC_CONDITION} "
            f"seeds {SEEDS} x {TRAIN_ITER} iters\n"
        )

        if args.wait_for:
            log.write(f"[{stamp()}] waiting on pid {args.wait_for}\n")
            waited = 0
            while pid_alive(args.wait_for):
                time.sleep(args.poll)
                waited += args.poll
            log.write(
                f"[{stamp()}] pid {args.wait_for} gone after "
                f"{waited // 60} min, starting\n"
            )

        for sweep in SWEEPS:
            cmd = sweep_command(sweep)
            log.write(f"[{stamp()}] {sweep['note']}\n")
            log.write(f"[{stamp()}] {' '.join(cmd)}\n")
            started = datetime.datetime.now()
            code = subprocess.call(cmd)
            mins = (datetime.datetime.now() - started).total_seconds() / 60
            log.write(
                f"[{stamp()}] {sweep['results_root']} exit {code} "
                f"after {mins:.0f} min\n"
            )
            # One sweep failing should not cost the other, the same way one
            # seed dying does not cost the rest of a sweep.
            if code != 0:
                log.write(f"[{stamp()}] FAILED, continuing to the next sweep\n")

        log.write(f"[{stamp()}] all TwoDynamic sweeps done\n")


if __name__ == "__main__":
    main()
