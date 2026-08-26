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
    python run_seeds.py --ks 0.005 0.0025 --seeds 101 \
        --results_root ./results/ks_sweep   # arm x seed, still one at a time
    python run_seeds.py --kb 0.001 0.002 0.004 --seeds 101 \
        --results_root ./results/kb_sweep   # the slide-44 build-rate sweep
    python run_seeds.py --kdecay 25 50 100 --seeds 101 \
        --results_root ./results/kdecay_sweep   # slide 57, diminishing satiation
    python run_seeds.py --krec 5 25 --hold social_satiation_decay_scale=25 \
        --seeds 101 --train_iter 2000 \
        --results_root ./results/krec_sweep   # the clock recovers, K held at 25
    python run_seeds.py --lam 1.0 0.95 --seeds 101 102 --train_iter 1500 \
        --results_root ./results/lambda_ablation   # HYPERPARAMETERS.md 5.1
    python run_seeds.py --condition SocialHomeostasisTwoDynamic_fullobs \
        --kb 0.001 0.002 0.004 --seeds 101 --train_iter 2000 \
        --results_root ./results/two_dynamic_kb_sweep   # both agents moving

--results_root has no useful default for a new experiment: it still points at
the tree of whichever sweep was run last, so pass it explicitly.
"""

import argparse
import datetime
import os
import signal
import subprocess
import sys
import time

CONDITION = "SocialHomeostasis_fullobs"
TWO_DYNAMIC_CONDITION = "SocialHomeostasisTwoDynamic_fullobs"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    p.add_argument("--train_iter", type=int, default=4000)
    p.add_argument(
        "--ks",
        type=float,
        nargs="+",
        default=None,
        help="k_s arms to sweep (social_satiation_rate). Each arm gets its own "
        "ks_<value>/ level under --results_root, and every seed is run under "
        "every arm. Omit for a plain seed sweep at the config's k_s, which "
        "keeps the old <results_root>/seed_<n>/ layout.",
    )
    p.add_argument(
        "--kb",
        type=float,
        nargs="+",
        default=None,
        help="k_b arms to sweep (social_build_rate_reunion), same layout under "
        "kb_<value>/. Mutually exclusive with --ks: sweeping both at once "
        "would confound the two rates.",
    )
    p.add_argument(
        "--kdecay",
        type=float,
        nargs="+",
        default=None,
        help="K arms to sweep (social_satiation_decay_scale) under K_<value>/, "
        "the slide-57 diminishing-satiation experiment. Mutually exclusive "
        "with --ks and --kb: K only means anything relative to a fixed k_s.",
    )
    p.add_argument(
        "--krec",
        type=float,
        nargs="+",
        default=None,
        help="R arms to sweep (social_satiation_recovery_scale) under R_<value>/: "
        "how fast the satiation clock unwinds while apart. Only meaningful with "
        "a decay scale held fixed, so pass it with "
        "--hold social_satiation_decay_scale=<K>. Its control arm is R = None, "
        "the instantaneous reset, which is the existing K_<K> run of the kdecay "
        "sweep at the same k_s, seed and iteration count.",
    )
    p.add_argument(
        "--hold",
        nargs="+",
        default=None,
        metavar="KEY=VALUE",
        help="extra train.py flags appended to every arm, e.g. "
        "--hold social_satiation_decay_scale=25. For the parameter a sweep "
        "holds fixed while varying another, so the constant is recorded on the "
        "command line and in params.json rather than edited into the config.",
    )
    p.add_argument(
        "--lam",
        type=float,
        nargs="+",
        default=None,
        help="GAE lambda arms (train.py --gae_lambda) under lam_<value>/. The "
        "only optimiser knob wired up here, and unlike the rate sweeps it takes "
        "its control as an explicit arm: pass 1.0 alongside 0.95 rather than "
        "comparing against an older tree, because runs before 2026-08-10 "
        "recorded no optimiser keys in params.json and cannot be shown to be a "
        "lambda=1.0 control from their own artefacts. See "
        "report/HYPERPARAMETERS.md 5.1.",
    )
    p.add_argument(
        "--near",
        type=float,
        nargs="+",
        default=None,
        help="near-field radius arms (train.py --social_near_field_radius) "
        "under near_<value>/, the graded-contact design from the 2026-07-08 JC "
        "deck. Its control is the binary environment, which is what every other "
        "sweep already runs - so compare a near arm against the matching arm of "
        "the same k_s/k_b sweep rather than passing a control arm here.",
    )
    p.add_argument(
        "--condition",
        default=CONDITION,
        choices=[CONDITION, TWO_DYNAMIC_CONDITION],
        help="which environment the arms are trained in. The default is the "
        "static-partner task every sweep so far has used; "
        f"{TWO_DYNAMIC_CONDITION} re-runs the same arms with both agents "
        "moving and regulating. The arm values mean the same thing in both, so "
        "a sweep is comparable across conditions - keep --train_iter and the "
        "arm list identical and compare at a matched checkpoint index.",
    )
    p.add_argument(
        "--results_root",
        default="./results/seeds_nosolitude",
        help="one subdirectory per seed is created under here",
    )
    p.add_argument(
        "--model",
        type=str,
        choices=["rnn2", "mlp2"],
        default="rnn2",
        help="policy network for every arm in this sweep (train.py --model). "
        "Not a sweep dimension: an architecture is the thing a whole sweep is "
        "run under, so cross it by running the sweep twice and comparing "
        "results_roots, which is how report/HYPERPARAMETERS.md 6 is answered.",
    )
    p.add_argument(
        "--wait_for",
        type=int,
        default=None,
        help="pid to wait on before starting, normally the run_seeds.py runner "
        "already on the machine. Two trainers measured ~15 s/iter against "
        "~3.7 s/iter for one, so queueing beats competing. Omit to start now.",
    )
    p.add_argument(
        "--poll",
        type=int,
        default=60,
        help="seconds between checks on --wait_for",
    )
    p.add_argument(
        "--no_detach",
        action="store_true",
        help="stay in the caller's session, e.g. to watch a short run",
    )
    return p.parse_args()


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


def stamp():
    return datetime.datetime.now().strftime("%H:%M:%S")


def detach(log_path):
    """Put the runner beyond the reach of whatever kills the launching shell.

    os.setsid() alone was not enough. The 2026-08-04 sweep was launched that
    way and lost its runner partway through seed 101: the trainer, already
    forked, survived as an orphan and ran to completion, but nothing was left
    to start seeds 102-104, so three of four runs never happened and the log
    ends mid-sweep with no exit line. A session leader is still a descendant of
    its launcher, so anything that walks the process tree reaches it.

    The double fork reparents this process to init, so it leaves that tree
    entirely; SIGHUP is ignored so a terminal hangup cannot reach it either.
    The intermediate parents must _exit rather than return, or several copies
    run the sweep at once. Standard output is redirected because the pipe we
    inherited dies with the launcher, and writing to it afterwards raises
    EPIPE - which is one way to lose a runner mid-sweep.
    """
    if os.fork() > 0:
        os._exit(0)
    os.setsid()
    if os.fork() > 0:
        os._exit(0)

    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    sys.stdout.flush()
    sys.stderr.flush()
    out = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(out, 1)
    os.dup2(out, 2)


def main():
    args = parse_args()

    # Before detaching, or the message lands in runner.log where nobody is
    # looking and the shell reports a clean exit.
    SWEEPS = (
        ("ks", "--social_satiation_rate", args.ks),
        ("kb", "--social_build_rate_reunion", args.kb),
        ("K", "--social_satiation_decay_scale", args.kdecay),
        ("R", "--social_satiation_recovery_scale", args.krec),
        ("lam", "--gae_lambda", args.lam),
        ("near", "--social_near_field_radius", args.near),
    )
    requested = [s for s in SWEEPS if s[2]]
    if len(requested) > 1:
        sys.exit("sweep one parameter at a time - "
                 f"{', '.join(s[0] for s in requested)} were all given. Varying "
                 "two of them together confounds them.")

    # One arm of None means "run at the config's rates", and keeps the flat
    # <results_root>/seed_<n>/ layout every earlier sweep used.
    swept_prefix, swept_flag, arms = requested[0] if requested else (
        "kb", "--social_build_rate_reunion", [None])

    held = []
    for item in args.hold or []:
        if "=" not in item:
            sys.exit(f"--hold takes KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if key.lstrip("-") == swept_flag.lstrip("-"):
            sys.exit(f"--hold {key} is also the swept parameter - pick one.")
        held += [f"--{key.lstrip('-')}", value]

    os.makedirs(args.results_root, exist_ok=True)

    if not args.no_detach:
        detach(os.path.join(args.results_root, "runner.log"))
    summary_path = os.path.join(args.results_root, "run_seeds.log")

    with open(summary_path, "a", buffering=1) as summary:
        summary.write(f"[{stamp()}] pid {os.getpid()} sid {os.getsid(0)} "
                      f"{args.condition} model {args.model} "
                      f"seeds {args.seeds} x {args.train_iter} iters"
                      + (f" x {swept_prefix} {arms}" if arms != [None] else "")
                      + "\n")

        # Waiting inside the detached process, not before detaching, so the
        # launching shell returns immediately and the wait survives it.
        if args.wait_for:
            summary.write(f"[{stamp()}] waiting on pid {args.wait_for}\n")
            while pid_alive(args.wait_for):
                time.sleep(args.poll)
            summary.write(f"[{stamp()}] pid {args.wait_for} gone, starting\n")

        # Arms are sequential inside this one detached process on purpose.
        # Launching a runner per arm would put them on the CPU together, and
        # four concurrent trials measured ~15 s/iter against ~3.7 s/iter for
        # one - the same reason the seeds themselves run one at a time.
        for rate in arms:
            if rate is not None:
                arm_root = os.path.join(args.results_root, f"{swept_prefix}_{rate:g}")
                summary.write(
                    f"[{stamp()}] arm {swept_prefix}={rate:g} -> {arm_root}\n")
            else:
                arm_root = args.results_root

            for seed in args.seeds:
                out_dir = os.path.join(arm_root, f"seed_{seed}")
                os.makedirs(out_dir, exist_ok=True)
                log_path = os.path.join(out_dir, "train.log")
                label = f"seed {seed}" + (
                    f" {swept_prefix}={rate:g}" if rate is not None else "")

                cmd = [
                    sys.executable, "train.py",
                    "--condition", args.condition,
                    "--output_dir", out_dir,
                    "--train_iter", str(args.train_iter),
                    "--num_gpus", "0",
                    "--seed", str(seed),
                    "--checkpoint_frequency", "10",
                    "--model", args.model,
                ]
                if rate is not None:
                    cmd += [swept_flag, repr(float(rate))]
                cmd += held

                summary.write(f"[{stamp()}] {label} start -> {log_path}\n")
                with open(log_path, "w") as log:
                    code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                summary.write(f"[{stamp()}] {label} exit {code}\n")

                # Keep going: one seed dying should not cost the remaining runs.
                # train.py calls ray.init(log_to_driver=False), so the reason is
                # in the trial's error.txt rather than in train.log.
                if code != 0:
                    summary.write(f"[{stamp()}] {label} FAILED, continuing\n")

        summary.write(f"[{stamp()}] all seeds done\n")


if __name__ == "__main__":
    main()
