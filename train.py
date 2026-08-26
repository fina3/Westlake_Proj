import argparse
import os
import ray
import importlib
from ray import tune
from current_config_xy import get_config
from ray.rllib.agents.ppo import PPOTrainer
import re


def get_args():
    import torch

    parser = argparse.ArgumentParser(description="Train MARL cooperation agents")

    parser.add_argument(
        "--gpu_id",
        type=str,
        default="0",
        help="which gpu to use - 0 or 1",
    )
    parser.add_argument(
        "--num_gpus",
        type=float,
        default=0.3,
        help="Number of GPUs to run on (can be a fraction)",
    )
    parser.add_argument(
        "--env_dir",
        type=str,
        default="MultiAgentSync_fullobs_samefield_randnose_xycoords.py",
        help="environment file",
    )
    parser.add_argument(
        "--condition",
        type=str,
        choices=[
            "MultiAgentSync_fullobs",
            "MultiAgentSing_fullobs",
            "MultiAgentSync_noobs",
            "MultiAgentSing_noobs",
            "SocialHomeostasis_fullobs",
            "SocialHomeostasisTwoDynamic_fullobs",
        ],
        default="MultiAgentSync_fullobs",
        help="condition choices: non-coop/coop, fullobs/noobs. "
        "SocialHomeostasis_fullobs is the homeostatic task against a static "
        "partner; SocialHomeostasisTwoDynamic_fullobs is the same task with "
        "both agents moving, both regulating, and one shared policy.",
    )

    parser.add_argument(
        "--load_policy",
        type=str,
        default=None,
        help="directory to the previously-trained policy to load",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
    )
    parser.add_argument(
        "--l2_curr", type=float, default=0.01, help="L2-reg on recurrence"
    )

    parser.add_argument("--l2_inp", type=float, default=0, help="L2-reg on input")
    parser.add_argument(
        "--coop_window", type=int, default=2, help="time window for agents cooperation"
    )
    parser.add_argument(
        "--randomize_loc",
        type=bool,
        default=True,
        help="randomize np and water after correct, generally true",
    )
    parser.add_argument(
        "--randomize_miss",
        type=bool,
        default=False,
        help="randomize np and water after miss, generally false",
    )
    parser.add_argument(
        "--train_iter", type=int, default=4000, help="number of training iterations"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed. Omit and one is drawn from system entropy, printed, and "
        "saved into the trial's params.json - so runs still differ from each "
        "other but any of them can be reproduced exactly by passing its seed "
        "back in. Never left unset: the 2026-07-26 run had seed=None and is "
        "gone for good.",
    )
    parser.add_argument(
        "--social_satiation_rate",
        type=float,
        default=None,
        help="k_s: the flat decrement applied to social need on each contact "
        "step. Omit to use the value in HOMEOSTASIS_CONFIG (0.01). The "
        "ks_values sweep passes 0.005 and 0.0025. Whatever is used is written "
        "into the trial's params.json, which is where the evaluation scripts "
        "read it back from.",
    )
    parser.add_argument(
        "--social_build_rate_reunion",
        type=float,
        default=None,
        help="k_b: how fast social need rebuilds during in-episode gaps, "
        "N_{t+1} = N_t + k_b (1 - N_t). Omit to use HOMEOSTASIS_CONFIG (0.002). "
        "The kb_var sweep passes 0.001 / 0.002 / 0.004. The isolation build "
        "rate is deliberately not exposed: it fixes what each condition's "
        "initial need means and must stay equal across arms.",
    )
    parser.add_argument(
        "--social_satiation_decay_scale",
        type=float,
        default=None,
        help="K in k_s,eff = k_s * exp(-l_t / K), where l_t is time already "
        "spent in the current contact bout. Omit for the flat satiation rate "
        "every run before 2026-08-12 used (HOMEOSTASIS_CONFIG: None). The "
        "slide-57 sweep passes 25 / 50 / 100, which cap a single bout at "
        "0.26 / 0.51 / 1.01 of need against a 5d deprivation of 0.692. The "
        "clock resets on any gap, so leaving restores the full rate.",
    )
    parser.add_argument(
        "--social_near_field_radius",
        type=float,
        default=None,
        help="Radius in cells of the graded approach band from the 2026-07-08 "
        "JC deck, which satiates need at distance 1..r as well as on contact. "
        "The deck's zones are contact <1 cm, near 1-3 cm and alone >3 cm in an "
        "8 cm field, so 3 is its equivalent here. Omit for the binary "
        "environment every run before this used (HOMEOSTASIS_CONFIG: None). "
        "It changes the need update only: a near-field step is still a gap, so "
        "contact bouts and both hazards keep their existing definitions.",
    )
    parser.add_argument(
        "--social_near_satiation_scale",
        type=float,
        default=None,
        help="Fraction of k_s that the near band satiates at. Default is the "
        "deck's 0.04/0.12 = 0.333. Only meaningful with "
        "--social_near_field_radius set.",
    )
    parser.add_argument(
        "--social_satiation_recovery_scale",
        type=float,
        default=None,
        help="R: how fast the satiation clock unwinds while apart, exp(-1/R) "
        "per gap step. Omit for the instantaneous reset (HOMEOSTASIS_CONFIG: "
        "None), which is what the K sweep ran under and what let the policies "
        "restore the full rate with a one-step flicker off the partner cell. "
        "A one-step gap buys back 1 - exp(-1/R): 18% at R=5, 4% at R=25. Only "
        "meaningful together with --social_satiation_decay_scale.",
    )
    parser.add_argument(
        "--isolation_schedule",
        type=str,
        choices=["random", "cycle"],
        default=None,
        help="How each episode draws its isolation condition. 'random' is the "
        "shipped behaviour; 'cycle' walks 0/1/3/5 in order so a 13-episode "
        "batch holds 3-4 of each instead of a multinomial draw. Same marginal "
        "distribution, lower gradient variance, no extra compute. Omit to use "
        "HOMEOSTASIS_CONFIG ('random').",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["rnn2", "mlp2"],
        default="rnn2",
        help="Policy network. 'rnn2' is the inherited one-layer Elman ReLU RNN, "
        "unmodified since the fork point and the default for every run so far. "
        "'mlp2' is a feedforward control with the same 78,086 parameters, for "
        "the report/HYPERPARAMETERS.md 6 question of whether the recurrence is "
        "doing anything under _fullobs. Recorded in params.json either way.",
    )

    # --- PPO optimisation overrides -------------------------------------- #
    # All default to None, meaning "use PPO_CONFIG in current_config_xy.py",
    # which holds the inherited RLlib defaults. Passing any of these records
    # it in the trial's params.json. See report/HYPERPARAMETERS.md.
    parser.add_argument(
        "--gae_lambda",
        type=float,
        default=None,
        help="GAE lambda. Inherited default is 1.0, i.e. pure Monte Carlo "
        "advantages with no variance reduction past the baseline. 0.95 is the "
        "standard value and the recommended change; the critic's absolute "
        "error is small, so bootstrapping costs almost no bias.",
    )
    parser.add_argument(
        "--entropy_coeff",
        type=float,
        default=None,
        help="Entropy bonus. Inherited default is 0.0, under which policy "
        "entropy falls from 1.598 (uniform over 5 actions) to ~0.04 by "
        "iteration 200 and stays there. 0.003-0.01 keeps exploration alive.",
    )
    parser.add_argument(
        "--num_sgd_iter",
        type=int,
        default=None,
        help="SGD epochs per training iteration. Inherited default is 30, "
        "which is ~930 gradient steps over one 4000-step batch. 10-15 is more "
        "typical and slows the entropy collapse.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=None,
        help="Env steps per training iteration. Inherited default is 4000, "
        "about 13.3 episodes of 300 steps, so ~3.3 per isolation condition. "
        "Raising it costs compute proportionally - try --isolation_schedule "
        "cycle first, which buys balance for free.",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=None,
        help="Global grad-norm clip. Inherited default is None (no clipping) "
        "despite an ungated ReLU RNN. Observed grad_gnorm peaks at 17.7 near "
        "iteration 20 then settles below 1, so this is a guard rail rather "
        "than a fix for an observed failure.",
    )

    parser.add_argument("--checkpoint_frequency", type=int, default=10)
    parser.add_argument("--resume", default=False)

    args = parser.parse_args()

    if args.num_gpus > 0 and not torch.cuda.is_available():
        print("No GPU available. Setting num_gpus to 0.")
        args.num_gpus = 0  # Use CPU if no GPU is available

    print("Running trails with the following arguments: ", args)
    return args


if __name__ == "__main__":

    args = get_args()
    if not args.load_policy:
        restore_path = None
    else:
        analysis = tune.ExperimentAnalysis(os.path.abspath(args.load_policy))
        restore_path = analysis.get_best_checkpoint(
            trial=analysis.get_best_trial(metric="episode_reward_mean"),
            metric="episode_reward_mean",
            mode="max",
            return_path=True,
        )
        print(restore_path)
        last_folder = os.path.basename(restore_path)
        checkpoint_number = int(last_folder[11:])
        args.train_iter += checkpoint_number
    print(f"restoring{restore_path}, target iterations {args.train_iter}")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    # Set up Ray.
    ray.init(log_to_driver=False, num_gpus=1)

    # Fetch experiment configurations
    config, env_config = get_config(args)

    # Create progress report
    from ray.tune import CLIReporter

    reporter = CLIReporter(
        max_progress_rows=10, max_report_frequency=300, infer_limit=8
    )
    reporter.add_metric_column("policy_reward_mean")
    print(args.output_dir)
    # Normalize the --resume flag: treat bool False, the string "False", and
    # None all as "start fresh". Any other value is the name of an existing
    # experiment folder to resume from. (argparse defaults --resume to bool
    # False, so comparing only against the string "False" wrongly enabled
    # resume on direct `python train.py` runs and crashed TrialRunner init.)
    fresh_start = args.resume in (False, "False", None)

    # Run training
    analysis = tune.run(
        PPOTrainer,
        config=config,
        progress_reporter=reporter,
        checkpoint_freq=args.checkpoint_frequency,
        checkpoint_at_end=True,
        stop={
            "training_iteration": args.train_iter,
        },
        local_dir=args.output_dir,
        verbose=1,
        restore=restore_path,
        name=None if fresh_start else args.resume,
        resume=False if fresh_start else True,
    )

    # Find best result - the dir here can be used for the next training stage
    best_result = analysis.get_best_checkpoint(
        trial=analysis.get_best_trial(metric="episode_reward_mean"),
        metric="episode_reward_mean",
        mode="max",
    )
    print(f"best iteration{best_result}")

    ray.shutdown()
