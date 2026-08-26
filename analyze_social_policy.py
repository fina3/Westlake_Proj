"""Test whether a *trained* policy reproduces the isolation-rebound result.

check_homeostasis_dynamics.py verifies the environment using a scripted
controller. This script asks the different question: does the learned RNN
policy actually show

  1. more contact after longer isolation, and
  2. withdrawal once the social need is satisfied?

Isolation conditions are forced rather than sampled, so every condition gets
the same number of episodes and the comparison is balanced.

    conda activate marl
    python analyze_social_policy.py --checkpoint_dir results/social_sanity300
"""

import argparse
import glob
import json
import os

import numpy as np
import ray
from ray import tune
from ray.rllib.agents.ppo import PPOTrainer
from scipy.stats import spearmanr

from current_config_xy import HOMEOSTASIS_CONFIG, SOCIAL_EPISODE_LENGTH, get_config
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS,
    SocialHomeostasis_fullobs,
)

STAY = 4


def get_args():
    import torch

    parser = argparse.ArgumentParser(
        description="Evaluate a trained social homeostasis policy"
    )
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--num_gpus", type=float, default=0)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument(
        "--condition", type=str, default="SocialHomeostasis_fullobs"
    )
    parser.add_argument("--episodes", type=int, default=30, help="per condition")
    parser.add_argument("--l2_curr", type=float, default=0.1)
    parser.add_argument("--l2_inp", type=float, default=0)
    parser.add_argument("--coop_window", type=int, default=2)
    parser.add_argument("--randomize_loc", type=bool, default=True)
    parser.add_argument("--randomize_miss", type=bool, default=False)

    args = parser.parse_args()
    if args.num_gpus > 0 and not torch.cuda.is_available():
        args.num_gpus = 0
    return args


def trained_env_config(ck_path):
    """The homeostasis rates the checkpoint was actually trained with.

    get_config() builds env_config from the module-level HOMEOSTASIS_CONFIG, so
    an evaluation run uses whatever is in the *file* rather than whatever the
    policy was *trained* under. That is fine while one set of rates is checked
    in, and silently wrong the moment a sweep varies them: rolling the k_s =
    0.0025 policy out at 0.01 produces a complete, plausible set of panels
    describing a dynamics the agent never saw.

    RLlib writes the whole env_config into the trial's params.json, so the run
    describes itself. Read it back and let it win.

    Returns {} when there is nothing to read - an older tree, or a checkpoint
    passed directly rather than as an experiment directory - so callers fall
    back to the file defaults exactly as before.
    """
    for pattern in ("params.json", "*/params.json", "*/*/params.json"):
        hits = sorted(glob.glob(os.path.join(ck_path, pattern)))
        if hits:
            break
    else:
        return {}
    if not hits:
        return {}

    with open(hits[0]) as fh:
        env_config = json.load(fh).get("env_config", {})
    resolved = {k: env_config[k] for k in HOMEOSTASIS_CONFIG if k in env_config}

    # Pre-split checkpoints - which is every run before kb_var, including both
    # k_s arms and the k_s = 0.01 control - carry only the fused
    # social_build_rate. That key is no longer in HOMEOSTASIS_CONFIG, so the
    # filter above drops it and the policy would silently be evaluated at
    # kb_var's defaults. Mapping it onto both halves is exactly what running
    # those checkpoints under their own dynamics means, since before the split
    # one number did both jobs.
    if "social_build_rate" in env_config and "social_build_rate_reunion" not in env_config:
        legacy = env_config["social_build_rate"]
        resolved["social_build_rate_isolation"] = legacy
        resolved["social_build_rate_reunion"] = legacy
        print(f"pre-split checkpoint: social_build_rate {legacy} applied to "
              "both the isolation and reunion rates")
    return resolved


def trained_model(ck_path):
    """The custom_model the checkpoint was actually trained with.

    Same failure as trained_env_config guards against, one layer up: get_config
    builds the model block from the file, so evaluating an mlp2 checkpoint
    under the rnn2 default builds the wrong network. That one at least fails
    loudly, on a state-dict mismatch - but only because the two architectures
    happen to have differently named parameters, which is luck rather than a
    guarantee.

    Returns None when there is nothing to read - every run before 2026-08-13
    predates the flag - so callers fall back to the rnn2 default those runs
    were all trained under.
    """
    for pattern in ("params.json", "*/params.json", "*/*/params.json"):
        hits = sorted(glob.glob(os.path.join(ck_path, pattern)))
        if hits:
            break
    else:
        return None
    if not hits:
        return None

    with open(hits[0]) as fh:
        return json.load(fh).get("model", {}).get("custom_model")


def apply_trained_env_config(env_config, ck_path, overrides=None):
    """Overlay the checkpoint's rates onto env_config, announcing any change.

    A mismatch between the file and the checkpoint is the whole point of this
    function, so it is printed rather than swallowed: the log of every rollout
    then records which rates it ran under. `overrides` (explicit command-line
    values) win over both, for deliberate cross-condition probes.
    """
    trained = trained_env_config(ck_path)
    if not trained:
        print("no params.json next to the checkpoint - using the rates in "
              "current_config_xy.py")
        return env_config

    differs = {k: v for k, v in trained.items() if env_config.get(k) != v}
    env_config.update(trained)
    for key, value in (overrides or {}).items():
        if value is not None:
            env_config[key] = value
            differs.pop(key, None)

    if differs:
        print("rates restored from the checkpoint's params.json:")
        for key, value in sorted(differs.items()):
            print(f"  {key}: {HOMEOSTASIS_CONFIG.get(key)} (file) -> {value} (trained)")
    else:
        print("checkpoint rates match current_config_xy.py")
    if overrides and any(v is not None for v in overrides.values()):
        for key, value in sorted(overrides.items()):
            if value is not None:
                print(f"  {key}: {value} (forced on the command line)")
    return env_config


def find_best_checkpoint(ck_path):
    analysis = tune.ExperimentAnalysis(os.path.abspath(ck_path))
    checkpoints = analysis.get_trial_checkpoints_paths(
        trial=analysis.get_best_trial("episode_reward_mean", mode="max"),
        metric="episode_reward_mean",
    )
    rewards = [c[1] for c in checkpoints]
    idx = int(np.argmax(rewards))
    print(f"best checkpoint: index {idx}, episode_reward_mean {rewards[idx]:.3f}")
    return checkpoints[idx][0]


def force_condition(env, isolation_duration):
    env.isolation_duration = isolation_duration
    env.initial_social_need = env.get_initial_need(isolation_duration)
    env.social_need = float(env.initial_social_need)


def run_episode(env, agent, isolation_duration):
    obs = env.reset()
    force_condition(env, isolation_duration)
    # The forced need has to be visible to the policy on its first decision.
    obs = env._get_obs()

    state1 = [np.zeros(256, np.float32) for _ in range(2)]

    need_trace = []
    contact_trace = []

    while True:
        # Record the state the policy is acting on, before it acts.
        need_trace.append(env.social_need)
        contact_trace.append(int(env.is_in_contact))

        a1, state1, _ = agent.compute_single_action(
            observation=obs["agent1"], state=state1, policy_id="policy1"
        )
        # policy2 is not queried: the environment discards agent2's action, so
        # the result would be identical and it doubles the rollout cost.
        obs, _, dones, info = env.step({"agent1": a1, "agent2": STAY})
        if dones["__all__"]:
            break

    metrics = dict(info["agent1"])
    metrics["need_trace"] = need_trace
    metrics["contact_trace"] = contact_trace
    return metrics


def withdrawal_stats(episodes, set_point):
    """Is leaving driven by the social need being satisfied?

    For every in-contact step, ask whether the agent left on the next step.
    If withdrawal is need-driven, that probability should be much higher when
    the need is already at or below its set point than when it is not.
    """
    leave_when_satiated = 0
    stay_when_satiated = 0
    leave_when_needy = 0
    stay_when_needy = 0
    needs_at_departure = []

    for ep in episodes:
        contact = ep["contact_trace"]
        need = ep["need_trace"]
        for t in range(len(contact) - 1):
            if contact[t] != 1:
                continue
            left = contact[t + 1] == 0
            satiated = need[t] <= set_point
            if satiated:
                leave_when_satiated += left
                stay_when_satiated += not left
            else:
                leave_when_needy += left
                stay_when_needy += not left
            if left:
                needs_at_departure.append(need[t])

    def rate(leave, stay):
        total = leave + stay
        return (leave / total) if total else float("nan")

    return {
        "p_leave_satiated": rate(leave_when_satiated, stay_when_satiated),
        "p_leave_needy": rate(leave_when_needy, stay_when_needy),
        "n_satiated_steps": leave_when_satiated + stay_when_satiated,
        "n_needy_steps": leave_when_needy + stay_when_needy,
        "n_departures": len(needs_at_departure),
        "mean_need_at_departure": (
            float(np.mean(needs_at_departure)) if needs_at_departure else float("nan")
        ),
    }


def sparkline(values, width=48):
    blocks = " .:-=+*#%@"
    idx = np.linspace(0, len(values) - 1, width).astype(int)
    sampled = np.asarray(values)[idx]
    return "".join(blocks[int(np.clip(v, 0, 1) * (len(blocks) - 1))] for v in sampled)


def main():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    ray.init(log_to_driver=False, ignore_reinit_error=True)

    config, env_config = get_config(args)
    env_config = apply_trained_env_config(env_config, args.checkpoint_dir)
    config["env_config"] = env_config
    env = SocialHomeostasis_fullobs(config=env_config)
    set_point = env.social_set_point

    agent = PPOTrainer(config=config)
    agent.restore(find_best_checkpoint(args.checkpoint_dir))

    print(f"episodes per condition: {args.episodes}")
    print(f"episode length        : {env.timestep_limit}")
    print(f"social set point      : {set_point}")

    by_condition = {}
    for condition in ISOLATION_CONDITIONS:
        by_condition[condition] = [
            run_episode(env, agent, condition) for _ in range(args.episodes)
        ]

    # ---------------- question 1: contact vs isolation ---------------- #
    print()
    print("=" * 78)
    print("Q1  does contact increase with isolation?")
    print("=" * 78)
    header = (
        f"{'isol':>5} {'need0':>6} {'latency':>9} {'contact':>9} {'bouts':>7} "
        f"{'meanbout':>9} {'endneed':>8} {'meandist':>9}"
    )
    print(header)
    print("-" * len(header))

    iso_flat, contact_flat = [], []
    for condition in ISOLATION_CONDITIONS:
        eps = by_condition[condition]
        contact = np.array([e["total_contact_duration"] for e in eps], dtype=float)
        latency = np.array([e["latency_to_first_contact"] for e in eps], dtype=float)
        bouts = np.array([e["contact_bout_count"] for e in eps], dtype=float)
        meanbout = np.array([e["mean_contact_bout_duration"] for e in eps])
        endneed = np.array([e["final_social_need"] for e in eps])
        meandist = np.array([e["mean_partner_distance"] for e in eps])
        print(
            f"{condition:>5} "
            f"{eps[0]['initial_social_need']:>6.2f} "
            f"{latency.mean():>9.1f} "
            f"{contact.mean():>9.1f} "
            f"{bouts.mean():>7.2f} "
            f"{meanbout.mean():>9.1f} "
            f"{endneed.mean():>8.3f} "
            f"{meandist.mean():>9.2f}"
        )
        iso_flat.extend([condition] * len(eps))
        contact_flat.extend(contact.tolist())

    rho, pval = spearmanr(iso_flat, contact_flat)
    print()
    print(f"Spearman(isolation, total contact) = {rho:+.3f}  (p = {pval:.2g}, "
          f"n = {len(iso_flat)} episodes)")
    verdict_1 = rho > 0 and pval < 0.05
    print(f"VERDICT Q1: {'PASS' if verdict_1 else 'FAIL'} - "
          f"{'contact increases with isolation' if verdict_1 else 'no reliable positive relationship'}")

    # ---------------- question 2: withdrawal after satiation ---------------- #
    print()
    print("=" * 78)
    print("Q2  does the agent withdraw once satiated?")
    print("=" * 78)
    header = (
        f"{'isol':>5} {'P(leave|satiated)':>18} {'P(leave|needy)':>15} "
        f"{'departures':>11} {'need@departure':>15}"
    )
    print(header)
    print("-" * len(header))

    all_episodes = []
    for condition in ISOLATION_CONDITIONS:
        stats = withdrawal_stats(by_condition[condition], set_point)
        all_episodes.extend(by_condition[condition])
        print(
            f"{condition:>5} "
            f"{stats['p_leave_satiated']:>18.3f} "
            f"{stats['p_leave_needy']:>15.3f} "
            f"{stats['n_departures']:>11} "
            f"{stats['mean_need_at_departure']:>15.3f}"
        )

    pooled = withdrawal_stats(all_episodes, set_point)
    print()
    print(f"pooled: P(leave | satiated) = {pooled['p_leave_satiated']:.3f} "
          f"over {pooled['n_satiated_steps']} steps")
    print(f"        P(leave | needy)    = {pooled['p_leave_needy']:.3f} "
          f"over {pooled['n_needy_steps']} steps")
    verdict_2 = (
        pooled["n_satiated_steps"] > 0
        and pooled["n_needy_steps"] > 0
        and pooled["p_leave_satiated"] > pooled["p_leave_needy"]
    )
    print(f"VERDICT Q2: {'PASS' if verdict_2 else 'FAIL'} - "
          f"{'leaving is need-driven' if verdict_2 else 'leaving is not preferentially triggered by satiation'}")

    # ---------------- time course ---------------- #
    print()
    print("=" * 78)
    print("contact probability over the episode (space = 0.0, @ = 1.0)")
    print("approach-then-withdraw should rise early and fall later")
    print("=" * 78)
    for condition in ISOLATION_CONDITIONS:
        traces = np.array([e["contact_trace"] for e in by_condition[condition]])
        print(f"  {condition}d |{sparkline(traces.mean(axis=0))}|")

    print()
    print("mean social need over the episode (space = 0.0, @ = 1.0)")
    for condition in ISOLATION_CONDITIONS:
        traces = np.array([e["need_trace"] for e in by_condition[condition]])
        print(f"  {condition}d |{sparkline(traces.mean(axis=0))}|")

    ray.shutdown()


if __name__ == "__main__":
    main()
