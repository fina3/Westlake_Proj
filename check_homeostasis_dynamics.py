"""Inspect the homeostatic dynamics without training anything.

Runs scripted movement against SocialHomeostasis_fullobs for each isolation
condition and reports how the needs actually evolve. Use it to decide whether
the rates in HOMEOSTASIS_CONFIG produce the behavior you want before spending
hours on PPO.

    conda activate marl && python check_homeostasis_dynamics.py

Two scripted policies are run per condition:

  approach_and_stay   - go to the partner and never leave. Shows how long
                        satiation takes, i.e. whether the agent would even
                        reach its set point within one episode.
  approach_and_leave  - go to the partner, leave once the social need is
                        satisfied, return when it has rebuilt. Shows how many
                        contact bouts one episode can contain.

The second policy is the target behavior. If it produces a single bout, the
episode is too short (or the rates too slow) for the leave-and-return cycle to
appear in training data.
"""

import argparse

import numpy as np

from current_config_xy import HOMEOSTASIS_CONFIG, SOCIAL_EPISODE_LENGTH
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS,
    SocialHomeostasis_fullobs,
)

UP, RIGHT, DOWN, LEFT, STAY = 0, 1, 2, 3, 4


def step_toward(env):
    """Greedy step reducing Manhattan distance to the partner."""
    row_delta = env.agent2_pos[0] - env.agent1_pos[0]
    col_delta = env.agent2_pos[1] - env.agent1_pos[1]

    if row_delta < 0:
        return UP
    if row_delta > 0:
        return DOWN
    if col_delta > 0:
        return RIGHT
    if col_delta < 0:
        return LEFT
    return STAY


def step_away(env):
    """Greedy step increasing Manhattan distance, respecting the walls."""
    row_delta = env.agent2_pos[0] - env.agent1_pos[0]
    col_delta = env.agent2_pos[1] - env.agent1_pos[1]

    if row_delta <= 0 and env.agent1_pos[0] < env.height - 1:
        return DOWN
    if row_delta > 0 and env.agent1_pos[0] > 0:
        return UP
    if col_delta <= 0 and env.agent1_pos[1] < env.width - 1:
        return RIGHT
    if col_delta > 0 and env.agent1_pos[1] > 0:
        return LEFT
    return STAY


def approach_and_stay(env):
    return step_toward(env)


def approach_and_leave(env):
    """Leave once the social need is satisfied, return when it has rebuilt.

    The hysteresis band stops the agent oscillating one cell per step around
    the set point.
    """
    satisfied = env.social_need <= env.social_set_point
    rebuilt = env.social_need >= env.social_set_point + 0.05

    if env.is_in_contact and satisfied:
        return step_away(env)
    if not env.is_in_contact and not rebuilt:
        return step_away(env)
    return step_toward(env)


POLICIES = {
    "approach_and_stay": approach_and_stay,
    "approach_and_leave": approach_and_leave,
}


def force_condition(env, isolation_duration):
    """Pin the episode to one isolation condition instead of a random draw."""
    env.isolation_duration = isolation_duration
    env.initial_social_need = env.get_initial_need(isolation_duration)
    env.social_need = float(env.initial_social_need)


def first_departure_step(contact_history):
    """Step at which the agent first broke contact, i.e. the first 1 -> 0
    transition. None if it never left."""
    for t in range(1, len(contact_history)):
        if contact_history[t - 1] == 1 and contact_history[t] == 0:
            return t + 1  # timesteps are 1-based
    return None


def run_episode(env, policy, isolation_duration):
    env.reset()
    force_condition(env, isolation_duration)
    # Always start from the same corner so latencies are comparable.
    env.agent1_pos = [0, 0]

    rewards = []
    steps_to_set_point = None

    while True:
        action = policy(env)
        _, reward, dones, info = env.step({"agent1": action, "agent2": STAY})
        rewards.append(reward["agent1"])

        if steps_to_set_point is None and env.social_need <= env.social_set_point:
            steps_to_set_point = env.timesteps

        if dones["__all__"]:
            break

    episode = dict(info["agent1"])
    episode["steps_to_set_point"] = steps_to_set_point
    episode["left_at"] = first_departure_step(env.contact_history)
    episode["min_bout"] = min(env.contact_bout_lengths) if env.contact_bout_lengths else 0
    episode["mean_gap"] = float(np.mean(env.gap_lengths)) if env.gap_lengths else 0.0
    episode["ended_in_contact"] = bool(env.contact_history[-1])
    return episode, rewards


def sparkline(values, width=48):
    """Coarse ASCII trace of a trajectory, sampled to `width` columns."""
    blocks = " .:-=+*#%@"
    if not values:
        return ""
    idx = np.linspace(0, len(values) - 1, width).astype(int)
    sampled = np.asarray(values)[idx]
    lo, hi = 0.0, 1.0
    scaled = np.clip((sampled - lo) / (hi - lo), 0, 1)
    return "".join(blocks[int(v * (len(blocks) - 1))] for v in scaled)


def main():
    parser = argparse.ArgumentParser(
        description="Check social homeostasis dynamics without training"
    )
    parser.add_argument(
        "--ts",
        type=int,
        default=SOCIAL_EPISODE_LENGTH,
        help="episode length (defaults to the configured training value)",
    )
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--width", type=int, default=8)
    args = parser.parse_args()

    env_config = {"height": args.height, "width": args.width, "ts": args.ts}
    env_config.update(HOMEOSTASIS_CONFIG)
    env = SocialHomeostasis_fullobs(config=env_config)

    print(f"episode length      : {args.ts} steps")
    print(f"arena               : {args.height} x {args.width}, partner at {env.partner_pos}")
    print(f"social set point    : {env.social_set_point}")
    print(f"satiation rate      : {env.social_satiation_rate} per contact step")
    print(f"build rate          : {env.social_build_rate} per isolated step")
    print(f"solitude set point  : {env.solitude_set_point}")
    print(f"solitude build rate : {env.solitude_build_rate} per contact step")
    print(f"solitude decay rate : {env.solitude_decay_rate} "
          f"(fraction of the need per isolated step)")
    print(f"reward scale        : {env.homeostatic_reward_scale}")
    print(f"movement cost       : {env.movement_cost}")

    # Both needs are dN/dt = -k(N - target), so each has a fixed point at
    # contact fraction f. Social regulation pins f, and the solitude rates have
    # to place its fixed point on its own set point at that same f. Printing
    # both is the check that was missing when solitude spent an entire 16M step
    # run stuck on its floor.
    headroom = env.social_build_rate * (env.social_need_max - env.social_set_point)
    f_ss = headroom / (env.social_satiation_rate + headroom)
    solitude_star = (f_ss * env.solitude_build_rate) / (
        (1 - f_ss) * env.solitude_decay_rate
    )
    print()
    print(f"steady-state contact fraction implied by the social rates : {f_ss:.3f}")
    print(f"solitude fixed point at that fraction                     : "
          f"{solitude_star:.3f}  (set point {env.solitude_set_point})")
    if not 0.5 * env.solitude_set_point <= solitude_star <= 2.0 * env.solitude_set_point:
        print("  WARNING: solitude settles far from its set point at the contact")
        print("           fraction the social drive demands. Retune "
              "solitude_build_rate / solitude_decay_rate.")

    for policy_name, policy in POLICIES.items():
        print()
        print("=" * 78)
        print(f"policy: {policy_name}")
        print("=" * 78)
        header = (
            f"{'isol':>5} {'need0':>6} {'contact@':>9} {'satiated@':>12} "
            f"{'left@':>7} {'bouts':>6} {'meanbout':>9} {'minbout':>8} "
            f"{'meangap':>8} {'total':>6} {'endneed':>8} {'reward':>8}"
        )
        print(header)
        print("-" * len(header))

        traces = []
        for condition in ISOLATION_CONDITIONS:
            m, rewards = run_episode(env, policy, condition)
            if m["initial_social_need"] <= env.social_set_point:
                # Nothing was satiated: this condition starts under the set
                # point, so reporting a step number would be misleading.
                satiated = "below@reset"
            elif m["steps_to_set_point"] is not None:
                satiated = str(m["steps_to_set_point"])
            else:
                satiated = "never"
            left = str(m["left_at"]) if m["left_at"] is not None else "never"
            print(
                f"{condition:>5} "
                f"{m['initial_social_need']:>6.2f} "
                f"{m['latency_to_first_contact']:>9} "
                f"{satiated:>12} "
                f"{left:>7} "
                f"{m['contact_bout_count']:>6} "
                f"{m['mean_contact_bout_duration']:>9.1f} "
                f"{m['min_bout']:>8} "
                f"{m['mean_gap']:>8.1f} "
                f"{m['total_contact_duration']:>6} "
                f"{m['final_social_need']:>8.3f} "
                f"{sum(rewards):>8.2f}"
            )
            traces.append(
                (
                    condition,
                    list(env.social_need_history),
                    list(env.solitude_need_history),
                    rewards,
                )
            )

        print()
        print("social need over the episode (space = 0.0, @ = 1.0):")
        for condition, history, _, _ in traces:
            print(f"  {condition}d |{sparkline(history)}|")

        print()
        print("solitude need over the episode (same scale):")
        for condition, _, history, _ in traces:
            arr = np.asarray(history)
            print(
                f"  {condition}d |{sparkline(history)}|  "
                f"min {arr.min():.3f}  mean {arr.mean():.3f}  max {arr.max():.3f}"
            )
        floored = [
            condition
            for condition, _, history, _ in traces
            if np.mean(np.asarray(history) <= env.solitude_need_min) > 0.5
        ]
        if floored:
            print(f"  WARNING: solitude sat on its floor for most of the episode in "
                  f"{floored} - it has no fixed point to settle at and will "
                  f"contribute no reward gradient.")

        print()
        print("per-step reward magnitude:")
        for condition, _, _, rewards in traces:
            arr = np.asarray(rewards)
            print(
                f"  {condition}d  min {arr.min():+.4f}  max {arr.max():+.4f}  "
                f"mean {arr.mean():+.4f}"
            )

    print()
    print("-" * 78)
    print(
        "If approach_and_leave shows 1 bout and 'satiated' is late or never,\n"
        "the leave-and-return cycle will not fit in an episode. Either raise\n"
        "social_satiation_rate / social_build_rate in HOMEOSTASIS_CONFIG\n"
        "(current_config_xy.py) or raise the episode length via env_config['ts'].\n"
        "Nothing in the environment code needs to change either way."
    )


if __name__ == "__main__":
    main()
