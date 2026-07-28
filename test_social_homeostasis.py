"""Environment tests for the social homeostasis task.

These are deterministic environment tests - no training, no rollouts. Run them
before training: they catch a drifting partner, an inverted need update or a
broken observation space in a second, instead of after hours of PPO.

    conda activate marl && pytest test_social_homeostasis.py -v
"""

import random

import numpy as np
import pytest

from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS,
    SocialHomeostasis_fullobs,
)

# Action encoding, as in _move: 0=up, 1=right, 2=down, 3=left, 4=nothing.
UP, RIGHT, DOWN, LEFT, STAY = 0, 1, 2, 3, 4


def make_env(**overrides):
    config = {"height": 8, "width": 8, "ts": 200}
    config.update(overrides)
    env = SocialHomeostasis_fullobs(config=config)
    env.reset()
    return env


def place_agent_in_contact(env):
    env.agent1_pos = list(env.agent2_pos)


def place_agent_far_from_partner(env):
    env.agent1_pos = [0, 0] if env.agent2_pos != [0, 0] else [env.height - 1, env.width - 1]
    assert env.agent1_pos != env.agent2_pos


# --------------------------------------------------------------------- #
# the partner is furniture                                              #
# --------------------------------------------------------------------- #


def test_partner_never_moves():
    env = make_env()
    original_position = list(env.agent2_pos)

    random.seed(0)
    for _ in range(100):
        env.step(
            {
                "agent1": random.randint(0, 4),
                "agent2": random.randint(0, 4),
            }
        )

    assert env.agent2_pos == original_position


def test_partner_action_is_ignored():
    """Every possible partner action, including ones that would move it off
    the grid edge, must leave it exactly where it started."""
    env = make_env()
    original_position = list(env.agent2_pos)

    for action in (UP, RIGHT, DOWN, LEFT, STAY):
        env.step({"agent1": STAY, "agent2": action})

    assert env.agent2_pos == original_position


def test_partner_stays_put_when_agent_walks_onto_it():
    env = make_env()
    original_position = list(env.agent2_pos)
    place_agent_in_contact(env)

    env.step({"agent1": STAY, "agent2": UP})

    assert env.agent2_pos == original_position
    assert env.is_in_contact


# --------------------------------------------------------------------- #
# isolation -> initial need                                             #
# --------------------------------------------------------------------- #


def test_longer_isolation_creates_higher_need():
    env = make_env()

    need_0 = env.get_initial_need(0)
    need_1 = env.get_initial_need(1)
    need_3 = env.get_initial_need(3)
    need_5 = env.get_initial_need(5)

    assert need_0 < need_1 < need_3 < need_5


def test_initial_need_is_applied_at_reset():
    env = make_env()
    for _ in range(50):
        env.reset()
        assert env.social_need == env.get_initial_need(env.isolation_duration)
        assert env.initial_social_need == env.social_need


def test_zero_isolation_gives_the_baseline_need():
    env = make_env()

    assert env.get_initial_need(0) == pytest.approx(env.baseline_social_need)


def test_initial_need_comes_from_the_in_episode_rule():
    """The isolation period must use the same update rule the episode uses, so
    the two cannot drift apart."""
    env = make_env()

    # One day of isolation, applied by hand with the episode's own rule.
    need = env.baseline_social_need
    for _ in range(env.isolation_steps_per_day):
        need = env.accumulate_social_need(need)

    assert env.get_initial_need(1) == pytest.approx(need)


def test_isolation_effect_saturates():
    """Equal increments of isolation must produce shrinking increases in need -
    an emergent property of headroom-proportional growth, not a stipulation."""
    env = make_env()
    needs = [env.get_initial_need(d) for d in (0, 1, 2, 3, 4, 5)]
    increments = [b - a for a, b in zip(needs, needs[1:])]

    assert increments == sorted(increments, reverse=True)
    assert all(i > 0 for i in increments)
    assert env.get_initial_need(100) <= env.social_need_max


def test_need_growth_never_exceeds_the_ceiling():
    env = make_env()
    need = env.social_need_max

    assert env.accumulate_social_need(need) == pytest.approx(env.social_need_max)


def test_all_isolation_conditions_are_sampled():
    """Every training batch should contain a mix of conditions."""
    env = make_env()
    random.seed(0)

    seen = set()
    for _ in range(200):
        env.reset()
        seen.add(env.isolation_duration)

    assert seen == set(ISOLATION_CONDITIONS)


# --------------------------------------------------------------------- #
# need dynamics                                                         #
# --------------------------------------------------------------------- #


def test_contact_reduces_social_need():
    env = make_env()
    place_agent_in_contact(env)
    env.social_need = 0.9

    before = env.social_need
    env.update_homeostatic_state()
    after = env.social_need

    assert after < before


def test_separation_increases_social_need():
    env = make_env()
    place_agent_far_from_partner(env)
    env.social_need = 0.5

    before = env.social_need
    env.update_homeostatic_state()
    after = env.social_need

    assert after > before


def test_contact_increases_solitude_need():
    env = make_env()
    place_agent_in_contact(env)
    env.solitude_need = 0.0

    before = env.solitude_need
    env.update_homeostatic_state()
    after = env.solitude_need

    assert after > before


def test_separation_reduces_solitude_need():
    env = make_env()
    place_agent_far_from_partner(env)
    env.solitude_need = 0.5

    before = env.solitude_need
    env.update_homeostatic_state()
    after = env.solitude_need

    assert after < before


def test_solitude_recovery_is_proportional_to_need():
    """The decrement must scale with the need, not be a flat step.

    A flat decrement leaves the drift independent of N, which is exactly what
    denied this need a fixed point. Asserting direction alone (as the two tests
    above do) cannot tell the two forms apart.
    """
    env = make_env()

    big = 0.5 - env.recover_solitude_need(0.5)
    small = 0.05 - env.recover_solitude_need(0.05)

    assert big == pytest.approx(10.0 * small, rel=1e-6)


# --------------------------------------------------------------------- #
# fixed points                                                          #
# --------------------------------------------------------------------- #
#
# The properties below are the ones whose absence went undetected for 16M
# timesteps. Direction and bound tests all pass for a need that has no interior
# equilibrium and is running to a wall, so they cannot catch it. Convergence to
# a predicted level *from both sides* can.


def run_fixed_duty_cycle(env, social_start, solitude_start, contact=1, isolated=7,
                         cycles=2000):
    """Drive a deterministic duty cycle f = contact / (contact + isolated).

    Returns the needs after the final isolated block, i.e. always sampled at the
    same phase of the cycle so two runs are directly comparable.
    """
    env.social_need = float(social_start)
    env.solitude_need = float(solitude_start)
    for _ in range(cycles):
        for _ in range(contact):
            place_agent_in_contact(env)
            env.update_homeostatic_state()
        for _ in range(isolated):
            place_agent_far_from_partner(env)
            env.update_homeostatic_state()
    return env.social_need, env.solitude_need


def test_solitude_converges_to_predicted_equilibrium_under_fixed_duty_cycle():
    env = make_env()
    f = 1.0 / 8.0
    predicted = (f * env.solitude_build_rate) / ((1 - f) * env.solitude_decay_rate)

    _, from_below = run_fixed_duty_cycle(env, 0.5, 0.0)
    _, from_above = run_fixed_duty_cycle(env, 0.5, 0.9)

    # Converging from both sides is the assertion that proves a *stable*
    # interior fixed point exists. Under a flat decrement both starts collapse
    # onto the 0.0 floor instead, so they agree at a bound rather than at the
    # predicted level - hence the bound checks as well.
    assert from_below == pytest.approx(from_above, abs=1e-3)
    assert from_below == pytest.approx(predicted, abs=0.02)
    assert env.solitude_need_min < from_below < env.solitude_need_max


def test_social_converges_to_predicted_equilibrium_under_fixed_duty_cycle():
    """The mirror of the test above. This one has always passed; it is here so
    the two needs are held to the same standard and the asymmetry between them
    cannot silently return."""
    env = make_env()
    f = 1.0 / 8.0
    predicted = 1 - (f * env.social_satiation_rate) / (
        (1 - f) * env.social_build_rate
    )

    from_below, _ = run_fixed_duty_cycle(env, 0.0, 0.1)
    from_above, _ = run_fixed_duty_cycle(env, 0.9, 0.1)

    assert from_below == pytest.approx(from_above, abs=1e-3)
    assert from_below == pytest.approx(predicted, abs=0.03)
    assert env.social_need_min < from_below < env.social_need_max


def test_neither_need_is_pinned_under_the_target_policy():
    """Regression guard on the observed failure: final_solitude_need_min was
    exactly 0.00000 in all 4000 iterations of the 2026-07-26 run."""
    from check_homeostasis_dynamics import approach_and_leave, force_condition

    for condition in ISOLATION_CONDITIONS:
        env = make_env(ts=300)
        force_condition(env, condition)
        env.agent1_pos = [0, 0]

        while True:
            action = approach_and_leave(env)
            _, _, dones, _ = env.step({"agent1": action, "agent2": STAY})
            if dones["__all__"]:
                break

        social = env.social_need_history
        solitude = env.solitude_need_history
        assert min(social) > env.social_need_min, f"social floored at {condition}d"
        assert max(social) < env.social_need_max, f"social ceilinged at {condition}d"
        assert max(solitude) < env.solitude_need_max, f"solitude ceilinged at {condition}d"

        # Solitude starts at 0.0 and can only build from contact, so it sits on
        # the floor until the first bout. That wait is legitimate and long in
        # the 0-day condition, whose social need starts below its set point:
        # the policy is correctly keeping the agent away, and there is nothing
        # for solitude to do until it returns. What must not happen is solitude
        # ending the episode still pinned, which is the failure observed in the
        # 2026-07-26 run.
        assert solitude[-1] > env.solitude_need_min, (
            f"solitude ended on its floor at {condition}d"
        )
        if condition > 0:
            floored = sum(1 for value in solitude if value <= env.solitude_need_min)
            assert floored < 0.5 * len(solitude), (
                f"solitude spent {floored}/{len(solitude)} steps on its floor "
                f"at {condition}d"
            )


def test_needs_stay_within_bounds():
    env = make_env()

    # Drive social need to its ceiling by staying away.
    place_agent_far_from_partner(env)
    env.social_need = env.social_need_max
    for _ in range(50):
        env.update_homeostatic_state()
    assert env.social_need <= env.social_need_max
    assert env.solitude_need >= env.solitude_need_min

    # Drive social need to its floor by staying in contact.
    place_agent_in_contact(env)
    env.social_need = env.social_need_min
    for _ in range(50):
        env.update_homeostatic_state()
    assert env.social_need >= env.social_need_min
    assert env.solitude_need <= env.solitude_need_max


def test_contact_and_gap_timers():
    env = make_env()

    place_agent_in_contact(env)
    for _ in range(5):
        env.update_homeostatic_state()
    assert env.contact_duration == 5
    assert env.gap_duration == 0

    place_agent_far_from_partner(env)
    env.update_homeostatic_state()
    # Leaving closes the bout and starts the gap timer.
    assert env.contact_duration == 0
    assert env.gap_duration == 1
    assert env.contact_bout_lengths == [5]


# --------------------------------------------------------------------- #
# contact detection and movement                                        #
# --------------------------------------------------------------------- #


def test_contact_is_exact_cell_occupancy():
    env = make_env()
    partner_row, partner_col = env.agent2_pos

    env.agent1_pos = [partner_row, partner_col]
    assert env.detect_contact()

    # Adjacent is not contact - the cooperative task defines being at the nose
    # poke the same way.
    env.agent1_pos = [partner_row, partner_col - 1]
    assert not env.detect_contact()


def test_agent_can_reach_the_partner_cell():
    """The cooperative task confines agent1 to the left half of the arena, so
    it could never reach a centred partner. That midline must be gone."""
    env = make_env()
    env.agent2_pos = [4, 4]
    env.partner_pos = [4, 4]
    env.agent1_pos = [0, 0]

    for _ in range(4):
        env.step({"agent1": DOWN, "agent2": STAY})
    for _ in range(4):
        env.step({"agent1": RIGHT, "agent2": STAY})

    assert env.agent1_pos == [4, 4]
    assert env.is_in_contact
    assert "contact" in env.events["agent1"]


def test_agent_reaches_every_cell_of_the_arena():
    env = make_env()
    env.agent1_pos = [0, 0]

    reachable = set()
    for row in range(env.height):
        for col in range(env.width):
            env.agent1_pos = [row, col]
            env._move(env.agent1_pos, STAY)
            reachable.add(tuple(env.agent1_pos))

    assert len(reachable) == env.height * env.width


def test_walls_clamp_movement():
    env = make_env()
    env.agent1_pos = [0, 0]
    env._move(env.agent1_pos, UP)
    env._move(env.agent1_pos, LEFT)
    assert env.agent1_pos == [0, 0]

    env.agent1_pos = [env.height - 1, env.width - 1]
    env._move(env.agent1_pos, DOWN)
    env._move(env.agent1_pos, RIGHT)
    assert env.agent1_pos == [env.height - 1, env.width - 1]


def test_distance_is_manhattan():
    env = make_env()
    env.agent2_pos = [4, 4]
    env.agent1_pos = [1, 2]

    assert env.get_distance_to_partner() == 5.0


# --------------------------------------------------------------------- #
# reward                                                                #
# --------------------------------------------------------------------- #


def test_reward_is_positive_when_regulation_improves():
    env = make_env()
    place_agent_in_contact(env)
    env.social_need = 0.9  # far above the 0.2 set point

    _, rewards, _, _ = env.step({"agent1": STAY, "agent2": STAY})

    assert rewards["agent1"] > 0


def test_reward_is_negative_when_regulation_worsens():
    env = make_env()
    place_agent_far_from_partner(env)
    env.social_need = env.social_set_point  # already regulated, isolation hurts
    env.solitude_need = env.solitude_set_point

    _, rewards, _, _ = env.step({"agent1": STAY, "agent2": STAY})

    assert rewards["agent1"] < 0


def test_satiated_contact_earns_nothing_extra():
    """There must be no unconditional contact bonus, otherwise the agent parks
    on the partner forever and never leaves."""
    env = make_env()
    place_agent_in_contact(env)
    env.social_need = env.social_set_point
    env.solitude_need = env.solitude_set_point

    _, rewards, _, _ = env.step({"agent1": STAY, "agent2": STAY})

    assert rewards["agent1"] <= 0


def test_movement_costs_more_than_staying():
    env = make_env()
    place_agent_far_from_partner(env)
    start_need = 0.5

    env.social_need = start_need
    _, moving, _, _ = env.step({"agent1": RIGHT, "agent2": STAY})

    env.reset()
    place_agent_far_from_partner(env)
    env.social_need = start_need
    _, staying, _, _ = env.step({"agent1": STAY, "agent2": STAY})

    assert moving["agent1"] < staying["agent1"]


def test_partner_reward_is_always_zero():
    env = make_env()
    for _ in range(20):
        _, rewards, _, _ = env.step({"agent1": random.randint(0, 4), "agent2": UP})
        assert rewards["agent2"] == 0.0


# --------------------------------------------------------------------- #
# observation                                                           #
# --------------------------------------------------------------------- #


def test_observation_matches_the_declared_space():
    env = make_env()
    obs = env.reset()

    for agent_id in ("agent1", "agent2"):
        assert env.observation_space.contains(
            obs[agent_id]
        ), f"{agent_id} observation does not match the observation space"


def test_observation_stays_valid_through_an_episode():
    env = make_env(ts=60)
    obs = env.reset()
    random.seed(1)

    while True:
        obs, _, dones, _ = env.step(
            {"agent1": random.randint(0, 4), "agent2": random.randint(0, 4)}
        )
        assert env.observation_space.contains(obs["agent1"])
        if dones["__all__"]:
            break


def test_observation_reports_needs_and_contact():
    env = make_env()
    place_agent_in_contact(env)
    env.social_need = 0.75
    env.update_homeostatic_state()

    obs = env._get_obs()["agent1"]

    assert obs["in_contact"] == 1
    assert obs["distance"][0] == 0.0
    assert obs["social_need"][0] == pytest.approx(env.social_need)
    assert obs["social_set_point"][0] == pytest.approx(env.social_set_point)


def test_relative_position_is_signed():
    env = make_env()
    env.agent2_pos = [4, 4]

    env.agent1_pos = [6, 6]
    above = env._get_obs()["agent1"]
    env.agent1_pos = [2, 2]
    below = env._get_obs()["agent1"]

    assert above["rel0"][0] < 0 < below["rel0"][0]
    assert above["rel1"][0] < 0 < below["rel1"][0]


# --------------------------------------------------------------------- #
# episode metrics                                                       #
# --------------------------------------------------------------------- #


def test_latency_defaults_to_episode_length_without_contact():
    env = make_env(ts=20)
    place_agent_far_from_partner(env)

    while True:
        _, _, dones, info = env.step({"agent1": STAY, "agent2": STAY})
        if dones["__all__"]:
            break

    assert env.total_contact_steps == 0
    assert info["agent1"]["latency_to_first_contact"] == 20


def test_metrics_track_a_contact_bout():
    env = make_env(ts=20)
    env.agent2_pos = [4, 4]
    env.partner_pos = [4, 4]
    env.agent1_pos = [4, 3]

    # One step to arrive, then hold contact for the rest of the episode.
    _, _, _, _ = env.step({"agent1": RIGHT, "agent2": STAY})
    assert env.is_in_contact

    while True:
        _, _, dones, info = env.step({"agent1": STAY, "agent2": STAY})
        if dones["__all__"]:
            break

    metrics = info["agent1"]
    assert metrics["latency_to_first_contact"] == 1
    assert metrics["total_contact_duration"] == 20
    # A bout still open at the end of the episode must still be counted.
    assert metrics["contact_bout_count"] == 1
    assert metrics["mean_contact_bout_duration"] == 20


def test_histories_have_one_entry_per_step():
    env = make_env(ts=30)
    steps = 0
    while True:
        _, _, dones, _ = env.step({"agent1": STAY, "agent2": STAY})
        steps += 1
        if dones["__all__"]:
            break

    assert steps == 30
    assert len(env.social_need_history) == 30
    assert len(env.solitude_need_history) == 30
    assert len(env.distance_history) == 30
    assert len(env.contact_history) == 30


def test_info_keys_match_the_callback():
    """SocialCallbacks reads these keys off agent1's last info dict."""
    from Customcallback import SocialCallbacks

    env = make_env(ts=5)
    while True:
        _, _, dones, info = env.step({"agent1": STAY, "agent2": STAY})
        if dones["__all__"]:
            break

    for key in SocialCallbacks.METRICS:
        assert key in info["agent1"], f"missing info key: {key}"


def test_reset_clears_episode_state():
    env = make_env()
    place_agent_in_contact(env)
    for _ in range(10):
        env.step({"agent1": STAY, "agent2": STAY})
    assert env.total_contact_steps > 0

    env.reset()

    assert env.total_contact_steps == 0
    assert env.contact_bout_lengths == []
    assert env.first_contact_step is None
    assert env.timesteps == 0
    assert env.social_need_history == []
