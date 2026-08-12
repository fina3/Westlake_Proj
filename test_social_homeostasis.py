"""Environment tests for the social homeostasis task.

These are deterministic environment tests - no training, no rollouts. Run them
before training: they catch a drifting partner, an inverted need update or a
broken observation space in a second, instead of after hours of PPO.

    conda activate marl && pytest test_social_homeostasis.py -v
"""

import os
import random

import numpy as np
import pytest

from current_config_xy import HOMEOSTASIS_CONFIG
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS,
    SocialHomeostasis_fullobs,
    SocialHomeostasisTwoDynamic_fullobs,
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


# --------------------------------------------------------------------- #
# fixed points                                                          #
# --------------------------------------------------------------------- #
#
# Direction and bound tests all pass for a need that has no interior
# equilibrium and is simply running to a wall, so they cannot establish that
# regulation is possible at all. Convergence to a predicted level *from both
# sides* can. With the solitude need gone this is the single property the whole
# environment rests on: it is what pins the duty cycle.


def run_fixed_duty_cycle(env, social_start, contact=1, isolated=7, cycles=2000):
    """Drive a deterministic duty cycle f = contact / (contact + isolated).

    Returns the need after the final isolated block, i.e. always sampled at the
    same phase of the cycle so two runs are directly comparable.
    """
    env.social_need = float(social_start)
    for _ in range(cycles):
        for _ in range(contact):
            place_agent_in_contact(env)
            env.update_homeostatic_state()
        for _ in range(isolated):
            place_agent_far_from_partner(env)
            env.update_homeostatic_state()
    return env.social_need


def test_social_converges_to_predicted_equilibrium_under_fixed_duty_cycle():
    env = make_env()
    f = 1.0 / 8.0
    predicted = 1 - (f * env.social_satiation_rate) / (
        (1 - f) * env.social_build_rate_reunion
    )

    from_below = run_fixed_duty_cycle(env, 0.0)
    from_above = run_fixed_duty_cycle(env, 0.9)

    assert from_below == pytest.approx(from_above, abs=1e-3)
    assert from_below == pytest.approx(predicted, abs=0.03)
    assert env.social_need_min < from_below < env.social_need_max


def test_set_point_implies_the_shipped_contact_fraction():
    """Read the fixed point the other way: holding the need at its set point
    demands one particular contact fraction, and with the solitude need removed
    the social rates are the only thing that sets it.

    N* = 1 - f*satiation/((1-f)*build) = set_point  =>  f = 0.138 as shipped.
    Asserting it here keeps a rate change from silently moving the duty cycle
    that every hazard panel is read against.
    """
    env = make_env()
    headroom = env.social_build_rate_reunion * (
        env.social_need_max - env.social_set_point
    )
    f_implied = headroom / (env.social_satiation_rate + headroom)

    assert f_implied == pytest.approx(0.138, abs=0.001)

    # 7/51 = 0.1373, the closest small-integer duty cycle to f_implied. Sampled
    # at the end of the isolated block, so this sits at the top of the swing.
    settled = run_fixed_duty_cycle(env, 0.0, contact=7, isolated=44, cycles=500)
    assert settled == pytest.approx(env.social_set_point, abs=0.05)


def test_social_need_is_not_pinned_under_the_target_policy():
    """A need parked on a bound carries no gradient, whatever the rates say.

    The fixed-point tests above use a stipulated duty cycle; this one uses the
    target policy, so it catches the case where regulation is possible in
    principle but the behaviour never visits the regulated regime.
    """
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
        assert min(social) > env.social_need_min, f"social floored at {condition}d"
        assert max(social) < env.social_need_max, f"social ceilinged at {condition}d"


def test_needs_stay_within_bounds():
    env = make_env()

    # Drive social need to its ceiling by staying away.
    place_agent_far_from_partner(env)
    env.social_need = env.social_need_max
    for _ in range(50):
        env.update_homeostatic_state()
    assert env.social_need <= env.social_need_max

    # Drive social need to its floor by staying in contact.
    place_agent_in_contact(env)
    env.social_need = env.social_need_min
    for _ in range(50):
        env.update_homeostatic_state()
    assert env.social_need >= env.social_need_min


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

    _, rewards, _, _ = env.step({"agent1": STAY, "agent2": STAY})

    assert rewards["agent1"] < 0


def test_satiated_contact_earns_nothing_extra():
    """There must be no unconditional contact bonus, otherwise the agent parks
    on the partner forever and never leaves."""
    env = make_env()
    place_agent_in_contact(env)
    env.social_need = env.social_set_point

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


# --------------------------------------------------------------------- #
# the build rate is split: isolation is protocol, reunion is the variable #
# --------------------------------------------------------------------- #
#
# make_env() passes only height/width/ts, so the env falls back to its own
# constructor defaults (build 0.001, baseline 0.10) rather than the shipped
# HOMEOSTASIS_CONFIG (0.002, 0.20). The N0 ladder below is a property of the
# shipped rates, so these tests have to say so explicitly.

REUNION_ARMS = (0.001, 0.002, 0.004)

# 1 - (1 - N0)(1 - k)^(200 d) at baseline 0.20, isolation build 0.002.
SHIPPED_INITIAL_NEED = {0: 0.200, 1: 0.464, 3: 0.759, 5: 0.892}


def shipped_env(**overrides):
    config = dict(HOMEOSTASIS_CONFIG)
    config.update(overrides)
    return make_env(**config)


def test_initial_need_ladder_is_identical_across_reunion_arms():
    """The whole point of the split. Sweeping k_b must not move where any
    condition starts, or the arms are running different protocols and a change
    in h_g cannot be attributed to the build rate."""
    for k_b in REUNION_ARMS:
        env = shipped_env(social_build_rate_reunion=k_b)
        for days, expected in SHIPPED_INITIAL_NEED.items():
            assert env.get_initial_need(days) == pytest.approx(expected, abs=1e-3), (
                f"k_b={k_b} moved the {days}d starting need"
            )


def test_gap_update_scales_with_the_reunion_rate():
    """One step apart raises need by k_b * headroom, and only the reunion rate
    enters."""
    for k_b in REUNION_ARMS:
        env = shipped_env(social_build_rate_reunion=k_b)
        place_agent_far_from_partner(env)
        before = env.social_need
        env.update_homeostatic_state()
        expected = before + k_b * (env.social_need_max - before)
        assert env.social_need == pytest.approx(expected, abs=1e-9)


def test_contact_update_still_uses_the_satiation_rate():
    """The split must not leak into the contact branch: in contact the need
    falls by k_s flat, whatever k_b is."""
    for k_b in REUNION_ARMS:
        env = shipped_env(social_build_rate_reunion=k_b)
        place_agent_in_contact(env)
        before = env.social_need
        env.update_homeostatic_state()
        assert env.social_need == pytest.approx(
            before - env.social_satiation_rate, abs=1e-9
        )


def test_isolation_rate_is_not_reachable_from_the_reunion_sweep():
    env = shipped_env(social_build_rate_reunion=0.004)
    assert env.social_build_rate_isolation == pytest.approx(0.002)
    assert env.social_build_rate_reunion == pytest.approx(0.004)


def test_fused_rate_is_ambiguous_once_the_arms_differ():
    """A stale caller must fail loudly rather than silently pick one rate."""
    env = shipped_env(social_build_rate_reunion=0.004)
    with pytest.raises(AttributeError, match="ambiguous"):
        env.social_build_rate

    same = shipped_env()
    assert same.social_build_rate == pytest.approx(0.002)


def test_legacy_config_maps_to_both_rates():
    """A pre-split env_config names only social_build_rate. It must reproduce
    pre-split behaviour exactly, not fall back to a default."""
    env = make_env(social_build_rate=0.002, baseline_social_need=0.20,
                   social_satiation_rate=0.01)
    assert env.social_build_rate_isolation == pytest.approx(0.002)
    assert env.social_build_rate_reunion == pytest.approx(0.002)
    for days, expected in SHIPPED_INITIAL_NEED.items():
        assert env.get_initial_need(days) == pytest.approx(expected, abs=1e-3)


def test_pre_split_checkpoint_resolves_both_rates():
    """Every checkpoint before kb_var - including both k_s arms and the k_s =
    0.01 control - carries only the fused key. Resolving it to both halves is
    what stops those policies being evaluated through the diverged env."""
    ckpt = ("results/seeds_baseline_setpoint/seed_101/"
            "PPO_2026-08-05_17-31-17")
    if not os.path.isdir(ckpt):
        pytest.skip("control checkpoint not on this machine (results/ is gitignored)")

    from analyze_social_policy import trained_env_config

    resolved = trained_env_config(ckpt)
    assert resolved["social_build_rate_isolation"] == pytest.approx(0.002)
    assert resolved["social_build_rate_reunion"] == pytest.approx(0.002)
    assert resolved["social_satiation_rate"] == pytest.approx(0.01)
    assert resolved["baseline_social_need"] == pytest.approx(0.20)


def test_control_arm_reproduces_the_shipped_duty_cycle():
    """k_b,reunion = 0.002 is the pre-split control: the fixed point and the
    0.138 contact fraction must be untouched by the split."""
    env = shipped_env()
    headroom = env.social_build_rate_reunion * (
        env.social_need_max - env.social_set_point
    )
    f_implied = headroom / (env.social_satiation_rate + headroom)
    assert f_implied == pytest.approx(0.138, abs=0.001)


# --------------------------------------------------------------------- #
# isolation schedule and the explicit PPO block                         #
# --------------------------------------------------------------------- #


def test_isolation_schedule_defaults_to_random():
    """The shipped behaviour has to survive: every run in results/ used it."""
    env = make_env()
    assert env.isolation_schedule == "random"
    assert HOMEOSTASIS_CONFIG["isolation_schedule"] == "random"


def test_isolation_schedule_rejects_unknown_values():
    with pytest.raises(ValueError, match="isolation_schedule"):
        make_env(isolation_schedule="stratified")


def test_cycle_schedule_walks_the_conditions_in_order():
    """One pass of the cycle is exactly ISOLATION_CONDITIONS, in order."""
    env = make_env(isolation_schedule="cycle")
    # make_env already called reset() once, which consumed the first slot.
    seen = [env.isolation_duration]
    for _ in range(len(ISOLATION_CONDITIONS) - 1):
        env.reset()
        seen.append(env.isolation_duration)
    assert tuple(seen) == ISOLATION_CONDITIONS


def test_cycle_schedule_balances_a_training_batch():
    """The point of the cycle: a 13-episode batch cannot miss a condition.

    random.choice can and does leave one out - that is the variance the
    schedule removes, at no compute cost and with the same marginal
    distribution over many batches.
    """
    env = make_env(isolation_schedule="cycle")
    counts = {c: 0 for c in ISOLATION_CONDITIONS}
    counts[env.isolation_duration] += 1
    for _ in range(51):  # 52 episodes total = 13 full cycles
        env.reset()
        counts[env.isolation_duration] += 1
    assert set(counts.values()) == {13}


def test_cycle_schedule_does_not_change_the_need_ladder():
    """Scheduling picks which condition runs, never what a condition means."""
    rand_env = make_env(**HOMEOSTASIS_CONFIG)
    cycle_cfg = dict(HOMEOSTASIS_CONFIG, isolation_schedule="cycle")
    cycle_env = make_env(**cycle_cfg)
    for days in ISOLATION_CONDITIONS:
        assert cycle_env.get_initial_need(days) == pytest.approx(
            rand_env.get_initial_need(days)
        )


def test_ppo_config_matches_the_inherited_rllib_defaults():
    """PPO_CONFIG is documentation, not a change. If one of these drifts from
    the RLlib 2.2.0 default, every run in results/ stops being comparable to
    every run after it - which is a decision, not an accident."""
    from current_config_xy import PPO_CONFIG

    assert PPO_CONFIG["train_batch_size"] == 4000
    assert PPO_CONFIG["sgd_minibatch_size"] == 128
    assert PPO_CONFIG["num_sgd_iter"] == 30
    assert PPO_CONFIG["lr"] == pytest.approx(5e-5)
    assert PPO_CONFIG["gamma"] == pytest.approx(0.99)
    assert PPO_CONFIG["lambda"] == pytest.approx(1.0)
    assert PPO_CONFIG["clip_param"] == pytest.approx(0.3)
    assert PPO_CONFIG["vf_clip_param"] == pytest.approx(10.0)
    assert PPO_CONFIG["vf_loss_coeff"] == pytest.approx(1.0)
    assert PPO_CONFIG["entropy_coeff"] == pytest.approx(0.0)
    assert PPO_CONFIG["kl_coeff"] == pytest.approx(0.2)
    assert PPO_CONFIG["kl_target"] == pytest.approx(0.01)
    assert PPO_CONFIG["grad_clip"] is None


def test_ppo_overrides_reach_the_trial_config():
    """--gae_lambda has to land on the RLlib key "lambda", which cannot be an
    argparse dest. That rename is the one place this can silently no-op."""
    from types import SimpleNamespace

    from current_config_xy import get_config

    args = SimpleNamespace(
        condition="SocialHomeostasis_fullobs",
        coop_window=2,
        randomize_loc=True,
        randomize_miss=False,
        l2_curr=0.01,
        l2_inp=0,
        num_gpus=0,
        seed=101,
        social_satiation_rate=None,
        social_build_rate_reunion=None,
        isolation_schedule="cycle",
        gae_lambda=0.95,
        entropy_coeff=0.005,
        num_sgd_iter=15,
        train_batch_size=None,
        grad_clip=None,
    )
    config, env_config = get_config(args)

    assert config["lambda"] == pytest.approx(0.95)
    assert config["entropy_coeff"] == pytest.approx(0.005)
    assert config["num_sgd_iter"] == 15
    # Untouched flags fall through to the inherited defaults.
    assert config["train_batch_size"] == 4000
    assert config["grad_clip"] is None
    assert env_config["isolation_schedule"] == "cycle"


def test_omitting_every_flag_reproduces_the_inherited_config():
    """A bare run must be byte-identical to what the corpus was trained under."""
    from types import SimpleNamespace

    from current_config_xy import PPO_CONFIG, get_config

    args = SimpleNamespace(
        condition="SocialHomeostasis_fullobs",
        coop_window=2,
        randomize_loc=True,
        randomize_miss=False,
        l2_curr=0.01,
        l2_inp=0,
        num_gpus=0,
        seed=101,
        social_satiation_rate=None,
        social_build_rate_reunion=None,
        isolation_schedule=None,
        gae_lambda=None,
        entropy_coeff=None,
        num_sgd_iter=None,
        train_batch_size=None,
        grad_clip=None,
    )
    config, env_config = get_config(args)

    for key, value in PPO_CONFIG.items():
        assert config[key] == value, f"{key} drifted from the inherited default"
    assert env_config["isolation_schedule"] == "random"
    assert env_config["social_satiation_decay_scale"] is None


# --------------------------------------------------------------------- #
# diminishing satiation during prolonged contact (slide 57)             #
# --------------------------------------------------------------------- #

DECAY_ARMS = (25.0, 50.0, 100.0)


def bout_budget(k_s, K):
    """Need removable by one unbroken bout: sum of k_s exp(-l/K) over l >= 0."""
    return k_s / (1.0 - np.exp(-1.0 / K))


def test_satiation_decay_is_off_by_default():
    """Every checkpoint in results/ was trained flat. The default has to stay
    None or the whole corpus silently stops being comparable."""
    env = make_env()
    assert env.social_satiation_decay_scale is None
    assert HOMEOSTASIS_CONFIG["social_satiation_decay_scale"] is None
    assert env.effective_satiation_rate() == pytest.approx(env.social_satiation_rate)


def test_decay_scale_rejects_non_positive_values():
    """K is a time constant in steps. Zero divides, negative inverts the sign of
    the decay and makes satiation grow without bound."""
    for bad in (0, -25):
        with pytest.raises(ValueError, match="social_satiation_decay_scale"):
            make_env(social_satiation_decay_scale=bad)


def test_first_contact_step_satiates_at_the_full_rate():
    """l_t is time *already* spent in contact, so the bout opens undecayed. If
    the increment happened first, every arm would lose its first step's worth of
    satiation and the arms would differ in initial slope for no reason."""
    for K in DECAY_ARMS:
        env = shipped_env(social_satiation_decay_scale=K)
        place_agent_in_contact(env)
        before = env.social_need
        env.update_homeostatic_state()
        assert env.social_need == pytest.approx(
            before - env.social_satiation_rate, abs=1e-12
        )


def test_effective_rate_decays_with_time_in_contact():
    for K in DECAY_ARMS:
        env = shipped_env(social_satiation_decay_scale=K)
        place_agent_in_contact(env)
        for step in range(40):
            expected = env.social_satiation_rate * np.exp(-step / K)
            assert env.effective_satiation_rate() == pytest.approx(expected, abs=1e-12)
            env.update_homeostatic_state()


def test_leaving_resets_the_satiation_clock():
    """The reset is the mechanism under test: if a gap did not restore the full
    rate there would be nothing to gain by withdrawing, and the sweep would be
    measuring a plain satiation slowdown instead."""
    K = 25.0
    env = shipped_env(social_satiation_decay_scale=K)
    place_agent_in_contact(env)
    for _ in range(20):
        env.update_homeostatic_state()
    assert env.effective_satiation_rate() == pytest.approx(
        env.social_satiation_rate * np.exp(-20 / K), abs=1e-12
    )

    place_agent_far_from_partner(env)
    env.update_homeostatic_state()
    assert env.contact_duration == 0

    place_agent_in_contact(env)
    assert env.effective_satiation_rate() == pytest.approx(
        env.social_satiation_rate, abs=1e-12
    )


def maximal_bout(K, days=5, **overrides):
    """Social need left after a whole episode of unbroken contact."""
    env = shipped_env(social_satiation_decay_scale=K, **overrides)
    env.social_need = env.get_initial_need(days)
    start = env.social_need
    place_agent_in_contact(env)
    for _ in range(300):
        env.update_homeostatic_state()
    return env, start, start - env.social_need


def test_one_bout_removes_the_geometric_sum_and_no_more():
    for K in DECAY_ARMS:
        env, start, removed = maximal_bout(K)
        horizon = env.social_satiation_rate * (
            (1.0 - np.exp(-300.0 / K)) / (1.0 - np.exp(-1.0 / K))
        )
        # Clipped at the floor, so an arm whose budget exceeds the starting
        # need removes the need rather than the budget.
        expected = min(horizon, start - env.social_need_min)
        assert removed == pytest.approx(expected, abs=1e-3)
        assert removed <= bout_budget(env.social_satiation_rate, K) + 1e-9


def test_the_ladder_brackets_the_single_bout_threshold():
    """Why 25 / 50 / 100 and not three arbitrary numbers: against the 0.692 the
    5d condition has to shed, the two short scales make one bout provably
    insufficient and the long one leaves it just enough. If every arm could
    still regulate in one bout the sweep would have nothing to detect."""
    for K in (25.0, 50.0):
        env, _, _ = maximal_bout(K)
        assert env.social_need > env.social_set_point, (
            f"K={K:g} must leave the 5d condition unregulated after one bout"
        )

    env, _, _ = maximal_bout(100.0)
    assert env.social_need < env.social_set_point


def test_flat_control_regulates_in_a_single_bout():
    """The contrast the sweep is read against: undecayed, one bout is enough."""
    env = shipped_env()
    env.social_need = env.get_initial_need(5)
    place_agent_in_contact(env)
    for _ in range(300):
        env.update_homeostatic_state()
    assert env.social_need == pytest.approx(env.social_need_min)


def test_decay_does_not_move_the_initial_need_ladder():
    """Same requirement as the k_b split: prior isolation is protocol. Satiation
    plays no part in simulate_isolation, so every arm must open identically."""
    for K in DECAY_ARMS:
        env = shipped_env(social_satiation_decay_scale=K)
        for days, expected in SHIPPED_INITIAL_NEED.items():
            assert env.get_initial_need(days) == pytest.approx(expected, abs=1e-3)


def test_decay_does_not_touch_the_gap_branch():
    """Need rebuilds at k_b while apart, decayed arm or not."""
    for K in DECAY_ARMS:
        env = shipped_env(social_satiation_decay_scale=K)
        place_agent_far_from_partner(env)
        before = env.social_need
        env.update_homeostatic_state()
        expected = before + env.social_build_rate_reunion * (
            env.social_need_max - before
        )
        assert env.social_need == pytest.approx(expected, abs=1e-9)


def test_decay_scale_reaches_env_config_from_the_command_line():
    """The sweep passes K on the command line so params.json records it and the
    rollout scripts restore it. A flag that stopped at argparse would render
    every arm through the control's dynamics."""
    from types import SimpleNamespace

    from current_config_xy import get_config

    args = SimpleNamespace(
        condition="SocialHomeostasis_fullobs",
        coop_window=2,
        randomize_loc=True,
        randomize_miss=False,
        l2_curr=0.01,
        l2_inp=0,
        num_gpus=0,
        seed=101,
        social_satiation_rate=None,
        social_build_rate_reunion=None,
        social_satiation_decay_scale=25.0,
        isolation_schedule=None,
        gae_lambda=None,
        entropy_coeff=None,
        num_sgd_iter=None,
        train_batch_size=None,
        grad_clip=None,
    )
    _, env_config = get_config(args)
    assert env_config["social_satiation_decay_scale"] == pytest.approx(25.0)


# --------------------------------------------------------------------- #
# TwoDynamic: both agents move, both regulate                           #
# --------------------------------------------------------------------- #
#
# The static-partner tests above are the control for all of these: anything
# that holds there must keep holding, because the sweeps are only comparable
# across the two conditions if the rates mean the same thing in both.


def make_two_env(**overrides):
    config = {"height": 8, "width": 8, "ts": 200}
    config.update(overrides)
    env = SocialHomeostasisTwoDynamic_fullobs(config=config)
    env.reset()
    return env


def separate_the_agents(env):
    """Put the two agents in opposite corners, out of contact and unable to
    reach each other in one step."""
    env.agent1_pos = [0, 0]
    env.agent2_pos = [env.height - 1, env.width - 1]
    env.is_in_contact = False
    env._swapped_this_step = False


def test_two_dynamic_partner_actually_moves():
    """The whole point of the condition: agent2's action is executed."""
    env = make_two_env()
    separate_the_agents(env)

    env.step({"agent1": STAY, "agent2": UP})

    assert env.agent2_pos == [env.height - 2, env.width - 1]
    assert env.agent1_pos == [0, 0]


def test_two_dynamic_partner_obeys_the_walls():
    env = make_two_env()
    env.agent1_pos = [4, 4]
    env.agent2_pos = [0, 0]

    env.step({"agent1": STAY, "agent2": UP})
    assert env.agent2_pos == [0, 0]
    env.step({"agent1": STAY, "agent2": LEFT})
    assert env.agent2_pos == [0, 0]


def test_two_dynamic_moves_resolve_simultaneously():
    """Neither agent may condition its move on where the other just went.

    Both step right from the same row, one cell apart. Resolved sequentially
    against a shared board, agent1 would be walking into a cell agent2 had
    already vacated (or not yet vacated, depending on order); resolved
    simultaneously they simply both shift right and the gap is preserved.
    """
    env = make_two_env()
    env.agent1_pos = [3, 2]
    env.agent2_pos = [3, 3]

    env.step({"agent1": RIGHT, "agent2": RIGHT})

    assert env.agent1_pos == [3, 3]
    assert env.agent2_pos == [3, 4]
    # They never shared a cell, and they did not swap.
    assert env.is_in_contact is False


def test_two_dynamic_co_occupancy_is_contact():
    env = make_two_env()
    env.agent1_pos = [3, 2]
    env.agent2_pos = [3, 4]

    env.step({"agent1": RIGHT, "agent2": LEFT})

    assert env.agent1_pos == env.agent2_pos == [3, 3]
    assert env.is_in_contact is True


def test_two_dynamic_swap_counts_as_contact():
    """Adjacent agents stepping into each other's cells meet: they cannot pass
    through one another in an arena. Without this a symmetric pair sharing one
    network can oscillate forever and never register a bout."""
    env = make_two_env()
    env.agent1_pos = [3, 3]
    env.agent2_pos = [3, 4]

    env.step({"agent1": RIGHT, "agent2": LEFT})

    assert env.agent1_pos == [3, 4]
    assert env.agent2_pos == [3, 3]
    assert env.is_in_contact is True
    assert "contact" in env.events["agent1"]
    assert "contact" in env.events["agent2"]


def test_two_dynamic_swap_rule_can_be_switched_off():
    env = make_two_env(contact_on_swap=False)
    env.agent1_pos = [3, 3]
    env.agent2_pos = [3, 4]

    env.step({"agent1": RIGHT, "agent2": LEFT})

    assert env.is_in_contact is False


def test_two_dynamic_passing_agents_are_not_a_swap():
    """Only an exchange of cells counts. Two agents moving the same direction
    two cells apart have not met."""
    env = make_two_env()
    env.agent1_pos = [3, 1]
    env.agent2_pos = [3, 4]

    env.step({"agent1": RIGHT, "agent2": LEFT})

    assert env.agent1_pos == [3, 2]
    assert env.agent2_pos == [3, 3]
    assert env.is_in_contact is False


def test_two_dynamic_contact_satiates_both_agents():
    env = make_two_env()
    env.agent1_pos = [3, 3]
    env.agent2_pos = [3, 3]
    env.social_need = 0.8
    env.social_need_2 = 0.8

    env.step({"agent1": STAY, "agent2": STAY})

    assert env.social_need == pytest.approx(0.8 - env.social_satiation_rate)
    assert env.social_need_2 == pytest.approx(0.8 - env.social_satiation_rate)


def test_two_dynamic_separation_rebuilds_both_needs():
    env = make_two_env()
    separate_the_agents(env)
    env.social_need = 0.4
    env.social_need_2 = 0.4

    env.step({"agent1": STAY, "agent2": STAY})

    expected = 0.4 + env.social_build_rate_reunion * (env.social_need_max - 0.4)
    assert env.social_need == pytest.approx(expected)
    assert env.social_need_2 == pytest.approx(expected)


def test_two_dynamic_needs_stay_equal_through_an_episode():
    """The documented invariant: one isolation duration for the dyad, equal
    rates and a necessarily shared contact history mean N1(t) = N2(t) at every
    step. If this ever fails, the class docstring is wrong about what the
    condition does and every hazard reading has to be re-examined."""
    env = make_two_env()
    random.seed(11)

    for _ in range(env.timestep_limit):
        env.step(
            {
                "agent1": random.randint(0, 4),
                "agent2": random.randint(0, 4),
            }
        )
        assert env.social_need == pytest.approx(env.social_need_2)


def test_two_dynamic_decaying_satiation_applies_to_both():
    """Under the slide-57 decay the rate falls with time already in the bout.
    Both agents must be on the same clock, or one of them keeps regulating
    after the other has hit the cap the experiment is about."""
    env = make_two_env(social_satiation_decay_scale=25.0)
    env.agent1_pos = [3, 3]
    env.agent2_pos = [3, 3]
    env.social_need = 0.9
    env.social_need_2 = 0.9

    for _ in range(10):
        before = env.social_need
        before_2 = env.social_need_2
        env.step({"agent1": STAY, "agent2": STAY})
        assert (before - env.social_need) == pytest.approx(before_2 - env.social_need_2)

    # And the rate really did decay, i.e. this is not passing trivially.
    assert env.social_need > 0.9 - 10 * env.social_satiation_rate


def test_two_dynamic_partner_earns_reward():
    """The static partner's reward is identically zero; here it regulates, so
    closing a gap while deprived has to pay it."""
    env = make_two_env()
    env.agent1_pos = [3, 3]
    env.agent2_pos = [3, 5]
    env.social_need = 0.8
    env.social_need_2 = 0.8

    _, rewards, _, _ = env.step({"agent1": STAY, "agent2": LEFT})

    assert rewards["agent2"] < 0  # moved, no contact yet: pays the movement cost

    env.agent1_pos = [3, 3]
    env.agent2_pos = [3, 3]
    _, rewards, _, _ = env.step({"agent1": STAY, "agent2": STAY})
    assert rewards["agent2"] > 0
    assert rewards["agent1"] == pytest.approx(rewards["agent2"])


def test_two_dynamic_both_observations_are_real_and_valid():
    """The static partner was handed a constant zero vector. A moving agent
    that cannot see the arena cannot cross it."""
    env = make_two_env()
    obs = env._get_obs()

    assert env.observation_space.contains(obs["agent1"])
    assert env.observation_space.contains(obs["agent2"])
    # Not the zero vector: agent2 sees itself and its partner.
    assert obs["agent2"]["self0"] == env.agent2_pos[0]
    assert obs["agent2"]["self1"] == env.agent2_pos[1]
    assert obs["agent2"]["otheragent0"] == env.agent1_pos[0]
    assert obs["agent2"]["otheragent1"] == env.agent1_pos[1]


def test_two_dynamic_observations_are_mirror_images():
    """Same distance, opposite relative bearing: the shared network sees one
    role, not two."""
    env = make_two_env()
    env.agent1_pos = [1, 2]
    env.agent2_pos = [5, 6]
    obs = env._get_obs()

    assert obs["agent1"]["distance"] == pytest.approx(obs["agent2"]["distance"])
    assert obs["agent1"]["rel0"] == pytest.approx(-obs["agent2"]["rel0"])
    assert obs["agent1"]["rel1"] == pytest.approx(-obs["agent2"]["rel1"])


def test_two_dynamic_observations_stay_valid_through_an_episode():
    env = make_two_env()
    random.seed(3)

    for _ in range(env.timestep_limit):
        obs, _, _, _ = env.step(
            {
                "agent1": random.randint(0, 4),
                "agent2": random.randint(0, 4),
            }
        )
        assert env.observation_space.contains(obs["agent1"])
        assert env.observation_space.contains(obs["agent2"])


def test_two_dynamic_reset_separates_the_agents():
    for _ in range(50):
        env = make_two_env()
        assert env.agent1_pos != env.agent2_pos


def test_two_dynamic_partner_is_not_pinned_to_the_centre():
    """The parent places the partner at the arena centre every reset and
    re-asserts it every step. Inheriting that would make agent2 immobile in the
    one condition where it must not be."""
    env = make_two_env()
    centre = [env.height // 2, env.width // 2]

    seen = set()
    for _ in range(50):
        env.reset()
        seen.add(tuple(env.agent2_pos))
    assert len(seen) > 1

    # And it survives a step, which is where the parent re-pinned it.
    env.agent1_pos = [0, 0]
    env.agent2_pos = [7, 7]
    env.step({"agent1": STAY, "agent2": UP})
    assert env.agent2_pos == [6, 7]
    assert env.agent2_pos != centre


def test_two_dynamic_info_keeps_the_callback_contract():
    """SocialCallbacks reads agent1's info by key, and every panel script reads
    the same names. Adding a second regulator must not rename anything."""
    static_env = make_env()
    two_env = make_two_env()

    static_env.step({"agent1": STAY, "agent2": STAY})
    _, _, _, info = two_env.step({"agent1": STAY, "agent2": STAY})

    assert set(info["agent1"]) == set(static_env.build_info()["agent1"])
    # agent2 now reports too, against its own final need.
    assert info["agent2"]["final_social_need"] == pytest.approx(two_env.social_need_2)


def test_two_dynamic_episode_ends_on_the_timestep_limit():
    env = make_two_env(ts=20)
    for step in range(20):
        _, _, dones, _ = env.step({"agent1": STAY, "agent2": STAY})
        assert dones["__all__"] is (step == 19)


def test_static_partner_condition_is_unchanged_by_the_swap_rule():
    """Regression guard for the corpus: the static environment must not have
    acquired swap contact, a moving partner, or a rewarded agent2."""
    env = make_env()
    original = list(env.agent2_pos)

    random.seed(7)
    total_r2 = 0.0
    for _ in range(200):
        _, rewards, _, _ = env.step(
            {"agent1": random.randint(0, 4), "agent2": random.randint(0, 4)}
        )
        total_r2 += rewards["agent2"]

    assert env.agent2_pos == original
    assert total_r2 == 0.0
    assert not hasattr(env, "social_need_2")


def test_two_dynamic_config_shares_one_policy():
    """Both agents on policy1, and only policy1 trained. If the mapping ever
    reverts to policy<id> the two halves of the dyad drift apart and the
    'symmetric' reading of the results is wrong."""
    from types import SimpleNamespace

    from current_config_xy import SOCIAL_EPISODE_LENGTH, get_config

    args = SimpleNamespace(
        condition="SocialHomeostasisTwoDynamic_fullobs",
        coop_window=2,
        randomize_loc=True,
        randomize_miss=False,
        l2_curr=0.01,
        l2_inp=0,
        num_gpus=0,
        seed=101,
        social_satiation_rate=None,
        social_build_rate_reunion=0.004,
        social_satiation_decay_scale=None,
        isolation_schedule=None,
        gae_lambda=None,
        entropy_coeff=None,
        num_sgd_iter=None,
        train_batch_size=None,
        grad_clip=None,
    )
    config, env_config = get_config(args)

    mapping = config["multiagent"]["policy_mapping_fn"]
    assert mapping("agent1") == "policy1"
    assert mapping("agent2") == "policy1"
    assert config["multiagent"]["policies_to_train"] == ["policy1"]

    # It is a social condition in every other respect, so the sweeps transfer.
    assert config["env"] is SocialHomeostasisTwoDynamic_fullobs
    assert config["exploration_config"] == {"type": "StochasticSampling"}
    assert env_config["ts"] == SOCIAL_EPISODE_LENGTH
    assert env_config["social_set_point"] == pytest.approx(
        HOMEOSTASIS_CONFIG["social_set_point"]
    )
    # The swept flag still reaches the env in this condition.
    assert env_config["social_build_rate_reunion"] == pytest.approx(0.004)


# --------------------------------------------------------------------- #
# the graded near field (2026-07-08 JC deck)                            #
# --------------------------------------------------------------------- #
#
# The deck sorts inter-agent distance into contact / near / alone and satiates
# each at -0.12 / -0.04 / -0.03 instead of treating contact as binary. Here it
# is an opt-in arm, and the tests that matter most are the ones showing it
# leaves the bout bookkeeping - and therefore every hazard panel - alone.


def place_agent_at_distance(env, distance):
    """Put agent1 exactly `distance` cells (Manhattan) from the partner.

    Tries all four directions: the partner sits at the arena centre, so a
    distance of 4 in an 8-wide grid only fits going up or left.
    """
    row, col = env.agent2_pos
    for candidate in (
        [row, col - distance],
        [row, col + distance],
        [row - distance, col],
        [row + distance, col],
    ):
        if 0 <= candidate[0] < env.height and 0 <= candidate[1] < env.width:
            env.agent1_pos = candidate
            assert env.get_distance_to_partner() == distance
            return
    raise AssertionError(f"arena too small for distance {distance}")


def test_near_field_is_off_by_default():
    """The corpus was trained without it, so it must stay absent unless asked
    for - including in TwoDynamic."""
    assert HOMEOSTASIS_CONFIG["social_near_field_radius"] is None
    assert make_env().social_near_field_radius is None
    assert make_two_env().social_near_field_radius is None

    env = make_env()
    place_agent_at_distance(env, 1)
    env.social_need = 0.5
    env.step({"agent1": STAY, "agent2": STAY})
    # Adjacent but not in contact: need rebuilds, exactly as before.
    assert env.social_need > 0.5


def test_near_field_satiates_at_the_scaled_rate():
    env = make_env(social_near_field_radius=3)
    place_agent_at_distance(env, 2)
    env.social_need = 0.5

    env.step({"agent1": STAY, "agent2": STAY})

    expected = 0.5 - env.social_satiation_rate * env.social_near_satiation_scale
    assert env.social_need == pytest.approx(expected)


def test_near_field_scale_defaults_to_the_decks_ratio():
    env = make_env(social_near_field_radius=3)
    assert env.social_near_satiation_scale == pytest.approx(0.04 / 0.12)


def test_contact_still_satiates_at_the_full_rate():
    """The near band must not dilute the contact rate it is a fraction of."""
    env = make_env(social_near_field_radius=3)
    place_agent_in_contact(env)
    env.social_need = 0.5

    env.step({"agent1": STAY, "agent2": STAY})

    assert env.social_need == pytest.approx(0.5 - env.social_satiation_rate)


def test_beyond_the_near_field_the_need_still_builds():
    env = make_env(social_near_field_radius=3)
    place_agent_at_distance(env, 4)
    env.social_need = 0.5

    env.step({"agent1": STAY, "agent2": STAY})

    expected = 0.5 + env.social_build_rate_reunion * (env.social_need_max - 0.5)
    assert env.social_need == pytest.approx(expected)


def test_near_field_boundary_is_inclusive():
    for distance, satiates in ((3, True), (4, False)):
        env = make_env(social_near_field_radius=3)
        place_agent_at_distance(env, distance)
        env.social_need = 0.5
        env.step({"agent1": STAY, "agent2": STAY})
        assert (env.social_need < 0.5) is satiates, distance


def test_near_field_does_not_create_contact_bouts():
    """The whole reason this is safe to run as an arm: it changes the need
    update and nothing else. If a near-field step ever counted as contact, the
    initiation and termination hazards would stop meaning what they mean in
    every other run."""
    env = make_env(social_near_field_radius=3)
    place_agent_at_distance(env, 1)

    for _ in range(50):
        env.step({"agent1": STAY, "agent2": STAY})

    assert env.is_in_contact is False
    assert env.total_contact_steps == 0
    assert env.contact_bout_lengths == []
    assert env.contact_duration == 0
    # It is a gap, and the gap clock has been running the whole time.
    assert env.gap_duration == 50
    assert env.latency_to_first_contact() == env.timestep_limit


def test_near_field_does_not_apply_the_decay_scale():
    """contact_duration is zero throughout a near-field stretch, so the band
    pays the undecayed fraction however long the pair loiters there."""
    env = make_env(social_near_field_radius=3, social_satiation_decay_scale=25.0)
    place_agent_at_distance(env, 2)
    env.social_need = 0.9

    steps = []
    for _ in range(10):
        before = env.social_need
        env.step({"agent1": STAY, "agent2": STAY})
        steps.append(before - env.social_need)

    assert steps[0] == pytest.approx(steps[-1])


def test_near_field_reaches_both_agents_in_two_dynamic():
    env = make_two_env(social_near_field_radius=3)
    env.agent1_pos = [3, 1]
    env.agent2_pos = [3, 3]
    env.social_need = 0.5
    env.social_need_2 = 0.5

    env.step({"agent1": STAY, "agent2": STAY})

    expected = 0.5 - env.social_satiation_rate * env.social_near_satiation_scale
    assert env.social_need == pytest.approx(expected)
    assert env.social_need_2 == pytest.approx(expected)


def test_near_field_radius_must_be_at_least_one():
    """0 would silently mean "contact only" while reading as "enabled"."""
    with pytest.raises(ValueError, match="social_near_field_radius"):
        make_env(social_near_field_radius=0)


def test_near_field_flag_reaches_the_env_config():
    from types import SimpleNamespace

    from current_config_xy import get_config

    args = SimpleNamespace(
        condition="SocialHomeostasisTwoDynamic_fullobs",
        coop_window=2,
        randomize_loc=True,
        randomize_miss=False,
        l2_curr=0.01,
        l2_inp=0,
        num_gpus=0,
        seed=101,
        social_satiation_rate=None,
        social_build_rate_reunion=None,
        social_satiation_decay_scale=None,
        social_near_field_radius=3.0,
        social_near_satiation_scale=None,
        isolation_schedule=None,
        gae_lambda=None,
        entropy_coeff=None,
        num_sgd_iter=None,
        train_batch_size=None,
        grad_clip=None,
    )
    _, env_config = get_config(args)

    assert env_config["social_near_field_radius"] == pytest.approx(3.0)
    # Untouched, so the deck's ratio survives from HOMEOSTASIS_CONFIG.
    assert env_config["social_near_satiation_scale"] == pytest.approx(0.04 / 0.12)


# --------------------------------------------------------------------- #
# the satiation clock recovers instead of resetting                     #
# --------------------------------------------------------------------- #
#
# The K sweep measured its own reset: contact_duration returning to zero on any
# gap restored the undecayed rate for two movement costs, so the policies
# flickered on and off the partner cell (71.5% of 5d gaps were exactly one step
# at K=25, against 4.3% flat). R gives the clock its own unwinding time.

RECOVERY_ARMS = (5.0, 25.0)


def test_recovery_is_off_by_default_and_reproduces_the_reset():
    """R = None has to be the K sweep's dynamics exactly, or those runs stop
    being the control this sweep is measured against."""
    env = shipped_env(social_satiation_decay_scale=25.0)
    assert env.social_satiation_recovery_scale is None

    place_agent_in_contact(env)
    for _ in range(20):
        env.update_homeostatic_state()
    assert env.satiation_clock == pytest.approx(20.0)

    place_agent_far_from_partner(env)
    env.update_homeostatic_state()
    assert env.satiation_clock == pytest.approx(0.0)
    assert env.effective_satiation_rate() == pytest.approx(env.social_satiation_rate)


def test_recovery_scale_rejects_non_positive_values():
    for bad in (0, -5):
        with pytest.raises(ValueError, match="social_satiation_recovery_scale"):
            make_env(social_satiation_decay_scale=25.0,
                     social_satiation_recovery_scale=bad)


def test_a_gap_step_unwinds_the_clock_by_one_time_constant():
    for R in RECOVERY_ARMS:
        env = shipped_env(social_satiation_decay_scale=25.0,
                          social_satiation_recovery_scale=R)
        place_agent_in_contact(env)
        for _ in range(20):
            env.update_homeostatic_state()
        clock = env.satiation_clock

        place_agent_far_from_partner(env)
        for gap in range(1, 41):
            env.update_homeostatic_state()
            assert env.satiation_clock == pytest.approx(
                clock * np.exp(-gap / R), abs=1e-9
            )


def test_a_one_step_flicker_no_longer_restores_the_rate():
    """The whole point. Under the reset a single step off the cell brought the
    rate back to k_s; under R it buys back only 1 - exp(-1/R)."""
    K = 25.0
    for R in RECOVERY_ARMS:
        env = shipped_env(social_satiation_decay_scale=K,
                          social_satiation_recovery_scale=R)
        place_agent_in_contact(env)
        for _ in range(25):
            env.update_homeostatic_state()
        decayed = env.effective_satiation_rate()

        place_agent_far_from_partner(env)
        env.update_homeostatic_state()
        place_agent_in_contact(env)
        after_flicker = env.effective_satiation_rate()

        full = env.social_satiation_rate
        # Strictly better than staying, strictly worse than a cold clock: the
        # flicker has to be worth something or the agent can never recover,
        # and worth little or it is the exploit again.
        assert decayed < after_flicker < full
        recovered_fraction = (after_flicker - decayed) / (full - decayed)
        assert recovered_fraction < 0.25, (
            f"R={R:g} still hands back {recovered_fraction:.0%} of the rate "
            "for one step off the cell"
        )


def test_recovering_the_full_rate_takes_time_apart():
    """A cold clock costs roughly the time the bout did, which is the cost the
    k_s*K bout budget assumed all along."""
    K, R = 25.0, 25.0
    env = shipped_env(social_satiation_decay_scale=K,
                      social_satiation_recovery_scale=R)
    place_agent_in_contact(env)
    for _ in range(25):
        env.update_homeostatic_state()

    place_agent_far_from_partner(env)
    steps = 0
    while env.effective_satiation_rate() < 0.95 * env.social_satiation_rate:
        env.update_homeostatic_state()
        steps += 1
        assert steps < 1000
    assert steps > 20, "a short gap should not buy a cold clock at R = 25"


def test_recovery_does_nothing_without_a_decay_scale():
    """R alone must not change the flat environment: every run in results/ that
    predates the decay has to stay reproducible."""
    env = shipped_env(social_satiation_recovery_scale=5.0)
    place_agent_in_contact(env)
    for _ in range(30):
        before = env.social_need
        env.update_homeostatic_state()
        assert before - env.social_need == pytest.approx(
            env.social_satiation_rate, abs=1e-12
        )


def test_recovery_does_not_move_the_initial_need_ladder():
    for R in RECOVERY_ARMS:
        env = shipped_env(social_satiation_decay_scale=25.0,
                          social_satiation_recovery_scale=R)
        for days, expected in SHIPPED_INITIAL_NEED.items():
            assert env.get_initial_need(days) == pytest.approx(expected, abs=1e-3)


def test_two_dynamic_shares_the_recovering_clock():
    """The subclass delegates reset and update to the parent, so the clock has
    to arrive intact - and both agents must satiate at the same rate, since the
    clock is a property of the dyad's contact, not of one agent."""
    config = dict(HOMEOSTASIS_CONFIG)
    config.update(ts=300, height=8, width=8,
                  social_satiation_decay_scale=25.0,
                  social_satiation_recovery_scale=25.0)
    env = SocialHomeostasisTwoDynamic_fullobs(config=config)
    env.reset()
    assert env.satiation_clock == pytest.approx(0.0)

    env.agent1_pos = list(env.agent2_pos)
    before1, before2 = env.social_need, env.social_need_2
    rate = env.effective_satiation_rate()
    env.update_homeostatic_state()

    assert before1 - env.social_need == pytest.approx(rate, abs=1e-12)
    assert before2 - env.social_need_2 == pytest.approx(rate, abs=1e-12)
    assert env.satiation_clock == pytest.approx(1.0)


def test_recovery_scale_reaches_env_config_from_the_command_line():
    from types import SimpleNamespace

    from current_config_xy import get_config

    args = SimpleNamespace(
        condition="SocialHomeostasis_fullobs",
        coop_window=2,
        randomize_loc=True,
        randomize_miss=False,
        l2_curr=0.01,
        l2_inp=0,
        num_gpus=0,
        seed=101,
        social_satiation_rate=None,
        social_build_rate_reunion=None,
        social_satiation_decay_scale=25.0,
        social_satiation_recovery_scale=5.0,
        social_near_field_radius=None,
        social_near_satiation_scale=None,
        isolation_schedule=None,
        gae_lambda=None,
        entropy_coeff=None,
        num_sgd_iter=None,
        train_batch_size=None,
        grad_clip=None,
    )
    _, env_config = get_config(args)
    assert env_config["social_satiation_decay_scale"] == pytest.approx(25.0)
    assert env_config["social_satiation_recovery_scale"] == pytest.approx(5.0)
