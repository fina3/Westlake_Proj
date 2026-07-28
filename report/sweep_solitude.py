"""Rate sweep: which parameters make solitude_need actually orbit its 0.1 set point?

The earlier version of this sweep searched satiation x build x recovery within a
single functional form and concluded the problem was structural. It was right:
with a flat decrement the solitude drift does not depend on N at all, so no rate
pair anywhere in that grid admits an interior fixed point. This version adds the
functional form as a fourth axis, which is where the fix actually lives.

Solitude is coupled to the contact schedule, which social regulation drives, so
we re-run the scripted approach_and_leave policy for every social_satiation_rate
(it changes when the agent leaves) and score the resulting trajectory. No
training.

Scoring is deliberately not just "time near the set point". A trajectory pinned
flat at exactly 0.1 would score a perfect 100% while exerting no reward gradient
at all - the same pathology this sweep exists to detect, merely relocated from
the floor to the set point. So we also report:

  alive     - mean per-step reward contribution of the solitude term, in reward
              units, to be compared against movement_cost. If this is far below
              the movement cost the variable is still invisible to the agent.
  crossings - fraction of contact bouts in which solitude rises *through* the
              set point. This is what "prolonged contact becomes aversive"
              means operationally; band=100% with crossings=0 is a fake pass.
  pinned    - fraction of steps sitting exactly on a clip bound. Direct
              regression guard on the observed final_solitude_need_min = 0.0.

    conda activate marl && PYTHONPATH=$PWD python report/sweep_solitude.py
"""
import itertools
import types

import numpy as np
from current_config_xy import HOMEOSTASIS_CONFIG, SOCIAL_EPISODE_LENGTH
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS, SocialHomeostasis_fullobs,
)
from check_homeostasis_dynamics import approach_and_leave, force_condition, STAY

SP, LO, HI = 0.1, 0.05, 0.15          # set point and in-band window
INIT = 0.0                            # what reset_homeostatic_state actually gives

# The 0-day condition starts with social need BELOW its set point, so the social
# drive correctly keeps the agent away and solitude has almost nothing to build
# from. Demanding it orbit 0.1 there is demanding contact the other need is
# refusing, so it is reported but excluded from the score.
SCORED_CONDITIONS = [c for c in ISOLATION_CONDITIONS if c > 0]

SATIATION = [0.004, 0.006, 0.008, 0.010]
BUILD = [0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010]
# Absolute decrement per step (the old form).
DECAY_CONST = [0.002, 0.004, 0.006]
# Fraction of the remaining need per step (the new form). tau = 1/((1-f)*decay),
# so 0.004 -> ~290 steps and 0.020 -> ~58: below the low end nothing moves
# within a 300 step episode, above the high end it collapses between bouts.
DECAY_PROP = [0.004, 0.006, 0.008, 0.010, 0.015, 0.020]

FORMS = {
    "const": lambda env, need: need - env.solitude_decay_rate,
    "prop": lambda env, need: need - env.solitude_decay_rate * need,
}


def steady_state_contact_fraction(env, satiation):
    """The duty cycle that holds social need at its set point. Sweeping the
    satiation rate is really sweeping this, which is otherwise invisible."""
    headroom = env.social_build_rate * (env.social_need_max - env.social_set_point)
    return headroom / (satiation + headroom)


def episode(env, cond):
    """One scripted episode. Returns the solitude trajectory and contact mask."""
    env.reset()
    force_condition(env, cond)
    env.agent1_pos = [0, 0]
    env.solitude_need = INIT
    while True:
        action = approach_and_leave(env)
        _, _, dones, _ = env.step({"agent1": action, "agent2": STAY})
        if dones["__all__"]:
            break
    return np.array(env.solitude_need_history), np.array(env.contact_history)


def bout_crossings(traj, contact):
    """Fraction of contact bouts during which solitude rises through the set
    point. Bouts that start already above it count, since the drive is present."""
    bouts, start = [], None
    for t, in_contact in enumerate(contact):
        if in_contact and start is None:
            start = t
        elif not in_contact and start is not None:
            bouts.append((start, t))
            start = None
    if start is not None:
        bouts.append((start, len(contact)))
    if not bouts:
        return 0.0
    return float(np.mean([traj[a:b].max() >= SP for a, b in bouts]))


def episode_stats(env, cond):
    traj, contact = episode(env, cond)
    error = (traj - SP) ** 2
    gradient = np.abs(np.diff(error, prepend=error[0]))
    # Solitude starts at 0.0 and can only build from contact, so it necessarily
    # sits on the floor until the first bout however good the rates are. Pinning
    # is only meaningful once the agent has been in contact at all - what we are
    # detecting is a need that cannot leave a bound, not one that has not yet
    # been given the chance.
    first = int(np.argmax(contact)) if contact.any() else len(contact)
    after = traj[first:]
    pinned = (
        float(np.mean((after <= env.solitude_need_min) | (after >= env.solitude_need_max)))
        if len(after)
        else 1.0
    )
    return {
        "band": float(np.mean((traj >= LO) & (traj <= HI))),
        "alive": float(
            gradient.mean() * env.solitude_error_weight * env.homeostatic_reward_scale
        ),
        "crossings": bout_crossings(traj, contact),
        "pinned": pinned,
        "mean": float(traj.mean()),
        "max": float(traj.max()),
        "final": float(traj[-1]),
    }


def score(env, form, sat, build, decay):
    env.recover_solitude_need = types.MethodType(FORMS[form], env)
    env.social_satiation_rate = sat
    env.solitude_build_rate = build
    env.solitude_decay_rate = decay
    per_cond = {c: episode_stats(env, c) for c in ISOLATION_CONDITIONS}
    scored = [per_cond[c] for c in SCORED_CONDITIONS]
    return {
        "band": float(np.mean([s["band"] for s in scored])),
        "alive": float(np.mean([s["alive"] for s in scored])),
        "crossings": float(np.mean([s["crossings"] for s in scored])),
        "pinned": float(np.mean([s["pinned"] for s in scored])),
        "per_cond": per_cond,
    }


def combinations():
    for sat, build, decay in itertools.product(SATIATION, BUILD, DECAY_CONST):
        yield "const", sat, build, decay
    for sat, build, decay in itertools.product(SATIATION, BUILD, DECAY_PROP):
        # N*_sol = f*build/((1-f)*decay); outside this ratio band the fixed
        # point cannot land anywhere near 0.1 for any plausible duty cycle.
        if 0.3 <= build / decay <= 1.2:
            yield "prop", sat, build, decay


if __name__ == "__main__":
    cfg = {"height": 8, "width": 8, "ts": SOCIAL_EPISODE_LENGTH}
    cfg.update(HOMEOSTASIS_CONFIG)
    env = SocialHomeostasis_fullobs(config=cfg)

    print(f"score = mean fraction of episode with solitude in [{LO},{HI}], "
          f"averaged over isolation {SCORED_CONDITIONS} (0d excluded, see docstring)")
    print(f"initial solitude = {INIT} (as reset_homeostatic_state gives it), "
          f"episode = {SOCIAL_EPISODE_LENGTH} steps")
    print(f"movement cost = {env.movement_cost} - 'alive' must be comparable to "
          f"this or the term is invisible to the agent")
    print("\nsatiation -> steady-state contact fraction the social drive demands:")
    for sat in SATIATION:
        f = steady_state_contact_fraction(env, sat)
        print(f"    sat={sat:.3f} -> f_ss={f:.3f}   (N*_sol = {f/(1-f):.3f} * build/decay)")

    baseline = score(env, "const", HOMEOSTASIS_CONFIG["social_satiation_rate"],
                     0.002, 0.002)
    print(f"\nPRE-FIX baseline (const, sat=0.010, build=0.002, decay=0.002): "
          f"band={baseline['band']*100:.0f}%  alive={baseline['alive']:.5f}  "
          f"crossings={baseline['crossings']*100:.0f}%  "
          f"pinned={baseline['pinned']*100:.0f}%")

    results = []
    for form, sat, build, decay in combinations():
        r = score(env, form, sat, build, decay)
        r.update(form=form, sat=sat, build=build, decay=decay)
        results.append(r)

    n_const = sum(1 for r in results if r["form"] == "const")
    best = {f: max((r["band"] for r in results if r["form"] == f), default=0.0)
            for f in FORMS}
    print(f"\nswept {n_const} constant-decay and {len(results)-n_const} "
          f"proportional-decay combinations")
    print(f"    best band achievable, constant decay:     {best['const']*100:>3.0f}%")
    print(f"    best band achievable, proportional decay: {best['prop']*100:>3.0f}%")

    # A high band with no crossings or a pinned trajectory is not a real pass.
    n_pin = sum(1 for r in results if r["pinned"] <= 0.02)
    n_cross = sum(1 for r in results if r["crossings"] >= 0.5)
    viable = [r for r in results if r["pinned"] <= 0.02 and r["crossings"] >= 0.5]
    viable.sort(key=lambda r: -r["band"])
    print(f"\nfilters: {n_pin}/{len(results)} pass pinned<=2%, "
          f"{n_cross}/{len(results)} pass crossings>=50%, "
          f"{len(viable)} pass both. TOP 12:")
    print(f"  {'band':>5} {'alive':>8} {'cross':>6} {'pin':>5} {'form':>5} "
          f"{'sat':>6} {'build':>6} {'decay':>6}   {'mean solitude 0/1/3/5d':>26}")
    for r in viable[:12]:
        means = " ".join(f"{r['per_cond'][c]['mean']:>5.2f}" for c in ISOLATION_CONDITIONS)
        print(f"  {r['band']*100:>4.0f}% {r['alive']:>8.5f} {r['crossings']*100:>5.0f}% "
              f"{r['pinned']*100:>4.0f}% {r['form']:>5} {r['sat']:>6.3f} "
              f"{r['build']:>6.3f} {r['decay']:>6.3f}   [{means}]")

    if viable:
        w = viable[0]
        f_ss = steady_state_contact_fraction(env, w["sat"])
        closed_form = (f_ss * w["build"]) / ((1 - f_ss) * w["decay"])
        print(f"\nBEST: {w['form']} decay, sat={w['sat']}, build={w['build']}, "
              f"decay={w['decay']} -> band={w['band']*100:.0f}%")
        print(f"  closed-form N*_sol at f_ss={f_ss:.3f} is {closed_form:.3f} "
              f"(set point {SP})")
        print(f"  per-condition peak solitude: "
              + " ".join(f"{c}d={w['per_cond'][c]['max']:.2f}"
                         for c in ISOLATION_CONDITIONS))
        print("  If the closed form and the measured mean disagree badly, the "
              "episode is transient-dominated\n  and these rates will not hold "
              "in a longer or better-trained run.")
