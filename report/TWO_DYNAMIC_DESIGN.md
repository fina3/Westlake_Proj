# TwoDynamic: the moving, regulating partner

What `SocialHomeostasisTwoDynamic_fullobs` is, what it was designed against,
and which of its choices are open questions rather than settled ones.

Sources: the 2026-07-08 journal club deck (Chechang Nie, "Social Homeostasis in
ANNs"), Liu et al. 2025 for the assay it models, and the static-partner
environment in this repo.

## 1. Why the partner moves

Every rate sweep in `results/` so far - k_s (slide 40), k_b,reunion (slide 44),
K (slide 57) - was run against a partner pinned to the arena centre whose
action `step()` discarded. Whatever contact fraction an arm settles at is
therefore agent1's achievement alone, against a resource that is always exactly
where it was left.

That is a simplification relative to the design the group presented. Slide 6 of
the JC deck ("Social Agent - Multi-agent reinforcement learning") draws Agent 1
and Agent 2 symmetrically, and lists identical inputs for both:

    need_state, need_set_point, self location, partner location

Agent 2 has a `need_state` in the deck. The static partner is the
simplification; TwoDynamic restores the design.

Two things should move, and they are what the condition is for:

* **initiation should get cheaper.** Two agents closing a gap halve the
  expected approach time, so h_g should rise and latency-to-first-contact
  should fall against the static partner at matched rates.
* **termination should get sharper.** A bout ends when *either* agent steps
  off, so h_c should concentrate where the shared need crosses the set point
  rather than spreading over one agent's decision.

## 2. The deck's design, and where this implementation diverges

| | JC deck (2026-07-08) | This repo |
|---|---|---|
| Arena | open field 8 cm x 8 cm | 8x8 discrete grid |
| Action | actor -> (dist, angle), continuous polar | `Discrete(5)` |
| Contact | 3 zones: contact <1 cm, near 1-3 cm, alone >3 cm | binary cell co-occupancy |
| Need update | graded: -0.12 / -0.04 / -0.03 | -k_s in contact, +k_b(1-N) otherwise |
| Need scale | set point 0, clip [-3, 3], OU noise, eps 0.05 | [0, 1], set point 0.2, no noise |
| Reward | `w * clip(n* - n, -c_n, +c_p)` + movement/idle | `20 * (old_err - new_err)` - movement |
| Policies | separate policy1 / policy2, RNN h=256 each | both agents -> policy1, shared |
| Withdrawal | + solitude need, + explicit break probability | solitude deleted; k_s decay (K sweep) |

Four of these are live design questions rather than accidents.

**2.1 Shared vs separate policies.** The deck draws two independent networks.
This implementation maps both agents to `policy1`. The argument for sharing is
that the dyad is symmetric by construction (section 3): with the same isolation
duration, the same rates and a necessarily shared contact history, two separate
networks could only come to differ through initialization noise, so the split
would buy an asymmetry that has nothing to generate it. Sharing also puts both
agents' experience into one network and halves the parameters. If a later
result needs role specialization - a chaser and a waiter - this is the first
thing to revisit, and `policy_mapping_fn` in `current_config_xy.py` is the one
place to change.

**2.2 The near field, and the swap rule it would replace.** Binary
co-occupancy creates a failure mode that cannot arise against a static partner:
two agents one cell apart, each stepping into the other's cell, exchange
positions without ever sharing one. Physically they have met. Left uncounted, a
symmetric pair sharing one network can oscillate through each other
indefinitely and never register a bout, so this implementation counts a swap as
contact (`contact_on_swap`, default on).

That is a patch on a discretization artifact. The deck does not have the
problem at all, because approach is graded: at 1-3 cm you are already satiating
at -0.04 against contact's -0.12. `social_near_field_radius` implements that
band here (default `None`, i.e. off), with the near rate as the deck's ratio
0.04/0.12 of k_s.

It is an arm rather than a default for two reasons. It would break
comparability with the static k_b and k_s sweeps, whose whole point is that an
arm value means the same thing in both conditions. And it carries a real risk:
nothing stops a pair parking at distance 1, regulating in the near field, and
never registering a contact bout - which would hollow out every hazard panel.
So the zone changes the need update **only**. It does not touch `is_in_contact`,
the bout bookkeeping, or the contact and gap clocks; a near-field step is still
a gap step. Whether agents then abandon contact is exactly what the arm
measures.

**2.3 The grid is the root cause.** Both 2.2 and the simultaneous-move rule in
section 3 are consequences of `Discrete(5)` on a lattice. Continuous polar
movement in an open field, as the deck specifies, makes co-occupancy and swaps
equally meaningless - agents simply get close, and distance does the rest. That
is the larger change neither this condition nor the near-field arm makes.

**2.4 The deck's own results show the failure this repo already fixed.** Slide
10: need saturates at the -3 floor, inter-agent distance parks at ~1.2 cm, and
contact fraction sits flat around 0.45. The single-need agent moves in and
never leaves - unavoidable in that model, where need falls even when alone
(-0.03). The deck's answer (slide 11) is to add a solitude need plus a break
probability as a function of social duration, social need and solitude need.

This repo went the other way and was right to. The solitude need was deleted on
`social-need-solo` because it did not enter the contact-fraction fixed point
and, at the fraction the agent actually holds, settled below its own set point
and so rewarded contact rather than opposing it. What replaced it is
`k_s,eff = k_s * exp(-l_t / K)`: a bout can then remove at most ~k_s*K of need,
so at short K withdrawal becomes the only way to keep regulating rather than a
response to overshoot. That is the better-posed version of slide 11's break
hazard - it is a mechanism, not a fitted probability - and it is what the
kdecay sweep measures.

## 3. What the condition actually does

* **agent2's action is executed** rather than discarded, from the same
  `Discrete(5)` space.
* **agent2 carries its own need**, error and reward, at identical rates.
  Contact satiates both.
* **agent2 sees a real observation** - its own position as `self`, agent1 as
  `otheragent`, its own need - not the constant zero vector the static partner
  was handed to keep the evaluation scripts running.
* **both agents map to policy1.** One network, both roles.
* **moves resolve simultaneously**, from the positions held at the start of the
  step. Sequential resolution would give whichever agent moved second a
  one-step information advantage and break the symmetry sharing assumes.
* **a swap counts as contact** (section 2.2).

**Both agents draw the same isolation duration.** This is protocol, not
convenience: in the reunion assay both animals sit out the isolation, so "5
days deprived" describes the dyad. It has a consequence worth stating plainly -
with equal initial need, equal rates and a contact history that is necessarily
shared, `N1(t) = N2(t)` at every step, and there is a test asserting it. The
condition does not introduce conflicting drives. It introduces a partner that
has to be met halfway and that leaves when it is sated, which is when the other
one is sated too.

Drawing a separate duration per agent would break that tie and would be the
natural way to study need conflict - at the cost of the per-condition grouping
(0/1/3/5 d) that every hazard panel is built on. That is a different
experiment, not a refinement of this one.

## 4. Reading the metrics

`episode_reward_mean` sums the rewards of every agent in the episode, and this
condition has two earning agents where the static one has one. It roughly
doubles on switching conditions and is **not** comparable across them; the same
applies to `episode_reward_<d>d`, built from `episode.total_reward`. Compare
`policy_reward_mean`, or halve.

Everything else `SocialCallbacks` emits is read off agent1's info dict and is
per-agent or per-episode already - contact duration, bout count, latency,
partner distance all mean exactly what they meant before. `build_info` keeps
the parent's keys precisely so this stays true.

## 5. Running it

    conda activate marl
    python run_seeds.py --condition SocialHomeostasisTwoDynamic_fullobs \
        --kb 0.001 0.002 0.004 --seeds 101 --train_iter 2000 \
        --results_root ./results/two_dynamic_kb_sweep
    python run_seeds.py --condition SocialHomeostasisTwoDynamic_fullobs \
        --ks 0.005 0.0025 --seeds 101 --train_iter 2000 \
        --results_root ./results/two_dynamic_ks_sweep

Arms and iteration count match `results/kb_sweep` and `results/ks_sweep`,
because an arm only means something next to the same arm in the other
condition. Compare at a **matched checkpoint index**, not
`find_best_checkpoint` - the r2 ordering is an artefact of the checkpoint
otherwise (RESULTS.md).

`queue_two_dynamic.py` runs both in order behind whatever sweep currently owns
the machine, and refuses to start unless a caffeinate is holding. Measured cost
is ~1.29x the static condition per iteration (6.1 s vs 4.7 s under identical
load), i.e. ~2.7 h per 2000-iteration arm.

The near-field arm, when it is run:

    python run_seeds.py --condition SocialHomeostasisTwoDynamic_fullobs \
        --near 3 --seeds 101 --train_iter 2000 \
        --results_root ./results/two_dynamic_near_sweep

Its control is the binary environment, so compare it against the matching arm
of the sweeps above rather than passing a control arm.

## 6. Open questions

1. Do the agents keep meeting, or does the shared policy find a stable
   mutual-avoidance or mutual-chase equilibrium? Watch
   `latency_to_first_contact` and `contact_bout_count`.
2. Does h_c sharpen as predicted, and does the K sweep's effect survive in the
   dyad? The kdecay result should be re-run here if it does not.
3. Does the near field help rendezvous, or does it replace contact? Section 2.2.
4. Would a smaller arena help? The deck's own future plan says "smaller
   movement space - facilitate learning", and rendezvous between two movers is
   strictly harder than approaching a fixture. Changing it would break
   comparability with every existing run, so it needs its own control.
5. Continuous polar movement in an open field (2.3) - the change that would
   retire the swap rule and the near field alike.
