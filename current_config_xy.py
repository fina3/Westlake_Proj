from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    MultiAgentSync_fullobs,
    MultiAgentSing_fullobs,
    MultiAgentSync_noobs,
    MultiAgentSing_noobs,
    SocialHomeostasis_fullobs,
    SocialHomeostasisTwoDynamic_fullobs,
)
import secrets

from ray.rllib.models import ModelCatalog
from ray.rllib.agents.ppo import PPOTorchPolicy
from Customcallback import CustomCallbacks, SocialCallbacks
from simple_rnn_v2_3_2 import AnotherTorchRNNModel
from simple_mlp import MatchedMLPModel
import torch


SOCIAL_CONDITION = "SocialHomeostasis_fullobs"
# Same homeostatic task, both agents moving and both regulating. It is a social
# condition in every respect that matters to this file - it takes
# HOMEOSTASIS_CONFIG, the 300-step episode, SocialCallbacks and no curiosity -
# so everything below tests membership of SOCIAL_CONDITIONS rather than
# equality with SOCIAL_CONDITION. The one thing it does differently is the
# policy mapping: see policy_mapping_fn.
TWO_DYNAMIC_CONDITION = "SocialHomeostasisTwoDynamic_fullobs"
SOCIAL_CONDITIONS = (SOCIAL_CONDITION, TWO_DYNAMIC_CONDITION)

# Episode length for the social task. Longer than the cooperative task's 200
# steps so that the 5-day condition has room to approach, satiate and then
# leave within a single episode.
SOCIAL_EPISODE_LENGTH = 300

# Homeostasis parameters for the social task. Every rate lives here, so the
# dynamics can be retuned without touching the environment code.
HOMEOSTASIS_CONFIG = {
    "social_need_min": 0.0,
    "social_need_max": 1.0,
    "social_set_point": 0.2,
    # One build rate did both jobs until the kb_var branch. Slide 44 sweeps how
    # fast need rebuilds during the reunion episode, k_b, while holding the
    # initial need of every condition fixed - which is impossible with one
    # number, because simulate_isolation derives that initial need by running
    # the same rate for 200*days steps.
    #
    # isolation is protocol, not parameter: it is what "1 day deprived" means,
    # and it fixes the ladder 0.200 / 0.464 / 0.759 / 0.892 that every hazard
    # panel is read against. Changing it invalidates the comparison to Liu and
    # to every run so far. There is deliberately no command-line flag for it.
    "social_build_rate_isolation": 0.002,
    # reunion is the independent variable: k_b in N_{t+1} = N_t + k_b (1 - N_t),
    # swept over .001 / .002 / .004 (train.py --social_build_rate_reunion).
    # Equal to the isolation rate here, so this file is the pre-split control.
    "social_build_rate_reunion": 0.002,
    # k_s in the deck's N_{t+1} = N_t - k_s: the flat decrement applied to need
    # on every contact step. It sets the duty cycle the policy has to hold,
    #
    #     f = build*(1 - N*) / (build*(1 - N*) + k_s)
    #
    # which is 0.138 here, 0.242 at 0.005 and 0.390 at 0.0025. It also sets how
    # hard the agent is pushed back out of contact: past the set point another
    # contact step costs 20*k_s*(2d + k_s) against a movement cost of 0.01, so
    # withdrawal stops paying until need has fallen d below the set point -
    # 0.020 at 0.01, 0.048 at 0.005, 0.099 at 0.0025.
    #
    # The value stays at the shipped 0.01 and the ks_values sweep passes the
    # other arms on the command line (train.py --social_satiation_rate), so the
    # control arm is still exactly what this file describes.
    "social_satiation_rate": 0.01,
    # K in k_s,eff = k_s * exp(-l_t / K), the slide-57 diminishing-satiation
    # change: l_t is time already spent in the current contact bout, and the
    # clock resets on any gap. None is the flat decrement every run so far used,
    # so this file remains the control arm; the sweep passes 25 / 50 / 100 on
    # the command line (train.py --social_satiation_decay_scale).
    #
    # The scale is what caps a single bout: total need removable in one bout is
    # k_s/(1 - exp(-1/K)) = 0.26 / 0.51 / 1.01 at those three values against a
    # 5d deprivation of 0.692 to shed, so K = 25 forces at least three bouts,
    # K = 50 two, and K = 100 leaves one long bout just sufficient. That ladder
    # is the point: it brackets the threshold where withdrawal stops being a
    # response to overshoot and becomes the only way to keep regulating.
    "social_satiation_decay_scale": None,
    # R: how fast that clock unwinds while apart, exp(-1/R) per gap step. None
    # is the instantaneous reset the 2026-08-12 K sweep ran under, and that
    # reset is what the sweep measured - a one-step gap restored the full rate
    # for two movement costs, so 71.5% of 5d gaps at K=25 were exactly one step
    # against 4.3% in the flat control. With R a one-step gap buys back only
    # 1 - exp(-1/R): 18% at R=5, 4% at R=25. Swept on the command line
    # (train.py --social_satiation_recovery_scale) at fixed k_s and K.
    "social_satiation_recovery_scale": None,
    # Graded contact, from the 2026-07-08 JC deck (Chechang Nie), which sorts
    # inter-agent distance into contact / near / alone and satiates each at
    # -0.12 / -0.04 / -0.03 rather than treating contact as binary. None keeps
    # the binary environment every run so far used, so this file stays the
    # control; an arm passes a radius in cells on the command line
    # (train.py --social_near_field_radius, deck equivalent 3).
    #
    # The scale is the deck's ratio, 0.04/0.12. It is a fraction of k_s rather
    # than an absolute rate so that a near-field arm can be run on top of any
    # k_s without silently re-tuning the contact rate too.
    #
    # It earns its place mainly with two movers: binary co-occupancy makes
    # rendezvous an event two simultaneously moving agents can miss by one cell
    # indefinitely. The risk is that a pair regulates in the near field and
    # never registers a contact bout, which would hollow out the hazard panels
    # - so the zone changes the need update only, never the bout bookkeeping.
    "social_near_field_radius": None,
    "social_near_satiation_scale": 0.04 / 0.12,
    # Prior isolation is simulated with the build rate above rather than looked
    # up, so these two values plus social_build_rate fix the initial need of
    # every isolation condition.
    #
    # The baseline is the need of an animal that was never isolated, so it
    # belongs AT the set point: not deprived, not sated, nothing to correct.
    # It sat at 0.10 until 2026-08-05, half a set point below target, which made
    # the day-0 agent actively contact-averse rather than merely undriven -
    # approaching lowers need and widens the error, so contact does not pay
    # until 62 steps of rebuilding carry need past N* + s/2 = 0.205. That is
    # visible in the hazard panels as a day-0 initiation curve that RISES from
    # ~0 with tau = 46 steps, where every curve in Liu et al. decays, and it is
    # why day 5 ends below day 0 there. Liu's day-0 mice initiate throughout at
    # a low flat 0.12-0.17; they are unmotivated, not repelled.
    #
    # Raising it re-derives the whole ladder, since simulate_isolation starts
    # here: N0 goes 0.100/0.397/0.729/0.878 -> 0.200/0.464/0.759/0.892, and the
    # opening bout (N0 - N*)/s goes 0/19.7/52.9/67.8 -> 0/26.4/55.9/69.2 steps.
    # The conditions stay ordered and still saturate; they are compressed at the
    # top because the headroom below the ceiling is what shrinks.
    "baseline_social_need": 0.20,
    "isolation_steps_per_day": 200,
    # One drive only. The opposing solitude need and its rates were removed on
    # the social-need-solo branch: they did not enter the contact-fraction fixed
    # point (that is 1 - f*satiation/((1-f)*build) = 0.138 from the rates above
    # alone), and at that fraction solitude settled below its own set point, so
    # at steady state it rewarded contact instead of opposing it. What remains
    # to drive the agent out of contact is social overshoot past the set point.
    # See solitude-proportional-recovery for the old rates and the sweep.
    "social_error_weight": 1.0,
    "homeostatic_reward_scale": 20.0,
    "movement_cost": 0.01,
    # "random" (shipped) or "cycle". See the env's __init__ for why the
    # deterministic round robin is the lower-variance option at equal cost.
    "isolation_schedule": "random",
}


# PPO optimisation. Until 2026-08-10 this file set none of these, so every run
# silently inherited RLlib 2.2.0's PPO defaults AND params.json recorded none
# of them - a trial could not be described from its own artefacts. The values
# below are exactly those defaults, so writing them out changes no behaviour;
# it only makes a run self-documenting. Verify with:
#
#     python train.py --condition SocialHomeostasis_fullobs --seed 101 \
#         --train_iter 3 --num_gpus 0 --output_dir ./results/_verify
#
# which must reproduce episode_reward_mean -3.860 / -4.135 / -4.055.
#
# Three of these are known-questionable and are the ones train.py exposes as
# flags. They are NOT changed here, because every run in results/ was produced
# under them and flipping a default would silently split the corpus. See
# report/HYPERPARAMETERS.md for the evidence and the recommended settings.
PPO_CONFIG = {
    # --- batch and update structure ---
    "train_batch_size": 4000,  # env steps per training iteration (~13.3 episodes)
    "sgd_minibatch_size": 128,
    "num_sgd_iter": 30,  # QUESTIONABLE: 30 epochs over a 4k batch is aggressive
    # --- optimiser ---
    "lr": 5e-5,
    "grad_clip": None,  # none, despite an ungated ReLU RNN
    # --- returns and advantages ---
    "gamma": 0.99,
    "lambda": 1.0,  # QUESTIONABLE: GAE lambda=1 is pure Monte Carlo, no
    # variance reduction beyond the baseline subtraction
    # --- PPO surrogate ---
    "clip_param": 0.3,
    "kl_coeff": 0.2,
    "kl_target": 0.01,
    # --- value function ---
    "vf_loss_coeff": 1.0,
    "vf_clip_param": 10.0,  # squared error is CLAMPED here, so samples with
    # |V - target| > 3.16 contribute no value gradient
    # --- exploration ---
    "entropy_coeff": 0.0,  # QUESTIONABLE: entropy collapses 1.60 -> 0.04 by
    # iteration ~200 and stays there for the remaining 95% of training
}

# Maps a train.py argument name onto the PPO config key it overrides. Kept
# separate because "lambda" is a Python keyword and cannot be an argparse dest,
# so the flag is --gae_lambda.
PPO_ARG_TO_KEY = {
    "gae_lambda": "lambda",
    "entropy_coeff": "entropy_coeff",
    "num_sgd_iter": "num_sgd_iter",
    "train_batch_size": "train_batch_size",
    "grad_clip": "grad_clip",
}


def resolve_seed(args):
    """Every run gets a seed, and it is always recorded.

    A seed left at None is not reproducible even from identical code: the
    weights, the episode sampling and the per-episode isolation draw all differ
    on every run, so a rerun produces a similar story with entirely different
    numbers. Drawing one here and letting RLlib write it into the trial's
    params.json means runs still vary from one another while any single run can
    be recovered exactly by passing its seed back in with --seed.
    """
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = secrets.randbelow(2**31 - 1)
    return int(seed)


def get_config(args):
    env_config = {
        "height": 8,
        "width": 8,
        "sync_limit": args.coop_window,
        "randomize": args.randomize_loc,
        "randomize_miss": args.randomize_miss,
    }
    is_social = args.condition in SOCIAL_CONDITIONS
    is_two_dynamic = args.condition == TWO_DYNAMIC_CONDITION
    if is_social:
        env_config.update(HOMEOSTASIS_CONFIG)
        env_config["ts"] = SOCIAL_EPISODE_LENGTH
        # Sweep arms override their rate here rather than by editing
        # HOMEOSTASIS_CONFIG, so a run is described by its command line and the
        # file keeps holding the control value. None means "whatever the config
        # says". social_build_rate_isolation is absent on purpose: it is
        # protocol, and a flag for it would invite the confound the split exists
        # to remove.
        for key in (
            "social_satiation_rate",
            "social_build_rate_reunion",
            "social_satiation_decay_scale",
            "social_satiation_recovery_scale",
            "social_near_field_radius",
            "social_near_satiation_scale",
        ):
            value = getattr(args, key, None)
            if value is not None:
                env_config[key] = float(value)
        schedule = getattr(args, "isolation_schedule", None)
        if schedule is not None:
            env_config["isolation_schedule"] = schedule
    ENV_CLASSES = {
        "MultiAgentSync_fullobs": MultiAgentSync_fullobs,
        "MultiAgentSing_fullobs": MultiAgentSing_fullobs,
        "MultiAgentSync_noobs": MultiAgentSync_noobs,
        "MultiAgentSing_noobs": MultiAgentSing_noobs,
        SOCIAL_CONDITION: SocialHomeostasis_fullobs,
        TWO_DYNAMIC_CONDITION: SocialHomeostasisTwoDynamic_fullobs,
    }

    env_class = ENV_CLASSES.get(args.condition)
    if env_class:
        env = env_class(config=env_config)
    else:
        raise ValueError(f"Environment '{args.condition}' not found.")

    ModelCatalog.register_custom_model("rnn2", AnotherTorchRNNModel)
    ModelCatalog.register_custom_model("mlp2", MatchedMLPModel)

    policies = {
        "policy1": (PPOTorchPolicy, env.observation_space, env.action_space, {}),
        "policy2": (PPOTorchPolicy, env.observation_space, env.action_space, {}),
    }

    # 2) Defines an agent->policy mapping function.
    def policy_mapping_fn(agent_id: str) -> str:
        # Make sure agent ID is valid.
        assert agent_id in ["agent1", "agent2"], f"ERROR: invalid agent ID {agent_id}!"
        # Two moving regulators are the same role played twice, so they share
        # one network: half the parameters, both agents' experience training
        # it, and no way for the two to specialize by construction. Any
        # asymmetry that shows up in the rollouts is then emergent, which is
        # the only reading that means anything for a symmetric dyad.
        if is_two_dynamic:
            return "policy1"
        ### Modify Code here ####
        id = agent_id[-1]
        return f"policy{id}"

    seed = resolve_seed(args)

    # Explicit PPO block, with any command-line overrides folded in. Written
    # into the trial config (and so into params.json) whether or not it was
    # overridden, so every run records the optimiser it actually used.
    ppo_config = dict(PPO_CONFIG)
    ppo_overrides = {}
    for arg_name, config_key in PPO_ARG_TO_KEY.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            ppo_config[config_key] = value
            ppo_overrides[config_key] = value

    config = {
        "env": env_class,
        "env_config": env_config,
        "seed": seed,
        "num_workers": 0,
        "exploration_config": {
            "type": "Curiosity",  # <- Use the Curiosity module for exploring.
            "eta": 1.5,  # Weight for intrinsic rewards before being added to extrinsic ones.
            "lr": 0.001,  # Learning rate of the curiosity (ICM) module.
            "feature_dim": 64,  # Dimensionality of the generated feature vectors.
            # Setup of the feature net (used to encode observations into feature (latent) vectors).
            "feature_net_config": {
                "use_lstm": False,
            },
            "inverse_net_hiddens": [256],  # Hidden layers of the "inverse" model.
            "inverse_net_activation": "relu",  # Activation of the "inverse" model.
            "forward_net_hiddens": [256],  # Hidden layers of the "forward" model.
            "forward_net_activation": "relu",  # Activation of the "forward" model.
            "beta": 0.2,  # Weight for the "forward" loss (beta) over the "inverse" loss (1.0 - beta).
            "sub_exploration": {
                "type": "StochasticSampling",
            },
        },
        # !PyTorch users!
        "framework": "torch",  # If users have chosen to install torch instead of tf.
        "create_env_on_driver": True,
    }

    if is_social:
        # The homeostatic reward is dense, so curiosity is not needed to find
        # it - and an intrinsic novelty bonus at eta=1.5 would swamp a signal
        # of order 0.1 per step and reward wandering over regulating.
        config["exploration_config"] = {"type": "StochasticSampling"}

    max_seq_len = 10

    # 3) RNN config.
    config.update(
        {
            "multiagent": {
                "policies": policies,
                "policy_mapping_fn": policy_mapping_fn,
                # Either way the social task trains one network. With a static
                # partner the env discards agent2's action, so policy2 stays
                # defined (the evaluation scripts query it) but is never
                # optimized. Under TwoDynamic both agents map to policy1, so
                # policy2 is defined, mapped to nothing, and likewise never
                # trained - one network, twice the experience per episode.
                "policies_to_train": (
                    ["policy1"] if is_social else ["policy1", "policy2"]
                ),
            },
            "model": {
                # getattr, not args.model: evaluate_events.py and the other four
                # evaluation scripts build their own Namespace and would raise
                # AttributeError on a plain attribute access. The default keeps
                # every existing checkpoint loading the architecture it was
                # trained with. An mlp2 checkpoint evaluated through those
                # scripts fails on a state-dict mismatch until they learn the
                # flag - loudly, not silently.
                "custom_model": getattr(args, "model", "rnn2"),
                "max_seq_len": max_seq_len,
                "custom_model_config": {
                    "rnn_hidden_size": 256,
                    "l2_lambda": args.l2_curr,
                    "l2_lambda_inp": args.l2_inp,
                    "noise_std": 0,
                    "device": torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
                },
            },
            "num_workers": 0,
            "num_gpus": args.num_gpus,
            "callbacks": SocialCallbacks if is_social else CustomCallbacks,
        }
    )
    config.update(ppo_config)

    print()
    print(f"seed = {seed}   (reproduce this exact run with --seed {seed})")
    if ppo_overrides:
        print(f"PPO overrides: {ppo_overrides}")
    else:
        print("PPO: inherited defaults (no overrides)")
    if is_social:
        print(f"isolation_schedule = {env_config['isolation_schedule']}")
    print(f"agent1 is now mapped to {policy_mapping_fn('agent1')}")
    print(f"agent2 is now mapped to {policy_mapping_fn('agent2')}")
    return config, env_config
