from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    MultiAgentSync_fullobs,
    MultiAgentSing_fullobs,
    MultiAgentSync_noobs,
    MultiAgentSing_noobs,
    SocialHomeostasis_fullobs,
)
import secrets

from ray.rllib.models import ModelCatalog
from ray.rllib.agents.ppo import PPOTorchPolicy
from Customcallback import CustomCallbacks, SocialCallbacks
from simple_rnn_v2_3_2 import AnotherTorchRNNModel
import torch


SOCIAL_CONDITION = "SocialHomeostasis_fullobs"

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
    "social_build_rate": 0.002,
    "social_satiation_rate": 0.01,
    # Prior isolation is simulated with the build rate above rather than looked
    # up, so these two values plus social_build_rate fix the initial need of
    # every isolation condition.
    "baseline_social_need": 0.10,
    "isolation_steps_per_day": 200,
    "solitude_need_min": 0.0,
    "solitude_need_max": 1.0,
    "solitude_set_point": 0.1,
    # Decay is a FRACTION of the remaining need per isolated step, not an
    # absolute decrement, so solitude has a stable fixed point at contact
    # fraction f:  N*_sol = f*build / ((1-f)*decay).  A flat decrement leaves
    # the drift independent of N, admits no fixed point at any rate pair, and
    # pinned this need to its floor for the whole 2026-07-26 run.
    #
    # Chosen by report/sweep_solitude.py over 188 combinations of both forms.
    # Best time-in-band achievable was 31% with a flat decrement and 78% with
    # proportional decay, which is the measurement that settles the form.
    #
    # These are not the band-maximising rates. That was build=0.003/decay=0.006
    # at 78%, but its solitude term contributes only 0.002 of reward per step
    # against a movement cost of 0.01 - it would ace the metric while leaving
    # the need all but invisible to the agent, which is the failure this whole
    # change exists to fix. 0.006/0.015 gives up 11 points of band (67%) to buy
    # a per-step contribution of 0.0092, on par with the movement cost, and
    # raises the set point through which solitude crosses during a bout to 65%
    # of bouts. Peak solitude in the 5-day condition is 0.41, i.e. an error of
    # 0.096 against the social drive's initial 0.46 - present as an opposing
    # drive without overwhelming the drive that already works.
    #
    # tau = 1/((1-f_ss)*decay) = 77 steps, well inside a 300 step episode.
    "solitude_build_rate": 0.006,
    "solitude_decay_rate": 0.015,
    "social_error_weight": 1.0,
    "solitude_error_weight": 1.0,
    "homeostatic_reward_scale": 20.0,
    "movement_cost": 0.01,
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
    is_social = args.condition == SOCIAL_CONDITION
    if is_social:
        env_config.update(HOMEOSTASIS_CONFIG)
        env_config["ts"] = SOCIAL_EPISODE_LENGTH
    ENV_CLASSES = {
        "MultiAgentSync_fullobs": MultiAgentSync_fullobs,
        "MultiAgentSing_fullobs": MultiAgentSing_fullobs,
        "MultiAgentSync_noobs": MultiAgentSync_noobs,
        "MultiAgentSing_noobs": MultiAgentSing_noobs,
        SOCIAL_CONDITION: SocialHomeostasis_fullobs,
    }

    env_class = ENV_CLASSES.get(args.condition)
    if env_class:
        env = env_class(config=env_config)
    else:
        raise ValueError(f"Environment '{args.condition}' not found.")

    ModelCatalog.register_custom_model("rnn2", AnotherTorchRNNModel)

    policies = {
        "policy1": (PPOTorchPolicy, env.observation_space, env.action_space, {}),
        "policy2": (PPOTorchPolicy, env.observation_space, env.action_space, {}),
    }

    # 2) Defines an agent->policy mapping function.
    def policy_mapping_fn(agent_id: str) -> str:
        # Make sure agent ID is valid.
        assert agent_id in ["agent1", "agent2"], f"ERROR: invalid agent ID {agent_id}!"
        ### Modify Code here ####
        id = agent_id[-1]
        return f"policy{id}"

    seed = resolve_seed(args)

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
                # In the social task agent2 is a stationary target: the env
                # discards its action, so policy2 stays defined (the evaluation
                # scripts query it) but is never optimized.
                "policies_to_train": (
                    ["policy1"] if is_social else ["policy1", "policy2"]
                ),
            },
            "model": {
                "custom_model": "rnn2",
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

    print()
    print(f"seed = {seed}   (reproduce this exact run with --seed {seed})")
    print(f"agent1 is now mapped to {policy_mapping_fn('agent1')}")
    print(f"agent2 is now mapped to {policy_mapping_fn('agent2')}")
    return config, env_config
