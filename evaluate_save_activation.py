import argparse
import os
import ray
from ray import tune
from current_config_xy import get_config
from ray.rllib.agents.ppo import PPOTrainer
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    MultiAgentSync_fullobs,
    MultiAgentSing_fullobs,
    MultiAgentSync_noobs,
    MultiAgentSing_noobs,
    SocialHomeostasis_fullobs,
)
import numpy as np
from scipy.io import savemat
from collections import defaultdict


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
        ],
        default="MultiAgentSync_fullobs",
        help="condition choices: non-coop/coop, fullobs/noobs",
    )

    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="training folder",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./activations",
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
    args = parser.parse_args()

    if args.num_gpus > 0 and not torch.cuda.is_available():
        print("No GPU available. Setting num_gpus to 0.")
        args.num_gpus = 0  # Use CPU if no GPU is available

    print("Running trails with the following arguments: ", args)
    return args


def save_activations(agent, env, ts, n_episode, save_path):
    """Save agent activations and environment interactions."""

    model_1, model_2 = (
        agent.get_policy("policy1").model,
        agent.get_policy("policy2").model,
    )
    data = defaultdict(list)

    for _ in range(n_episode):
        model_1.activations, model_2.activations = {}, {}  # Clear activations
        model_1.register_activation_hooks(), model_2.register_activation_hooks()

        env.timestep_limit = ts
        obs = env.reset()
        state1, state2 = [np.zeros(256, np.float32)], [np.zeros(256, np.float32)]

        while True:
            for agent_id in ["agent1", "agent2"]:
                data[f"{agent_id}_loc"].append(
                    [obs[agent_id]["self1"], obs[agent_id]["self0"]]
                )
                data[f"{agent_id}_water"].append(
                    [obs[agent_id]["water1"], obs[agent_id]["water0"]]
                )
                data[f"{agent_id}_nosepoke"].append(
                    [obs[agent_id]["nosepoke1"], obs[agent_id]["nosepoke0"]]
                )

            a1, state1 = agent.compute_single_action(
                obs["agent1"], state1, policy_id="policy1"
            )[:2]
            a2, state2 = agent.compute_single_action(
                obs["agent2"], state2, policy_id="policy2"
            )[:2]
            obs, rewards, dones, events = env.step({"agent1": a1, "agent2": a2})

            data["correct"].append(env.sync_poke)
            data["miss"].append(env.miss)
            data["act1"].append(a1)
            data["act2"].append(a2)
            data["rew1"].append(rewards["agent1"])
            data["rew2"].append(rewards["agent2"])

            if dones["agent1"]:
                break

        for t in range(ts):
            data["activations1"].append(model_1.activations["rnn"][t][0][0].tolist())
            data["activations2"].append(model_2.activations["rnn"][t][0][0].tolist())
            data["value1"].append(model_1.activations["value_branch"][t][0][0].tolist())
            data["value2"].append(model_2.activations["value_branch"][t][0][0].tolist())

        model_1.deregister_activation_hooks(), model_2.deregister_activation_hooks()

    savemat(save_path, data)  # Save data in MATLAB format
    print(f"Activations saved to {save_path}")


def save_social_activations(agent, env, ts, n_episode, save_path):
    """Save RNN activations and social state for the homeostasis task.

    Only policy1 is recorded: agent2 is a stationary target that receives a
    constant observation and is never trained, so its activations carry no
    information. Each step is saved alongside the internal state that produced
    it, so activations can be regressed against social need, contact and
    distance, and grouped by isolation condition.
    """
    model_1 = agent.get_policy("policy1").model
    data = defaultdict(list)

    for _ in range(n_episode):
        model_1.activations = {}  # Clear activations
        model_1.register_activation_hooks()

        env.timestep_limit = ts
        obs = env.reset()
        state1, state2 = [np.zeros(256, np.float32)], [np.zeros(256, np.float32)]

        while True:
            data["agent1_loc"].append([obs["agent1"]["self1"], obs["agent1"]["self0"]])
            data["partner_loc"].append(
                [obs["agent1"]["otheragent1"], obs["agent1"]["otheragent0"]]
            )
            data["distance"].append(float(obs["agent1"]["distance"][0]))
            data["in_contact"].append(int(obs["agent1"]["in_contact"]))
            data["social_need"].append(float(obs["agent1"]["social_need"][0]))
            data["solitude_need"].append(float(obs["agent1"]["solitude_need"][0]))
            data["contact_duration"].append(
                float(obs["agent1"]["contact_duration"][0])
            )
            data["gap_duration"].append(float(obs["agent1"]["gap_duration"][0]))
            # Grouping variable, constant within an episode.
            data["isolation_duration"].append(env.isolation_duration)

            a1, state1 = agent.compute_single_action(
                obs["agent1"], state1, policy_id="policy1"
            )[:2]
            a2, state2 = agent.compute_single_action(
                obs["agent2"], state2, policy_id="policy2"
            )[:2]
            obs, rewards, dones, events = env.step({"agent1": a1, "agent2": a2})

            data["act1"].append(a1)
            data["rew1"].append(rewards["agent1"])

            if dones["agent1"]:
                break

        for t in range(ts):
            data["activations1"].append(model_1.activations["rnn"][t][0][0].tolist())
            data["value1"].append(model_1.activations["value_branch"][t][0][0].tolist())

        model_1.deregister_activation_hooks()

    savemat(save_path, data)  # Save data in MATLAB format
    print(f"Activations saved to {save_path}")


def find_best_iteration(ck_path):
    ck_path = os.path.abspath(ck_path)
    # print(f"Received path: {ck_path}")
    analysis = tune.ExperimentAnalysis(ck_path)
    checkpoints = analysis.get_trial_checkpoints_paths(
        trial=analysis.get_best_trial("episode_reward_mean"),
        metric="episode_reward_mean",
    )
    # checkpoints = checkpoints[:400]
    rewards_learn = list()
    for j in range(len(checkpoints)):
        rewards_learn.append(checkpoints[j][1])
    max_number = np.max(rewards_learn)
    idx = np.where(rewards_learn == max_number)[0][0]
    checkpoint_dir = checkpoints[idx][0]
    print(f"best iteration {(idx+1)*10} rewards {max_number}")
    return checkpoint_dir


if __name__ == "__main__":

    args = get_args()
    os.makedirs(args.results_dir, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    # Set up Ray.
    ray.init(log_to_driver=False, num_gpus=1)

    # Fetch experiment configurations
    config, env_config = get_config(args)
    # Start env
    ENV_CLASSES = {
        "MultiAgentSync_fullobs": MultiAgentSync_fullobs,
        "MultiAgentSing_fullobs": MultiAgentSing_fullobs,
        "MultiAgentSync_noobs": MultiAgentSync_noobs,
        "MultiAgentSing_noobs": MultiAgentSing_noobs,
        "SocialHomeostasis_fullobs": SocialHomeostasis_fullobs,
    }

    env_class = ENV_CLASSES.get(args.condition)
    env = env_class(config=env_config)

    # Find best agent
    checkpoint_dir = find_best_iteration(args.checkpoint_dir)
    agent = PPOTrainer(config=config)
    agent.restore(checkpoint_dir)
    save_path = os.path.join(
        args.results_dir,
        f"{os.path.basename(os.path.normpath(args.checkpoint_dir))}.mat",
    )
    if args.condition == "SocialHomeostasis_fullobs":
        save_social_activations(agent, env, ts=500, n_episode=10, save_path=save_path)
    else:
        save_activations(agent, env, ts=500, n_episode=10, save_path=save_path)
