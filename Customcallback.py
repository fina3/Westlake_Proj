from ray.rllib.algorithms.callbacks import DefaultCallbacks


class CustomCallbacks(DefaultCallbacks):
    def on_episode_end(
        self, *, worker, base_env, policies, episode, env_index, **kwargs
    ):

        episode.custom_metrics["nmiss1"] = episode._agent_to_last_info["agent1"][
            "nmiss"
        ]
        episode.custom_metrics["nmiss2"] = episode._agent_to_last_info["agent2"][
            "nmiss"
        ]
        episode.custom_metrics["ncorrect"] = episode._agent_to_last_info["agent1"][
            "ncorrect"
        ]  # number of synchronized pokes
        episode.custom_metrics["npoke1"] = episode._agent_to_last_info["agent1"][
            "npoke1"
        ]
        episode.custom_metrics["npoke2"] = episode._agent_to_last_info["agent2"][
            "npoke2"
        ]
        episode.custom_metrics["ndrink1"] = episode._agent_to_last_info["agent1"][
            "ndrink1"
        ]
        episode.custom_metrics["ndrink2"] = episode._agent_to_last_info["agent2"][
            "ndrink2"
        ]
        episode.custom_metrics["ncorrect1"] = episode._agent_to_last_info["agent1"][
            "ncorrect1"
        ]
        episode.custom_metrics["ncorrect2"] = episode._agent_to_last_info["agent2"][
            "ncorrect2"
        ]


class SocialCallbacks(DefaultCallbacks):
    """Episode metrics for the social homeostasis task.

    isolation_duration is drawn per episode, and the conditions are not
    comparable: because the reward is potential-based, an episode's achievable
    return is set by how far its need starts from the set point, which spans
    0.20 for the 0-day condition to 9.21 for the 5-day one. Pooled means
    therefore move mostly with which conditions happened to be drawn rather
    than with the policy - in the 2026-07-26 run the pooled episode_reward_mean
    correlated 0.945 with initial_social_need_mean, so 89% of its
    iteration-to-iteration variance was the luck of the draw.

    So every metric is emitted twice: pooled under its own name, and split by
    condition as "<metric>_<d>d". The split series are the ones to read for
    learning progress or for the isolation -> rebound comparison. They are
    averaged over roughly a quarter as many episodes each (RLlib smooths over
    the last 100 episodes), but the within-condition spread is far smaller than
    the across-condition spread, so they are still much quieter.
    """

    METRICS = (
        "isolation_duration",
        "initial_social_need",
        "total_contact_duration",
        "contact_bout_count",
        "mean_contact_bout_duration",
        "latency_to_first_contact",
        "mean_partner_distance",
        "final_social_need",
        "final_solitude_need",
    )

    # Split by condition, plus episode return. isolation_duration is excluded:
    # split by condition it is constant by construction.
    SPLIT_METRICS = tuple(m for m in METRICS if m != "isolation_duration")

    def on_episode_end(
        self, *, worker, base_env, policies, episode, env_index, **kwargs
    ):
        info = episode._agent_to_last_info["agent1"]
        for key in self.METRICS:
            episode.custom_metrics[key] = info[key]

        condition = int(info["isolation_duration"])
        for key in self.SPLIT_METRICS:
            episode.custom_metrics[f"{key}_{condition}d"] = info[key]
        # The pooled episode_reward_mean RLlib reports is the noisiest series
        # of all, for the reason in the docstring; this is its per-condition
        # counterpart and is the one to plot as a learning curve.
        episode.custom_metrics[f"episode_reward_{condition}d"] = episode.total_reward
