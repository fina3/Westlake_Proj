"""Extract the run's scalar time-series (downsampled) to JSON for the
interpretable TensorBoard-style dashboard."""
import csv, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PC = glob.glob(os.path.join(ROOT, "results", "social_homeostasis_20260726",
                            "**", "progress.csv"), recursive=True)[0]

COLS = [
    "episode_reward_mean", "episode_len_mean",
    "custom_metrics/total_contact_duration_mean",
    "custom_metrics/latency_to_first_contact_mean",
    "custom_metrics/contact_bout_count_mean",
    "custom_metrics/mean_contact_bout_duration_mean",
    "custom_metrics/mean_partner_distance_mean",
    "custom_metrics/final_social_need_mean",
    "custom_metrics/final_solitude_need_mean",
    "custom_metrics/initial_social_need_mean",
    "info/learner/policy1/learner_stats/total_loss",
    "info/learner/policy1/learner_stats/policy_loss",
    "info/learner/policy1/learner_stats/vf_loss",
    "info/learner/policy1/learner_stats/vf_explained_var",
    "info/learner/policy1/learner_stats/entropy",
    "info/learner/policy1/learner_stats/kl",
    "info/learner/policy1/learner_stats/grad_gnorm",
    "info/learner/policy1/learner_stats/cur_lr",
]

rows = list(csv.DictReader(open(PC)))
N = len(rows)
stride = max(1, N // 500)          # ~500 points per series
idx = list(range(0, N, stride))
if idx[-1] != N - 1:
    idx.append(N - 1)

def num(r, k):
    try:
        return round(float(r[k]), 6)
    except (KeyError, ValueError):
        return None

steps = [int(float(rows[i]["timesteps_total"])) for i in idx]
series = {}
for c in COLS:
    key = c.split("/")[-1] if c.startswith("info/") else c.replace("custom_metrics/", "cm:")
    series[key] = [num(rows[i], c) for i in idx]

out = {"steps": steps, "n_iters": N, "series": series}
open(os.path.join(HERE, "tb_data.json"), "w").write(json.dumps(out, separators=(",", ":")))
print("wrote tb_data.json:", len(idx), "points x", len(COLS), "series")
