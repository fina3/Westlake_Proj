"""Export the (isolation, total_contact) pairs behind the Q1 Spearman number,
so it can be reproduced by hand / in Excel. Also computes Spearman three ways
to show they agree.

    conda activate marl && python report/export_spearman.py
"""
import csv, os
import numpy as np
import ray
from ray.rllib.agents.ppo import PPOTrainer
from types import SimpleNamespace
from current_config_xy import get_config
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS, SocialHomeostasis_fullobs,
)
from analyze_social_policy import run_episode, find_best_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(os.path.dirname(HERE),
                    "results/social_homeostasis_20260726/PPO_2026-07-26_17-09-20")
EPISODES = 50

args = SimpleNamespace(gpu_id="0", num_gpus=0, condition="SocialHomeostasis_fullobs",
                       l2_curr=0.1, l2_inp=0, coop_window=2,
                       randomize_loc=True, randomize_miss=False)

ray.init(log_to_driver=False, ignore_reinit_error=True)
config, env_config = get_config(args)
env = SocialHomeostasis_fullobs(config=env_config)
agent = PPOTrainer(config=config)
agent.restore(find_best_checkpoint(CKPT))

pairs = []
for cond in ISOLATION_CONDITIONS:
    for _ in range(EPISODES):
        m = run_episode(env, agent, cond)
        pairs.append((cond, float(m["total_contact_duration"])))

# ---- write CSV for Excel ----
csv_path = os.path.join(HERE, "spearman_data.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["isolation_days", "total_contact"])
    w.writerows(pairs)

x = np.array([p[0] for p in pairs], float)
y = np.array([p[1] for p in pairs], float)
n = len(x)

def avg_rank(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and a[order[j]] == a[order[i]]:
            j += 1
        avg = (i + j - 1) / 2 + 1  # average of ranks i+1..j (1-based)
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks

rx, ry = avg_rank(x), avg_rank(y)

# Method 1: Pearson correlation of the average ranks (the correct, tie-safe way)
pearson_on_ranks = np.corrcoef(rx, ry)[0, 1]

# Method 2: the schoolbook d^2 shortcut (only exact with NO ties)
d = rx - ry
rho_shortcut = 1 - 6 * np.sum(d**2) / (n * (n**2 - 1))

# Method 3: scipy, for reference
from scipy.stats import spearmanr
rho_scipy, p = spearmanr(x, y)

print(f"\nwrote {csv_path}  ({n} rows)")
print(f"Spearman (Pearson-on-ranks, tie-safe) = {pearson_on_ranks:+.4f}")
print(f"Spearman (d^2 shortcut, ignores ties) = {rho_shortcut:+.4f}")
print(f"Spearman (scipy)                       = {rho_scipy:+.4f}  p = {p:.2e}")
print("\ncondition means (for the quick 4-point check):")
for c in ISOLATION_CONDITIONS:
    print(f"  {c}d -> mean total_contact = {y[x==c].mean():.1f}")
