"""Generate the social-homeostasis briefing figures and a results summary.

    conda activate marl && python report/make_figures.py

Reads the training log (progress.csv) for the learning curves and embeds the
behavioural aggregates from the n=200 evaluation (analyze_social_policy.py,
--episodes 50 over the 4 isolation conditions, checkpoint_001320). Writes:

    report/fig_training.png    reward + need-regulation over training
    report/fig_behavior.png    the two mouse-like signatures
    report/RESULTS.md          machine-readable summary of the run
"""

import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SET_POINT = 0.2

# ---- behavioural aggregates from analyze_social_policy.py (n=200, ckpt 1320) ----
BEHAVIOR = {
    "isolation_days": [0, 1, 3, 5],
    "initial_need": [0.10, 0.40, 0.73, 0.88],
    "latency": [49.5, 3.9, 3.8, 4.2],
    "total_contact": [32.2, 57.1, 88.4, 101.5],
    "mean_bout": [8.6, 13.7, 22.2, 25.8],
    "end_need": [0.212, 0.215, 0.182, 0.179],
    "p_leave_satiated": [0.191, 0.177, 0.178, 0.165],
    "p_leave_needy": [0.0, 0.0, 0.0, 0.0],
    "spearman_rho": 0.969,
    "spearman_p": 2.3e-122,
    "n_episodes": 200,
    "pooled_p_leave_satiated": 0.177,
    "pooled_p_leave_needy": 0.000,
    "n_satiated_steps": 4282,
    "n_needy_steps": 9604,
    "mean_need_at_departure": 0.147,
}

C_MAIN = "#2A6F97"   # primary
C_ACC = "#E4572E"    # accent / reference
C_MUTE = "#8D99AE"   # secondary
C_BAND = "#BcccDC"


def load_progress():
    hits = glob.glob(
        os.path.join(ROOT, "results", "social_homeostasis_20260726", "**", "progress.csv"),
        recursive=True,
    )
    rows = list(csv.DictReader(open(hits[0])))

    def col(k):
        out = []
        for r in rows:
            try:
                out.append(float(r[k]))
            except (KeyError, ValueError):
                out.append(float("nan"))
        return out

    return {
        "iter": col("training_iteration"),
        "ts": col("timesteps_total"),
        "reward_mean": col("episode_reward_mean"),
        "reward_min": col("episode_reward_min"),
        "reward_max": col("episode_reward_max"),
        "need_mean": col("custom_metrics/final_social_need_mean"),
        "need_max": col("custom_metrics/final_social_need_max"),
    }


def fig_training(p):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.fill_between(p["iter"], p["reward_min"], p["reward_max"],
                     color=C_BAND, alpha=0.5, label="min–max range")
    ax1.plot(p["iter"], p["reward_mean"], color=C_MAIN, lw=1.3, label="mean")
    ax1.axhline(0, color=C_MUTE, lw=0.8, ls=":")
    ax1.set_title("Learning curve — episode return", fontweight="bold")
    ax1.set_xlabel("training iteration")
    ax1.set_ylabel("episode reward")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    x = p["ts"]
    if any(v == v for v in p["need_mean"]):
        ax2.plot(x, p["need_max"], color=C_MUTE, lw=1.0, label="worst episode (max)")
        ax2.plot(x, p["need_mean"], color=C_MAIN, lw=1.3, label="typical episode (mean)")
    ax2.axhline(SET_POINT, color=C_ACC, lw=1.2, ls="--", label=f"set point = {SET_POINT}")
    ax2.set_title("Need regulation — social need at episode end", fontweight="bold")
    ax2.set_xlabel("environment timesteps")
    ax2.set_ylabel("final social need")
    ax2.set_ylim(0, 1.0)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(HERE, "fig_training.png")
    fig.savefig(out, dpi=150)
    return out


def fig_behavior(b):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    iso = b["isolation_days"]
    xlabels = [str(d) for d in iso]

    # Panel 1: total contact vs isolation (the rebound)
    ax = axes[0]
    ax.bar(xlabels, b["total_contact"], color=C_MAIN)
    ax.set_title("Q1 — isolation-dependent contact", fontweight="bold")
    ax.set_xlabel("prior isolation (days)")
    ax.set_ylabel("total contact (steps / episode)")
    ax.text(0.03, 0.95,
            f"Spearman ρ = +{b['spearman_rho']:.3f}\np = {b['spearman_p']:.0e}  (n={b['n_episodes']})",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="white", ec=C_MUTE, alpha=0.9))

    # Panel 2: latency to first contact (approach urgency)
    ax = axes[1]
    ax.bar(xlabels, b["latency"], color=C_MUTE)
    ax.set_title("Approach urgency — latency", fontweight="bold")
    ax.set_xlabel("prior isolation (days)")
    ax.set_ylabel("steps to first contact")

    # Panel 3: withdrawal is need-gated
    ax = axes[2]
    ax.bar(["satiated", "still needy"],
           [b["pooled_p_leave_satiated"], b["pooled_p_leave_needy"]],
           color=[C_MAIN, C_ACC])
    ax.set_title("Q2 — withdraw only once satiated", fontweight="bold")
    ax.set_ylabel("P(leave next step)")
    ax.set_ylim(0, 0.25)
    ax.text(0.5, 0.90,
            f"needy in-contact steps: {b['n_needy_steps']:,}\n→ P(leave) = 0.000",
            transform=ax.transAxes, va="top", ha="center", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="white", ec=C_MUTE, alpha=0.9))

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(HERE, "fig_behavior.png")
    fig.savefig(out, dpi=150)
    return out


def write_results(p, b):
    finite = [(i, r) for i, r in zip(p["iter"], p["reward_mean"]) if r == r]
    final_iter, final_reward = finite[-1]
    peak_iter, peak_reward = max(finite, key=lambda t: t[1])
    summary = {
        "run": "social_homeostasis_20260726 / PPO_2026-07-26_17-09-20",
        "iterations": int(final_iter),
        "timesteps": int(max(v for v in p["ts"] if v == v)),
        "final_reward_mean": round(final_reward, 3),
        "peak_reward_mean": round(peak_reward, 3),
        "peak_iter": int(peak_iter),
        "behavior": b,
    }
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("# Social Homeostasis — Run Results\n\n")
        f.write(f"- Run: `{summary['run']}`\n")
        f.write(f"- Iterations: {summary['iterations']} / 4000  "
                f"({summary['timesteps']:,} timesteps)\n")
        f.write(f"- Final episode_reward_mean: {summary['final_reward_mean']:+.3f} "
                f"(peak {summary['peak_reward_mean']:+.3f} @ iter {summary['peak_iter']})\n\n")
        f.write("## Behavioural verdicts (n=200 rollouts)\n\n")
        f.write(f"- **Q1 isolation-dependent contact:** Spearman ρ=+{b['spearman_rho']:.3f}, "
                f"p={b['spearman_p']:.1e} — PASS\n")
        f.write(f"- **Q2 need-gated withdrawal:** P(leave|satiated)={b['pooled_p_leave_satiated']:.3f} "
                f"vs P(leave|needy)={b['pooled_p_leave_needy']:.3f} "
                f"over {b['n_needy_steps']:,} needy steps — PASS\n\n")
        f.write("| isolation (d) | init need | latency | total contact | mean bout | end need |\n")
        f.write("|---|---|---|---|---|---|\n")
        for i, d in enumerate(b["isolation_days"]):
            f.write(f"| {d} | {b['initial_need'][i]:.2f} | {b['latency'][i]:.1f} | "
                    f"{b['total_contact'][i]:.1f} | {b['mean_bout'][i]:.1f} | "
                    f"{b['end_need'][i]:.3f} |\n")
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    p = load_progress()
    b = BEHAVIOR
    print("wrote", fig_training(p))
    print("wrote", fig_behavior(b))
    s = write_results(p, b)
    print("wrote", os.path.join(HERE, "RESULTS.md"))
    print(json.dumps({k: v for k, v in s.items() if k != "behavior"}, indent=2))
