"""The satiation clock - the decaying memory of recent contact - over an episode.

c_t is the state the decaying k_s actually reads:

    in contact   c_t = c_{t-1} + 1
    apart        c_t = rho * c_{t-1},     rho = exp(-1/R)
    rate         k_s,eff = k_s * exp(-c/K)   (read before c advances)

so c_t = sum_s x_s rho^G(s,t), a leaky integrator of contact discounted once
per step spent apart, and R = None (rho = 0) collapses it to the current bout
length. Nothing about it is recorded during a rollout, but it is a
deterministic function of the contact trace, so it can be replayed exactly from
the cached rollouts.npz rather than re-running any episodes.

K and R are read from the trial's params.json via the checkpoint the panels
were rendered from, so a run always describes itself and an arm can never be
replayed under another arm's constants.

The contact trace is recorded at the top of the rollout loop, i.e. the state
the policy acted on, which is the contact resolved by the previous step. The
replayed clock therefore matches the env's own by one index - irrelevant for
the episode-scale means below, worth knowing before comparing single steps.

    conda activate marl && python report/contact_memory.py
"""

import glob
import json
import os

import numpy as np

CONDS = ["0d", "1d", "3d", "5d"]


def run_constants(panel_dir):
    """(k_s, K, R) the panelled checkpoint was trained under."""
    with open(os.path.join(panel_dir, "summary.json")) as fh:
        checkpoint = json.load(fh)["checkpoint"]
    trial = os.path.dirname(checkpoint)
    hits = glob.glob(os.path.join(trial, "params.json")) or glob.glob(
        os.path.join(os.path.dirname(trial), "*", "params.json")
    )
    if not hits:
        return 0.01, None, None
    env_config = json.load(open(hits[0])).get("env_config", {})
    return (
        env_config.get("social_satiation_rate", 0.01),
        env_config.get("social_satiation_decay_scale", None),
        env_config.get("social_satiation_recovery_scale", None),
    )


def clock_trace(contact, R):
    """Replay c_t along one episode's contact trace."""
    rho = 0.0 if R is None else float(np.exp(-1.0 / R))
    c = 0.0
    out = np.empty(len(contact), dtype=float)
    for t, in_contact in enumerate(contact):
        out[t] = c
        c = c + 1.0 if in_contact else rho * c
    return out


def memory_table(panel_dir):
    """Per condition: mean clock and mean retained rate fraction over time."""
    k_s, K, R = run_constants(panel_dir)
    z = np.load(os.path.join(panel_dir, "rollouts.npz"))
    table = {}
    for cond in CONDS:
        traces = z[f"contact_{cond.rstrip('d')}"].astype(bool)
        clocks = np.stack([clock_trace(ep, R) for ep in traces])
        frac = np.ones_like(clocks) if K is None else np.exp(-clocks / K)
        table[cond] = dict(
            clock=clocks.mean(axis=0),
            rate_frac=frac.mean(axis=0),
            # Averaged over contact steps only: what the agent actually
            # satiates at when it is satiating, which is the number the
            # flicker is chosen to protect.
            rate_frac_in_contact=float(frac[traces].mean()) if traces.any() else float("nan"),
            peak_clock=float(clocks.max()),
            k_s=k_s, K=K, R=R,
        )
    return table


RUNS = [
    ("control (flat)", "report/liu_panels_setpoint_seed_101"),
    ("K=25 R=none", "report/liu_panels_K_25"),
    ("K=50 R=none", "report/liu_panels_K_50"),
    ("K=100 R=none", "report/liu_panels_K_100"),
    ("K=25 R=5", "report/liu_panels_R_5"),
    ("K=25 R=25", "report/liu_panels_R_25"),
    ("K=25 R=25 @1950", "report/liu_panels_R_25_ckpt1950"),
]


def main():
    print("satiation clock and retained rate, 5d condition")
    print("%-17s %6s %6s %10s %10s %12s"
          % ("arm", "K", "R", "peak c", "mean c", "rate in contact"))
    for name, d in RUNS:
        if not os.path.exists(os.path.join(d, "rollouts.npz")):
            continue
        t = memory_table(d)["5d"]
        print("%-17s %6s %6s %10.1f %10.1f %11.0f%%"
              % (name,
                 "-" if t["K"] is None else f"{t['K']:g}",
                 "-" if t["R"] is None else f"{t['R']:g}",
                 t["peak_clock"], t["clock"].mean(),
                 100 * t["rate_frac_in_contact"]))


if __name__ == "__main__":
    main()
