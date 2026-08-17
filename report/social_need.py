"""The social need N itself, over an episode, replayed from the cached rollouts.

The panels have carried the need only as two scalars per episode - where it
started at reunion and where it stopped - and the training callbacks published
the same two. Neither says where N spent the episode, which is the quantity
slide 57 is about: a diminishing k_s is supposed to move the *mean* distance
from the set point, not the endpoints.

N is a deterministic function of the contact trace and the arm's constants:

    in contact   N <- N - k_s * exp(-c/K)          (c = satiation clock)
    near field   N <- N - k_s * exp(-c/K) * scale  (only if a radius is set)
    apart        N <- N + k_b * (N_max - N)
    always       N <- clip(N, N_min, N_max)

with the clock advancing exactly as in report/contact_memory.py. So it replays
from rollouts.npz with no new episodes, like the clock does - and unlike the
clock it can be checked, because the env's own final N is cached per episode.
need_table reports that check as max_final_err; anything above ~1e-9 means the
replay and the env have drifted apart and the series should not be trusted.

Alignment: update_homeostatic_state() runs before record_step_metrics() in
step(), so contact[t] and the env's need[t] are both post-update at step t, and
the replay reproduces the env's own history index for index.

    conda activate marl && python report/social_need.py
"""

import glob
import json
import os

import numpy as np

CONDS = ["0d", "1d", "3d", "5d"]

DEFAULTS = {
    "social_satiation_rate": 0.01,
    "social_satiation_decay_scale": None,
    "social_satiation_recovery_scale": None,
    "social_build_rate_reunion": 0.002,
    "social_need_min": 0.0,
    "social_need_max": 1.0,
    "social_set_point": 0.2,
    "social_near_field_radius": None,
    "social_near_satiation_scale": 1.0 / 3.0,
}


def run_constants(panel_dir):
    """The env_config the panelled checkpoint was trained under.

    Same provenance rule as contact_memory: read from the trial's params.json
    via the checkpoint in summary.json, so an arm can never be replayed under
    another arm's constants.
    """
    with open(os.path.join(panel_dir, "summary.json")) as fh:
        checkpoint = json.load(fh)["checkpoint"]
    trial = os.path.dirname(checkpoint)
    hits = glob.glob(os.path.join(trial, "params.json")) or glob.glob(
        os.path.join(os.path.dirname(trial), "*", "params.json")
    )
    env_config = json.load(open(hits[0])).get("env_config", {}) if hits else {}
    return {k: env_config.get(k, v) for k, v in DEFAULTS.items()}


def need_trace(contact, distance, initial_need, c):
    """Replay N along one episode. Returns the post-update need per step."""
    k_s = c["social_satiation_rate"]
    K = c["social_satiation_decay_scale"]
    R = c["social_satiation_recovery_scale"]
    k_b = c["social_build_rate_reunion"]
    lo, hi = c["social_need_min"], c["social_need_max"]
    radius = c["social_near_field_radius"]
    near_scale = c["social_near_satiation_scale"]
    rho = 0.0 if R is None else float(np.exp(-1.0 / R))

    need = float(initial_need)
    clock = 0.0
    out = np.empty(len(contact), dtype=float)
    for t, in_contact in enumerate(contact):
        rate = k_s if K is None else k_s * float(np.exp(-clock / K))
        if in_contact:
            need -= rate
            clock += 1.0
        elif radius is not None and 0 < distance[t] <= radius:
            # The near band pays the same decayed rate the env pays it: the
            # env reads effective_satiation_rate() here too, and with a
            # recovering clock that is not necessarily the undecayed one.
            need -= rate * near_scale
            clock *= rho
        else:
            need += k_b * (hi - need)
            clock *= rho
        need = float(np.clip(need, lo, hi))
        out[t] = need
    return out


def need_table(panel_dir):
    """Per condition: mean N over time, its episode mean, and the env check."""
    c = run_constants(panel_dir)
    z = np.load(os.path.join(panel_dir, "rollouts.npz"))
    table = {}
    for cond in CONDS:
        key = cond.rstrip("d")
        contacts = z[f"contact_{key}"].astype(bool)
        distances = z[f"distance_{key}"]
        initial = z[f"initial_social_need_{key}"]
        final = z[f"final_social_need_{key}"]

        traces = np.stack(
            [
                need_trace(contacts[i], distances[i], initial[i], c)
                for i in range(contacts.shape[0])
            ]
        )
        table[cond] = dict(
            need=traces.mean(axis=0),
            # The score: mean N over every step of every episode in the
            # condition, and its distance from the set point, which is what
            # the reward is actually paid on.
            mean_need=float(traces.mean()),
            mean_abs_error=float(np.abs(traces - c["social_set_point"]).mean()),
            final_need=float(final.mean()),
            initial_need=float(initial.mean()),
            max_final_err=float(np.abs(traces[:, -1] - final).max()),
            set_point=c["social_set_point"],
            k_s=c["social_satiation_rate"],
            K=c["social_satiation_decay_scale"],
            R=c["social_satiation_recovery_scale"],
            k_b=c["social_build_rate_reunion"],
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
    print("mean social need, 5d condition (set point in brackets)")
    print("%-17s %6s %6s %10s %10s %10s %12s"
          % ("arm", "K", "R", "mean N", "|N-sp|", "final N", "replay err"))
    for name, d in RUNS:
        if not os.path.exists(os.path.join(d, "rollouts.npz")):
            continue
        t = need_table(d)["5d"]
        print("%-17s %6s %6s %10.4f %10.4f %10.4f %12.2e"
              % (name,
                 "-" if t["K"] is None else f"{t['K']:g}",
                 "-" if t["R"] is None else f"{t['R']:g}",
                 t["mean_need"], t["mean_abs_error"], t["final_need"],
                 t["max_final_err"]))


if __name__ == "__main__":
    main()
