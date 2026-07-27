"""Probe: does solitude_need orbit its 0.1 set point under the ideal policy?

Runs the scripted approach_and_leave policy (which keys only off SOCIAL need,
so the contact pattern is identical across scenarios) and reports how
solitude_need behaves for the current params vs candidate fixes. No training.

    conda activate marl && python report/probe_solitude.py
"""
import numpy as np
from current_config_xy import HOMEOSTASIS_CONFIG, SOCIAL_EPISODE_LENGTH
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS, SocialHomeostasis_fullobs,
)
from check_homeostasis_dynamics import approach_and_leave, force_condition, STAY

SP = 0.1  # solitude set point

def run(env, init, build):
    """One episode per isolation condition; return per-condition solitude stats."""
    out = []
    for cond in ISOLATION_CONDITIONS:
        env.reset()
        force_condition(env, cond)
        env.agent1_pos = [0, 0]
        env.solitude_need = float(init)
        env.solitude_build_rate = build
        traj = []
        while True:
            a = approach_and_leave(env)
            _, _, dones, _ = env.step({"agent1": a, "agent2": STAY})
            traj.append(env.solitude_need)
            if dones["__all__"]:
                break
        traj = np.array(traj)
        in_band = np.mean((traj >= 0.05) & (traj <= 0.15))  # within ±0.05 of 0.1
        out.append((cond, traj.mean(), traj.min(), traj.max(), traj[-1], in_band))
    return out

def show(label, rows):
    print(f"\n{label}")
    print(f"  {'isol':>4} {'mean':>7} {'min':>7} {'max':>7} {'final':>7} {'% near 0.1':>11}")
    for cond, m, lo, hi, fin, band in rows:
        print(f"  {cond:>4}d {m:>7.3f} {lo:>7.3f} {hi:>7.3f} {fin:>7.3f} {band*100:>10.0f}%")

if __name__ == "__main__":
    cfg = {"height": 8, "width": 8, "ts": SOCIAL_EPISODE_LENGTH}
    cfg.update(HOMEOSTASIS_CONFIG)
    env = SocialHomeostasis_fullobs(config=cfg)
    print(f"solitude set point = {SP} | recovery rate = {env.solitude_recovery_rate} "
          f"| episode = {SOCIAL_EPISODE_LENGTH} steps")
    print("target: solitude should spend most of the episode NEAR 0.1 (high '% near 0.1').")

    show("BEFORE  (init=0.0,  build=0.002)  — current model", run(env, 0.0, 0.002))
    show("FIX-a   (init=0.1,  build=0.005)",                  run(env, 0.1, 0.005))
    show("FIX-b   (init=0.1,  build=0.010)",                  run(env, 0.1, 0.010))
