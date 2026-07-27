"""Rate sweep: is there ANY parameter set that makes solitude_need orbit 0.1?

Solitude is coupled to the contact schedule, which social regulation drives.
So we must re-run the scripted approach_and_leave policy for every
social_satiation_rate (it changes when the agent leaves), then score how much
of each episode solitude spends within +/-0.05 of its 0.1 set point, averaged
across isolation conditions. No training.

    conda activate marl && python report/sweep_solitude.py
"""
import itertools
import numpy as np
from current_config_xy import HOMEOSTASIS_CONFIG, SOCIAL_EPISODE_LENGTH
from MultiAgentSync_fullobs_samefield_randnose_xycoords import (
    ISOLATION_CONDITIONS, SocialHomeostasis_fullobs,
)
from check_homeostasis_dynamics import approach_and_leave, force_condition, STAY

SP, LO, HI = 0.1, 0.05, 0.15          # set point and in-band window
INIT = 0.1                            # start solitude at its set point

SATIATION = [0.004, 0.006, 0.008, 0.010]
BUILD     = [0.002, 0.004, 0.006, 0.008, 0.010]
RECOVERY  = [0.002, 0.004, 0.006]


def episode_solitude(env, cond):
    env.reset()
    force_condition(env, cond)
    env.agent1_pos = [0, 0]
    env.solitude_need = INIT
    traj = []
    while True:
        a = approach_and_leave(env)
        _, _, dones, _ = env.step({"agent1": a, "agent2": STAY})
        traj.append(env.solitude_need)
        if dones["__all__"]:
            break
    return np.array(traj)


def score(env, sat, build, rec):
    env.social_satiation_rate = sat
    env.solitude_build_rate = build
    env.solitude_recovery_rate = rec
    per_cond_band, per_cond_mean = [], []
    for cond in ISOLATION_CONDITIONS:
        t = episode_solitude(env, cond)
        per_cond_band.append(float(np.mean((t >= LO) & (t <= HI))))
        per_cond_mean.append(float(t.mean()))
    return np.mean(per_cond_band), per_cond_band, per_cond_mean


if __name__ == "__main__":
    cfg = {"height": 8, "width": 8, "ts": SOCIAL_EPISODE_LENGTH}
    cfg.update(HOMEOSTASIS_CONFIG)
    env = SocialHomeostasis_fullobs(config=cfg)
    print(f"scoring = mean fraction of episode with solitude in [{LO},{HI}] "
          f"across isolation {ISOLATION_CONDITIONS}; init solitude = {INIT}")

    # baseline = current model params
    b_sat = HOMEOSTASIS_CONFIG["social_satiation_rate"]
    b_bld = HOMEOSTASIS_CONFIG["solitude_build_rate"]
    b_rec = HOMEOSTASIS_CONFIG["solitude_recovery_rate"]
    base_s, base_band, _ = score(env, b_sat, b_bld, b_rec)
    print(f"\nCURRENT params (sat={b_sat}, build={b_bld}, rec={b_rec}): "
          f"score={base_s*100:.0f}%  per-cond={[f'{x*100:.0f}%' for x in base_band]}")

    results = []
    for sat, build, rec in itertools.product(SATIATION, BUILD, RECOVERY):
        s, band, mean = score(env, sat, build, rec)
        results.append((s, sat, build, rec, band, mean))
    results.sort(reverse=True)

    print(f"\nswept {len(results)} combinations. TOP 10:")
    print(f"  {'score':>6} {'sat':>6} {'build':>6} {'rec':>5}   "
          f"{'% in-band per condition (0/1/3/5 d)':>36}   {'mean solitude per cond':>26}")
    for s, sat, build, rec, band, mean in results[:10]:
        bstr = " ".join(f"{x*100:>3.0f}" for x in band)
        mstr = " ".join(f"{x:>5.2f}" for x in mean)
        print(f"  {s*100:>5.0f}% {sat:>6.3f} {build:>6.3f} {rec:>5.3f}   [{bstr}]%   [{mstr}]")

    best = results[0]
    print(f"\nBEST: sat={best[1]}, build={best[2]}, rec={best[3]} -> {best[0]*100:.0f}% in-band")
    print("(0d is structurally hard: little contact -> solitude drains regardless.)")
