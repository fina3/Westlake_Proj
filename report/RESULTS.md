# Social Homeostasis — Run Results

> **Superseded environment.** This run predates the solitude fix of 2026-07-28. Its
> solitude need decayed by a flat decrement, which admits no interior equilibrium, so
> the need sat on its floor for all 4000 iterations and contributed no reward gradient
> — the behavioural results below are driven by the social drive alone. The exact code
> and config are preserved at git tag `run/social_homeostasis_20260726`; the current
> environment is not the one these numbers came from, so do not compare directly.

- Run: `social_homeostasis_20260726 / PPO_2026-07-26_17-09-20`
- Iterations: 4000 / 4000  (16,000,000 timesteps)
- Final episode_reward_mean: +4.391 (peak +5.185 @ iter 688)

## Behavioural verdicts (n=200 rollouts)

- **Q1 isolation-dependent contact:** Spearman ρ=+0.969, p=2.3e-122 — PASS
- **Q2 need-gated withdrawal:** P(leave|satiated)=0.177 vs P(leave|needy)=0.000 over 9,604 needy steps — PASS

| isolation (d) | init need | latency | total contact | mean bout | end need |
|---|---|---|---|---|---|
| 0 | 0.10 | 49.5 | 32.2 | 8.6 | 0.212 |
| 1 | 0.40 | 3.9 | 57.1 | 13.7 | 0.215 |
| 3 | 0.73 | 3.8 | 88.4 | 22.2 | 0.182 |
| 5 | 0.88 | 4.2 | 101.5 | 25.8 | 0.179 |

---

# k_s sweep (slide 37) — one-drive environment

Varies the satiation rate `social_satiation_rate` over {.01, .005, .0025}, seed 101
per arm. Sheet: `report/liu_panels_ks_overlay/11_ks_sweep.png`.

**All three arms are read at `checkpoint_001420`, rollout seed 101.** This matters
more than it looks. `liu_figures.py` defaults to `find_best_checkpoint`
(max `episode_reward_mean`), and the control trained 4000 iterations against the
arms' 2000 — so it originally drew its best from twice the pool and landed at
`checkpoint_003500`. Restricting it to the arms' budget picks `checkpoint_001420`,
the same index as both arms. Do not compare these panels against any render at a
different checkpoint; the fit-quality result inverts.

| arm | iterations | timesteps | rendered at |
|---|---|---|---|
| k_s = 0.01 (control) | 4000 | 16,000,000 | checkpoint_001420 |
| k_s = 0.005 | 2000 | 8,000,000 | checkpoint_001420 |
| k_s = 0.0025 | 2000 | 8,000,000 | checkpoint_001420 |

## What holds

- **Contact rises monotonically as k_s falls.** Total contact by condition:
  39.4/63.4/87.4/99.0 → 73.0/113.3/152.8/175.4 → 115.4/179.0/252.9/285.2. This is
  the fixed point `f = build*(1 - N*) / (build*(1 - N*) + k_s)` predicting 0.138,
  0.242, 0.390. Robust to checkpoint — the control moved ~1.5 steps per condition
  when re-rendered.
- **Bouts get longer and fewer.** 5d mean bout 24.0 → 60.4 → 268.8; bout count
  4.15 → 2.93 → 1.12.
- **The h_g floor rises ~50% at k_s = 0.0025** (≈0.024 vs ≈0.016–0.017).
- **k_s = 0.0025 saturates at 5d.** 1.12 bouts/episode, mean bout 268.8 of 300
  steps, 64 initiation events against the control's 246, no fittable hazard bin.
  Predicted before the run: withdrawal only pays once `20*k_s*(2d + k_s)` exceeds
  the 0.01 movement cost. Edge of the usable range, not a bug.

## What does not hold

**Initiation fit quality does not improve monotonically with slower satiation.**
This was the original headline and it was partly an artefact of the checkpoint gap.

| condition | control | k_s=.005 | k_s=.0025 |
|---|---|---|---|
| 1d | 0.86 | 0.90 | 0.95 |
| 3d | **0.93** | 0.88 | 0.97 |
| 5d | **0.93** | 0.84 | saturated |

Only 1d still rises monotonically. At 3d and 5d the control fits better than
k_s = 0.005. Read at `checkpoint_003500` the control scored 0.74/0.86/0.88 and the
ordering looked clean; that was a property of that checkpoint, not of k_s = 0.01.

The mechanism argument for why slower satiation *should* clean up the fit — at
k_s = 0.01 the agent satiates in tens of steps and rebuilds at 0.002/step, so the
1d hazard bins as 0.183, 0, 0, 0.051, … , a limit cycle rather than a decay —
still describes the control's bin pattern. But it does not survive as a claim
about fit quality across arms at a matched checkpoint.

## Caveats

- **n = 1 seed per arm.** Matching the checkpoint pool removes the training-budget
  confound; it does not make this a replicated result. The four-seed pooled
  estimate exists only for the original baseline.
- The two arms trained half as long as the control in absolute terms. Matching the
  checkpoint index equalises the selection rule, not the total compute.
- k_s = 0.005 remains the defensible operating point for further work: it improves
  the 1d fit without saturating any condition.
