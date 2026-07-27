# Social Homeostasis — Run Results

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
