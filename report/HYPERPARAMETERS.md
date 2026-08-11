# Hyperparameters — what we run, what we inherited, what to change

Reference for anyone working on the social-homeostasis task. Written 2026-08-10
against `kb_var`. Companion to `RESULTS.md`, which covers findings rather than
settings.

**The one-line version:** almost every optimiser setting in this project is an
RLlib 2.2.0 default that nobody chose, three of them are questionable, and the
evidence for changing them is below. Nothing has been changed by default —
every change is an opt-in flag, because every run in `results/` predates this
document.

---

## 1. Where hyperparameters live

| Layer | File | Notes |
|---|---|---|
| Task / homeostasis rates | `current_config_xy.py` → `HOMEOSTASIS_CONFIG` | Written into `env_config`, so `params.json` records them |
| PPO optimiser | `current_config_xy.py` → `PPO_CONFIG` | Added 2026-08-10. Holds the inherited RLlib defaults verbatim |
| Overrides | `train.py` flags | All default to `None` = "use the config" |
| Network | `simple_rnn_v2_3_2.py` | Inherited from the Hong lab, **unmodified** |

Before 2026-08-10 `PPO_CONFIG` did not exist and the config set *none* of these
keys, so runs silently inherited RLlib's defaults and `params.json` recorded
nothing about the optimiser — a trial could not be described from its own
artefacts. Writing the defaults out explicitly changes no behaviour (verified,
§5) and makes every future run self-documenting.

## 2. Provenance — inherited vs chosen

This matters when deciding what is safe to touch. The fork point from
`hongw-lab/MARL_Environment_Cooperation` is commit `998b91b`.

**Inherited, unmodified:**
- The entire network (`simple_rnn_v2_3_2.py` is byte-identical to the fork point)
- Every PPO optimiser value, by omission — the inherited config never set them

**Ours:**
- `SocialHomeostasis_fullobs` (693 lines), all of `report/`, the test suite,
  `run_seeds.py`, the seed enforcement, the `--resume` fix

So the three questionable settings below were not chosen by this project. They
are also, for the same reason, shared with whatever else the lab has run on this
stack — **changing them is a comparability decision, not just a tuning one.**
Raise it with the lab before committing to a new default.

## 3. Complete inventory

### Network — `simple_rnn_v2_3_2.py`

Actor and critic are **not separate networks**. One shared recurrent trunk with
two linear heads:

```
obs (41) → nn.RNN(41 → 256, num_layers=1, nonlinearity='relu')  ┬→ action_branch: Linear(256 → 5)
             vanilla Elman RNN, not LSTM/GRU                     └→ value_branch:  Linear(256 → 1)
```

- **78,086 parameters per policy** (W_ih 10,496 · W_hh 65,536 · biases 512 ·
  actor 1,285 · critic 257)
- No pre-RNN encoder — `fc1` is commented out, obs enters the RNN raw
- `model.vf_share_layers=False` is **inert**; it governs RLlib's built-in nets,
  not a custom model. The trunk is shared unconditionally
- `max_seq_len=10` — BPTT truncated at 10 steps (RLlib's default is 20)
- Custom loss adds `0.01 · ‖W_hh‖` (the norm, not its square). This damps the
  spectral radius and is likely why an ungated ReLU recurrence is trainable here
- `get_initial_state` returns **two** 256-vectors; `forward_rnn` uses only the
  first. Vestigial LSTM leftover — harmless, but it rides along in every batch

Observation is 41-d after one-hot preprocessing: 4 × `Discrete(8)` (self0/1,
otheragent0/1) = 32, `Discrete(2)` in_contact = 2, and 7 scalar Boxes
(contact_duration, distance, gap_duration, rel0, rel1, social_need,
social_set_point) = 7. Actions `Discrete(5)`.

### Sampling ↔ update cadence

| Setting | Value | |
|---|---|---|
| `num_workers` | 0 | sampling on the local worker, no remote actors |
| `train_batch_size` | 4000 env steps | = **13.3 episodes** of 300 steps |
| episodes per condition per iteration | ~3.3 | 4 conditions, drawn per episode |
| `num_sgd_iter` | 30 epochs | over each collected batch |
| `sgd_minibatch_size` | 128 | → ~31 minibatches/epoch → **~930 gradient steps/iteration** |
| `batch_mode` | `truncate_episodes` | |
| `simple_optimizer` | resolves **True** | `PPOTorchPolicy` derives from `TorchPolicyV2`, not `TorchPolicy`, so the multi-GPU branch is skipped. Minibatches are over ≤10-step *sequences*, not independent transitions |

Multi-agent: 2 agents → 8000 agent steps sampled, but only `policy1` trains, so
its batch is 4000. A 4000-iteration run is 16M env steps.

### PPO optimisation

All inherited RLlib 2.2.0 defaults. **Bold = questionable, see §4.**

```
lr                  5e-05        lr_schedule       None
gamma               0.99         lambda            1.0     ← BOLD
clip_param          0.3          use_gae           True
kl_coeff            0.2          kl_target         0.01
vf_loss_coeff       1.0          vf_clip_param     10.0
entropy_coeff       0.0  ← BOLD  grad_clip         None
num_sgd_iter        30   ← BOLD  train_batch_size  4000
shuffle_sequences   True         observation_filter NoFilter
```

`vf_loss` is `mean(clamp((V(s) − target)², 0, 10.0))` — the clamp **saturates**,
so any sample with `|V − target| > 3.16` contributes *zero* value gradient. The
critic cannot learn from its worst errors. With `homeostatic_reward_scale=20`
and transient returns reaching 4–8, this bites where it matters most.

### Exploration

Social condition uses plain `StochasticSampling`. The ICM/Curiosity module
(`eta=1.5`, ICM `lr=1e-3`, `feature_dim=64`, inverse/forward nets `[256]` relu,
`beta=0.2`) is explicitly disabled for social — a novelty bonus at η=1.5 would
swamp a dense homeostatic signal of order 0.1/step. **Entropy is therefore the
only exploration mechanism in this task**, which makes `entropy_coeff=0.0`
consequential in a way it would not be for the cooperative conditions.

## 4. The evidence

All from `results/seeds_baseline_setpoint/seed_101` (4000 iterations) unless
noted. Reproduce with `report/extract_tb.py` or by reading `result.json`.

### 4a. Entropy collapses by iteration ~200

Starts at 1.598 (`ln 5` = 1.609, i.e. uniform) and falls to 0.039 by iteration
200, holding 0.05–0.07 for the remaining 3,800 iterations. **Exploration is
effectively off for 95% of training.**

### 4b. The critic stops having anything to predict

| phase | `vf_loss` median | `vf_explained_var` median | EV < 0 |
|---|---|---|---|
| iter 1–200 | 0.0533 | **+0.46** | 9% |
| iter 200–1000 | 0.0007 | −0.08 | 66% |
| iter 1000–4000 | 0.0003 | **−0.21** | 90% |

`vf_explained_var = max(−1, 1 − Var(y−ŷ)/Var(y))`. Negative means worse than
predicting the batch mean. Tiny loss *and* negative EV is only possible if
`Var(y)` is also tiny — and it is, for a structural reason:

**The reward telescopes.** `r_t = 20·(e_{t−1} − e_t) − movement_cost` with
`e = (N − 0.2)²`, so undiscounted `Σ r_t = 20·(e_0 − e_T) − Σ movement`. Episode
return is fixed almost entirely by initial and final need; the path is nearly
irrelevant. Reconstructing need trajectories from `rollouts.npz` contact rasters
(validated: simulated final need matches logged final need to 5 decimals) and
computing discounted returns over 72,000 timesteps:

| | Var(G) | sd | share of timesteps |
|---|---|---|---|
| all | 1.222 | 1.106 | — |
| t < 50 (transient) | 4.746 | 2.179 | 16.7% |
| **t ≥ 50 (steady state)** | **0.0078** | **0.088** | **83.3%** |

A **613× ratio**. Per condition in steady state, mean G is 0.0001 (1d) and
−0.0003 (3d). The critic is **accurate but uninformative** — those are different
failures, and the distinction matters: bootstrapping bias depends on absolute
accuracy, which is fine, so λ < 1 is safe here.

> **Worth stating in any writeup:** because the reward telescopes, the Liu-like
> bout structure in the panels is *emergent from the need dynamics* (satiation
> overshoot pushing the agent out of contact), not something the reward selects
> for. That is arguably a stronger result — but only if said explicitly.

### 4c. Useful learning ends around iteration 1000

Reward reaches ~3.3 by iteration 50, drifts to ~4.1 by iteration 1000, and from
1000→4000 every sample is within one sd of the mean (last-200 mean 4.06,
sd 0.33). **Roughly 75% of a 16M-timestep run buys nothing.**

This is the mechanism behind the checkpoint artefact documented in `RESULTS.md`:
`find_best_checkpoint` selecting across the plateau is **selecting on noise**.
Always match checkpoint *index* across sweep arms.

### 4d. The ReLU RNN does not explode

`grad_gnorm` peaks at 17.7 near iteration 20, then mean ~1.0 settling to ~0.4.
No sustained explosion — the `‖W_hh‖` penalty is doing its job. `grad_clip` is
a guard rail here, not a fix for an observed failure.

## 5. Recommended changes

Ordered by value per unit of risk. **None are active by default.**

| # | Change | Flag | Why |
|---|---|---|---|
| 1 | λ = 1.0 → **0.95** | `--gae_lambda 0.95` | Free. λ=1 is pure Monte Carlo; the only variance reduction is the baseline subtraction, and per §4b the baseline subtracts nothing. Critic accuracy is good, so bias cost is minimal |
| 2 | `entropy_coeff` 0.0 → **0.005** | `--entropy_coeff 0.005` | Stops the iteration-200 collapse (§4a). Range 0.003–0.01 |
| 3 | `num_sgd_iter` 30 → **15** | `--num_sgd_iter 15` | ~930 gradient steps on one 4k batch is aggressive and drives the collapse. Also halves iteration wall-clock |
| 4 | isolation draw → **cycle** | `--isolation_schedule cycle` | Same marginal distribution, but a 13-episode batch holds 3–4 of each condition instead of a multinomial draw that can omit one. Zero compute cost |
| 5 | `train_batch_size` 4000 → 8000–12000 | `--train_batch_size 8000` | **Last resort** — costs compute proportionally. Try #4 first |

Recommended first run:

```bash
conda activate marl
python train.py --condition SocialHomeostasis_fullobs \
    --seed 101 --train_iter 1500 --num_gpus 0 \
    --gae_lambda 0.95 --entropy_coeff 0.005 --num_sgd_iter 15 \
    --isolation_schedule cycle \
    --output_dir ./results/tuned_v1
```

1500 iterations, not 4000 — §4c says the extra 2500 are noise. Compare against
`results/seeds_baseline_setpoint/seed_101` at a **matched checkpoint index**.

**What to look for:** entropy still above ~0.3 at iteration 500;
`vf_explained_var` staying positive longer; reward plateau reached earlier or
higher. If entropy stays *too* high the hazard panels get noisier — 0.003 is the
conservative end.

### Not recommended without discussion

- **Changing a default in `PPO_CONFIG`.** It splits the corpus silently.
  `test_ppo_config_matches_the_inherited_rllib_defaults` will fail on purpose if
  someone does; update the test deliberately, in the same commit, with a note
- **Swapping the RNN for an LSTM/GRU.** The vanilla ReLU RNN is a deliberate
  neuroscience choice — fixed-point analysis, `evaluate_save_activation.py`.
  Trainability is not the only axis
- **Touching `social_build_rate_isolation`.** Protocol, not parameter. It
  defines what "1 day deprived" means and fixes the ladder
  0.200/0.464/0.759/0.892 that every hazard panel is read against. There is
  deliberately no CLI flag

### Open question worth an experiment

**Is the RNN doing anything?** The condition is `_fullobs` — `social_need`,
`social_set_point`, `contact_duration` and `gap_duration` are all handed to the
policy directly, so it never has to *integrate* history to know its need state.
That is also why `max_seq_len=10`, far shorter than any task timescale, does not
hurt. A feedforward MLP on the same 41-d observation may match it. Cheap
ablation, and it strengthens the work either way.

## 6. Verification

The explicit `PPO_CONFIG` is behaviour-preserving. Confirmed by running three
iterations at seed 101 with no flags and comparing to
`results/seeds_baseline_setpoint/seed_101`:

```
expected: -3.860, -4.135, -4.055
observed: -3.860, -4.135, -4.055     (kl and entropy match to 5 decimals)
```

Re-run that check after any edit to `PPO_CONFIG` or `get_config`:

```bash
python train.py --condition SocialHomeostasis_fullobs --seed 101 \
    --train_iter 3 --num_gpus 0 --output_dir ./results/_verify
```

Plus `pytest test_social_homeostasis.py` (52 tests), which covers the schedule,
the override plumbing, and the `--gae_lambda` → `"lambda"` rename — the one
place an override can silently no-op, since `lambda` cannot be an argparse dest.
