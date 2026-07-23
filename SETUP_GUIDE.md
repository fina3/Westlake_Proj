# Setup & Run Guide — MARL Cooperation on a Mac (Apple Silicon)

A step-by-step guide to get this project training on an **Apple Silicon Mac** (M1/M2/M3/M4).
Everything runs on the **CPU** (this older Ray/RLlib version can't use Apple's GPU) — it works
fine, just slower than an NVIDIA GPU. No prior experience needed; just follow along in order.

> ⏱️ Total setup time: ~15–20 min (mostly downloads). You'll copy-paste commands into **Terminal**.

---

## 0. Open Terminal
Press `Cmd + Space`, type **Terminal**, press Enter. You'll paste commands here.
To check you're on Apple Silicon, run:
```bash
uname -m
```
It should print `arm64`. (If it says `x86_64`, you have an Intel Mac — this guide still works,
just skip any "Apple Silicon" notes.)

---

## 1. Install Miniconda (skip if you already have conda)
Check first:
```bash
conda --version
```
If that prints a version, skip to Step 2. Otherwise install it:
```bash
mkdir -p ~/miniconda3
curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh -o ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
~/miniconda3/bin/conda init bash zsh
```
**Close Terminal and open a new window** so conda activates. Verify with `conda --version`.

---

## 2. Download the code
```bash
cd ~/Desktop
git clone https://github.com/hongw-lab/MARL_Environment_Cooperation.git
cd MARL_Environment_Cooperation
```

---

## 3. Apply the one Mac fix
The code hardcodes an NVIDIA GPU in one spot, which Macs don't have. This one command
makes it use the CPU on Macs (and still use a GPU on machines that have one):
```bash
sed -i '' 's/torch.device("cuda:0")/torch.device("cuda:0" if torch.cuda.is_available() else "cpu")/' current_config_xy.py
```
✅ That's the only code change needed.

---

## 4. Create the environment & install packages
This creates an isolated Python environment named `marl` with the exact versions that work
on macOS. (The repo's default versions have known Mac issues — these are the fixed ones.)
```bash
conda create -y -n marl python=3.10
conda activate marl
```
You should now see `(marl)` at the start of your Terminal line. Now install everything:
```bash
pip install torch torchvision torchaudio
pip install "ray[rllib]==2.2.0"
pip install "numpy==1.23.5" "setuptools<81" "pydantic<2"
pip install "imageio-ffmpeg==0.4.9"
pip install tensorboard
```

**Why these exact versions (for the curious):**
- `numpy==1.23.5` — newer numpy breaks how gym saves random state (crashes training).
- `setuptools<81` — Ray 2.2 needs `pkg_resources`, removed in newer setuptools.
- `pydantic<2` — Ray 2.2 needs pydantic version 1.
- `torch ...` (no `+cu...`) — the Mac build; the repo's CUDA build doesn't exist for Mac.

---

## 5. Verify it works
```bash
python -c "import torch, ray, gym, numpy; print('OK — ray', ray.__version__, '| numpy', numpy.__version__)"
```
Expected: `OK — ray 2.2.0 | numpy 1.23.5` (a "Gym has been unmaintained…" warning above it is harmless).

---

## 6. Train the agents
Training has **two phases** — do them in order.

**IMPORTANT before every session:** activate the env and go to the folder first:
```bash
conda activate marl
cd ~/Desktop/MARL_Environment_Cooperation
```

### Phase 1 — Non-cooperative (agents learn to nose-poke on their own)
For a quick test run (~20 min on CPU), 200 iterations:
```bash
python train.py --gpu_id 0 --condition MultiAgentSing_fullobs \
    --output_dir ./results/non_coop --l2_curr 0.1 --train_iter 200 --resume False
```
For the full run the authors use (much longer), use their script instead:
```bash
bash train.sh non_coop results/non_coop
```

### Phase 2 — Cooperative (agents learn to poke *together*, building on Phase 1)
```bash
bash train.sh coop results/coop False results/non_coop
```
The `results/non_coop` at the end tells it to start from the Phase-1 result.

> Note: `--gpu_id 0` and `CUDA_VISIBLE_DEVICES` in the scripts are harmless on a Mac —
> the code automatically detects there's no NVIDIA GPU and switches to CPU. You'll see it
> print `No GPU available. Setting num_gpus to 0.` — that's expected and correct.

---

## 7. Watch the progress
**Option A — quick text status** (open a *second* Terminal, activate env + cd, then):
```bash
wc -l results/non_coop/*/*/progress.csv        # ~= iterations done
```

**Option B — graphs in a browser (TensorBoard):**
```bash
tensorboard --logdir ./results/ --port 6007
```
Then open **http://localhost:6007** in a browser. Leave that Terminal window open while viewing.
In TensorBoard, type `reward` in the filter box to see `episode_reward_mean` (should trend up),
or `ncorrect` to see the poke/cooperation metrics.

> **Two things that are normal, not errors:**
> - TensorBoard prints `TensorFlow installation not found - running with reduced feature set.`
>   Ignore it — this project uses PyTorch, not TensorFlow, and TensorBoard works fine without it.
> - If the page looks **empty**, it just means training hasn't produced data yet. Make sure a
>   training run (Step 6) is running or has run, then click the **↻ refresh icon** (top-right).

---

## 8. See the trained agents (after training)
Generate roll-out videos of the agents playing:
```bash
bash evaluate.sh gen_video results/coop coop
```
Videos are saved into the results folder. On a Mac, open them with:
```bash
open results/coop
```

---

## Troubleshooting
- **"conda: command not found"** → redo Step 1, and open a *new* Terminal window.
- **Yellow squiggles / "import could not be resolved" in VS Code** → not an error; point VS Code
  at the right Python: `Cmd+Shift+P` → "Python: Select Interpreter" → choose the one under
  `.../miniconda3/envs/marl/bin/python`.
- **Training reward is negative and low at first** → totally normal, especially in Phase 1.
  Coordination is hard; it climbs as it learns. Give it time / more iterations.
- **Want to stop training** → press `Ctrl+C` in its Terminal, or run `pkill -f train.py`.
  Checkpoints saved so far (every 10 iterations) are kept.

---

## What this project is (one paragraph)
Two AI agents on an 8×8 grid learn a **cooperative nose-poke task**: they only get rewarded
when they poke a target *at the same time* (within 2 steps of each other). Because that's too
hard to learn from scratch, training happens in two phases — first each agent learns to poke
**alone** (non-cooperative), then they learn to **synchronize** (cooperative). The agents' RNN
"brains" can then be analyzed like neural recordings. It's a computational-neuroscience study
of how coordinated social behavior emerges.
