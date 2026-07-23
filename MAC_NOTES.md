# Running MARL_Environment_Cooperation on macOS (Apple Silicon)

Verified working on macOS arm64 using the existing **`marl` conda env** (Python 3.10)
that was set up for the Chase repo. That env already solves the hard macOS problems
(Ray 2.2 + gym 0.23.1 + numpy 1.23.5 pickling), which is exactly the compatibility
issue this repo's README warns about.

## Environment
Use the existing conda env (do NOT follow the README's `venv` step — the conda env
already has compatible versions):

```bash
conda activate marl
cd ~/Desktop/MARL_Environment_Cooperation
```

Two extra packages were added to `marl` for this repo:
- `imageio-ffmpeg==0.4.9`  (for evaluation video generation)
- `pydantic<2`             (Ray 2.2 needs pydantic 1.x)

## The one code change for Mac
`current_config_xy.py` line ~94 hardcoded a CUDA device:
```python
"device": torch.device("cuda:0"),                                   # original
"device": torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),  # mac-safe
```
This makes it use the CPU on Macs (no NVIDIA GPU) and keeps CUDA on GPU machines.
`train.py` already auto-sets `num_gpus=0` when CUDA is absent, so no other change needed.

## Training (works as the README describes)
The `train.sh` script's `CUDA_VISIBLE_DEVICES=0` / `--gpu_id 0` are harmless on Mac
(train.py falls back to CPU automatically). Default is 4000 iterations — long on CPU.

Non-cooperative phase (train this first):
```bash
bash train.sh non_coop results/non_coop
```

Cooperative phase (builds on the non-coop result):
```bash
bash train.sh coop results/coop False results/non_coop
```

For a quick test instead of the full 4000 iters, call train.py directly:
```bash
python train.py --gpu_id 0 --condition MultiAgentSing_fullobs \
    --output_dir ./results/test --l2_curr 0.1 --train_iter 20 --resume False
```

## Evaluation (after training)
```bash
bash evaluate.sh gen_video      results/coop coop     # roll-out videos
bash evaluate.sh save_metrics   results/coop coop     # cooperation vs chance
bash evaluate.sh save_activations results/coop coop   # neuron activations
```

## Notes
- Runs on CPU (RLlib 2.2 doesn't use Apple's Metal GPU). Slower than a CUDA GPU but works.
- Checkpoints are saved every 10 iterations by default.
