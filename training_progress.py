"""
training_progress.py  —  How far has the Cooperation training gotten?

Usage:
    conda activate marl
    cd ~/Desktop/MARL_Environment_Cooperation
    python training_progress.py                 # checks ./results/non_coop
    python training_progress.py results/coop     # or point at any results dir
"""
import csv, glob, os, subprocess, sys

TARGET_ITERS = 200  # change if you launched a different --train_iter
RESULTS_DIR = sys.argv[1] if len(sys.argv) > 1 else "results"

try:
    alive = bool(subprocess.check_output(["pgrep", "-f", "train.py"]).strip())
except subprocess.CalledProcessError:
    alive = False
print("Training process:", "RUNNING ✅" if alive else "not running (finished or stopped)")

csvs = glob.glob(f"{RESULTS_DIR}/**/progress.csv", recursive=True)
if not csvs:
    print(f"No progress.csv under {RESULTS_DIR}/ yet — warming up.")
    raise SystemExit
f = max(csvs, key=os.path.getmtime)
rows = list(csv.DictReader(open(f)))
if not rows:
    print("No completed iterations yet.")
    raise SystemExit

last = rows[-1]
it = int(last["training_iteration"]); secs = float(last["time_total_s"]); per = secs/it
print(f"Iterations : {it} / {TARGET_ITERS}  ({100*it/TARGET_ITERS:.0f}%)")
print(f"Elapsed    : {secs/60:.1f} min   ({per:.1f}s per iteration)")
if alive and it < TARGET_ITERS:
    print(f"ETA        : ~{(TARGET_ITERS-it)*per/60:.0f} min remaining")
try:
    print(f"reward now : {float(last['episode_reward_mean']):.1f}")
except Exception:
    pass
cks = sorted(glob.glob(f"{RESULTS_DIR}/**/checkpoint_*", recursive=True))
print(f"checkpoints: {len(cks)}")
