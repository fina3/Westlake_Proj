#!/bin/bash
# Progress of the multi-seed runs: iterations done, ETA, and current reward.
cd "$(dirname "$0")/.." || exit 1
printf "%-8s %8s %9s %14s %10s\n" seed iters pct reward_mean eta
for d in results/seeds/seed_*/; do
  s=$(basename "$d")
  f=$(find "$d" -name result.json 2>/dev/null | head -1)
  [ -z "$f" ] && { printf "%-8s %8s\n" "$s" "starting"; continue; }
  /Users/agata/miniconda3/envs/marl/bin/python - "$s" "$f" <<'PY'
import json, sys
s, f = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f) if l.strip()]
if not rows:
    print(f"{s:<8} {'starting':>8}"); raise SystemExit
last, n, target = rows[-1], len(rows), 4000
per = last["time_total_s"] / n
eta = (target - n) * per / 3600
print(f"{s:<8} {n:>8} {100*n/target:>8.1f}% {last['episode_reward_mean']:>14.1f} {eta:>9.1f}h")
PY
done
