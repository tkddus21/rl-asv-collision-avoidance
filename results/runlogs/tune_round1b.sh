#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
while [ ! -f results/tuning/r1/done ]; do sleep 15; done
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
for a in dqn_ocean_calm a2c_ocean_calm_discrete; do
  E=configs/${a}_encounter_plain_600k.yaml
  python docs/eval_encounters.py --config $E --seed 0 --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r1/${a}_encounter_plain_600k.json > results/tuning/r1/${a}_encounter_plain_600k.md 2>&1
  python docs/eval_encounters.py --config configs/${a}_600k.yaml --env-config $E --seed 0 --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r1/${a}_orig_600k.json > results/tuning/r1/${a}_orig_600k.md 2>&1
done
echo done > results/tuning/r1/doneb
