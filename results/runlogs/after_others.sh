#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
while pgrep -f "src.train --config configs/.*_encounter_600k.yaml" >/dev/null; do sleep 15; done
for n in a2c_ocean_calm a2c_ocean_calm_discrete ppo_ocean_calm ppo_ocean_calm_discrete sarsa_ocean_calm; do
  python docs/eval_encounters.py --config configs/${n}_encounter_600k.yaml --seed 0 --n-episodes 100 --workers 10 > results/runlogs/eval_${n}_s0.md 2>&1
done
echo done > results/runlogs/after_others.done
