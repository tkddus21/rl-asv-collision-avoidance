#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r8
for arm in g_side1 g_explore; do for sd in 0 1; do n=dqn_ocean_calm_encounter_${arm}_600k
 python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r8/${n}_s$sd.json > results/tuning/r8/${n}_s$sd.md 2>&1
done; done
echo done > results/tuning/r8/done
