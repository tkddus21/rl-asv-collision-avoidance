#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while [ ! -f results/tuning/r6/done ]; do sleep 15; done
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
for sd in 1 2; do n=a2c_ocean_calm_discrete_encounter_a_rep5_600k
 python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r5/${n}_s$sd.json > results/tuning/r5/${n}_s$sd.md 2>&1; done
echo done > results/tuning/r5/doneb
