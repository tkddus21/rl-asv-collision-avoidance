#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
b=a2c_ocean_calm_discrete_encounter_600k
python docs/eval_encounters.py --config configs/$b.yaml --seed 0 --seed-start 2000 --n-episodes 100 --workers 8 --json results/tuning/r11/${b}_s0_e2000.json > results/tuning/r11/${b}_s0_e2000.md 2>&1
sleep 60
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
n=dqn_ocean_calm_encounter_wide_roles_stoppen_600k
for sd in 1 2; do for st in 1000 2000; do python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start $st --n-episodes 100 --workers 10 --json results/tuning/r11/${n}_s${sd}_e$st.json > results/tuning/r11/${n}_s${sd}_e$st.md 2>&1; done; done
echo done > results/tuning/r11/done
