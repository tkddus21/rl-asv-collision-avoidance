#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r6
ev(){ n=$1; sd=$2; python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r6/${n}_s$sd.json > results/tuning/r6/${n}_s$sd.md 2>&1; }
for sd in 0 1; do ev dqn_ocean_calm_encounter_f_side_600k $sd; ev dqn_ocean_calm_encounter_f_side_rep5_600k $sd; ev a2c_ocean_calm_discrete_encounter_a_side_600k $sd; done
ev dqn_ocean_calm_encounter_f_side_stoppen_600k 0
{ echo "## dqn"; python docs/check_criteria.py results/tuning/r1new/dqn_ocean_calm_encounter_600k.json $(ls results/tuning/r6/dqn_*.json)
  echo "## a2cd"; python docs/check_criteria.py results/tuning/r1new/a2c_ocean_calm_discrete_encounter_600k.json $(ls results/tuning/r6/a2c_*.json); } > results/tuning/r6/summary.md 2>&1
echo done > results/tuning/r6/done
