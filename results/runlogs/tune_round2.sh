#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
while [ ! -f results/tuning/r1/doneb ]; do sleep 15; done
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r2
A="wide_nostop wide_stoppen wide_roles wide_roles_stoppen"
for a in dqn_ocean_calm a2c_ocean_calm_discrete; do for arm in $A; do
  n=${a}_encounter_${arm}_600k
  python docs/eval_encounters.py --config configs/$n.yaml --seed 0 --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r2/$n.json > results/tuning/r2/$n.md 2>&1
done; done
{ for a in dqn_ocean_calm a2c_ocean_calm_discrete; do echo "## $a"; python docs/check_criteria.py results/tuning/r1new/${a}_encounter_600k.json results/tuning/r1new/${a}_encounter_wide_600k.json $(for arm in $A; do echo results/tuning/r2/${a}_encounter_${arm}_600k.json; done); done; } > results/tuning/r2/summary.md 2>&1
echo done > results/tuning/r2/done
