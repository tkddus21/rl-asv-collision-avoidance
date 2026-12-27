#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r3
A="wide_pass wide_pass_stopnr wide_roles_pass wide_roles_pass_stopnr wide_stopnr"
for a in dqn_ocean_calm a2c_ocean_calm_discrete; do for arm in $A; do
  n=${a}_encounter_${arm}_600k
  python docs/eval_encounters.py --config configs/$n.yaml --seed 0 --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r3/$n.json > results/tuning/r3/$n.md 2>&1
done; done
{ for a in dqn_ocean_calm a2c_ocean_calm_discrete; do echo "## $a"; python docs/check_criteria.py results/tuning/r1new/${a}_encounter_600k.json results/tuning/r1new/${a}_encounter_wide_600k.json $(for arm in $A; do echo results/tuning/r3/${a}_encounter_${arm}_600k.json; done); done; } > results/tuning/r3/summary.md 2>&1
echo done > results/tuning/r3/done
