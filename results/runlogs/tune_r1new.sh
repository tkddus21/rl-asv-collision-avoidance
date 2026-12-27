#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
mkdir -p results/tuning/r1new
for a in dqn_ocean_calm a2c_ocean_calm_discrete; do for arm in "" _nostop _stoppen _port5 _wide; do
  n=${a}_encounter${arm}_600k
  python docs/eval_encounters.py --config configs/$n.yaml --seed 0 --seed-start 1000 --n-episodes 100 --workers 6 --json results/tuning/r1new/$n.json > results/tuning/r1new/$n.md 2>&1
done; done
{ for a in dqn_ocean_calm a2c_ocean_calm_discrete; do echo "## $a"; python docs/check_criteria.py results/tuning/r1new/${a}_encounter_600k.json $(for arm in _nostop _stoppen _port5 _wide; do echo results/tuning/r1new/${a}_encounter${arm}_600k.json; done); done; } > results/tuning/r1new/summary.md 2>&1
echo done > results/tuning/r1new/done
