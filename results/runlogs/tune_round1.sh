#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
while pgrep -f "src.train --config configs/.*_encounter" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r1
for n in dqn_ocean_calm_encounter_600k dqn_ocean_calm_encounter_{nostop,stoppen,port5,wide}_600k \
         a2c_ocean_calm_discrete_encounter_600k a2c_ocean_calm_discrete_encounter_{nostop,stoppen,port5,wide}_600k; do
  python docs/eval_encounters.py --config configs/$n.yaml --seed 0 --seed-start 1000 --n-episodes 100 --workers 10 \
     --json results/tuning/r1/$n.json > results/tuning/r1/$n.md 2>&1
done
{ echo "## DQN"; python docs/check_criteria.py results/tuning/r1/dqn_ocean_calm_encounter_600k.json results/tuning/r1/dqn_ocean_calm_encounter_{nostop,stoppen,port5,wide}_600k.json
  echo "## A2C-D"; python docs/check_criteria.py results/tuning/r1/a2c_ocean_calm_discrete_encounter_600k.json results/tuning/r1/a2c_ocean_calm_discrete_encounter_{nostop,stoppen,port5,wide}_600k.json; } > results/tuning/r1/summary.md 2>&1
echo done > results/tuning/r1/done
