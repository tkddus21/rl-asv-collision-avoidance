#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while [ ! -f results/tuning/r5/doneb ]; do sleep 15; done
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r7
ev(){ n=$1; sd=$2; python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start $3 --n-episodes 100 --workers 10 --json results/tuning/r7/${n}_s${sd}_e$3.json > results/tuning/r7/${n}_s${sd}_e$3.md 2>&1; }
for st in 1000 2000; do
 for n in a2c_ocean_calm ppo_ocean_calm ppo_ocean_calm_discrete sarsa_ocean_calm; do ev ${n}_encounter_cstar_600k 0 $st; done
 for sd in 0 1 2; do ev dqn_ocean_calm_encounter_f_side_stoppen_600k $sd $st; ev a2c_ocean_calm_discrete_encounter_a_side_600k $sd $st; done
done
echo done > results/tuning/r7/done
