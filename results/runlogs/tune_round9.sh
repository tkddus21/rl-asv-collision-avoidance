#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 90
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r9
ev(){ n=$1; sd=$2; st=$3; python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start $st --n-episodes 100 --workers 10 --json results/tuning/r9/${n}_s${sd}_e$st.json > results/tuning/r9/${n}_s${sd}_e$st.md 2>&1; }
for x in $(cat results/runlogs/r9_list.txt); do n=${x%:*}; sd=${x#*:}; for st in 1000 2000; do ev $n $sd $st; done; done
for sd in 0 1 2; do for n in a2c_ocean_calm_discrete_encounter_wide_roles_stoppen_600k dqn_ocean_calm_encounter_wide_roles_stoppen_600k; do ev $n $sd 2000; ev $n $sd 1000; done; done
echo done > results/tuning/r9/done
