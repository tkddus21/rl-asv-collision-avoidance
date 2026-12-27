#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 90
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r10
for x in $(cat results/runlogs/r10_list.txt); do n=${x%:*}; sd=${x#*:}; for st in 1000 2000; do
 python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start $st --n-episodes 100 --workers 10 --json results/tuning/r10/${n}_s${sd}_e$st.json > results/tuning/r10/${n}_s${sd}_e$st.md 2>&1; done; done
echo done > results/tuning/r10/done
