#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
C=configs/dqn_ocean_calm_encounter_600k.yaml
while [ ! -f results/models/dqn_ocean_calm_encounter_600k_s0_at300000.zip ]; do sleep 10; done
DISPLAY=:1 nohup python watch_gui.py --config $C --train-seed 0 --at-step 300000 >results/runlogs/gui300k.log 2>&1 &
while pgrep -f "src.train --config $C" >/dev/null; do sleep 10; done
python docs/eval_encounters.py --config $C --seed 0 --n-episodes 100 --workers 10 > results/runlogs/eval_s0_final.md 2>&1
python docs/eval_encounters.py --config $C --seed 0 --at-step 300000 --n-episodes 100 --workers 10 > results/runlogs/eval_s0_300k.md 2>&1
echo done > results/runlogs/after_train.done
