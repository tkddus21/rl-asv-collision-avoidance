#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r5
ev(){ n=$1; sd=$2; python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r5/${n}_s$sd.json > results/tuning/r5/${n}_s$sd.md 2>&1; }
ev dqn_ocean_calm_encounter_e_rep5_risk05_600k 0; ev dqn_ocean_calm_encounter_e_rep5_stoppen_600k 0
ev dqn_ocean_calm_encounter_d_rep5_600k 1; ev dqn_ocean_calm_encounter_d_rep5_600k 2
ev a2c_ocean_calm_discrete_encounter_a_rep5_600k 0
{ echo "## dqn (기준: 시드 0 기준 설정)"; python docs/check_criteria.py results/tuning/r1new/dqn_ocean_calm_encounter_600k.json results/tuning/r4/dqn_ocean_calm_encounter_d_rep5_600k.json results/tuning/r5/dqn_ocean_calm_encounter_e_rep5_risk05_600k_s0.json results/tuning/r5/dqn_ocean_calm_encounter_e_rep5_stoppen_600k_s0.json results/tuning/r5/dqn_ocean_calm_encounter_d_rep5_600k_s1.json results/tuning/r5/dqn_ocean_calm_encounter_d_rep5_600k_s2.json
  echo "## a2cd"; python docs/check_criteria.py results/tuning/r1new/a2c_ocean_calm_discrete_encounter_600k.json results/tuning/r5/a2c_ocean_calm_discrete_encounter_a_rep5_600k_s0.json; } > results/tuning/r5/summary.md 2>&1
echo done > results/tuning/r5/done
