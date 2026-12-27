#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
sleep 60
while [ ! -f results/tuning/seeds/done ]; do sleep 15; done
while pgrep -f "src.train --config configs/" >/dev/null; do sleep 15; done
mkdir -p results/tuning/r4
A="d_risk05 d_pass30 d_long d_duel d_rep5"
for arm in $A; do
  n=dqn_ocean_calm_encounter_${arm}_600k
  python docs/eval_encounters.py --config configs/$n.yaml --seed 0 --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r4/$n.json > results/tuning/r4/$n.md 2>&1
done
n=dqn_ocean_calm_encounter_d_long_600k
python docs/eval_encounters.py --config configs/$n.yaml --seed 0 --at-step 600000 --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/r4/${n}_at600k.json > results/tuning/r4/${n}_at600k.md 2>&1
for sd in 1 2; do n=dqn_ocean_calm_encounter_wide_roles_pass_stopnr_600k
  python docs/eval_encounters.py --config configs/$n.yaml --seed $sd --seed-start 1000 --n-episodes 100 --workers 10 --json results/tuning/seeds/${n}_s$sd.json > results/tuning/seeds/${n}_s$sd.md 2>&1; done
{ echo "## dqn"; python docs/check_criteria.py results/tuning/r1new/dqn_ocean_calm_encounter_600k.json results/tuning/r3/dqn_ocean_calm_encounter_wide_roles_pass_stopnr_600k.json $(for arm in $A; do echo results/tuning/r4/dqn_ocean_calm_encounter_${arm}_600k.json; done) results/tuning/r4/dqn_ocean_calm_encounter_d_long_600k_at600k.json; } > results/tuning/r4/summary.md 2>&1
echo done > results/tuning/r4/done
