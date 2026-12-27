#!/bin/bash
# 사용: final_job.sh <config이름> <시드>   (학습이 이미 있으면 건너뛰고 최종 평가 시드 0~49로 평가)
cd /home/wooyeong/rl-asv-collision-avoidance; source .venv/bin/activate
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
n=$1; sd=$2; cfg=configs/$n.yaml
if [ ! -f results/final/${n}_s${sd}.json ]; then
  if [ $sd -ge 3 ]; then
    printf "%s\t%s\t%s\tseed%s\t%s\n" "$(date -Is)" "$(git rev-parse --short HEAD)" "$cfg" $sd "$(sha256sum $cfg|cut -c1-12)" >> results/runlogs/manifest.tsv
    python -m src.train --config $cfg --seed $sd > results/runlogs/final/${n}_s${sd}.log 2>&1
  fi
  python docs/eval_encounters.py --config $cfg --seed $sd --seed-start 0 --n-episodes 50 --workers 1 --json results/final/${n}_s${sd}.json > results/final/${n}_s${sd}.md 2>&1
fi
