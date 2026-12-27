#!/bin/bash
cd /home/wooyeong/rl-asv-collision-avoidance
while true; do clear; echo "=== DQN 조우 600k 시드0 학습 진행 (Ctrl+C로 닫기) ==="; date
 grep -E "total_timesteps|ep_rew_mean|ep_len_mean|exploration_rate|fps" results/runlogs/enc600k_s0.log | tail -6
 pgrep -f "src.train" >/dev/null && echo "상태: 학습 중" || echo "상태: 끝남(또는 중단)"
 sleep 5; done
