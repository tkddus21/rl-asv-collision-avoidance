"""학습된 정책의 항적을 터미널에서 한 스텝씩 관찰.

train.py/evaluate.py는 ASVGridEnv.render()를 호출하지 않으므로,
정책이 실제로 어떻게 움직이는지 보려면 이 스크립트를 사용한다.

사용법:
    python watch_policy.py --config configs/dqn_easy.yaml
    python watch_policy.py --config configs/ppo_medium.yaml --seed 7 --delay 0.5
"""
from __future__ import annotations

import argparse
import time

from gymnasium import spaces
from stable_baselines3 import DQN, PPO

from src.utils import load_config, make_env, run_name_from_config

_ALGOS = {"dqn": DQN, "ppo": PPO}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습된 ASV 정책의 항적 관찰")
    parser.add_argument("--config", type=str, required=True, help="YAML 설정 파일 경로")
    parser.add_argument("--model-path", type=str, default=None, help="모델 경로 (.zip)")
    parser.add_argument("--seed", type=int, default=123, help="에피소드 시드")
    parser.add_argument("--delay", type=float, default=0.3, help="스텝당 대기 시간(초)")
    parser.add_argument("--episodes", type=int, default=1, help="관찰할 에피소드 수")
    return parser.parse_args()


def run_episode(model, env, seed: int, delay: float) -> None:
    discrete_action = isinstance(env.action_space, spaces.Discrete)
    obs, info = env.reset(seed=seed)
    print("A=에이전트  G=목표  #=정적장애물  o=동적장애물")
    env.render()

    done = False
    total = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        if discrete_action:
            action = int(action)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated

        print(f"\nstep={info['step_count']:3d}  reward={reward:+6.2f}  "
              f"누적={total:+8.2f}  최근접거리={info['min_obstacle_distance']:.0f}")
        env.render()
        if delay > 0:
            time.sleep(delay)

    result = ("목표 도달" if info["reached_goal"]
              else "충돌" if info["collision"] else "시간 초과")
    print(f"\n=== 종료: {result} ({info['step_count']}스텝, 누적보상 {total:+.2f}) ===")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_name = run_name_from_config(args.config)

    algo_name = config["algo"].lower()
    if algo_name not in _ALGOS:
        raise ValueError(f"지원하지 않는 알고리즘입니다: {algo_name} (dqn|ppo 중 선택)")

    model_path = args.model_path or config.get("output", {}).get(
        "model_path", f"results/models/{run_name}.zip"
    )
    model = _ALGOS[algo_name].load(model_path)

    env_config = dict(config.get("env", {}))
    env_config["render_mode"] = "human"
    env = make_env(env_config)

    for i in range(args.episodes):
        print(f"\n===== 에피소드 {i + 1}/{args.episodes} (seed={args.seed + i}) =====")
        run_episode(model, env, args.seed + i, args.delay)


if __name__ == "__main__":
    main()
