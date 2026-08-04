"""학습된 정책을 평가하고 성공률/충돌률 등 지표를 results/에 기록."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from stable_baselines3 import DQN, PPO, SAC

from src.utils import load_config, make_env, run_name_from_config, set_seed

_ALGOS = {"dqn": DQN, "ppo": PPO, "sac": SAC}

_METRICS_FIELDS = [
    "timestamp",
    "run_name",
    "algo",
    "n_episodes",
    "success_rate",
    "collision_rate",
    "avg_reward",
    "avg_steps",
    "avg_min_obstacle_distance",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASV 충돌회피 에이전트 평가")
    parser.add_argument("--config", type=str, required=True, help="YAML 설정 파일 경로")
    parser.add_argument("--model-path", type=str, default=None, help="평가할 모델 경로 (.zip)")
    parser.add_argument("--n-episodes", type=int, default=None, help="평가 에피소드 수")
    return parser.parse_args()


def evaluate(model, env, n_episodes: int) -> dict[str, float]:
    # 이산 행동공간(ASVGridEnv)은 SB3가 스칼라 배열을 반환해 int() 캐스팅이 필요하지만,
    # 연속 행동공간(ASVOceanEnv 등)은 다차원 배열 그대로 step()에 넘겨야 한다.
    discrete_action = isinstance(env.action_space, spaces.Discrete)

    successes = 0
    collisions = 0
    rewards = []
    steps = []
    min_distances = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        ep_steps = 0
        ep_min_dist = np.inf

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            if discrete_action:
                action = int(action)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_steps += 1
            ep_min_dist = min(ep_min_dist, info["min_obstacle_distance"])

        if info.get("reached_goal"):
            successes += 1
        if info.get("collision"):
            collisions += 1
        rewards.append(ep_reward)
        steps.append(ep_steps)
        min_distances.append(ep_min_dist)

    return {
        "success_rate": successes / n_episodes,
        "collision_rate": collisions / n_episodes,
        "avg_reward": float(np.mean(rewards)),
        "avg_steps": float(np.mean(steps)),
        "avg_min_obstacle_distance": float(np.mean(min_distances)),
    }


def append_metrics_csv(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_METRICS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def plot_metrics_bar(run_name: str, metrics: dict[str, float], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    labels = ["success_rate", "collision_rate"]
    values = [metrics[label] for label in labels]

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(labels, values, color=["#2a9d8f", "#e76f51"])
    ax.set_ylim(0, 1)
    ax.set_title(f"{run_name} evaluation")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{run_name}_eval.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_name = run_name_from_config(args.config)

    seed = config.get("seed", 0)
    set_seed(seed)

    algo_name = config["algo"].lower()
    if algo_name not in _ALGOS:
        raise ValueError(f"지원하지 않는 알고리즘입니다: {algo_name} (dqn|ppo 중 선택)")
    algo_cls = _ALGOS[algo_name]

    output = config.get("output", {})
    model_path = args.model_path or output.get("model_path", f"results/models/{run_name}.zip")
    model = algo_cls.load(model_path)

    env = make_env(config.get("env", {}))
    env.reset(seed=seed)

    n_episodes = args.n_episodes or config.get("eval", {}).get("n_episodes", 50)
    metrics = evaluate(model, env, n_episodes)

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "algo": algo_name,
        "n_episodes": n_episodes,
        **metrics,
    }
    append_metrics_csv(Path("results/metrics.csv"), row)
    plot_metrics_bar(run_name, metrics, Path("results/figures"))

    print(f"[{run_name}] success_rate={metrics['success_rate']:.2f} "
          f"collision_rate={metrics['collision_rate']:.2f} "
          f"avg_reward={metrics['avg_reward']:.2f}")


if __name__ == "__main__":
    main()
