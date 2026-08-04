"""설정 파일(YAML)을 읽어 DQN/PPO 에이전트를 ASVGridEnv에서 학습."""
from __future__ import annotations

import argparse
from pathlib import Path

from gymnasium import spaces
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.monitor import Monitor

from src.utils import load_config, make_env, run_name_from_config, set_seed

_ALGOS = {"dqn": DQN, "ppo": PPO, "sac": SAC}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASV 충돌회피 에이전트 학습")
    parser.add_argument("--config", type=str, required=True, help="YAML 설정 파일 경로")
    return parser.parse_args()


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

    env = Monitor(make_env(config.get("env", {})))
    env.reset(seed=seed)

    if algo_name == "dqn" and isinstance(env.action_space, spaces.Box):
        raise ValueError(
            "DQN은 이산 행동공간(Discrete)만 지원합니다. 연속 행동공간(ocean env 등)에는 "
            "ppo 또는 sac을 사용하세요."
        )

    output = config.get("output", {})
    log_dir = Path(output.get("log_dir", f"results/logs/{run_name}"))
    model_path = Path(output.get("model_path", f"results/models/{run_name}.zip"))
    log_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    policy_kwargs = dict(config.get("policy", {}))
    policy = policy_kwargs.pop("policy", "MlpPolicy")

    model = algo_cls(
        policy,
        env,
        seed=seed,
        tensorboard_log=str(log_dir),
        verbose=1,
        **policy_kwargs,
    )

    total_timesteps = config.get("total_timesteps", 100_000)
    model.learn(total_timesteps=total_timesteps, tb_log_name=run_name)

    model.save(str(model_path))
    print(f"모델 저장 완료: {model_path}")


if __name__ == "__main__":
    main()
