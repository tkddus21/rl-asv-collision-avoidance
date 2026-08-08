"""학습된 ASVOceanEnv 정책의 항적을 PNG 프레임으로 저장.

ASVOceanEnv는 연속 좌표라 watch_policy.py의 터미널 ASCII 렌더가 맞지 않는다. 이 스크립트는
matplotlib 기반 OceanRenderer(env.render(mode="rgb_array"))로 매 N스텝 프레임을 PNG로 저장한다.

사용법:
    python watch_ocean_policy.py --config configs/sac_ocean_calm.yaml
    python watch_ocean_policy.py --config configs/sac_ocean_calm.yaml --seed 7 --every 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gymnasium import spaces

from src.algos import resolve_algo
from src.utils import load_config, make_env, resolve_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습된 ASVOceanEnv 정책의 항적을 PNG로 저장")
    parser.add_argument("--config", type=str, required=True, help="YAML 설정 파일 경로")
    parser.add_argument("--model-path", type=str, default=None, help="모델 경로 (.zip)")
    parser.add_argument("--seed", type=int, default=123, help="관찰할 에피소드의 시드")
    parser.add_argument(
        "--train-seed", type=int, default=None,
        help="train.py --seed로 학습한 모델을 볼 때 그 값을 준다(모델 경로의 _s{seed}를 해석).",
    )
    parser.add_argument("--out-dir", type=str, default="results/figures/ocean_watch", help="프레임 저장 폴더")
    parser.add_argument("--every", type=int, default=5, help="N 스텝마다 한 장씩 저장")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    _, _, default_model_path, _ = resolve_run(config, args.config, args.train_seed)

    algo_cls = resolve_algo(config["algo"])

    model_path = args.model_path or str(default_model_path)
    model = algo_cls.load(model_path)

    env_config = dict(config.get("env", {}))
    env_config["render_mode"] = "rgb_array"
    env = make_env(env_config)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs, info = env.reset(seed=args.seed)
    frame_idx = 0
    step = 0
    done = False
    total = 0.0

    import matplotlib.pyplot as plt

    # 이산화 래퍼를 쓴 설정(dqn/sarsa)은 SB3가 스칼라 배열을 반환하므로 int 캐스팅이 필요하다
    discrete_action = isinstance(env.action_space, spaces.Discrete)

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        if discrete_action:
            action = int(action)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
        step += 1

        if step % args.every == 0 or done:
            frame = env.render()
            plt.imsave(out_dir / f"frame_{frame_idx:04d}.png", frame)
            frame_idx += 1

    result = (
        "목표 도달" if info["reached_goal"]
        else "좌초" if info.get("grounded") else "충돌" if info["collision"] else "시간 초과"
    )
    print(f"=== 종료: {result} ({step}스텝, 누적보상 {total:+.2f}, climate={info['climate_regime']}) ===")
    print(f"프레임 {frame_idx}장 저장: {out_dir}")


if __name__ == "__main__":
    main()
