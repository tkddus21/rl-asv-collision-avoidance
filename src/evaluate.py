"""학습된 정책을 평가하고 성공률/충돌률 등 지표를 results/에 기록."""
from __future__ import annotations

import argparse
import contextlib
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces

from src.algos import ALGOS, resolve_algo
from src.utils import checkpoint_path, load_config, make_env, resolve_run, set_seed

_ALGOS = ALGOS   # 기존 임포트 호환용 별칭 (레지스트리는 src/algos에 하나만 둔다)

_METRICS_FIELDS = [
    "timestamp",
    "run_name",
    "algo",
    "seed",          # 다중 시드 실험에서 행을 시드별로 묶기 위해 필요
    "n_episodes",
    # 평가 에피소드를 어떻게 뽑았는지. 빈 값은 이 열이 생기기 전의 기록으로, 정책마다
    # 다른 에피소드를 평가한 것이라 새 행과 직접 비교하면 안 된다(공통난수 아님).
    "eval_seeding",
    "success_rate",
    "collision_rate",       # 타선박 충돌 + 좌초 (기존 스키마 호환을 위해 합산 유지)
    "ship_collision_rate",  # 타선박과의 충돌만
    "grounding_rate",       # 위험물 진입 · 해역 이탈만
    "avg_reward",
    "avg_steps",
    "avg_min_obstacle_distance",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASV 충돌회피 에이전트 평가")
    parser.add_argument("--config", type=str, required=True, help="YAML 설정 파일 경로")
    parser.add_argument("--model-path", type=str, default=None, help="평가할 모델 경로 (.zip)")
    parser.add_argument("--n-episodes", type=int, default=None, help="평가 에피소드 수")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="설정의 seed를 덮어쓴다. train.py에 준 값과 동일하게 주면 해당 시드로 학습된 "
             "모델을 찾아 평가하고, metrics.csv에 시드가 함께 기록된다.",
    )
    parser.add_argument(
        "--at-step", type=int, default=None,
        help="최종 모델 대신 해당 스텝의 체크포인트를 평가한다(output.checkpoints로 저장된 것). "
             "metrics.csv에는 run_name에 _at{스텝}이 붙어 최종 결과와 구분된다.",
    )
    return parser.parse_args()


def evaluate(model, env, n_episodes: int, episode_seeds: Sequence[int] | None = None) -> dict[str, float]:
    """정책을 n_episodes번 굴려 지표를 집계한다.

    episode_seeds를 주면(기본: 0..n_episodes-1) 매 에피소드를 그 시드로 reset한다.
    **공통난수(common random numbers)** 를 쓰기 위한 것이며, 이게 없으면 시드로 짝지은
    비교가 성립하지 않는다.

    이유(실측) — 환경 난수 스트림은 step() 중에도 소비된다(해양장 갱신·타선박 거동).
    첫 에피소드만 seed로 고정하고 이후 reset()을 인자 없이 부르면, 에피소드 길이가
    정책마다 다르므로 두 번째 에피소드부터 서로 다른 문제를 풀게 된다:

        정책 A(755스텝 후) -> 2번 에피소드 시작 [430.0, 234.9], 목표 [1232.5, 234.0]
        정책 B(907스텝 후) -> 2번 에피소드 시작 [456.4, 1117.6], 목표 [1479.8, 1621.4]

    즉 "같은 시드로 짝지었다"고 해도 평가 문제집이 달라 짝지은 차이에 평가표본 잡음이
    통째로 섞인다. 차이가 작은 쌍일수록 그 몫이 커진다(실측: 평가표본 SD 50에피소드
    기준 0.054~0.062로, A2C 대 A2C이산의 관측 차이 SD 0.033보다 크다).
    """
    if episode_seeds is None:
        episode_seeds = range(n_episodes)
    episode_seeds = list(episode_seeds)
    if len(episode_seeds) != n_episodes:
        raise ValueError(
            f"episode_seeds 개수({len(episode_seeds)})가 n_episodes({n_episodes})와 다릅니다."
        )

    # 이산 행동공간(ASVGridEnv)은 SB3가 스칼라 배열을 반환해 int() 캐스팅이 필요하지만,
    # 연속 행동공간(ASVOceanEnv 등)은 다차원 배열 그대로 step()에 넘겨야 한다.
    discrete_action = isinstance(env.action_space, spaces.Discrete)

    successes = 0
    collisions = 0
    groundings = 0
    rewards = []
    steps = []
    min_distances = []

    for ep_seed in episode_seeds:
        obs, _ = env.reset(seed=int(ep_seed))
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

        # 루프 횟수는 env.step() 호출 수, 즉 '결정 횟수'다. 행동 반복 래퍼를 쓰면
        # 한 번의 결정이 여러 환경 스텝을 소비하므로 둘이 달라진다. 지표는 조건에
        # 상관없이 비교돼야 하므로 환경이 세는 스텝 수를 우선 쓴다.
        ep_steps = int(info.get("step_count", ep_steps))

        if info.get("reached_goal"):
            successes += 1
        if info.get("collision"):
            collisions += 1
        # ocean 환경은 info["collision"]에 좌초를 합산한다(그리드 환경과 스키마를 맞추려고).
        # 안전성 비교에서는 '타선박 충돌'과 '좌초'가 의미가 다르므로 분리해 둔다.
        if info.get("grounded"):
            groundings += 1
        rewards.append(ep_reward)
        steps.append(ep_steps)
        min_distances.append(ep_min_dist)

    return {
        "success_rate": successes / n_episodes,
        "collision_rate": collisions / n_episodes,
        "ship_collision_rate": (collisions - groundings) / n_episodes,
        "grounding_rate": groundings / n_episodes,
        "avg_reward": float(np.mean(rewards)),
        "avg_steps": float(np.mean(steps)),
        "avg_min_obstacle_distance": float(np.mean(min_distances)),
    }


def _acquire(fh) -> None:
    """파일 핸들에 배타 락을 건다. 이미 잠겨 있으면 OSError."""
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release(fh) -> None:
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def metrics_lock(path: Path, timeout_s: float = 300.0):
    """metrics.csv 갱신을 프로세스 간 직렬화한다.

    append_metrics_csv는 스키마가 다를 때 파일 전체를 읽고-고쳐-쓰기 때문에, 여러 평가
    프로세스가 동시에 돌면(run_comparison.ps1 -Parallel N) 락 없이는 행이 통째로
    유실된다. 락은 OS가 프로세스 종료 시 자동 해제하므로 잔류 락이 남지 않는다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a+b") as fh:
        if lock_path.stat().st_size == 0:
            fh.write(b"\0")   # msvcrt는 잠글 바이트가 실제로 있어야 한다
            fh.flush()
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                _acquire(fh)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{timeout_s:.0f}초 안에 {lock_path} 락을 얻지 못했습니다. "
                        "다른 평가 프로세스가 멈춰 있는지 확인하세요."
                    ) from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _release(fh)


def append_metrics_csv(path: Path, row: dict[str, float]) -> None:
    """지표 한 줄을 CSV에 덧붙인다 (프로세스 간 안전).

    파일이 이미 있고 헤더가 현재 스키마와 다르면(예: seed 컬럼이 추가되기 전에 만들어진
    파일) 기존 행을 보존한 채 헤더를 갱신하고 빠진 칸은 빈 값으로 채운다 — 과거 실험
    기록을 잃지 않으면서 스키마를 진화시키기 위한 처리다.
    """
    with metrics_lock(path):
        _append_metrics_csv_locked(path, row)


def _append_metrics_csv_locked(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_METRICS_FIELDS)
            writer.writeheader()
            writer.writerow(row)
        return

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_fields = reader.fieldnames or []
        old_rows = list(reader) if set(existing_fields) != set(_METRICS_FIELDS) else None

    if old_rows is None:  # 스키마가 같으면 그냥 덧붙인다
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=_METRICS_FIELDS).writerow(row)
        return

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_METRICS_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for old in old_rows:
            writer.writerow({k: old.get(k, "") for k in _METRICS_FIELDS})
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
    seed, run_name, default_model_path, _ = resolve_run(config, args.config, args.seed)
    set_seed(seed)

    algo_name = config["algo"].lower()
    algo_cls = resolve_algo(algo_name)

    if args.at_step is not None:
        # 같은 실행의 중간 지점과 최종 지점이 metrics.csv에서 섞이면 안 된다
        default_model_path = checkpoint_path(default_model_path, args.at_step)
        run_name = f"{run_name}_at{args.at_step}"

    model_path = args.model_path or str(default_model_path)
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {model_path}"
            + ("\n체크포인트를 남기려면 설정의 output.checkpoints에 해당 스텝을 넣고 다시 학습하세요."
               if args.at_step is not None else "")
        )
    model = algo_cls.load(model_path)

    env = make_env(config.get("env", {}))
    env.reset(seed=seed)

    n_episodes = args.n_episodes or config.get("eval", {}).get("n_episodes", 50)
    # 평가 에피소드는 학습 시드와 무관하게 0..n-1로 고정한다. 모든 설정·모든 시드가
    # 같은 문제집을 풀어야 짝지은 비교에서 평가표본 잡음이 상쇄된다.
    episode_seeds = list(range(n_episodes))
    metrics = evaluate(model, env, n_episodes, episode_seeds)

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "algo": algo_name,
        "seed": seed,
        "n_episodes": n_episodes,
        "eval_seeding": f"fixed0-{n_episodes - 1}",
        **metrics,
    }
    append_metrics_csv(Path("results/metrics.csv"), row)
    plot_metrics_bar(run_name, metrics, Path("results/figures"))

    print(f"[{run_name}] success_rate={metrics['success_rate']:.2f} "
          f"collision_rate={metrics['collision_rate']:.2f} "
          f"avg_reward={metrics['avg_reward']:.2f}")


if __name__ == "__main__":
    main()
