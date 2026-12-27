"""설정 파일(YAML)을 읽어 DQN/PPO/SAC/Expected SARSA 에이전트를 학습."""
from __future__ import annotations

import argparse
from pathlib import Path

from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.algos import ALGOS, DISCRETE_ONLY, resolve_algo, resolve_policy
from src.utils import checkpoint_path, load_config, make_env, resolve_run, set_seed

# 레지스트리는 src/algos에 하나만 둔다. 아래 두 이름은 기존 임포트 호환용 별칭이다.
_ALGOS = ALGOS
_DISCRETE_ONLY = DISCRETE_ONLY


class StepCheckpointCallback(BaseCallback):
    """지정한 환경 스텝 수에 도달하면 그 시점의 모델을 따로 저장한다.

    예산 효과(300k vs 600k)를 재려고 같은 설정을 두 번 학습하는 것은 낭비다. 600k까지
    한 번 학습하면서 300k 지점의 정책을 남기면 한 번의 실행으로 두 지점을 얻는다.

    주의 1 — 총 스텝 수에 의존하는 스케줄이 있으면 안 된다. PPO/A2C는 학습률·클리핑이
    상수라 문제없지만, DQN/SARSA의 exploration_fraction은 총 스텝의 비율이므로 600k
    설정에서는 절대 감쇠 길이가 같아지도록 값을 낮춰야 한다
    (300k x 0.3 = 90k  ->  600k x 0.15 = 90k). tests/test_checkpoints.py 참고.

    주의 2 — 체크포인트는 단독 학습보다 정확히 '정책 갱신 1회'만큼 덜 학습된 상태다.
    _on_step은 롤아웃 수집 중에 불리므로, 목표 스텝을 포함하는 롤아웃의 갱신이 아직
    반영되지 않았기 때문이다. 실측(640스텝/10갱신 규모)에서 파라미터 차이는 학습으로
    인한 변화량의 약 12%였다. 다만 이 비율은 갱신 횟수에 반비례하므로 실제 규모
    (300k에서 PPO 146회 갱신)에서는 1/146 ~ 0.7% 수준이다. 예산 효과(300k vs 600k)를
    재는 데는 무시할 수 있으나, 절대 성능을 단독 학습과 직접 비교하지는 말 것.
    """

    def __init__(self, steps, model_path: str | Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._pending = sorted({int(s) for s in steps})
        self._model_path = Path(model_path)
        self.saved: list[Path] = []

    def _on_step(self) -> bool:
        # num_timesteps는 한 번에 여러 스텝 건너뛸 수 있어 >= 로 비교한다
        while self._pending and self.num_timesteps >= self._pending[0]:
            step = self._pending.pop(0)
            path = checkpoint_path(self._model_path, step)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(path))
            self.saved.append(path)
            if self.verbose:
                print(f"체크포인트 저장: {path} ({self.num_timesteps} 스텝)")
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASV 충돌회피 에이전트 학습")
    parser.add_argument("--config", type=str, required=True, help="YAML 설정 파일 경로")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="설정의 seed를 덮어쓴다. 지정하면 실행 이름·모델·로그 경로에 _s{seed}가 붙어 "
             "다중 시드 실험에서 서로 덮어쓰지 않는다.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed, run_name, model_path, log_dir = resolve_run(config, args.config, args.seed)
    set_seed(seed)

    algo_name = config["algo"].lower()
    algo_cls = resolve_algo(algo_name)

    log_dir.mkdir(parents=True, exist_ok=True)
    # filename을 주어야 에피소드별 리턴/길이가 CSV로 남는다. 다중 시드 학습 곡선을
    # 평균±표준편차로 집계하려면 이 파일이 필요하다(TensorBoard 이벤트 파일보다 다루기 쉽다).
    env = Monitor(make_env(config.get("env", {})), filename=str(log_dir / "monitor"))
    env.reset(seed=seed)

    if algo_name in _DISCRETE_ONLY and isinstance(env.action_space, spaces.Box):
        raise ValueError(
            f"{algo_name}는 이산 행동공간(Discrete)만 지원합니다. 연속 행동공간(ocean env)에는 "
            "env.discretize 설정으로 이산화 래퍼를 씌우거나, ppo/sac을 사용하세요.\n"
            "  env:\n"
            "    type: ocean\n"
            "    discretize: {}    # 기본 러더 7단계 x 스로틀 3단계 = 21개 행동"
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)

    policy_kwargs = dict(config.get("policy", {}))
    # 저장소가 추가한 정책(DuelingMlpPolicy 등)은 클래스로 바꿔 넘긴다.
    # SB3 기본 문자열은 그대로 통과한다.
    policy = resolve_policy(policy_kwargs.pop("policy", "MlpPolicy"))

    model = algo_cls(
        policy,
        env,
        seed=seed,
        tensorboard_log=str(log_dir),
        verbose=1,
        **policy_kwargs,
    )

    total_timesteps = config.get("total_timesteps", 100_000)

    checkpoints = config.get("output", {}).get("checkpoints", []) or []
    late = [s for s in checkpoints if int(s) > total_timesteps]
    if late:
        raise ValueError(
            f"체크포인트 스텝이 총 학습 스텝({total_timesteps})보다 큽니다: {late}. "
            "도달하지 못해 저장되지 않습니다."
        )
    callback = StepCheckpointCallback(checkpoints, model_path, verbose=1) if checkpoints else None

    model.learn(total_timesteps=total_timesteps, tb_log_name=run_name, callback=callback)

    model.save(str(model_path))
    print(f"모델 저장 완료: {model_path}")
    if callback is not None:
        print(f"체크포인트 {len(callback.saved)}개: "
              + ", ".join(p.name for p in callback.saved))


if __name__ == "__main__":
    main()
