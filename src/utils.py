"""설정 로딩, 시드 고정 등 공통 유틸리티."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def make_env(env_config: dict[str, Any]):
    """설정 딕셔너리로부터 환경 인스턴스를 생성.

    env_config에 "type" 키가 있으면 그 값으로 분기한다("grid"|"ocean"). 키가 없으면
    기존 동작과 동일하게 ASVGridEnv를 생성한다 — env.type 필드가 없는 기존 YAML
    (dqn_easy.yaml, ppo_medium.yaml)의 하위호환을 보장한다.

    "discretize" 키가 있으면 연속 행동공간을 이산 버튼으로 바꾸는 래퍼를 씌운다.
    가치기반 알고리즘(dqn, sarsa)을 ocean 환경에 쓸 때 필요하다.

        env:
          type: ocean
          discretize:
            rudder_levels: [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0]
            throttle_levels: [0.0, 0.5, 1.0]

    값을 생략하고 `discretize: {}` 만 써도 기본 단계(7x3=21개)가 적용된다.

    "min_throttle"·"action_repeat"은 제어 조건을 바꾸는 옵션이다(src/envs/control.py).
    래퍼 순서가 중요하다: 이산화 -> 최소스로틀 -> 행동반복.
    최소 스로틀은 연속 행동공간에만 래퍼로 적용하고, 이산 설정은
    `discretize.throttle_levels`에서 0을 빼는 방식으로 같은 효과를 낸다.

        env:
          type: ocean
          min_throttle: 0.5      # 연속 전용. '정지' 제거
          action_repeat: 5       # 한 결정을 5스텝 유지
    """
    cfg = dict(env_config)
    env_type = cfg.pop("type", "grid")
    discretize = cfg.pop("discretize", None)
    min_throttle = cfg.pop("min_throttle", None)
    action_repeat = cfg.pop("action_repeat", None)

    if env_type == "grid":
        from src.envs.asv_grid_env import ASVGridEnv

        env = ASVGridEnv(**cfg)
    elif env_type == "ocean":
        from src.envs.asv_ocean_env import ASVOceanEnv

        env = ASVOceanEnv(**cfg)
    else:
        raise ValueError(f"지원하지 않는 env.type입니다: {env_type} (grid|ocean 중 선택)")

    if discretize is not None:
        from src.envs.discretize import DiscretizeActionWrapper

        env = DiscretizeActionWrapper(env, **(discretize or {}))

    if min_throttle is not None:
        from src.envs.control import MinThrottleWrapper

        env = MinThrottleWrapper(env, min_throttle=min_throttle)

    if action_repeat is not None:
        from src.envs.control import ActionRepeatWrapper

        env = ActionRepeatWrapper(env, repeat=action_repeat)

    return env


def run_name_from_config(config_path: str | Path, seed: int | None = None) -> str:
    """설정 파일명에서 실행 이름을 만든다.

    seed가 주어지면 `_s{seed}` 접미를 붙인다. 다중 시드 실험에서 같은 설정을 시드만
    바꿔 돌릴 때 모델/로그 경로와 metrics.csv의 run_name이 서로 덮어쓰이지 않게 하려는
    장치다. seed=None이면 기존 동작(파일명 그대로)이라 단일 실행은 영향받지 않는다.
    """
    stem = Path(config_path).stem
    return stem if seed is None else f"{stem}_s{seed}"


def checkpoint_path(model_path: str | Path, step: int) -> Path:
    """중간 체크포인트 모델의 경로. `x_s0.zip` + 300000 -> `x_s0_at300000.zip`.

    train.py(저장)와 evaluate.py(로딩)가 같은 규칙을 써야 하므로 여기에 둔다.
    """
    p = Path(model_path)
    return p.with_name(f"{p.stem}_at{int(step)}{p.suffix}")


def resolve_run(config: dict[str, Any], config_path: str | Path, seed_override: int | None):
    """설정 + CLI 시드 오버라이드로부터 (시드, 실행이름, 모델경로, 로그디렉터리)를 결정.

    train.py와 evaluate.py가 같은 규칙을 쓰도록 한곳에 모아 둔다 — 두 스크립트가
    서로 다른 경로를 계산하면 학습한 모델을 평가가 찾지 못한다.
    """
    seed = config.get("seed", 0) if seed_override is None else seed_override
    run_name = run_name_from_config(config_path, None if seed_override is None else seed)

    output = config.get("output", {})
    configured_model = output.get("model_path")
    configured_log = output.get("log_dir")

    if configured_model is None:
        # 기본 경로는 run_name에서 파생되며 run_name에 이미 접미가 붙어 있다
        model_path = Path(f"results/models/{run_name}.zip")
    else:
        model_path = Path(configured_model)
        if seed_override is not None:
            # 설정에 적힌 경로에는 접미를 직접 붙여 덮어쓰기를 막는다
            model_path = model_path.with_name(f"{model_path.stem}_s{seed}{model_path.suffix}")

    if configured_log is None:
        log_dir = Path(f"results/logs/{run_name}")
    else:
        log_dir = Path(configured_log)
        if seed_override is not None:
            log_dir = log_dir.with_name(f"{log_dir.name}_s{seed}")

    return seed, run_name, model_path, log_dir
