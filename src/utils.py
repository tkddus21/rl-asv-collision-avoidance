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
    """
    cfg = dict(env_config)
    env_type = cfg.pop("type", "grid")

    if env_type == "grid":
        from src.envs.asv_grid_env import ASVGridEnv

        return ASVGridEnv(**cfg)

    if env_type == "ocean":
        from src.envs.asv_ocean_env import ASVOceanEnv

        return ASVOceanEnv(**cfg)

    raise ValueError(f"지원하지 않는 env.type입니다: {env_type} (grid|ocean 중 선택)")


def run_name_from_config(config_path: str | Path) -> str:
    return Path(config_path).stem
