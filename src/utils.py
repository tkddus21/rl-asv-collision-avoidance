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
    """설정 딕셔너리로부터 ASVGridEnv 인스턴스를 생성."""
    from src.envs.asv_grid_env import ASVGridEnv

    return ASVGridEnv(**env_config)


def run_name_from_config(config_path: str | Path) -> str:
    return Path(config_path).stem
