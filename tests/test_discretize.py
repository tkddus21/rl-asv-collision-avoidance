"""이산화 래퍼 검증."""
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env

from src.envs.asv_ocean_env import ASVOceanEnv
from src.envs.discretize import (
    DEFAULT_RUDDER_LEVELS,
    DEFAULT_THROTTLE_LEVELS,
    DiscretizeActionWrapper,
)
from src.utils import make_env


def _wrapped(**kwargs):
    return DiscretizeActionWrapper(ASVOceanEnv(), **kwargs)


def test_action_space_becomes_discrete_with_expected_size():
    env = _wrapped()
    assert isinstance(env.action_space, spaces.Discrete)
    assert env.action_space.n == len(DEFAULT_RUDDER_LEVELS) * len(DEFAULT_THROTTLE_LEVELS)
    assert env.action_space.n == 21


def test_every_index_maps_into_original_action_space():
    env = _wrapped()
    base = env.env.action_space
    seen = set()
    for a in range(env.action_space.n):
        cont = env.action(a)
        assert base.contains(cont), f"{a} -> {cont} 가 원 행동공간을 벗어남"
        seen.add(tuple(cont.tolist()))
    # 조합이 중복 없이 전부 다른 명령이어야 한다
    assert len(seen) == env.action_space.n


def test_index_decomposition_is_rudder_major():
    env = _wrapped()
    n_thr = len(DEFAULT_THROTTLE_LEVELS)
    for a in range(env.action_space.n):
        rudder, throttle = env.action(a)
        assert rudder == pytest.approx(DEFAULT_RUDDER_LEVELS[a // n_thr])
        assert throttle == pytest.approx(DEFAULT_THROTTLE_LEVELS[a % n_thr])


def test_accepts_numpy_integer_types_from_sb3():
    """SB3는 np.int64나 0-d 배열을 넘길 수 있다."""
    env = _wrapped()
    expected = env.action(5)
    for value in (np.int64(5), np.array(5), np.array([5])[0], 5):
        assert np.allclose(env.action(value), expected)


def test_rejects_out_of_range_index():
    env = _wrapped()
    with pytest.raises(ValueError):
        env.action(env.action_space.n)


def test_rejects_continuous_only_configurations():
    from src.envs.asv_grid_env import ASVGridEnv

    with pytest.raises(TypeError):
        DiscretizeActionWrapper(ASVGridEnv())  # Discrete 환경에는 적용 불가
    with pytest.raises(ValueError):
        _wrapped(rudder_levels=[0.0])  # 단계가 1개면 의미 없음
    with pytest.raises(ValueError):
        _wrapped(throttle_levels=[-1.0, 0.0, 1.0])  # 스로틀 하한(0)을 벗어남


def test_step_preserves_info_keys_used_by_evaluate():
    """evaluate.py가 의존하는 info 키가 래퍼를 통과해도 그대로 있어야 한다."""
    env = _wrapped()
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.sample())
    for key in ("reached_goal", "collision", "min_obstacle_distance", "step_count"):
        assert key in info


def test_wrapped_env_passes_sb3_check():
    check_env(_wrapped(), warn=True, skip_render_check=True)


def test_same_index_gives_deterministic_trajectory():
    """같은 시드 + 같은 행동열이면 결과가 완전히 같아야 한다(재현성)."""
    def roll():
        env = _wrapped()
        env.reset(seed=11)
        out = []
        for a in [0, 5, 10, 20, 13, 7]:
            _, r, _, _, info = env.step(a)
            out.append((r, float(info["min_obstacle_distance"])))
        return out

    assert roll() == roll()


def test_make_env_applies_wrapper_from_config():
    env = make_env({"type": "ocean", "discretize": {}})
    assert isinstance(env.action_space, spaces.Discrete)
    assert env.action_space.n == 21


def test_make_env_honours_custom_levels():
    env = make_env({
        "type": "ocean",
        "discretize": {"rudder_levels": [-1.0, 0.0, 1.0], "throttle_levels": [0.0, 1.0]},
    })
    assert env.action_space.n == 6


def test_make_env_without_discretize_stays_continuous():
    env = make_env({"type": "ocean"})
    assert isinstance(env.action_space, spaces.Box)


def test_describe_is_human_readable():
    env = _wrapped()
    text = env.describe(0)
    assert "러더" in text and "스로틀" in text and "도)" in text
