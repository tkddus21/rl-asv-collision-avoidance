"""제어 조건 래퍼 검증 — 행동 반복과 최소 스로틀.

두 래퍼는 "가치기반이 갈까 말까를 Q값의 0.6% 마진으로 결정한다"는 진단에 대한
처방이다. 비교 실험에 쓰려면 **행동공간의 성격과 학습 예산 해석이 유지**되어야 한다.
"""
import numpy as np
import pytest
from gymnasium import spaces

from src.envs.control import ActionRepeatWrapper, MinThrottleWrapper
from src.utils import make_env

ENV = {
    "type": "ocean", "world_size_m": 500.0, "max_episode_time_s": 120,
    "physics_substeps": 1, "ocean_field": {"resolution": 8},
    "climate": {"mode": "fixed", "fixed_regime": "calm"},
    "traffic": {"n_dynamic_ships": 1}, "hazards": {"n_static": 1},
}
GO = np.array([0.0, 1.0], dtype=np.float32)


# ------------------------------------------------------------- 행동 반복

def test_action_repeat_advances_env_by_repeat_steps():
    """결정 1회가 환경 k스텝을 소비해야 한다 — 그래야 예산 해석이 유지된다."""
    plain, rep = make_env(ENV), make_env({**ENV, "action_repeat": 5})
    plain.reset(seed=0)
    rep.reset(seed=0)
    for _ in range(5):
        plain.step(GO)
    rep.step(GO)
    assert rep.unwrapped._step_count == plain.unwrapped._step_count == 5
    np.testing.assert_allclose(rep.unwrapped._own.x, plain.unwrapped._own.x, rtol=1e-6)
    plain.close(); rep.close()


def test_action_repeat_sums_reward_over_the_interval():
    plain, rep = make_env(ENV), make_env({**ENV, "action_repeat": 4})
    plain.reset(seed=1)
    rep.reset(seed=1)
    total = sum(plain.step(GO)[1] for _ in range(4))
    _, r, _, _, _ = rep.step(GO)
    assert r == pytest.approx(total, rel=1e-6)
    plain.close(); rep.close()


def test_action_repeat_stops_early_on_termination():
    """종료된 뒤에도 계속 step하면 Gymnasium 규약 위반이다."""
    env = make_env({**ENV, "world_size_m": 300.0, "max_episode_time_s": 6,
                    "action_repeat": 50})
    env.reset(seed=0)
    _, _, term, trunc, _ = env.step(GO)
    assert term or trunc
    assert env.unwrapped._step_count <= 6, "제한시간을 넘겨 진행했다"
    env.close()


def test_action_repeat_keeps_spaces_unchanged():
    plain, rep = make_env(ENV), make_env({**ENV, "action_repeat": 5})
    assert rep.action_space == plain.action_space
    assert rep.observation_space == plain.observation_space
    plain.close(); rep.close()


def test_action_repeat_rejects_zero():
    with pytest.raises(ValueError, match="1 이상"):
        ActionRepeatWrapper(make_env(ENV), repeat=0)


# ----------------------------------------------------------- 최소 스로틀

def test_min_throttle_raises_action_space_lower_bound():
    env = make_env({**ENV, "min_throttle": 0.5})
    assert isinstance(env.action_space, spaces.Box)
    assert env.action_space.low[1] == pytest.approx(0.5)
    assert env.action_space.low[0] == pytest.approx(-1.0), "러더 범위는 그대로여야 한다"
    env.close()


def test_min_throttle_clips_commands_below_the_floor():
    """정책이 하한 아래를 내도 정지하지 않아야 한다 — 그것이 이 래퍼의 목적이다."""
    env = make_env({**ENV, "min_throttle": 0.5})
    env.reset(seed=0)
    for _ in range(20):
        env.step(np.array([0.0, 0.0], dtype=np.float32))   # 정지를 시도
    assert env.unwrapped._own.u_mps > 1.0, "정지 명령이 그대로 통과했다"
    env.close()


def test_min_throttle_refuses_discrete_action_space():
    """이산 설정은 throttle_levels로 처리해야 인덱스 해석이 어긋나지 않는다."""
    with pytest.raises(TypeError, match="throttle_levels"):
        MinThrottleWrapper(make_env({**ENV, "discretize": {}}))


def test_min_throttle_validates_range():
    with pytest.raises(ValueError, match="스로틀 범위"):
        MinThrottleWrapper(make_env(ENV), min_throttle=1.5)


def test_discrete_stop_removal_via_throttle_levels():
    """이산 쪽 대응 수단: 행동표에서 스로틀 0을 뺀다."""
    env = make_env({**ENV, "discretize": {"throttle_levels": [0.5, 1.0]}})
    assert env.action_space.n == 7 * 2
    table = np.array([env.action(i) for i in range(env.action_space.n)])
    assert (table[:, 1] > 0).all(), "정지 행동이 남아 있다"
    env.close()


# ------------------------------------------------------------- 조합

def test_wrappers_compose_in_expected_order():
    """이산화 -> 최소스로틀(연속 전용) -> 행동반복. 이산은 최소스로틀을 건너뛴다."""
    env = make_env({**ENV, "discretize": {"throttle_levels": [0.5, 1.0]},
                    "action_repeat": 3})
    assert isinstance(env, ActionRepeatWrapper)
    assert isinstance(env.action_space, spaces.Discrete)
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert env.unwrapped._step_count == 3
    env.close()

    env2 = make_env({**ENV, "min_throttle": 0.5, "action_repeat": 3})
    assert isinstance(env2, ActionRepeatWrapper)
    assert env2.action_space.low[1] == pytest.approx(0.5)
    env2.close()


def test_default_config_is_untouched():
    """옵션을 안 주면 기존 환경과 완전히 같아야 한다 (기존 결과 보호)."""
    env = make_env(ENV)
    assert not isinstance(env, (ActionRepeatWrapper, MinThrottleWrapper))
    assert env.action_space.low[1] == pytest.approx(0.0)
    env.close()
