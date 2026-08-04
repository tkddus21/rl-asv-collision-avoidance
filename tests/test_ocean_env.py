"""ASVOceanEnv 통합 테스트 — Gymnasium API 정합성, 재현성, 파이프라인 하위호환."""
import numpy as np

from src.envs.asv_grid_env import ASVGridEnv
from src.envs.asv_ocean_env import ASVOceanEnv
from src.utils import make_env


def _make_env(**overrides):
    cfg = dict(world_size_m=1000.0, dt_s=1.0, physics_substeps=2,
               max_episode_time_s=200.0, goal_radius_m=30.0)
    cfg.update(overrides)
    return ASVOceanEnv(**cfg)


def test_check_env_passes():
    from gymnasium.utils.env_checker import check_env

    env = _make_env()
    check_env(env, skip_render_check=True)


def test_reset_and_step_are_reproducible_given_same_seed():
    env1 = _make_env()
    env2 = _make_env()
    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)
    np.testing.assert_allclose(obs1, obs2)

    rng = np.random.default_rng(0)
    for _ in range(20):
        action = rng.uniform([-1, 0], [1, 1]).astype(np.float32)
        o1, r1, t1, tr1, _ = env1.step(action)
        o2, r2, t2, tr2, _ = env2.step(action)
        np.testing.assert_allclose(o1, o2)
        assert r1 == r2
        assert t1 == t2
        assert tr1 == tr2


def test_random_rollout_stays_finite_and_terminates():
    env = _make_env(max_episode_time_s=120.0)
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)

    rng = np.random.default_rng(1)
    done = False
    steps = 0
    while not done and steps < 500:
        action = rng.uniform([-1, 0], [1, 1]).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert env.observation_space.contains(obs)
        done = terminated or truncated
        steps += 1
    assert done


def test_info_keys_compatible_with_grid_env_evaluate_pipeline():
    env = _make_env(max_episode_time_s=60.0)
    env.reset(seed=2)
    action = np.array([0.0, 0.5], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    for key in ("reached_goal", "collision", "min_obstacle_distance"):
        assert key in info


def test_climate_regime_recorded_in_info():
    env = _make_env(climate={"mode": "fixed", "fixed_regime": "storm"})
    _, info = env.reset(seed=3)
    assert info["climate_regime"] == "storm"


def test_render_mode_rgb_array_returns_uint8_hwc():
    env = _make_env(render_mode="rgb_array")
    env.reset(seed=4)
    frame = env.render()
    assert frame is not None
    assert frame.ndim == 3
    assert frame.shape[2] == 3
    assert frame.dtype == np.uint8
    env.close()


def test_make_env_defaults_to_grid_env_for_backward_compat():
    env = make_env({"grid_size": 8, "n_static_obstacles": 1, "n_dynamic_obstacles": 1})
    assert isinstance(env, ASVGridEnv)


def test_make_env_dispatches_to_ocean_env():
    env = make_env({"type": "ocean", "world_size_m": 500.0, "max_episode_time_s": 60.0})
    assert isinstance(env, ASVOceanEnv)


def test_make_env_rejects_unknown_type():
    import pytest

    with pytest.raises(ValueError):
        make_env({"type": "unknown"})
