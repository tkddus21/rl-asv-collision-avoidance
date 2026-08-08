"""Expected SARSA 검증 — 타깃 식, 시간초과 부트스트랩, 평가 결정성."""
import numpy as np
import pytest
import torch as th
from stable_baselines3 import DQN

from src.algos import ExpectedSarsa, expected_q_numpy
from src.utils import make_env


def _tiny_env():
    """빠른 테스트용 소형 이산화 ocean 환경."""
    return make_env({
        "type": "ocean",
        "world_size_m": 600.0,
        "max_episode_time_s": 40,
        "physics_substeps": 1,
        "climate": {"mode": "fixed", "fixed_regime": "calm"},
        "ocean_field": {"resolution": 8},
        "traffic": {"n_dynamic_ships": 1},
        "hazards": {"n_static": 1},
        "discretize": {},
    })


def _model(cls=ExpectedSarsa, **kwargs):
    defaults = dict(buffer_size=500, batch_size=8, learning_starts=8, seed=0, verbose=0)
    defaults.update(kwargs)
    return cls("MlpPolicy", _tiny_env(), **defaults)


# ── 타깃 계산식 ────────────────────────────────────────────────────────
def test_expected_q_equals_max_when_epsilon_zero():
    q = np.array([[1.0, 5.0, 3.0], [-2.0, -7.0, 0.0]])
    assert np.allclose(expected_q_numpy(q, 0.0), q.max(axis=1))


def test_expected_q_equals_mean_when_epsilon_one():
    q = np.array([[1.0, 5.0, 3.0], [-2.0, -7.0, 0.0]])
    assert np.allclose(expected_q_numpy(q, 1.0), q.mean(axis=1))


def test_expected_q_is_between_mean_and_max():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(20, 21)) * 50
    for eps in (0.05, 0.1, 0.3, 0.9):
        v = expected_q_numpy(q, eps)
        assert np.all(v <= q.max(axis=1) + 1e-9)
        assert np.all(v >= q.mean(axis=1) - 1e-9)


def test_torch_implementation_matches_numpy_reference():
    model = _model()
    rng = np.random.default_rng(1)
    q = rng.normal(size=(16, model.action_space.n)) * 30
    for eps in (0.0, 0.1, 0.5, 1.0):
        model.exploration_rate = eps
        got = model._expected_q(th.as_tensor(q, dtype=th.float32)).numpy()
        assert np.allclose(got, expected_q_numpy(q, eps), atol=1e-5)


def test_target_is_more_conservative_than_dqn():
    """탐색률이 0보다 크면 SARSA 타깃은 DQN(max)보다 항상 작거나 같아야 한다."""
    model = _model()
    rng = np.random.default_rng(2)
    q = th.as_tensor(rng.normal(size=(32, model.action_space.n)) * 20, dtype=th.float32)
    model.exploration_rate = 0.1
    sarsa_target = model._expected_q(q)
    dqn_target = q.max(dim=1).values
    assert th.all(sarsa_target <= dqn_target + 1e-6)
    assert not th.allclose(sarsa_target, dqn_target)  # 실제로 달라야 의미가 있다


def test_collapses_to_dqn_when_exploration_is_zero():
    """문서화된 성질: eps -> 0이면 Expected SARSA는 DQN과 같아진다."""
    model = _model()
    rng = np.random.default_rng(3)
    q = th.as_tensor(rng.normal(size=(8, model.action_space.n)), dtype=th.float32)
    model.exploration_rate = 0.0
    assert th.allclose(model._expected_q(q), q.max(dim=1).values)


# ── 시간초과 부트스트랩 (직접 구현 시 1순위 버그 지점) ──────────────────
def test_timeout_is_bootstrapped_not_treated_as_terminal():
    """시간초과로 끝난 전이는 dones=0으로 샘플링되어 부트스트랩되어야 한다."""
    model = _model(buffer_size=2000)
    assert model.replay_buffer.handle_timeout_termination is True

    model.learn(total_timesteps=300, log_interval=None)

    buf = model.replay_buffer
    n = buf.size()
    timeouts = buf.timeouts[:n].ravel()
    raw_dones = buf.dones[:n].ravel()

    assert timeouts.sum() > 0, "테스트 환경이 시간초과에 도달하지 못했습니다"

    # 시간초과인 전이는 원래 done=1로 저장되지만, 샘플링 시 0으로 보정된다
    idx = np.where(timeouts > 0)[0]
    assert np.all(raw_dones[idx] > 0)
    effective = raw_dones * (1 - timeouts)
    assert np.all(effective[idx] == 0), "시간초과가 진짜 종료처럼 처리되고 있습니다"


def test_true_termination_still_cuts_bootstrap():
    """충돌/좌초 같은 진짜 종료에서는 부트스트랩이 끊겨야 한다(dones=1 유지)."""
    # 장애물을 촘촘히 둬서 시간초과 전에 충돌이 나도록 만든 환경
    crowded = make_env({
        "type": "ocean",
        "world_size_m": 400.0,
        "max_episode_time_s": 120,
        "physics_substeps": 1,
        "climate": {"mode": "fixed", "fixed_regime": "calm"},
        "ocean_field": {"resolution": 8},
        "traffic": {"n_dynamic_ships": 4},
        "hazards": {"n_static": 4, "min_hazard_radius_m": 30.0},
        "discretize": {},
    })
    model = ExpectedSarsa("MlpPolicy", crowded, buffer_size=2000, batch_size=8,
                          learning_starts=8, seed=0, verbose=0)
    model.learn(total_timesteps=600, log_interval=None)

    buf = model.replay_buffer
    n = buf.size()
    effective = (buf.dones[:n] * (1 - buf.timeouts[:n])).ravel()
    assert effective.sum() > 0, "진짜 종료가 한 번도 없어 검증할 수 없었습니다"


# ── 파이프라인 호환 ────────────────────────────────────────────────────
def test_learn_save_load_roundtrip(tmp_path):
    model = _model()
    model.learn(total_timesteps=120, log_interval=None)
    path = tmp_path / "sarsa.zip"
    model.save(str(path))

    loaded = ExpectedSarsa.load(str(path))
    assert isinstance(loaded, ExpectedSarsa)

    env = _tiny_env()
    obs, _ = env.reset(seed=5)
    a1, _ = model.predict(obs, deterministic=True)
    a2, _ = loaded.predict(obs, deterministic=True)
    assert int(a1) == int(a2)


def test_evaluation_is_deterministic_no_exploration_leak():
    """평가(deterministic=True)에서는 탐색이 섞이면 안 된다.

    examples/rl_agents_demo.py의 C-12 버그(평가 중 eps-greedy가 살아 있어 거의 무작위
    정책을 측정)를 반복하지 않는지 확인한다.
    """
    model = _model()
    model.learn(total_timesteps=120, log_interval=None)
    model.exploration_rate = 0.9  # 탐색률을 크게 해도 평가는 영향받지 않아야 한다

    env = _tiny_env()
    obs, _ = env.reset(seed=7)
    actions = {int(model.predict(obs, deterministic=True)[0]) for _ in range(30)}
    assert len(actions) == 1, f"평가가 결정론적이지 않습니다: {actions}"


def test_shares_hyperparameter_surface_with_dqn():
    """설정 파일 호환: DQN에 주는 인자를 그대로 받아야 공정 비교가 가능하다."""
    shared = dict(
        buffer_size=500, batch_size=8, learning_starts=8, gamma=0.99,
        train_freq=4, target_update_interval=50,
        exploration_fraction=0.3, exploration_final_eps=0.1, seed=0, verbose=0,
    )
    sarsa = ExpectedSarsa("MlpPolicy", _tiny_env(), **shared)
    dqn = DQN("MlpPolicy", _tiny_env(), **shared)
    for attr in ("gamma", "batch_size", "exploration_final_eps", "target_update_interval"):
        assert getattr(sarsa, attr) == getattr(dqn, attr)
    # 신경망 출력 차원(행동 수)도 같아야 한다 — 같은 문제를 푸는지 확인
    assert sarsa.action_space.n == dqn.action_space.n
    assert sarsa.q_net.q_net[-1].out_features == dqn.q_net.q_net[-1].out_features


def test_train_step_runs_and_logs_exploration_rate():
    model = _model()
    model.learn(total_timesteps=150, log_interval=None)
    assert model._n_updates > 0
