"""Dueling Q-network 검증.

환경을 바꾸지 않고 가치기반의 행동 분해능을 높이려는 시도다. 그러려면
(1) Q = V + (A − mean A) 분해가 정확하고, (2) 용량이 baseline과 비슷해
"파라미터가 늘어서 좋아진 것"이 아님이 보장돼야 한다.
"""
import numpy as np
import torch as th
from stable_baselines3 import DQN

from src.algos import resolve_policy
from src.algos.dueling import DuelingDQNPolicy, DuelingQNetwork
from src.utils import make_env

ENV = {
    "type": "ocean", "world_size_m": 400.0, "max_episode_time_s": 40,
    "physics_substeps": 1, "ocean_field": {"resolution": 8},
    "climate": {"mode": "fixed", "fixed_regime": "calm"},
    "traffic": {"n_dynamic_ships": 1}, "hazards": {"n_static": 1},
    "discretize": {},
}


def _model(policy):
    env = make_env(ENV)
    env.reset(seed=0)
    return DQN(policy, env, seed=0, verbose=0, device="cpu", buffer_size=1000,
               learning_starts=10), env


def test_resolve_policy_maps_only_known_names():
    assert resolve_policy("DuelingMlpPolicy") is DuelingDQNPolicy
    assert resolve_policy("MlpPolicy") == "MlpPolicy", "SB3 기본은 그대로 넘겨야 한다"


def test_q_equals_value_plus_centered_advantage():
    """분해가 정확해야 한다 — Q = V + (A − mean A)."""
    m, env = _model(DuelingDQNPolicy)
    obs = np.array([env.observation_space.sample() for _ in range(16)], dtype=np.float32)
    x = th.as_tensor(obs)
    net = m.policy.q_net
    assert isinstance(net, DuelingQNetwork)
    with th.no_grad():
        q = net(x)
        v, a = net.value_and_advantage(x)
    np.testing.assert_allclose((v + a).numpy(), q.numpy(), rtol=1e-5, atol=1e-5)
    env.close()


def test_advantage_is_centered():
    """평균을 빼지 않으면 V와 A의 분해가 유일하지 않다."""
    m, env = _model(DuelingDQNPolicy)
    x = th.as_tensor(np.array([env.observation_space.sample() for _ in range(8)],
                              dtype=np.float32))
    with th.no_grad():
        _, a = m.policy.q_net.value_and_advantage(x)
    np.testing.assert_allclose(a.mean(dim=1).numpy(), 0.0, atol=1e-6)
    env.close()


def test_output_shape_matches_action_space():
    m, env = _model(DuelingDQNPolicy)
    x = th.as_tensor(np.array([env.observation_space.sample()], dtype=np.float32))
    with th.no_grad():
        q = m.policy.q_net(x)
    assert q.shape == (1, env.action_space.n)
    env.close()


def test_parameter_count_stays_comparable():
    """용량이 크게 늘면 '표현력이 늘어서 좋아진 것'과 구분할 수 없다."""
    base, e1 = _model("MlpPolicy")
    duel, e2 = _model(DuelingDQNPolicy)
    nb = sum(p.numel() for p in base.policy.parameters())
    nd = sum(p.numel() for p in duel.policy.parameters())
    assert nd < nb * 1.15, f"파라미터가 너무 늘었다: {nb:,} -> {nd:,}"
    e1.close(); e2.close()


def test_unused_qnet_is_removed():
    """부모가 만든 q_net이 남아 있으면 옵티마이저가 죽은 파라미터를 갱신한다."""
    m, env = _model(DuelingDQNPolicy)
    names = [n for n, _ in m.policy.q_net.named_parameters()]
    assert not any(n.startswith("q_net.") for n in names), names
    env.close()


def test_learns_without_error():
    """짧게 돌려 역전파·타깃 갱신이 정상인지 확인."""
    m, env = _model(DuelingDQNPolicy)
    m.learn(total_timesteps=120)
    obs, _ = env.reset(seed=1)
    a, _ = m.predict(obs, deterministic=True)
    assert 0 <= int(a) < env.action_space.n
    env.close()


def test_works_with_expected_sarsa():
    """Dueling은 신경망 구조라 타깃 수식과 무관하게 붙어야 한다."""
    from src.algos import ExpectedSarsa

    env = make_env(ENV)
    env.reset(seed=0)
    m = ExpectedSarsa(DuelingDQNPolicy, env, seed=0, verbose=0, device="cpu",
                      buffer_size=1000, learning_starts=10)
    m.learn(total_timesteps=120)
    assert isinstance(m.policy.q_net, DuelingQNetwork)
    env.close()
