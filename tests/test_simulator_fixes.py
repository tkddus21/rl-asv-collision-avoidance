"""시뮬레이터 수정 옵션 검증: 날씨 반영 조우, 해류 포함 CPA, 해역 경계, 우현 변침."""
import numpy as np
import pytest

from src.baselines import StraightPolicy
from src.envs.asv_ocean_env import ASVOceanEnv
from src.envs.ocean.encounter import weather_track
from src.envs.ocean.rewards import closest_point_of_approach
from src.envs.ocean.ship_dynamics import ShipParams, ShipState, step_ship, wrap_angle
from src.envs.ocean.traffic import OtherShip, TrafficManager

SHIP_BLOCK = -8 * 5     # 관측 맨 뒤의 타선 5척 x 8항목


def _env(regime="moderate", observation=None, **traffic):
    return ASVOceanEnv(climate={"mode": "fixed", "fixed_regime": regime},
                       traffic=traffic, observation=observation)


# ---------------------------------------------------------------- 날씨 반영 조우

@pytest.mark.parametrize("regime", ["calm", "moderate", "storm"])
def test_weather_track_is_exactly_where_the_straight_policy_goes(regime):
    env = _env(regime, n_dynamic_ships=1, encounter_ships=1, encounter_weather=True)
    env.reset(seed=4)
    start = np.array([env._own.x, env._own.y])
    track = weather_track(start, env._goal, env._own.heading_rad, env.ship_params, env._ocean,
                          env.max_episode_time_s, env.dt_s, env.physics_substeps)
    env._traffic.ships, env._hazards = [], np.zeros((0, 2))
    policy = StraightPolicy(env)
    actual = [start]
    for _ in range(min(len(track) - 1, 300)):       # 60초마다 바뀌는 날씨를 여러 번 지난다
        env.step(policy.act())
        actual.append(np.array([env._own.x, env._own.y]))
    np.testing.assert_allclose(actual, track[:len(actual)], atol=1e-3)


@pytest.mark.parametrize("regime", ["calm", "moderate", "storm"])
def test_encounters_meet_the_straight_policy_in_any_weather(regime):
    env = _env(regime, n_dynamic_ships=1, encounter_ships=1, encounter_weather=True, reactive_fraction=0.0)
    closest = []
    for seed in range(12):
        env.reset(seed=seed)
        if env._n_encounters == 0:
            continue
        env._hazards = np.zeros((0, 2))
        policy, best, done = StraightPolicy(env), np.inf, False
        while not done:
            _, _, terminated, truncated, info = env.step(policy.act())
            best, done = min(best, info["min_obstacle_distance"]), terminated or truncated
        closest.append(best)
    assert len(closest) >= 9
    assert np.median(closest) < 31.0


# ---------------------------------------------------------------- 해류 포함 CPA

def test_observed_cpa_matches_the_reward_only_when_current_is_included():
    observed = {}
    for flag in (False, True):
        env = _env("storm", n_dynamic_ships=1, observation={"cpa_includes_current": flag})
        env.reset(seed=2)
        obs = env.step(np.array([0.0, 1.0], dtype=np.float32))[0]
        observed[flag] = obs[SHIP_BLOCK:SHIP_BLOCK + 8]
    own, pos = env._own, np.array([env._own.x, env._own.y])
    ground = own.u_mps * np.array([np.cos(own.heading_rad), np.sin(own.heading_rad)]) + env._ocean.query_current(pos)
    velocity = env._traffic.velocities()[0]
    dcpa, _ = closest_point_of_approach(pos, ground, env._traffic.positions()[0], velocity)
    assert observed[True][5] == pytest.approx(min(dcpa / env.world_size_m, 1.0), abs=1e-5)
    np.testing.assert_allclose(observed[True][3:5], (velocity - ground) / 14.0, atol=1e-5)
    assert not np.allclose(observed[False][3:5], observed[True][3:5], atol=1e-3)


@pytest.mark.parametrize("flag, expected", [(False, 0.0146), (True, 1.0)])
def test_yaw_rate_observation_uses_the_full_range_when_enabled(flag, expected):
    env = _env("calm", n_dynamic_ships=0, observation={"yaw_rate_by_max": flag})
    for rudder in (1.0, -1.0):
        env.reset(seed=0)
        env._own.x, env._own.y, env._hazards = 1000.0, 1000.0, np.zeros((0, 2))
        for _ in range(60):
            obs = env.step(np.array([rudder, 0.5], dtype=np.float32))[0]
        assert obs[4] == pytest.approx(rudder * expected, rel=0.01)


# ---------------------------------------------------------------- 실제 배 근거의 선회

REAL_TURN = {"nomoto_T": 12.0, "nomoto_K": 0.233, "nomoto_ref_speed_mps": 5.83, "turn_drag_coef": 0.11}


def _turning_circle(params, throttle):
    """타각 35도 우현 선회의 (선회종거, 전술직경)을 배 길이의 배수로 잰다."""
    calm = (np.zeros(2), np.zeros(2), 0.0, 0.0)
    state = ShipState(0.0, 0.0, 0.0)
    for _ in range(300):
        state, _ = step_ship(state, 0.0, throttle, params, *calm, 1.0)
    state.x = state.y = turned = 0.0
    advance = None
    while turned < np.pi:
        before = state.heading_rad
        state, _ = step_ship(state, -1.0, throttle, params, *calm, 0.1)
        turned += abs(wrap_angle(state.heading_rad - before))
        if advance is None and turned >= np.pi / 2:
            advance = state.x / params.length_m
    return advance, -state.y / params.length_m


@pytest.mark.parametrize("throttle", [0.3, 0.5, 1.0])
def test_turning_circle_matches_published_ships_at_any_speed(throttle):
    advance, tactical = _turning_circle(ShipParams(**REAL_TURN), throttle)
    assert 2.55 <= advance <= 3.1     # 실선 28.9 m 조사선 2.55~3.09
    assert 2.73 <= tactical <= 3.15   # 같은 배 2.73~3.08


def test_full_speed_turn_matches_the_measured_rate_and_speed_loss():
    """실선 28.9 m 조사선: 12.3노트에서 720도를 도는 데 약 150초."""
    calm = (np.zeros(2), np.zeros(2), 0.0, 0.0)
    params = ShipParams(**REAL_TURN)
    state = ShipState(0.0, 0.0, 0.0)
    for _ in range(300):
        state, _ = step_ship(state, 0.0, 1.0, params, *calm, 1.0)
    straight_speed, turned = state.u_mps, 0.0
    for _ in range(150):
        before = state.heading_rad
        state, _ = step_ship(state, -1.0, 1.0, params, *calm, 1.0)
        turned += abs(wrap_angle(state.heading_rad - before))
    assert np.rad2deg(turned) == pytest.approx(720.0, rel=0.05)
    assert 0.35 <= 1.0 - state.u_mps / straight_speed <= 0.5


def test_stopped_ship_cannot_turn_and_leftover_rotation_dies_out():
    calm = (np.zeros(2), np.zeros(2), 0.0, 0.0)
    params = ShipParams(**REAL_TURN)
    still, _ = step_ship(ShipState(0.0, 0.0, 0.0), 1.0, 0.0, params, *calm, 60.0, substeps=240)
    assert still.heading_rad == 0.0
    spinning = ShipState(0.0, 0.0, 0.0, 0.0, 0.1)
    for _ in range(340):      # 가장 긴 시정수 약 68초의 5배
        spinning, _ = step_ship(spinning, 1.0, 0.0, params, *calm, 1.0)
    assert abs(spinning.r_rad_s) < 0.002


# ---------------------------------------------------------------- 해역 경계

def _traffic(**kwargs):
    return TrafficManager(1, 2000.0, np.random.default_rng(0), **kwargs)


def test_clip_keeps_the_paper_behaviour_and_respawn_brings_in_a_new_ship():
    for boundary in ("clip", "respawn"):
        traffic = _traffic(boundary=boundary)
        traffic.ships = [OtherShip(1999.0, 1000.0, 0.0, 5.0, "straight")]
        own = ShipState(1900.0, 1000.0, 0.0)
        traffic.step(1.0, own)
        ship = traffic.ships[0]
        if boundary == "clip":
            assert (ship.x, ship.heading_rad, ship.speed_mps) == (2000.0, 0.0, 5.0)
            continue
        assert np.hypot(ship.x - own.x, ship.y - own.y) >= 500.0
        before = np.array([ship.x, ship.y])
        traffic.step(1.0, own)
        after = traffic.positions()[0]
        assert np.all((after > 0.0) & (after < 2000.0))     # 안쪽으로 들어온다
        assert np.hypot(*(after - before)) == pytest.approx(ship.speed_mps)


def test_respawn_does_not_change_the_weather():
    """재진입이 몇 번 일어나든 같은 시드의 날씨는 같아야 정책끼리 비교할 수 있다."""
    waves = []
    for ships_gone in (False, True):
        env = _env(boundary="respawn")
        env.reset(seed=1)
        env._hazards = np.zeros((0, 2))
        if ships_gone:
            for ship in env._traffic.ships:
                ship.x, ship.heading_rad, ship.behavior = 1999.0, 0.0, "straight"
        for _ in range(130):
            env._own = ShipState(1000.0, 1000.0, 0.0)
            env.step(np.zeros(2, dtype=np.float32))
        waves.append(env.field_snapshot()["wave"])
    np.testing.assert_array_equal(*waves)


# ---------------------------------------------------------------- 회피 방향

@pytest.mark.parametrize("turn, sign", [("port", 1), ("starboard", -1)])
def test_reactive_ship_turns_to_the_configured_side(turn, sign):
    traffic = _traffic(reaction_turn=turn)
    traffic.ships = [OtherShip(1000.0, 1000.0, np.pi / 2, 4.0, "reactive")]     # 북쪽으로 항해
    for _ in range(5):
        traffic.step(1.0, ShipState(1000.0, 1150.0, -np.pi / 2))
    ship = traffic.ships[0]
    assert np.sign(ship.heading_rad - np.pi / 2) == sign
    assert np.sign(1000.0 - ship.x) == sign      # 좌현이면 서쪽, 우현이면 동쪽


@pytest.mark.parametrize("bad", [{"boundary": "wrap"}, {"reaction_turn": "left"}])
def test_unknown_option_values_are_rejected(bad):
    with pytest.raises(ValueError):
        _env(**bad)
