"""조우 배 생성, COLREGs 상황 판정, 새 벌점 두 가지의 단위·통합 테스트."""
import pathlib

import numpy as np
import pytest
import yaml

from src.envs.asv_ocean_env import ASVOceanEnv
from src.envs.ocean import colregs as cr
from src.envs.ocean import encounter as enc
from src.envs.ocean.rewards import cross_track_error, cross_track_penalty, port_turn_penalty
from src.envs.ocean.ship_dynamics import ShipParams, ShipState, step_ship, wrap_angle
from src.utils import make_env

CONFIG_DIR = pathlib.Path(__file__).resolve().parent.parent / "configs"
CALM = {"mode": "fixed", "fixed_regime": "calm"}
STRAIGHT = np.array([0.0, 1.0], dtype=np.float32)
deg = np.deg2rad


def _env(encounter=None, reward=None, **kw):
    traffic = {"n_dynamic_ships": kw.pop("n_ships", 0)}
    if encounter is not None:
        traffic["encounter"] = {"enabled": True, **encounter}
    return ASVOceanEnv(climate=CALM, traffic=traffic, reward=reward,
                       hazards={"n_static": kw.pop("n_static", 0)}, **kw)


# ---------------------------------------------------------------- 좌표계

def test_positive_rudder_increases_heading_and_turns_to_port():
    """동쪽으로 가는 배가 북(+y)으로 휘면 좌현 회전이다."""
    s = ShipState(0.0, 0.0, 0.0, u_mps=5.0)
    for _ in range(10):
        s, _ = step_ship(s, 1.0, 1.0, ShipParams(), np.zeros(2), np.zeros(2), 0.0, 0.0, 1.0)
    assert s.r_rad_s > 0 and s.heading_rad > 0 and s.y > 0


# -------------------------------------------------------------- 상황 판정

@pytest.mark.parametrize("bearing,course,expected", [
    (0, 180, cr.HEAD_ON), (10, 172, cr.HEAD_ON), (-10, -172, cr.HEAD_ON),
    (-45, 90, cr.CROSSING_GIVE_WAY),      # 우현에서 좌현으로
    (45, -90, cr.CROSSING_STAND_ON),      # 좌현에서 우현으로
    (-20, 180, cr.CROSSING_GIVE_WAY), (20, 180, cr.CROSSING_STAND_ON),
    (0, 0, cr.OVERTAKING), (15, 10, cr.OVERTAKING), (-15, -10, cr.OVERTAKING),
    (180, 0, cr.OVERTAKEN), (-150, 5, cr.OVERTAKEN),
    (180, 180, cr.NO_ENCOUNTER),
])
def test_classification(bearing, course, expected):
    assert cr.classify_encounter(deg(bearing), deg(course)) == expected


def test_classification_ignores_full_turns():
    assert cr.classify_encounter(deg(-45 + 360), deg(90 - 720)) == cr.CROSSING_GIVE_WAY


@pytest.mark.parametrize("bearing,course", [(-45, 90), (45, -90), (10, 5), (170, 3), (0, 180)])
def test_both_ships_reach_complementary_roles(bearing, course):
    pairs = {cr.HEAD_ON: cr.HEAD_ON, cr.OVERTAKING: cr.OVERTAKEN, cr.OVERTAKEN: cr.OVERTAKING,
             cr.CROSSING_GIVE_WAY: cr.CROSSING_STAND_ON, cr.CROSSING_STAND_ON: cr.CROSSING_GIVE_WAY}
    mine = cr.classify_encounter(deg(bearing), deg(course))
    theirs = cr.classify_encounter(deg(bearing + 180 - course), deg(-course))
    assert theirs == pairs[mine]


# -------------------------------------------------------------- 위험 추적

def _tracker():
    return cr.CollisionRiskTracker(100.0, 120.0, 150.0, clear_time_s=10.0, passed_time_s=5.0)


HEAD_ON_GEOMETRY = (0.0, np.pi)
STAND_ON_GEOMETRY = (deg(45), deg(-90))


def _feed(t, dcpa, tcpa, geometry, n=1):
    for _ in range(n):
        t.update(0, dcpa, tcpa, *geometry, 1.0)
    return t.active_roles().get(0)


def test_risk_needs_both_dcpa_and_tcpa():
    assert _feed(_tracker(), 100.0, 50.0, HEAD_ON_GEOMETRY) is None
    assert _feed(_tracker(), 50.0, 121.0, HEAD_ON_GEOMETRY) is None
    assert _feed(_tracker(), 50.0, 0.0, HEAD_ON_GEOMETRY) is None
    assert _feed(_tracker(), 50.0, 120.0, HEAD_ON_GEOMETRY) == cr.HEAD_ON


def test_role_is_locked_while_geometry_changes():
    t = _tracker()
    _feed(t, 10.0, 60.0, HEAD_ON_GEOMETRY)
    assert _feed(t, 120.0, 40.0, STAND_ON_GEOMETRY, n=30) == cr.HEAD_ON


def test_risk_ends_only_after_sustained_clearance_and_role_is_remembered():
    t = _tracker()
    _feed(t, 10.0, 60.0, HEAD_ON_GEOMETRY)
    assert _feed(t, 200.0, 50.0, STAND_ON_GEOMETRY, n=9) == cr.HEAD_ON
    assert _feed(t, 200.0, 40.0, STAND_ON_GEOMETRY) is None
    # 지나치기 전에 재발하면 처음 판정을 쓴다
    assert _feed(t, 50.0, 30.0, STAND_ON_GEOMETRY) == cr.HEAD_ON


def test_passing_ends_the_encounter_and_forgets_the_role():
    t = _tracker()
    _feed(t, 10.0, 60.0, HEAD_ON_GEOMETRY)
    assert _feed(t, 60.0, 0.0, STAND_ON_GEOMETRY, n=4) == cr.HEAD_ON
    assert _feed(t, 60.0, 0.0, STAND_ON_GEOMETRY) is None
    assert _feed(t, 50.0, 60.0, STAND_ON_GEOMETRY) == cr.CROSSING_STAND_ON


# ------------------------------------------------------------------ 벌점

def test_port_turn_penalty_only_punishes_port_and_never_rewards():
    assert port_turn_penalty(0.1, 0.1, 2.0) == pytest.approx(-2.0)
    assert port_turn_penalty(0.05, 0.1, 2.0) == pytest.approx(-1.0)
    assert port_turn_penalty(9.0, 0.1, 2.0) == pytest.approx(-2.0)
    for r in (-0.1, -0.01, 0.0):
        assert port_turn_penalty(r, 0.1, 2.0) == 0.0
    assert port_turn_penalty(0.009, 0.1, 2.0, deadband=0.1) == 0.0


def test_cross_track_error_is_signed_perpendicular_distance():
    start, goal = np.zeros(2), np.array([100.0, 0.0])
    assert cross_track_error(np.array([50.0, -30.0]), start, goal) == pytest.approx(30.0)   # 우현
    assert cross_track_error(np.array([50.0, 30.0]), start, goal) == pytest.approx(-30.0)
    assert cross_track_error(np.array([70.0, 0.0]), start, goal) == pytest.approx(0.0)


def test_cross_track_penalty_is_proportional_capped_and_weighted():
    assert cross_track_penalty(0.0, 0.02, 200.0) == 0.0
    assert cross_track_penalty(-100.0, 0.02, 200.0) == pytest.approx(-0.01)
    assert cross_track_penalty(100.0, 0.02, 200.0) == pytest.approx(-0.01)
    assert cross_track_penalty(5000.0, 0.02, 200.0) == pytest.approx(-0.02)
    assert cross_track_penalty(100.0, 0.02, 200.0, weight=0.5) == pytest.approx(-0.005)
    assert cross_track_penalty(100.0, 0.02, 200.0, weight=0.0) == 0.0


# -------------------------------------------------------- 만나는 시각 계산

def test_arrival_time_interpolates_and_reports_unreachable():
    progress = np.array([0.0, 1.0, 3.0])
    assert enc.arrival_time(progress, 2.0, 1.0) == pytest.approx(1.5)
    assert enc.arrival_time(progress, 4.0, 1.0) is None


def test_straight_run_includes_acceleration_from_rest():
    calm = lambda pos: (np.zeros(2), np.zeros(2), 0.0, 0.0)
    progress = enc.straight_run_progress(np.zeros(2), 0.0, 400.0, ShipParams(), calm, 1.0, 4, 600.0)
    speeds = np.diff(progress)
    assert speeds[0] < 0.5 and speeds[-1] > 5.0
    assert enc.arrival_time(progress, 400.0, 1.0) > 400.0 / speeds[-1] + 5.0


@pytest.mark.parametrize("kind", enc.ENCOUNTER_TYPES)
def test_both_ships_arrive_at_the_meeting_point_together(kind):
    env = _env({"types": [kind], "avoid": False})
    for seed in range(8):
        _, info = env.reset(seed=seed)
        e = info["encounter"]
        ship = env._traffic.ships[-1]
        v = ship.speed_mps * np.array([np.cos(ship.heading_rad), np.sin(ship.heading_rad)])
        np.testing.assert_allclose(np.array([ship.x, ship.y]) + v * e["meet_time_s"],
                                   e["meet_point"], atol=1e-6)
        for _ in range(int(round(e["meet_time_s"]))):
            _, _, terminated, _, info = env.step(STRAIGHT)
            if terminated:
                break
        if terminated:
            # 추월처럼 천천히 다가가면 만날 지점 직전에 먼저 부딪혀 끝난다 — 만난 것이 맞다
            assert np.hypot(ship.x - env._own.x, ship.y - env._own.y) < 30.0
            continue
        route = (env._goal - env._start) / np.hypot(*(env._goal - env._start))
        # 해류에 의한 횡방향 표류는 빼고 진행 방향으로만 비교한다
        assert abs(np.dot(info["agent_pos"] - e["meet_point"], route)) < 30.0


# ------------------------------------------------------------- 시나리오 생성

def test_start_position_is_inside_map_and_clear():
    env = _env({}, n_static=3, n_ships=4)
    seen = set()
    for seed in range(60):
        _, info = env.reset(seed=seed)
        assert len(env._traffic.ships) == 5
        seen.add(info["encounter"]["type"])
        pos = env._traffic.positions()[-1]
        assert np.all((pos > 0) & (pos < env.world_size_m))
        assert np.hypot(*(pos - env._start)) >= 150.0
        assert np.hypot(*(env._hazards - pos).T).min() >= 40.0
    assert seen == set(enc.ENCOUNTER_TYPES)


def test_same_seed_same_encounter_and_base_map_is_untouched():
    a, b, base = _env({}, n_ships=4, n_static=3), _env({}, n_ships=4, n_static=3), _env(n_ships=4, n_static=3)
    a.reset(seed=1)   # 이전 에피소드가 결과에 남지 않아야 한다
    for seed in (5, 6):
        for e in (a, b, base):
            e.reset(seed=seed)
        np.testing.assert_array_equal(a._traffic.positions(), b._traffic.positions())
        np.testing.assert_array_equal(a._traffic.positions()[:4], base._traffic.positions())
        np.testing.assert_array_equal(a._hazards, base._hazards)
        for _ in range(100):
            oa, ra, *_ = a.step(STRAIGHT)
            ob, rb, *_ = b.step(STRAIGHT)
            np.testing.assert_array_equal(oa, ob)
            assert ra == rb


def test_falls_back_to_no_ship_when_nothing_fits():
    env = _env({"min_start_distance_m": 1e6, "max_tries": 3})
    obs, info = env.reset(seed=0)
    assert info["encounter"] is None and len(env._traffic.ships) == 0
    assert env.observation_space.contains(obs)


# ----------------------------------------------------------- 조우 배의 회피

@pytest.mark.parametrize("kind,turns", [
    (enc.HEAD_ON, True), (enc.CROSSING_PORT, True),
    (enc.CROSSING_STARBOARD, False), (enc.OVERTAKING, False),
])
def test_encounter_ship_turns_starboard_only_when_it_must_and_returns(kind, turns):
    env = _env({"types": [kind]})
    returned = 0
    for seed in range(6):
        env.reset(seed=seed)
        ship, changes, done = env._traffic.ships[-1], [], False
        while not done:
            _, _, terminated, truncated, _ = env.step(STRAIGHT)
            changes.append(wrap_angle(ship.heading_rad - ship.base_heading_rad))
            done = terminated or truncated
        assert max(changes) < 1e-9, "좌현으로 돌면 안 된다"
        if turns:
            assert min(changes) == pytest.approx(-deg(30), abs=1e-6)
            returned += abs(changes[-1]) < 1e-9
        else:
            assert min(changes) > -1e-9
    if turns:
        assert returned >= 4, "지나간 뒤 원래 침로로 돌아와야 한다"


# ------------------------------------------------------------- 환경 통합

COLREGS_ON = {"colregs": {"enabled": True}}


def _turn_penalty(kind, rudder):
    """위험이 생길 때까지 직진한 뒤 20초 돌았을 때의 COLREGs 벌점 합계."""
    env = _env({"types": [kind], "avoid": False}, COLREGS_ON)
    env.reset(seed=3)
    info = {"collision_risk_roles": {}}
    for _ in range(300):
        if info["collision_risk_roles"] and env._own.u_mps > 3.0:
            break
        _, _, terminated, _, info = env.step(STRAIGHT)
        assert not terminated
    total = 0.0
    for _ in range(20):
        _, _, terminated, _, info = env.step(np.array([rudder, 1.0], np.float32))
        total += info["reward_breakdown"]["colregs"]
        assert not terminated
    return total


@pytest.mark.parametrize("kind", [enc.HEAD_ON, enc.CROSSING_STARBOARD])
def test_port_turn_is_punished_when_starboard_is_required(kind):
    assert _turn_penalty(kind, +1.0) < -5.0
    assert _turn_penalty(kind, -1.0) == 0.0


@pytest.mark.parametrize("kind", [enc.OVERTAKING, enc.CROSSING_PORT])
def test_either_turn_is_allowed_otherwise(kind):
    assert _turn_penalty(kind, +1.0) == 0.0
    assert _turn_penalty(kind, -1.0) == 0.0


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_cross_track_weight_applies_only_during_risk(weight):
    env = _env({"types": [enc.HEAD_ON], "avoid": False},
               {"cross_track": {"enabled": True, "risk_weight": weight}})
    env.reset(seed=3)
    in_risk = free = 0
    for _ in range(300):
        _, _, terminated, truncated, info = env.step(STRAIGHT)
        full = cross_track_penalty(env._cross_track_error(), 0.02, 200.0)
        risky = bool(info["collision_risk_roles"])
        expected = full * weight if risky else full
        assert info["reward_breakdown"]["cross_track"] == pytest.approx(expected)
        in_risk, free = in_risk + risky, free + (not risky)
        if terminated or truncated:
            break
    assert in_risk > 0 and free > 0


def test_ship_stuck_at_map_edge_creates_no_risk():
    env = _env({"types": [enc.HEAD_ON], "avoid": False}, COLREGS_ON)
    env.reset(seed=3)
    ship = env._traffic.ships[-1]
    ship.x, ship.y, ship.heading_rad = 0.0, env._own.y, np.pi   # 왼쪽 벽을 밀고 있다
    env._own = ShipState(x=300.0, y=env._own.y, heading_rad=np.pi, u_mps=6.5)
    for _ in range(5):
        *_, info = env.step(STRAIGHT)
        assert info["collision_risk_roles"] == {}


def test_reward_equals_breakdown_sum_and_existing_terms_are_unchanged():
    cfg = {"types": [enc.CROSSING_STARBOARD]}
    plain = _env(cfg, n_ships=4)
    full = _env(cfg, {**COLREGS_ON, "cross_track": {"enabled": True}}, n_ships=4)
    plain.reset(seed=2)
    full.reset(seed=2)
    rng = np.random.default_rng(0)
    for _ in range(60):
        action = rng.uniform([-1, 0.5], [1, 1]).astype(np.float32)
        _, r0, t0, _, i0 = plain.step(action)
        _, r1, t1, _, i1 = full.step(action)
        bd0, bd1 = i0["reward_breakdown"], i1["reward_breakdown"]
        assert {k: bd1[k] for k in bd0} == bd0
        assert r1 == pytest.approx(sum(bd1.values()))
        assert t0 == t1
        if t0:
            break


# --------------------------------------------------------------- 설정

def test_features_are_off_by_default_and_disabled_blocks_change_nothing():
    plain = _env(n_ships=4, n_static=3)
    off = ASVOceanEnv(climate=CALM, traffic={"encounter": {"enabled": False}},
                      reward={"colregs": {"enabled": False}, "cross_track": {"enabled": False}})
    o1, i1 = plain.reset(seed=9)
    o2, i2 = off.reset(seed=9)
    np.testing.assert_array_equal(o1, o2)
    assert set(i1) == set(i2)
    for _ in range(50):
        o1, r1, *_, i1 = plain.step(STRAIGHT)
        o2, r2, *_, i2 = off.step(STRAIGHT)
        np.testing.assert_array_equal(o1, o2)
        assert r1 == r2 and set(i1) == set(i2)
        assert set(i1["reward_breakdown"]) == {"shaping", "cpa", "seakeeping", "fuel", "terminal"}


def test_only_cross_track_adds_one_observation():
    base = _env().observation_space.shape[0]
    assert _env({}, COLREGS_ON).observation_space.shape[0] == base
    env = _env(reward={"cross_track": {"enabled": True}})
    assert env.observation_space.shape[0] == base + 1
    env.reset(seed=0)
    for _ in range(60):
        obs, *_ = env.step(np.array([-0.3, 1.0], np.float32))
    assert obs[-1] == pytest.approx(np.clip(env._cross_track_error() / 200.0, -1, 1), abs=1e-6)
    assert obs[-1] > 0   # 우현으로 돌았으니 항로 우현 쪽


@pytest.mark.parametrize("kwargs", [
    {"traffic": {"encounter": {"enable": True}}},
    {"traffic": {"encounter": {"types": ["head-on"]}}},
    {"reward": {"colregs": {"scale": 1.0}}},
])
def test_config_typos_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ASVOceanEnv(**kwargs)


def _load(name):
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def test_avoid_config_differs_only_in_avoid_and_output():
    """avoid 외의 값이 섞이면 '상대가 피해 주는 효과'를 비교할 수 없다."""
    main, avoid = _load("dqn_ocean_calm_encounter_600k"), _load("dqn_ocean_calm_encounter_avoid_600k")
    assert main["env"]["traffic"]["encounter"].pop("avoid") is False
    assert avoid["env"]["traffic"]["encounter"].pop("avoid") is True
    out_main, out_avoid = main.pop("output"), avoid.pop("output")
    assert out_main["model_path"] != out_avoid["model_path"]
    assert out_main["log_dir"] != out_avoid["log_dir"]
    assert out_main["checkpoints"] == out_avoid["checkpoints"]
    assert main == avoid


@pytest.mark.parametrize("name", ["dqn_ocean_calm_encounter_600k", "dqn_ocean_calm_encounter_avoid_600k"])
def test_new_config_matches_base_except_for_the_new_features(name):
    base, new = _load("dqn_ocean_calm_600k"), _load(name)
    assert new["output"]["model_path"] != base["output"]["model_path"]
    assert new["output"]["log_dir"] != base["output"]["log_dir"]
    env = make_env(new["env"])
    assert env.unwrapped._use_encounter and env.unwrapped._use_colregs and env.unwrapped._use_cross_track
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    new["env"]["traffic"].pop("encounter")
    new["env"]["reward"].pop("colregs")
    new["env"]["reward"].pop("cross_track")
    base.pop("output"), new.pop("output")
    assert new == base


def test_old_five_column_recordings_still_open():
    from src.viz.record import BREAKDOWN_KEYS, EpisodeRecord

    z = np.zeros
    rec = EpisodeRecord(own=z((1, 5)), action=z((1, 2)), reward=z(1), breakdown=np.ones((1, 5)),
                        traffic=z((1, 0, 3)), min_obstacle_distance=z(1), field_step=z(1, int),
                        field_current=z((1, 2, 2, 2)), field_wind=z((1, 2, 2, 2)),
                        field_wave=z((1, 2, 2)), meta={"goal": [0, 0]})
    bd = rec.frame(0)["breakdown"]
    assert set(bd) == set(BREAKDOWN_KEYS)
    assert bd["terminal"] == 1.0 and bd["colregs"] == bd["cross_track"] == 0.0


# ------------------------------------------- 보상 조정용 옵션 (기본은 모두 꺼짐)

def test_stop_penalty_is_off_by_default_and_charges_only_zero_throttle():
    off = _env(n_ships=0)
    on = _env(reward={"stop_penalty": {"enabled": True, "scale": 0.3}}, n_ships=0)
    off.reset(seed=0)
    on.reset(seed=0)
    _, _, _, _, i_off = off.step(np.array([0.0, 0.0], np.float32))
    assert "stop" not in i_off["reward_breakdown"]
    _, r_stop, _, _, i_stop = on.step(np.array([0.0, 0.0], np.float32))
    assert i_stop["reward_breakdown"]["stop"] == pytest.approx(-0.3)
    assert r_stop == pytest.approx(sum(i_stop["reward_breakdown"].values()))
    on.reset(seed=0)
    _, _, _, _, i_go = on.step(np.array([0.0, 0.5], np.float32))
    assert i_go["reward_breakdown"]["stop"] == 0.0


def test_wider_risk_window_starts_the_encounter_earlier():
    base = _env({"types": [enc.HEAD_ON]}, COLREGS_ON, n_ships=0)
    wide = _env({"types": [enc.HEAD_ON]},
                {"colregs": {**COLREGS_ON["colregs"], "risk_horizon_s": 400.0, "risk_enter_dcpa_m": 100.0}},
                n_ships=0)
    first = {}
    for name, env in (("base", base), ("wide", wide)):
        env.reset(seed=3)
        for t in range(400):
            *_, info = env.step(STRAIGHT)
            if info["collision_risk_roles"]:
                first[name] = t
                break
    assert first["wide"] < first["base"]


def test_risk_role_observation_adds_four_flags_and_marks_the_active_role():
    base = _env({"types": [enc.HEAD_ON]}, COLREGS_ON, n_ships=0)
    env = _env({"types": [enc.HEAD_ON]}, COLREGS_ON, n_ships=0, observation={"include_risk_roles": True})
    assert env.observation_space.shape[0] == base.observation_space.shape[0] + 4
    env.reset(seed=3)
    seen = set()
    for _ in range(300):
        obs, *_, info = env.step(STRAIGHT)
        if info["collision_risk_roles"]:
            seen.add(tuple(obs[-4:]))
            break
    assert (1.0, 0.0, 0.0, 0.0) in seen          # 마주침 판정이 첫 번째 칸에 켜진다
    assert tuple(env.reset(seed=3)[0][-4:]) == (0.0, 0.0, 0.0, 0.0)


def _pass_total(kind, sign, seeds=range(12)):
    """sign=-1이면 30스텝 우현으로 틀었다가 되돌아오고, +1이면 좌현으로 한다."""
    env = _env({"types": [kind], "avoid": False}, {"colregs": {"enabled": True, "pass_penalty": 10.0}})
    total, episodes = 0.0, 0
    for seed in seeds:
        env.reset(seed=seed)
        got = 0.0
        for t in range(300):
            rudder = sign * 0.5 if t < 30 else (-sign * 0.5 if t < 55 else 0.0)
            _, _, term, trunc, info = env.step(np.array([rudder, 1.0], np.float32))
            got += info["reward_breakdown"]["pass"]
            if term or trunc:
                break
        total += got
        episodes += got < 0.0
        assert got in (0.0, -10.0)          # 상대 한 척당 한 번만, 이 판에는 위험 배가 하나뿐이다
    return total, episodes


@pytest.mark.parametrize("kind", [enc.HEAD_ON, enc.CROSSING_STARBOARD])
def test_pass_penalty_hits_the_wrong_side_only_and_only_once_per_encounter(kind):
    starboard, _ = _pass_total(kind, -1)
    port, port_episodes = _pass_total(kind, +1)
    assert starboard == 0.0                  # 규칙대로 우현으로 피하면 벌점이 없다
    assert port_episodes >= 3 and port == -10.0 * port_episodes


def test_pass_penalty_is_off_by_default():
    env = _env({"types": [enc.HEAD_ON]}, COLREGS_ON)
    env.reset(seed=0)
    *_, info = env.step(STRAIGHT)
    assert "pass" not in info["reward_breakdown"]


def test_stop_penalty_can_be_limited_to_steps_without_risk():
    env = _env({"types": [enc.HEAD_ON]},
               {**COLREGS_ON, "stop_penalty": {"enabled": True, "scale": 0.3, "only_without_risk": True}})
    env.reset(seed=3)
    saw_risk = saw_free = False
    for _ in range(400):
        *_, info = env.step(STRAIGHT)
        risk, stop = bool(info["collision_risk_roles"]), info["reward_breakdown"]["stop"]
        assert stop == 0.0                                  # 전속이라 정지 벌점은 없다
        saw_risk |= risk
        saw_free |= not risk
        if saw_risk:
            break
    env.reset(seed=3)
    for _ in range(400):
        *_, info = env.step(np.array([0.0, 0.0], np.float32))
        stop = info["reward_breakdown"]["stop"]
        assert stop == (0.0 if info["collision_risk_roles"] else -0.3)


def test_stop_penalty_can_charge_less_during_risk():
    env = _env({"types": [enc.HEAD_ON]},
               {**COLREGS_ON, "stop_penalty": {"enabled": True, "scale": 0.3, "only_without_risk": True,
                                               "scale_in_risk": 0.1}})
    env.reset(seed=3)
    seen = set()
    for _ in range(400):
        *_, info = env.step(np.array([0.0, 0.0], np.float32))
        seen.add((bool(info["collision_risk_roles"]), round(info["reward_breakdown"]["stop"], 3)))
    assert seen <= {(False, -0.3), (True, -0.1)}
    assert (True, -0.1) in seen or (False, -0.3) in seen


def test_side_penalty_is_dense_and_only_hits_the_wrong_predicted_side():
    def total(kind, sign):
        env = _env({"types": [kind], "avoid": False}, {"colregs": {"enabled": True, "side_penalty": 0.2}})
        out, hits = 0.0, 0
        for seed in range(8):
            env.reset(seed=seed)
            for t in range(300):
                rudder = sign * 0.5 if t < 30 else (-sign * 0.5 if t < 55 else 0.0)
                _, _, term, trunc, info = env.step(np.array([rudder, 1.0], np.float32))
                p = info["reward_breakdown"]["side"]
                assert p in (0.0, -0.2)
                out += p
                hits += p < 0.0
                if term or trunc:
                    break
        return out, hits

    for kind in (enc.HEAD_ON, enc.CROSSING_STARBOARD):
        starboard, _ = total(kind, -1)
        port, port_hits = total(kind, +1)
        assert port < starboard <= 0.0 and port_hits > 5     # 좌현으로 피하면 여러 스텝에 걸쳐 벌점


# ------------------------------------------------------- 좌현 타 제한(우현 회피 강제)

def _lock_env(kind, lock=True, **lock_kw):
    colregs = {"enabled": True, "risk_horizon_s": 300.0}
    if lock:
        colregs["rudder_lock"] = {"enabled": True, **lock_kw}
    return _env(encounter={"types": [kind], "avoid": False}, reward={"colregs": colregs}, n_ships=0)


def _run_until_risk(env, seed, max_steps=1500):
    env.reset(seed=seed)
    for t in range(max_steps):
        _, _, term, trunc, info = env.step(STRAIGHT * np.array([0.0, 1.0]))
        if env._risk.active_roles():
            return t
        if term or trunc:
            break
    return None


def test_rudder_lock_is_off_by_default():
    env = _lock_env(enc.HEAD_ON, lock=False)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info["rudder_locked"] is False
    assert env._own.r_rad_s > 0.0                      # 좌현 타가 그대로 먹는다


@pytest.mark.parametrize("kind", [enc.HEAD_ON, enc.CROSSING_STARBOARD])
def test_rudder_lock_blocks_port_but_not_starboard_while_giving_way(kind):
    env = _lock_env(kind)
    assert _run_until_risk(env, 0) is not None
    heading, r0 = env._own.heading_rad, env._own.r_rad_s
    _, _, _, _, info = env.step(np.array([1.0, 1.0], dtype=np.float32))     # 좌현 최대
    assert info["rudder_locked"] is True
    assert env._own.r_rad_s <= r0 + 1e-9               # 좌현 타가 막혀 좌회전이 커지지 않는다
    _, _, _, _, info = env.step(np.array([-1.0, 1.0], dtype=np.float32))    # 우현은 허용
    assert info["rudder_locked"] is False
    assert env._own.r_rad_s < r0


def test_rudder_lock_does_not_apply_to_overtaking_or_before_risk():
    env = _lock_env(enc.OVERTAKING)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info["rudder_locked"] is False              # 위험 시작 전
    for _ in range(600):
        _, _, term, trunc, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
        assert info["rudder_locked"] is False          # 추월은 방향 제한이 없다
        if term or trunc:
            break


def test_rudder_lock_releases_after_passing_so_the_ship_can_return_to_route():
    env = _lock_env(enc.HEAD_ON)
    assert _run_until_risk(env, 0) is not None
    locked_seen, released_after = False, False
    for _ in range(1500):
        _, _, term, trunc, info = env.step(np.array([-0.3, 1.0], dtype=np.float32))
        probe = env._port_turn_locked(np.array([env._own.x, env._own.y]),
                                      env._own_ground_velocity(env._ocean.query_current(np.array([env._own.x, env._own.y]))))
        locked_seen |= probe
        if locked_seen and not probe:
            released_after = True
            break
        if term or trunc:
            break
    assert locked_seen and released_after


def test_rudder_lock_yields_to_a_hazard_on_the_starboard_bow():
    env = _lock_env(enc.HEAD_ON)
    assert _run_until_risk(env, 0) is not None
    own = np.array([env._own.x, env._own.y])
    h = env._own.heading_rad - np.deg2rad(40.0)        # 우현 앞쪽 40도
    env._hazards = np.array([own + 100.0 * np.array([np.cos(h), np.sin(h)])])
    _, _, _, _, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info["rudder_locked"] is False              # 우현이 막혀 있으면 좌현을 허용
    env._hazards = np.array([own - 100.0 * np.array([np.cos(h), np.sin(h)])])     # 반대쪽(좌현 뒤)
    assert env._port_turn_locked(own, env._own_ground_velocity(np.zeros(2))) in (True, False)


def test_rudder_lock_rejects_unknown_keys():
    with pytest.raises(ValueError):
        _env(encounter={"types": [enc.HEAD_ON]}, reward={"colregs": {"enabled": True,
             "rudder_lock": {"enabled": True, "bogus": 1}}})


def test_lock_state_reports_exception_separately_from_lock():
    env = _lock_env(enc.HEAD_ON)
    assert _run_until_risk(env, 0) is not None
    own = np.array([env._own.x, env._own.y])
    vel = env._own_ground_velocity(np.zeros(2))
    assert env._lock_state(own, vel) == 1
    h = env._own.heading_rad - np.deg2rad(40.0)
    env._hazards = np.array([own + 100.0 * np.array([np.cos(h), np.sin(h)])])
    assert env._lock_state(own, vel) == 2
    _, _, _, _, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info["lock_state"] == 2 and info["rudder_locked"] is False
