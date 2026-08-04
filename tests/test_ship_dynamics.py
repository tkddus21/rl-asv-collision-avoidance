"""ocean/ship_dynamics.py 단위테스트 — Gym 불필요, numpy만으로 검증."""
import numpy as np

from src.envs.ocean.ship_dynamics import ShipParams, ShipState, relative_wind, step_ship, wrap_angle

_ZERO = np.array([0.0, 0.0])


def _params() -> ShipParams:
    return ShipParams()


def test_decelerates_toward_zero_with_zero_throttle():
    params = _params()
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=5.0, r_rad_s=0.0)
    for _ in range(20):
        state, _ = step_ship(state, rudder_cmd=0.0, throttle_cmd=0.0, params=params,
                              current_uv=_ZERO, wind_uv=_ZERO, wave_height_m=0.0,
                              wave_dir_rad=0.0, dt_s=1.0, substeps=4)
    assert state.u_mps < 5.0
    assert state.u_mps >= 0.0


def test_accelerates_toward_target_with_full_throttle():
    """전속·무교란 평형 속도가 최대속도의 60% 이상이어야 한다.

    단순히 u > 0 만 확인하면 항력 과대 계상으로 평형 속도가 0.65 m/s(max의 9%)까지
    떨어졌던 캘리브레이션 결함을 잡지 못한다(실제 발생했던 버그).
    """
    params = _params()
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=0.0, r_rad_s=0.0)
    for _ in range(120):
        state, _ = step_ship(state, rudder_cmd=0.0, throttle_cmd=1.0, params=params,
                              current_uv=_ZERO, wind_uv=_ZERO, wave_height_m=0.0,
                              wave_dir_rad=0.0, dt_s=1.0, substeps=4)
    assert state.u_mps > 0.6 * params.max_speed_mps
    assert state.u_mps <= params.max_speed_mps + 1e-6


def test_remains_mobile_in_storm_conditions():
    """폭풍 레짐 평균 조건(정면 맞바람 18 m/s, 파고 4.5 m)에서도 완전히 정지하면 안 된다.

    저항이 추력을 초과해 u가 0에 고정되면 '폭풍 회피 학습'이 아니라
    '폭풍 진입 = 즉시 조종 불능'이 되어 과제 설계가 무너진다(실제 발생했던 버그).
    """
    params = _params()
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=0.0, r_rad_s=0.0)
    headwind = np.array([-18.0, 0.0])
    for _ in range(120):
        state, _ = step_ship(state, rudder_cmd=0.0, throttle_cmd=1.0, params=params,
                              current_uv=_ZERO, wind_uv=headwind, wave_height_m=4.5,
                              wave_dir_rad=0.0, dt_s=1.0, substeps=4)
    assert state.u_mps > 0.5      # 기동 가능
    assert state.u_mps < 0.8 * params.max_speed_mps  # 그래도 유의미하게 느려야 함


def test_rudder_sign_matches_yaw_rate_sign():
    params = _params()
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=3.0, r_rad_s=0.0)

    state_pos, _ = step_ship(state, rudder_cmd=1.0, throttle_cmd=0.5, params=params,
                              current_uv=_ZERO, wind_uv=_ZERO, wave_height_m=0.0,
                              wave_dir_rad=0.0, dt_s=1.0, substeps=4)
    state_neg, _ = step_ship(state, rudder_cmd=-1.0, throttle_cmd=0.5, params=params,
                              current_uv=_ZERO, wind_uv=_ZERO, wave_height_m=0.0,
                              wave_dir_rad=0.0, dt_s=1.0, substeps=4)

    assert state_pos.r_rad_s > 0
    assert state_neg.r_rad_s < 0


def test_zero_rudder_keeps_yaw_rate_near_zero():
    params = _params()
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=3.0, r_rad_s=0.0)
    state, _ = step_ship(state, rudder_cmd=0.0, throttle_cmd=0.5, params=params,
                          current_uv=_ZERO, wind_uv=_ZERO, wave_height_m=0.0,
                          wave_dir_rad=0.0, dt_s=1.0, substeps=4)
    assert abs(state.r_rad_s) < 1e-6


def test_drifts_with_current_even_when_stationary():
    params = _params()
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=0.0, r_rad_s=0.0)
    current = np.array([1.0, 0.5])
    state, _ = step_ship(state, rudder_cmd=0.0, throttle_cmd=0.0, params=params,
                          current_uv=current, wind_uv=_ZERO, wave_height_m=0.0,
                          wave_dir_rad=0.0, dt_s=10.0, substeps=4)
    assert state.x > 0.0
    assert state.y > 0.0


def test_wave_excess_increases_resistance_and_reduces_speed():
    params = _params()
    state_calm = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=0.0, r_rad_s=0.0)
    state_storm = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=0.0, r_rad_s=0.0)
    for _ in range(30):
        state_calm, _ = step_ship(state_calm, 0.0, 1.0, params, _ZERO, _ZERO,
                                   wave_height_m=0.5, wave_dir_rad=0.0, dt_s=1.0, substeps=4)
        state_storm, _ = step_ship(state_storm, 0.0, 1.0, params, _ZERO, _ZERO,
                                    wave_height_m=6.0, wave_dir_rad=0.0, dt_s=1.0, substeps=4)
    assert state_storm.u_mps < state_calm.u_mps


def test_substeps_do_not_destabilize_trajectory():
    params = _params()
    state_coarse = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=2.0, r_rad_s=0.0)
    state_fine = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=2.0, r_rad_s=0.0)
    for _ in range(30):
        state_coarse, _ = step_ship(state_coarse, 0.5, 0.8, params, _ZERO, _ZERO,
                                     0.0, 0.0, dt_s=1.0, substeps=1)
        state_fine, _ = step_ship(state_fine, 0.5, 0.8, params, _ZERO, _ZERO,
                                   0.0, 0.0, dt_s=1.0, substeps=16)
    assert np.hypot(state_coarse.x - state_fine.x, state_coarse.y - state_fine.y) < 50.0
    assert np.all(np.isfinite([state_fine.x, state_fine.y, state_fine.heading_rad, state_fine.u_mps]))


def test_wrap_angle_stays_in_range():
    for value in (10.0, -10.0, 0.0, np.pi, -np.pi, 3 * np.pi):
        wrapped = wrap_angle(value)
        assert -np.pi <= wrapped <= np.pi


def test_relative_wind_zero_when_ship_matches_wind():
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0, u_mps=5.0, r_rad_s=0.0)
    wind_uv = np.array([5.0, 0.0])  # 자선과 같은 방향/속도로 부는 바람 -> 상대풍 0
    speed, angle = relative_wind(state, wind_uv)
    assert speed < 1e-9
