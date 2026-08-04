"""ocean/rewards.py 단위테스트 — 해석적으로 검증 가능한 케이스로 CPA/셰이핑을 확인."""
import numpy as np

from src.envs.ocean.rewards import (
    closest_point_of_approach,
    cpa_risk_penalty,
    fuel_cost,
    potential_shaping,
    seakeeping_penalty,
)


def test_shaping_positive_when_approaching_goal():
    reward = potential_shaping(prev_dist_m=100.0, next_dist_m=90.0, alpha=0.01, gamma=0.99)
    assert reward > 0.0


def test_shaping_negative_when_receding_from_goal():
    reward = potential_shaping(prev_dist_m=90.0, next_dist_m=100.0, alpha=0.01, gamma=0.99)
    assert reward < 0.0


def test_shaping_zero_when_stationary_relative_to_goal():
    reward = potential_shaping(prev_dist_m=50.0, next_dist_m=50.0, alpha=0.01, gamma=1.0)
    assert abs(reward) < 1e-9


def test_shaping_no_loitering_income_with_default_env_config():
    """환경 기본 설정(shaping_gamma)으로는 원거리 정지 시 셰이핑 보상이 0이어야 한다.

    gamma<1이면 목표에서 먼 곳에 가만히 있는 것만으로 +alpha*d*(1-gamma)가 매 스텝
    발생해, 1800스텝 누적이 목표 보너스(+100)를 넘는 무위도식 유인이 생긴다(실측 확인).
    """
    from src.envs.asv_ocean_env import _DEFAULT_REWARD

    gamma = _DEFAULT_REWARD["shaping_gamma"]
    alpha = _DEFAULT_REWARD["shaping_alpha"]
    idle = potential_shaping(prev_dist_m=1000.0, next_dist_m=1000.0, alpha=alpha, gamma=gamma)
    assert abs(idle) < 1e-9


def test_shaping_telescopes_to_net_progress_when_gamma_is_one():
    # gamma=1이면 경로와 무관하게 누적 셰이핑 = alpha*(시작거리-최종거리)
    dists = [1000.0, 990.0, 995.0, 970.0, 940.0]  # 후퇴 포함 임의 경로
    total = sum(
        potential_shaping(dists[i], dists[i + 1], alpha=0.01, gamma=1.0)
        for i in range(len(dists) - 1)
    )
    assert abs(total - 0.01 * (dists[0] - dists[-1])) < 1e-9


def test_cpa_direct_approach_meets_at_origin():
    # 자선 정지, 타선박이 (10,0)에서 -x 방향 속도1로 직진 -> 10초 후 원점에서 만남
    own_pos = np.array([0.0, 0.0])
    own_vel = np.array([0.0, 0.0])
    other_pos = np.array([10.0, 0.0])
    other_vel = np.array([-1.0, 0.0])
    dcpa, tcpa = closest_point_of_approach(own_pos, own_vel, other_pos, other_vel)
    assert dcpa < 1e-6
    assert abs(tcpa - 10.0) < 1e-6


def test_cpa_parallel_same_velocity_never_closes():
    # 상대속도 0 -> 현재 거리, tcpa=0
    own_pos = np.array([0.0, 0.0])
    own_vel = np.array([2.0, 0.0])
    other_pos = np.array([0.0, 50.0])
    other_vel = np.array([2.0, 0.0])
    dcpa, tcpa = closest_point_of_approach(own_pos, own_vel, other_pos, other_vel)
    assert abs(dcpa - 50.0) < 1e-6
    assert tcpa == 0.0


def test_cpa_receding_returns_current_distance_and_zero_tcpa():
    own_pos = np.array([0.0, 0.0])
    own_vel = np.array([0.0, 0.0])
    other_pos = np.array([10.0, 0.0])
    other_vel = np.array([1.0, 0.0])  # 이미 멀어지는 중
    dcpa, tcpa = closest_point_of_approach(own_pos, own_vel, other_pos, other_vel)
    assert tcpa == 0.0
    assert abs(dcpa - 10.0) < 1e-6


def test_cpa_risk_penalty_zero_outside_safety_domain():
    penalty = cpa_risk_penalty(dcpa_m=200.0, tcpa_s=10.0, safety_domain_m=100.0,
                                time_horizon_s=120.0, scale=5.0)
    assert penalty == 0.0


def test_cpa_risk_penalty_zero_beyond_time_horizon():
    penalty = cpa_risk_penalty(dcpa_m=10.0, tcpa_s=300.0, safety_domain_m=100.0,
                                time_horizon_s=120.0, scale=5.0)
    assert penalty == 0.0


def test_cpa_risk_penalty_negative_when_close_and_imminent():
    penalty = cpa_risk_penalty(dcpa_m=10.0, tcpa_s=5.0, safety_domain_m=100.0,
                                time_horizon_s=120.0, scale=5.0)
    assert penalty < 0.0


def test_cpa_risk_penalty_worse_when_closer():
    far = cpa_risk_penalty(dcpa_m=90.0, tcpa_s=10.0, safety_domain_m=100.0,
                            time_horizon_s=120.0, scale=5.0)
    near = cpa_risk_penalty(dcpa_m=10.0, tcpa_s=10.0, safety_domain_m=100.0,
                             time_horizon_s=120.0, scale=5.0)
    assert near < far


def test_seakeeping_penalty_zero_within_limit():
    assert seakeeping_penalty(wave_height_m=1.0, hs_limit_m=3.0, scale=2.0) == 0.0


def test_seakeeping_penalty_negative_beyond_limit():
    assert seakeeping_penalty(wave_height_m=5.0, hs_limit_m=3.0, scale=2.0) < 0.0


def test_fuel_cost_nonpositive_and_scales_with_throttle():
    low = fuel_cost(throttle_cmd=0.1, rudder_cmd=0.0, relative_current_along_heading_mps=0.0, scale=0.01)
    high = fuel_cost(throttle_cmd=1.0, rudder_cmd=0.0, relative_current_along_heading_mps=0.0, scale=0.01)
    assert low <= 0.0 and high <= 0.0
    assert high < low  # 스로틀이 클수록 페널티가 더 커야 함(더 음수)


def test_fuel_cost_worse_with_adverse_current():
    favorable = fuel_cost(throttle_cmd=0.5, rudder_cmd=0.0, relative_current_along_heading_mps=1.0, scale=0.01)
    adverse = fuel_cost(throttle_cmd=0.5, rudder_cmd=0.0, relative_current_along_heading_mps=-1.0, scale=0.01)
    assert adverse < favorable
