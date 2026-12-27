"""보상 구성요소: 포텐셜 셰이핑 / CPA 근접위험 / 안전운항한계 / 연료비용.

Env에서 분리해 두어 Gymnasium 없이도 순수 함수로 단위테스트할 수 있게 한다.
"""
from __future__ import annotations

import numpy as np


def potential_shaping(prev_dist_m: float, next_dist_m: float, alpha: float, gamma: float) -> float:
    """목표까지 거리 기반 포텐셜 셰이핑. phi(s) = -alpha * dist_to_goal(s).

    examples/gridworld_env_demo.py의 `_phi()`/shaping 패턴과 동일한 형태
    (Ng et al. potential-based shaping).

    gamma는 1.0(순수 진행 보상)을 권장한다. gamma < 1이면 제자리에 정지해 있어도
    +alpha*dist*(1-gamma)의 보상이 매 스텝 발생한다 — 목표에서 멀수록 커지므로,
    시간제한(truncation)이 있는 에피소드에서는 "멀리서 버티기"가 목표 도달보다
    누적 보상이 커지는 부작용이 있다(예: alpha=0.01, gamma=0.99, dist=1000 m이면
    스텝당 +0.1, 1800스텝 누적 +180 > 목표 보너스 +100).
    gamma=1.0이면 에피소드 누적 셰이핑이 alpha*(시작거리-최종거리)로 텔레스코핑되어
    경로·시간과 무관해지고, 정지 시 보상이 정확히 0이다.
    """
    phi_prev = -alpha * prev_dist_m
    phi_next = -alpha * next_dist_m
    return gamma * phi_next - phi_prev


def closest_point_of_approach(
    own_pos: np.ndarray, own_vel: np.ndarray, other_pos: np.ndarray, other_vel: np.ndarray
) -> tuple[float, float]:
    """상대 위치/속도로부터 (dcpa_m, tcpa_s)를 계산하는 해사 표준 지표.

    rel_pos(t) = rel_pos0 + rel_vel*t 의 최소거리 시각 t* = -dot(rel_pos0, rel_vel)/|rel_vel|^2.
    t*<=0(이미 멀어지는 중이거나 상대속도 0)이면 현재가 최근접이므로 (현재거리, 0)을 반환한다.
    """
    rel_pos = np.asarray(other_pos, dtype=float) - np.asarray(own_pos, dtype=float)
    rel_vel = np.asarray(other_vel, dtype=float) - np.asarray(own_vel, dtype=float)
    speed_sq = float(np.dot(rel_vel, rel_vel))
    current_dist = float(np.linalg.norm(rel_pos))

    if speed_sq < 1e-9:
        return current_dist, 0.0

    t_star = -float(np.dot(rel_pos, rel_vel)) / speed_sq
    if t_star <= 0.0:
        return current_dist, 0.0

    closest_pos = rel_pos + rel_vel * t_star
    dcpa = float(np.linalg.norm(closest_pos))
    return dcpa, t_star


def cpa_risk_penalty(
    dcpa_m: float, tcpa_s: float, safety_domain_m: float, time_horizon_s: float, scale: float
) -> float:
    """dcpa가 안전영역보다 작고 tcpa가 시간지평선 이내일 때만 페널티.
    거리가 가까울수록, 시간이 임박할수록 페널티가 커지도록 선형 결합한다."""
    if tcpa_s > time_horizon_s or tcpa_s < 0.0:
        return 0.0
    if dcpa_m >= safety_domain_m:
        return 0.0
    proximity = 1.0 - dcpa_m / safety_domain_m
    urgency = 1.0 - tcpa_s / time_horizon_s
    return -scale * proximity * urgency


def seakeeping_penalty(wave_height_m: float, hs_limit_m: float, scale: float) -> float:
    """파고가 안전운항한계를 초과한 만큼 페널티 — 기후 데이터 결합의 실질적 의미
    (기상 회피 항로 학습)를 담당하는 항."""
    excess = max(wave_height_m - hs_limit_m, 0.0)
    return -scale * excess


def fuel_cost(
    throttle_cmd: float, rudder_cmd: float, relative_current_along_heading_mps: float, scale: float
) -> float:
    """스로틀 사용량 + 러더 사용량 + 역조류 극복 비용을 페널티로 (에너지 효율 항로 학습)."""
    adverse_current = max(-relative_current_along_heading_mps, 0.0)
    cost = throttle_cmd**2 + 0.1 * rudder_cmd**2 + 0.05 * adverse_current
    return -scale * cost


def port_turn_penalty(yaw_rate_rad_s: float, max_yaw_rate_rad_s: float, scale: float,
                      deadband: float = 0.0) -> float:
    """좌현 회전(yaw_rate > 0)에 비례하는 벌점. 우현 회전이나 직진은 0이다.

    가점이 없으므로 좌우로 반복해서 돌아도 점수를 벌 수 없다. 최대 회두각속도의
    deadband 비율 이하는 침로 유지용 미세 조타로 보고 벌하지 않는다.
    """
    port_turn = min(yaw_rate_rad_s / max(max_yaw_rate_rad_s, 1e-9), 1.0)
    return -scale * port_turn if port_turn > deadband else 0.0


def cross_track_error(pos: np.ndarray, start: np.ndarray, goal: np.ndarray) -> float:
    """출발점~목적지 직선에서 옆으로 벗어난 거리[m]. 양수 = 항로의 우현 쪽."""
    route = np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)
    rel = np.asarray(pos, dtype=float) - np.asarray(start, dtype=float)
    length = max(float(np.hypot(*route)), 1e-9)
    return float((rel[0] * route[1] - rel[1] * route[0]) / length)


def cross_track_penalty(error_m: float, max_penalty: float, saturation_m: float,
                        weight: float = 1.0) -> float:
    """이탈 거리에 비례하고 saturation_m에서 max_penalty로 포화하는 벌점."""
    penalty = weight * max_penalty * min(abs(error_m) / saturation_m, 1.0)
    return -penalty if penalty > 0.0 else 0.0
