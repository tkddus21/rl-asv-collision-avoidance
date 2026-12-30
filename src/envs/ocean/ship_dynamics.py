"""3-자유도 간이 선박 운동학 (1차 Nomoto 회두 모델 + 1차 지연 전진속도).

전체 6자유도 유체역학은 구현하지 않는다 — 기존 ASVGridEnv도 단순화 모델이므로 일관된
수준을 유지한다. 해류는 선체에 작용하는 힘이 아니라 대지속도에 직접 더해지는 운동학적
표류로 단순화한다(선체기준 속도를 헤딩으로 지구좌표 회전 후 + 해류벡터).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrap_angle(angle: float) -> float:
    """각도를 (-pi, pi] 범위로 감싼다."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class ShipParams:
    length_m: float = 30.0
    max_speed_mps: float = 7.0
    max_rudder_rad: float = np.deg2rad(35.0)
    nomoto_T: float = 8.0            # 회두 시정수 [s]
    nomoto_K: float = 0.15           # 회두 게인
    # None이면 속력과 무관하게 돈다(논문 때의 동작. 멈춰서도 제자리에서 돈다). 값을 주면 위의 K, T를
    # 그 속력에서의 값으로 보고 K는 속력에 비례, T는 반비례하게 바꾼다. 그러면 선회권의 크기(배 길이의
    # 배수)가 속력과 거의 무관해져 실제 배와 같아진다. 값의 근거는 docs/journal-experiments.md 참고.
    nomoto_ref_speed_mps: float | None = None
    # 선회 중 감속. 0이면 돌아도 느려지지 않는다(논문 때의 동작). 값의 근거는 위와 같은 문서 참고.
    turn_drag_coef: float = 0.0
    surge_time_const_s: float = 15.0  # 추력 -> 속도 1차 지연 시정수
    # 항력 계수는 추력항의 최대 가속(max_speed/surge_time_const ≈ 0.47 m/s²)과 균형이
    # 맞도록 캘리브레이션되어 있다. 전속·무교란 평형 속도 ≈ 5.9 m/s (max의 84%),
    # 폭풍 레짐(풍속 18 m/s, 파고 4.5 m)에서도 1~3 m/s로 감속될 뿐 정지하지는 않는다.
    # 값을 키울 때는 이 균형이 깨져 선박이 사실상 움직이지 못하게 될 수 있다.
    water_drag_coef: float = 0.002
    wind_drag_coef: float = 0.0003
    wave_drag_coef: float = 0.004
    hs_limit_m: float = 3.0          # 안전운항한계 유의파고. 초과 시 저항 비선형 급증


@dataclass
class ShipState:
    x: float
    y: float
    heading_rad: float
    u_mps: float = 0.0
    r_rad_s: float = 0.0


# 선회 근거로 쓴 자료의 최저 속력(2노트). 이보다 느리면 T를 더 늘리지 않는다. 그러지 않으면
# 멈춘 배의 회전이 영원히 줄지 않는다.
MIN_YAW_DAMPING_SPEED_MPS = 1.03


def nomoto_at_speed(params: ShipParams, u_mps: float) -> tuple[float, float]:
    """현재 속력에서의 (K, T)."""
    ref = params.nomoto_ref_speed_mps
    if ref is None:
        return params.nomoto_K, params.nomoto_T
    return params.nomoto_K * u_mps / ref, params.nomoto_T * ref / max(u_mps, MIN_YAW_DAMPING_SPEED_MPS)


def relative_wind(state: ShipState, wind_uv: np.ndarray) -> tuple[float, float]:
    """자선 속도를 고려한 상대풍(겉보기바람) 속도[m/s]와 방향(선체 기준, rad)."""
    ship_vx = state.u_mps * np.cos(state.heading_rad)
    ship_vy = state.u_mps * np.sin(state.heading_rad)
    rel_vx = wind_uv[0] - ship_vx
    rel_vy = wind_uv[1] - ship_vy
    rel_speed = float(np.hypot(rel_vx, rel_vy))
    rel_angle_world = float(np.arctan2(rel_vy, rel_vx))
    rel_angle_hull = wrap_angle(rel_angle_world - state.heading_rad)
    return rel_speed, rel_angle_hull


def step_ship(
    state: ShipState,
    rudder_cmd: float,
    throttle_cmd: float,
    params: ShipParams,
    current_uv: np.ndarray,
    wind_uv: np.ndarray,
    wave_height_m: float,
    wave_dir_rad: float,
    dt_s: float,
    substeps: int = 4,
) -> tuple[ShipState, dict]:
    """오일러 적분(substeps로 dt를 나눠 수치안정성 확보)으로 한 스텝 전진.

    반환 info에는 상대풍속 등 rewards 계산에 쓰일 수 있는 중간값을 담는다.
    """
    rudder_cmd = float(np.clip(rudder_cmd, -1.0, 1.0))
    throttle_cmd = float(np.clip(throttle_cmd, 0.0, 1.0))
    delta = rudder_cmd * params.max_rudder_rad
    u_target = throttle_cmd * params.max_speed_mps

    substeps = max(int(substeps), 1)
    h = dt_s / substeps
    x, y, psi, u, r = state.x, state.y, state.heading_rad, state.u_mps, state.r_rad_s

    rel_wind_speed = 0.0
    wave_excess = max(wave_height_m - params.hs_limit_m, 0.0)
    wave_resistance = params.wave_drag_coef * wave_height_m**2 + (
        10.0 * params.wave_drag_coef * wave_excess**2
    )

    for _ in range(substeps):
        # 회두: 1차 Nomoto 모델
        gain, time_const = nomoto_at_speed(params, u)
        r_dot = (gain * delta - r) / time_const
        r = r + r_dot * h
        psi = wrap_angle(psi + r * h)

        # 상대풍(겉보기바람) — 서브스텝마다 갱신된 헤딩/속도 반영
        ship_vx = u * np.cos(psi)
        ship_vy = u * np.sin(psi)
        rel_wind_vx = wind_uv[0] - ship_vx
        rel_wind_vy = wind_uv[1] - ship_vy
        rel_wind_speed = float(np.hypot(rel_wind_vx, rel_wind_vy))
        wind_resistance = params.wind_drag_coef * rel_wind_speed**2

        drag = params.water_drag_coef * u * abs(u)
        # 선회 저항: 감속 비율이 (배 길이 / 선회반경)^2에 비례한다. 멈출 무렵의 0 나눗셈만 막는다.
        turn_resistance = (
            params.turn_drag_coef * (params.length_m * r) ** 2 / max(u, MIN_YAW_DAMPING_SPEED_MPS)
        )
        u_dot = (
            (u_target - u) / params.surge_time_const_s
            - drag - wind_resistance - wave_resistance - turn_resistance
        )
        u = max(u + u_dot * h, 0.0)

        # 대지속도 = 선체기준 속도(헤딩 방향으로 회전) + 해류(운동학적 표류)
        over_ground_vx = u * np.cos(psi) + current_uv[0]
        over_ground_vy = u * np.sin(psi) + current_uv[1]
        x = x + over_ground_vx * h
        y = y + over_ground_vy * h

    new_state = ShipState(x=x, y=y, heading_rad=psi, u_mps=u, r_rad_s=r)
    info = {
        "relative_wind_speed_mps": rel_wind_speed,
        "actual_speed_mps": u,
        "throttle_cmd": throttle_cmd,
        "rudder_cmd": rudder_cmd,
        "wave_resistance": wave_resistance,
    }
    return new_state, info
