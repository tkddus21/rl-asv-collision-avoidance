"""충돌 위험이 있는 조우 상황 생성.

기존 과제는 타선을 해역에 무작위로 뿌린다. 그 조건에서는 장애물을 무시하고 목표로 직진해도
50개 평가 에피소드 중 48개에 성공해, 회피 능력을 거의 재지 못한다. 여기서는 자선이 시각 t에
있을 위치를 먼저 정하고, 타선이 같은 시각에 그곳을 지나도록 출발 위치를 역산한다.
회피하지 않으면 충돌할 가능성이 높은 상황이 된다.

자선의 예상 위치는 '출발점에서 목표로 전속 직진'을 가정한다. 해류·바람은 반영하지 않으므로
실제로는 조금 어긋나며, 그래서 모든 조우가 반드시 충돌로 이어지지는 않는다.
"""
from __future__ import annotations

import numpy as np

from .ship_dynamics import ShipParams, ShipState, step_ship
from .traffic import OtherShip, TrafficManager

EARLIEST_MEETING_S = 40.0      # 출발 직후의 피할 수 없는 조우를 막는다
MIN_START_DISTANCE_M = 200.0   # 타선이 자선 바로 옆에서 출발하지 않게 한다
MEETING_JITTER_M = 10.0        # 만나는 지점에 주는 위치 잡음(표준편차)
MAX_TRIES = 200


def nominal_travel_distance(params: ShipParams, horizon_s: float, dt_s: float) -> np.ndarray:
    """정지 상태에서 전속 직진할 때의 누적 이동거리. 원소 k가 k스텝 뒤의 거리[m]."""
    still = np.zeros(2)
    state = ShipState(x=0.0, y=0.0, heading_rad=0.0)
    dist = [0.0]
    for _ in range(int(horizon_s / dt_s)):
        state, _ = step_ship(state, 0.0, 1.0, params, still, still, 0.0, 0.0, dt_s)
        dist.append(state.x)
    return np.array(dist)


def place_encounters(
    traffic: TrafficManager,
    n: int,
    start: np.ndarray,
    goal: np.ndarray,
    nominal_distance: np.ndarray,
    dt_s: float,
    rng: np.random.Generator,
) -> int:
    """앞에서부터 n척을 자선 항로와 만나도록 재배치하고, 성공한 척수를 돌려준다.

    침로는 전 방향에서 균등하게 뽑아 정면·횡단·추월이 모두 나온다. 속력과 반응 여부는
    TrafficManager가 뽑은 값을 유지한다. 조건을 만족하는 위치가 없으면 원래 배치를 둔다.
    """
    if n > len(traffic.ships):
        raise ValueError(f"조우 선박 수({n})가 타선 수({len(traffic.ships)})보다 많습니다.")
    route = goal - start
    length = float(np.hypot(*route))
    unit = route / length
    # 도착 직전의 조우는 목표 도달과 겹치므로 항로 길이의 90%까지만 쓴다
    first = int(EARLIEST_MEETING_S / dt_s)
    last = max(int(np.searchsorted(nominal_distance, 0.9 * length)), first + 1)

    placed = 0
    for i in range(n):
        ship = traffic.ships[i]
        for _ in range(MAX_TRIES):
            k = min(int(rng.integers(first, last + 1)), len(nominal_distance) - 1)
            meet = start + unit * nominal_distance[k] + rng.normal(0.0, MEETING_JITTER_M, size=2)
            heading = float(rng.uniform(-np.pi, np.pi))
            back = ship.speed_mps * k * dt_s
            pos = meet - back * np.array([np.cos(heading), np.sin(heading)])
            inside = bool(np.all((pos >= 0.0) & (pos <= traffic.world_size_m)))
            if inside and float(np.hypot(*(pos - start))) >= MIN_START_DISTANCE_M:
                traffic.ships[i] = OtherShip(
                    x=float(pos[0]), y=float(pos[1]), heading_rad=heading,
                    speed_mps=ship.speed_mps, behavior=ship.behavior,
                )
                placed += 1
                break
    return placed
