"""학습하지 않는 기준선 정책.

- StraightPolicy: 장애물을 보지 않고 전속으로 목표를 향한다. 이 정책이 잘 푸는 조건은
  회피 능력을 재지 못한다는 뜻이므로, 평가 조건의 난도를 읽는 하한선으로 쓴다.
- AvoidancePolicy: 목표 방위에서 벗어난 9개 침로를 CPA로 비교해 가장 안전한 쪽을 고른다.

두 정책은 관측 벡터가 아니라 시뮬레이터 상태를 직접 읽는다. 특히 AvoidancePolicy는 모든
타선과 위험물의 정확한 위치를 알기 때문에, 관측이 제한된 학습 정책보다 정보가 많다.
"""
from __future__ import annotations

import numpy as np

from src.envs.ocean.encounter import STRAIGHT_RUDDER_GAIN
from src.envs.ocean.rewards import closest_point_of_approach
from src.envs.ocean.ship_dynamics import wrap_angle


class StraightPolicy:
    def __init__(self, env) -> None:
        self.env = env.unwrapped

    def act(self) -> np.ndarray:
        own = self.env._own
        to_goal = self.env._goal - np.array([own.x, own.y])
        course = float(np.arctan2(to_goal[1], to_goal[0])) + self._offset()
        error = wrap_angle(course - own.heading_rad)
        return np.array([np.clip(STRAIGHT_RUDDER_GAIN * error, -1.0, 1.0), 1.0], dtype=np.float32)

    def _offset(self) -> float:
        return 0.0


class AvoidancePolicy(StraightPolicy):
    OFFSETS_RAD = np.deg2rad([0, -20, 20, -40, 40, -60, 60, -90, 90])
    SHIP_RADIUS_M, SHIP_HORIZON_S = 90.0, 90.0
    HAZARD_RADIUS_M, HAZARD_HORIZON_S = 50.0, 40.0
    DEVIATION_WEIGHT = 0.15  # 위험이 같으면 목표 방향에 가까운 침로를 고른다
    MIN_PLANNING_SPEED = 3.0

    def _offset(self) -> float:
        env, own = self.env, self.env._own
        pos = np.array([own.x, own.y])
        goal_course = float(np.arctan2(*(env._goal - pos)[::-1]))
        speed = max(own.u_mps, self.MIN_PLANNING_SPEED)
        ships = list(zip(env._traffic.positions(), env._traffic.velocities()))

        def risk(offset: float) -> float:
            course = goal_course + offset
            vel = speed * np.array([np.cos(course), np.sin(course)])
            total = self.DEVIATION_WEIGHT * abs(offset)
            for p, v in ships:
                dcpa, tcpa = closest_point_of_approach(pos, vel, p, v)
                if tcpa < self.SHIP_HORIZON_S:
                    total += max(0.0, 1.0 - dcpa / self.SHIP_RADIUS_M)
            for h in env._hazards:
                dcpa, tcpa = closest_point_of_approach(pos, vel, h, np.zeros(2))
                if tcpa < self.HAZARD_HORIZON_S:
                    total += max(0.0, 1.0 - dcpa / self.HAZARD_RADIUS_M)
            return total

        return float(min(self.OFFSETS_RAD, key=risk))


BASELINES = {"straight": StraightPolicy, "avoid": AvoidancePolicy}
