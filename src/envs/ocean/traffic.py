"""타선박(동적 장애물) 트래픽 모델.

대부분은 등속직선(straight)으로 이동하고, 일부(reactive_fraction)는 자선이 전방
근접 반경 안으로 들어오면 침로를 소폭 우현으로 변경하는 최소 규칙만 갖는다.
전체 COLREGs는 구현하지 않는다 — 합성 데이터·추상 평면을 택한 것과 일관된 단순화다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ship_dynamics import ShipState, wrap_angle


@dataclass
class OtherShip:
    x: float
    y: float
    heading_rad: float
    speed_mps: float
    behavior: str  # "straight" | "reactive" | "encounter"(encounter.EncounterShip)


class TrafficManager:
    def __init__(
        self,
        n_ships: int,
        world_size_m: float,
        rng: np.random.Generator,
        reactive_fraction: float = 0.3,
        reaction_radius_m: float = 200.0,
        min_speed_mps: float = 2.0,
        max_speed_mps: float = 6.0,
        turn_rate_deg_s: float = 3.0,
    ) -> None:
        self.n_ships = n_ships
        self.world_size_m = world_size_m
        self.rng = rng
        self.reactive_fraction = reactive_fraction
        self.reaction_radius_m = reaction_radius_m
        self.min_speed_mps = min_speed_mps
        self.max_speed_mps = max_speed_mps
        self.turn_rate_rad_s = np.deg2rad(turn_rate_deg_s)
        self.ships: list[OtherShip] = []

    def reset(self, exclude_zones: list[tuple[np.ndarray, float]]) -> None:
        self.ships = []
        for _ in range(self.n_ships):
            pos = self._sample_free_position(exclude_zones)
            heading = float(self.rng.uniform(-np.pi, np.pi))
            speed = float(self.rng.uniform(self.min_speed_mps, self.max_speed_mps))
            behavior = "reactive" if self.rng.random() < self.reactive_fraction else "straight"
            self.ships.append(
                OtherShip(x=float(pos[0]), y=float(pos[1]), heading_rad=heading,
                          speed_mps=speed, behavior=behavior)
            )

    def _sample_free_position(
        self, exclude_zones: list[tuple[np.ndarray, float]], max_tries: int = 200
    ) -> np.ndarray:
        pos = np.zeros(2)
        for _ in range(max_tries):
            pos = self.rng.uniform(0.0, self.world_size_m, size=2)
            if all(float(np.hypot(*(pos - c))) >= r for c, r in exclude_zones):
                return pos
        return pos  # 실패해도 마지막 후보를 반환(무한루프 방지)

    def step(self, dt_s: float, own_ship: ShipState, own_vel: np.ndarray | None = None) -> None:
        """own_vel(대지속도)은 조우 배의 회피 판단에만 쓴다."""
        for ship in self.ships:
            if ship.behavior == "encounter":
                if own_vel is None:
                    raise ValueError("조우 배가 있으면 own_vel이 필요합니다.")
                ship.steer(dt_s, np.array([own_ship.x, own_ship.y]), own_vel)
            if ship.behavior == "reactive":
                dx = own_ship.x - ship.x
                dy = own_ship.y - ship.y
                dist = float(np.hypot(dx, dy))
                if dist < self.reaction_radius_m:
                    bearing = float(np.arctan2(dy, dx))
                    relative_bearing = wrap_angle(bearing - ship.heading_rad)
                    if abs(relative_bearing) < np.pi / 2:  # 전방에서 접근 중일 때만 반응
                        ship.heading_rad = wrap_angle(ship.heading_rad + self.turn_rate_rad_s * dt_s)
            ship.x = float(np.clip(ship.x + ship.speed_mps * np.cos(ship.heading_rad) * dt_s,
                                    0.0, self.world_size_m))
            ship.y = float(np.clip(ship.y + ship.speed_mps * np.sin(ship.heading_rad) * dt_s,
                                    0.0, self.world_size_m))

    def positions(self) -> np.ndarray:
        if not self.ships:
            return np.zeros((0, 2))
        return np.array([[s.x, s.y] for s in self.ships])

    def velocities(self) -> np.ndarray:
        if not self.ships:
            return np.zeros((0, 2))
        return np.array(
            [[s.speed_mps * np.cos(s.heading_rad), s.speed_mps * np.sin(s.heading_rad)] for s in self.ships]
        )

    def headings(self) -> np.ndarray:
        if not self.ships:
            return np.zeros(0)
        return np.array([s.heading_rad for s in self.ships])
