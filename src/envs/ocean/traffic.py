"""타선박(동적 장애물) 트래픽 모델.

대부분은 등속직선(straight)으로 이동하고, 일부(reactive_fraction)는 자선이 전방
근접 반경 안으로 들어오면 침로를 바꾸는 최소 규칙만 갖는다.

좌표계는 x=동, y=북이고 heading은 반시계가 양수다. 즉 heading 증가 = 좌현 변침이다.

학술대회 논문의 결과를 재현할 수 있도록 두 옵션의 기본값은 그때의 동작을 유지한다.
- reaction_turn: "port"(기본, 논문 때의 동작) | "starboard"(COLREGs에 맞는 우현 변침)
- boundary: "clip"(기본, 경계에 붙어 멈추지만 속도는 남는다) |
  "respawn"(해역을 나간 배를 없애고 자선에서 먼 경계에서 새 배가 들어온다)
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
    behavior: str  # "straight" | "reactive"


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
        reaction_turn: str = "port",
        boundary: str = "clip",
        respawn_min_distance_m: float = 500.0,
    ) -> None:
        if reaction_turn not in ("port", "starboard"):
            raise ValueError(f"reaction_turn은 port|starboard 중 하나여야 합니다: {reaction_turn}")
        if boundary not in ("clip", "respawn"):
            raise ValueError(f"boundary는 clip|respawn 중 하나여야 합니다: {boundary}")
        self.n_ships = n_ships
        self.world_size_m = world_size_m
        self.rng = rng
        self.reactive_fraction = reactive_fraction
        self.reaction_radius_m = reaction_radius_m
        self.min_speed_mps = min_speed_mps
        self.max_speed_mps = max_speed_mps
        self.turn_rate_rad_s = np.deg2rad(turn_rate_deg_s)
        self.reaction_sign = 1.0 if reaction_turn == "port" else -1.0
        self.boundary = boundary
        self.respawn_min_distance_m = respawn_min_distance_m
        # 재진입 전용 난수. 해양장과 난수열을 나눠 쓰면 재진입 횟수에 따라 날씨가 달라진다.
        self.respawn_rng: np.random.Generator = np.random.default_rng()
        self.ships: list[OtherShip] = []

    def reset(self, exclude_zones: list[tuple[np.ndarray, float]]) -> None:
        self.ships = []
        if self.boundary == "respawn":  # clip이면 난수를 소비하지 않아 논문 과제가 그대로 유지된다
            self.respawn_rng = np.random.default_rng(int(self.rng.integers(2**63)))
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

    def step(self, dt_s: float, own_ship: ShipState) -> None:
        for ship in self.ships:
            if ship.behavior == "reactive":
                dx = own_ship.x - ship.x
                dy = own_ship.y - ship.y
                dist = float(np.hypot(dx, dy))
                if dist < self.reaction_radius_m:
                    bearing = float(np.arctan2(dy, dx))
                    relative_bearing = wrap_angle(bearing - ship.heading_rad)
                    if abs(relative_bearing) < np.pi / 2:  # 전방에서 접근 중일 때만 반응
                        ship.heading_rad = wrap_angle(
                            ship.heading_rad + self.reaction_sign * self.turn_rate_rad_s * dt_s)
            if self.boundary == "respawn":
                ship.x += ship.speed_mps * np.cos(ship.heading_rad) * dt_s
                ship.y += ship.speed_mps * np.sin(ship.heading_rad) * dt_s
                if not (0.0 <= ship.x <= self.world_size_m and 0.0 <= ship.y <= self.world_size_m):
                    self._respawn(ship, own_ship)
                continue
            ship.x = float(np.clip(ship.x + ship.speed_mps * np.cos(ship.heading_rad) * dt_s,
                                    0.0, self.world_size_m))
            ship.y = float(np.clip(ship.y + ship.speed_mps * np.sin(ship.heading_rad) * dt_s,
                                    0.0, self.world_size_m))

    def _respawn(self, ship: OtherShip, own_ship: ShipState) -> None:
        """해역을 나간 배를 경계에서 안쪽으로 들어오는 새 배로 바꾼다."""
        rng, size = self.respawn_rng, self.world_size_m
        best, best_dist = (0.0, 0.0, 0.0), -1.0
        for _ in range(50):
            along = float(rng.uniform(0.0, size))
            side = int(rng.integers(4))
            x, y = [(0.0, along), (size, along), (along, 0.0), (along, size)][side]
            inward = (0.0, np.pi, np.pi / 2, -np.pi / 2)[side]
            dist = float(np.hypot(x - own_ship.x, y - own_ship.y))
            if dist > best_dist:
                best, best_dist = (x, y, inward), dist
            if dist >= self.respawn_min_distance_m:
                best = (x, y, inward)
                break
        ship.x, ship.y, inward = best   # 조건을 만족하는 곳이 없으면 가장 먼 후보
        ship.heading_rad = wrap_angle(inward + float(rng.uniform(-np.pi / 3, np.pi / 3)))
        ship.speed_mps = float(rng.uniform(self.min_speed_mps, self.max_speed_mps))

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
