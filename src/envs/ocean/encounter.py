"""조우 시나리오 생성: 우리 배와 같은 시각에 같은 지점에 도착하는 상대 배를 배치한다."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .rewards import closest_point_of_approach
from .ship_dynamics import ShipParams, ShipState, step_ship, wrap_angle
from .traffic import OtherShip

HEAD_ON = "head_on"
CROSSING_STARBOARD = "crossing_starboard"   # 상대가 우리 우현에서 온다 (우리가 피할 배)
CROSSING_PORT = "crossing_port"             # 상대가 우리 좌현에서 온다 (상대가 피할 배)
OVERTAKING = "overtaking"                   # 우리가 앞의 느린 배를 추월한다
ENCOUNTER_TYPES = (HEAD_ON, CROSSING_STARBOARD, CROSSING_PORT, OVERTAKING)

# COLREGs상 상대 배가 우현으로 피해야 하는 상황. 나머지에서는 침로를 유지한다.
_OTHER_GIVES_WAY = frozenset({HEAD_ON, CROSSING_PORT})

# (침로 차이 하한, 상한)[deg]. 양수 = 반시계 = 우리 우현에서 좌현으로 가로지른다.
_COURSE_RANGE_DEG = {
    HEAD_ON: (172.0, 188.0),
    CROSSING_STARBOARD: (60.0, 120.0),
    CROSSING_PORT: (-120.0, -60.0),
    OVERTAKING: (-10.0, 10.0),
}

DEFAULT_ENCOUNTER: dict[str, Any] = {
    "enabled": False,
    "types": list(ENCOUNTER_TYPES),
    "meet_fraction": [0.35, 0.65],       # 만날 지점: 출발점~목적지 직선의 비율
    "meet_jitter_m": 15.0,               # 만날 지점의 x, y 흔들림
    "speed_mps": [3.0, 6.0],
    "overtaken_speed_mps": [2.0, 3.0],
    "min_start_distance_m": 150.0,
    "max_tries": 100,
    # 조우 배의 회피 동작
    "avoid": True,
    "avoid_dcpa_m": 100.0,
    "avoid_tcpa_s": 60.0,
    "avoid_turn_deg": 30.0,
    "avoid_turn_rate_deg_s": 3.0,
    "avoid_passed_time_s": 5.0,
}


@dataclass
class EncounterShip(OtherShip):
    """평소에는 직진하고, 피할 의무가 있으면 우현으로 돌았다가 원래 침로로 복귀하는 배."""

    base_heading_rad: float = 0.0
    gives_way: bool = False
    avoid_dcpa_m: float = 100.0
    avoid_tcpa_s: float = 60.0
    turn_rad: float = float(np.deg2rad(30.0))
    turn_rate_rad_s: float = float(np.deg2rad(3.0))
    passed_time_s: float = 5.0
    avoiding: bool = False
    passed_s: float = 0.0

    def steer(self, dt_s: float, own_pos: np.ndarray, own_vel: np.ndarray) -> None:
        if not self.gives_way:
            return
        vel = self.speed_mps * np.array([np.cos(self.heading_rad), np.sin(self.heading_rad)])
        dcpa, tcpa = closest_point_of_approach(np.array([self.x, self.y]), vel, own_pos, own_vel)
        if self.avoiding:
            self.passed_s = self.passed_s + dt_s if tcpa <= 0.0 else 0.0
            if self.passed_s >= self.passed_time_s:
                self.avoiding = False
        elif dcpa < self.avoid_dcpa_m and 0.0 < tcpa <= self.avoid_tcpa_s:
            self.avoiding = True
            self.passed_s = 0.0

        # 우현 회전 = heading 감소
        target = self.base_heading_rad - (self.turn_rad if self.avoiding else 0.0)
        max_turn = self.turn_rate_rad_s * dt_s
        change = float(np.clip(wrap_angle(target - self.heading_rad), -max_turn, max_turn))
        self.heading_rad = wrap_angle(self.heading_rad + change)


@dataclass
class Encounter:
    ship: EncounterShip
    type: str
    requested_type: str      # 처음 뽑은 상황. 자리가 없어 바뀌었으면 type과 다르다
    meet_point: np.ndarray
    meet_time_s: float


def straight_run_progress(
    start: np.ndarray, heading_rad: float, distance_m: float, params: ShipParams,
    query_environment: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, float, float]],
    dt_s: float, substeps: int, max_time_s: float,
) -> np.ndarray:
    """정지 상태에서 전속 직진할 때 매 스텝의 전진 거리[m]. distance_m에 닿으면 멈춘다.

    실제 환경과 같은 step_ship을 쓰므로 가속 구간이 그대로 반영된다.
    """
    state = ShipState(x=float(start[0]), y=float(start[1]), heading_rad=heading_rad)
    direction = np.array([np.cos(heading_rad), np.sin(heading_rad)])
    progress = [0.0]
    for _ in range(int(max_time_s / dt_s)):
        if progress[-1] >= distance_m:
            break
        current, wind, wave_hs, wave_dir = query_environment(np.array([state.x, state.y]))
        state, _ = step_ship(state, 0.0, 1.0, params, current, wind, wave_hs, wave_dir,
                             dt_s, substeps=substeps)
        progress.append(float(np.dot(np.array([state.x, state.y]) - start, direction)))
    return np.array(progress)


def arrival_time(progress: np.ndarray, distance_m: float, dt_s: float) -> float | None:
    """전진 거리 기록에서 distance_m에 도달하는 시각[s]. 도달하지 못하면 None."""
    reached = np.flatnonzero(progress >= distance_m)
    if len(reached) == 0:
        return None
    i = int(reached[0])
    if i == 0:
        return 0.0
    before, after = progress[i - 1], progress[i]
    return float((i - 1 + (distance_m - before) / (after - before)) * dt_s)


def generate_encounter(
    rng: np.random.Generator, cfg: dict[str, Any], start: np.ndarray, goal: np.ndarray,
    progress: np.ndarray, dt_s: float, world_size_m: float,
    hazards: Sequence[np.ndarray], hazard_clearance_m: float,
) -> Encounter | None:
    """조우 배 하나를 만든다. 뽑은 상황에 자리가 없으면 다른 상황을, 모두 없으면 None."""
    route = goal - start
    length = float(np.hypot(*route))
    direction = route / length
    course = float(np.arctan2(route[1], route[0]))

    order = [cfg["types"][i] for i in rng.permutation(len(cfg["types"]))]
    for kind in order:
        lo, hi = np.deg2rad(_COURSE_RANGE_DEG[kind])
        speed_range = cfg["overtaken_speed_mps"] if kind == OVERTAKING else cfg["speed_mps"]
        for _ in range(int(cfg["max_tries"])):
            along = length * float(rng.uniform(*cfg["meet_fraction"]))
            jitter = rng.uniform(-cfg["meet_jitter_m"], cfg["meet_jitter_m"], size=2)
            heading = wrap_angle(course + float(rng.uniform(lo, hi)))
            speed = float(rng.uniform(*speed_range))
            meet_time = arrival_time(progress, along, dt_s)
            if meet_time is None:
                continue
            meet = start + direction * along + jitter
            pos = meet - speed * meet_time * np.array([np.cos(heading), np.sin(heading)])
            if not np.all((pos > 0.0) & (pos < world_size_m)):
                continue
            if np.hypot(*(pos - start)) < cfg["min_start_distance_m"]:
                continue
            if any(np.hypot(*(pos - h)) < hazard_clearance_m for h in hazards):
                continue
            ship = EncounterShip(
                x=float(pos[0]), y=float(pos[1]), heading_rad=heading, speed_mps=speed,
                behavior="encounter", base_heading_rad=heading,
                gives_way=bool(cfg["avoid"]) and kind in _OTHER_GIVES_WAY,
                avoid_dcpa_m=cfg["avoid_dcpa_m"], avoid_tcpa_s=cfg["avoid_tcpa_s"],
                turn_rad=float(np.deg2rad(cfg["avoid_turn_deg"])),
                turn_rate_rad_s=float(np.deg2rad(cfg["avoid_turn_rate_deg_s"])),
                passed_time_s=cfg["avoid_passed_time_s"],
            )
            return Encounter(ship, kind, order[0], meet, meet_time)
    return None
